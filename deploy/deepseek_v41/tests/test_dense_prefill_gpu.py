"""Native single-B300 component checks, not a TP8/model/quality acceptance.

Run only against the installed immutable overlay on an isolated GPU. CPU
execution is explicitly skipped and is not evidence of native correctness.
"""

import importlib
import json
import time
import unittest
from unittest.mock import patch

import torch

from sglang.test.test_utils import CustomTestCase


def assert_prefill_topk(
    reference_scores, actual_scores, reference, actual, lengths, starts
):
    """Only a tie crossing the Kth boundary permits a different index subset."""
    assert reference.shape == actual.shape
    assert reference.dtype == actual.dtype
    assert reference_scores.shape == actual_scores.shape
    width = reference_scores.shape[1]
    window = torch.arange(width, device=lengths.device)[None, :] < lengths[:, None]
    assert not bool(torch.isnan(reference_scores[window]).any())
    assert not bool(torch.isnan(actual_scores[window]).any())
    torch.testing.assert_close(
        reference_scores[window], actual_scores[window], rtol=0, atol=0
    )
    torch.testing.assert_close(
        reference_scores[window].contiguous().view(torch.uint8),
        actual_scores[window].contiguous().view(torch.uint8),
    )
    tied_rows = 0
    for row in range(reference.shape[0]):
        length, start = int(lengths[row]), int(starts[row])
        assert 0 <= length <= width
        scores = reference_scores[row]
        allowed = window[row] & (scores > -torch.inf)
        count = min(reference.shape[1], int(allowed.sum()))
        boundary = scores[allowed].topk(count).values[-1] if count else None
        higher = allowed & (scores > boundary) if count else torch.zeros_like(allowed)
        boundary_tie = count > 0 and int(
            (allowed & (scores == boundary)).sum()
        ) > count - int(higher.sum())
        for indices, own_scores in (
            (reference[row], scores),
            (actual[row], actual_scores[row]),
        ):
            chosen = indices[indices != -1].long() - start
            assert chosen.numel() == count, "wrong valid count or padding"
            assert bool(
                ((chosen >= 0) & (chosen < length)).all()
            ), "outside effective window"
            assert torch.unique(chosen).numel() == count, "duplicate positions"
            assert bool((own_scores[chosen] > -torch.inf).all()), "forbidden score"
            if count:
                selected = torch.zeros_like(allowed)
                selected[chosen] = True
                assert bool((selected[higher]).all()), "missing a strictly higher score"
                assert bool(
                    (own_scores[chosen] >= boundary).all()
                ), "score below Kth boundary"
        if boundary_tie:
            tied_rows += 1
        else:
            torch.testing.assert_close(
                actual[row].sort().values, reference[row].sort().values
            )
    return tied_rows


@unittest.skipUnless(torch.cuda.is_available(), "native B300 check requires CUDA")
class TestDensePrefillGPU(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if torch.cuda.get_device_capability()[0] != 10:
            raise AssertionError("this component gate targets B300/SM10x, not SM120")
        cls.dense = importlib.import_module(
            "sglang.srt.layers.attention.dsv4.dense_prefill_indexer"
        )
        cls.blocks = importlib.import_module(
            "sglang.srt.layers.attention.dsv4.candidate_blocks"
        )
        cls.indexer = importlib.import_module(
            "sglang.srt.layers.attention.dsv4.indexer"
        )
        cls.ops = importlib.import_module("sglang.kernels.ops.attention.dsv4")
        cls.fp4 = importlib.import_module(
            "sglang.kernels.ops.attention.dsv4.fp4_indexer"
        )
        cls.gemm = importlib.import_module("deep_gemm")

    def inputs(self, rows, context, seed=42, zero=False):
        torch.manual_seed(seed)
        q = torch.randn(rows, 32, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(context, 128, device="cuda", dtype=torch.bfloat16)
        if zero:
            q.zero_()
            k.zero_()
        q_data, q_scales = self.fp4.quantize_fp4_indexer_tensor(
            q.flatten(0, 1), rne=True
        )
        k_data, k_scales = self.fp4.quantize_fp4_indexer_tensor(k, rne=True)
        return dict(
            q=(q_data.view(rows, 32, 64), q_scales.view(rows, 32)),
            kv=(k_data, k_scales),
            weights=torch.rand(rows, 32, device="cuda"),
            starts=torch.zeros(rows, dtype=torch.int32, device="cuda"),
            lengths=torch.arange(
                context - rows + 1, context + 1, dtype=torch.int32, device="cuda"
            ),
            request_lengths=[(rows, context)],
            topk=64,
            candidate_topk_blocks=8,
            candidate_block_size=8,
        )

    def reference(self, args, mask=None):
        context = args["request_lengths"][0][1]
        width = (context + 3) // 4 * 4
        logits = self.gemm.fp8_fp4_mqa_logits(
            args["q"],
            args["kv"],
            args["weights"],
            args["starts"],
            args["starts"] + args["lengths"],
            False,
            width,
        )
        logits.masked_fill_(
            torch.arange(width, device="cuda")[None, :] >= args["lengths"][:, None],
            -torch.inf,
        )
        if mask is not None:
            logits[:, :context].masked_fill_(~mask, -torch.inf)
        selected = torch.empty(
            args["lengths"].shape[0], args["topk"], dtype=torch.int32, device="cuda"
        )
        self.ops.topk_transform_ragged_v2(
            logits, args["lengths"], out_offsets=args["starts"], out_indices=selected
        )
        if mask is not None:
            selected = self.blocks.mask_topk_scores(logits, selected, args["starts"])
        return logits, selected

    def test_native_reference_and_exact_ties(self):
        for context, zero in ((257, False), (65536, False), (257, True)):
            with self.subTest(context=context, zero=zero):
                args = self.inputs(97, context, zero=zero)
                logits, expected = self.reference(args)
                mask = self.indexer.select_candidate_blocks(
                    logits[:, :context], args["lengths"][:, None], 8, 8
                )
                budget = (8 << 20) if context > 257 else 4096
                observed_scores = []
                native_topk = self.ops.topk_transform_ragged_v2

                def observe_topk(scores, lengths, **kwargs):
                    observed_scores.append(scores.detach().clone())
                    return native_topk(scores, lengths, **kwargs)

                with patch.object(self.dense, "_SCORE_BUDGET_BYTES", budget):
                    with patch.object(
                        self.ops, "topk_transform_ragged_v2", observe_topk
                    ):
                        selected, candidates = self.dense.dense_prefill_topk(
                            **args, publish_candidates=True, candidates=None
                        )
                    tie_boundary_rows = assert_prefill_topk(
                        logits,
                        torch.cat(observed_scores),
                        expected,
                        selected,
                        args["lengths"],
                        args["starts"],
                    )
                    actual_mask = self.blocks.candidate_block_mask(
                        candidates.request_blocks[0], context, 8
                    )
                    torch.testing.assert_close(actual_mask, mask)
                    consumer_args = self.inputs(97, context, seed=73, zero=zero)
                    _, expected_consumer = self.reference(consumer_args, mask)
                    consumed, published = self.dense.dense_prefill_topk(
                        **consumer_args, publish_candidates=False, candidates=candidates
                    )
                    self.assertIsNone(published)
                    torch.testing.assert_close(
                        consumed.sort().values, expected_consumer.sort().values
                    )
                print(
                    json.dumps(
                        {
                            "gate": "native-reference",
                            "rows": 97,
                            "context": context,
                            "zero_ties": zero,
                            "tie_boundary_rows": tie_boundary_rows,
                            "score_budget_bytes": budget,
                            "terminal": "passed",
                        }
                    )
                )

    def test_native_peak_is_not_full_query_context(self):
        args = self.inputs(1024, 65536)
        budget = 8 << 20
        warm = {
            **args,
            "q": (args["q"][0][:32], args["q"][1][:32]),
            "weights": args["weights"][:32],
            "starts": args["starts"][:32],
            "lengths": args["lengths"][:32],
            "request_lengths": [(32, 65536)],
        }
        with patch.object(self.dense, "_SCORE_BUDGET_BYTES", budget):
            self.dense.dense_prefill_topk(
                **warm, publish_candidates=True, candidates=None
            )
            torch.cuda.synchronize()
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            selected, candidates = self.dense.dense_prefill_topk(
                **args, publish_candidates=True, candidates=None
            )
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            peak_delta = torch.cuda.max_memory_allocated() - baseline
        self.assertEqual(tuple(candidates.request_blocks[0].shape), (1024, 8))
        self.assertTrue(bool(((selected >= -1) & (selected < 65536)).all()))
        self.assertLess(peak_delta, 4 * budget + (32 << 20))
        print(
            json.dumps(
                {
                    "gate": "native-peak",
                    "device": torch.cuda.get_device_name(),
                    "capability": list(torch.cuda.get_device_capability()),
                    "rows": 1024,
                    "context": 65536,
                    "score_budget_bytes": budget,
                    "peak_delta_bytes": peak_delta,
                    "seconds": elapsed,
                    "full_score_bytes": 1024 * 65536 * 4,
                    "terminal": "passed",
                }
            )
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
