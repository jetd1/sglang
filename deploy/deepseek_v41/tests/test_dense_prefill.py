"""CPU regressions for the actual prefill helpers and backend callsites.

Only native kernels/config imports are replaced; candidate selection, row
budgets, request slicing and backend publication execute real source.
"""

import ast
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.test.test_utils import CustomTestCase

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "runtime-overlay/sglang"
ATTN = PKG / "srt/layers/attention"
BACKEND = ATTN / "deepseek_v4_backend.py"


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {name: module}):
        spec.loader.exec_module(module)
    return module


def extract(path, names, namespace):
    nodes = [
        n
        for n in ast.walk(ast.parse(path.read_text()))
        if isinstance(n, (ast.FunctionDef, ast.Assign))
        and (
            getattr(n, "name", None) in names
            or any(
                isinstance(t, ast.Name) and t.id in names
                for t in getattr(n, "targets", [])
            )
        )
    ]
    tree = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            *nodes,
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), namespace)
    return namespace


class TestDensePrefill(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.blocks = load_source(
            "prefill_blocks_cpu", ATTN / "dsv4/candidate_blocks.py"
        )
        cls.budget = extract(
            ATTN / "mqa_logits_utils.py",
            {
                "MQA_LOGITS_BYTES_PER_ELEM",
                "MQA_LOGITS_ROW_ALIGN_ELEMS",
                "mqa_logits_row_bytes",
                "mqa_logits_rows_per_chunk",
            },
            {"ceil_div": lambda a, b: (a + b - 1) // b},
        )
        cls.dense = extract(
            ATTN / "dsv4/dense_prefill_indexer.py",
            {"_SCORE_BUDGET_BYTES", "dense_prefill_topk", "_select_tile"},
            {
                "torch": torch,
                "PrefillCandidateBlocks": cls.blocks.PrefillCandidateBlocks,
                "candidate_block_mask": cls.blocks.candidate_block_mask,
                "mask_topk_scores": cls.blocks.mask_topk_scores,
                "select_candidate_block_ids": cls.blocks.select_candidate_block_ids,
                "ceil_align": lambda n, a: (n + a - 1) // a * a,
                **cls.budget,
            },
        )
        cls.reference = staticmethod(
            extract(
                ATTN / "dsv4/indexer.py",
                {"select_candidate_blocks"},
                {"torch": torch, "F": F},
            )["select_candidate_blocks"]
        )

    def test_blocks_match_original_mask_and_keep_empty_tail(self):
        for width in (0, 1, 7, 8, 9, 19, 257):
            with self.subTest(width=width):
                scores = torch.arange(width).float().repeat(3, 1)
                lens = torch.tensor([[0], [min(9, width)], [width]])
                scores.masked_fill_(torch.arange(width)[None, :] >= lens, -torch.inf)
                original = scores.clone()
                ids = self.blocks.select_candidate_block_ids(scores, lens, 2, 8)
                mask = self.blocks.candidate_block_mask(ids, width, 8)
                torch.testing.assert_close(mask, self.reference(scores, lens, 2, 8))
                torch.testing.assert_close(scores, original)
                self.assertEqual(ids.dtype, torch.int32)
        scores = torch.tensor([[float("nan")] * 8 + [1.0] * 8 + [-torch.inf] * 8])
        ids = self.blocks.select_candidate_block_ids(scores, 24, 3, 8)
        torch.testing.assert_close(
            self.blocks.candidate_block_mask(ids, 24, 8),
            self.reference(scores, 24, 3, 8),
        )
        requests = [torch.arange(n * 2).reshape(n, 2) for n in (5, 0, 3)]
        candidates = self.blocks.PrefillCandidateBlocks(request_blocks=requests)
        tail = candidates.tail([2, 0, 0])
        self.assertEqual(
            [tuple(x.shape) for x in tail.request_blocks], [(2, 2), (0, 2), (0, 2)]
        )
        self.assertEqual(tail.request_blocks[0].data_ptr(), requests[0][3:].data_ptr())

    @staticmethod
    def scores(ids, width):
        columns = torch.arange(width)[None, :]
        return ((ids[:, None] * 17 + columns * 7) % 83).float() + columns / 1000

    @staticmethod
    def topk(logits, lengths, *, out_offsets, out_indices):
        scores = logits.masked_fill(
            torch.arange(logits.shape[1])[None, :] >= lengths[:, None], -torch.inf
        )
        k = min(out_indices.shape[1], scores.shape[1])
        values, indices = scores.topk(k, dim=-1)
        out_indices.fill_(-1)
        out_indices[:, :k] = torch.where(
            values > -torch.inf, indices + out_offsets[:, None], -1
        ).to(torch.int32)

    def native_modules(self, allocations):
        native = types.ModuleType("deep_gemm")

        def logits(q, kv, weights, starts, ends, clean, width):
            self.assertFalse(clean)
            rows = q[0].shape[0]
            row_pad = (rows + 3) // 4 * 4
            col_pad = (width + 255) // 256 * 256
            storage = torch.empty(row_pad, col_pad)
            allocations.append(storage.numel() * storage.element_size())
            result = storage[:rows, :width]
            result.copy_(self.scores(q[0][:, 0, 0].long(), width))
            return result

        native.fp8_fp4_mqa_logits = logits
        ops = types.ModuleType("sglang.kernels.ops.attention.dsv4")
        ops.topk_transform_ragged_v2 = self.topk
        return {native.__name__: native, ops.__name__: ops}

    def test_real_dense_tiles_budget_ragged_publish_consume(self):
        request_lengths = [(0, 0), (7, 257), (6, 19), (0, 9)]
        rows = sum(q for q, _ in request_lengths)
        ids = torch.arange(rows)
        q = ids[:, None, None].expand(rows, 32, 64).to(torch.int8)
        starts = torch.tensor([0] * 7 + [257] * 6, dtype=torch.int32)
        lengths = torch.tensor(
            [250 + i for i in range(7)] + [14 + i for i in range(6)], dtype=torch.int32
        )
        args = dict(
            q=(q, torch.zeros(rows, 32, dtype=torch.int32)),
            kv=(torch.empty(285, 64), torch.empty(285)),
            weights=torch.ones(rows, 32),
            starts=starts,
            lengths=lengths,
            request_lengths=request_lengths,
            topk=16,
            candidate_topk_blocks=2,
            candidate_block_size=8,
        )
        expected = self.scores(ids, 260)
        allocations = []
        with patch.dict(sys.modules, self.native_modules(allocations)), patch.dict(
            self.dense, {"_SCORE_BUDGET_BYTES": 8192}
        ):
            selected, candidates = self.dense["dense_prefill_topk"](
                **args, publish_candidates=True, candidates=None
            )
            self.assertGreater(len(allocations), 1)
            self.assertLessEqual(max(allocations), 8192)
            self.assertEqual(
                [tuple(x.shape) for x in candidates.request_blocks],
                [(0, 0), (7, 2), (6, 2), (0, 2)],
            )
            reference = torch.empty_like(selected)
            self.topk(expected, lengths, out_offsets=starts, out_indices=reference)
            torch.testing.assert_close(selected.sort().values, reference.sort().values)
            expected[0:7, :257].masked_fill_(
                ~self.blocks.candidate_block_mask(candidates.request_blocks[1], 257, 8),
                -torch.inf,
            )
            expected[7:13, :19].masked_fill_(
                ~self.blocks.candidate_block_mask(candidates.request_blocks[2], 19, 8),
                -torch.inf,
            )
            selected, published = self.dense["dense_prefill_topk"](
                **args, publish_candidates=False, candidates=candidates
            )
            self.assertIsNone(published)
            self.topk(expected, lengths, out_offsets=starts, out_indices=reference)
            torch.testing.assert_close(selected.sort().values, reference.sort().values)
        self.assertEqual(self.budget["mqa_logits_row_bytes"](257), 2048)

    def backend_fixture(self, source=True, shift=0):
        rows = 13
        ids = torch.arange(rows) + shift
        q = ids[:, None, None].expand(rows, 32, 128).float()
        pos = torch.tensor(list(range(12, 19)) + list(range(3, 9)))
        req = torch.tensor([1] * 7 + [2] * 6)
        pages = torch.empty(rows, 16, dtype=torch.int32)
        raw = torch.empty_like(pages)
        core = types.SimpleNamespace(
            sparse_page_indices=lambda ratio: pages,
            sparse_raw_indices=lambda ratio: raw,
        )
        pool = types.SimpleNamespace(
            get_low_ratio_index_k_fp4=lambda layer, slots: (
                torch.empty(len(slots), 64),
                torch.empty(len(slots)),
            ),
            get_low_ratio_index_k_dequant=lambda layer, slots: torch.arange(
                len(slots)
            ).float()[:, None],
        )
        backend = types.SimpleNamespace(
            token_to_kv_pool=pool,
            forward_metadata=types.SimpleNamespace(core_metadata=core),
            req_to_token=torch.arange(3 * 512).reshape(3, 512),
            candidate_masks=None,
        )
        indexer = types.SimpleNamespace(
            is_candidate_source=source,
            uses_candidates=not source,
            index_topk=16,
            candidate_topk_blocks=2,
            candidate_block_size=8,
            queries=lambda q, freqs: q,
            head_weights=lambda x: torch.ones(rows, 32),
            scores=lambda q, k, w: self.scores(q[:, 0, 0].long(), len(k)),
        )
        layer = types.SimpleNamespace(
            compress_ratio=1, indexer=indexer, layer_id=20, freqs_cis=torch.arange(512)
        )
        batch = types.SimpleNamespace(
            seq_lens_cpu=[0, 19, 9],
            seq_lens=torch.tensor([0, 19, 9]),
            req_pool_indices=torch.tensor([0, 1, 2]),
        )
        namespace = extract(
            BACKEND,
            {
                "_low_ratio_index_topk_dense",
                "_low_ratio_index_topk_torch",
                "_mask_topk_scores",
            },
            {
                "torch": torch,
                "PrefillCandidateBlocks": self.blocks.PrefillCandidateBlocks,
                "candidate_block_mask": self.blocks.candidate_block_mask,
                "select_candidate_block_ids": self.blocks.select_candidate_block_ids,
                "dense_prefill_topk": self.dense["dense_prefill_topk"],
                "_as_int_list": lambda x: (
                    x.tolist() if isinstance(x, torch.Tensor) else list(x)
                ),
                "_TORCH_INDEXER_SCORE_BUDGET_BYTES": 1 << 30,
            },
        )

        def run(mode):
            if mode == "dense":
                return namespace["_low_ratio_index_topk_dense"](
                    backend, layer, q, q, pos, batch, torch.tensor([0, 7, 6]), [0, 7, 6]
                )
            return namespace["_low_ratio_index_topk_torch"](
                backend, layer, q, q, req, pos, batch
            )

        return backend, run, pages, raw

    def test_real_backend_dense_fallback_formats_and_empty_requests(self):
        quantizer = types.ModuleType("sglang.kernels.ops.attention.dsv4.fp4_indexer")
        quantizer.quantize_fp4_indexer_tensor = lambda q, rne: (
            q[:, :64].to(torch.int8),
            torch.zeros(q.shape[0], dtype=torch.int32),
        )
        modules = {**self.native_modules([]), quantizer.__name__: quantizer}
        with patch.dict(sys.modules, modules):
            native, native_run, native_pages, native_raw = self.backend_fixture()
            fallback, fallback_run, fallback_pages, fallback_raw = (
                self.backend_fixture()
            )
            native_run("dense")
            fallback_run("torch")
            self.assertEqual(
                [tuple(x.shape) for x in native.candidate_masks.request_blocks],
                [(0, 0), (7, 2), (6, 2)],
            )
            for a, b in zip(
                native.candidate_masks.request_blocks,
                fallback.candidate_masks.request_blocks,
            ):
                torch.testing.assert_close(a.sort().values, b.sort().values)
            torch.testing.assert_close(native_pages, fallback_pages)
            torch.testing.assert_close(native_raw, fallback_raw)
            consumer, run, pages, raw = self.backend_fixture(source=False, shift=29)
            consumer.candidate_masks = native.candidate_masks
            run("torch")
            expected, native_consumer, expected_pages, expected_raw = (
                self.backend_fixture(source=False, shift=29)
            )
            expected.candidate_masks = fallback.candidate_masks
            native_consumer("dense")
            torch.testing.assert_close(pages, expected_pages)
            torch.testing.assert_close(raw, expected_raw)
            for mode in ("dense", "torch"):
                consumer, run, _, _ = self.backend_fixture(source=False)
                consumer.candidate_masks = torch.ones(13, 19, dtype=torch.bool)
                with self.assertRaisesRegex(AssertionError, "prefill candidate blocks"):
                    run(mode)

    def test_decode_keeps_boolean_masks_and_rejects_prefill_object(self):
        capture = types.ModuleType(
            "sglang.srt.model_executor.runner_utils.capture_mode"
        )
        capture.get_capture_dsa_variant = lambda: None
        function = extract(
            BACKEND,
            {"two_level_decode_logits"},
            {"torch": torch, "select_candidate_blocks": self.reference},
        )["two_level_decode_logits"]
        logits = torch.arange(19).float().repeat(2, 1)
        lengths = torch.tensor([7, 19])
        with patch.dict(sys.modules, {capture.__name__: capture}):
            source, mask = function(
                logits,
                lengths,
                is_candidate_source=True,
                uses_candidates=False,
                topk_blocks=1,
                block_size=8,
                published=None,
            )
            self.assertTrue(torch.is_tensor(mask))
            self.assertEqual(mask.dtype, torch.bool)
            filtered, published = function(
                logits,
                lengths,
                is_candidate_source=False,
                uses_candidates=True,
                topk_blocks=1,
                block_size=8,
                published=mask,
            )
            torch.testing.assert_close(filtered, source.masked_fill(~mask, -torch.inf))
            self.assertIsNone(published)
            with self.assertRaisesRegex(AssertionError, "mask missing for decode"):
                function(
                    logits,
                    lengths,
                    is_candidate_source=False,
                    uses_candidates=True,
                    topk_blocks=1,
                    block_size=8,
                    published=self.blocks.PrefillCandidateBlocks(request_blocks=[]),
                )

    def test_real_late_tail_slices_and_restores_prefill_state(self):
        for lengths, cp in (
            ([2, 0, 0], None),
            ([1, 0, 2], types.SimpleNamespace(per_rank_actual_token=[3, 5])),
        ):
            with self.subTest(cp=cp is not None):
                requests = [
                    torch.arange(n * 2, dtype=torch.int32).reshape(n, 2)
                    for n in (5, 0, 3)
                ]
                full = self.blocks.PrefillCandidateBlocks(request_blocks=requests)
                previous_cp = object()
                batch = types.SimpleNamespace(attn_cp_metadata=previous_cp)
                core = types.SimpleNamespace(low_ratios=())
                previous_metadata = types.SimpleNamespace(core_attn_metadata=core)
                tail = types.SimpleNamespace(
                    cp_metadata=cp, local_lens_cpu=lengths, extend_seq_lens_cpu=lengths
                )
                metadata = types.SimpleNamespace(
                    core_attn_metadata=core, late_layer_tail=tail
                )
                backend = types.SimpleNamespace(
                    forward_metadata=previous_metadata,
                    tail_forward_metadata=metadata,
                    candidate_masks=full,
                    token_to_kv_pool=types.SimpleNamespace(request_window=None),
                )
                changes = []
                namespace = extract(
                    BACKEND,
                    {"enter_late_layer_tail", "exit_late_layer_tail"},
                    {
                        "PrefillCandidateBlocks": self.blocks.PrefillCandidateBlocks,
                        "get_local_dp_buffer_len": lambda: 11,
                        "set_local_dp_buffer_len": changes.append,
                    },
                )
                saved = namespace["enter_late_layer_tail"](backend, batch)
                self.assertEqual(
                    [x.shape[0] for x in backend.candidate_masks.request_blocks],
                    lengths,
                )
                self.assertEqual(
                    backend.candidate_masks.request_blocks[0].data_ptr(),
                    requests[0][5 - lengths[0] :].data_ptr(),
                )
                self.assertIs(backend.forward_metadata, metadata)
                if cp is not None:
                    self.assertIs(batch.attn_cp_metadata, cp)
                    self.assertEqual(changes, [8])
                namespace["exit_late_layer_tail"](backend, saved, batch)
                self.assertIs(backend.candidate_masks, full)
                self.assertIs(backend.forward_metadata, previous_metadata)
                self.assertIs(batch.attn_cp_metadata, previous_cp)
                self.assertEqual(changes[-1], 11)


class TestDenseTopKOracle(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.oracle = staticmethod(
            extract(
                ROOT / "tests/test_dense_prefill_gpu.py",
                {"assert_prefill_topk"},
                {"torch": torch},
            )["assert_prefill_topk"]
        )

    def check(
        self, scores, reference, actual, *, actual_scores=None, length=None, start=0
    ):
        scores = torch.tensor([scores], dtype=torch.float32)
        other = (
            scores.clone()
            if actual_scores is None
            else torch.tensor([actual_scores], dtype=torch.float32)
        )
        return self.oracle(
            scores,
            other,
            torch.tensor([reference]),
            torch.tensor([actual]),
            torch.tensor([scores.shape[1] if length is None else length]),
            torch.tensor([start]),
        )

    def test_accepts_only_correct_boundary_ties_and_underfill(self):
        for scores, reference, actual, ties in (
            ([9, 5, 5, 5, 1], [0, 1, 2], [0, 2, 3], 1),
            ([0, 0, 0, 0, 0], [0, 1, 2], [1, 3, 4], 1),
            ([9, 8, 7, 1], [0, 1, 2], [2, 1, 0], 0),
        ):
            with self.subTest(scores=scores):
                self.assertEqual(self.check(scores, reference, actual), ties)
        self.assertEqual(self.check([9, 8], [10, 11, -1], [11, 10, -1], start=10), 0)

    def test_rejects_wrong_topk_even_with_equal_cutoff_scores(self):
        scores = [9, 5, 5, 5, 1]
        for actual in ([1, 2, 3], [0, 1, 4], [0, 1, 1], [0, 1, 5], [0, 1, -1]):
            with self.subTest(actual=actual), self.assertRaises(AssertionError):
                self.check(scores, [0, 1, 2], actual)
        with self.assertRaises(AssertionError):
            self.check(scores, [1, 2, 3], [0, 1, 2])
        with self.assertRaises(AssertionError):
            self.check([9, 5, 5, -torch.inf, 0], [0, 1, 2], [0, 1, 3])
        with self.assertRaises(AssertionError):
            self.check(scores, [0, 1, 2], [0, 1, 2], actual_scores=[9, 6, 5, 5, 1])
        with self.assertRaises(AssertionError):
            self.check([9, 8, 8, 1], [0, 1, 2], [0, 1, 3])
        with self.assertRaises(AssertionError):
            self.check([9, float("nan"), 5], [0, 2], [0, 2])
        with self.assertRaises(AssertionError):
            self.check([9, 8, 100], [0, 1, -1], [0, 2, -1], length=2)


if __name__ == "__main__":
    unittest.main()
