"""Inkling2 MTP rotary positions at the serving context boundary."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn

from sglang.srt.managers.schedule_batch import Req
from sglang.srt.models.dflash import DFlashDraftModel
from sglang.srt.models.inkling2_mtp import Inkling2ForConditionalGenerationMTP
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_CONTEXT, _ROPE_ROWS, _WIDTH = 14, 16, 8
_PREFIXES = (_CONTEXT - 8, _CONTEXT - 1, _ROPE_ROWS - 1)
_ROWS = len(_PREFIXES) * _WIDTH


class TestInkling2MTPPositions(CustomTestCase):
    def setUp(self):
        super().setUp()
        model = Inkling2ForConditionalGenerationMTP.__new__(
            Inkling2ForConditionalGenerationMTP
        )
        nn.Module.__init__(model)
        model.config = SimpleNamespace(
            hidden_size=1, max_position_embeddings=_ROPE_ROWS
        )
        model.block_size = _WIDTH
        model.num_context_features = 1
        model._f_rnn_buf = torch.zeros(len(_PREFIXES), 1)
        model.forward_embed = lambda ids: ids[:, None]
        model._mix_norm = lambda targets, *_: targets.view(_ROWS, 1)
        self.model = model
        self.positions = (
            torch.tensor(_PREFIXES)[:, None] + torch.arange(_WIDTH)
        ).flatten()
        self.table = torch.arange(_ROPE_ROWS)
        self.expected = torch.tensor(
            [
                6,
                7,
                8,
                9,
                10,
                11,
                12,
                13,
                13,
                14,
                15,
                15,
                15,
                15,
                15,
                15,
                15,
                15,
                15,
                15,
                15,
                15,
                15,
                15,
            ]
        ).view(-1, _WIDTH)

    def test_draft_forward_can_read_every_rope_row(self):
        def lookup(_model, _ids, positions, *_args, **_kwargs):
            return self.table.index_select(0, positions)

        with patch.object(DFlashDraftModel, "forward", side_effect=lookup):
            result = self.model(
                torch.zeros(_ROWS, dtype=torch.int64),
                self.positions,
                SimpleNamespace(req_pool_indices=torch.arange(len(_PREFIXES))),
            )
        torch.testing.assert_close(result.view(-1, _WIDTH), self.expected)

    def test_verify_kv_keeps_per_column_write_slots(self):
        project = Mock(return_value=(torch.zeros(_ROWS, 2), None))
        project.weight = torch.empty(1)
        attn = SimpleNamespace(
            kv_proj_ctx=project,
            kv_size=1,
            head_dim=1,
            k_norm_ctx=nn.Identity(),
            apply_k_rope=lambda pos, _k: self.table.index_select(0, pos).view(-1, 1),
            num_kv_heads=1,
            attn=SimpleNamespace(layer_id=0, k_scale=None, v_scale=None),
        )
        self.model.layers = [SimpleNamespace(self_attn=attn, dflare_norm=None)]
        store_prefix = Mock()
        pool = SimpleNamespace(
            layer_router=SimpleNamespace(
                layer=lambda _: SimpleNamespace(store_prefix=store_prefix),
            )
        )
        slots = torch.arange(_ROWS).view(-1, _WIDTH)
        lens = torch.tensor([8, 1, 1])
        with patch(
            "sglang.srt.models.inkling2_mtp.layer_window_locs", return_value=None
        ):
            self.model.write_target_hidden_kv(
                target_hidden=torch.zeros(_ROWS, 1),
                pool=pool,
                positions=self.positions,
                cache_loc=slots.flatten(),
                cache_loc_2d=slots,
                commit_lens=lens,
            )
        _, loc, accepted_lens, keys, *_ = store_prefix.call_args.args
        torch.testing.assert_close(keys.view(-1, _WIDTH), self.expected)
        self.assertIs(accepted_lens, lens)
        torch.testing.assert_close(loc.loc, slots)

    def test_public_output_does_not_include_overaccepted_tail(self):
        for prefix, context in [(6, 14), (13, 14), (15, 16)]:
            with self.subTest(prefix=prefix, context=context):
                remaining = context - prefix
                sampling = SamplingParams(max_new_tokens=remaining, ignore_eos=True)
                sampling.normalize(tokenizer=None)
                req = Req(
                    rid="boundary",
                    origin_input_text="",
                    origin_input_ids=array("q", [0] * prefix),
                    sampling_params=sampling,
                    vocab_size=128,
                )
                req.output_ids.extend([5] * _WIDTH)
                req.update_finish_state(_WIDTH)
                self.assertEqual(len(req.output_ids_through_stop), remaining)


if __name__ == "__main__":
    unittest.main()
