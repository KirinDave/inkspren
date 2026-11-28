import math
import unittest
from types import SimpleNamespace

import torch
from attention import (
    EXT,
    LOG_ALPHA,
    LOG_FLOOR,
    _dynamic_conv,
    _row_attention,
    _tau,
    attention,
)


class FakeWeights:
    def __init__(self):
        self.calls = []

    def __call__(self, name):
        if name.endswith(("k_conv.weight", "v_conv.weight")):
            return torch.zeros(1024, 4)
        if name.endswith("q_clip.weight"):
            return torch.ones(24, 128)
        if name.endswith("rel_clip.weight"):
            return torch.ones(24, 16)
        if name.endswith("rel_bias.weight"):
            return torch.zeros(1024, 16)
        raise AssertionError(name)

    def linear(self, x, name):
        self.calls.append((name, x))
        if name.endswith("attn_q.weight"):
            return x[:, :128].repeat(1, 24)
        if name.endswith("attn_gate.weight"):
            return x[:, :1].expand(-1, 3072)
        if name.endswith(("attn_k.weight", "attn_v.weight")):
            return x[:, :1024]
        if name.endswith("attn_rel.weight"):
            return x[:, :16].repeat(1, 24)
        if name.endswith("attn_sink_proj.weight"):
            return x[:, :1].expand(-1, 24)
        if name.endswith(("attn_k_conv_proj.weight", "attn_v_conv_proj.weight")):
            return x[:, :1].expand(-1, 32) * 0
        if name.endswith("attn_output.weight"):
            return x[:, :2304]
        raise AssertionError(name)


def row_map(ticks, past, keys=None):
    ticks = torch.tensor(ticks, dtype=torch.long)
    count = len(ticks)
    return SimpleNamespace(
        ticks=ticks,
        past=torch.tensor(past, dtype=torch.long),
        keys=torch.arange(count, dtype=torch.long)
        if keys is None
        else torch.tensor(keys),
        prev=torch.full((count, 3), count, dtype=torch.long),
    )


class AttentionTest(unittest.TestCase):
    def test_native_tau_uses_compact_past_count(self):
        past = torch.tensor([0, 8191, 8192, 16383], dtype=torch.long)
        expected = 1 + LOG_ALPHA * torch.log(
            torch.clamp((past.float() + 1) / LOG_FLOOR, min=1)
        )
        self.assertTrue(torch.allclose(_tau(past, False), expected))
        self.assertTrue(torch.equal(_tau(past, True), torch.ones(4)))

    def test_dynamic_coefficients_are_current_to_oldest(self):
        x = torch.arange(1.0, 5.0).view(4, 1, 1)
        prev = torch.tensor([[4, 4, 4], [4, 4, 0], [4, 0, 1], [0, 1, 2]])
        coefficients = torch.zeros(4, 1, 4)
        coefficients[3, 0] = torch.tensor([1.0, 10.0, 100.0, 1000.0])
        result = _dynamic_conv(x, coefficients, prev)
        self.assertEqual(result[3, 0, 0].item(), 4 + 10 * 3 + 100 * 2 + 1000)

    def test_virtual_sink_is_in_denominator_with_zero_value(self):
        q = torch.zeros(24, 128)
        rel = torch.zeros(24, 16)
        sink = torch.full((24,), math.log(3))
        self_k = torch.zeros(8, 128)
        self_v = torch.ones(8, 128)
        out = _row_attention(
            q,
            rel,
            sink,
            self_k,
            self_v,
            torch.empty(0, 8, 128),
            torch.empty(0, 8, 128),
            torch.empty(0, dtype=torch.long),
            torch.zeros(1024, 16),
        )
        self.assertTrue(torch.allclose(out, torch.full_like(out, 0.25)))

    def test_full_layer_routes_three_inputs_and_backpropagates(self):
        generator = torch.Generator().manual_seed(7)
        inputs = tuple(
            torch.randn(2, 2304, generator=generator, requires_grad=True)
            for _ in range(3)
        )
        weights = FakeWeights()
        result = attention(weights, 23, inputs, row_map([0, 1], [0, 1]))
        self.assertEqual(result.shape, (2, 2304))
        calls = dict(weights.calls)
        self.assertEqual(calls["blk.23.attn_q.weight"].data_ptr(), inputs[0].data_ptr())
        self.assertEqual(calls["blk.23.attn_k.weight"].data_ptr(), inputs[1].data_ptr())
        self.assertEqual(calls["blk.23.attn_v.weight"].data_ptr(), inputs[2].data_ptr())
        result.square().mean().backward()
        for value in inputs:
            self.assertIsNotNone(value.grad)
            self.assertTrue(torch.isfinite(value.grad).all())

    def test_swa_uses_q_input_for_all_projections(self):
        inputs = tuple(torch.randn(1, 2304) for _ in range(3))
        weights = FakeWeights()
        attention(weights, 18, inputs, row_map([0], [0]))
        calls = dict(weights.calls)
        for projection in ("q", "gate", "rel", "sink_proj", "k", "v"):
            name = f"blk.18.attn_{projection}.weight"
            self.assertEqual(calls[name].data_ptr(), inputs[0].data_ptr())

    def test_same_tick_rows_only_see_their_own_fp32_value(self):
        generator = torch.Generator().manual_seed(11)
        q = torch.randn(2, 2304, generator=generator)
        k = torch.randn(2, 2304, generator=generator)
        v = torch.randn(2, 2304, generator=generator)
        rows = row_map([0, 0], [0, 0])
        before = attention(FakeWeights(), 23, (q, k, v), rows)
        changed = v.clone()
        changed[0, :1024] = torch.randn(1024, generator=generator) * 20
        after = attention(FakeWeights(), 23, (q, k, changed), rows)
        self.assertTrue(torch.equal(after[1], before[1]))

    def test_swa_excludes_a_key_at_exact_window_extent(self):
        generator = torch.Generator().manual_seed(13)
        x = torch.randn(2, 2304, generator=generator)
        rows = row_map([0, EXT], [0, 1])
        before = attention(FakeWeights(), 18, (x, x, x), rows)
        changed = x.clone()
        changed[0, :1024] = torch.randn(1024, generator=generator) * 20
        after = attention(FakeWeights(), 18, (changed, changed, changed), rows)
        self.assertTrue(torch.equal(after[1], before[1]))

    def test_rejects_non_coda_layer(self):
        x = torch.zeros(1, 2304)
        with self.assertRaisesRegex(ValueError, "18..23"):
            attention(FakeWeights(), 17, (x, x, x), row_map([0], [0]))


if __name__ == "__main__":
    unittest.main()
