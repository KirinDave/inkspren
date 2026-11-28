import unittest
from unittest.mock import patch

import torch
from grouped_store import GroupedPackedStore
from routed_training import GroupedRoutes, _GroupRows, routed_projections
from suffix import routed_ffn


class ToyWeights:
    def __init__(self):
        rng = torch.Generator().manual_seed(221)

        def samples(*dims):
            return torch.randn(*dims, generator=rng, dtype=torch.float64) / 4

        self.values = {
            "gate_inp.weight": samples(12, 5),
            "exp_probs_b.bias": samples(12),
            "gate_up_exps.weight": samples(12, 8, 5),
            "down_exps.weight": samples(12, 5, 4),
            "gate_up_exps.scale": samples(12) + 0.75,
            "down_exps.scale": samples(12) + 0.75,
        }

    def __call__(self, name):
        return self.values[name.split(".", 2)[2].removeprefix("ffn_")]

    def linear(self, x, name, expert=None):
        weight = self(name)
        return x @ (weight if expert is None else weight[expert]).T


class TiledToyWeights(ToyWeights):
    def project_expert_tiles(self, x, name, routes, *, adjoint):
        # Independent CPU stand-in for the native tile ABI, not a training fallback.
        weights = self(name)
        y = x.new_empty(x.shape[0], weights.shape[2 if adjoint else 1])
        for expert, first, count in routes.tiles.tolist():
            end = first + count
            if first < end:
                matrix = weights[expert]
                y[first:end] = x[first:end] @ (matrix if adjoint else matrix.T)
        return y


class RoutedTraining(unittest.TestCase):
    def test_group_order_and_ragged_tiles(self):
        rng = torch.Generator().manual_seed(73)
        for n in (0, 1, 7, 8, 15, 16, 17, 63, 322):
            for count in (1, 6, 128):
                ids = torch.randint(count, (n, 8), generator=rng)
                routes = GroupedRoutes.build(ids, count)
                flat = ids.reshape(-1).tolist()
                want = sorted(range(len(flat)), key=flat.__getitem__)
                self.assertEqual(routes.assignment.tolist(), want)
                self.assertEqual(routes.experts.tolist(), [flat[i] for i in want])
                self.assertEqual(
                    routes.assignment[routes.inverse].tolist(), list(range(len(flat)))
                )
                visited = []
                for expert, lo, width in routes.tiles.tolist():
                    hi = lo + width
                    self.assertTrue(0 <= hi - lo <= 16)
                    if hi > lo:
                        self.assertTrue(
                            all(flat[want[i]] == expert for i in range(lo, hi))
                        )
                        visited.extend(range(lo, hi))
                self.assertEqual(visited, list(range(len(flat))))

    def test_group_adjoint_accumulates_in_original_slot_order(self):
        routes = GroupedRoutes.build(torch.tensor([[2, 1, 0], [0, 2, 1]]), 3)
        x = torch.ones(2, 1, requires_grad=True)
        coeff = torch.tensor([1e20, -1e20, 1.0, -1e20, 1e20, 2.0]).view(6, 1)
        y = _GroupRows.apply(x, routes)
        (grad,) = torch.autograd.grad(y, (x,), coeff[routes.assignment])
        torch.testing.assert_close(grad, torch.tensor([[1.0], [2.0]]), rtol=0, atol=0)

    def test_auto_does_not_promote_scan_or_trim_unrelated_entries(self):
        from collections import OrderedDict
        from types import SimpleNamespace

        class TestStore(GroupedPackedStore):
            def __init__(self):
                with patch("packed_store.Module", return_value=None):
                    super().__init__(None, "cpu", 128, None, automatic=True)
                self.reader = SimpleNamespace(
                    packed_tensor=lambda name: (0, bytes(48), (3, 2, 2))
                )
                self.cache = OrderedDict(
                    {("other", None): torch.empty(64, dtype=torch.uint8)}
                )
                self.cache_bytes = 64

            def _upload(self, raw, dest):
                self.uploaded += len(raw)

        store = TestStore()
        prefix = "blk.1.ffn"
        gu, down = (f"{prefix}_{bank}_exps.weight" for bank in ("gate_up", "down"))
        self.assertFalse(store.prefer_grouped(prefix, 4))
        self.assertIsNone(store._try_bank(gu, bytes(48), 3, adjoint=True))
        self.assertTrue(store.prefer_grouped(prefix, 4))
        self.assertIsNotNone(store._try_bank(gu, bytes(48), 3, adjoint=False))
        self.assertIsNotNone(store._try_bank(gu, bytes(48), 3, adjoint=True))
        self.assertIsNone(store._try_bank(down, bytes(48), 3, adjoint=False))
        self.assertEqual(store.uploaded, 48)
        self.assertEqual(store.cache_bytes, 112)
        self.assertIn(("other", None), store.cache)
        store._evict((gu, None))
        self.assertEqual(store.grouped_bank_evictions, 1)
        self.assertNotIn(gu, store._reusable)
        self.assertIsNone(store._try_bank(gu, bytes(48), 3, adjoint=False))
        self.assertEqual(store.uploaded, 48)

    def test_denied_bank_falls_back_in_grouped_order_both_directions(self):
        class Fallback(GroupedPackedStore):
            def __init__(self):
                self.calls = []

            def matrix(self, name, expert):
                self.calls.append((name, expert))
                return torch.arange(6, dtype=torch.float32).reshape(2, 3) + expert

            def project(self, x, weight):
                return x @ weight.T

            def input_grad(self, dy, weight):
                return dy @ weight

        ids = torch.tensor([[2, 0], [0, 2], [2, 0]])
        routes = GroupedRoutes.build(ids, 4)
        for adjoint in (False, True):
            store = Fallback()
            inputs, outputs = (2, 3) if adjoint else (3, 2)
            x = torch.arange(6 * inputs, dtype=torch.float32).view(6, inputs)
            output = x.new_empty(6, outputs)
            store._project_slices(x, "w", routes.bounds, output, adjoint=adjoint)
            self.assertEqual(store.calls, [("w", 0), ("w", 2)])
            expected = []
            for row, expert in zip(x, routes.experts.tolist(), strict=True):
                weight = store.matrix("w", expert)
                expected.append(row @ (weight if adjoint else weight.T))
            torch.testing.assert_close(output, torch.stack(expected), atol=0, rtol=0)

    def test_paired_router_loss_and_activation_gradient(self):
        for layer in (0, 20):
            source = torch.linspace(-1, 1, 17 * 5, dtype=torch.float64).reshape(17, 5)
            x = source.clone().requires_grad_()
            z = source.clone().requires_grad_()
            expected = routed_ffn(ToyWeights(), layer, x)
            result = routed_ffn(TiledToyWeights(), layer, z)
            torch.testing.assert_close(result, expected, atol=1e-14, rtol=1e-13)
            (dx,) = torch.autograd.grad(expected.square().sum(), (x,))
            (dz,) = torch.autograd.grad(result.square().sum(), (z,))
            torch.testing.assert_close(dx, dz, atol=1e-14, rtol=1e-13)

    def test_coefficients_receive_direct_gradients(self):
        store = TiledToyWeights()
        ids = torch.tensor([[0, 1], [2, 3]])
        x = torch.ones(2, 5, dtype=torch.float64).requires_grad_()
        coeff = torch.ones(2, 2, dtype=torch.float64).requires_grad_()
        y = routed_projections(
            store, "blk.20.ffn", x, ids, coeff, 12, None, None, lambda z: z[:, :4]
        )
        (observed,) = torch.autograd.grad(y.sum(), (coeff,))
        expected = torch.stack(
            [
                torch.stack(
                    [
                        (
                            store.linear(
                                store.linear(x[i], "blk.20.ffn_gate_up_exps.weight", e)[
                                    :4
                                ],
                                "blk.20.ffn_down_exps.weight",
                                e,
                            )
                        ).sum()
                        for e in row
                    ]
                )
                for i, row in enumerate(ids.tolist())
            ]
        )
        torch.testing.assert_close(observed, expected, atol=1e-14, rtol=1e-13)
