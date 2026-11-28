"""Full-vocabulary softcap/adjoint regression without model or GPU setup."""

import gc
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from objective import loss
from rows import SILENCE, VOCAB


class Lease:
    def __init__(self, residency, size):
        self.residency = residency
        self.size = size
        residency.live += size

    def close(self):
        self.residency.live -= self.size
        self.size = 0

    def __del__(self):
        self.close()


class Residency:
    def __init__(self, *, allow):
        self.allow = allow
        self.requests = []
        self.live = 0

    def try_retain(self, size):
        self.requests.append(size)
        return Lease(self, size) if self.allow else None


class ReadoutStore:
    def __init__(self, weight, residency):
        self.weight = weight
        self.residency = residency
        self.projections = self.adjoints = 0

    def head_matrix(self, ids):
        return self.weight[ids.start : ids.stop]

    def project(self, x, weight):
        self.projections += 1
        return F.linear(x, weight)

    def input_grad(self, dy, weight):
        self.adjoints += 1
        return dy @ weight


class ObjectiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        rng = torch.Generator().manual_seed(7642)
        cls.weight = torch.randn(VOCAB, 5, generator=rng) * 2.0
        cls.weight[128, 0] = 200.0
        cls.rows = SimpleNamespace(
            supervised=torch.tensor([0, 2, 4, 5, 6]),
            channels=torch.tensor([3, 0, 4, 1, 3, 5, 6]),
            targets=torch.tensor([0, 2047, 2048, SILENCE, VOCAB - 1]),
        )
        cls.operands = [
            torch.randn(shape, generator=rng) for shape in ((7, 5), (7, 5), (5,), (1,))
        ]

    def operands_with_grad(self):
        return [v.clone().requires_grad_() for v in self.operands]

    def reference(self):
        x, channel, delta, bias = self.operands_with_grad()
        rows = self.rows.supervised
        features = x[rows] + channel[self.rows.channels[rows]]
        rounded = features.half().float().detach() + (features - features.detach())
        raw = F.linear(rounded, self.weight)
        raw[:, SILENCE] += features @ delta + bias
        ce = F.cross_entropy(30.0 * (raw.double() / 30.0).tanh(), self.rows.targets)
        grads = torch.autograd.grad(1.25 * ce, (x, channel, delta, bias))
        return ce.detach(), grads

    def legacy_x(self):
        x, channel, delta, bias = self.operands
        supervised = self.rows.supervised
        features = x[supervised] + channel[self.rows.channels[supervised]]
        rounded = features.half().float()
        lse = rounded.new_full((len(rounded),), -torch.inf)
        labelled = rounded.new_empty(len(rounded))
        chunks = []
        for first in range(0, VOCAB, 2048):
            end = min(first + 2048, VOCAB)
            w = self.weight[first:end]
            raw = F.linear(rounded, w)
            special = first <= SILENCE < end
            if special:
                raw[:, SILENCE - first] += features @ delta + bias
            capped = (raw / 30.0).tanh()
            logits = 30.0 * capped
            lse = torch.logaddexp(lse, logits.logsumexp(dim=1))
            rows = (
                ((first <= self.rows.targets) & (self.rows.targets < end))
                .nonzero()
                .flatten()
            )
            cols = self.rows.targets[rows] - first
            labelled[rows] = logits[rows, cols]
            chunks.append((first, w, rows, cols, special, capped))
        dx = torch.zeros_like(rounded)
        for first, w, rows, cols, special, capped in chunks:
            dl = (30.0 * capped - lse[:, None]).exp()
            dl[rows, cols] -= 1
            dl = dl * (1 - capped.square())
            dx += dl @ w
            if special:
                dx += dl[:, SILENCE - first, None] * delta
        result = torch.zeros_like(x)
        result[supervised] = dx * (1.25 / len(dx))
        return (lse - labelled).mean(), result

    def test_full_vocabulary_modes_match_and_preserve_all_gradients(self):
        expected_loss, expected_grads = self.reference()
        legacy_loss, legacy_grad = self.legacy_x()
        observations = []
        for allowed in (False, True):
            with self.subTest(retained=allowed):
                policy = Residency(allow=allowed)
                store = ReadoutStore(self.weight, policy)
                x, channel, delta, bias = self.operands_with_grad()
                with patch.object(
                    torch.Tensor,
                    "nonzero",
                    side_effect=AssertionError("dynamic target gather"),
                ):
                    value = loss(x, self.rows, store, (channel, delta, bias))
                    grad = torch.autograd.grad(1.25 * value, (x, channel, delta, bias))
                chunks = math.ceil(VOCAB / 2048)
                expected_size = 4 * len(self.rows.targets) * VOCAB
                self.assertEqual(policy.requests, [expected_size])
                self.assertEqual(policy.live, expected_size if allowed else 0)
                self.assertEqual(store.projections, chunks * (1 if allowed else 2))
                self.assertEqual(store.adjoints, chunks)
                torch.testing.assert_close(
                    value.double(), expected_loss, atol=1e-5, rtol=1e-6
                )
                torch.testing.assert_close(value, legacy_loss, atol=0, rtol=0)
                torch.testing.assert_close(grad[0], legacy_grad, atol=0, rtol=0)
                for i, (result, expected) in enumerate(
                    zip(grad, expected_grads, strict=True)
                ):
                    # Chunked FP32 reductions differ from the full FP64 softmax/adjoint.
                    tol = 3e-4 if i <= 1 else 1e-6
                    torch.testing.assert_close(result, expected, atol=tol, rtol=1e-5)
                observations.append((value.detach(), *grad))
                del value
                self.assertEqual(policy.live, 0)
        for fallback, retained in zip(*observations, strict=True):
            torch.testing.assert_close(fallback, retained, atol=0, rtol=0)

    def test_optional_tape_oom_rolls_back_only_its_lease(self):
        policy = Residency(allow=True)
        store = ReadoutStore(self.weight, policy)
        x, channel, delta, bias = self.operands_with_grad()
        with patch.object(
            torch.Tensor, "new_empty", side_effect=torch.OutOfMemoryError
        ):
            value = loss(x, self.rows, store, (channel, delta, bias))
        value.backward()
        self.assertEqual(policy.live, 0)
        self.assertEqual(store.projections, 2 * math.ceil(VOCAB / 2048))
        self.assertTrue(x.grad.isfinite().all())

    def test_abandoned_and_no_grad_loss_do_not_leak_leases(self):
        policy = Residency(allow=True)
        store = ReadoutStore(self.weight, policy)
        x, channel, delta, bias = self.operands_with_grad()
        value = loss(x, self.rows, store, (channel, delta, bias))
        self.assertGreater(policy.live, 0)
        del value
        gc.collect()
        self.assertEqual(policy.live, 0)
        with torch.no_grad():
            loss(x, self.rows, store, (channel, delta, bias))
        self.assertEqual(len(policy.requests), 1)


if __name__ == "__main__":
    unittest.main()
