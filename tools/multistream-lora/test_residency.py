import gc
import unittest
from unittest.mock import patch

import torch
from residency import Residency


class ResidencyTest(unittest.TestCase):
    def test_head_claim_and_required_have_one_allocator_budget(self):
        planner = Residency("cuda:0", 1000)
        live = 880

        def trim(want):
            nonlocal live
            live -= min(120, want)

        planner.bind_store(trim, lambda: None, lambda: min(120, live))
        with patch.object(planner, "_live", side_effect=lambda: live):
            lease = planner.try_retain(200)
            self.assertIsNotNone(lease)
            self.assertEqual(live, 800)
            live += 200
            # The previous lease's allocation is already included in live.
            self.assertIsNotNone(planner.try_retain(100))
            self.assertIsNone(planner.try_retain(1100))
            planner.prepare_required(2000)
            self.assertEqual(planner.required_peak, 2000)
            self.assertEqual(planner.head_bytes, 200)
            del lease
            gc.collect()
            self.assertEqual(planner.head_bytes, 0)

    def test_saved_tensor_budget_preserves_gradient(self):
        x = torch.arange(24.0, requires_grad=True).reshape(4, 6).T
        p = Residency("cpu", 0, saved_host_bytes=96)
        with patch.object(p, "_live", return_value=100):
            with torch.autograd.graph.saved_tensors_hooks(p._pack, p._unpack):
                out = (x * x).sum()
            self.assertEqual(p.saved_bytes, 96)
            self.assertEqual(p.saved_full_bytes, 96)
            (dx,) = torch.autograd.grad(out, x)
        torch.testing.assert_close(dx, 2 * x, rtol=0, atol=0)
        self.assertEqual(p.saved_bytes, 0)
        self.assertEqual(p.saved_d2h, p.saved_h2d)

    def test_failed_gradient_attempt_replays_rng_not_update(self):
        p = Residency("cuda:0", 1024)
        value = torch.nn.Parameter(torch.zeros(3))
        opt = torch.optim.AdamW([value], lr=0.01)
        seen = []

        def compute():
            sample = torch.rand_like(value)
            seen.append(sample)
            (value * sample).sum().backward()
            if len(seen) == 1:
                raise torch.OutOfMemoryError("injected on CPU; no allocation failure")
            return sample

        with (
            patch.object(
                torch.cuda,
                "get_rng_state",
                return_value=torch.zeros(1, dtype=torch.uint8),
            ),
            patch.object(torch.cuda, "set_rng_state") as restore,
            patch.object(torch.cuda, "synchronize"),
            patch.object(torch.cuda, "empty_cache"),
        ):
            p.run_attempt(opt, compute)
        self.assertEqual(len(seen), 2)
        torch.testing.assert_close(seen[0], seen[1], rtol=0, atol=0)
        torch.testing.assert_close(value.grad, seen[0], rtol=0, atol=0)
        self.assertEqual(len(opt.state), 0)
        restore.assert_called_once()
        self.assertEqual(p.retry_count, 1)
        opt.step()
        self.assertEqual(opt.state[value]["step"].item(), 1)


if __name__ == "__main__":
    unittest.main()
