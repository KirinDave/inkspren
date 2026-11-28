import argparse
import io
import json
import sys
import tempfile
import unittest
import weakref
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import train
from compare_runs import same_episodes
from residency import Residency


class EpisodeTests(unittest.TestCase):
    def test_routed_dispatch_default_does_not_change_unmanaged_or_staged_paths(self):
        for fused, budget, cache, expected in (
            (True, 8192, 4, "auto"),
            (True, 256, 4, "auto"),
            (True, None, 4, "serial"),
            (False, 8192, 4, "serial"),
            (True, 8192, 0, "serial"),
        ):
            options = {"fused": fused, "device_budget_mib": budget, "cache_gib": cache}
            self.assertEqual(train.routed_dispatch(None, **options), expected)
            for override in ("serial", "grouped", "auto"):
                self.assertEqual(train.routed_dispatch(override, **options), override)

    def test_order_and_step_counts(self):
        p = argparse.ArgumentParser()
        source, traces = [Path("a"), Path("b")], [Path("A"), Path("B")]
        self.assertEqual(
            train.episode_schedule(p, source, traces, [1, 2]),
            (
                train.Episode(source[0], traces[0], 1),
                train.Episode(source[1], traces[1], 2),
            ),
        )
        self.assertEqual(
            [e.steps for e in train.episode_schedule(p, source, traces, None)], [2, 2]
        )
        with redirect_stderr(io.StringIO()):
            for args in ((source, traces[:1], None), (source, traces, [1, 2, 3])):
                with self.assertRaises(SystemExit):
                    train.episode_schedule(p, *args)

    def test_comparator_checks_sequence_not_absolute_paths(self):
        left = {
            "episode_sequence": [
                {"episode": "/left/a", "trace_manifest_sha256": "a", "steps": 1},
                {"episode": "/left/b", "trace_manifest_sha256": "b", "steps": 2},
            ]
        }
        right = {
            "episode_sequence": [
                {**e, "episode": e["episode"].replace("left", "right")}
                for e in left["episode_sequence"]
            ]
        }
        self.assertTrue(same_episodes(left, right))
        self.assertFalse(same_episodes(left, {}))
        right["episode_sequence"].reverse()
        self.assertFalse(same_episodes(left, right))

    def test_changed_episodes_match_uninterrupted_adamw(self):
        class Adapter(torch.nn.Module):
            def __init__(self, *_):
                super().__init__()
                self.a = torch.nn.Parameter(torch.tensor([0.5]))
                self.b = torch.nn.Parameter(torch.tensor([0.0]))

            def forward(self, x):
                return x * self.a * self.b

        class Rows(SimpleNamespace):
            def to(self, _):
                return self

        cut_refs, graph_refs, events = [], [], []

        def load(source, *_):
            self.assertTrue(all(r() is None for r in cut_refs + graph_refs))
            x, target = (1.0, 1.0) if source.name == "a.jsonl" else (2.0, -2.0)
            events.append(source.name)
            rows = Rows(tokens=[1], ticks=[0], targets=torch.tensor([target]), keys=[0])
            raw = torch.tensor([x])
            cut_refs.append(weakref.ref(raw))
            return rows, {"raw_wo": raw}, {"stages": {}}, ()

        def forward(_, rows, cut, adapter, _attention):
            self.assertTrue(all(r() is None for r in graph_refs))
            features = adapter(cut["raw_wo"])
            graph_refs.append(weakref.ref(features))
            return features

        failed = False

        def criterion(features, rows, *_):
            nonlocal failed
            objective = (features - rows.targets).square().mean()
            graph_refs.append(weakref.ref(objective))
            if not failed and rows.targets.item() == -2:
                failed = True
                raise torch.OutOfMemoryError("injected on the first B attempt")
            return objective

        def dataset_parity(_, _rows, cut, _native, zero, _readout):
            self.assertEqual(zero(cut["raw_wo"]).item(), 0.0)
            return {"max_raw_logit_error": 0, "states": {}}

        def export(_readout, out, *, a, b, **_):
            self.assertTrue(all(r() is None for r in cut_refs + graph_refs))
            events.append("export")
            out.write_text(json.dumps([float(a[0]), float(b[0])]))

        expected = Adapter()
        opt = torch.optim.AdamW(expected.parameters(), lr=1e-3, weight_decay=0)
        expected_steps = []
        for x, target in ((1.0, 1.0), (2.0, -2.0), (2.0, -2.0)):
            opt.zero_grad(set_to_none=True)
            value = (expected(torch.tensor([x])) - target).square().mean()
            value.backward()
            opt.step()
            expected_steps.append(
                [(p.detach().clone(), p.grad.clone()) for p in expected.parameters()]
            )

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            out = root / "out"
            argv = [
                "train.py",
                "--out",
                str(out),
                "--model",
                "model",
                "--readout",
                "readout",
                "--ggml-library",
                "lib",
                "--ggml-sha256",
                "digest",
            ]
            for name, steps in (("a", 1), ("b", 2)):
                source, trace = root / f"{name}.jsonl", root / name
                source.write_text(name)
                trace.mkdir()
                (trace / "manifest.json").write_text(name)
                argv += [
                    "--episode",
                    str(source),
                    "--trace",
                    str(trace),
                    "--steps",
                    str(steps),
                ]
            planner = Residency("cpu", 1024)
            store = SimpleNamespace(
                device=planner.device, counters=planner.counters, residency=planner
            )
            with (
                patch.object(sys, "argv", argv),
                patch.object(planner, "_live", return_value=0),
                patch.object(
                    torch.cuda,
                    "get_rng_state",
                    return_value=torch.empty(0, dtype=torch.uint8),
                ),
                patch.object(torch.cuda, "set_rng_state"),
                patch.object(torch.cuda, "synchronize"),
                patch.object(torch.cuda, "empty_cache"),
                patch.object(train.torch, "set_num_threads"),
                patch.object(train.torch, "set_num_interop_threads"),
                patch.object(train, "Weights") as reader,
                patch.object(train, "Store", return_value=store) as opened,
                patch.object(train, "load_trace", load),
                patch.object(train, "LateWo", Adapter),
                patch.object(train, "zero_gate", dataset_parity),
                patch.object(train, "suffix", forward),
                patch.object(train, "loss", criterion),
                patch.object(train, "export_imsa", export),
            ):
                train.main()
            reader.assert_called_once()
            opened.assert_called_once()
            self.assertEqual(planner.retry_count, 1)
            self.assertEqual(events, ["a.jsonl", "b.jsonl", "export"])
            self.assertEqual(
                [r["episode"] for r in json.loads((out / "updates.json").read_text())],
                [0, 1, 1],
            )
            for i, step in enumerate(expected_steps):
                stored = torch.load(out / f"step-{i}.pt", weights_only=True)
                for name, (value, grad) in zip(("a", "b"), step, strict=True):
                    torch.testing.assert_close(
                        stored[name]["value"], value, atol=0, rtol=0
                    )
                    torch.testing.assert_close(
                        stored[name]["gradient"], grad, atol=0, rtol=0
                    )
            self.assertEqual(
                json.loads((out / "trained.imsa").read_text()),
                [p.item() for p in expected.parameters()],
            )
