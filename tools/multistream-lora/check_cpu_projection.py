"""Compare real CPU SIMD round trips with cold and retained packed GPU projection."""

import argparse
import json
import time
from functools import partial
from pathlib import Path
from statistics import median

import torch
from cpu_projection import CpuProjection
from packed_store import PackedStore
from weights import Weights

CASES = (
    ("controller", "blk.17.loop_ffn_ctrl_gain.weight", None, 1),
    ("controller", "blk.17.loop_ffn_ctrl_forget.weight", None, 4),
    ("expert", "blk.17.ffn_gate_up_exps.weight", 17, 1),
    ("expert", "blk.17.ffn_down_exps.weight", 63, 1),
)


def compare(cold, hot, reader, case):
    group, name, index, rows = case
    cpu = CpuProjection(reader, group)
    ref = torch.from_numpy(reader.tensor(name, index).copy()).double()
    torch.manual_seed(164)
    x = (torch.randn(rows, ref.shape[1]) / ref.shape[1] ** 0.5).to(hot.device)
    dy = (torch.randn(rows, ref.shape[0]) / ref.shape[0] ** 0.5).to(hot.device)
    assert cpu.wants(x, name, index)
    for what, operand, expected, adjoint in (
        ("forward", x, x.cpu().double() @ ref.T, False),
        ("adjoint", dy, dy.cpu().double() @ ref, True),
    ):

        def gpu(store, source, use_adjoint):
            weight = store.matrix(name, index)
            return (
                store.input_grad(source, weight)
                if use_adjoint
                else store.project(source, weight)
            )

        arms = {
            "gpu-cold": partial(gpu, cold, operand, adjoint),
            "gpu-hot": partial(gpu, hot, operand, adjoint),
            "cpu-roundtrip": partial(
                cpu.project, cold, operand, name, index, adjoint=adjoint
            ),
        }
        names = list(arms)
        for func in arms.values():
            # Warm the library/allocator, not the application cache in the cold arm.
            actual = func().cpu().double()
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
        before = {
            n: s.counters()
            for n, s in (("gpu-cold", cold), ("gpu-hot", hot), ("cpu-roundtrip", cpu))
        }
        trials = {n: [] for n in names}
        for i in range(9):
            for name_a in names[i % 3 :] + names[: i % 3]:
                torch.cuda.synchronize(hot.device)
                t = time.monotonic_ns()
                result = arms[name_a]()
                torch.cuda.synchronize(hot.device)
                trials[name_a].append((time.monotonic_ns() - t) / 1e6)
                del result
        delta = {
            n: {k: v - before[n][k] for k, v in s.counters().items()}
            for n, s in (("gpu-cold", cold), ("gpu-hot", hot), ("cpu-roundtrip", cpu))
        }
        print(
            json.dumps(
                {
                    "group": group,
                    "matrix": name,
                    "expert": index,
                    "rows": rows,
                    "op": what,
                    "ms": trials,
                    "median_ms": {n: median(v) for n, v in trials.items()},
                    "traffic_and_cpu": delta,
                }
            ),
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--packed-module", type=Path, required=True)
    p.add_argument("--ggml-library", type=Path, required=True)
    p.add_argument("--ggml-sha256", required=True)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    dev = torch.device(args.device)
    if dev.type != "cuda" or dev.index is None or not torch.cuda.is_available():
        p.error("an explicit accelerator is required")
    torch.cuda.set_device(dev)
    torch.backends.cuda.matmul.allow_tf32 = False
    with Weights(
        args.model, ggml_library=args.ggml_library, ggml_sha256=args.ggml_sha256
    ) as w:
        cold = PackedStore(w, dev, 0, args.packed_module)
        hot = PackedStore(w, dev, 8 * 2**20, args.packed_module)
        try:
            for case in CASES:
                compare(cold, hot, w, case)
        finally:
            hot.close()
            cold.close()


if __name__ == "__main__":
    main()
