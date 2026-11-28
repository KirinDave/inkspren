"""Guarded real-weight staged/fused match and event timing."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from check_packed import CASES, check
from packed_store import PackedMatrix, PackedStore
from weights import Weights


def events(fn, repetitions=40):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(repetitions):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / repetitions


def compare(stores, load, x, dy, name, eligible):
    ds = [s.counters() for s in stores]
    for fn, activation in (("project", x), ("input_grad", dy)):
        call = [
            lambda s=s, fn=fn, activation=activation: getattr(s, fn)(
                activation, load(s)
            )
            for s in stores
        ]
        expected, actual = (f() for f in call)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        times = [[], []]
        for i in (0, 1, 1, 0):
            times[i].append(events(call[i]))
        print(
            json.dumps(
                {
                    "case": name,
                    "operator": fn,
                    "elements": actual.numel(),
                    "device_ms_per_call": dict(
                        zip(("staged", "fused"), map(median, times), strict=True)
                    ),
                    "replicates_ms": times,
                    "eligible": eligible,
                }
            ),
            flush=True,
        )
    now = [s.counters() for s in stores]
    delta = [
        {
            k: after[k] - old[k]
            for k in (
                "packed_decode_dispatches",
                "fused_forward_dispatches",
                "fused_adjoint_dispatches",
                "decoded_bytes_written",
                "staged_operand_bytes",
                "fused_operand_bytes",
                "weight_transfer_bytes",
            )
        }
        for after, old in zip(now, ds, strict=True)
    ]
    if eligible:
        assert (
            delta[0]["packed_decode_dispatches"] > 0
            and delta[1]["packed_decode_dispatches"] == 0
        )
        assert (
            delta[1]["fused_forward_dispatches"]
            == delta[1]["fused_adjoint_dispatches"]
            == 81
        )
        assert (
            delta[1]["decoded_bytes_written"] == delta[1]["staged_operand_bytes"] == 0
        )
    else:
        assert delta[0] == delta[1]
    print(json.dumps({"case": name, "staged": delta[0], "fused": delta[1]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "ggml-library", "packed-module"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--ggml-sha256", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    with (
        Weights(
            args.model, ggml_library=args.ggml_library, ggml_sha256=args.ggml_sha256
        ) as cpu,
        Weights(args.model) as reader,
    ):
        stores = [
            PackedStore(reader, device, 64 * 2**20, args.packed_module, fused=f)
            for f in (False, True)
        ]
        g = torch.Generator().manual_seed(49231)
        try:
            for name, expert in CASES:
                want = torch.from_numpy(cpu.tensor(name, expert).copy())
                check(
                    stores[1],
                    want,
                    stores[1](name, expert),
                    [name, expert],
                    want.shape,
                    lambda x, name=name, expert=expert: stores[1].linear(
                        x, name, expert
                    ),
                )
                typ, raw, shape = reader.packed_tensor(name, expert)
                raw.release()
                load = lambda s, name=name, expert=expert: s.matrix(name, expert)
                eligible = typ not in {0, 1, 30}
                assert isinstance(load(stores[1]), PackedMatrix) == eligible
                rows = 1 if expert is not None else 21
                x, dy = [
                    (torch.randn(width, rows, generator=g).T / width**0.5).to(device)
                    for width in shape[::-1]
                ]
                # Prime each cache for the timing section.
                for s in stores:
                    load(s)
                compare(stores, load, x, dy, name, eligible)
            for ids in (
                [0, 200057, 8192, 200003, 0],
                range(2048),
                range(199999, 200058),
            ):
                a = stores[1].head_rows(ids).cpu()
                torch.testing.assert_close(
                    a,
                    torch.from_numpy(cpu.rows("output.weight", ids).copy()),
                    rtol=0,
                    atol=0,
                )
                load = lambda s, ids=ids: s.head_matrix(ids)
                for s in stores:
                    load(s)
                x = torch.randn(63, 2304, generator=g).to(device)
                dy = torch.randn(63, len(ids), generator=g).to(device)
                compare(stores, load, x, dy, f"Q5_K head {len(ids)}", True)
        finally:
            for s in stores:
                s.close()


if __name__ == "__main__":
    main()
