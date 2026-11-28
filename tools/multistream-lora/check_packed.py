"""On an approved GPU, compare packed decode and both projections with CPU."""

import argparse
import json
from pathlib import Path

import torch

from packed_store import PackedStore
from weights import Weights

# Real slices spanning the formats used by the 21-tick suffix.
CASES = (
    ("blk.17.attn_post_conv.weight", None),
    ("blk.17.attn_output.weight", None),
    ("blk.19.attn_q.weight", None),
    ("blk.18.attn_gate.weight", None),
    ("blk.17.ffn_gate_up_exps.weight", 17),
    ("blk.18.ffn_gate_up_exps.weight", 127),
    ("blk.20.ffn_down_exps.weight", 31),
    ("blk.17.ffn_down_exps.weight", 63),
    ("blk.17.attn_v_conv_proj.weight", None),
)


def check(store, w, weight, source, shape, linear):
    torch.testing.assert_close(weight.cpu(), w, rtol=0, atol=0)
    # Noncontiguous activation, non-multiple-of-16 row count, and non-unit cotangent.
    rng = torch.Generator().manual_seed(49231)
    x = (torch.randn(shape[1], 21, generator=rng) / shape[1] ** 0.5).T.reshape(
        3, 7, shape[1]
    )
    grad = torch.randn(3, 7, shape[0], generator=rng) / shape[0] ** 0.5
    act = x.to(store.device).requires_grad_()
    out = linear(act)
    out.backward(grad.to(store.device))
    expected = x.double() @ w.double().T
    expected_grad = grad.double() @ w.double()
    for name, actual, want in (
        ("forward", out, expected),
        ("adjoint", act.grad, expected_grad),
    ):
        torch.testing.assert_close(
            actual.detach().cpu().double(), want, rtol=1e-4, atol=1e-5
        )
        print(
            json.dumps(
                {
                    "source": source,
                    "phase": name,
                    "shape": list(actual.shape),
                    "max_abs": float(
                        (actual.detach().cpu().double() - want).abs().max()
                    ),
                }
            )
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "packed_module", "ggml_library"):
        p.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    p.add_argument("--ggml-sha256", required=True)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or device.index is None or not torch.cuda.is_available():
        p.error("an explicit supported GPU is required")
    torch.cuda.set_device(device)
    with (
        Weights(args.model) as packed,
        Weights(
            args.model, ggml_library=args.ggml_library, ggml_sha256=args.ggml_sha256
        ) as cpu,
    ):
        store = PackedStore(packed, device, 8 * 2**20, args.packed_module)
        try:
            for name, expert in CASES:
                w = torch.from_numpy(cpu.tensor(name, expert).copy())
                packed_w = store(name, expert)
                check(
                    store,
                    w,
                    packed_w,
                    [name, expert],
                    w.shape,
                    lambda x, name=name, expert=expert: store.linear(x, name, expert),
                )
            ids = [0, 200057, 8192, 200003, 0]
            w = torch.from_numpy(cpu.rows("output.weight", ids).copy())
            packed_w = store.head_rows(ids)
            torch.testing.assert_close(packed_w.cpu(), w, rtol=0, atol=0)
            torch.testing.assert_close(
                store.project(w[:2].to(device), packed_w).cpu(), w[:2] @ w.T
            )
            torch.testing.assert_close(
                store.input_grad(
                    torch.ones(3, len(ids), device=device), packed_w
                ).cpu(),
                torch.ones(3, len(ids)) @ w,
            )
            print(json.dumps(store.counters()))
        finally:
            store.close()


if __name__ == "__main__":
    main()
