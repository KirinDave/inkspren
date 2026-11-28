"""Compare grouped and serial fused expert dispatch on real frozen packed banks."""

import argparse
import json
import time
from pathlib import Path

import torch
from grouped_store import GroupedPackedStore
from routed_training import GroupedRoutes
from suffix import routed_ffn
from weights import Weights


class Serial:
    def __init__(self, store):
        self.store = store

    def __call__(self, name):
        return self.store(name)

    def linear(self, x, name, expert=None):
        return self.store.linear(x, name, expert)


def exact(a, b):
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    torch.testing.assert_close(a.view(torch.int32), b.view(torch.int32), atol=0, rtol=0)


def check_mixture(ids, slots, upstream, grouped, serial, output):
    # Inputs are the actual identical scaled expert values and upstream gradient.
    words = {
        "routes": ids.cpu(),
        "slots": slots.cpu(),
        "upstream": upstream.cpu(),
        "grouped": grouped.cpu(),
        "serial": serial.cpu(),
    }
    terms = words["slots"].double() * words["upstream"].double().unsqueeze(1)
    reference = terms.sum(dim=-1)
    abs_terms = terms.abs().sum(dim=-1)
    # FP32 multiplication followed by any binary tree of additions: at most E
    # roundings along an input's path. Bound via gamma_E sum(abs(products)).
    # Add a subnormal allowance; don't divide by the possibly cancelled dot.
    unit = torch.finfo(torch.float32).eps / 2
    roundings = terms.shape[-1]
    gamma = roundings * unit / (1 - roundings * unit)
    bound = gamma * abs_terms + roundings * torch.finfo(torch.float32).tiny
    a, b = words["serial"], words["grouped"]
    result = {
        "changed_words": int((a.view(torch.int32) != b.view(torch.int32)).sum()),
        "paired_max_abs": float((a - b).abs().max()),
        "repeated_experts": ids.numel() - ids.unique().numel(),
        "gamma": gamma,
    }
    tiny = torch.finfo(torch.float64).tiny
    result["worst_dot_cancellation_ratio"] = float(
        (abs_terms / reference.abs().clamp_min(tiny)).max()
    )
    for name in ("serial", "grouped"):
        error = (words[name].double() - reference).abs()
        result[name] = {
            "nonfinite": int((~torch.isfinite(words[name])).sum()),
            "max_abs": float(error.max()),
            "max_sumabs_scaled": float((error / abs_terms.clamp_min(tiny)).max()),
            "max_rounding_bound_fraction": float((error / bound).max()),
            "out_of_bound": int((error > bound).sum()),
        }
    if output is not None:
        torch.save(words, output)
    print(json.dumps({"gate": "mixture-fp64", **result}), flush=True)
    assert all(
        result[name]["nonfinite"] == result[name]["out_of_bound"] == 0
        for name in ("serial", "grouped")
    )
    return result


def witness(store, layer, output):
    device = store.device
    bank = f"blk.{layer}.ffn"
    # Preserve the row/slot identity across skewed occupancy, ragged jobs and unused experts.
    ids = torch.stack((torch.zeros(37), torch.arange(37) % 7 + 1), dim=1).to(
        device, torch.int64
    )
    routes = GroupedRoutes.build(ids, 128)
    ordered_ids = routes.experts.tolist()
    for kind in ("gate_up", "down"):
        name = f"{bank}_{kind}_exps.weight"
        typ, _, (_, outputs, inputs) = store.reader.packed_tensor(name)
        for adjoint in (False, True):
            width = outputs if adjoint else inputs
            x = torch.sin(
                torch.arange(74 * width, dtype=torch.float32, device=device) * 0.0013
            ).reshape(74, width)
            got = store.project_expert_tiles(x, name, routes, adjoint=adjoint)
            want = []
            begin = 0
            while begin < len(ordered_ids):
                expert = ordered_ids[begin]
                end = begin + ordered_ids[begin:].count(expert)
                operand = store.matrix(name, expert)
                op = store.input_grad if adjoint else store.project
                want.append(op(x[begin:end], operand))
                begin = end
            exact(got, torch.cat(want))
            print(
                json.dumps(
                    {
                        "gate": "packed-words",
                        "layer": layer,
                        "type": typ,
                        "bank": kind,
                        "adjoint": adjoint,
                        "words": got.numel(),
                    }
                ),
                flush=True,
            )

    rows = 37
    source = torch.sin(
        torch.arange(rows * 2304, dtype=torch.float32, device=device) * 0.0017
    ).reshape(rows, 2304)
    grad = torch.cos(source / 2) / 64
    serial = Serial(store)

    def turn(operand, *, record=False):
        x = source.detach().clone().requires_grad_()
        route = []

        def observe(ids, coeff, values):
            coeff.retain_grad()
            route.extend((ids, coeff, values.detach()))

        y = routed_ffn(operand, layer, x, observe_mixture=observe if record else None)
        y.backward(grad)
        return y, x.grad, route

    expected, expected_dx, expected_route = turn(serial, record=True)
    got, got_dx, got_route = turn(store, record=True)
    exact(got, expected)
    torch.testing.assert_close(got_route[0], expected_route[0], atol=0, rtol=0)
    exact(got_route[1], expected_route[1])
    exact(got_route[2], expected_route[2])
    mix = check_mixture(
        got_route[0],
        got_route[2],
        grad,
        got_route[1].grad,
        expected_route[1].grad,
        output,
    )
    delta = got_dx - expected_dx
    rel = float((delta.norm() / expected_dx.norm()).item())
    assert torch.isfinite(delta).all() and rel <= 1e-5, rel
    torch.testing.assert_close(got_dx, expected_dx, atol=3e-5, rtol=1e-4)
    samples = []
    for arm, operand in (
        ("serial", serial),
        ("grouped", store),
        ("grouped", store),
        ("serial", serial),
    ):
        before = store.counters()
        torch.cuda.synchronize(device)
        started = time.monotonic()
        turn(operand)
        torch.cuda.synchronize(device)
        elapsed = time.monotonic() - started
        after = store.counters()
        samples.append(
            {
                "arm": arm,
                "s": elapsed,
                "h2d": after["weight_transfer_bytes"] - before["weight_transfer_bytes"],
            }
        )
    print(
        json.dumps(
            {
                "gate": "routed-loss-vjp",
                "layer": layer,
                "rows": rows,
                "forward_words": got.numel(),
                "exact_route_and_coefficient_words": got_route[0].numel(),
                "mixture_oracle": mix,
                "grad_rel_l2": rel,
                "grad_max_abs": float(delta.abs().max().item()),
                "warm": samples,
                "storage": store.counters(),
            }
        ),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--packed-module", type=Path, required=True)
    p.add_argument("--gcn", default="gfx1201")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)
    if torch.version.hip and props.gcnArchName.split(":", 1)[0] != args.gcn:
        p.error(f"expected {args.gcn}")
    print(
        json.dumps(
            {"gpu": props.name, "torch": torch.__version__, "hip": torch.version.hip}
        ),
        flush=True,
    )
    with Weights(args.model) as reader:
        store = GroupedPackedStore(
            reader, device, 2 << 30, args.packed_module, fused=True
        )
        try:
            for layer in (17, 20):
                operands = (
                    args.output.with_name(f"layer-{layer}-mixture.pt")
                    if args.output
                    else None
                )
                witness(store, layer, operands)
        finally:
            store.close()
    if args.output:
        args.output.write_text("grouped packed parity passed\n")


if __name__ == "__main__":
    main()
