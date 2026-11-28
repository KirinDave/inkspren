"""Validate real LoRA steps and IMSA exports; compare a run with a matched CPU run."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from colab import sha256
from export import parse_adapter
from suffix import LateWo


def require(condition, error):
    if not condition:
        raise ValueError(error)


def read_json(path):
    return json.loads(path.read_text())


def norms(close, stored, label):
    require(
        math.isclose(float(close.norm()), stored, rel_tol=2e-5, abs_tol=1e-8), label
    )


def load_steps(root, readout):
    settings = read_json(root / "settings.json")
    updates = read_json(root / "updates.json")
    require(bool(updates), f"{root}: no completed steps")
    sequence = settings.get("episode_sequence")
    if sequence is not None:
        expected = [
            i for i, episode in enumerate(sequence) for _ in range(episode["steps"])
        ]
        require(
            [u["episode"] for u in updates] == expected,
            f"{root}: episode schedule changed",
        )
    for i in range(len(sequence) if sequence is not None else 1):
        path = "zero-parity.json" if i == 0 else f"zero-parity-{i}.json"
        parity = read_json(root / path)
        require(
            parity["max_raw_logit_error"] <= 0.15,
            f"{root}/{path}: zero-LoRA head parity",
        )
        require(
            all(x["relative_rms"] <= 0.01 for x in parity["states"].values()),
            f"{root}/{path}: zero-LoRA state parity",
        )
    rank = settings["rank"]
    sizes = {"a": (rank, 3072), "b": (2304, rank)}
    module = LateWo(
        rank, settings["alpha"], torch.Generator().manual_seed(settings["seed"])
    )
    init = {name: getattr(module, name).detach() for name in sizes}
    steps = []
    for i, metrics in enumerate(updates):
        require(
            metrics["step"] == i and math.isfinite(metrics["loss"]),
            f"{root}: bad update record {i}",
        )
        step = torch.load(root / f"step-{i}.pt", map_location="cpu", weights_only=True)
        for j, (key, shape) in enumerate(sizes.items()):
            for field in ("gradient", "value"):
                v = step[key][field]
                require(
                    v.shape == shape
                    and v.dtype == torch.float32
                    and v.isfinite().all(),
                    f"{root}: bad {key} {field} step {i}",
                )
            grad = step[key]["gradient"]
            delta = step[key]["value"] - init[key]
            want_zero = i == 0 and key == "a"
            require(
                bool(grad.count_nonzero()) != want_zero
                and bool(delta.count_nonzero()) != want_zero,
                f"{root}: {key} gradient or update step {i}",
            )
            norms(
                grad,
                metrics["gradient_l2"][j],
                f"{root}: incoherent {key} gradient norm step {i}",
            )
            norms(
                delta,
                metrics["update_l2"][j],
                f"{root}: incoherent {key} update norm step {i}",
            )
        steps.append(step)
    before = parse_adapter(readout.read_bytes())
    after = parse_adapter((root / "trained.imsa").read_bytes())
    before_data, after_data = before["payload"], after["payload"]
    require(after_data.startswith(before_data), f"{root}: readout payload changed")
    require(
        all(after["tensors"][k] == v for k, v in before["tensors"].items()),
        f"{root}: readout directory changed",
    )
    require(after["lora_alpha"] == settings["alpha"], f"{root}: wrong alpha")
    for key, shape in sizes.items():
        entry = after["tensors"][f"layers.17.wo.lora_{key}"]
        require(
            tuple(entry["shape"]) == (3, *shape) and entry["dtype"] == "f16",
            f"{root}: wrong LoRA shape or dtype",
        )
        offset = entry["offset"]
        expected = np.zeros((3, *shape), dtype="<f2")
        expected[2] = steps[-1][key]["value"].numpy()
        require(
            after_data[offset : offset + expected.nbytes] == expected.tobytes(),
            f"{root}: wrong half payload or pass for {key}",
        )
    return settings, init, updates, steps


def same_episodes(left, right):
    left, right = left.get("episode_sequence"), right.get("episode_sequence")
    if left is None or right is None:
        # Historical single-episode receipts relied on the launch input seal.
        return len(left or right or ()) <= 1
    return [
        {k: v for k, v in e.items() if k not in {"episode", "trace"}} for e in left
    ] == [{k: v for k, v in e.items() if k not in {"episode", "trace"}} for e in right]


def difference(reference, candidate):
    ref, cand = reference.double(), candidate.double()
    delta = cand - ref
    norm = float(ref.norm())
    return {
        "max_abs": float(delta.abs().max()),
        "relative_l2": float(delta.norm()) / norm if norm else None,
        "exact": bool(torch.equal(reference, candidate)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cpu", "candidate", "readout"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    left, li, lu, ls = load_steps(args.cpu, args.readout)
    right, ri, ru, rs = load_steps(args.candidate, args.readout)
    fixed = (
        "layer",
        "visit_slot",
        "pass",
        "target",
        "rank",
        "alpha",
        "seed",
        "ticks",
        "active_rows",
        "supervised_rows",
        "compact_keys",
        "objective",
    )
    require(
        all(left[k] == right[k] for k in fixed)
        and len(ls) == len(rs)
        and same_episodes(left, right),
        "unmatched workloads",
    )
    match = ("input_pins_sha256", "model_sha256")
    inputs = [read_json(root / "launch.json") for root in (args.cpu, args.candidate)]
    require(all(inputs[0][k] == inputs[1][k] for k in match), "unmatched launch inputs")
    if "ggml_sha256" in inputs[1]:
        require(
            inputs[0]["ggml_sha256"] == inputs[1]["ggml_sha256"],
            "unmatched CPU decoders",
        )
    else:
        require("packed_module_sha256" in inputs[1], "missing packed module identity")
    report = []
    for i, (a, b) in enumerate(zip(ls, rs, strict=True)):
        report.append(
            {
                "step": i,
                "loss": {"cpu": lu[i]["loss"], "candidate": ru[i]["loss"]},
                "adapters": {
                    key: {
                        "gradient": difference(a[key]["gradient"], b[key]["gradient"]),
                        "update": difference(
                            a[key]["value"] - li[key], b[key]["value"] - ri[key]
                        ),
                    }
                    for key in ("a", "b")
                },
            }
        )
    print(
        json.dumps(
            {
                "steps": report,
                "readout_sha256": sha256(args.readout),
                "export_sha256": {
                    key: sha256(root / "trained.imsa")
                    for key, root in (("cpu", args.cpu), ("candidate", args.candidate))
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
