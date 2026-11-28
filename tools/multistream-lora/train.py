"""Train rank-limited pass-2 layer-17 WO with the saved prefix on CPU, ROCm, or CUDA."""

import argparse
import hashlib
import json
import time
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

import torch
from attention import attention
from export import export_imsa
from grouped_store import GroupedPackedStore
from native_trace import load_trace
from objective import loss
from packed_store import PackedStore
from residency import Residency
from suffix import LateWo, Store, project, suffix
from weights import Weights


def linux_mem():
    fields = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(("VmRSS:", "VmHWM:")):
            key, value, units = line.split()
            if units != "kB":
                raise ValueError("unexpected /proc RSS units")
            fields[key[:-1]] = int(value) * 1024
    return fields


@contextmanager
def phase(log, name, device, *, store=None, **extra):
    # Linux clear_refs=5 resets VmHWM to current RSS, not page referenced bits.
    Path("/proc/self/clear_refs").write_text("5\n")
    before = linux_mem()["VmRSS"]
    is_gpu = device.type == "cuda" and torch.cuda.is_initialized()
    if is_gpu:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    counters = store.counters() if store else {}
    start = time.monotonic()
    ok = False
    try:
        yield
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ok = True
    finally:
        memory = linux_mem()
        row = {
            "phase": name,
            "ok": ok,
            "placement": str(device),
            "vram_allocated_peak_bytes": torch.cuda.max_memory_allocated(device)
            if device.type == "cuda" and torch.cuda.is_initialized()
            else 0,
            "vram_reserved_peak_bytes": torch.cuda.max_memory_reserved(device)
            if device.type == "cuda" and torch.cuda.is_initialized()
            else 0,
            "rss_before_bytes": before,
            "rss_end_bytes": memory["VmRSS"],
            "rss_peak_bytes": memory["VmHWM"],
            "seconds": time.monotonic() - start,
            **extra,
        }
        if store:
            row.update(
                {
                    k: v
                    if k
                    in {
                        "cached_weight_bytes",
                        "packed_scratch_bytes",
                        "decoded_scratch_bytes",
                        "pinned_staging_bytes",
                        "device_budget_bytes",
                        "resident_head_bytes",
                        "resident_head_peak_bytes",
                        "saved_host_bytes",
                        "saved_host_peak_bytes",
                        "required_request_peak_bytes",
                    }
                    else v - counters[k]
                    for k, v in store.counters().items()
                }
            )
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(json.dumps(row), flush=True)


def zero_gate(store, rows, cut, native, adapter, config):
    observed = {}
    with torch.no_grad():
        hidden = suffix(store, rows, cut, adapter, attention, observed.__setitem__)
        names = tuple(native["stages"])
        score = {}
        for i in names:
            cand = observed[i]
            ref = native["stages"][i]
            err = (cand - ref).abs()
            scale = ref.square().mean().sqrt()
            score[str(i)] = {
                "max_abs": float(err.max()),
                "relative_rms": float(err.square().mean().sqrt() / scale),
            }
        ids = sorted({token for r in native["logits"] for token, _ in r})
        weight = store.head_matrix(ids)
        selected = hidden[rows.supervised]
        logits = project(
            selected,
            rows.channels[rows.supervised],
            weight,
            torch.tensor(ids, device=selected.device),
            config,
            matmul=store.project,
        )
        index = {token: i for i, token in enumerate(ids)}
        errs = [
            abs(float(row[index[t]]) - expected)
            for row, pairs in zip(logits.cpu(), native["logits"], strict=True)
            for t, expected in pairs
        ]
        report = {
            "states": score,
            "candidate_logits": len(errs),
            "max_raw_logit_error": max(errs),
            "mean_raw_logit_error": sum(errs) / len(errs),
        }
        return report


class Episode(NamedTuple):
    source: Path
    trace: Path
    steps: int


def episode_schedule(parser, sources, traces, steps):
    if len(sources) != len(traces):
        parser.error("provide one --trace per --episode, in the same order")
    steps = steps or [2]
    if len(steps) == 1:
        steps = steps * len(sources)
    elif len(steps) != len(sources):
        parser.error("provide one --steps value, or one value per episode")
    return tuple(Episode(*item) for item in zip(sources, traces, steps, strict=True))


def optimizer_state_bytes(opt):
    return sum(
        v.numel() * v.element_size()
        for state in opt.state.values()
        for v in state.values()
    )


def train_step(
    log, out, store, adapter, opt, initial, episode, step, rows, cut, readout
):
    device = store.device
    label = {"episode": episode, "step": step}
    residency = getattr(store, "residency", None)

    def compute_grad():
        with phase(log, "forward", device, store=store, **label):
            features = suffix(store, rows, cut, adapter, attention)
            objective = loss(features, rows, store, readout)
            assert features.device == objective.device == device
            if not bool(objective.isfinite()):
                raise ValueError("nonfinite objective")
        with phase(log, "backward", device, store=store, **label):
            objective.backward()
            grads = [float(p.grad.norm()) for p in adapter.parameters()]
            if (
                not grads[1] > 0
                or (step > 0 and not grads[0] > 0)
                or any(not bool(p.grad.isfinite().all()) for p in adapter.parameters())
            ):
                raise ValueError(f"missing or nonfinite trainable gradient: {grads}")
        return float(objective.detach()), grads

    if residency is None:
        opt.zero_grad(set_to_none=True)
        value, grads = compute_grad()
    else:
        value, grads = residency.run_attempt(opt, compute_grad)
    param_bytes = sum(p.numel() * p.element_size() for p in adapter.parameters())
    grad_bytes = sum(
        p.grad.numel() * p.grad.element_size() for p in adapter.parameters()
    )
    state_bytes = optimizer_state_bytes(opt)
    if residency is not None:
        # Two lazy Adam moments per parameter, plus foreach intermediates.
        residency.prepare_required(max(0, 2 * param_bytes - state_bytes) + param_bytes)
    with phase(
        log,
        "optimizer",
        device,
        store=store,
        **label,
        trainable_bytes=param_bytes,
        gradient_bytes=grad_bytes,
        optimizer_before_bytes=state_bytes,
    ):
        opt.step()
        if device.type == "cuda":
            assert all(
                p.device == p.grad.device == device
                and all(v.device == device for v in opt.state[p].values())
                for p in adapter.parameters()
            )
    with phase(log, "record-step", device, **label):
        torch.save(
            {
                name: {"gradient": p.grad.detach().cpu(), "value": p.detach().cpu()}
                for name, p in adapter.named_parameters()
            },
            out / f"step-{step}.pt",
        )
        return {
            **label,
            "loss": value,
            "gradient_l2": grads,
            "optimizer_state_bytes": optimizer_state_bytes(opt),
            "update_l2": [
                float((p.detach() - v).norm())
                for p, v in zip(adapter.parameters(), initial, strict=True)
            ],
        }


def train_episode(
    log, out, episode, spec, readout_file, store, adapter, opt, initial, step_base
):
    device = store.device
    with phase(log, "episode-load", device, episode=episode):
        rows, cut, native, readout = load_trace(spec.source, spec.trace, readout_file)
        counts = {
            "active_rows": len(rows.tokens),
            "ticks": int(rows.ticks[-1]) + 1,
            "supervised_rows": len(rows.targets),
            "compact_keys": len(rows.keys),
        }
    with phase(log, "episode-upload", device, episode=episode):
        rows = rows.to(device)
        cut = {k: v.to(device) for k, v in cut.items()}
        native["stages"] = {k: v.to(device) for k, v in native["stages"].items()}
        readout = tuple(v.to(device) for v in readout)
    with phase(log, "zero-lora-parity", device, store=store, episode=episode):
        # Validate each cut without using the accumulated adapter on later episodes.
        zero = adapter if step_base == 0 else lambda _: torch.zeros_like(cut["raw_wo"])
        report = zero_gate(store, rows, cut, native, zero, readout)
        parity_file = (
            "zero-parity.json" if episode == 0 else f"zero-parity-{episode}.json"
        )
        (out / parity_file).write_text(json.dumps(report, indent=2) + "\n")
        if not report["max_raw_logit_error"] <= 0.15 or any(
            not m["relative_rms"] <= 0.01 for m in report["states"].values()
        ):
            raise ValueError(
                f"zero-LoRA suffix parity failed for episode {spec.source}"
            )
    del native, zero
    updates = [
        train_step(
            log, out, store, adapter, opt, initial, episode, step, rows, cut, readout
        )
        for step in range(step_base, step_base + spec.steps)
    ]
    return counts, updates


def routed_dispatch(requested, *, fused, device_budget_mib, cache_gib):
    if requested is not None:
        return requested
    return "auto" if fused and device_budget_mib is not None and cache_gib else "serial"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--episode", required=True, type=Path, action="append")
    p.add_argument("--trace", required=True, type=Path, action="append")
    p.add_argument("--readout", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--ggml-library", type=Path)
    p.add_argument("--ggml-sha256")
    p.add_argument("--weight-store", choices=("decoded", "packed"), default="decoded")
    p.add_argument("--packed-module", type=Path)
    p.add_argument("--packed-projection", choices=("staged", "fused"))
    p.add_argument("--routed-dispatch", choices=("serial", "grouped", "auto"))
    p.add_argument("--rank", type=int, default=2, choices=(1, 2, 4, 8))
    p.add_argument("--steps", type=int, choices=range(1, 5), action="append")
    p.add_argument("--threads", type=int, default=4, choices=(2, 4, 8))
    p.add_argument("--device", default="cpu")
    p.add_argument("--expect-gcn-arch")
    p.add_argument("--cache-gib", type=int, default=0, choices=range(9), metavar="0..8")
    p.add_argument(
        "--device-budget-mib",
        type=int,
        help="advisory target for live Torch allocations; required allocations still attempted",
    )
    p.add_argument(
        "--saved-host-mib",
        type=int,
        default=0,
        help="cap on CPU payload for saved tensors under device pressure",
    )
    args = p.parse_args()
    episodes = episode_schedule(p, args.episode, args.trace, args.steps)
    device = torch.device(args.device)
    gpu = device.type == "cuda"
    if device.type not in {"cpu", "cuda"} or (gpu and device.index is None):
        p.error("choose cpu or an explicit CUDA/ROCm device, e.g. cuda:0")
    if args.cache_gib and not gpu:
        p.error("device weight cache requires --device cuda:N")
    packed = args.weight_store == "packed"
    if packed and (not gpu or args.packed_module is None):
        p.error("packed Store requires --device cuda:N and --packed-module")
    if (
        args.device_budget_mib is not None
        and (not packed or args.device_budget_mib <= 0)
    ) or (
        args.saved_host_mib < 0
        or (args.saved_host_mib and args.device_budget_mib is None)
    ):
        p.error(
            "residency requires packed GPU training, a positive device target and a nonnegative saved-host cap"
        )
    if packed and (args.ggml_library or args.ggml_sha256):
        p.error("packed Store does not accept a CPU GGML decoder")
    if not packed and (
        args.packed_module or not args.ggml_library or not args.ggml_sha256
    ):
        p.error("decoded Store requires pinned --ggml-library and --ggml-sha256 only")
    if not packed and (args.packed_projection or args.routed_dispatch):
        p.error("packed projection and routed dispatch require --weight-store packed")
    fused = args.packed_projection == "fused"
    dispatch = routed_dispatch(
        args.routed_dispatch,
        fused=fused,
        device_budget_mib=args.device_budget_mib,
        cache_gib=args.cache_gib,
    )
    runtime = torch.version.hip or torch.version.cuda
    kind = "ROCm" if torch.version.hip else "CUDA" if torch.version.cuda else None
    args.out.mkdir()
    (args.out / "runtime.json").write_text(
        json.dumps(
            {
                "device": str(device),
                "torch": torch.__version__,
                "runtime": runtime,
                "backend": kind if gpu else "CPU",
                "weight_store": args.weight_store,
                "routed_dispatch": dispatch if packed else None,
                "packed_projection": ("fused" if fused else "staged")
                if packed
                else None,
            },
            indent=2,
        )
        + "\n"
    )
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    seed = 1592026
    alpha = float(args.rank)
    with (args.out / "phases.jsonl").open("x") as log:
        with phase(log, "runtime-init", device):
            if gpu:
                if not runtime or not torch.cuda.is_available():
                    raise RuntimeError(
                        "requested accelerator unavailable in this Torch build; no CPU fallback"
                    )
                torch.cuda.set_device(device)
                torch.backends.cuda.matmul.allow_tf32 = False
                props = torch.cuda.get_device_properties(device)
                arch = getattr(props, "gcnArchName", "").split(":", 1)[0]
                if args.expect_gcn_arch and (
                    kind != "ROCm" or arch != args.expect_gcn_arch
                ):
                    raise RuntimeError(
                        f"expected ROCm {args.expect_gcn_arch}, got {kind} {arch}"
                    )
                (args.out / "device.json").write_text(
                    json.dumps(
                        {
                            "backend": kind,
                            "runtime": runtime,
                            "name": props.name,
                            "arch": getattr(props, "gcnArchName", None),
                            "bytes": props.total_memory,
                        },
                        indent=2,
                    )
                    + "\n"
                )
        with phase(log, "model-open", device):
            reader = Weights(
                args.model, ggml_library=args.ggml_library, ggml_sha256=args.ggml_sha256
            )
        with phase(log, "store-init", device):
            residency = (
                Residency(
                    device,
                    args.device_budget_mib * 2**20,
                    saved_host_bytes=args.saved_host_mib * 2**20,
                )
                if args.device_budget_mib is not None
                else None
            )
            packed_args = (reader, device, args.cache_gib * 2**30, args.packed_module)
            if not packed:
                store = Store(reader, device, args.cache_gib * 2**30)
            elif dispatch == "serial":
                store = PackedStore(*packed_args, residency=residency, fused=fused)
            else:
                store = GroupedPackedStore(
                    *packed_args,
                    residency=residency,
                    fused=fused,
                    automatic=dispatch == "auto",
                )
        try:
            with phase(log, "optimizer-init", device):
                adapter = LateWo(
                    args.rank, alpha, torch.Generator().manual_seed(seed)
                ).to(device)
                opt = torch.optim.AdamW(
                    adapter.parameters(),
                    lr=1e-3,
                    weight_decay=0,
                    foreach=gpu,
                    capturable=gpu,
                )
                initial = [p.detach().clone() for p in adapter.parameters()]
            updates = []
            sequence = []
            for episode, spec in enumerate(episodes):
                counts, recorded = train_episode(
                    log,
                    args.out,
                    episode,
                    spec,
                    args.readout,
                    store,
                    adapter,
                    opt,
                    initial,
                    len(updates),
                )
                if episode == 0:
                    first_counts = counts
                sequence.append(
                    {
                        "episode": str(spec.source),
                        "trace": str(spec.trace),
                        "steps": spec.steps,
                        "source_sha256": hashlib.sha256(
                            spec.source.read_bytes()
                        ).hexdigest(),
                        "trace_manifest_sha256": hashlib.sha256(
                            (spec.trace / "manifest.json").read_bytes()
                        ).hexdigest(),
                        **counts,
                    }
                )
                updates.extend(recorded)
        finally:
            if packed:
                with phase(log, "store-close", device):
                    store.close()
        with phase(log, "export", device):
            (args.out / "settings.json").write_text(
                json.dumps(
                    {
                        "layer": 17,
                        "visit_slot": 47,
                        "pass": 2,
                        "target": "wo",
                        "rank": args.rank,
                        "alpha": alpha,
                        **first_counts,
                        "episode_sequence": sequence,
                        "cache_budget_gib": args.cache_gib,
                        "device_budget_mib": args.device_budget_mib,
                        "saved_host_mib": args.saved_host_mib,
                        "seed": seed,
                        "objective": "per-supervised-row 200058-way softcapped CE",
                        "weights": "mmap packed GGUF; per-tensor/expert dequant rematerialized in backward",
                        "detached": "native prefix through slot47 attention-combine only; full suffix on all ticks",
                        "cast_adjoint": "straight-through F16 rounding, route selection treated as discrete",
                    },
                    indent=2,
                )
                + "\n"
            )
            (args.out / "updates.json").write_text(json.dumps(updates, indent=2) + "\n")
            export_imsa(
                args.readout,
                args.out / "trained.imsa",
                layer=17,
                projection="wo",
                pass_index=2,
                a=adapter.a.detach().cpu().numpy(),
                b=adapter.b.detach().cpu().numpy(),
                alpha=alpha,
            )


if __name__ == "__main__":
    main()
