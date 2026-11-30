#!/usr/bin/env python3
"""Collect Criterion estimates from target/criterion into benchmarks/results/criterion.jsonl."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from schema import REPO_ROOT, RESULTS_DIR, make_record, write_jsonl


def collect(criterion_dir: Path) -> list[dict]:
    records: list[dict] = []
    if not criterion_dir.exists():
        return records

    for est_path in sorted(criterion_dir.rglob("new/estimates.json")):
        bench_dir = est_path.parent.parent
        meta_path = est_path.parent / "benchmark.json"
        if not meta_path.exists():
            continue
        est = json.loads(est_path.read_text(encoding="utf-8"))
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        group_id = meta.get("group_id", "default")
        func_id = meta.get("function_id") or ""
        val_str = meta.get("value_str") or ""
        full_id = meta.get("full_id") or "/".join(p for p in (group_id, func_id, val_str) if p)

        mean_ns = est["mean"]["point_estimate"]
        median_ns = est["median"]["point_estimate"]
        std_ns = est["std_dev"]["point_estimate"]
        ci_lo_ns = est["mean"]["confidence_interval"]["lower_bound"]
        ci_hi_ns = est["mean"]["confidence_interval"]["upper_bound"]

        metrics: dict = {
            "mean_ns": round(mean_ns, 3),
            "median_ns": round(median_ns, 3),
            "std_dev_ns": round(std_ns, 3),
            "ci95_low_ns": round(ci_lo_ns, 3),
            "ci95_high_ns": round(ci_hi_ns, 3),
        }

        tp = meta.get("throughput")
        if isinstance(tp, dict) and mean_ns > 0:
            if "Bytes" in tp:
                n_bytes = tp["Bytes"]
                metrics["throughput_unit"] = "MiB/s"
                metrics["throughput_value"] = round((n_bytes / (1024 * 1024)) / (mean_ns * 1e-9), 2)
                metrics["input_bytes"] = n_bytes
            elif "Elements" in tp:
                n_elems = tp["Elements"]
                if group_id.startswith("rocm_"):
                    metrics["throughput_unit"] = "tok/s"
                    metrics["throughput_value"] = round(n_elems / (mean_ns * 1e-9), 2)
                else:
                    metrics["throughput_unit"] = "Melem/s"
                    metrics["throughput_value"] = round((n_elems / 1e6) / (mean_ns * 1e-9), 3)
                metrics["input_elements"] = n_elems

        records.append(
            make_record(
                suite="criterion",
                task=full_id,
                model="inkspren-gpu (ROCm RX 9070 XT)" if group_id.startswith("rocm_") else "inkspren-core (CPU)",
                config={"group": group_id, "function": func_id, "param": val_str},
                metrics=metrics,
                notes=str(bench_dir.relative_to(criterion_dir)),
            )
        )
    return records


def main() -> int:
    criterion_dir = REPO_ROOT / "target" / "criterion"
    out_path = RESULTS_DIR / "criterion.jsonl"
    records = collect(criterion_dir)
    write_jsonl(out_path, records)
    print(f"wrote {len(records)} criterion benchmark records -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
