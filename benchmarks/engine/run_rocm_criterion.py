#!/usr/bin/env python3
"""Run ROCm Criterion GPU benchmarks cleanly with one fresh process per arm.

Running one arm per process guarantees a clean HIP/ROCclr allocator state
(full 11.24 GiB resident IQ3 weights with zero cross-arm VRAM fragmentation
or cold-bank staging) while Criterion collects 15 flat samples per benchmark
with 95% confidence intervals and outlier detection.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from schema import REPO_ROOT

DEFAULT_ARMS = [
    "rocm_prefill/kv8_default",
    "rocm_prefill/fp16_exact",
    "rocm_prefill/kv4_sparse",
    "rocm_decode/kv8_default_greedy",
    "rocm_decode/kv8_default_sampled",
    "rocm_decode/fp16_exact_greedy",
    "rocm_decode/kv4_sparse_greedy",
    "rocm_decode/kv8_no_escape_greedy",
    "rocm_decode/kv8_no_drafter_greedy",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples", type=int, default=15)
    ap.add_argument("--arms", nargs="+", default=DEFAULT_ARMS)
    ap.add_argument("--clean", action="store_true", help="Remove prior target/criterion/rocm_* directories first")
    args = ap.parse_args()

    if args.clean:
        import shutil

        for sub in ("rocm_prefill", "rocm_decode"):
            p = REPO_ROOT / "target" / "criterion" / sub
            if p.exists():
                shutil.rmtree(p)

    # Compile once before launching per-arm processes.
    subprocess.run(
        [
            "nix", "develop", "-c", "cargo", "bench",
            "-p", "inkspren-gpu",
            "--features", "rocm,iq3,q4,serve,cartridge",
            "--bench", "rocm_criterion",
            "--no-run",
        ],
        cwd=REPO_ROOT,
        check=True,
    )

    for arm in args.arms:
        print(f"\n=== Criterion GPU arm: {arm} (samples={args.samples}) ===", flush=True)
        env = os.environ.copy()
        env["INK_CRITERION_ARM"] = arm
        env["INK_CRITERION_SAMPLES"] = str(args.samples)
        subprocess.run(
            [
                "nix", "develop", "-c", "cargo", "bench",
                "-p", "inkspren-gpu",
                "--features", "rocm,iq3,q4,serve,cartridge",
                "--bench", "rocm_criterion",
                "--",
                arm,
            ],
            cwd=REPO_ROOT,
            env=env,
            check=True,
        )

    subprocess.run([sys.executable, str(REPO_ROOT / "benchmarks" / "engine" / "collect_criterion.py")], check=True)
    subprocess.run([sys.executable, str(REPO_ROOT / "benchmarks" / "report" / "build_report.py")], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
