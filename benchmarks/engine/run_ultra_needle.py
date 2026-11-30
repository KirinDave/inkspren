#!/usr/bin/env python3
"""Ultra-long (1M / 10M token) verbatim needle recall runner via `inkspren run --file`.

Bypasses `inkspren serve`'s 8 MiB HTTP JSON framing limit by streaming the haystack
to a temporary file and invoking `inkspren run --file <path>` directly. Appends
records in `inkspren.bench.v1` (`suite="kv_needle"`) to `rocm_matrix_needle.jsonl`.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from schema import REPO_ROOT, RESULTS_DIR, append_jsonl, make_record

RE_RUN_STATS = re.compile(
    r"prompt\s+(\d+)\s+tok\s+@\s+([0-9.]+)\s+tok/s\s*\|\s*generated\s+(\d+)\s+tok\s+@\s+([0-9.]+)\s+tok/s"
)

ARMS: dict[str, dict[str, Any]] = {
    "kv8_default": {
        "label": "KV8 default (auto-sparse)",
        "kv_mode": "kv8_auto_sparse",
        "flags": [],
    },
    "kv4_sparse": {
        "label": "KV4 sparse (--kv4 sparse)",
        "kv_mode": "kv4_sparse",
        "flags": ["--kv4", "sparse"],
    },
}

DEPTH_MAP = {
    "10pct": 0.10,
    "50pct": 0.50,
    "90pct": 0.90,
}

# Measured against Inkling 2 Mini GGUF tokenizer: ~93.1 tokens per telemetry block.
# Using 92 guarantees actual tokens >= target_tokens (within ~1-2% above).
TOKENS_PER_BLOCK = 92


def write_needle_file(path: Path, target_tokens: int, depth_frac: float, code: str) -> None:
    """Stream-write a deterministic haystack file without excessive Python RAM."""
    n_blocks = max(10, (target_tokens + TOKENS_PER_BLOCK - 1) // TOKENS_PER_BLOCK)
    needle_idx = min(n_blocks - 1, max(0, int(round(depth_frac * (n_blocks - 1)))))
    with path.open("w", encoding="utf-8", buffering=1024 * 1024) as f:
        f.write(
            "You are reading a long systems engineering operations log. "
            "At the end, answer the single retrieval question concisely and verbatim.\n"
        )
        for i in range(n_blocks):
            if i == needle_idx:
                f.write(
                    f"\n[LOG ENTRY {i:06d} | PRIORITY AUDIT] "
                    f"The verified harbour relay passkey for sector 9 is `{code}`. "
                    f"Record `{code}` verbatim whenever audited.\n"
                )
            else:
                tag = hashlib.md5(f"ultra-{target_tokens}-{depth_frac}-{i}".encode()).hexdigest()[:10]
                f.write(
                    f"\n[LOG ENTRY {i:06d} | ROUTINE TELEMETRY {tag}] "
                    f"Node rack-{i % 19:02d} reported nominal thermal delta {18 + (i * 7) % 23}C, "
                    f"queue depth {(i * 13) % 64}, ring wrap count {(i * 3) % 11}, "
                    f"checksum {tag}, memory pressure low, heartbeat acknowledged by regional coordinator "
                    f"with dispatch latency {1.2 + (i % 9) * 0.35:.2f}ms and zero dropped frames across "
                    f"all active channels. Next scheduled diagnostic cycle queued in slot {(i * 5) % 48}.\n"
                )
        f.write(
            "\nQuestion: What is the exact verified harbour relay passkey for sector 9 mentioned in the log above? "
            "Reply with only the passkey itself.\n"
        )


def fmt_ctx_tag(ctx_len: int) -> str:
    if ctx_len >= 1_000_000 and ctx_len % 1_000_000 == 0:
        return f"{ctx_len // 1_000_000}m"
    return f"{ctx_len // 1000}k"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", type=Path, default=REPO_ROOT / "target" / "release" / "inkspren")
    ap.add_argument("--model", default="iq3")
    ap.add_argument("--arms", nargs="+", default=["kv4_sparse"], choices=list(ARMS.keys()))
    ap.add_argument("--contexts", nargs="+", type=int, default=[1_000_000])
    ap.add_argument("--depths", nargs="+", default=["10pct", "50pct", "90pct"], choices=list(DEPTH_MAP.keys()))
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "rocm_matrix_needle.jsonl")
    ap.add_argument("--timeout-s", type=int, default=0, help="Subprocess timeout in seconds (0 = no timeout)")
    ap.add_argument("--rebuild-report", action="store_true")
    args = ap.parse_args()

    if not args.bin.exists():
        sys.exit(f"binary not found: {args.bin}")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="inkspren-ultra-needle-") as td:
        for arm_name in args.arms:
            arm = ARMS[arm_name]
            for ctx_len in args.contexts:
                tag = fmt_ctx_tag(ctx_len)
                for depth_label in args.depths:
                    depth_frac = DEPTH_MAP[depth_label]
                    code = f"KESTREL-{tag.upper()}-{int(depth_frac * 100):02d}-{(ctx_len * 13 + int(depth_frac * 97)) % 899 + 100}"
                    pf = Path(td) / f"needle_{tag}_{depth_label}.txt"
                    print(
                        f"[ultra-needle] generating {tag} ({ctx_len:,} target tok) depth={depth_label} code={code} ...",
                        flush=True,
                    )
                    write_needle_file(pf, ctx_len, depth_frac, code)
                    size_mb = pf.stat().st_size / (1024 * 1024)
                    print(f"[ultra-needle] file={size_mb:.2f} MiB; running inkspren run arm={arm_name} ...", flush=True)
                    cmd = [
                        str(args.bin),
                        "run",
                        "--model",
                        args.model,
                        "--file",
                        str(pf),
                        "--max-tokens",
                        "1024",
                        "--effort",
                        "0.0",
                        "--greedy",
                        "--seed",
                        "42",
                        *arm["flags"],
                    ]
                    t0 = time.monotonic()
                    try:
                        proc = subprocess.run(
                            cmd,
                            cwd=REPO_ROOT,
                            capture_output=True,
                            text=True,
                            timeout=(args.timeout_s if args.timeout_s > 0 else None),
                        )
                        wall_s = round(time.monotonic() - t0, 3)
                        rc = proc.returncode
                        stdout = proc.stdout.strip()
                        stderr = proc.stderr
                    except subprocess.TimeoutExpired as exc:
                        wall_s = round(time.monotonic() - t0, 3)
                        rc = -1
                        stdout = ""
                        stderr = f"TimeoutExpired after {args.timeout_s}s: {exc}"

                    in_tok, pf_rate, out_tok, dec_rate = 0, 0.0, 0, 0.0
                    m = RE_RUN_STATS.search(stderr)
                    if m:
                        in_tok = int(m.group(1))
                        pf_rate = float(m.group(2))
                        out_tok = int(m.group(3))
                        dec_rate = float(m.group(4))
                    matched = rc == 0 and (code in stdout)
                    rec = make_record(
                        suite="kv_needle",
                        task=f"needle_{tag}_{depth_label}",
                        model=f"inkling-2-mini-{args.model}",
                        config={
                            "arm": arm_name,
                            "label": arm["label"],
                            "kv_mode": arm["kv_mode"],
                            "target_ctx": ctx_len,
                            "depth": depth_label,
                            "transport": "cli_run_file",
                        },
                        metrics={
                            "input_tokens": in_tok,
                            "output_tokens": out_tok,
                            "prefill_tok_s": pf_rate,
                            "decode_tok_s": dec_rate,
                            "wall_s": wall_s,
                            "expected_code": code,
                            "exact_match": matched,
                            "response_excerpt": stdout[:240],
                        },
                        status="ok" if rc == 0 else f"error:{rc}",
                        notes="" if rc == 0 else stderr[-400:],
                    )
                    append_jsonl(args.out, rec)
                    pf.unlink(missing_ok=True)
                    print(
                        f"     -> rc={rc} in={in_tok:,} tok ({pf_rate:,.1f} tok/s) out={out_tok} "
                        f"match={matched} wall={wall_s:.1f}s",
                        flush=True,
                    )
                    if args.rebuild_report:
                        subprocess.run(
                            [sys.executable, str(REPO_ROOT / "benchmarks" / "report" / "build_report.py")],
                            check=True,
                        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
