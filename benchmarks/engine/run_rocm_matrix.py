#!/usr/bin/env python3
"""Sequential ROCm engine benchmark matrix for inkspren.

Runs strictly one GPU process at a time (required on 16 GiB RX 9070 XT) and
emits normalized inkspren.bench.v1 JSONL records under benchmarks/results/.

Architecture:
  - decode / needle / writing use ONE persistent `inkspren serve` per arm
    (1 GGUF load per arm instead of per prompt) via `POST /v1/messages`,
    measuring live HTTP throughput directly comparable to Lucebox's published
    ROCm HTTP decode numbers while capturing full outputs verbatim.
  - prefill uses `inkspren run --greedy --drafter off --max-tokens 16` so
    exact kernel-level prefill ms & tok/s are captured across KV8, FP16
    (--kv-exact), and KV4 sparse (--kv4 sparse).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from schema import REPO_ROOT, RESULTS_DIR, append_jsonl, make_record

DECODE_PROMPTS: list[tuple[str, str]] = [
    ("python_dijkstra", "Write a clean, well-commented Python implementation of Dijkstra's shortest-path algorithm with path reconstruction and time complexity notes."),
    ("cpp17_rbtree", "Write a concise C++17 red-black tree insertion implementation with left/right rotations and fixup logic."),
    ("prime_proof", "Prove that there are infinitely many primes congruent to 3 modulo 4. Keep the proof clear and self-contained."),
    ("tcp_congestion", "Explain how TCP CUBIC and BBR differ in congestion control, bottleneck queue behavior, and fairness."),
    ("creative_prose", "Write a vivid 200-word scene about an archivist discovering a mechanical loom that weaves weather forecasts."),
]

WRITING_PROMPTS: list[dict[str, str]] = [
    {
        "id": "essay_postmortem",
        "title": "Technical Postmortem Essay",
        "genre": "Non-fiction / engineering prose",
        "prompt": (
            "Write a short, candid engineering essay (~300 words) titled 'The Temptation of Occupancy'. "
            "Argue against chasing theoretical GPU occupancy metrics blindly, using concrete mechanical intuition "
            "about register pressure, instruction scheduling, and cache reuse. Avoid corporate buzzwords and hype; "
            "write in direct, spare prose."
        ),
    },
    {
        "id": "vignette_loom",
        "title": "Constrained Fiction Vignette",
        "genre": "Short fiction / voice",
        "prompt": (
            "Write a ~250-word fictional vignette set in an overnight ferry terminal in winter where two night-shift "
            "dispatchers realize the automated departure board has started predicting departures that aren't on the schedule. "
            "Show the unease through concrete physical details and dialogue; do not explain the mystery away."
        ),
    },
    {
        "id": "skeptic_dialogue",
        "title": "Dialogue with a Curious Skeptic",
        "genre": "Explanatory dialogue",
        "prompt": (
            "Write a sharp ~300-word dialogue between a skeptical compiler engineer and a systems researcher about "
            "why a looped 26B transformer that runs its middle layers three times can beat a larger dense model on coding "
            "while still forgetting basic trivia. Give the skeptic genuinely good objections."
        ),
    },
    {
        "id": "constrained_critique",
        "title": "Constrained Style Critique",
        "genre": "Analytical writing",
        "prompt": (
            "Write a ~220-word critique of modern software benchmarks in the dry, unsentimental tone of a 1970s systems "
            "memo. Include exactly three short paragraphs, no bullet lists, and end the final paragraph with a single "
            "six-word sentence."
        ),
    },
]

DEFAULT_ARMS: dict[str, dict[str, Any]] = {
    "kv8_default": {
        "kv_mode": "kv8",
        "drafter": "auto",
        "loop_escape": True,
        "flags": [],
        "label": "IQ3_XXS · KV8 (default) · DFlash2 · loop-escape",
    },
    "fp16_exact": {
        "kv_mode": "fp16",
        "drafter": "auto",
        "loop_escape": True,
        "flags": ["--kv-exact"],
        "label": "IQ3_XXS · FP16 (--kv-exact) · DFlash2 · loop-escape",
    },
    "kv4_sparse": {
        "kv_mode": "kv4_sparse",
        "drafter": "auto",
        "loop_escape": True,
        "flags": ["--kv4", "sparse"],
        "label": "IQ3_XXS · KV4 sparse · DFlash2 · loop-escape",
    },
    "kv8_no_escape": {
        "kv_mode": "kv8",
        "drafter": "auto",
        "loop_escape": False,
        "flags": ["--no-patch"],
        "label": "IQ3_XXS · KV8 · DFlash2 · loop-escape OFF",
    },
    "kv8_no_drafter": {
        "kv_mode": "kv8",
        "drafter": "off",
        "loop_escape": True,
        "flags": ["--drafter", "off"],
        "label": "IQ3_XXS · KV8 · Scalar B1 (drafter OFF) · loop-escape",
    },
}

RE_RUN_STATS = re.compile(
    r"\[inkspren\]\s+prompt\s+(\d+)\s+tok\s+@\s+([\d.]+)\s+tok/s\s*\|\s*generated\s+(\d+)\s+tok\s+@\s+([\d.]+)\s+tok/s"
)
RE_BENCH_STATS = re.compile(
    r"prompt\s+(\d+)\s+tok:\s+([\d.]+)\s+ms\s+([\d.]+)\s+tok/s\s*\|\s*decode\s+(\d+)\s+tok:\s+([\d.]+)\s+ms\s+([\d.]+)\s+tok/s"
)
RE_SERVE_DECODE = re.compile(r"committed=(\d+)\s+retained_input_end=\d+\s+pending=\d+\s+decode_ms=([\d.]+)")
RE_KV_TIER = re.compile(r"kv:\s+([^\n]+)")


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_for_server(port: int, proc: subprocess.Popen[str], timeout_s: int = 180) -> float:
    t0 = time.monotonic()
    url = f"http://127.0.0.1:{port}/v1/models"
    deadline = t0 + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"inkspren serve exited early (rc={proc.returncode}): {err[-600:]}")
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return time.monotonic() - t0
        except Exception:
            pass
        time.sleep(0.25)
    raise TimeoutError(f"inkspren serve did not become ready on port {port} within {timeout_s}s")


def post_message(
    port: int,
    *,
    prompt: str,
    max_tokens: int,
    temperature: float,
    system: str | None = None,
    timeout_s: int = 240,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": "inkling-2-mini",
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": [{"role": "user", "content": prompt}],
    }
    if system:
        body["system"] = system
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/messages",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
    wall_s = time.monotonic() - t0
    data = json.loads(raw)
    usage = data.get("usage") or {}
    in_tok = int(usage.get("input_tokens", 0))
    out_tok = int(usage.get("output_tokens", 0))
    blocks = data.get("content") or []
    text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
    return {
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "wall_s": round(wall_s, 4),
        "http_tok_s": round(out_tok / wall_s, 2) if wall_s > 0 else 0.0,
        "stop_reason": data.get("stop_reason"),
        "text": text,
    }


def parse_stderr_stats(stderr: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if m := RE_BENCH_STATS.search(stderr):
        out["prefill_tokens"] = int(m.group(1))
        out["prefill_ms"] = float(m.group(2))
        out["prefill_tok_s"] = float(m.group(3))
        out["decode_tokens"] = int(m.group(4))
        out["decode_ms"] = float(m.group(5))
        out["decode_tok_s"] = float(m.group(6))
    elif m := RE_RUN_STATS.search(stderr):
        pt, pr, dt, dr = int(m.group(1)), float(m.group(2)), int(m.group(3)), float(m.group(4))
        out["prefill_tokens"] = pt
        out["prefill_tok_s"] = pr
        out["prefill_ms"] = round((pt / pr) * 1000.0, 2) if pr > 0 else 0.0
        out["decode_tokens"] = dt
        out["decode_tok_s"] = dr
        out["decode_ms"] = round((dt / dr) * 1000.0, 2) if dr > 0 else 0.0
    if m := RE_KV_TIER.search(stderr):
        out["kv_summary"] = m.group(1).strip()
    return out


def build_prefill_prompt(target_approx_tokens: int) -> str:
    base = (REPO_ROOT / "ref" / "long_prompt.txt").read_text(encoding="utf-8")
    if target_approx_tokens <= 64:
        return "Summarize the key tradeoff between sliding-window attention and full attention in two sentences."
    if target_approx_tokens <= 2600:
        return base
    chunks = []
    reps = max(1, round(target_approx_tokens / 2394))
    for i in range(reps):
        chunks.append(f"\n\n### Archive Section {i + 1:03d} (Checksum {hashlib.sha1(str(i).encode()).hexdigest()[:8]})\n{base}")
    chunks.append("\n\nBriefly state the section number of the final archive section above.")
    return "".join(chunks)


def build_needle_prompt(target_tokens: int, depth_frac: float, code: str) -> str:
    # Empirically ~93.1 tokens per telemetry block under Inkling 2 Mini's GGUF tokenizer;
    # dividing by 92 guarantees actual tokens >= target_tokens (within ~1-2% above).
    n_blocks = max(6, (target_tokens + 91) // 92)
    needle_idx = min(n_blocks - 1, max(0, int(round(depth_frac * (n_blocks - 1)))))
    lines = [
        "You are reading a long systems engineering operations log. "
        "At the end, answer the single retrieval question concisely and verbatim.\n"
    ]
    for i in range(n_blocks):
        if i == needle_idx:
            lines.append(
                f"\n[LOG ENTRY {i:04d} | PRIORITY AUDIT] "
                f"The verified harbour relay passkey for sector 9 is `{code}`. "
                f"Record `{code}` verbatim whenever audited.\n"
            )
        else:
            tag = hashlib.md5(f"filler-{target_tokens}-{depth_frac}-{i}".encode()).hexdigest()[:10]
            lines.append(
                f"\n[LOG ENTRY {i:04d} | ROUTINE TELEMETRY {tag}] "
                f"Node rack-{i % 19:02d} reported nominal thermal delta {18 + (i * 7) % 23}C, "
                f"queue depth {(i * 13) % 64}, ring wrap count {(i * 3) % 11}, "
                f"checksum {tag}, memory pressure low, heartbeat acknowledged by regional coordinator "
                f"with dispatch latency {1.2 + (i % 9) * 0.35:.2f}ms and zero dropped frames across "
                f"all active channels. Next scheduled diagnostic cycle queued in slot {(i * 5) % 48}.\n"
            )
    lines.append(
        "\nQuestion: What is the exact verified harbour relay passkey for sector 9 mentioned in the log above? "
        "Reply with only the passkey itself."
    )
    return "".join(lines)


def run_serve_arm(
    bin_path: Path,
    model: str,
    arm_name: str,
    *,
    suites: set[str],
    decode_modes: list[str],
    max_tokens: int,
    needle_contexts: list[int],
    out_paths: dict[str, Path],
) -> None:
    arm = DEFAULT_ARMS[arm_name]
    port = find_free_port()
    cmd = [
        str(bin_path),
        "serve",
        "--model",
        model,
        "--port",
        str(port),
        "--seed",
        "42",
        *arm["flags"],
    ]
    print(f"[serve] starting arm={arm_name} on :{port} ...", flush=True)
    stderr_log = tempfile.NamedTemporaryFile(mode="w+", prefix=f"inkspren-serve-{arm_name}-", suffix=".log", delete=False)
    stderr_path = Path(stderr_log.name)
    proc = subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=subprocess.DEVNULL, stderr=stderr_log, text=True)
    try:
        load_s = wait_for_server(port, proc)
        print(f"[serve] arm={arm_name} ready in {load_s:.2f}s", flush=True)

        # Warmup 1 tiny request so first-use HIP graphs are compiled before timed runs.
        _ = post_message(port, prompt="Reply with the single word OK.", max_tokens=16, temperature=0.0)

        def last_decode_metric(prev_matches: int) -> tuple[int, float | None, int]:
            """Read exact GPU decode_ms from inkspren serve's stderr log."""
            for _ in range(20):
                txt = stderr_path.read_text(encoding="utf-8", errors="replace")
                matches = RE_SERVE_DECODE.findall(txt)
                if len(matches) > prev_matches:
                    committed_s, ms_s = matches[-1]
                    return len(matches), float(ms_s), int(committed_s)
                time.sleep(0.02)
            return prev_matches, None, 0

        seen_decodes = len(RE_SERVE_DECODE.findall(stderr_path.read_text(encoding="utf-8", errors="replace")))

        if "decode" in suites:
            for mode in decode_modes:
                temp = 0.0 if mode == "greedy" else 0.7
                for prompt_id, prompt in DECODE_PROMPTS:
                    print(f"  [decode] arm={arm_name} mode={mode} prompt={prompt_id} ...", flush=True)
                    try:
                        res = post_message(port, prompt=prompt, max_tokens=max_tokens, temperature=temp)
                        seen_decodes, dec_ms, committed = last_decode_metric(seen_decodes)
                        status, notes = "ok", ""
                    except Exception as exc:
                        res = {"wall_s": 0.0, "http_tok_s": 0.0, "output_tokens": 0, "input_tokens": 0}
                        dec_ms, committed = None, 0
                        status, notes = "error", str(exc)[:300]
                    pure_tok_s = round((committed + 1) / (dec_ms / 1000.0), 2) if (dec_ms and dec_ms > 0) else res["http_tok_s"]
                    overhead_ms = round(max(0.0, res["wall_s"] * 1000.0 - (dec_ms or 0.0)), 1)
                    rec = make_record(
                        suite="engine_decode",
                        task=prompt_id,
                        model=f"inkling-2-mini-{model}",
                        config={
                            "arm": arm_name,
                            "label": arm["label"],
                            "kv_mode": arm["kv_mode"],
                            "drafter": arm["drafter"],
                            "loop_escape": arm["loop_escape"],
                            "decoding": mode,
                            "max_tokens": max_tokens,
                            "transport": "http_serve",
                        },
                        metrics={
                            "decode_tok_s": pure_tok_s,
                            "e2e_http_tok_s": res["http_tok_s"],
                            "decode_ms": dec_ms,
                            "prefill_plus_http_ms": overhead_ms,
                            "decode_tokens": res["output_tokens"],
                            "input_tokens": res["input_tokens"],
                            "wall_s": res["wall_s"],
                            "load_s": round(load_s, 2),
                            "stop_reason": res.get("stop_reason"),
                        },
                        status=status,
                        notes=notes,
                    )
                    append_jsonl(out_paths["decode"], rec)
                    print(
                        f"     -> {res['output_tokens']} tok: pure={pure_tok_s:.2f} tok/s "
                        f"(e2e HTTP={res['http_tok_s']:.2f} tok/s, prefill+HTTP={overhead_ms:.0f} ms)",
                        flush=True,
                    )

        if "needle" in suites and arm_name in ("kv8_default", "fp16_exact", "kv4_sparse"):
            depths = [("10pct", 0.10), ("50pct", 0.50), ("90pct", 0.90)]
            for ctx_len in needle_contexts:
                for depth_label, depth_frac in depths:
                    code = f"KESTREL-{ctx_len // 1000:02d}{int(depth_frac * 100):02d}-{(ctx_len * 7 + int(depth_frac * 97)) % 899 + 100}"
                    prompt = build_needle_prompt(ctx_len, depth_frac, code)
                    print(f"  [needle] arm={arm_name} ctx~{ctx_len} depth={depth_label} code={code} ...", flush=True)
                    try:
                        timeout_s = max(300, ctx_len // 100)
                        res = post_message(port, prompt=prompt, max_tokens=1024, temperature=0.0, timeout_s=timeout_s)
                        status, notes = "ok", ""
                    except Exception as exc:
                        res = {"wall_s": 0.0, "http_tok_s": 0.0, "output_tokens": 0, "input_tokens": 0, "text": ""}
                        status, notes = "error", str(exc)[:300]
                    matched = code in res.get("text", "")
                    rec = make_record(
                        suite="kv_needle",
                        task=f"needle_{ctx_len // 1000}k_{depth_label}",
                        model=f"inkling-2-mini-{model}",
                        config={
                            "arm": arm_name,
                            "label": arm["label"],
                            "kv_mode": arm["kv_mode"],
                            "target_ctx": ctx_len,
                            "depth": depth_label,
                        },
                        metrics={
                            "input_tokens": res["input_tokens"],
                            "output_tokens": res["output_tokens"],
                            "wall_s": res["wall_s"],
                            "expected_code": code,
                            "exact_match": matched,
                            "response_excerpt": res.get("text", "")[:240],
                        },
                        status=status,
                        notes=notes,
                    )
                    append_jsonl(out_paths["needle"], rec)
                    print(
                        f"     -> in={res['input_tokens']} tok out={res['output_tokens']} match={matched} wall={res['wall_s']:.2f}s",
                        flush=True,
                    )

        if "writing" in suites and arm_name in ("kv8_default", "fp16_exact", "kv4_sparse"):
            for item in WRITING_PROMPTS:
                print(f"  [writing] arm={arm_name} prompt={item['id']} ...", flush=True)
                try:
                    res = post_message(port, prompt=item["prompt"], max_tokens=2048, temperature=0.7)
                    status, notes = "ok", ""
                except Exception as exc:
                    res = {"wall_s": 0.0, "http_tok_s": 0.0, "output_tokens": 0, "input_tokens": 0, "text": ""}
                    status, notes = "error", str(exc)[:300]
                text = res.get("text", "")
                rec = make_record(
                    suite="writing_freeform",
                    task=item["id"],
                    model=f"inkling-2-mini-{model}",
                    config={
                        "arm": arm_name,
                        "label": arm["label"],
                        "kv_mode": arm["kv_mode"],
                        "temp": 0.7,
                        "seed": 42,
                    },
                    metrics={
                        "decode_tok_s": res["http_tok_s"],
                        "output_tokens": res["output_tokens"],
                        "wall_s": res["wall_s"],
                        "word_count": len(text.split()),
                        "paragraph_count": len([p for p in text.split("\n\n") if p.strip()]),
                        "title": item["title"],
                        "genre": item["genre"],
                        "prompt": item["prompt"],
                        "output_text": text,
                    },
                    status=status,
                    notes=notes,
                )
                append_jsonl(out_paths["writing"], rec)
                print(
                    f"     -> words={len(text.split())} tok={res['output_tokens']} ({res['http_tok_s']:.2f} tok/s)",
                    flush=True,
                )
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
        stderr_log.close()
        stderr_path.unlink(missing_ok=True)
        time.sleep(0.5)


def run_cli_arm(
    bin_path: Path,
    model: str,
    arm_name: str,
    *,
    suites: set[str],
    decode_modes: list[str],
    max_tokens: int,
    needle_contexts: list[int],
    out_paths: dict[str, Path],
) -> None:
    """Fallback runner using `inkspren run` for modes not exposed on `serve` (e.g. `--kv4 sparse`)."""
    arm = DEFAULT_ARMS[arm_name]
    if "decode" in suites:
        for mode in decode_modes:
            mode_flags = ["--greedy"] if mode == "greedy" else ["--temp", "0.7", "--seed", "42"]
            for prompt_id, prompt in DECODE_PROMPTS:
                args = [
                    "run", "--model", model, "--max-tokens", str(max_tokens), "--effort", "0.2",
                    *mode_flags, *arm["flags"], "--prompt", prompt,
                ]
                print(f"  [cli-decode] arm={arm_name} mode={mode} prompt={prompt_id} ...", flush=True)
                t0 = time.monotonic()
                proc = subprocess.run([str(bin_path), *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=240)
                stats = parse_stderr_stats(proc.stderr)
                stats["wall_s"] = round(time.monotonic() - t0, 3)
                rec = make_record(
                    suite="engine_decode",
                    task=prompt_id,
                    model=f"inkling-2-mini-{model}",
                    config={
                        "arm": arm_name,
                        "label": arm["label"],
                        "kv_mode": arm["kv_mode"],
                        "drafter": arm["drafter"],
                        "loop_escape": arm["loop_escape"],
                        "decoding": mode,
                        "max_tokens": max_tokens,
                        "transport": "cli_run",
                    },
                    metrics=stats,
                    status="ok" if proc.returncode == 0 else f"error:{proc.returncode}",
                    notes="" if proc.returncode == 0 else proc.stderr[-400:],
                )
                append_jsonl(out_paths["decode"], rec)
                print(f"     -> decode={stats.get('decode_tok_s', '?')} tok/s", flush=True)

    if "needle" in suites:
        depths = [("10pct", 0.10), ("50pct", 0.50), ("90pct", 0.90)]
        with tempfile.TemporaryDirectory(prefix="inkspren-needle-cli-") as td:
            for ctx_len in needle_contexts:
                for depth_label, depth_frac in depths:
                    code = f"KESTREL-{ctx_len // 1000:02d}{int(depth_frac * 100):02d}-{(ctx_len * 7 + int(depth_frac * 97)) % 899 + 100}"
                    pf = Path(td) / f"needle_{ctx_len}_{depth_label}.txt"
                    pf.write_text(build_needle_prompt(ctx_len, depth_frac, code), encoding="utf-8")
                    args = [
                        "run", "--model", model, "--file", str(pf), "--max-tokens", "1024",
                        "--ctx", str(max(8192, ctx_len + 4096)), "--effort", "0.0", "--greedy", *arm["flags"],
                    ]
                    print(f"  [cli-needle] arm={arm_name} ctx~{ctx_len} depth={depth_label} code={code} ...", flush=True)
                    t0 = time.monotonic()
                    proc = subprocess.run([str(bin_path), *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=300)
                    stats = parse_stderr_stats(proc.stderr)
                    text = proc.stdout.strip()
                    matched = code in text
                    rec = make_record(
                        suite="kv_needle",
                        task=f"needle_{ctx_len // 1000}k_{depth_label}",
                        model=f"inkling-2-mini-{model}",
                        config={
                            "arm": arm_name,
                            "label": arm["label"],
                            "kv_mode": arm["kv_mode"],
                            "target_ctx": ctx_len,
                            "depth": depth_label,
                        },
                        metrics={
                            "input_tokens": stats.get("prefill_tokens", 0),
                            "output_tokens": stats.get("decode_tokens", 0),
                            "wall_s": round(time.monotonic() - t0, 3),
                            "expected_code": code,
                            "exact_match": matched,
                            "response_excerpt": text[:240],
                        },
                        status="ok" if proc.returncode == 0 else f"error:{proc.returncode}",
                        notes="" if proc.returncode == 0 else proc.stderr[-400:],
                    )
                    append_jsonl(out_paths["needle"], rec)
                    print(f"     -> in={stats.get('prefill_tokens', '?')} match={matched}", flush=True)

    if "writing" in suites:
        for item in WRITING_PROMPTS:
            args = [
                "run", "--model", model, "--max-tokens", "2048", "--effort", "0.2",
                "--temp", "0.7", "--seed", "42", *arm["flags"], "--prompt", item["prompt"],
            ]
            print(f"  [cli-writing] arm={arm_name} prompt={item['id']} ...", flush=True)
            t0 = time.monotonic()
            proc = subprocess.run([str(bin_path), *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=240)
            stats = parse_stderr_stats(proc.stderr)
            text = proc.stdout.strip()
            rec = make_record(
                suite="writing_freeform",
                task=item["id"],
                model=f"inkling-2-mini-{model}",
                config={
                    "arm": arm_name,
                    "label": arm["label"],
                    "kv_mode": arm["kv_mode"],
                    "temp": 0.7,
                    "seed": 42,
                },
                metrics={
                    "decode_tok_s": stats.get("decode_tok_s", 0.0),
                    "output_tokens": stats.get("decode_tokens", 0),
                    "wall_s": round(time.monotonic() - t0, 3),
                    "word_count": len(text.split()),
                    "paragraph_count": len([p for p in text.split("\n\n") if p.strip()]),
                    "title": item["title"],
                    "genre": item["genre"],
                    "prompt": item["prompt"],
                    "output_text": text,
                },
                status="ok" if proc.returncode == 0 else f"error:{proc.returncode}",
                notes="" if proc.returncode == 0 else proc.stderr[-400:],
            )
            append_jsonl(out_paths["writing"], rec)
            print(f"     -> words={len(text.split())} decode={stats.get('decode_tok_s', '?')} tok/s", flush=True)


def run_prefill_suite(bin_path: Path, model: str, arms: list[str], out_path: Path, lengths: list[int]) -> None:
    with tempfile.TemporaryDirectory(prefix="inkspren-prefill-") as td:
        for target_tok in lengths:
            prompt_text = build_prefill_prompt(target_tok)
            pf = Path(td) / f"prompt_{target_tok}.txt"
            pf.write_text(prompt_text, encoding="utf-8")
            ctx_need = max(4096, target_tok + 2048)
            for arm_name in arms:
                arm = DEFAULT_ARMS[arm_name]
                extra = [f for f in arm["flags"] if f not in ("--drafter", "off")]
                args = [
                    "run",
                    "--model",
                    model,
                    "--file",
                    str(pf),
                    "--max-tokens",
                    "16",
                    "--ctx",
                    str(ctx_need),
                    "--effort",
                    "0.0",
                    "--greedy",
                    "--drafter",
                    "off",
                    *extra,
                ]
                print(f"[prefill] arm={arm_name} target~{target_tok} tok ...", flush=True)
                t0 = time.monotonic()
                proc = subprocess.run([str(bin_path), *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=300)
                wall_s = time.monotonic() - t0
                stats = parse_stderr_stats(proc.stderr + "\n" + proc.stdout)
                stats["wall_s"] = round(wall_s, 3)
                stats["target_tokens"] = target_tok
                rec = make_record(
                    suite="engine_prefill",
                    task=f"prefill_{target_tok}",
                    model=f"inkling-2-mini-{model}",
                    config={
                        "arm": arm_name,
                        "label": arm["label"],
                        "kv_mode": arm["kv_mode"],
                        "drafter": "off",
                        "ctx": ctx_need,
                    },
                    metrics=stats,
                    status="ok" if proc.returncode == 0 else f"error:{proc.returncode}",
                    notes="" if proc.returncode == 0 else (proc.stderr + proc.stdout)[-400:],
                )
                append_jsonl(out_path, rec)
                print(
                    f"   -> rc={proc.returncode} prefill={stats.get('prefill_tokens', '?')} tok @ "
                    f"{stats.get('prefill_tok_s', '?')} tok/s ({stats.get('prefill_ms', '?')} ms)",
                    flush=True,
                )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", type=Path, default=REPO_ROOT / "target" / "release" / "inkspren")
    ap.add_argument("--model", default="iq3")
    ap.add_argument(
        "--suites",
        nargs="+",
        default=["decode", "prefill", "needle", "writing"],
        choices=["decode", "prefill", "needle", "writing"],
    )
    ap.add_argument(
        "--arms",
        nargs="+",
        default=["kv8_default", "fp16_exact", "kv4_sparse", "kv8_no_escape", "kv8_no_drafter"],
        choices=list(DEFAULT_ARMS.keys()),
    )
    ap.add_argument("--decode-modes", nargs="+", default=["greedy", "sampled"], choices=["greedy", "sampled"])
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--prefill-lengths", nargs="+", type=int, default=[2400, 11400, 32700])
    ap.add_argument("--needle-contexts", nargs="+", type=int, default=[4000, 16000])
    ap.add_argument("--out-prefix", default="rocm_matrix")
    ap.add_argument("--truncate", action="store_true")
    args = ap.parse_args()

    if not args.bin.exists():
        sys.exit(f"binary not found: {args.bin}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    suites = set(args.suites)
    out_paths = {s: RESULTS_DIR / f"{args.out_prefix}_{s}.jsonl" for s in ("decode", "prefill", "needle", "writing")}
    if args.truncate:
        for s in suites:
            if out_paths[s].exists():
                out_paths[s].unlink()

    if suites & {"decode", "needle", "writing"}:
        for arm_name in args.arms:
            run_serve_arm(
                args.bin,
                args.model,
                arm_name,
                suites=suites,
                decode_modes=args.decode_modes,
                max_tokens=args.max_tokens,
                needle_contexts=args.needle_contexts,
                out_paths=out_paths,
            )

    if "prefill" in suites:
        pf_arms = [a for a in args.arms if a in ("kv8_default", "fp16_exact", "kv4_sparse")] or args.arms
        run_prefill_suite(args.bin, args.model, pf_arms, out_paths["prefill"], args.prefill_lengths)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
