#!/usr/bin/env python3
"""Run official Harbor-based benchmarks against local `inkspren serve`.

Supports exact stock harnesses inside isolated Docker containers via `uvx harbor`:
  - deepswe_v1_1:        datacurve/deep-swe              (mini-swe-agent==2.4.6)
  - terminal_bench_v2_1: harborframework/terminal-bench-2.1 (pi==0.83.0)
  - terminal_bench_v4_0: harborframework/terminal-bench@v4.0.0 (mini-swe-agent==2.4.6)

Single-GPU discipline: runs strictly `--n-concurrent 1` against a local
`inkspren serve --host 172.17.0.1` instance (reachable from Docker containers
over the `docker0` bridge without exposing LAN access).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))
import schema  # noqa: E402

HARBOR_JOBS_ROOT = Path.home() / ".cache" / "inkspren-bench" / "harbor-jobs"
DEFAULT_BRIDGE_HOST = "172.17.0.1"
DEFAULT_MODEL_ID = "inkling-2-mini"

SUITES: dict[str, dict[str, Any]] = {
    "deepswe_v1_1": {
        "suite_id": "eval_deepswe_v1_1",
        "label": "DeepSWE v1.1",
        "repo": "https://huggingface.co/datasets/datacurve/deep-swe",
        "agent": "mini-swe-agent",
        "agent_version": "2.4.6",
        "default_n_tasks": 16,
    },
    "terminal_bench_v2_1": {
        "suite_id": "eval_terminal_bench_v2_1",
        "label": "Terminal-Bench v2.1",
        "repo": "https://huggingface.co/datasets/harborframework/terminal-bench-2.1",
        "agent": "pi",
        "agent_version": "0.83.0",
        "default_n_tasks": 16,
    },
    "terminal_bench_v4_0": {
        "suite_id": "eval_terminal_bench_v4_0",
        "label": "Terminal-Bench v4.0",
        "repo": "https://huggingface.co/datasets/harborframework/terminal-bench@v4.0.0",
        "agent": "mini-swe-agent",
        "agent_version": "2.4.6",
        "default_n_tasks": 16,
    },
    "complex_constraints_v1_1": {
        "suite_id": "eval_complex_constraints_v1_1",
        "label": "ComplexConstraints v1.1 (2 public samples)",
        "repo": "https://huggingface.co/datasets/surgeai/ComplexConstraints-v1.1",
        "agent": "mini-swe-agent",
        "agent_version": "2.4.6",
        "default_n_tasks": 2,
    },
}

ARMS: dict[str, dict[str, Any]] = {
    "kv8_default": {
        "label": "KV8 default (DFlash2 + loop-escape)",
        "kv_mode": "kv8_auto_sparse",
        "extra_flags": [],
    },
    "kv4_sparse": {
        "label": "KV4 sparse (from tok 0)",
        "kv_mode": "kv4_sparse",
        "extra_flags": ["--kv4", "sparse"],
    },
}


def pick_free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def wait_for_server(base_url: str, timeout_s: float = 180.0) -> None:
    deadline = time.time() + timeout_s
    url = f"{base_url.rstrip('/')}/v1/models"
    last_err: Exception | None = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3.0) as r:
                if r.status == 200:
                    return
        except Exception as e:
            last_err = e
        time.sleep(0.5)
    raise RuntimeError(f"inkspren serve did not become ready at {url}: {last_err}")


def start_inkspren_server(
    *,
    binary: Path,
    host: str,
    port: int,
    arm: str,
    effort: str,
    log_tokens: bool,
    cartridge_dirs: list[str] | None = None,
    cartridge_warm_tail: int = 0,
) -> subprocess.Popen[bytes]:
    arm_cfg = ARMS[arm]
    cmd = [
        str(binary),
        "serve",
        "--model",
        "iq3",
        "--host",
        host,
        "--port",
        str(port),
        "--effort",
        effort,
        "--parking-ram-mib",
        "32768",
        *arm_cfg["extra_flags"],
    ]
    if log_tokens:
        cmd.append("--serve-log-tokens")
    for cdir in (cartridge_dirs or []):
        cmd.extend(["--cartridge-dir", cdir])
    if cartridge_warm_tail > 0:
        cmd.extend(["--cartridge-warm-tail", str(cartridge_warm_tail)])
    print(f"[harbor-runner] starting: {' '.join(cmd)}", flush=True)
    return subprocess.Popen(cmd, cwd=str(REPO_ROOT))


def litellm_registry_payload(model_id: str) -> dict[str, Any]:
    entry = {
        "max_tokens": 1000000,
        "max_input_tokens": 10000000,
        "max_output_tokens": 1000000,
        "input_cost_per_token": 0.0,
        "output_cost_per_token": 0.0,
        "litellm_provider": "anthropic",
        "mode": "chat",
        "supports_function_calling": True,
        "supports_parallel_function_calling": True,
        "supports_prompt_caching": True,
    }
    return {
        model_id: entry,
        f"anthropic/{model_id}": entry,
    }


def build_harbor_cmd(
    *,
    suite_key: str,
    base_url: str,
    bridge_host: str,
    jobs_dir: Path,
    job_name: str,
    n_tasks: int | None,
    include_tasks: list[str],
    exclude_tasks: list[str],
    effort: str,
    timeout_mult: float,
    registry_file: Path | None,
    extra_compose: Path | None,
    dry_run: bool,
) -> list[str]:
    spec = SUITES[suite_key]
    agent = spec["agent"]
    cmd = [
        "uvx",
        "harbor",
        "run",
        "--repo",
        spec["repo"],
        "--agent",
        agent,
        "--model",
        f"anthropic/{DEFAULT_MODEL_ID}",
        "--base-url",
        base_url,
        "--api-format",
        "anthropic_messages",
        "--allow-agent-host",
        bridge_host,
        "--skip-credential-checks",
        "--n-concurrent",
        "1",
        "--jobs-dir",
        str(jobs_dir),
        "--job-name",
        job_name,
        "--timeout-multiplier",
        str(timeout_mult),
        "--ak",
        f"version={spec['agent_version']}",
        "--ak",
        f"reasoning_effort={effort}",
        "--yes",
    ]
    if agent == "mini-swe-agent":
        cmd.extend(["--ak", "cost_limit=0", "--ak", "max_tokens=1000000"])
        if registry_file is not None:
            cmd.extend(["--ak", f"litellm_model_registry_file={registry_file}"])
    elif agent == "pi":
        cmd.extend(
            [
                "--ak",
                "model_api=anthropic-messages",
                "--ak",
                "context_window=10000000",
                "--ak",
                "max_output_tokens=1000000",
            ]
        )

    if extra_compose is not None:
        cmd.extend(["--extra-docker-compose", str(extra_compose)])
    for pat in include_tasks:
        cmd.extend(["--include-task-name", pat])
    for pat in exclude_tasks:
        cmd.extend(["--exclude-task-name", pat])
    if n_tasks is not None and n_tasks > 0:
        cmd.extend(["--n-tasks", str(n_tasks)])
    if dry_run:
        cmd.append("--print-config")
    return cmd


def _parse_iso_duration(start: str | None, end: str | None) -> float:
    if not start or not end:
        return 0.0
    try:
        t0 = datetime.fromisoformat(start.replace("Z", "+00:00"))
        t1 = datetime.fromisoformat(end.replace("Z", "+00:00"))
        return max(0.0, (t1 - t0).total_seconds())
    except Exception:
        return 0.0


def ingest_harbor_job(
    *,
    job_dir: Path,
    suite_key: str,
    arm: str,
    effort: str,
) -> list[dict[str, Any]]:
    spec = SUITES[suite_key]
    arm_cfg = ARMS[arm]
    trial_files = sorted(job_dir.glob("*/result.json"))
    records: list[dict[str, Any]] = []

    for tf in trial_files:
        try:
            tr = json.loads(tf.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[harbor-runner] warn: failed to parse {tf}: {e}", file=sys.stderr)
            continue
        task_name = str(tr.get("task_name") or tf.parent.name)
        vr = tr.get("verifier_result") or {}
        rewards = vr.get("rewards") or {}
        reward_val: float | None = None
        if isinstance(rewards, dict) and rewards:
            first_v = rewards.get("reward", next(iter(rewards.values())))
            try:
                reward_val = float(first_v)
            except (TypeError, ValueError):
                reward_val = None

        exc = tr.get("exception_info")
        ar = tr.get("agent_result") or {}
        wall_s = _parse_iso_duration(tr.get("started_at"), tr.get("finished_at"))
        in_tok = int(ar.get("n_input_tokens") or 0)
        out_tok = int(ar.get("n_output_tokens") or 0)
        cache_tok = int(ar.get("n_cache_tokens") or 0)

        passed = (reward_val is not None and reward_val >= 1.0) if exc is None else False
        status = "ok" if (exc is None and reward_val is not None) else "error"
        notes = ""
        if exc:
            notes = str(exc.get("exception_type") or exc.get("exception_message") or exc)[:200]

        rec = schema.make_record(
            suite=spec["suite_id"],
            task=task_name,
            model="inkling-2-mini-iq3",
            config={
                "arm": arm,
                "label": arm_cfg["label"],
                "kv_mode": arm_cfg["kv_mode"],
                "effort": effort,
                "harness": f"harbor/{spec['agent']}@{spec['agent_version']}",
                "dataset_repo": spec["repo"],
                "job_name": job_dir.name,
            },
            metrics={
                "passed": passed if status == "ok" else None,
                "reward": reward_val,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "cache_tokens": cache_tok,
                "wall_s": round(wall_s, 3),
                "proxy_blocked_requests": 0,
            },
            status=status,
            notes=notes,
        )
        records.append(rec)

    return records


def save_records(suite_key: str, arm: str, effort: str, new_records: list[dict[str, Any]]) -> Path:
    spec = SUITES[suite_key]
    suffix = "" if effort == "medium" else f"_{effort}"
    out_path = schema.RESULTS_DIR / f"{spec['suite_id']}_{arm}{suffix}.jsonl"
    existing: dict[str, dict[str, Any]] = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                existing[r["task"]] = r
    for r in new_records:
        prev = existing.get(r["task"])
        if prev is None or r["status"] == "ok" or prev["status"] != "ok":
            existing[r["task"]] = r
    ordered = [existing[k] for k in sorted(existing)]
    schema.write_jsonl(out_path, ordered)
    ok_n = sum(1 for r in ordered if r["status"] == "ok" and r["metrics"].get("passed") is True)
    graded_n = sum(1 for r in ordered if r["status"] == "ok" and r["metrics"].get("passed") is not None)
    err_n = sum(1 for r in ordered if r["status"] != "ok")
    pct = (100.0 * ok_n / graded_n) if graded_n else 0.0
    print(f"[harbor-runner] {spec['label']} ({arm}/{effort}): {ok_n}/{graded_n} ({pct:.1f}%) · {err_n} err -> {out_path}")
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Harbor official benchmarks on local inkspren serve")
    ap.add_argument("--suite", required=True, choices=sorted(SUITES.keys()))
    ap.add_argument("--arm", default="kv8_default", choices=sorted(ARMS.keys()))
    ap.add_argument("--effort", default="medium", choices=("low", "medium", "high", "xhigh"))
    ap.add_argument("--n-tasks", type=int, default=None, help="Max tasks to run (defaults to suite sub-sample)")
    ap.add_argument("--include", action="append", default=[], help="Glob task name(s) to include")
    ap.add_argument("--exclude", action="append", default=[], help="Glob task name(s) to exclude")
    ap.add_argument("--host", default=DEFAULT_BRIDGE_HOST, help="Host IP for inkspren serve (default 172.17.0.1)")
    ap.add_argument("--port", type=int, default=0, help="Port for inkspren serve (0 = auto)")
    ap.add_argument("--external-url", default="", help="Use an already-running server URL instead of spawning inkspren")
    ap.add_argument("--binary", default=str(REPO_ROOT / "target" / "release" / "inkspren"))
    ap.add_argument("--timeout-multiplier", type=float, default=2.0, help="Multiplier for agent/verifier timeouts (single GPU)")
    ap.add_argument("--log-tokens", action="store_true")
    ap.add_argument("--cartridge-dir", action="append", default=[], help="Pre-indexed .ikv cartridge directory or file for serve splicing (repeatable)")
    ap.add_argument("--cartridge-warm-tail", type=int, default=0, help="Trailing tokens of each spliced span to prefill normally for SWA/conv warmup")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved Harbor JobConfig without running GPU/Docker")
    ap.add_argument("--ingest-job", default="", help="Only ingest an existing Harbor job directory into results JSONL")
    ap.add_argument("--rebuild-report", action="store_true")
    ap.add_argument(
        "--network-mode",
        default="bridge",
        choices=("bridge", "host", "compose"),
        help="Docker network mode for Harbor's main container (`bridge` uses docker0 so 172.17.0.1 is reachable through NixOS firewall).",
    )
    args = ap.parse_args()

    if args.ingest_job:
        recs = ingest_harbor_job(
            job_dir=Path(args.ingest_job),
            suite_key=args.suite,
            arm=args.arm,
            effort=args.effort,
        )
        save_records(args.suite, args.arm, args.effort, recs)
        if args.rebuild_report:
            subprocess.run([sys.executable, str(REPO_ROOT / "benchmarks" / "report" / "build_report.py")], check=True)
        return 0

    spec = SUITES[args.suite]
    n_tasks = args.n_tasks if args.n_tasks is not None else (None if args.include else spec["default_n_tasks"])
    HARBOR_JOBS_ROOT.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    job_name = f"{args.suite}_{args.arm}_{args.effort}_{ts}"

    port = args.port or pick_free_port(args.host)
    base_url = args.external_url.rstrip("/") if args.external_url else f"http://{args.host}:{port}"

    with tempfile.TemporaryDirectory(prefix="inkspren_harbor_") as tmpdir:
        reg_path: Path | None = None
        if spec["agent"] == "mini-swe-agent":
            reg_path = Path(tmpdir) / "litellm_registry.json"
            reg_path.write_text(json.dumps(litellm_registry_payload(DEFAULT_MODEL_ID), indent=2), encoding="utf-8")

        extra_compose: Path | None = None
        if args.network_mode != "compose":
            extra_compose = Path(tmpdir) / "docker-compose-net.yaml"
            extra_compose.write_text(
                f"services:\n  main:\n    network_mode: {args.network_mode}\n",
                encoding="utf-8",
            )

        harbor_cmd = build_harbor_cmd(
            suite_key=args.suite,
            base_url=base_url,
            bridge_host=args.host,
            jobs_dir=HARBOR_JOBS_ROOT,
            job_name=job_name,
            n_tasks=n_tasks,
            include_tasks=args.include,
            exclude_tasks=args.exclude,
            effort=args.effort,
            timeout_mult=args.timeout_multiplier,
            registry_file=reg_path,
            extra_compose=extra_compose,
            dry_run=args.dry_run,
        )

        if args.dry_run:
            print("[harbor-runner] dry-run command:\n  " + " ".join(harbor_cmd), flush=True)
            return subprocess.run(harbor_cmd).returncode

        server_proc: subprocess.Popen[bytes] | None = None
        try:
            if not args.external_url:
                server_proc = start_inkspren_server(
                    binary=Path(args.binary),
                    host=args.host,
                    port=port,
                    arm=args.arm,
                    effort=args.effort,
                    log_tokens=args.log_tokens,
                    cartridge_dirs=args.cartridge_dir,
                    cartridge_warm_tail=args.cartridge_warm_tail,
                )
                wait_for_server(base_url)

            env = os.environ.copy()
            env.setdefault("ANTHROPIC_API_KEY", "inkspren-local")
            env["ANTHROPIC_API_BASE"] = base_url
            # Allow Harbor's `git clone` of gated HuggingFace datasets (e.g. datacurve/deep-swe)
            # to authenticate using the user's existing ~/.cache/huggingface/token without prompting.
            hf_tok_path = Path.home() / ".cache" / "huggingface" / "token"
            if hf_tok_path.exists():
                env.setdefault("GIT_TERMINAL_PROMPT", "0")
                env["GIT_CONFIG_COUNT"] = "1"
                env["GIT_CONFIG_KEY_0"] = "credential.https://huggingface.co.helper"
                env["GIT_CONFIG_VALUE_0"] = (
                    '!f() { test "$1" = get && printf "username=hf\\npassword=%s\\n" "$(cat ~/.cache/huggingface/token)"; }; f'
                )
            print("[harbor-runner] launching:\n  " + " ".join(harbor_cmd), flush=True)
            rc = subprocess.run(harbor_cmd, env=env).returncode
            print(f"[harbor-runner] harbor exited with code {rc}", flush=True)

            job_dir = HARBOR_JOBS_ROOT / job_name
            if job_dir.exists():
                recs = ingest_harbor_job(
                    job_dir=job_dir,
                    suite_key=args.suite,
                    arm=args.arm,
                    effort=args.effort,
                )
                save_records(args.suite, args.arm, args.effort, recs)
                if args.rebuild_report:
                    subprocess.run(
                        [sys.executable, str(REPO_ROOT / "benchmarks" / "report" / "build_report.py")],
                        check=True,
                    )
            return rc
        finally:
            if server_proc is not None and server_proc.poll() is None:
                server_proc.send_signal(signal.SIGTERM)
                try:
                    server_proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server_proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
