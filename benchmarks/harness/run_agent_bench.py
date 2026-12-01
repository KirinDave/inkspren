#!/usr/bin/env python3
"""Containerized Polytoken agent benchmark orchestrator.

Starts local `inkspren serve` (when targeting a local Inkling config) + the
UNIX-socket bridge, launches isolated Docker containers (with `--network none`
for offline coding/math/long-context tasks, or bridge + anti-spoiler proxy for
internet-enabled research benchmarks), executes tasks via `polytoken exec`,
grades results, and appends normalized inkspren.bench.v1 records to
benchmarks/results/.

Designed so long-haul sweeps can be invoked cleanly across any KV mode,
implant toggle, model checkpoint (including LuceLoop later), or GPT-6 Luna.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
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

HARNESS_DIR = Path(__file__).resolve().parent
DOCKER_IMAGE = "inkspren-bench-polytoken:latest"

KV_ARM_FLAGS: dict[str, list[str]] = {
    "kv8_default": [],
    "fp16_exact": ["--kv-exact"],
    "kv4_sparse": ["--kv4", "sparse"],
    "kv8_no_escape": ["--no-patch"],
    "kv8_no_drafter": ["--drafter", "off"],
}


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def ensure_docker_image(force_rebuild: bool = False) -> None:
    if not force_rebuild:
        chk = subprocess.run(["docker", "image", "inspect", DOCKER_IMAGE], capture_output=True)
        if chk.returncode == 0:
            return
    print(f"[harness] building docker image {DOCKER_IMAGE} ...", flush=True)
    subprocess.run(
        ["docker", "build", "-t", DOCKER_IMAGE, str(HARNESS_DIR)],
        check=True,
    )


def wait_for_inkspren(port: int, proc: subprocess.Popen[str], timeout_s: int = 180) -> None:
    url = f"http://127.0.0.1:{port}/v1/models"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"inkspren serve exited early (rc={proc.returncode}): {err[-600:]}")
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"inkspren serve did not become ready on port {port} within {timeout_s}s")


def load_dotenv(path: Path) -> dict[str, str]:
    """Parse KEY=VALUE pairs from a gitignored .env file without shell expansion."""
    vals: dict[str, str] = {}
    if not path.exists():
        return vals
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and v:
            vals[k] = v
    return vals


def extract_user_search_env(host_config: Path) -> dict[str, str]:
    """Read ONLY allow-listed search API keys from the user's polytoken config (never hooks/AGENTS.md)."""
    if not host_config.exists():
        return {}
    text = host_config.read_text(encoding="utf-8")
    # Try JSON first, otherwise scan `integrations.search.providers` safely via Python regex/line parser.
    found: dict[str, str] = {}
    key_map = {
        "brave": "BENCH_SEARCH_BRAVE_KEY",
        "tavily": "BENCH_SEARCH_TAVILY_KEY",
        "exa": "BENCH_SEARCH_EXA_KEY",
        "kagi": "BENCH_SEARCH_KAGI_KEY",
        "parallel": "BENCH_SEARCH_PARALLEL_KEY",
        "you": "BENCH_SEARCH_YOU_KEY",
    }
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text) or {}
        provs = ((data.get("integrations") or {}).get("search") or {}).get("providers") or {}
        for pname, env_name in key_map.items():
            entry = provs.get(pname) or {}
            if entry.get("enabled", True) and isinstance(entry.get("key"), str) and entry["key"].strip():
                val = entry["key"].strip()
                if val.startswith("${") and val.endswith("}"):
                    val = os.environ.get(val[2:-1], "")
                if val:
                    found[env_name] = val
    except Exception:
        pass
    return found


def grade_task(task: dict[str, Any], output_text: str, work_dir: Path) -> tuple[bool | None, dict[str, Any]]:
    grader = task.get("grader", "none")
    if grader == "exact_number":
        expected = str(task["expected"]).strip()
        # Look for \boxed{...} or final number token.
        m = re.findall(r"\\boxed\{([^}]+)\}", output_text)
        extracted = m[-1].strip() if m else None
        if extracted is None:
            nums = re.findall(r"-?\d+(?:\.\d+)?", output_text)
            extracted = nums[-1] if nums else ""
        passed = extracted.lstrip("0") == expected.lstrip("0") if expected.isdigit() else extracted == expected
        return passed, {"expected": expected, "extracted": extracted}
    if grader == "exact_choice":
        expected = str(task["expected"]).strip().upper()
        m = re.findall(r"\b([A-D])\b", output_text.upper())
        extracted = m[-1] if m else ""
        return extracted == expected, {"expected": expected, "extracted": extracted}
    if grader == "contains":
        expected = str(task["expected"])
        return (expected in output_text), {"expected": expected}
    if grader == "normalized_contains":
        expected = str(task["expected"]).strip()
        norm_out = re.sub(r"\s+", " ", output_text.lower())
        norm_exp = re.sub(r"\s+", " ", expected.lower())
        return (bool(norm_exp) and norm_exp in norm_out), {"expected": expected}
    if grader == "shell_test":
        cmd = task["test_cmd"]
        res = subprocess.run(cmd, shell=True, cwd=work_dir, capture_output=True, text=True, timeout=120)
        return (res.returncode == 0), {"test_rc": res.returncode, "test_tail": (res.stdout + res.stderr)[-400:]}
    if grader == "constraints":
        checks = task.get("checks", {})
        details: dict[str, Any] = {}
        ok = True
        if "exact_paragraphs" in checks:
            paras = [p for p in output_text.strip().split("\n\n") if p.strip()]
            details["paragraphs"] = len(paras)
            ok &= len(paras) == int(checks["exact_paragraphs"])
        if "forbid_substring" in checks:
            for sub in checks["forbid_substring"]:
                hit = sub in output_text
                details[f"forbid_{sub}"] = not hit
                ok &= not hit
        if "final_sentence_words" in checks:
            sents = [s.strip() for s in re.split(r"[.!?]+", output_text.strip()) if s.strip()]
            last_words = len(sents[-1].split()) if sents else 0
            details["final_sentence_words"] = last_words
            ok &= last_words == int(checks["final_sentence_words"])
        return ok, details
    return None, {}


def run_container_task(
    *,
    polytoken_bin: Path,
    sock_path: Path | None,
    model_ref: str,
    prompt: str,
    internet: bool,
    max_tool_turns: int,
    timeout_s: int,
    work_dir: Path,
    out_dir: Path,
    extra_env: dict[str, str],
    codex_auth_dir: Path | None = None,
) -> tuple[int, str, str, float]:
    cmd = [
        "docker",
        "run",
        "--rm",
        "-v",
        f"{polytoken_bin}:/usr/local/bin/polytoken:ro",
        "-v",
        f"{work_dir}:/bench/work",
        "-v",
        f"{out_dir}:/bench/out",
        "-e",
        f"BENCH_DEFAULT_MODEL={model_ref}",
        "-e",
        f"BENCH_MAX_TOOL_TURNS={max_tool_turns}",
        "-e",
        f"BENCH_INTERNET={'1' if internet else '0'}",
    ]
    if sock_path is not None:
        cmd += ["-v", f"{sock_path}:/bench/run/inkspren.sock"]
    if not internet:
        cmd += ["--network", "none"]
    if codex_auth_dir is not None and codex_auth_dir.exists():
        cmd += [
            "-v",
            f"{codex_auth_dir}:/bench/home/.codex:ro",
            "-e",
            "BENCH_ENABLE_CODEX=1",
        ]
    for k, v in extra_env.items():
        cmd += ["-e", f"{k}={v}"]

    cmd += [
        DOCKER_IMAGE,
        "polytoken",
        "exec",
        "--accept-license-terms",
        "--model",
        model_ref,
        "--max-tool-turns",
        str(max_tool_turns),
        prompt,
    ]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout_s)
    return proc.returncode, proc.stdout, proc.stderr, time.monotonic() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite", required=True, help="Logical suite name (e.g. terminal_bench_v2_1, deepswe_v1_1, apex_2025, deepsearch_qa, writing_freeform)")
    ap.add_argument("--tasks", type=Path, required=True, help="JSONL task deck: {id, prompt, grader?, expected?, checks?, work_src?, test_cmd?}")
    ap.add_argument("--target", choices=["inkspren", "gpt-6-luna"], default="inkspren")
    ap.add_argument("--model", default="iq3", help="Local Inkling model preset or GGUF path (for --target inkspren)")
    ap.add_argument("--arm", default="kv8_default", choices=list(KV_ARM_FLAGS.keys()))
    ap.add_argument("--inkspren-bin", type=Path, default=REPO_ROOT / "target" / "release" / "inkspren")
    ap.add_argument("--polytoken-bin", type=Path, default=Path(shutil.which("polytoken") or "/home/orual/.local/bin/polytoken"))
    ap.add_argument("--internet", action="store_true", help="Enable container internet behind anti-spoiler proxy + search keys")
    ap.add_argument("--judge-url", default=os.environ.get("BENCH_JUDGE_URL", ""), help="Optional OpenAI-compatible chat completions URL for Tier-2 anti-spoiler judge (e.g. gpt-6-luna)")
    ap.add_argument("--judge-model", default=os.environ.get("BENCH_JUDGE_MODEL", "gpt-6-luna"), help="Model name for Tier-2 anti-spoiler judge")
    ap.add_argument("--judge-api-key", default=os.environ.get("BENCH_JUDGE_API_KEY", ""), help="API key for Tier-2 anti-spoiler judge")
    ap.add_argument("--spice-level", type=int, default=2, choices=[0, 1, 2], help="Polytoken daemon.spice_level (default: 2)")
    ap.add_argument("--allow-subagents", action="store_true", help="Enable subagent tools (disabled by default for single-GPU clarity)")
    ap.add_argument("--max-tool-turns", type=int, default=30)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--limit", type=int, default=0, help="Run only first N tasks (0 = all)")
    ap.add_argument("--log-tokens", action="store_true", help="Pass --serve-log-tokens to inkspren serve")
    ap.add_argument(
        "--llm-judge-model",
        default="",
        help="Optional local albedo proxy model (e.g. codex/gpt-6.2-sol) for LLM-as-a-judge grading + reasoning audit log",
    )
    ap.add_argument("--llm-judge-effort", default="low", help="Reasoning effort for --llm-judge-model (default: low)")
    ap.add_argument("--rebuild-image", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    ensure_docker_image(force_rebuild=args.rebuild_image)

    tasks = [json.loads(l) for l in args.tasks.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit > 0:
        tasks = tasks[: args.limit]

    dotenv_vals = load_dotenv(HARNESS_DIR / ".env")
    out_path = args.out or (RESULTS_DIR / f"agent_{args.suite}_{args.target}_{args.arm}.jsonl")
    extra_env: dict[str, str] = {
        "BENCH_SPICE_LEVEL": str(args.spice_level),
        "BENCH_ALLOW_SUBAGENTS": "1" if args.allow_subagents else "0",
        "BENCH_SUITE_HINT": args.suite,
    }
    for env_k in ("BENCH_JUDGE_KIND", "TYPESAFE_API_KEY", "BENCH_JEV_MODEL", "BENCH_JEV_THRESHOLD", "BENCH_JUDGE_CMD"):
        val = os.environ.get(env_k) or dotenv_vals.get(env_k, "")
        if val:
            extra_env[env_k] = val
    judge_url = args.judge_url or dotenv_vals.get("BENCH_JUDGE_URL", "")
    judge_model = args.judge_model or dotenv_vals.get("BENCH_JUDGE_MODEL", "gpt-6-luna")
    judge_key = args.judge_api_key or dotenv_vals.get("BENCH_JUDGE_API_KEY", "") or dotenv_vals.get("OPENAI_API_KEY", "")
    if judge_url:
        extra_env["BENCH_JUDGE_URL"] = judge_url
        extra_env["BENCH_JUDGE_MODEL"] = judge_model
        if judge_key:
            extra_env["BENCH_JUDGE_API_KEY"] = judge_key
    if args.internet:
        extra_env.update(extract_user_search_env(Path.home() / ".config" / "polytoken" / "config.yaml"))
        for k, v in dotenv_vals.items():
            if k.startswith("BENCH_SEARCH_"):
                extra_env[k] = v

    ink_proc: subprocess.Popen[str] | None = None
    bridge_proc: subprocess.Popen[str] | None = None
    tmp_run = Path(tempfile.mkdtemp(prefix="inkspren-bench-run-"))
    sock_path: Path | None = None

    try:
        if args.target == "inkspren":
            port = find_free_port()
            serve_cmd = [
                str(args.inkspren_bin),
                "serve",
                "--model",
                args.model,
                "--port",
                str(port),
                "--parking-ram-mib",
                "32768",
                *KV_ARM_FLAGS[args.arm],
            ]
            if args.log_tokens:
                serve_cmd.append("--serve-log-tokens")
            print(f"[harness] launching local server: {' '.join(serve_cmd)}", flush=True)
            ink_proc = subprocess.Popen(
                serve_cmd,
                cwd=REPO_ROOT,
                stdout=None if args.log_tokens else subprocess.PIPE,
                stderr=None if args.log_tokens else subprocess.PIPE,
                text=True,
            )
            wait_for_inkspren(port, ink_proc)
            sock_path = tmp_run / "inkspren.sock"
            bridge_proc = subprocess.Popen(
                [sys.executable, str(HARNESS_DIR / "uds_bridge.py"), "host", "--socket", str(sock_path), "--port", str(port)]
            )
            time.sleep(0.2)
            model_ref = "inkspren/inkling-2-mini"
            model_label = f"inkling-2-mini-{args.model}"
            codex_auth = None
        else:
            model_ref = "codex/gpt-6-luna" if (Path.home() / ".codex").exists() else "openai/gpt-6-luna"
            model_label = "gpt-6-luna"
            openai_key = os.environ.get("OPENAI_API_KEY") or dotenv_vals.get("OPENAI_API_KEY", "")
            if openai_key:
                extra_env["OPENAI_API_KEY"] = openai_key
            codex_auth = Path.home() / ".codex"
            args.internet = True  # cloud API requires egress

        for idx, task in enumerate(tasks, 1):
            tid = task["id"]
            work_dir = tmp_run / f"work_{idx}_{tid}"
            out_dir = tmp_run / f"out_{idx}_{tid}"
            work_dir.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)
            if task.get("work_src"):
                shutil.copytree(task["work_src"], work_dir, dirs_exist_ok=True)

            print(f"[agent:{args.suite}] ({idx}/{len(tasks)}) task={tid} target={args.target} arm={args.arm} ...", flush=True)
            rc, stdout, stderr, wall_s = run_container_task(
                polytoken_bin=args.polytoken_bin,
                sock_path=sock_path,
                model_ref=model_ref,
                prompt=task["prompt"],
                internet=args.internet,
                max_tool_turns=args.max_tool_turns,
                timeout_s=args.timeout,
                work_dir=work_dir,
                out_dir=out_dir,
                extra_env=extra_env,
                codex_auth_dir=codex_auth,
            )
            passed, grade_meta = grade_task(task, stdout, work_dir)
            if args.llm_judge_model and task.get("expected") is not None:
                from llm_judge import judge_answer

                jres = judge_answer(
                    suite=args.suite,
                    task_id=tid,
                    question=task["prompt"],
                    expected=str(task["expected"]),
                    output_text=stdout.strip(),
                    judge_model=args.llm_judge_model,
                    judge_effort=args.llm_judge_effort,
                )
                grade_meta["heuristic_passed"] = passed
                grade_meta.update(jres)
                if not jres.get("judge_error"):
                    passed = bool(jres["judge_passed"])
            proxy_blocked = 0
            proxy_log = out_dir / "proxy.jsonl"
            if proxy_log.exists():
                proxy_blocked = sum(1 for l in proxy_log.read_text().splitlines() if '"blocked": true' in l)

            rec = make_record(
                suite=f"agent_{args.suite}",
                task=tid,
                model=model_label,
                config={
                    "target": args.target,
                    "arm": args.arm,
                    "internet": args.internet,
                    "max_tool_turns": args.max_tool_turns,
                    "harness": "polytoken-docker",
                },
                metrics={
                    "passed": passed,
                    "wall_s": round(wall_s, 3),
                    "proxy_blocked_requests": proxy_blocked,
                    "output_chars": len(stdout.strip()),
                    "output_text": stdout.strip() if task.get("save_output") else stdout.strip()[:1200],
                    **grade_meta,
                },
                status="ok" if rc == 0 else f"error:{rc}",
                notes="" if rc == 0 else stderr[-400:],
            )
            append_jsonl(out_path, rec)
            print(f"   -> rc={rc} passed={passed} wall={wall_s:.1f}s proxy_blocked={proxy_blocked}", flush=True)
    finally:
        for p in (bridge_proc, ink_proc):
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()
        shutil.rmtree(tmp_run, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
