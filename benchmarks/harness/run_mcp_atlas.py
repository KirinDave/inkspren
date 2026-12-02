#!/usr/bin/env python3
"""Run official ScaleAI/MCP-Atlas tasks against local `inkspren serve`.

Architecture:
  - Runs the official prebuilt MCP-Atlas sandbox container
    (`ghcr.io/scaleapi/mcp-atlas:1.2.8`, 20 keyless default MCP servers +
    auto-enabled Exa if `BENCH_SEARCH_EXA_KEY` is in `benchmarks/harness/.env`).
  - Queries `POST /list-tools` from the sandbox and filters `ScaleAI/MCP-Atlas`
    to tasks whose `ENABLED_TOOLS` are all available in the running sandbox.
  - Executes a native Anthropic `/v1/messages` multi-turn tool-calling loop
    against local `inkspren serve` (with `x-conversation-id` + 32 GiB RAM
    prefix cache and optional `--serve-log-tokens`), dispatching every
    `tool_use` block to `POST /call-tool` on the sandbox.
  - Grades `GTFA_CLAIMS` coverage via local `albedo` (`codex/gpt-6.2-sol`)
    and logs full per-claim verdicts + reasoning to
    `benchmarks/results/judge_audit_mcp_atlas.jsonl`.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import secrets
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
HARNESS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))
sys.path.insert(0, str(HARNESS_DIR))
import schema  # noqa: E402
from llm_judge import DEFAULT_JUDGE_MODEL, _extract_json_obj, load_albedo_daemon  # noqa: E402

CACHE_DIR = Path.home() / ".cache" / "inkspren-bench"
SANDBOX_IMAGE = "ghcr.io/scaleapi/mcp-atlas:1.2.8"


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def load_dotenv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def fetch_mcp_atlas_rows(max_rows: int = 200) -> list[dict[str, Any]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / "mcp_atlas_rows.json"
    if cache_path.exists():
        rows = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(rows) >= max_rows:
            return rows

    tok_path = Path.home() / ".cache" / "huggingface" / "token"
    hdr = {"Authorization": f"Bearer {tok_path.read_text().strip()}"} if tok_path.exists() else {}
    rows: list[dict[str, Any]] = []
    offset = 0
    while len(rows) < max_rows:
        length = min(100, max_rows - len(rows))
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=ScaleAI/MCP-Atlas&config=default&split=train&offset={offset}&length={length}"
        )
        req = urllib.request.Request(url, headers=hdr)
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.loads(r.read().decode("utf-8"))
        batch = [x["row"] for x in data.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
        if len(batch) < length:
            break
    cache_path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return rows


def parse_enabled_tools(raw: Any) -> list[str]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            try:
                raw = ast.literal_eval(raw)
            except Exception:
                return []
    names: list[str] = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, str):
                names.append(item)
            elif isinstance(item, dict) and item.get("name"):
                names.append(str(item["name"]))
    return names


def parse_claims(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    if isinstance(raw, str):
        for parser in (json.loads, ast.literal_eval):
            try:
                v = parser(raw)
                if isinstance(v, list):
                    return [str(x).strip() for x in v if str(x).strip()]
            except Exception:
                pass
    return []


def wait_http_ok(url: str, headers: dict[str, str] | None = None, timeout_s: float = 180.0) -> None:
    deadline = time.time() + timeout_s
    last_err: Exception | None = None
    while time.time() < deadline:
        try:
            req = urllib.request.Request(url, headers=headers or {})
            with urllib.request.urlopen(req, timeout=5.0) as r:
                if r.status == 200:
                    return
        except Exception as e:
            last_err = e
        time.sleep(1.0)
    raise RuntimeError(f"endpoint not ready at {url}: {last_err}")


def sandbox_post(base_url: str, token: str, path: str, body: dict[str, Any] | None = None, timeout_s: float = 120.0) -> Any:
    data = json.dumps(body or {}).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}{path}",
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        return json.loads(r.read().decode("utf-8"))


def to_anthropic_tool(mcp_tool: dict[str, Any]) -> dict[str, Any]:
    schema_obj = mcp_tool.get("inputSchema") or {"type": "object", "properties": {}}
    if not isinstance(schema_obj, dict) or schema_obj.get("type") != "object":
        schema_obj = {"type": "object", "properties": {}}
    return {
        "name": str(mcp_tool["name"])[:64],
        "description": str(mcp_tool.get("description") or "")[:2000],
        "input_schema": schema_obj,
    }


def post_inkspren_messages(
    base_url: str,
    *,
    conv_id: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    system: str,
    max_tokens: int = 32768,
    temperature: float = 1.0,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": "inkling-2-mini",
        "max_tokens": max_tokens,
        "temperature": temperature,
        "system": system,
        "messages": messages,
        "tools": tools,
        "stream": False,
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/messages",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
            "x-conversation-id": conv_id,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        return json.loads(r.read().decode("utf-8"))


def judge_mcp_claims(
    *,
    task_id: str,
    prompt: str,
    claims: list[str],
    response_text: str,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    judge_effort: str = "low",
) -> dict[str, Any]:
    base_url, token = load_albedo_daemon()
    claims_block = "\n".join(f"{i+1}. {c}" for i, c in enumerate(claims))
    judge_prompt = (
        "You are an impartial, strict MCP-Atlas claim-coverage grader.\n"
        "Evaluate each ground-truth claim against the candidate's final response.\n"
        "For each claim, assign:\n"
        '  - "fulfilled" (1.0): clearly and accurately supported by the response\n'
        '  - "partially_fulfilled" (0.5): partially present or imprecise\n'
        '  - "not_fulfilled" (0.0): missing, wrong, or contradicted\n\n'
        f"=== TASK PROMPT ===\n{prompt[:3000]}\n\n"
        f"=== GROUND-TRUTH CLAIMS ({len(claims)}) ===\n{claims_block}\n\n"
        f"=== CANDIDATE FINAL RESPONSE ===\n{response_text[:8000]}\n\n"
        "Reply ONLY with strict JSON:\n"
        '{\n'
        '  "claims": [\n'
        '    {"index": 1, "status": "fulfilled"|"partially_fulfilled"|"not_fulfilled", "reason": "short phrase"}\n'
        '  ],\n'
        '  "summary_reasoning": "1-2 sentence overall assessment"\n'
        '}'
    )
    payload: dict[str, Any] = {
        "model": judge_model,
        "messages": [{"role": "user", "content": judge_prompt}],
        "temperature": 0.0,
        "max_tokens": 2048,
    }
    if judge_effort:
        payload["reasoning_effort"] = judge_effort
    req = urllib.request.Request(
        f"{base_url}/extensions/proxy/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
        method="POST",
    )
    t0 = time.monotonic()
    raw = ""
    err = ""
    parsed: dict[str, Any] = {}
    try:
        with urllib.request.urlopen(req, timeout=120.0) as r:
            data = json.loads(r.read().decode("utf-8"))
        raw = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        parsed = _extract_json_obj(raw)
    except Exception as exc:
        err = str(exc)

    wall_s = round(time.monotonic() - t0, 3)
    claim_results = parsed.get("claims") if isinstance(parsed.get("claims"), list) else []
    pts = 0.0
    for c in claim_results:
        st = str((c or {}).get("status", "")).lower()
        if st == "fulfilled":
            pts += 1.0
        elif st == "partially_fulfilled":
            pts += 0.5
    coverage = (pts / len(claims)) if claims else 0.0
    passed = (coverage >= 0.75) and not err

    audit_path = schema.RESULTS_DIR / "judge_audit_mcp_atlas.jsonl"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_row = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "suite": "mcp_atlas",
        "task": task_id,
        "question": prompt,
        "expected_claims": claims,
        "output_text": response_text,
        "judge_model": judge_model,
        "judge_passed": passed,
        "judge_score": round(coverage, 4),
        "claim_verdicts": claim_results,
        "judge_reasoning": str(parsed.get("summary_reasoning") or err),
        "judge_wall_s": wall_s,
        "raw_judge_response": raw,
    }
    with audit_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(audit_row, ensure_ascii=False) + "\n")

    return {
        "judge_model": judge_model,
        "judge_passed": passed,
        "score": round(coverage, 4),
        "claims_total": len(claims),
        "judge_reasoning": str(parsed.get("summary_reasoning") or err),
        "judge_wall_s": wall_s,
        "judge_error": err,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run ScaleAI/MCP-Atlas against local inkspren serve")
    ap.add_argument("--limit", type=int, default=1, help="Number of runnable tasks to execute")
    ap.add_argument("--max-turns", type=int, default=40, help="Max tool-use turns per task")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--arm", default="kv8_default")
    ap.add_argument("--binary", default=str(REPO_ROOT / "target" / "release" / "inkspren"))
    ap.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    ap.add_argument("--log-tokens", action="store_true")
    ap.add_argument("--probe-only", action="store_true", help="Start sandbox+mongo, report live tools & runnable task count, and exit (no GPU)")
    args = ap.parse_args()

    dotenv = load_dotenv(HARNESS_DIR / ".env")
    sandbox_port = pick_free_port()
    sandbox_token = secrets.token_hex(24)
    net_name = f"inkspren-mcp-net-{sandbox_port}"
    mongo_name = f"inkspren-mcp-mongo-{sandbox_port}"
    sandbox_name = f"inkspren-mcp-atlas-{sandbox_port}"
    sandbox_url = f"http://127.0.0.1:{sandbox_port}"

    uv_cfg_path = CACHE_DIR / "mcp_uv.toml"
    uv_cache_dir = CACHE_DIR / "mcp-uv-cache"
    uv_cache_dir.mkdir(parents=True, exist_ok=True)
    uv_cfg_path.write_text('exclude-newer = "2025-11-01T00:00:00Z"\n', encoding="utf-8")

    docker_cmd = [
        "docker", "run", "--rm", "--name", sandbox_name,
        "--network", net_name,
        "-p", f"127.0.0.1:{sandbox_port}:1984",
        "-e", f"SANDBOX_AUTH_TOKEN={sandbox_token}",
        "-e", f"MONGODB_CONNECTION_STRING=mongodb://{mongo_name}:27017",
        # Mount system-level /etc/uv/uv.toml + persistent clean cache so FastMCP's
        # stripped child env still resolves pre-mcp-2.x wheels and avoids baked mcp 2.x.
        "-v", f"{uv_cfg_path}:/etc/uv/uv.toml:ro",
        "-v", f"{uv_cache_dir}:/root/.cache/uv",
    ]
    key_map = [
        ("EXA_API_KEY", dotenv.get("EXA_API_KEY") or dotenv.get("BENCH_SEARCH_EXA_KEY", "")),
        ("BRAVE_API_KEY", dotenv.get("BRAVE_API_KEY", "")),
        ("GITHUB_TOKEN", dotenv.get("GITHUB_TOKEN") or dotenv.get("GH_TOKEN", "")),
        ("E2B_API_KEY", dotenv.get("E2B_API_KEY", "")),
        ("NPS_API_KEY", dotenv.get("NPS_API_KEY", "")),
        ("AIRTABLE_API_KEY", dotenv.get("AIRTABLE_API_KEY", "")),
        ("TWELVEDATA_API_KEY", dotenv.get("TWELVEDATA_API_KEY", "")),
        ("RIJKSMUSEUM_API_KEY", dotenv.get("RIJKSMUSEUM_API_KEY", "")),
        ("WEATHER_API_KEY", dotenv.get("WEATHER_API_KEY") or dotenv.get("OPENWEATHER_API_KEY", "")),
        ("OPENWEATHER_API_KEY", dotenv.get("OPENWEATHER_API_KEY") or dotenv.get("WEATHER_API_KEY", "")),
        ("ALCHEMY_API_KEY", dotenv.get("ALCHEMY_API_KEY", "")),
        ("NOTION_API_KEY", dotenv.get("NOTION_API_KEY", "")),
        ("SLACK_BOT_TOKEN", dotenv.get("SLACK_BOT_TOKEN", "")),
        ("GOOGLE_MAPS_API_KEY", dotenv.get("GOOGLE_MAPS_API_KEY", "")),
        ("BALLDONTLIE_API_KEY", dotenv.get("BALLDONTLIE_API_KEY", "")),
        ("OXYLABS_USERNAME", dotenv.get("OXYLABS_USERNAME", "")),
        ("OXYLABS_PASSWORD", dotenv.get("OXYLABS_PASSWORD", "")),
    ]
    enabled_key_names: list[str] = ["MONGODB_CONNECTION_STRING"]
    for env_k, env_v in key_map:
        if env_v:
            docker_cmd.extend(["-e", f"{env_k}={env_v}"])
            enabled_key_names.append(env_k)
    docker_cmd.append(SANDBOX_IMAGE)

    ink_port = pick_free_port()
    ink_url = f"http://127.0.0.1:{ink_port}"
    ink_cmd = [
        args.binary, "serve", "--model", "iq3",
        "--port", str(ink_port),
        "--effort", args.effort,
        "--parking-ram-mib", "32768",
    ]
    if args.log_tokens:
        ink_cmd.append("--serve-log-tokens")

    sandbox_proc: subprocess.Popen[bytes] | None = None
    ink_proc: subprocess.Popen[bytes] | None = None
    try:
        subprocess.run(["docker", "network", "create", net_name], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"[mcp-atlas] starting mongo:7 sidecar {mongo_name} ...", flush=True)
        subprocess.run(
            ["docker", "run", "-d", "--rm", "--name", mongo_name, "--network", net_name, "mongo:7"],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        print(f"[mcp-atlas] starting sandbox {sandbox_name} on :{sandbox_port} (keys: {', '.join(enabled_key_names)}) ...", flush=True)
        sandbox_proc = subprocess.Popen(docker_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not args.probe_only:
            print(f"[mcp-atlas] starting inkspren serve on :{ink_port} ...", flush=True)
            ink_proc = subprocess.Popen(ink_cmd, cwd=str(REPO_ROOT))

        wait_http_ok(f"{sandbox_url}/health", headers={"Authorization": f"Bearer {sandbox_token}"}, timeout_s=180.0)
        if not args.probe_only:
            wait_http_ok(f"{ink_url}/v1/models", timeout_s=180.0)

        all_tools = sandbox_post(sandbox_url, sandbox_token, "/list-tools")
        tool_map = {t["name"]: t for t in all_tools if isinstance(t, dict) and t.get("name")}
        print(f"[mcp-atlas] sandbox ready with {len(tool_map)} tools", flush=True)

        rows = fetch_mcp_atlas_rows(max_rows=500)
        runnable: list[tuple[dict[str, Any], list[str]]] = []
        missing_counter: dict[str, int] = {}
        for r in rows:
            en = parse_enabled_tools(r.get("ENABLED_TOOLS"))
            if en and all(name in tool_map for name in en):
                runnable.append((r, en))
            else:
                for name in en:
                    if name not in tool_map:
                        pref = name.split("_", 1)[0]
                        missing_counter[pref] = missing_counter.get(pref, 0) + 1
        print(f"[mcp-atlas] {len(runnable)}/{len(rows)} fetched tasks have 100% of ENABLED_TOOLS live in sandbox", flush=True)
        if args.probe_only:
            top_miss = sorted(missing_counter.items(), key=lambda kv: -kv[1])[:12]
            print("[mcp-atlas] top missing tool prefixes:", top_miss, flush=True)
            return 0

        out_path = schema.RESULTS_DIR / f"eval_mcp_atlas_{args.arm}.jsonl"
        for idx, (row, en_names) in enumerate(runnable[: args.limit], 1):
            tid = str(row["TASK"])
            prompt = str(row["PROMPT"])
            claims = parse_claims(row.get("GTFA_CLAIMS"))
            ant_tools = [to_anthropic_tool(tool_map[n]) for n in en_names]
            # Keep original name mapping in case any name was truncated at 64 chars
            name_lookup = {t["name"]: n for t, n in zip(ant_tools, en_names)}

            print(f"\n[mcp-atlas] ({idx}/{min(args.limit, len(runnable))}) task={tid} tools={len(ant_tools)} claims={len(claims)}", flush=True)
            messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
            conv_id = f"mcp-atlas-{tid}-{int(time.time())}"
            t0 = time.monotonic()
            tool_calls_n = 0
            tool_errors_n = 0
            final_text = ""
            stop_reason = ""
            turns = 0

            for turn in range(1, args.max_turns + 1):
                turns = turn
                resp = post_inkspren_messages(
                    ink_url,
                    conv_id=conv_id,
                    messages=messages,
                    tools=ant_tools,
                    system="You are a careful assistant with access to MCP tools. Use the provided tools to gather accurate facts, then provide a complete, well-supported final answer.",
                )
                stop_reason = str(resp.get("stop_reason") or "")
                content = resp.get("content") or []
                messages.append({"role": "assistant", "content": content})

                uses = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_use"]
                texts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
                if texts:
                    final_text = "\n".join(texts).strip()
                if not uses or stop_reason != "tool_use":
                    break

                results_blocks: list[dict[str, Any]] = []
                for u in uses:
                    tool_calls_n += 1
                    tname = name_lookup.get(u["name"], u["name"])
                    targs = u.get("input") if isinstance(u.get("input"), dict) else {}
                    try:
                        res_blocks = sandbox_post(
                            sandbox_url,
                            sandbox_token,
                            "/call-tool",
                            {"tool_name": tname, "tool_args": targs, "use_cache": True},
                        )
                        parts = []
                        for rb in (res_blocks if isinstance(res_blocks, list) else [res_blocks]):
                            if isinstance(rb, dict) and "text" in rb:
                                parts.append(str(rb["text"]))
                            else:
                                parts.append(json.dumps(rb, ensure_ascii=False))
                        txt = "\n".join(parts)[:16000]
                        results_blocks.append({"type": "tool_result", "tool_use_id": u["id"], "content": txt})
                    except Exception as exc:
                        tool_errors_n += 1
                        results_blocks.append({
                            "type": "tool_result",
                            "tool_use_id": u["id"],
                            "is_error": True,
                            "content": f"Tool error: {exc}"[:2000],
                        })
                messages.append({"role": "user", "content": results_blocks})

            if not final_text and messages and messages[-1]["role"] == "user":
                messages.append({
                    "role": "user",
                    "content": "You have reached the tool-call limit. Please provide your complete final answer now based on the evidence gathered so far.",
                })
                resp = post_inkspren_messages(
                    ink_url,
                    conv_id=conv_id,
                    messages=messages,
                    tools=[],
                    system="Provide your final answer clearly based on the tool results already gathered.",
                )
                stop_reason = str(resp.get("stop_reason") or "")
                texts = [b.get("text", "") for b in (resp.get("content") or []) if isinstance(b, dict) and b.get("type") == "text"]
                if texts:
                    final_text = "\n".join(texts).strip()

            wall_s = round(time.monotonic() - t0, 3)
            traj_dir = Path.home() / ".cache" / "inkspren-bench" / "trajectories" / f"mcp_atlas_{args.arm}"
            traj_dir.mkdir(parents=True, exist_ok=True)
            safe_tid = "".join(c if c.isalnum() or c in "._-" else "_" for c in str(tid))
            (traj_dir / f"{safe_tid}.json").write_text(
                json.dumps({"system": sys_prompt, "tools": ant_tools, "messages": messages}, indent=2),
                encoding="utf-8",
            )
            jres = judge_mcp_claims(
                task_id=tid,
                prompt=prompt,
                claims=claims,
                response_text=final_text,
                judge_model=args.judge_model,
            )
            rec = schema.make_record(
                suite="eval_mcp_atlas",
                task=tid,
                model="inkling-2-mini-iq3",
                config={
                    "arm": args.arm,
                    "effort": args.effort,
                    "harness": f"mcp-atlas:{SANDBOX_IMAGE}",
                    "tools_count": len(ant_tools),
                },
                metrics={
                    "passed": jres["judge_passed"],
                    "wall_s": wall_s,
                    "turns": turns,
                    "tool_calls": tool_calls_n,
                    "tool_errors": tool_errors_n,
                    "stop_reason": stop_reason,
                    "output_chars": len(final_text),
                    **jres,
                },
                status="ok",
                notes="",
            )
            schema.append_jsonl(out_path, rec)
            print(
                f"   -> passed={jres['judge_passed']} coverage={jres['score']:.2f} ({jres['claims_total']} claims) "
                f"turns={turns} tools={tool_calls_n} errs={tool_errors_n} wall={wall_s:.1f}s",
                flush=True,
            )
    finally:
        subprocess.run(["docker", "rm", "-f", sandbox_name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["docker", "rm", "-f", mongo_name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["docker", "network", "rm", net_name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if ink_proc is not None and ink_proc.poll() is None:
            ink_proc.send_signal(signal.SIGTERM)
            try:
                ink_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                ink_proc.kill()
        if sandbox_proc is not None and sandbox_proc.poll() is None:
            sandbox_proc.terminate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
