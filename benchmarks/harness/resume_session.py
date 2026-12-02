#!/usr/bin/env python3
"""Resume and interactively talk to Inkling at any step of a saved benchmark trajectory.

Supports:
  1. mini-swe-agent `*.traj.json` (SWE-bench Verified / Pro)
  2. Harbor ATIF `trajectory.json` (Terminal-Bench, DeepSWE, ComplexConstraints)
  3. Native Anthropic transcript JSON (`{"system": ..., "tools": [...], "messages": [...]}`)

Examples:
  # Inspect the step timeline of a SWE-bench run:
  python3 benchmarks/harness/resume_session.py path/to/django__django-13023.traj.json --list-steps

  # Jump in right after the run finished and interview Inkling:
  python3 benchmarks/harness/resume_session.py path/to/django__django-13023.traj.json

  # Branch mid-run right after step 10 against an already-running `inkspren serve`:
  python3 benchmarks/harness/resume_session.py path/to/django__django-13023.traj.json --step 10 --url http://127.0.0.1:8080
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODEL_ID = "inkling-2-mini"


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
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
    raise RuntimeError(f"inkspren serve not ready at {url}: {last_err}")


def _extract_thinking_from_mswea(msg: dict[str, Any]) -> str:
    parts: list[str] = []
    psf = msg.get("provider_specific_fields") or {}
    for tb in psf.get("thinking_blocks") or []:
        if isinstance(tb, dict) and tb.get("thinking"):
            parts.append(str(tb["thinking"]))
    if not parts and msg.get("reasoning_content"):
        parts.append(str(msg["reasoning_content"]))
    resp = (msg.get("extra") or {}).get("response") or {}
    choices = resp.get("choices") or []
    if not parts and choices:
        rm = (choices[0] or {}).get("message") or {}
        if rm.get("reasoning_content"):
            parts.append(str(rm["reasoning_content"]))
        for tb in (rm.get("thinking_blocks") or []):
            if isinstance(tb, dict) and tb.get("thinking"):
                parts.append(str(tb["thinking"]))
    return "\n".join(parts)


def _parse_json_obj(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            v = json.loads(raw)
            if isinstance(v, dict):
                return v
        except Exception:
            pass
        return {"raw": raw}
    return {}


def load_trajectory(path: Path) -> tuple[str | None, list[dict[str, Any]], list[dict[str, Any]]]:
    """Load any supported trajectory format into `(system, tools, anthropic_messages)`."""
    data = json.loads(path.read_text(encoding="utf-8"))

    # 1. Native Anthropic transcript JSON
    if isinstance(data, dict) and isinstance(data.get("messages"), list) and "trajectory_format" not in data:
        if all(
            isinstance(m, dict) and m.get("role") in ("user", "assistant")
            for m in data["messages"]
        ):
            system = data.get("system")
            tools = list(data.get("tools") or [])
            return (str(system) if system else None, tools, list(data["messages"]))

    # 2. Harbor ATIF trajectory.json
    if isinstance(data, dict) and isinstance(data.get("steps"), list):
        system_parts: list[str] = []
        messages: list[dict[str, Any]] = []
        tool_names: set[str] = set()
        call_seq = 0
        for step in data["steps"]:
            src = step.get("source")
            if src == "system":
                if step.get("message"):
                    system_parts.append(str(step["message"]))
            elif src == "user":
                messages.append({"role": "user", "content": str(step.get("message") or "")})
            elif src == "agent":
                blocks: list[dict[str, Any]] = []
                if step.get("reasoning_content"):
                    blocks.append({"type": "thinking", "thinking": str(step["reasoning_content"])})
                if step.get("message"):
                    blocks.append({"type": "text", "text": str(step["message"])})
                step_calls: list[tuple[str, str]] = []
                for tc in step.get("tool_calls") or []:
                    call_seq += 1
                    cid = str(tc.get("tool_call_id") or f"call_{call_seq}")
                    name = str(tc.get("function_name") or tc.get("name") or "bash")
                    tool_names.add(name)
                    inp = _parse_json_obj(tc.get("arguments"))
                    blocks.append({"type": "tool_use", "id": cid, "name": name, "input": inp})
                    step_calls.append((cid, name))
                if blocks:
                    messages.append({"role": "assistant", "content": blocks})
                obs = step.get("observation") or {}
                results = obs.get("results") or []
                if step_calls:
                    res_by_id = {str(r.get("source_call_id") or ""): r for r in results}
                    res_blocks: list[dict[str, Any]] = []
                    for i, (cid, _name) in enumerate(step_calls):
                        r = res_by_id.get(cid) or (results[i] if i < len(results) else {})
                        res_blocks.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": cid,
                                "content": str(r.get("content") or ""),
                            }
                        )
                    messages.append({"role": "user", "content": res_blocks})
        tools = [
            {"name": n, "description": f"Tool {n}", "input_schema": {"type": "object"}}
            for n in sorted(tool_names)
        ]
        return ("\n\n".join(system_parts) or None, tools, messages)

    # 3. mini-swe-agent *.traj.json (OpenAI/LiteLLM roles: system, user, assistant, tool, exit)
    if isinstance(data, dict) and isinstance(data.get("messages"), list):
        system_parts = []
        messages = []
        tool_names = set()
        pending_ids: list[str] = []
        pending_results: list[dict[str, Any]] = []

        def flush_results() -> None:
            nonlocal pending_ids, pending_results
            if pending_results:
                messages.append({"role": "user", "content": pending_results})
                pending_results = []
                pending_ids = []

        for idx, m in enumerate(data["messages"]):
            role = m.get("role")
            if role == "system":
                if m.get("content"):
                    system_parts.append(str(m["content"]))
            elif role == "user":
                flush_results()
                content = m.get("content")
                if isinstance(content, list):
                    messages.append({"role": "user", "content": content})
                else:
                    messages.append({"role": "user", "content": str(content or "")})
            elif role == "assistant":
                flush_results()
                blocks = []
                thinking = _extract_thinking_from_mswea(m)
                if thinking:
                    blocks.append({"type": "thinking", "thinking": thinking})
                txt = m.get("content")
                if isinstance(txt, str) and txt:
                    blocks.append({"type": "text", "text": txt})
                elif isinstance(txt, list):
                    for b in txt:
                        if isinstance(b, dict):
                            blocks.append(b)
                tcs = m.get("tool_calls") or []
                for tc_i, tc in enumerate(tcs):
                    fn = tc.get("function") or {}
                    name = str(fn.get("name") or "bash")
                    tool_names.add(name)
                    cid = str(tc.get("id") or f"call_{idx}_{tc_i}")
                    inp = _parse_json_obj(fn.get("arguments"))
                    blocks.append({"type": "tool_use", "id": cid, "name": name, "input": inp})
                    pending_ids.append(cid)
                if not blocks:
                    blocks.append({"type": "text", "text": ""})
                messages.append({"role": "assistant", "content": blocks})
            elif role == "tool":
                cid = str(m.get("tool_call_id") or (pending_ids[len(pending_results)] if len(pending_results) < len(pending_ids) else f"call_{idx}"))
                pending_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": cid,
                        "content": str(m.get("content") or ""),
                    }
                )
            elif role == "exit":
                # Keep exit submission visible as final tool_result if a tool_use was pending,
                # or as a user note summarizing the submitted patch.
                patch = str(m.get("content") or "")
                if pending_ids and len(pending_results) < len(pending_ids):
                    for cid in pending_ids[len(pending_results):]:
                        pending_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": cid,
                                "content": f"[Submitted patch ({len(patch)} bytes)]",
                            }
                        )
                flush_results()
                if patch.strip():
                    messages.append(
                        {
                            "role": "user",
                            "content": f"[Session ended. Final submitted git diff ({len(patch)} bytes):]\n```diff\n{patch}\n```",
                        }
                    )
                    messages.append(
                        {
                            "role": "assistant",
                            "content": [{"type": "text", "text": "Understood — the patch has been submitted. What would you like to discuss?"}],
                        }
                    )
        flush_results()
        tools = [
            {"name": n, "description": f"Execute {n} command", "input_schema": {"type": "object"}}
            for n in sorted(tool_names)
        ]
        return ("\n\n".join(system_parts) or None, tools, messages)

    raise ValueError(f"Unrecognized trajectory format in {path}")


def assistant_step_indices(messages: list[dict[str, Any]]) -> list[int]:
    return [i for i, m in enumerate(messages) if m.get("role") == "assistant"]


def summarize_assistant_msg(m: dict[str, Any]) -> str:
    content = m.get("content")
    if isinstance(content, str):
        return content.replace("\n", " ")[:110]
    if isinstance(content, list):
        parts: list[str] = []
        for b in content:
            t = b.get("type")
            if t == "text" and b.get("text"):
                parts.append(str(b["text"]).replace("\n", " ")[:70])
            elif t == "tool_use":
                name = b.get("name", "?")
                inp = b.get("input") or {}
                cmd = inp.get("command") if isinstance(inp, dict) else None
                arg = str(cmd).replace("\n", " ")[:70] if cmd else json.dumps(inp)[:60]
                parts.append(f"{name}({arg})")
        return " | ".join(parts)[:130]
    return ""


def slice_to_step(messages: list[dict[str, Any]], step: int | None) -> list[dict[str, Any]]:
    """Slice `messages` up to 1-based assistant `step` (including its following tool_result user turn)."""
    if step is None:
        sliced = list(messages)
    else:
        idxs = assistant_step_indices(messages)
        if step < 1 or step > len(idxs):
            raise ValueError(f"--step must be in 1..{len(idxs)} (got {step})")
        end = idxs[step - 1] + 1
        # Include the immediate tool_result user turn if present so tool_use/tool_result stay paired.
        if end < len(messages) and messages[end].get("role") == "user":
            c = messages[end].get("content")
            if isinstance(c, list) and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in c):
                end += 1
        sliced = list(messages[:end])

    # Ensure no dangling tool_use at the tail without a tool_result
    if sliced and sliced[-1].get("role") == "assistant":
        c = sliced[-1].get("content")
        if isinstance(c, list):
            tool_ids = [b["id"] for b in c if isinstance(b, dict) and b.get("type") == "tool_use"]
            if tool_ids:
                sliced.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": cid,
                                "content": "[Session paused here by operator before tool execution.]",
                            }
                            for cid in tool_ids
                        ],
                    }
                )
    return sliced


def normalize_alternation(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge consecutive same-role messages so Anthropic `/v1/messages` always validates."""
    out: list[dict[str, Any]] = []
    for m in messages:
        role = m["role"]
        content = m["content"]
        if out and out[-1]["role"] == role:
            prev = out[-1]["content"]
            prev_blocks = [{"type": "text", "text": prev}] if isinstance(prev, str) else list(prev)
            cur_blocks = [{"type": "text", "text": content}] if isinstance(content, str) else list(content)
            out[-1]["content"] = prev_blocks + cur_blocks
        else:
            out.append({"role": role, "content": content})
    return out


def send_turn(
    base_url: str,
    session_id: str,
    system: str | None,
    tools: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    max_tokens: int,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": DEFAULT_MODEL_ID,
        "max_tokens": max_tokens,
        "messages": normalize_alternation(messages),
    }
    if system:
        payload["system"] = system
    if tools:
        payload["tools"] = tools

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/messages",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-api-key": "inkspren-local",
            "anthropic-version": "2023-06-01",
            "X-Session-ID": session_id,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code}: {body}") from e


def print_response(resp: dict[str, Any], show_thinking: bool) -> list[dict[str, Any]]:
    blocks = resp.get("content") or []
    for b in blocks:
        kind = b.get("type")
        if kind == "thinking" and show_thinking:
            print(f"\n\033[2m[thinking]\n{b.get('thinking', '')}\033[0m")
        elif kind == "text":
            print(f"\n[assistant]\n{b.get('text', '')}")
        elif kind == "tool_use":
            print(f"\n[tool_use] {b.get('name')}({json.dumps(b.get('input', {}))})")
    usage = resp.get("usage") or {}
    if usage:
        print(
            f"\n\033[2m(in={usage.get('input_tokens', '?')} out={usage.get('output_tokens', '?')} stop={resp.get('stop_reason', '?')})\033[0m"
        )
    return blocks


def main() -> int:
    ap = argparse.ArgumentParser(description="Resume and chat with Inkling at any step of a saved benchmark trajectory")
    ap.add_argument("trajectory", type=Path, help="Path to *.traj.json, Harbor trajectory.json, or Anthropic transcript JSON")
    ap.add_argument("--list-steps", action="store_true", help="Print the step timeline and exit")
    ap.add_argument("--step", type=int, default=None, help="1-based assistant step to resume after (default: end of trajectory)")
    ap.add_argument("--url", default="", help="Existing inkspren serve URL (e.g. http://127.0.0.1:8080); spawns one if omitted")
    ap.add_argument("--binary", default=str(REPO_ROOT / "target" / "release" / "inkspren"))
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--hide-thinking", action="store_true")
    ap.add_argument("--prompt", default="", help="Send a single prompt non-interactively and exit")
    ap.add_argument("--save", type=Path, default=None, help="Optional path to save the branched Anthropic transcript on exit")
    args = ap.parse_args()

    system, tools, all_messages = load_trajectory(args.trajectory)
    steps = assistant_step_indices(all_messages)

    if args.list_steps:
        print(f"Trajectory: {args.trajectory} ({len(steps)} assistant steps, {len(all_messages)} messages, tools={[t['name'] for t in tools]})")
        for n, idx in enumerate(steps, 1):
            print(f"  step {n:3d} (msg {idx:3d}): {summarize_assistant_msg(all_messages[idx])}")
        return 0

    messages = slice_to_step(all_messages, args.step)
    step_label = f"step {args.step}/{len(steps)}" if args.step is not None else f"end ({len(steps)} steps)"
    print(f"[resume] loaded {args.trajectory.name} at {step_label} ({len(messages)} messages, tools={[t['name'] for t in tools]})")

    ink_proc: subprocess.Popen[bytes] | None = None
    base_url = args.url
    if not base_url:
        port = pick_free_port()
        base_url = f"http://127.0.0.1:{port}"
        cmd = [
            args.binary,
            "serve",
            "--model",
            "iq3",
            "--port",
            str(port),
            "--effort",
            args.effort,
            "--parking-ram-mib",
            "32768",
        ]
        print(f"[resume] starting local server: {' '.join(cmd)}")
        ink_proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT))
        wait_for_server(base_url)

    session_id = f"resume_{args.trajectory.stem}_{int(time.time())}"
    show_thinking = not args.hide_thinking

    try:
        if args.prompt:
            messages.append({"role": "user", "content": args.prompt})
            resp = send_turn(base_url, session_id, system, tools, messages, args.max_tokens)
            blocks = print_response(resp, show_thinking)
            messages.append({"role": "assistant", "content": blocks})
        else:
            print("[resume] Commands: /thinking (toggle), /save <path>, /quit")
            while True:
                # If last assistant turn called tools, prompt operator to supply a tool_result or auto-stub
                pending_tool_ids: list[str] = []
                if messages and messages[-1]["role"] == "assistant":
                    c = messages[-1]["content"]
                    if isinstance(c, list):
                        pending_tool_ids = [b["id"] for b in c if isinstance(b, dict) and b.get("type") == "tool_use"]
                try:
                    prompt_label = "\n[you (will stub pending tool calls)]> " if pending_tool_ids else "\n[you]> "
                    user_text = input(prompt_label).strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if not user_text:
                    continue
                if user_text in ("/quit", "/exit"):
                    break
                if user_text == "/thinking":
                    show_thinking = not show_thinking
                    print(f"[resume] show_thinking={show_thinking}")
                    continue
                if user_text.startswith("/save "):
                    out_p = Path(user_text[6:].strip())
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    out_p.write_text(json.dumps({"system": system, "tools": tools, "messages": messages}, indent=2), encoding="utf-8")
                    print(f"[resume] saved {len(messages)} messages -> {out_p}")
                    continue

                if pending_tool_ids:
                    user_blocks: list[dict[str, Any]] = [
                        {
                            "type": "tool_result",
                            "tool_use_id": cid,
                            "content": "[Interactive interview mode: tool execution disabled.]",
                        }
                        for cid in pending_tool_ids
                    ]
                    user_blocks.append({"type": "text", "text": user_text})
                    messages.append({"role": "user", "content": user_blocks})
                else:
                    messages.append({"role": "user", "content": user_text})

                resp = send_turn(base_url, session_id, system, tools, messages, args.max_tokens)
                blocks = print_response(resp, show_thinking)
                messages.append({"role": "assistant", "content": blocks})

        if args.save:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            args.save.write_text(json.dumps({"system": system, "tools": tools, "messages": messages}, indent=2), encoding="utf-8")
            print(f"[resume] saved {len(messages)} messages -> {args.save}")
        return 0
    finally:
        if ink_proc is not None and ink_proc.poll() is None:
            ink_proc.send_signal(signal.SIGTERM)
            try:
                ink_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                ink_proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
