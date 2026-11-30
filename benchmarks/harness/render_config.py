#!/usr/bin/env python3
"""Render a clean, isolated Polytoken config.yaml inside the benchmark container.

Intentionally writes ONLY:
  - version: 4
  - explicit local inkspren provider (Anthropic Messages API, no auth)
  - optional openai/codex provider when running GPT-6 Luna live
  - optional allow-listed search provider keys (from env vars, never baked in)
  - daemon.web proxy pointing at the in-container anti-spoiler proxy when internet=1

Never inherits host AGENTS.md, hooks.json, facets, plugins, or MCP servers.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def build_config() -> dict:
    ink_url = env("BENCH_INKSPREN_URL", "http://127.0.0.1:8899")
    ink_ctx = int(env("BENCH_INKSPREN_CTX", "500000"))
    ink_compact_threshold = float(env("BENCH_INKSPREN_COMPACT_THRESHOLD", "0.8"))
    ink_max_out = int(env("BENCH_INKSPREN_MAX_OUT", "131072"))
    proxy_url = env("BENCH_PROXY_URL", "")
    max_turns = int(env("BENCH_MAX_TOOL_TURNS", "40"))
    wall_secs = int(env("BENCH_MAX_TURN_WALL_SECS", "1800"))
    spice_level = int(env("BENCH_SPICE_LEVEL", "2"))
    allow_subagents = env("BENCH_ALLOW_SUBAGENTS", "0") == "1"

    providers: dict = {
        "inkspren": {
            "kind": {"type": "custom_anthropic_compatible"},
            "enabled": True,
            "url": ink_url,
            "protocol": "anthropic_messages",
            "auth": {"type": "static_key", "key": "inkspren-local"},
            "cache_control_strategy": "anthropic_breakpoints",
        }
    }

    models: dict = {
        "inkspren/inkling-2-mini": {
            "enabled": True,
            "provider": "inkspren",
            "provider_name": "inkling-2-mini",
            "variant": "claude",
            "class": "full",
            "context_window": ink_ctx,
            "compaction_threshold": ink_compact_threshold,
            "compaction_strategy": "local",
            "max_tokens": ink_max_out,
            "max_output_tokens_per_turn": ink_max_out,
            "tool_loading": "eager",
            "supports_vision": True,
        }
    }

    if env("OPENAI_API_KEY"):
        providers["openai"] = {
            "kind": {"type": "catalog", "name": "openai"},
            "enabled": True,
            "auth": {"type": "static_key", "key": "${OPENAI_API_KEY}"},
        }
        models["openai/gpt-6-luna"] = {
            "enabled": True,
            "provider_name": "openai",
            "variant": "openai",
            "class": "mini",
        }

    if env("BENCH_ENABLE_CODEX") == "1":
        providers["codex"] = {
            "kind": {"type": "catalog", "name": "codex"},
            "enabled": True,
        }

    cfg: dict = {
        "version": 4,
        "providers": providers,
        "models": models,
        "modelgroups": {
            "polytoken:default_model_full": env("BENCH_DEFAULT_MODEL", "inkspren/inkling-2-mini"),
        },
        "daemon": {
            "spice_level": spice_level,
            "max_tool_turns": max_turns,
            "send_session_header": True,
            "provider_stream_idle_timeout_secs": 300,
            "disabled_tools": [] if allow_subagents else ["subagent", "message_subagent"],
            "web": {
                "http_proxy": proxy_url or None,
                "https_proxy": proxy_url or None,
                "web_fetch_disallow_http": False,
            },
            **(
                {"tls": {"trust_store": env("BENCH_MITM_CA_CERT")}}
                if env("BENCH_MITM_CA_CERT")
                else {}
            ),
        },
        "exec": {
            "max_turn_wall_secs": wall_secs,
            "provider_stream_idle_timeout_secs": 300,
        },
        "plugins": {},
        "mcp_servers": {},
    }

    # Optional allow-listed search API keys for internet-enabled benchmarks (DeepSearchQA, BrowseComp).
    search_providers: dict = {}
    for pname, env_key in (
        ("brave", "BENCH_SEARCH_BRAVE_KEY"),
        ("tavily", "BENCH_SEARCH_TAVILY_KEY"),
        ("exa", "BENCH_SEARCH_EXA_KEY"),
        ("kagi", "BENCH_SEARCH_KAGI_KEY"),
        ("parallel", "BENCH_SEARCH_PARALLEL_KEY"),
        ("you", "BENCH_SEARCH_YOU_KEY"),
    ):
        if env(env_key):
            search_providers[pname] = {"enabled": True, "key": f"${{{env_key}}}"}

    if search_providers:
        cfg["integrations"] = {
            "search": {
                "strategy": "round_robin",
                "providers": search_providers,
            }
        }

    return cfg


def main() -> int:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/bench/config/polytoken/config.yaml")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # JSON is valid YAML 1.2 and requires zero third-party YAML dependency in the slim image.
    out_path.write_text(json.dumps(build_config(), indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
