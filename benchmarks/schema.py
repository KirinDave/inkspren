"""Canonical benchmark result schema and curated reference baselines for inkspren."""

from __future__ import annotations

import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "inkspren.bench.v1"

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_rev() -> str:
    for cmd in (["git", "rev-parse", "--short", "HEAD"],):
        try:
            out = subprocess.check_output(cmd, cwd=REPO_ROOT, stderr=subprocess.DEVNULL, text=True).strip()
            if out:
                return out
        except Exception:
            pass
    return "unknown"


def host_meta() -> dict[str, Any]:
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "git_rev": git_rev(),
    }


def make_record(
    *,
    suite: str,
    task: str,
    model: str,
    config: dict[str, Any],
    metrics: dict[str, Any],
    status: str = "ok",
    notes: str = "",
) -> dict[str, Any]:
    return {
        "schema": SCHEMA_VERSION,
        "timestamp": now_iso(),
        "suite": suite,
        "task": task,
        "model": model,
        "config": config,
        "metrics": metrics,
        "status": status,
        "notes": notes,
        "host": host_meta(),
    }


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_all_results(results_dir: Path = RESULTS_DIR) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not results_dir.exists():
        return rows
    for p in sorted(results_dir.glob("*.jsonl")):
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                obj["_file"] = p.name
                rows.append(obj)
    return rows


# ---------------------------------------------------------------------------
# Curated external reference baselines (explicitly labeled as published/ref)
# ---------------------------------------------------------------------------

ENGINE_REFERENCE_BASELINES: list[dict[str, Any]] = [
    {
        "source": "Eris upstream (Metal 4, Apple M5 Pro 48 GB — WIP speculative, unpublished)",
        "url": "https://bsky.app/profile/eriskii.net",
        "decode_short_tok_s": 131.4,
        "decode_range_tok_s": "~112.6–131.4 (WIP, informal)",
        "decode_2k4_tok_s": None,
        "prefill_2k4_tok_s": None,
        "prefill_32k_tok_s": None,
        "notes": "Shared informally (@eriskii.net, not yet formally published): 131.4 tok/s on Rust coding + math with 100% exact rejection sampling, and 112.6 tok/s across 87K stitched tokens.",
    },
    {
        "source": "Eris upstream (Metal 4, Apple M5 Pro 48 GB, Q4_K_M — earlier scalar baseline)",
        "url": "docs/metal-upstream.md",
        "decode_short_tok_s": 63.0,
        "decode_2k4_tok_s": 58.2,
        "prefill_2k4_tok_s": 2200.0,
        "prefill_32k_tok_s": None,
        "notes": "Earlier published dense scalar Metal 4 baseline (pre-speculative) vs LM Studio llama.cpp 33.1 tok/s decode / 381 tok/s prefill.",
    },
    {
        "source": "LM Studio / llama.cpp 2.80.1 (Apple M5 Pro 48 GB, Q4_K_M)",
        "url": "docs/metal-upstream.md",
        "decode_short_tok_s": 33.1,
        "decode_2k4_tok_s": 31.7,
        "prefill_2k4_tok_s": 381.0,
        "prefill_32k_tok_s": None,
        "notes": "Eris's baseline comparison on identical Q4_K_M checkpoint.",
    },
    {
        "source": "Lucebox / LuceLoop ROCm (Radeon AI PRO R9700 32 GB, DSpark)",
        "url": "https://lucebox.com",
        "decode_short_tok_s": 123.4,
        "decode_range_tok_s": "110.2–136.5 (peak 155.4)",
        "decode_2k4_tok_s": None,
        "prefill_2k4_tok_s": None,
        "prefill_32k_tok_s": 3628.0,
        "notes": "Published live HTTP code decode range (110.2–136.5, peak 155.4 tok/s) and up to 3,628 tok/s prefill; LuceLoop-26B-Fast cut tokens 50.2% (667.7s -> 332.8s, 83.8% -> 87.7% across 130 problems).",
    },
]

# Directly parsed from https://thinkingmachines.ai/news/inkling-2-mini/
# plus published GPT-6 Luna scores (OpenAI / Terminal-Bench / DeepSWE / Vals.ai).
MODEL_BENCHMARK_REFERENCE: dict[str, Any] = {
    "models": [
        {"id": "inkling_2_mini_ref", "label": "Inkling 2 Mini (stock)", "params": "5.4B / 26.4B"},
        {"id": "gpt_6_luna_ref", "label": "GPT-6 Luna", "params": "via Codex"},
        {"id": "qwen3_8_27b", "label": "Qwen3.8-27B", "params": "27.0B dense"},
        {"id": "nemotron_3_5_super", "label": "Nemotron 3.5 Super VL", "params": "12.0B / 124.5B"},
        {"id": "muse_glimmer", "label": "Muse Glimmer", "params": "30.0B dense"},
        {"id": "gemma_4_31b", "label": "Gemma 4 31B", "params": "30.7B dense"},
    ],
    "rows": [
        {
            "benchmark": "DeepSWE v1.1",
            "category": "Agentic Coding",
            "harness": "mini-swe-agent v2.4.6",
            "total_tasks": 113,
            "saturation": "Unsaturated (sweet spot)",
            "scores": {
                "inkling_2_mini_ref": 48.2,
                "gpt_6_luna_ref": 66.6,
                "qwen3_8_27b": 42.2,
                "nemotron_3_5_super": 24.7,
                "muse_glimmer": 4.4,
                "gemma_4_31b": 0.3,
            },
        },
        {
            "benchmark": "Terminal-Bench v2.1",
            "category": "Agentic CLI",
            "harness": "pi v0.83.0 / Docker",
            "total_tasks": 89,
            "saturation": "Moderate (89 tasks)",
            "scores": {
                "inkling_2_mini_ref": 71.6,
                "gpt_6_luna_ref": None,
                "qwen3_8_27b": 73.0,
                "nemotron_3_5_super": 60.7,
                "muse_glimmer": 51.7,
                "gemma_4_31b": 43.4,
            },
        },
        {
            "benchmark": "Terminal-Bench v4.0",
            "category": "Agentic CLI",
            "harness": "mini-swe-agent v2.4.6",
            "total_tasks": 66,
            "saturation": "Very unsaturated",
            "scores": {
                "inkling_2_mini_ref": 5.6,
                "gpt_6_luna_ref": 15.2,
                "qwen3_8_27b": 5.6,
                "nemotron_3_5_super": 0.0,
                "muse_glimmer": 0.5,
                "gemma_4_31b": 0.0,
            },
        },
        {
            "benchmark": "SWE-bench Pro v2 (Hard)",
            "category": "Agentic Coding",
            "harness": "mini-swe-agent v2.4.6 (51 tasks)",
            "total_tasks": 51,
            "saturation": "Compact, high signal",
            "scores": {
                "inkling_2_mini_ref": 77.9,
                "gpt_6_luna_ref": None,
                "qwen3_8_27b": 73.8,
                "nemotron_3_5_super": 44.1,
                "muse_glimmer": 44.3,
                "gemma_4_31b": 14.2,
            },
        },
        {
            "benchmark": "SWE-bench Verified",
            "category": "Agentic Coding",
            "harness": "bash-only / agent",
            "total_tasks": 500,
            "saturation": "Near-saturated at top",
            "scores": {
                "inkling_2_mini_ref": 79.2,
                "gpt_6_luna_ref": 93.0,
                "qwen3_8_27b": 77.8,
                "nemotron_3_5_super": 71.1,
                "muse_glimmer": 76.0,
                "gemma_4_31b": 46.1,
            },
        },
        {
            "benchmark": "Apex 2025",
            "category": "Competition Math",
            "harness": "exact match (12 olympiad problems)",
            "total_tasks": 12,
            "saturation": "Very unsaturated",
            "scores": {
                "inkling_2_mini_ref": 34.4,
                "gpt_6_luna_ref": None,
                "qwen3_8_27b": 18.8,
                "nemotron_3_5_super": 22.9,
                "muse_glimmer": 4.2,
                "gemma_4_31b": 5.2,
            },
        },
        {
            "benchmark": "AIME 2025",
            "category": "Competition Math",
            "harness": "MathArena exact integer (30 problems)",
            "total_tasks": 30,
            "saturation": "Moderate",
            "scores": {
                "inkling_2_mini_ref": None,
                "gpt_6_luna_ref": None,
                "qwen3_8_27b": None,
                "nemotron_3_5_super": None,
                "muse_glimmer": None,
                "gemma_4_31b": None,
            },
        },
        {
            "benchmark": "AIME 2026",
            "category": "Competition Math",
            "harness": "MathArena exact integer (30 problems)",
            "total_tasks": 30,
            "saturation": "Unsaturated (2026)",
            "scores": {
                "inkling_2_mini_ref": None,
                "gpt_6_luna_ref": None,
                "qwen3_8_27b": None,
                "nemotron_3_5_super": None,
                "muse_glimmer": None,
                "gemma_4_31b": None,
            },
        },
        {
            "benchmark": "HLE-Diamond",
            "category": "Expert Reasoning",
            "harness": "exact / judge",
            "total_tasks": 1000,
            "saturation": "Very unsaturated",
            "scores": {
                "inkling_2_mini_ref": 15.2,
                "gpt_6_luna_ref": None,
                "qwen3_8_27b": 15.3,
                "nemotron_3_5_super": 8.8,
                "muse_glimmer": 9.1,
                "gemma_4_31b": 7.2,
            },
        },
        {
            "benchmark": "LongBench v2",
            "category": "Long Context",
            "harness": "multiple-choice",
            "total_tasks": 503,
            "saturation": "Good KV-tier discriminator",
            "scores": {
                "inkling_2_mini_ref": 66.9,
                "gpt_6_luna_ref": None,
                "qwen3_8_27b": 52.3,
                "nemotron_3_5_super": 62.1,
                "muse_glimmer": 33.1,
                "gemma_4_31b": 52.9,
            },
        },
        {
            "benchmark": "MRCR v2 (8-needle 256K–512K)",
            "category": "Long Context",
            "harness": "needle recall",
            "saturation": "Very unsaturated",
            "scores": {
                "inkling_2_mini_ref": 46.4,
                "gpt_6_luna_ref": None,
                "qwen3_8_27b": 38.0,
                "nemotron_3_5_super": 5.7,
                "muse_glimmer": None,
                "gemma_4_31b": None,
            },
        },
        {
            "benchmark": "DeepSearchQA",
            "category": "Non-Coding Search",
            "harness": "web search + compaction",
            "saturation": "Moderate",
            "scores": {
                "inkling_2_mini_ref": 85.3,
                "gpt_6_luna_ref": None,
                "qwen3_8_27b": 79.7,
                "nemotron_3_5_super": 77.7,
                "muse_glimmer": 74.6,
                "gemma_4_31b": 61.7,
            },
        },
        {
            "benchmark": "BrowseComp",
            "category": "Non-Coding Search",
            "harness": "web browsing + compaction",
            "saturation": "Moderate",
            "scores": {
                "inkling_2_mini_ref": 79.0,
                "gpt_6_luna_ref": None,
                "qwen3_8_27b": 61.6,
                "nemotron_3_5_super": 78.9,
                "muse_glimmer": 63.9,
                "gemma_4_31b": 37.0,
            },
        },
        {
            "benchmark": "ComplexConstraints v1.1",
            "category": "Non-Coding Writing",
            "harness": "openhands / constraint checker",
            "saturation": "Very unsaturated",
            "scores": {
                "inkling_2_mini_ref": 33.4,
                "gpt_6_luna_ref": None,
                "qwen3_8_27b": 30.1,
                "nemotron_3_5_super": 30.1,
                "muse_glimmer": 35.6,
                "gemma_4_31b": 31.6,
            },
        },
        {
            "benchmark": "MCP Atlas (Public)",
            "category": "Tool Use",
            "harness": "MCP servers",
            "saturation": "Moderate",
            "scores": {
                "inkling_2_mini_ref": 82.7,
                "gpt_6_luna_ref": None,
                "qwen3_8_27b": 77.3,
                "nemotron_3_5_super": 67.7,
                "muse_glimmer": 75.5,
                "gemma_4_31b": 54.2,
            },
        },
    ],
}
