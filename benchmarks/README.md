# inkspren Benchmark Suite & Artifact Runbook

This directory holds the reproducible benchmarking infrastructure for `inkspren` (ROCm RX 9070 XT) across microbenchmarks, engine throughput/KV sweeps, freeform writing samples, and isolated containerized agentic evaluations.

Every runner writes normalized `inkspren.bench.v1` JSONL rows under `benchmarks/results/`. The static/interactive report builder (`benchmarks/report/build_report.py`) automatically ingests every `benchmarks/results/*.jsonl` file and builds a single self-contained HTML artifact (`benchmarks/report/index.html`) designed for review in [`lavish-axi`](https://github.com/kunchenguid/lavish-axi).

## 1. Rust `criterion` Benchmarks (CPU Host & ROCm GPU)

```bash
# CPU host microbenchmarks (100 samples, 95% CI)
nix develop -c cargo bench -p inkspren-core --bench core_microbench
python3 benchmarks/engine/collect_criterion.py

# ROCm GPU Criterion suite (sub-32K prefill & 128-token decode across KV/drafter/implant arms,
# 15 flat samples per arm, one fresh process per arm for clean 11.24 GiB resident weights)
python3 benchmarks/engine/run_rocm_criterion.py --clean --samples 15
```

Measures 200K-vocab full CPU sampling vs. 2 KiB GPU-candidate sampling, compiled policy head parse/eval, `PatchPlan` resolution & FNV-1a cache-key hashing, `IKV1` header roundtrip, zero-copy `Gguf::open`, and GPT-4o/o200k BPE encode/decode throughput.

## 2. ROCm Engine Throughput, KV Tiers, Needle Recall & Freeform Writing

> **GPU rule:** Never run two GPU binaries concurrently on a 16 GiB RX 9070 XT. `run_rocm_matrix.py` executes every arm strictly sequentially.

```bash
# Quick full matrix (IQ3_XXS across KV8, FP16, KV4 sparse, loop-escape OFF, drafter OFF)
python3 benchmarks/engine/run_rocm_matrix.py \
  --model iq3 \
  --suites decode prefill needle writing \
  --truncate

# Ultra-long needle recall (128K/256K via serve; 1M/10M via `inkspren run --file` to bypass 8 MiB HTTP limit)
python3 benchmarks/engine/run_rocm_matrix.py \
  --model iq3 --arms kv8_default kv4_sparse --suites needle --needle-contexts 128000 256000
python3 benchmarks/engine/run_ultra_needle.py \
  --model iq3 --arms kv4_sparse --contexts 1000000 --depths 10pct 50pct 90pct --rebuild-report
python3 benchmarks/engine/run_ultra_needle.py \
  --model iq3 --arms kv4_sparse --contexts 10000000 --depths 50pct --rebuild-report

# Resumable competition math & long-context evals (cached under ~/.cache/inkspren-bench/)
# Non-medium local efforts write to eval_<suite>_<arm>_<effort>.jsonl; SSE streaming
# includes live thinking_delta + a verbatim loop circuit-breaker (--log-tokens mirrors stderr).
python3 benchmarks/engine/run_eval_suites.py \
  --model iq3 --arms kv8_default --effort high --suites apex_2025 aime_2026 --log-tokens --rebuild-report
python3 benchmarks/engine/run_eval_suites.py \
  --model iq3 --arms kv8_default --effort high --suites longbench_v2 --limit 24 --log-tokens --rebuild-report

# Same-harness API reference runs via local albedo proxy (e.g. codex/gpt-6-luna)
python3 benchmarks/engine/run_eval_suites.py \
  --albedo-model codex/gpt-6-luna --albedo-arm-name codex_gpt-6-luna_high \
  --suites aime_2025 aime_2026 longbench_v2 --limit 24 --effort high --albedo-concurrency 4 --rebuild-report

# Later: compare LuceLoop-26B-Fast or Q4_K_M using the exact same script
python3 benchmarks/engine/run_rocm_matrix.py \
  --model /path/to/LuceLoop-26B-Fast-IQ3_XXS.gguf \
  --arms kv8_default fp16_exact \
  --suites decode writing \
  --out-prefix luceloop_matrix \
  --truncate
```

## 3. Containerized `polytoken` Agentic Harness

Runs `polytoken exec` inside a clean Debian container (`inkspren-bench-polytoken:latest`) with:
- Isolated `HOME=/bench/home` and `XDG_CONFIG_HOME=/bench/config` (zero inherited `~/.config/polytoken` hooks, `AGENTS.md`, facets, or plugins).
- **Offline mode (default):** `--network none` + UNIX-domain socket bridge (`uds_bridge.py`) exclusively forwarding `127.0.0.1:8899` to host `inkspren serve`.
- **Internet mode (`--internet`):** Reads allow-listed keys (`BENCH_SEARCH_*`, `OPENAI_API_KEY`, `BENCH_JUDGE_*`) from gitignored/dockerignored `benchmarks/harness/.env` (copy from `benchmarks/harness/.env.example`), forwards them at runtime only, and routes HTTP/HTTPS through the two-tier `anti_spoiler_proxy.py` (Tier 1 deterministic blocklist + optional Tier 2 LLM gatekeeper such as `gpt-6-luna`, logging blocked attempts to `proxy.jsonl`).
- **Polytoken defaults:** `daemon.spice_level: 2` and `disabled_tools: ["subagent", "message_subagent"]` (override with `--spice-level` / `--allow-subagents`).

### Smoke check (isolated config validation + 3-task offline deck)

```bash
# Validate isolated container config
docker run --rm -v "$(which polytoken):/usr/local/bin/polytoken:ro" inkspren-bench-polytoken:latest

# Run offline smoke deck against local Inkling (KV8 default)
python3 benchmarks/harness/run_agent_bench.py \
  --suite smoke_offline \
  --tasks benchmarks/harness/decks/smoke_offline.jsonl \
  --target inkspren --model iq3 --arm kv8_default
```

### Running Long-Haul Suites (for GPT/GLM workers in `polytoken`)

Point `--tasks` at any JSONL deck (`{id, prompt, grader, expected?, checks?, work_src?, test_cmd?, save_output?}`) and sweep `--arm` across `kv8_default`, `fp16_exact`, `kv4_sparse`, `kv8_no_escape`:

```bash
# Offline coding / math / long-context suites (e.g. Terminal-Bench v2.1, DeepSWE v1.1, Apex 2025, AIME 2025/2026, LongBench v2, ComplexConstraints)
python3 benchmarks/harness/run_agent_bench.py \
  --suite terminal_bench_v2_1 \
  --tasks /path/to/terminal_bench_v2_1.jsonl \
  --target inkspren --model iq3 --arm kv8_default

# Internet-enabled search suite (e.g. DeepSearchQA, BrowseComp) behind anti-spoiler proxy
python3 benchmarks/harness/run_agent_bench.py \
  --suite deepsearch_qa \
  --tasks /path/to/deepsearch_qa.jsonl \
  --target inkspren --model iq3 --arm kv8_default --internet

# Same harness against GPT-6 Luna for direct apples-to-apples comparison
python3 benchmarks/harness/run_agent_bench.py \
  --suite apex_2025 \
  --tasks /path/to/apex_2025.jsonl \
  --target gpt-6-luna --arm kv8_default
```

## 4. Build & Review the `lavish-axi` HTML Artifact

```bash
python3 benchmarks/report/build_report.py
npx -y lavish-axi benchmarks/report/index.html
```

`benchmarks/report/index.html` is a single self-contained static HTML file (no build step, no external server required) that can be exported directly or annotated live inside `lavish-axi`.
