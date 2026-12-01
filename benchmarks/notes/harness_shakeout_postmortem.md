# Benchmark Harness Shakeout Field Notes (1-of Smoke Tests)

Before running representative sub-samples across the agentic, search, and MCP suites on a single 16 GiB RX 9070 XT (`inkspren serve`), we ran a **1-task end-to-end smoke test** of every harness (`Terminal-Bench v2.1`, `Terminal-Bench v4.0`, `DeepSWE v1.1`, `HLE-Diamond`, `DeepSearchQA`, `BrowseComp`, and `MCP-Atlas`).

Doing 1-ofs first caught **9 distinct infrastructure, wire-protocol, and upstream-image bugs** that would otherwise have silently burned hours of GPU time or produced bogus `0%` scores.

---

## 1. Harbor + Docker Networking (`Terminal-Bench v2.1`, `pi==0.83.0`)
- **Symptom:** `pi` timed out after 3 retries without a single packet reaching `inkspren serve --host 172.17.0.1`.
- **Root cause:** Harbor runs each task via `docker compose`, which allocates a fresh per-task bridge (`br-*`, `172.18.0.0/16`). The NixOS host firewall trusted `docker0` (`172.17.0.0/16`) but dropped `br-* → 172.17.0.1`.
- **Fix:** Added `--network-mode bridge` (default) to `benchmarks/harness/run_harbor_suite.py`, passing Harbor an `--extra-docker-compose` file with `services.main.network_mode: bridge`.

## 2. Real Anthropic SDK Wire Compatibility (`inkspren-serve`)
- **Symptom:** Once packets arrived, `pi==0.83.0` immediately got HTTP `400` three different ways:
  1. `anthropic-beta options are not supported`
  2. Top-level `thinking`, `output_config`, and `metadata` request fields rejected by strict `check_fields`
  3. `tools[0]: field "eager_input_streaming" is not supported`
- **Fix:** Accepted (and validated type of) `thinking`, `output_config`, `metadata` in `crates/inkspren-serve/src/lib.rs`, ignored harmless `anthropic-beta` headers, and accepted boolean `eager_input_streaming` in `crates/inkspren-serve/src/tools.rs`.

## 3. Silent Prefix-Cache Sabotage on `X-Session-ID` (`Terminal-Bench v4.0`, `mini-swe-agent==2.4.6`)
- **Symptom:** Every turn of `mini-swe-agent` logged `Messages prefix: outcome=disabled` and cold-prefilled `40K–58K` tokens from scratch (`17–34s` per turn).
- **Root cause:** Harbor's `mini_swe_agent` sends `X-Session-ID: <uuid>` by default. `crates/inkspren-serve/src/prefix.rs` listed `x-session-id` in `OPENCODE_ALIASES`, so a standalone `X-Session-ID` without `x-opencode-session-id` was classified as an ambiguous/orphaned OpenCode header → `PrefixAccess::Cold`, silently disabling prefix caching.
- **Fix:** Accepted clean standalone `x-session-id` as `PrefixScope::Session(id)` while keeping mixed/conflicting headers `Cold`.

## 4. Default `--parking-ram-mib 512` Caused 3-Hour Timeout (`DeepSWE v1.1`)
- **Symptom:** After `X-Session-ID` was fixed, `DeepSWE v1.1` still hit `AgentTimeoutError` at `3h 01m` (turn 168, `93K` context), with `reused` plateauing at `14,592` tokens (`327 MiB`) and burning `70s`/turn on redundant prefill.
- **Root cause:** `inkspren serve` defaults to `--parking-ram-mib 512`, too small to park a `KV8` snapshot deeper than ~15K–28K tokens.
- **Fix:** Passed `--parking-ram-mib 32768` (32 GiB on our 128 GiB host) in `run_harbor_suite.py`, `run_agent_bench.py`, and `run_mcp_atlas.py`. On subsequent `DeepSearchQA` / `BrowseComp` runs, prefill at `41K–55K` context dropped to **`~0.49s`**.

## 5. Gated HuggingFace `git clone` Hang (`DeepSWE v1.1`)
- **Symptom:** `uvx harbor run --repo https://huggingface.co/datasets/datacurve/deep-swe` hung silently waiting on `Username for 'https://huggingface.co':`.
- **Root cause:** Harbor shells out to `git clone`, which doesn't read `~/.cache/huggingface/token`.
- **Fix:** Set `GIT_TERMINAL_PROMPT=0` and a scoped `credential.https://huggingface.co.helper` env var in `run_harbor_suite.py` that feeds the local HF token to `git` without ever logging or persisting it.

## 6. Missing Live Token Logs & Tight Output Caps
- **Symptoms:**
  1. `run_harbor_suite.py` passed `--active-requests 1`, bypassing `serve/concurrent.rs` (where `--serve-log-tokens` is wired).
  2. Initial `max_output_tokens=16384` truncated `pi` mid-design on `adaptive-rejection-sampler` (`stop=length`).
- **Fix:** Dropped `--active-requests 1` (Harbor already enforces `--n-concurrent 1`) and raised context / output caps to `10M` / `1M`.

## 7. Anti-Spoiler MITM Proxy Blocking Search APIs (`DeepSearchQA`)
- **Symptom:** `polytoken`'s `web_search` tool returned HTTP `502` on every query inside `inkspren-bench-polytoken:latest`.
- **Root cause:** `api.tavily.com` and `api.exa.ai` were missing from `DEFAULT_BYPASS_HOSTS` in `benchmarks/harness/anti_spoiler_proxy.py`, so search API POSTs were MITM'd; additionally `_call_jev` used default `urlopen`, which could inherit `HTTPS_PROXY`.
- **Fix:** Added `api.tavily.com` and `api.exa.ai` to `DEFAULT_BYPASS_HOSTS` and forced `ProxyHandler({})` in `_call_jev`. Immediately after, `DeepSearchQA` (`dsqa_001`) passed `1/1` (`New Zealand`, 25 turns, `4.4m`) and `BrowseComp` (`browsecomp_001`) passed `1/1` (`1988–1996`, 6 turns, `86.4s`).

## 8. Hallucinated Tool Name Crash (`MCP-Atlas` → HTTP 500)
- **Symptom:** On turn 12 of `MCP-Atlas`, Inkling hallucinated an undeclared tool name (`mcp-code-executor_execute_command`), and `inkspren serve` aborted the request with HTTP `500` (`invalid Inkling tool framing: undeclared tool name`).
- **Fix:** Relaxed `crates/inkspren-gpu/src/serve/tool_codec.rs` and `crates/inkspren-serve/src/tools.rs` so well-formed calls with an undeclared name pass through as normal `tool_use` blocks (when tools are declared), allowing the harness to return `tool_result(is_error=true)` so the agent self-corrects. Verified on a 20-turn, 32-tool-call `MCP-Atlas` run (`0` HTTP 500s, `2` cleanly recovered tool errors).

## 9. Scale's Official `mcp-atlas:1.2.8` Image Baked in `mcp 2.x`
- **Symptom:** Out of 25 enabled MCP servers in `ghcr.io/scaleapi/mcp-atlas:1.2.8`, **10 failed at boot** (`arxiv`, `calculator`, `cli-mcp-server`, `ddg-search`, `fetch`, `git`, `github`, `osm-mcp-server`, `pubmed`, `weather`), leaving only `1/200` tasks runnable.
- **Root cause:** Scale's `1.2.8` image invokes Python MCP servers via `uvx` and pre-populated `/root/.cache/uv` with **`mcp 2.x`** (`ModuleNotFoundError: No module named 'mcp.server.fastmcp'`), breaking `mcp 1.x` servers. Worse, FastMCP's stdio launcher strips non-whitelisted environment variables from child `uvx` processes, so `-e UV_EXCLUDE_NEWER=...` alone was ignored.
- **Fix:** Mounted a 1-line `/etc/uv/uv.toml` (`exclude-newer = "2025-11-01T00:00:00Z"`) read-only into the container and mounted a clean persistent host directory over `/root/.cache/uv`. Combined with a `mongo:7` sidecar and `.env` keys (`EXA`, `BRAVE`, `GITHUB`, `E2B`, `NPS`, `AIRTABLE`), live tools jumped to **`139`** and 100%-live public tasks jumped from `1/200` to **`37/500`**.

---

## Grading Auditability
For free-form / multi-entity suites (`HLE-Diamond`, `DeepSearchQA`, `BrowseComp`, `MCP-Atlas`), naive substring matching causes false negatives (e.g., `BrowseComp[0]` answered `1988–1996` vs. reference `1988-96`). We added `benchmarks/harness/llm_judge.py` backed by local `albedo` (`codex/gpt-6.2-sol`), writing full per-task (and per-claim) verdicts, scores, extracted answers, and verbatim judge reasoning to `benchmarks/results/judge_audit_<suite>.jsonl` for postmortem review.

---

### 10. SWE-bench Verified (`mini-swe-agent==2.4.6` + `swebench==4.0.4`) & Sampling Default
- **Default sampling temperature:** Bumped `inkspren` default `temp` from `0.8` to `1.0` (Thinking Machines' recommended default for Inkling 2 Mini) across `inkspren-serve`, CLI, and benchmark runners.
- **Permissive `tool_choice.disable_parallel_tool_use`:** `mini-swe-agent` / LiteLLM sends `"disable_parallel_tool_use": false` (and other clients may send `true`). Relaxed `crates/inkspren-serve/src/tools.rs` to accept any boolean rather than rejecting on strict equality.
- **Zero-cost local model tracking:** `mini-swe-agent` rejected `$0.00` custom pricing with `Cost must be > 0.0, got 0.0`; fixed via `MSWEA_COST_TRACKING=ignore_errors` and `agent.step_limit=0` in `benchmarks/harness/run_swebench_suite.py`.
- **Docker image corruption from host hard reset:** On the first `astropy__astropy-12907` run, Inkling applied the exact 1-line fix on turn 19 and passed `test_separable.py`, then burned ~220 turns hitting the 250-step limit because `/usr/bin/git` inside the locally cached container image had been truncated to 0 bytes during an earlier host hard reset (every `git` command silently exited `0` with empty stdout). Removing and re-pulling the image restored `/usr/bin/git` (`3.71 MB`, `git version 2.34.1`), and the re-run submitted cleanly in 38 turns (5m 59s).
- **Upstream `swebench` grader pin:** Unpinned `uvx --from swebench` threw `KeyError: 'image'` in `make_test_spec` on `princeton-nlp/SWE-bench_Verified`; pinning `swebench==4.0.4` graded `astropy__astropy-12907` cleanly as **1/1 resolved** in 51s.

---

### 11. Cartridge Runtime Relaxation (`--cartridge-dir` + `pack-dir`)
- **Problem:** Previously on ROCm Linux, `.ikv` cartridges were locked to CLI-only dense `FP16` (`Guidance::Hidden`, hardcoded `effort=0.2` prefix, single-file `pack` reloading the model every call), while `serve --tool-prefix-file` was capped at `8` files / `256 KiB` / `4096` rows, disabled under `KV4`, and required exact prefix equality.
- **Fix (exploiting Inkling's NoPE architecture):**
  - Added `inkspren cartridge pack-dir --input <dir> --output <dir> [--kv-bits 4]` (`src/cli/cartridge/native.rs`) to batch-pack an entire repo or document directory in a single model load (defaulting to raw file text so token spans match `cat`/`sed`/`head`/`tail` verbatim).
  - Added `inkspren serve --cartridge-dir <dir>` (`crates/inkspren-gpu/src/serve/cartridge_store.rs` + `crates/inkspren-gpu/src/cartridge.rs` + `concurrent.rs`), indexing `.ikv` files with 32-token stride-16 anchors and splicing matched spans directly into `serve`'s live KV cache in 128-row (`PAGE_ROWS`) chunks — supporting **dense `FP16`**, **dense `KV8`** (exact `kv8.h` row encoder), and **hybrid WHT sparse `KV4`** (including automatic dense → sparse `KV4` migration via `prepare_range` + `pool.import_until` and keeping `DFlash2` live via `seek_draft_empty`).
  - Handles both mid-turn tool-result splicing (coding suites) and prefix-mounted documents/codebases (`LongBench v2`, `MRCR v2`, preloaded-repo A/Bs) through one unified mechanism, with `--cartridge-min-tokens` and `--cartridge-warm-tail` knobs for speed/quality ablations.

---

### 12. Sparse `KV4` Multi-Turn Prefix Parking & Hybrid `reserve_prefill` Bug
- **95s/turn cliff past ~46K tokens:** `crates/inkspren-gpu/src/cache/paged_prefix.rs::can_capture_checkpoint()` previously returned `false` whenever `pager.wht.is_some()`. Once a multi-turn coding session (`SWE-bench Pro`, `NodeBB`) crossed ~46K tokens and migrated to hybrid WHT sparse `KV4`, every subsequent turn restored the last dense `KV8` checkpoint, re-migrated, cold-prefilled 70K+ tokens (`92–95s/turn`), and logged `event=cache-skip`.
- **Fix:** Wired `WhtSnapshot` capture/restore (which already existed in `wht.rs` for concurrent `Live` swapping) into `Checkpoint` (`paged_prefix.rs`), dropping 150K–187K multi-turn coding turns from **~95s/turn → ~2.25s/turn** (42× speedup).
- **Unsealed-page panic at 183K (`hot.start > a.far`):** Stress-testing 160+ turns on `SWE-bench Pro` caught a real upstream WHT bug: `prepare_wht_prefill()` (`crates/inkspren-gpu/src/lib.rs:916`) called `pool.reserve_prefill()` even in hybrid recent-ring mode (`pool.recent.is_some()`), pre-pushing unsealed `Page::Device` entries onto `visit.pages` beyond `visit.rows / 128` (`visit_pages=1483` vs `visit_rows/128=1428`). Fixed by gating `reserve_prefill()` behind `pool.recent.is_none()`, bounding `snapshot_bytes()`/`capture_snapshot()` via `live_page_count()`, and capping `restore_snapshot()` `spill_count` to `max_spill`.
- **Resilient tool-call JSON repair & error surfacing:** Added `repair_json_strings()` and text-fallback recovery in `tool_codec.rs` (escaping raw `\n`/`\r`/`\t` and invalid bash backslash escapes inside JSON strings, and falling back to visible text on unparseable JSON; strict 500 behavior opt-in via `--strict-tool-json`) and fixed `GpuError::safe_diagnostic()` to print the exact inner error instead of the outer category name.

---

### Meta-Observation: Over-Cautious RLHF/RLVR Defensive Guards
A striking share of the runtime friction uncovered during this shakeout — rejecting benign Anthropic SDK fields (`anthropic-beta`, `thinking`, `output_config`, `metadata`, `eager_input_streaming`, `tool_choice.disable_parallel_tool_use`), treating standalone `X-Session-ID` as an orphaned OpenCode alias, hard-failing HTTP 500 on hallucinated tool names instead of returning `tool_use` for the harness to reject, capping `tool_prefix` at 8 files / 256 KiB / 4096 rows, and locking ROCm cartridges to CLI-only `FP16` — was **not** caused by underlying engine or hardware limits. They were overly defensive, allowlist-only refusal guards typical of over-cautious RLHF/RLVR coding habits in upstream GPT-authored runtime code, which passed synthetic unit tests cleanly and only surfaced once real external agent harnesses and long-context benchmarks hit the server.

