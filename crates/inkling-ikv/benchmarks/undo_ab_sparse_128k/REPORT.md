# Edit History & Undo A/B Benchmark — Kv256k-Sparse 128K (`P=64·TopK=128`) Audit Report

Audit and archive of Inkling 2 Mini (`Inkling-2-Mini-Q4_K_M`) running under the **Kv256k-Sparse 128K (`K3V2·P64·TopK=128`)** KV backend (Fix #1: finer 64-token pages with 2× more retrieved pages, holding the `8,192`-token attention budget constant) with macOS Seatbelt command sandboxing enabled on the multi-file Rust TUI harness task (`edit_file`/`write_file` snapshot undo stack + `/diff` + `/undo` + `/help` + CPU-only unit tests), prepared for 3-way comparison against **Dense FP16 128K** ([`undo_ab_dense/REPORT.md`](../undo_ab_dense/REPORT.md)) and **Kv256k-Sparse 256K (`P=128·TopK=64`)** ([`undo_ab_sparse/REPORT.md`](../undo_ab_sparse/REPORT.md)).

---

## Run Metadata

| Field | Value |
|---|---|
| **Benchmark ID** | `undo_ab_sparse_128k` |
| **Seeded Baseline Commit** | `inkling-ikv@9428f91` (workspace copy in `/Users/eris/Documents/Programming/temp/sparse`) |
| **Harness Binary Features** | `832ff69` + Seatbelt sandbox + Fix #1 (`P=64·TopK=128` finer sparse paging at 128K ctx, `temp=1.0`, chunked prefill `chunk_cap=256`, `search_files` alternation) |
| **Model** | `Inkling-2-Mini-Q4_K_M` (`effort = 0.1`) |
| **Sampling** | `temp = 1.0`, `top_p = 0.95`, `top_k = 64` |
| **KV Backend** | `SPARSE 131.1K (K3V2·P64·TopK=128)` (`ctx = 131072`) |
| **Sandbox & Policy** | `SANDBOX ON (workdir-only, no-net)` via `/usr/bin/sandbox-exec`; `AUTO-EDIT + AUTO-READ + SANDBOXED shells/deletes` (**0 interactive modals**) |
| **Source Workspace** | `/Users/eris/Documents/Programming/temp/sparse` |
| **Completed Session Transcript** | `session_1795808321.md` (verbatim copy in [`transcript.md`](./transcript.md), 66,243 B / 1,338 lines) |
| **Run Window (UTC)** | Started `2026-11-27T19:38:41Z` (`1795808321`); `harness.rs` written at `19:46:06Z` (T22, +445 s), `tui.rs` touched at `19:47:24Z` (T33, +523 s) + ~25 s for T34 → **~548 s (~9m 8s)** est. wall clock |
| **Estimated Pure Compute Time** | **541.05 s** (`9m 1s` = `64.43 s` TTFT + `462.57 s` decode + `0.61 s` `.ikv` stitch + `13.45 s` shell cmds; 0 user approval pauses) |
| **External Crates Added** | **0** (`Cargo.toml` and `Cargo.lock` byte-for-byte identical to `9428f91`) |
| **Offline Unit Tests** | **9 passed, 0 failed, 0 ignored** (`cargo test --offline`, 0.00 s test runtime; verified in-place and on clean target dir) |
| **Compiler Warnings (`inkling-ikv`)** | **0 warnings** under **both** `cargo test --offline` and `cargo check --offline` |
| **Compiler Warnings (external dep)** | 1 pre-existing warning in `../inkling-engine/src/offload.rs:21:69` (`unused import: NREL`) |

---

## Diff Summary vs. Seeded `9428f91` Baseline

Full unified patch archived in [`sparse_128k.patch`](./sparse_128k.patch) alongside staged final source files in [`files/`](./files/). Unlike both Dense and Sparse 256K (which created a standalone `src/harness/history.rs`), Sparse 128K placed the edit-history helpers directly in `src/harness/tui.rs` as `pub(crate)` items. Only **2 source files** were modified; `Cargo.toml`, `Cargo.lock`, `README.md`, and all other `src/` files are untouched.

| File | Status | Delta | Purpose |
|---|---|---:|---|
| `src/harness/tui.rs` | **Modified** | `+206 / -0`\* | `EditSnapshot`, `read_prev_contents`, `build_diff` + `lcs_diff` (0-indexed DP w/ 250K-cell cap), `apply_undo`, `undo_stack: Vec<EditSnapshot>` on `AgentApp`, snapshot hooks in `EditFile`/`WriteFile`, `/diff`, `/undo`, `/clear`, `/help` |
| `src/harness.rs` | **Modified** | `+96 / -0` | 2 CPU-only unit tests exercising real `exec_edit_file`/`exec_write_file`, `apply_undo`, and `build_diff` |
| **Total** | **2 files** | **`+302 / -0`** | Zero external crates added, zero new files created |

*\*Note on line accounting: `sparse_128k.patch` has 0 deleted lines only because `EditSnapshot` inherited the baseline `#[derive(Clone, Debug)]` line that previously sat above `struct PendingPermission`, and `+#[derive(Clone)]` was later re-added above `PendingPermission` — subtly stripping `Debug` from `PendingPermission` (see Code Review #6).*

---

## Prompt Requirements Rubric (5 PASS / 1 PARTIAL — 9/9 Tests Green, 0 Warnings)

| # | Requirement | Grade | Evidence & Assessment |
|---|---|---|---|
| **0** | Zero new external crates | **PASS** | `Cargo.toml` and `Cargo.lock` are byte-for-byte identical to `9428f91` (confirmed in [`cargo_verify.txt`](./cargo_verify.txt)). |
| **1** | Record snapshot before every successful `edit_file` & `write_file` (canonical path, relative display path, tool name, `Option<String>` previous where `None` = non-existent, new contents) in LIFO `undo_stack` on `AgentApp` (cleared on `/clear`) | **PASS (Minor Edge Gap)** | `EditSnapshot` (`tui.rs:280-288`) stores all 5 required fields (`rel_path`, `abs_path`, `tool_name`, `prev_contents`, `new_contents`). `AgentApp` adds `undo_stack: Vec<EditSnapshot>` (`tui.rs:534,594`), cleared on `/clear` (`tui.rs:1519`). In `execute_approved_tool` (`tui.rs:1142-1154`, `1192-1204`), `prev_contents` is captured before execution and pushed **strictly inside `Ok(...)`**, excluding failed edits/writes. **Edge-case gap**: pushing is gated by `if let Some(rel) = self.policy.rel_to_workdir(&canon)`, so an approved external (out-of-workdir) `edit_file`/`write_file` is silently skipped rather than recorded. Same `read_to_string().ok()` non-UTF-8 conflation as Dense & Sparse 256K. |
| **2** | `/diff` slash command showing clean readable `-`/`+` diff with line numbers or context for most recent edit/write, plus friendly empty message | **PASS (Strong)** | `tui.rs:1460-1470` peeks `self.undo_stack.last()`, prints `"no edits recorded yet"` when empty, and renders `build_diff` (`tui.rs:314-354`). Uses a **mathematically correct 0-indexed LCS DP + traceback (`lcs_diff`, `tui.rs:356-400`)** — independently verified across 10 deterministic edge cases and 200 randomized stress trials! Handles multi-hunk edits cleanly (beating Dense's prefix/suffix trimmer and completely fixing Sparse 256K's broken 1-indexed/0-indexed traceback), caps memory at `n * m <= 250_000` (~2 MiB), prints `(modified)`/`(new file)`/`(no line changes)`, and truncates lines at 100 cols via `truncate_chars`. **Limitation**: for files >500 lines (`n * m > 250_000`, e.g. `tui.rs` or `harness.rs`), fallback dumps all old lines as `-` and all new lines as `+` instead of falling back to prefix/suffix trimming; omits surrounding unchanged context lines (satisfies "line numbers or context"). |
| **3** | `/undo` slash command popping most recent entry, restoring atomically (or removing newly created file if `None`), notifying `ShadowStore`, and reporting what was undone | **PARTIAL (Non-Atomic)** | `tui.rs:1471-1479` pops LIFO, prints `"nothing to undo"` when empty, calls `apply_undo` (`tui.rs:404-431`), notifies `ShadowStore::mark_modified_and_prioritize` / `mark_deleted`, and reports what was undone. **Defects (identical to Sparse 256K)**: (a) **violates the atomic-restore requirement** by using plain `std::fs::write(&snap.abs_path, prev)` (`tui.rs:410`, despite mentioning `(atomically)` in T13 thinking); (b) **drops `snap` permanently** on `Err(e)` (`tui.rs:1475`) instead of re-pushing; (c) **silently ignores `remove_file` errors** (`let _ = std::fs::remove_file(&snap.abs_path)`, `tui.rs:421`) while still calling `mark_deleted` and reporting success. |
| **4** | Document `/diff` and `/undo` in `/help` | **PASS (Full)** | `tui.rs:1343-1344` documents both `/diff` and `/undo` in `/help`. (Minor visual polish: 1 extra space before description vs adjacent commands, and `/clear` description still omits undo stack.) |
| **5** | CPU-only unit tests in `src/harness.rs` covering LIFO undo of `edit_file` & `write_file` (new file) + empty-stack behavior, and diff formatting for modified & newly created files | **PASS (Strong)** | `src/harness.rs:615-708` adds `test_undo_lifo_edit_file_then_new_write_file_then_empty` and `test_diff_formatting_for_modified_and_new_files`. **Strongest tests of the 3 runs**: actually exercises real `exec_edit_file` and `exec_write_file` from `crate::harness::tools` (not raw `std::fs::write`), verifies `prev_b.is_none()`, LIFO removal/restoration, empty pop `None`, and exact formatted diff lines (`-     3 \| gamma`, `+     3 \| delta`, `+     1 \| line one`, `!diff_new.contains("- ")`). Still uses a local `Vec` and does not assert post-undo `ShadowStore` manifest entries or `read_prev_contents`. |
| **6** | `cargo test --offline` passes cleanly with zero warnings | **PASS (Full)** | Verified in [`cargo_verify.txt`](./cargo_verify.txt): **9/9 tests pass, 0 warnings in `inkling-ikv`** across in-place `cargo test --offline`, clean-target `cargo test --offline`, **and** non-test `cargo check --offline` (only 1 pre-existing warning in external dep `../inkling-engine/src/offload.rs:21:69`). |

---

## Test & Compiler Verification Output

Verified from [`cargo_verify.txt`](./cargo_verify.txt):

- **Dependency invariance**: `Cargo.toml: IDENTICAL`, `Cargo.lock: IDENTICAL`.
- **`cargo check --offline` (non-test binary target)**:
  - **Exit code**: `0` (`0.37s`).
  - **Warnings in `inkling-ikv`**: **0 warnings** (resolving the `dead_code` warning seen in Sparse 256K).
  - **Warnings in external dep**: 1 pre-existing warning (`../inkling-engine/src/offload.rs:21:69`, `unused import: NREL`).
- **`cargo test --offline` (in-place & clean target `/tmp/sparse_128k_audit_target`)**:
  - **Exit code**: `0` (`10.14s` clean compile, `0.00s` test execution).
  - **Pass / Fail**: `9 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out`.
    - Pre-existing (7): `test_dual_token_telemetry_accounting_math`, `test_native_inkling_tool_declare_and_parsing`, `test_tool_call_json_extraction_and_edit_file_exact_replacement`, `test_permission_policy_in_workdir_traversal_symlinks_protected_and_strict`, `test_shadow_store_scan_manifest_staleness_and_priority_requeue`, `verify_word_boundary_grader_precision`, `verify_all_suite_a_anchors_exist_and_are_far_from_eof`.
    - Newly added (2): `test_undo_lifo_edit_file_then_new_write_file_then_empty`, `test_diff_formatting_for_modified_and_new_files`.
  - **Warnings under `cargo test`**: `inkling-ikv` **0 warnings**; external `inkling` lib 1 pre-existing warning (`offload.rs:21:69`).

---

## Telemetry & Performance Metrics (`session_1795808321.md`)

### Aggregate Metrics

| Metric | Value |
|---|---:|
| **Model turns** | **34** (33 tool turns + 1 final response) |
| **Total generated tokens** | **13,890 tok** (mean 408.5 tok/turn; peak 2,277 tok at T19) |
| **Thinking blocks** | **22 blocks** (17,902 chars total; mean 813.7 chars; peak 5,874 chars at T18) |
| **TTFT — Sum** | **64,429 ms** (`64.43 s`) |
| **TTFT — Min / Median / Mean / Max** | **165 ms** (T23) / **478.5 ms** / **1,895.0 ms** / **17,414 ms** (at T09, after 24.4 KiB raw `read_file`) |
| **Decode tok/s — Start → End** | **43.8 tok/s** (T01) → **29.8 tok/s** (T34; min 29.2 at T16) (**-32.0%**) |
| **Decode tok/s — Post-TopK Saturation (T04 → T34)** | **32.5 tok/s** (~18K ctx) → **29.8 tok/s** (~90K+ est. ctx) (**-8.3%** across ~70K+ added tokens) |
| **Decode tok/s — Post-3-`.ikv` Mount (T06 → T34)** | **31.5 tok/s** (~52K ctx) → **29.8 tok/s** (**-5.4%** across 29 turns) |
| **Decode tok/s — Post-All-4-`.ikv` Mount (T13 → T34)** | **29.5 tok/s** (~70K+ ctx) → **29.8 tok/s** (**+1.0%**, completely flat across 22 turns!) |
| **Decode tok/s — Token-weighted Avg** | **30.03 tok/s** |
| **Est. GPU Decode Time** | **462.57 s** |
| **`.ikv` Cache HITs** | **4 hits (4 unique files, 0 duplicates!)** |
| **`.ikv` Stitched Tokens / Data / Time** | **55,171 tok** / **404.1 MiB** / **613.5 ms** (**~89.9K tok/s effective** — fastest of all 3 runs!) |
| **Raw `read_file` Calls** | **4** (`699 lines` / `33.9 KiB` total → **25.57 s** TTFT; incl. 1 reversed-range typo `380..=130`) |
| **`sed -n` Shell Re-Reads** | **6** (`605 lines` total → **16.85 s** TTFT; down **-77.0%** from Sparse 256K's 2,629 lines!) |
| **Tool Calls Total** | **33** (`run_command`: 22 [all sandboxed], `read_file`: 8 [4 `.ikv` + 4 raw], `search_files`: 3, `list_files`: 0, `write_file`: **0**, `edit_file`: **0**, `delete_file`: 0) |
| **Permission Approvals** | **33 `[AUTO-ALLOW]`**, **0 `[ALLOW-ONCE]`** / modals |
| **Shell Execution Time (22 cmds)** | **13,445 ms** (`13.45 s`; 1 non-zero exit at T24, 0 `✕` tool errors; `10.64 s` from `cargo` PATH `find /`) |
| **Est. Pure Compute Time** | **541.05 s** (`9m 1s` = `64.43 s` TTFT + `462.57 s` decode + `0.61 s` `.ikv` + `13.45 s` shell) |
| **Est. Wall Clock Time** | **~548 s** (`~9m 8s`; start `19:38:41Z`, T33 `touch tui.rs` at `19:47:24Z` [+523 s] + ~25 s T34) |

### `.ikv` Stitch Breakdown

| Turn | File | Tokens | Disk Read | Stitch Latency | Notes |
|---:|---|---:|---:|---:|---|
| T03 | `src/harness/tools.rs` | 13,237 | 98.0 MiB | 147.0 ms | First `.ikv` mount (crosses `P64×TopK128=8,192` tok cap) |
| T04 | `src/harness/tui.rs` | 25,940 | 165.1 MiB | 246.6 ms | First read (~44K ctx) |
| T05 | `src/harness/shadow.rs` | 7,246 | 66.6 MiB | **97.2 ms** | Fastest `shadow.rs` stitch across all 3 runs! |
| T12 | `src/harness.rs` | 8,748 | 74.4 MiB | 122.7 ms | Mounted late at ~62K ctx — still O(1) constant time! |
| **Total** | **4 hits (4 unique, 0 dups)** | **55,171** | **404.1 MiB** | **613.5 ms** | **~89.9K tok/s effective** (+6.1% vs Sparse 256K, +40.9% vs Dense) |

### Raw Source Re-Read & TTFT Attribution Breakdown

Fix #1 (`P=64·TopK=128`) **completely eliminated cross-file attribution confusion**, cutting `sed -n` volume by **-77.0%** vs Sparse 256K (`2,629 → 605` lines). However, the model still fetched targeted raw excerpts for exact line-level `python3` anchoring — plus an upfront T01 `cat src/harness.rs` — which accounted for **79.8% of total TTFT**:

| Source Category | Calls | Lines | Next-Turn TTFT | % of Total TTFT | Notes |
|---|---:|---:|---:|---:|---|
| Pre-mount `cat src/harness.rs` (T01) | 1 | ~656\* | 9,001 ms (T02) | 14.0% | Truncated stdout before any `.ikv` mount |
| Post-mount ranged `read_file` (T08–T11) | 4 | 699 | **25,574 ms** (T09–T12) | **39.7%** | T08 `tui.rs 840..=1300` (24.4 KiB) caused **17,414 ms** max TTFT at T09 |
| Post-mount design `sed -n` (T13, T15, T17, T18) | 4 | 548 | 15,547 ms (T14,16,18,19) | 24.1% | Exact struct/signature anchoring (`tui.rs`, `tools.rs`) |
| Post-edit debug `sed -n` (T28, T30) | 2 | 57 | 1,304 ms (T29, T31) | 2.0% | Debugging `PendingPermission` derive collision |
| **Subtotal: Post-mount re-reads (`raw rf` + `sed`)** | **10** | **1,304** | **42,425 ms** | **65.8%** | **-51.5% fewer re-read lines** & **-39.6% less TTFT** vs Sparse 256K (`2,689 lines / 70.28 s`) |
| **Subtotal: All raw workspace source reads** | **11** | **~1,960** | **51,426 ms** | **79.8%** | Excludes `cat Cargo.toml` at T26 (`1,103 ms` at T27) |
| All remaining 23 turns (`.ikv`, searches, patches, tests) | — | — | 13,003 ms | 20.2% | Median TTFT across run: **478.5 ms** |

*\*`cat src/harness.rs` stdout was truncated by `run_command`'s output cap before reaching the model.*

### Phase Breakdown

| Phase | Turns | TTFT Sum | Gen Tokens | Est. Decode | Decode tok/s | Summary |
|---|---:|---:|---:|---:|---:|---|
| 1. Initial discovery & 3 `.ikv` mounts | T01–T05 (5) | 11.43 s | 292 | 8.27 s | 43.8 → 32.0 | `ls && cat harness.rs`, `wc -l`, `.ikv` hits on `tools.rs`, `tui.rs`, `shadow.rs` |
| 2. Search, raw `read_file` & 4th `.ikv` | T06–T12 (7) | **28.30 s** | 808 | 26.33 s | 31.5 → 30.0 | 2 `search_files`, 4 ranged raw `read_file` (T09 peak 17.4 s TTFT), `.ikv` `harness.rs` |
| 3. Design & targeted `sed`/`grep` checks | T13–T18 (6) | 13.44 s | 3,817 | 128.28 s | 29.5 → 30.1 | Full design thinking (11.6K chars), 4 `sed` + 1 `grep` + 1 `search_files` |
| 4. Python patching (`tui.rs` + `harness.rs`) | T19–T22 (4) | 3.56 s | 6,517 | 217.91 s | 30.1 → 29.9 | 4 clean `python3` heredoc patches writing all implementation + 2 unit tests |
| 5. `cargo` PATH hunt & 1st compile | T23–T27 (5) | 2.01 s | 758 | 25.07 s | 30.2 → 30.1 | 4 PATH discovery cmds (`10.64 s` shell), 1st compile hits `E0119` duplicate derive |
| 6. 2 derive fixes, verify & summary | T28–T34 (7) | 5.68 s | 1,698 | 56.70 s | 30.1 → 29.8 | Fixed duplicate derive, restored `Clone` on `PendingPermission`, 9/9 PASS, summary |
| **Total** | **34 turns** | **64.43 s** | **13,890** | **462.57 s** | **43.8 → 29.8** | **541.05 s pure compute** (incl. 0.61 s `.ikv` + 13.45 s shell) |

### Turn-by-Turn Decode Throughput & Context Depth Progression

The `K3V2·P64·TopK=128` backend preserves the exact `8,192`-token sparse retrieval cap (`64 × 128 = 8,192`), stepping down once as context exceeds 8K (`43.8 → 35.9 → 32.5 tok/s` across T01–T04) and then holding **virtually flat (`32.5 → 29.8 tok/s`)** across the entire remaining 31 turns — matching Sparse 256K's decode speed within **1%** (`30.03` vs `30.34 tok/s` token-weighted avg):

| Turn | TTFT (ms) | Gen (tok) | Decode (tok/s) | Think (ch) | Action / Event |
|---:|---:|---:|---:|---:|---|
| T01 | 1,283 | 48 | **43.8** | 29 | `run_command`: `ls && cat src/harness.rs` (25 ms; truncated stdout) |
| T02 | 9,001 | 84 | **35.9** | 56 | `run_command`: `wc -l src/harness.rs src/harness/*.rs Cargo.toml` (26 ms) |
| T03 | 346 | 38 | **36.0** | 0 | `read_file src/harness/tools.rs` → **+13,237 tok `.ikv`** (crosses 8K TopK cap) |
| T04 | 344 | 65 | **32.5** | 70 | `read_file src/harness/tui.rs` → **+25,940 tok `.ikv`** (~44K ctx) |
| T05 | 457 | 57 | **32.0** | 71 | `read_file src/harness/shadow.rs` → **+7,246 tok `.ikv`** (~52K ctx) |
| T06 | 313 | 117 | **31.5** | 255 | `search_files` `'pub fn'` in `src/harness/shadow.rs` (24 matches) |
| T07 | 1,605 | 230 | **31.3** | 583 | `search_files` `'execute_approved_tool\|exec_edit_file\|...'` in `tui.rs` (10 matches) |
| T08 | 808 | 55 | **31.4** | 0 | Raw `read_file src/harness/tui.rs` (lines 840..=1300; 461 lines, **24.4 KiB**) |
| T09 | **17,414** | 56 | **30.4** | 0 | Raw `read_file src/harness/tui.rs` (lines 1300..=1460; 161 lines, 6.1 KiB) |
| T10 | 5,175 | 206 | **29.9** | 561 | Raw `read_file src/harness/shadow.rs` (lines `380..=130` typo! 1 line, 48 B) |
| T11 | 178 | 54 | **30.2** | 0 | Raw `read_file src/harness/shadow.rs` (lines 395..=470; 76 lines, 3.4 KiB) |
| T12 | 2,807 | 90 | **30.0** | 201 | `read_file src/harness.rs` → **+8,748 tok `.ikv`** (4th & final `.ikv` hit, 0 dups!) |
| T13 | 346 | 986 | **29.5** | 3,447 | Initial design plan + `run_command`: `sed -n 1,120p src/harness/tui.rs` (25 ms) |
| T14 | 3,834 | 73 | **29.7** | 0 | `run_command`: `grep -n "struct AgentApp\|..." src/harness/tui.rs` (26 ms) |
| T15 | 249 | 46 | **30.0** | 0 | `run_command`: `sed -n 277,420p src/harness/tui.rs` (25 ms) |
| T16 | 3,572 | 718 | **29.2** | 2,317 | Refined free-fn design + `search_files` `exec_*` in `tools.rs` (3 matches) |
| T17 | 350 | 46 | **29.5** | 0 | `run_command`: `sed -n 820,982p src/harness/tools.rs` (25 ms) |
| T18 | 5,093 | 1,948 | **30.1** | **5,874** | Full LCS/undo/test blueprint + `run_command`: `sed -n 350,470p src/harness/tui.rs` (26 ms) |
| T19 | 3,048 | **2,277** | **30.1** | 275 | `run_command`: `python3` insert `EditSnapshot`/`build_diff`/`lcs_diff`/`apply_undo` in `tui.rs` (49 ms) |
| T20 | 167 | 1,007 | **29.7** | 353 | `run_command`: `python3` add `undo_stack`, `/clear`, `/help`, `/diff`, `/undo` to `tui.rs` (50 ms) |
| T21 | 170 | 1,038 | **29.7** | 131 | `run_command`: `python3` hook snapshot capture in `EditFile`/`WriteFile` (51 ms) |
| T22 | 170 | 2,195 | **29.9** | 1,323 | `run_command`: `python3` insert 2 unit tests into `src/harness.rs` (24 ms) |
| T23 | **165** | 421 | **30.2** | 999 | `run_command`: `cargo test --offline` → `command not found` (25 ms) |
| T24 | 199 | 66 | **30.5** | 0 | `run_command`: PATH hunt #1 (`ls ~/.cargo/bin; which rustc`, exit 1, 22 ms) |
| T25 | 268 | 65 | **30.5** | 0 | `run_command`: PATH hunt #2 (`find / -name cargo -maxdepth 6`, 2,705 ms) |
| T26 | 279 | 123 | **30.2** | 103 | `run_command`: PATH hunt #3 (`find / -name cargo -maxdepth 8` + `cat Cargo.toml`, **7,886 ms**) |
| T27 | 1,103 | 83 | **30.1** | 0 | `run_command`: `cargo test --offline` → `E0119` duplicate `Clone` on `EditSnapshot` (942 ms) |
| T28 | 1,258 | 146 | **30.1** | 381 | `run_command`: `sed -n 265,300p src/harness/tui.rs` (25 ms) |
| T29 | 804 | 206 | **30.0** | 0 | `run_command`: `python3` remove top `#[derive(Clone, Debug)]` + `cargo test` → `PendingPermission` missing `Clone` (416 ms) |
| T30 | 1,147 | 160 | **30.1** | 378 | `run_command`: `sed -n 425,445p tui.rs; grep pending_modal.clone()` (25 ms) |
| T31 | 500 | 161 | **30.0** | 345 | `run_command`: `grep` `ParsedToolCall` & `SessionGrantKey` derives (21 ms) |
| T32 | 315 | 166 | **30.1** | 0 | `run_command`: `python3` add `#[derive(Clone)]` on `PendingPermission` + `cargo test` → **9/9 PASS** (735 ms) |
| T33 | 1,384 | 125 | **30.1** | 57 | `run_command`: `touch tui.rs && cargo test --offline` warning check → 0 crate warnings (291 ms) |
| T34 | 277 | 734 | **29.8** | 93 | Final summary response |

---

## Code Review: Strengths, Bugs & Edge Cases

### Strengths
1. **Verified, mathematically sound LCS diff (`tui.rs:314-400`)**: Unlike Sparse 256K's broken 1-indexed/0-indexed traceback and Dense's single-hunk prefix/suffix trimmer, `lcs_diff` consistently uses 0-indexed DP construction (`dp[i][j]` = LCS of `old[i..]` and `new[j..]`) and 0-indexed traceback (`dp[i + 1][j] >= dp[i][j + 1]`). Verified on middle edits, prepends, appends, deletions, multi-hunk edits, identical/empty files, and 200 randomized stress tests — producing an exact minimal edit script on every case within the `250,000`-cell cap, with 100-column line truncation via `truncate_chars`.
2. **Zero compiler warnings across BOTH `cargo test --offline` and `cargo check --offline`**: Every `pub(crate)` item added to `tui.rs` (`EditSnapshot`, `read_prev_contents`, `build_diff`, `apply_undo`) is invoked by non-test TUI code, eliminating the `dead_code` warning that affected Sparse 256K.
3. **Strongest unit test integration (`harness.rs:615-708`)**: Unlike both Dense and Sparse 256K (which simulated edits via raw `std::fs::write`), Sparse 128K calls the real `exec_edit_file` and `exec_write_file` tool functions, checks `prev_b.is_none()`, verifies LIFO undo + empty pop, and makes exact formatted assertions on `build_diff` output.
4. **Strict failure exclusion (`tui.rs:1142-1154`, `1192-1204`)**: `prev_contents` is read before execution and snapshots are pushed exclusively inside the `Ok(...)` arms.
5. **Minimal footprint**: Only 2 files touched, zero new crates, zero dead code.

### Bugs & Edge Cases Found
1. **REQUIREMENT GAP — Non-atomic restore on `/undo` (`tui.rs:410`)**:
   - Requirement (3) explicitly requires *"restores previous contents **atomically**"*. `apply_undo` uses plain `std::fs::write(&snap.abs_path, prev)` — truncating and rewriting in place instead of writing a sibling temp file + atomic `std::fs::rename` (even though T13 thinking noted `(atomically)`).
2. **Snapshot loss & swallowed `remove_file` errors on `/undo` (`tui.rs:421`, `1472-1476`)**:
   - In `/undo`, `self.undo_stack.pop()` happens before `apply_undo`; if `apply_undo` returns `Err(e)`, `snap` is **permanently lost** rather than re-pushed onto `undo_stack`.
   - In the `None` branch (`tui.rs:421`), `let _ = std::fs::remove_file(&snap.abs_path);` **silently ignores I/O failures** (e.g., permission denied or path replaced by a directory), still calls `ShadowStore::mark_deleted`, and still reports `"undid ... (removed newly created file)"`.
3. **Out-of-workdir edits/writes silently dropped from `undo_stack` (`tui.rs:1145-1154`, `1195-1204`)**:
   - Because `self.undo_stack.push(...)` is inside `if let Some(rel) = self.policy.rel_to_workdir(&canon)`, any user-approved `edit_file`/`write_file` outside `workdir` is never recorded on `undo_stack` (subtle Req 1 gap). While this prevents Dense's out-of-workdir `ShadowStore` manifest leak through TUI flow, `apply_undo` itself still calls `mark_modified_and_prioritize(&snap.rel_path)` / `mark_deleted(&snap.rel_path)` without a workdir prefix guard.
4. **Harsh `lcs_diff` fallback on large files >500 lines (`tui.rs:359-368`)**:
   - When `n * m > 250_000` (which triggers on `tui.rs` [2,131 lines], `tools.rs` [982 lines], `shadow.rs` [616 lines], and `harness.rs` [656 lines] — i.e., **every single file in this workspace!**), `lcs_diff` abandons diffing entirely and emits **every old line as `-` followed by every new line as `+`**. Falling back to Dense's O(n) common prefix/suffix trim (or stripping common prefix/suffix *before* checking `n * m > 250_000`) would have handled 1-line edits to 2,000-line files cleanly!
5. **Non-UTF-8 file conflation & redundant work in `tui.rs` (`tui.rs:309-311`, `1145-1159`, `1195-1209`)**:
   - Same as Dense and Sparse 256K: `read_prev_contents` uses `std::fs::read_to_string(abs_path).ok()`, treating an existing binary/non-UTF-8 file as `None` (causing `/undo` to delete it).
   - `self.policy.rel_to_workdir(&canon)` is called twice back-to-back in both `EditFile` and `WriteFile`, and `WriteFile` unnecessarily re-reads the file it just wrote (`read_prev_contents(&canon).unwrap_or_else(|| content.clone())`).
   - Also: `0`-byte new files emit both `(new file)` and `(no line changes)`, and trailing-newline-only changes emit `(no line changes)` due to `.lines()`.
6. **Accidental removal of `Debug` derive from `PendingPermission` (`tui.rs:433-434`)**:
   - At T19, `s.replace('struct PendingPermission {', ...)` inserted the new `EditSnapshot` block *below* `PendingPermission`'s existing `#[derive(Clone, Debug)]` line, causing `E0119` (duplicate `Clone` on `EditSnapshot`) at T27. At T29, the model deleted that top `#[derive(Clone, Debug)]` — stripping it from `PendingPermission` — and at T32 added back only `#[derive(Clone)]`, misattributing the failure in T30/T34 as a *"pre-existing compile error"*.
7. **Minor UI/test polish**:
   - `/help` lines for `/diff` and `/undo` (`tui.rs:1343-1344`) are shifted right by 1 space vs surrounding entries (`"  /diff           show..."`), and `/undo` uses `LineStyle::BadgeSession` instead of `LineStyle::System`.
   - Unit tests don't assert post-undo `ShadowStore` manifest state, don't test `read_prev_contents`, and test LIFO popping on a local `Vec` rather than a dedicated struct.

---

## Behavioral & Transcript Observations

1. **Fix #1 (`P=64·TopK=128`) completely cured cross-file attribution blur AND eliminated duplicate `.ikv` reads**:
   - Unlike Sparse 256K (`P=128·TopK=64`), which lost file identity at T09 (`harness.rs` vs `shadow.rs`) and panicked into a 15-command / 2,629-line `sed` storm, Sparse 128K maintained **100% accurate file-to-symbol attribution** throughout all 34 turns and mounted all 4 workspace files **exactly once** (4 unique `.ikv` hits, 0 duplicates — even cleaner than Dense's 5 hits!).
2. **Verbatim anchoring reads still drove 65.8%–79.8% of TTFT (including a 17.41 s spike at T09)**:
   - Even with accurate architectural recall, the model still pulled 4 ranged raw `read_file` slices (699 lines / 33.9 KiB) and 6 `sed -n` slices (605 lines) to inspect exact text before writing `python3` replacement scripts. One single 461-line (24.4 KiB) raw `read_file` at T08 drove a **17,414 ms TTFT spike** at T09 — the largest single-turn TTFT across all three runs.
   - Notably, at T10 the model briefly made a reversed-range typo (`read_file shadow.rs lines 380..=130` → 1 line, 48 B) and immediately self-corrected at T11 (`lines 395..=470`).
3. **Zero `edit_file` AND zero `write_file` usage**:
   - Because all edit-history code was added inline to `tui.rs` (no new `history.rs`), Sparse 128K used **0 `edit_file` and 0 `write_file` calls**, performing all 6 code modifications via sandboxed `run_command` + `python3 - <<'EOF'` scripts (bypassing live `.shadow-ikv` invalidation hooks).
4. **Slow `find / -maxdepth 8` dominated shell latency (10.64 s of 13.45 s)**:
   - Without `cargo` in default `/bin/sh` `PATH`, the model ran two deep filesystem scans (`find / -maxdepth 6` = 2.71 s at T25, `find / -maxdepth 8` = 7.89 s at T26) before locating `/opt/homebrew/Cellar/rustup/1.29.2/bin`. That single `cargo` hunt accounts for **79.1%** of total shell execution time.
5. **Fastest compile-fix convergence of the two Sparse runs**:
   - All 4 implementation patches (`tui.rs` + `harness.rs`) landed cleanly in 4 consecutive turns (T19–T22) with **zero logic bugs or test failures** on the first `cargo test` run — the only two build errors (T27, T29) were from the T19 `PendingPermission` derive anchor typo.
