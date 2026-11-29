# Edit History & Undo A/B Benchmark — Kv256k-Sparse 256K Audit Report

Audit and archive of Inkling 2 Mini (`Inkling-2-Mini-Q4_K_M`) running under the **Kv256k-Sparse 256K** (`K3V2·P128·TopK=64`) KV backend with macOS Seatbelt command sandboxing enabled on the multi-file Rust TUI harness task (`edit_file`/`write_file` snapshot undo stack + `/diff` + `/undo` + `/help` + CPU-only unit tests), prepared for head-to-head A/B comparison against the archived **Dense FP16 128K** run ([`undo_ab_dense/REPORT.md`](../undo_ab_dense/REPORT.md)).

---

## Run Metadata

| Field | Value |
|---|---|
| **Benchmark ID** | `undo_ab_sparse` |
| **Seeded Baseline Commit** | `inkling-ikv@9428f91` (workspace copy in `/Users/eris/Documents/Programming/temp/sparse`) |
| **Harness Binary Features** | `832ff69` + Seatbelt sandbox (`temp=1.0` default, `Kv256kPool` chunked prefill `chunk_cap=256`, `search_files` alternation, macOS Seatbelt workdir sandbox) |
| **Model** | `Inkling-2-Mini-Q4_K_M` (`effort = 0.1`) |
| **Sampling** | `temp = 1.0`, `top_p = 0.95`, `top_k = 64` |
| **KV Backend** | `SPARSE 262.1K (K3V2·P128·TopK=64)` (`ctx = 262144`) |
| **Sandbox & Policy** | `SANDBOX ON (workdir-only, no-net)` via `/usr/bin/sandbox-exec`; `AUTO-EDIT + AUTO-READ + SANDBOXED shells/deletes` (**0 interactive modals**) |
| **Source Workspace** | `/Users/eris/Documents/Programming/temp/sparse` |
| **Completed Session Transcript** | `session_1795806832.md` (verbatim copy in [`transcript.md`](./transcript.md), 73,474 B / 1,201 lines) |
| **Run Window (UTC)** | Started `2026-11-27T19:13:52Z` (`1795806832`); final file write at `19:25:27Z` (T50) + ~24 s for T51–T52 → **~719 s (~12m 0s)** est. wall clock |
| **Estimated Pure Compute Time** | **686.06 s** (`94.24 s` TTFT + `585.25 s` decode + `0.74 s` `.ikv` stitch + `5.83 s` shell cmds; 0 user approval pauses) |
| **External Crates Added** | **0** (`Cargo.toml` and `Cargo.lock` byte-for-byte identical to `9428f91`) |
| **Offline Unit Tests** | **9 passed, 0 failed, 0 ignored** (`cargo test --offline`, 0.00 s test runtime; verified in-place and on clean target dir) |
| **Compiler Warnings (`inkling-ikv`)** | **0 warnings** under `cargo test --offline`; **1 `dead_code` warning** under `cargo check --offline` (`History::is_empty` at `src/harness/history.rs:88:12`) |
| **Compiler Warnings (external dep)** | 1 pre-existing warning in `../inkling-engine/src/offload.rs:21:69` (`unused import: NREL`) |

---

## Diff Summary vs. Seeded `9428f91` Baseline

Full unified patch archived in [`sparse.patch`](./sparse.patch) alongside staged final source files in [`files/`](./files/). Only 3 source files were added or modified; `Cargo.toml`, `Cargo.lock`, `README.md`, and all other `src/` files are untouched.

| File | Status | Delta | Purpose |
|---|---|---:|---|
| `src/harness/history.rs` | **Created** | `+157` | `EditSnapshot`, `render_diff` (LCS DP), `History` manager struct (`record`, `clear`, `diff_latest`, `undo_latest`, `is_empty`), and `rel_opt` |
| `src/harness/tui.rs` | **Modified** | `+28 / -0` | `edit_history: History` field on `AgentApp`, snapshot recording on `EditFile`/`WriteFile`, `/diff`, `/undo`, `/clear`, `/help` |
| `src/harness.rs` | **Modified** | `+68 / -0` | `pub mod history;` registration + 2 CPU-only unit tests |
| **Total** | **3 files** | **`+253 / -0`** | Zero external crates added |

---

## Prompt Requirements Rubric (4 PASS / 2 PARTIAL — 9/9 Tests Green)

| # | Requirement | Grade | Evidence & Assessment |
|---|---|---|---|
| **0** | Zero new external crates | **PASS** | `Cargo.toml` and `Cargo.lock` are byte-for-byte identical to `9428f91` (confirmed in [`cargo_verify.txt`](./cargo_verify.txt)). |
| **1** | Record snapshot before every successful `edit_file` & `write_file` (canonical path, relative path, tool name, `Option<String>` previous where `None` = non-existent, new contents) in LIFO `undo_stack` on `AgentApp` (cleared on `/clear`) | **PASS (Strong)** | `EditSnapshot` (`history.rs:11-18`) stores all 5 required fields, managed inside `History { workdir, shadow, stack: Vec<EditSnapshot> }` (`history.rs:73-77`) stored as `edit_history: History` on `AgentApp` (`tui.rs:376,438`) and cleared on `/clear` (`tui.rs:1335`). In `execute_approved_tool` (`tui.rs:986-991`, `1029-1033`), `previous` is read before execution and `edit_history.record(...)` is called **exclusively inside `Ok(...)`**, so failed edits/writes are never recorded. Same non-UTF-8 `read_to_string().ok()` edge case as Dense. |
| **2** | `/diff` slash command showing clean readable `-`/`+` diff with line numbers or context for most recent edit/write, plus friendly empty message | **PARTIAL (Buggy LCS)** | `tui.rs:1321-1329` calls `self.edit_history.diff_latest()`, emits `"No recorded edit/write yet."` when empty, prints a `--- <rel> (<tool>) ---` header, and formats `-`/`+`/` ` lines with 1-indexed line numbers. Brand-new files (`previous == None`) take a clean fast path (`history.rs:26-32`). **Critical correctness defect**: for modified files, `render_diff` (`history.rs:36-61`) mixes a **1-indexed DP table** with a **0-indexed traceback** (`dp[i+1][j]` vs `dp[i][j+1]` instead of `dp[i+2][j+1]` vs `dp[i+1][j+2]`), causing **bogus removals and re-additions of unchanged lines on virtually every edit or insertion** (including Sparse's own 3-line unit test!). Additionally dumps the entire file with zero context windowing and allocates an unbounded $O(n \cdot m)$ `Vec<Vec<usize>>`. |
| **3** | `/undo` slash command popping most recent entry, restoring atomically (or removing newly created file if `None`), notifying `ShadowStore`, and reporting what was undone | **PARTIAL (Non-Atomic)** | `tui.rs:1330-1333` calls `self.edit_history.undo_latest()`, which pops LIFO, reports `"Nothing to undo (history empty)."` when empty, restores contents or removes newly created files, and **cleanly guards `ShadowStore` updates with `rel_opt(&self.workdir, &snap.canonical_path)`** (`history.rs:133,142,153-157`), preventing out-of-workdir manifest pollution. **Failures**: (a) **violates the atomic-restore requirement** by using plain `std::fs::write` (`history.rs:130`, truncates in place; the model explicitly rationalized skipping atomic tmp+rename in T19 thinking); (b) **drops `snap` permanently** on write error instead of re-pushing; (c) **silently ignores `remove_file` errors** (`let _ = std::fs::remove_file(...)`, `history.rs:141`) and still reports success + calls `mark_deleted`. |
| **4** | Document `/diff` and `/undo` in `/help` | **PASS (Full)** | `tui.rs:1173-1174` adds properly aligned `/diff` and `/undo` entries to the `/help` command list. (Same minor polish gap as Dense: `/clear` help still says `reset conversation context & transcript`.) |
| **5** | CPU-only unit tests in `src/harness.rs` covering LIFO undo of `edit_file` & `write_file` (new file) + empty-stack behavior, and diff formatting for modified & newly created files | **PASS (Adequate)** | `src/harness.rs:658-723` adds `test_history_lifo_undo_edit_and_write_new_file_and_empty_stack` and `test_diff_formatting_modified_and_new_file`. Both are 100% CPU-only (`TestDir` + `ShadowStore::open`), exercise the actual `History` API (`record`, `undo_latest`, `diff_latest`, `is_empty`) rather than a raw `Vec`, and test all required scenarios. **Weakness**: diff assertions are overly permissive (`d.contains("-")`, `d.contains("+")`, `d.contains("line2")`), allowing the broken LCS output (`- 3 \| line3` + `+ 3 \| line3`) to pass undetected; neither `ShadowStore` post-undo state nor `History::clear()` is asserted. |
| **6** | `cargo test --offline` passes cleanly with zero warnings | **PASS w/ Caveat** | `cargo test --offline` (both in-place and clean build) passes **9/9 tests with 0 warnings in `inkling-ikv`**. However, non-test **`cargo check --offline` emits 1 `dead_code` warning** (`src/harness/history.rs:88:12`: `method is_empty is never used`) because `is_empty()` is only invoked from `#[cfg(test)]` code and the model never ran `cargo check`. |

---

## Test & Compiler Verification Output

Verified from [`cargo_verify.txt`](./cargo_verify.txt):

- **Dependency invariance**: `Cargo.toml: IDENTICAL`, `Cargo.lock: IDENTICAL`.
- **`cargo test --offline` (in-place & clean target `/tmp/sparse_audit_target`)**:
  - **Exit code**: `0` (`8.72s` clean compile, `0.00s` test execution).
  - **Pass / Fail**: `9 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out`.
    - Pre-existing (7): `test_dual_token_telemetry_accounting_math`, `test_native_inkling_tool_declare_and_parsing`, `test_tool_call_json_extraction_and_edit_file_exact_replacement`, `test_permission_policy_in_workdir_traversal_symlinks_protected_and_strict`, `test_shadow_store_scan_manifest_staleness_and_priority_requeue`, `verify_word_boundary_grader_precision`, `verify_all_suite_a_anchors_exist_and_are_far_from_eof`.
    - Newly added (2): `test_history_lifo_undo_edit_and_write_new_file_and_empty_stack`, `test_diff_formatting_modified_and_new_file`.
  - **Warnings under `cargo test`**: `inkling-ikv` **0 warnings**; external `inkling` lib 1 pre-existing warning (`offload.rs:21:69`, `unused import: NREL`).
- **`cargo check --offline` (non-test binary target)**:
  - **Exit code**: `0` (`0.22s`).
  - **Warnings in `inkling-ikv`**: **1 warning**:
    ```text
    warning: method `is_empty` is never used
      --> src/harness/history.rs:88:12
       |
    79 | impl History {
       | ------------ method in this implementation
    ...
    88 |     pub fn is_empty(&self) -> bool {
       |            ^^^^^^^^
    ```
  - **Warnings in external dep**: 1 pre-existing warning (`offload.rs:21:69`, `NREL`).

---

## Telemetry & Performance Metrics (`session_1795806832.md`)

### Aggregate Metrics

| Metric | Value |
|---|---:|
| **Model turns** | **52** (51 tool turns + 1 final response) |
| **Total generated tokens** | **17,758 tok** (mean 341.5 tok/turn; peak 3,441 tok at T19) |
| **Thinking blocks** | **32 blocks** (25,117 chars total; mean 784.9 chars; peak 4,503 chars at T19) |
| **TTFT — Sum** | **94,242 ms** (`94.24 s`) |
| **TTFT — Min / Median / Mean / Max** | **144 ms** / **755.0 ms** / **1,812.3 ms** / **10,835 ms** (at T15) |
| **Decode tok/s — Start → End** | **42.3 tok/s** (T01; peak 42.4 at T02) → **30.2 tok/s** (T52; min 29.7 at T47) (**-28.6%**) |
| **Decode tok/s — Post-TopK Saturation (T04 → T52)** | **32.6 tok/s** (~9K ctx) → **30.2 tok/s** (~110K+ est. ctx) (**-7.4%** across ~100K+ added tokens) |
| **Decode tok/s — Post-62.4K Mount (T08 → T52)** | **31.7 tok/s** → **30.2 tok/s** (**-4.7%** across 45 deep-context turns) |
| **Decode tok/s — Token-weighted Avg** | **30.34 tok/s** |
| **Est. GPU Decode Time** | **585.25 s** |
| **`.ikv` Cache HITs** | **5 hits** (4 unique files + 1 duplicate `shadow.rs` read) |
| **`.ikv` Stitched Tokens / Data / Time** | **62,417 tok** / **470.7 MiB** / **737.2 ms** (~84.7K tok/s effective) |
| **Raw `read_file` Calls** | **0** (but model ran **15 `sed -n` shell reads** totaling **2,629 lines** of workspace source!) |
| **Tool Calls Total** | **51** (`run_command`: 43 [all sandboxed], `read_file`: 5, `search_files`: 2, `write_file`: 1, `list_files`: 0, `edit_file`: **0**, `delete_file`: 0) |
| **Permission Approvals** | **51 `[AUTO-ALLOW]`**, **0 `[ALLOW-ONCE]`** / modals |
| **Shell Execution Time (43 cmds)** | **5,829 ms** (`5.83 s`; 0 non-zero exit codes, 0 `✕` tool errors) |
| **Est. Pure Compute Time** | **686.06 s** (`11m 26s` = `94.24 s` TTFT + `585.25 s` decode + `0.74 s` `.ikv` + `5.83 s` shell) |
| **Est. Wall Clock Time** | **~719 s** (`~12m 0s`; start `19:13:52Z`, T50 file write `19:25:27Z`, T51–T52 ~24 s) |

### `.ikv` Stitch Breakdown

| Turn | File | Tokens | Disk Read | Stitch Latency | Notes |
|---:|---|---:|---:|---:|---|
| T03 | `src/harness.rs` | 8,748 | 74.4 MiB | 116.1 ms | First read (crosses `TopK=64×P128=8,192` tok threshold) |
| T04 | `src/harness/tools.rs` | 13,237 | 98.0 MiB | 156.8 ms | First read |
| T05 | `src/harness/tui.rs` | 25,940 | 165.1 MiB | 248.8 ms | First read |
| T06 | `src/harness/shadow.rs` | 7,246 | 66.6 MiB | 108.6 ms | First read |
| T07 | `src/harness/shadow.rs` | 7,246 | 66.6 MiB | 106.9 ms | **Duplicate re-read** (-1.7 ms — flat constant-time K3V2 stitch!) |
| **Total** | **5 hits (4 unique)** | **62,417** | **470.7 MiB** | **737.2 ms** | **~84.7K tok/s effective** (24.6% faster than Dense's 978.3 ms) |

### Phase Breakdown

| Phase | Turns | TTFT Sum | Gen Tokens | Est. Decode | Decode tok/s | Summary |
|---|---:|---:|---:|---:|---:|---|
| 1. Discovery & `.ikv` mounts | T01–T08 (8) | 3.61 s | 500 | 14.56 s | 42.3 → 31.7 | `ls`/`wc`, 5 `.ikv` hits (incl. dup `shadow.rs`), `search_files` |
| 2. Attribution blur & raw `sed` wave 1 | T09–T18 (10) | **54.33 s** | 2,573 | 81.72 s | 31.3 → 31.5 | Confused `harness.rs` vs `shadow.rs`; re-read 1,900+ lines via `sed` |
| 3. `history.rs` write & `sed` wave 2 | T19–T25 (7) | **17.93 s** | 4,098 | 135.91 s | 30.1 → 30.3 | Wrote `history.rs` (3,441 tok), then re-`sed`'d `tui.rs` again (680+ lines) |
| 4. Patching `tui.rs` & `harness.rs` | T26–T33 (8) | 2.82 s | 3,826 | 127.26 s | 30.1 → 30.2 | 8 `python3` heredoc scripts (incl. 2 immediate self-fixes in `AgentApp::new`) |
| 5. `cargo` search #1 & unit tests | T34–T41 (8) | 6.04 s | 3,381 | 112.79 s | 30.5 → 30.1 | Failed to find `cargo`, gave up temporarily, wrote 2 unit tests via `python3` |
| 6. `rustup` found + 3 fix cycles + summary | T42–T52 (11) | 9.50 s | 3,380 | 113.01 s | 30.0 → 30.2 | Found `rustup which cargo`; fixed field collision, DP OOB panic, `len` warning |
| **Total** | **52 turns** | **94.24 s** | **17,758** | **585.25 s** | **42.3 → 30.2** | **686.06 s pure compute** (incl. 0.74 s `.ikv` + 5.83 s shell) |

### Turn-by-Turn Decode Throughput & Context Depth Progression

The signature **Kv256k-Sparse (`K3V2·P128·TopK=64`)** scaling profile is unmistakable: decode steps down once when context crosses the `TopK × P = 64 × 128 = 8,192` token retrieval cap (`42.0 → 32.6 tok/s` at T03 → T04), and then stays **virtually flat (`32.8 → 30.2 tok/s`)** across ~100K+ tokens of `.ikv` cartridges, raw `sed` dumps, and 17.8K generated tokens:

| Turn | TTFT (ms) | Gen (tok) | Decode (tok/s) | Think (ch) | Action / Event |
|---:|---:|---:|---:|---:|---|
| T01 | 1,344 | 45 | **42.3** | 35 | `run_command`: `ls && ls src` (20 ms) |
| T02 | 204 | 54 | **42.4** | 0 | `run_command`: `ls src/harness && wc -l ...` (24 ms) |
| T03 | 310 | 36 | **42.0** | 0 | `read_file src/harness.rs` → **+8,748 tok `.ikv`** (crosses 8K TopK cap) |
| T04 | 283 | 81 | **32.6** | 112 | `read_file src/harness/tools.rs` → **+13,237 tok `.ikv`** (~22K ctx) |
| T05 | 366 | 38 | **32.8** | 0 | `read_file src/harness/tui.rs` → **+25,940 tok `.ikv`** (~48K ctx) |
| T06 | 460 | 38 | **32.6** | 0 | `read_file src/harness/shadow.rs` → **+7,246 tok `.ikv`** (~56K ctx) |
| T07 | 323 | 87 | **31.8** | 156 | **Duplicate** `read_file src/harness/shadow.rs` → **+7,246 tok `.ikv`** (~63K ctx) |
| T08 | 320 | 121 | **31.7** | 212 | `search_files` `'edit_file\|write_file\|exec_edit_file\|exec_write_file'` in `src` (44 matches) |
| T09 | 3,539 | 603 | **31.3** | 2,094 | **Attribution blur!** `run_command`: `head -20` on `harness.rs`, `shadow.rs`, `tui.rs` (24 ms) |
| T10 | 1,923 | 177 | **31.4** | 494 | `run_command`: `sed -n '1,120p' src/harness.rs` (25 ms) |
| T11 | 3,026 | 82 | **31.6** | 127 | `run_command`: `sed -n '20,240p' src/harness/tui.rs` (26 ms) |
| T12 | 5,736 | 47 | **32.0** | 0 | `run_command`: `sed -n '240,560p' src/harness/tui.rs` (25 ms) |
| T13 | 7,211 | 48 | **32.0** | 0 | `run_command`: `sed -n '560,1000p' src/harness/tui.rs` (23 ms) |
| T14 | 9,661 | 49 | **31.7** | 0 | `run_command`: `sed -n '1000,1400p' src/harness/tui.rs` (25 ms) |
| T15 | **10,835** | 138 | **31.6** | 203 | `search_files` `'pub fn (exec_edit_file\|...)'` in `src` (49 matches; peak TTFT from T14 `sed`!) |
| T16 | 3,168 | 68 | **31.6** | 0 | `run_command`: `sed -n '820,900p' tools.rs && sed -n '1,120p' shadow.rs` (25 ms) |
| T17 | 4,963 | 94 | **31.7** | 180 | `run_command`: `sed -n '395,560p' src/harness/shadow.rs` (23 ms) |
| T18 | 4,271 | 1,267 | **31.5** | 4,244 | Architecture plan + `run_command`: `grep` `ShadowStore` & `worker.rs` signatures (25 ms) |
| T19 | 914 | **3,441** | **30.1** | **4,503** | Design details + `write_file src/harness/history.rs` (161 lines, 5,170 B) |
| T20 | **144** | 292 | **30.3** | 633 | `run_command`: `grep -n` `AgentApp` / `handle_slash_command` in `tui.rs` (25 ms) |
| T21 | 501 | 47 | **30.8** | 0 | `run_command`: `sed -n '350,500p' src/harness/tui.rs` (25 ms; 2nd `sed` pass on `tui.rs`) |
| T22 | 3,675 | 48 | **30.9** | 0 | `run_command`: `sed -n '900,1000p' src/harness/tui.rs` (24 ms) |
| T23 | 3,048 | 72 | **30.5** | 0 | `run_command`: `sed -n '1000,1140p' tui.rs && sed -n '1300,1330p' tui.rs` (26 ms) |
| T24 | 4,719 | 83 | **30.5** | 103 | `run_command`: `sed -n '1141,1300p' src/harness/tui.rs` (25 ms) |
| T25 | 4,931 | 115 | **30.3** | 63 | `run_command`: `sed -n '1,30p' tui.rs` + `grep` imports/`rel_to_workdir` (26 ms) |
| T26 | 1,576 | 472 | **30.1** | 0 | `run_command`: `python3` add `History` import, `history` field & init (invented `self_workdir`) |
| T27 | 168 | 435 | **30.1** | 986 | `run_command`: `python3` fix `self_workdir` → `policy.workdir().to_path_buf()` |
| T28 | 170 | 459 | **30.1** | 775 | `run_command`: `python3` hoist `history_shadow`/`history_workdir` before struct move |
| T29 | 169 | 1,081 | **30.0** | 268 | `run_command`: `python3` hook snapshot capture into `EditFile`/`WriteFile` |
| T30 | 167 | 656 | **30.0** | 1,132 | `run_command`: `python3` hook `/clear` + inspect exact `/strict` line in `/help` |
| T31 | 230 | 193 | **30.2** | 0 | `run_command`: `python3` add `/diff` and `/undo` lines to `/help` |
| T32 | 169 | 354 | **30.1** | 67 | `run_command`: `python3` add `/diff` and `/undo` handlers to `tui.rs` |
| T33 | 170 | 176 | **30.2** | 121 | `run_command`: `python3` add `pub mod history;` to `harness.rs` + `cargo test` (not in PATH) |
| T34 | 215 | 61 | **30.5** | 0 | `run_command`: PATH discovery #1 (`ls ~/.cargo/bin; which rustc`) (25 ms) |
| T35 | 284 | 116 | **30.2** | 0 | `run_command`: PATH discovery #2 (`find / -maxdepth 4 -name cargo`) (437 ms) |
| T36 | 241 | 120 | **30.3** | 177 | `run_command`: PATH discovery #3 (`find / -maxdepth 6 -name "cargo*"`, 2,446 ms) |
| T37 | 457 | 125 | **30.3** | 237 | `run_command`: PATH discovery #4 (`echo $PATH; command -v cargo rustc`) — assumes no Rust! |
| T38 | 741 | 240 | **30.1** | 643 | `run_command`: `sed -n '150,200p' harness.rs` + `grep mod tests` + `tail -5` (26 ms) |
| T39 | 1,168 | 60 | **30.4** | 0 | `run_command`: `sed -n '190,210p' && sed -n '420,470p' src/harness.rs` (24 ms) |
| T40 | 2,771 | 2,600 | **29.9** | 3,034 | `run_command`: `python3` append 2 unit tests to `src/harness.rs` (25 ms) |
| T41 | 168 | 59 | **30.1** | 0 | `run_command`: `tail -5 src/harness.rs && grep -n history` (23 ms) |
| T42 | 890 | 148 | **30.0** | 337 | `run_command`: `command -v rustup cargo rustc` → discovers `/opt/homebrew/bin/rustup`! |
| T43 | 237 | 54 | **30.4** | 0 | `run_command`: `rustup toolchain list; rustup which cargo` → finds toolchain bin! |
| T44 | 321 | 200 | **29.9** | 417 | `run_command`: direct `.../bin/cargo test --offline` → `rustc -vV` not in PATH |
| T45 | 267 | 76 | **30.2** | 0 | `run_command`: `export PATH=...; cargo test --offline` → compile err (`history` field collision!) |
| T46 | 1,402 | 252 | **29.9** | 774 | `run_command`: `grep -n "history" src/harness/tui.rs` (25 ms) |
| T47 | 1,533 | 363 | **29.7** | 0 | `run_command`: `python3` rename `history` → `edit_history` + `cargo test` → **runtime panic** (LCS OOB `index 4, len 4` at `history.rs:40`) |
| T48 | 1,547 | 589 | **29.8** | 1,345 | `run_command`: `sed -n '30,50p' src/harness/history.rs` (25 ms) |
| T49 | 769 | 774 | **29.8** | 1,147 | `run_command`: `python3` pad `dp` to `(n+2) × (m+2)` + `cargo test` → **9/9 PASS** (1 `dead_code` warning on `len`) |
| T50 | 1,375 | 244 | **29.9** | 174 | `run_command`: `python3` remove `History::len` + `cargo test` → **9/9 PASS**, 0 test warnings |
| T51 | 880 | 130 | **30.0** | 179 | `run_command`: `cargo test --offline 2>&1 \| grep -E "warning\|error"` (confirms only `NREL` dep warning) |
| T52 | 282 | 550 | **30.2** | 145 | Final summary response |

---

## Code Review: Strengths, Bugs & Edge Cases

### Strengths
1. **Clean manager encapsulation (`History` struct, `history.rs:73-151`)**: Encapsulating `workdir`, `shadow`, and `stack` inside `History` keeps `tui.rs` minimal (`+28` lines vs Dense's `+49`) and lets unit tests exercise the real `History` API (`record`, `diff_latest`, `undo_latest`, `is_empty`) instead of manually popping a standalone `Vec`.
2. **Correct out-of-workdir `ShadowStore` guard (`history.rs:133, 142, 153-157`)**: Unlike Dense (which unconditionally passes `snap.rel_path` to `ShadowStore`), Sparse computes `rel_opt(&self.workdir, &snap.canonical_path)` via `abs.strip_prefix(workdir)` (`workdir` is canonicalized via `PermissionPolicy::workdir()`). Undoing an approved external-file edit cleanly skips `ShadowStore` instead of polluting `.shadow-ikv/manifest.tsv`.
3. **Strict failure exclusion (`tui.rs:986-991`, `1029-1033`)**: `previous` is read before execution and `edit_history.record(...)` runs strictly inside `Ok(...)`, so failed `edit_file` or `write_file` calls never push onto the stack.
4. **Zero new external dependencies** and **all 9 offline unit tests pass**.

### Bugs & Edge Cases Found
1. **CRITICAL BUG — Broken LCS traceback off-by-one in `render_diff` (`history.rs:36-61`)**:
   - The DP table is populated **1-indexed**: `for i in (1..=n).rev()` / `for j in (1..=m).rev()`, setting `dp[i][j]` to the LCS of `old_lines[(i-1)..]` and `new_lines[(j-1)..]`. Consequently, `dp[0][*]` and `dp[*][0]` are **never populated (always 0)**, and the LCS of `old_lines[a..]` and `new_lines[b..]` lives at **`dp[a + 1][b + 1]`**.
   - However, the traceback loop (`while i < n && j < m`) uses **0-indexed `i, j`** and branches on `dp[i + 1][j] >= dp[i][j + 1]` instead of `dp[i + 2][j + 1] >= dp[i + 1][j + 2]`. This compares shifted subproblems — and when `i == 0` or `j == 0`, reads unpopulated zero rows/columns!
   - **Concrete reproductions** (verified against the exact Rust logic):
     - **Even on Sparse's own unit test** (`"line1\nline2\nline3\n"` → `"line1\nline2 changed\nline3\n"`), `render_diff` emits:
       ```text
            1 | line1
       -    2 | line2
       -    3 | line3
       +    2 | line2 changed
       +    3 | line3
       ```
       falsely marking unchanged `line3` as removed and re-added!
     - **Prepending 1 line** (`"a\nb\nc\n"` → `"NEW\na\nb\nc\n"`) falsely emits `- 1 | a`, `+ 1 | NEW`, `+ 2 | a` instead of just `+ 1 | NEW`.
     - **Multi-hunk edit** (`"a\nb\nc\nd\ne\n"` → `"a\nB\nc\nD\ne\n"`) falsely deletes and re-adds both unchanged `c` and unchanged `e`!
   - The model originally hit an index-out-of-bounds panic (`index 4, len 4` at `history.rs:40`) at T47 because of this same 1-indexed DP loop, and "fixed" it at T49 by padding `dp` from `(n+1)×(m+1)` to `(n+2)×(m+2)` without fixing the traceback indices.
2. **Unbounded $O(n \cdot m)$ memory & full-file dump in `render_diff` (`history.rs:36, 51-69`)**:
   - Despite planning a 4M-cell cap and 3-line context window in T19 thinking, neither was implemented. Calling `/diff` after a 1-line edit to `tui.rs` (2,159 lines) allocates `2161 × 2161 × 8 B ≈ 37.4 MiB` across 2,161 `Vec` heap allocations on the UI thread and prints all ~2,159 lines to the TUI transcript.
3. **REQUIREMENT GAP — Non-atomic restore on `/undo` (`history.rs:130`)**:
   - Requirement (3) explicitly asks to *"restore previous contents **atomically**"*. `undo_latest` uses plain `std::fs::write(&snap.canonical_path, prev.as_bytes())`, which truncates and writes in place rather than writing a sibling temporary file + atomic `std::fs::rename`.
4. **Snapshot loss & swallowed errors on `/undo` (`history.rs:124-149`)**:
   - If `std::fs::write` fails at `history.rs:130`, `snap` has already been popped and is **permanently lost** (not re-pushed).
   - In the `None` branch (`history.rs:141`), `let _ = std::fs::remove_file(&snap.canonical_path);` **silently ignores I/O errors** (e.g., permission denied or path replaced by a directory), still calls `ShadowStore::mark_deleted`, and still reports `"Undid ... (removed newly created file)."` to the user.
5. **Non-test `dead_code` compiler warning (`history.rs:88`)**:
   - `pub fn is_empty(&self) -> bool` is only used in `#[cfg(test)]` unit tests, producing `warning: method is_empty is never used` under `cargo check --offline` (missed because the model only checked `cargo test --offline`).
6. **Non-UTF-8 file conflation (`tui.rs:986, 1029`) & redundant `rel_to_workdir` calls**:
   - Same as Dense: `std::fs::read_to_string(&canon).ok()` treats an existing binary/non-UTF-8 file as `None` (causing `/undo` to delete it), and `self.policy.rel_to_workdir(&canon)` is called twice back-to-back in both `EditFile` and `WriteFile`. Also `EditSnapshot::new_contents: new_contents` at `history.rs:105` has minor redundant field init syntax, and `0`-byte new files emit an empty diff string with no `(new file)` or `(no changes)` marker.
7. **Weak diff test assertions & missing coverage (`harness.rs:658-723`)**:
   - `test_diff_formatting_modified_and_new_file` only asserts `d.contains("-")`, `d.contains("+")`, `d.contains("line2")`, which passed despite `render_diff` corrupting `line3`. Neither `ShadowStore` manifest/entry state post-undo nor `History::clear()` is verified.

---

## Behavioral & Transcript Observations

1. **Multi-`.ikv` cross-file attribution blur under `K3V2·P128·TopK=64` (T09) triggered a massive raw `sed` cascade**:
   - After stitching the exact same 5 `.ikv` cartridges as Dense (`harness.rs`, `tools.rs`, `tui.rs`, and `shadow.rs` twice = 62,417 tok), the model ran `search_files` at T08 and then suffered severe file-identity confusion in T09 thinking (2,094 chars): it thought the first `read_file src/harness.rs` had returned `shadow.rs` content (*"maybe read_file for harness.rs returned shadow.rs due to caching? Whatever — I'll just carefully read the actual files again"*).
   - Losing trust in `.ikv`-stitched reads, it proceeded to **re-read 2,629 lines of workspace source via 15 `run_command sed -n` calls** across two waves (T10–T17 and T21–T25, including reading `tui.rs` lines 20–1400 in wave 1 and re-reading 680 overlapping lines of `tui.rs` in wave 2!).
   - That single failure mode accounted for **~72.3 s (76.7%) of total TTFT** (peaking at **10,835 ms** at T15) and inflated the session from ~23 turns to 52 turns!
2. **Duplicate `.ikv` stitch of `shadow.rs` (T07)**:
   - Identical quirk to Dense T04: immediately after stitching `shadow.rs` at T06, Sparse stitched `shadow.rs` a second time at T07 (7,246 tok). Unlike Dense (+89.3 ms slower), Sparse stitched the duplicate in **106.9 ms** (-1.7 ms vs T06).
3. **Seatbelt sandbox eliminated 100% of modal friction — and enabled cheap exploratory shells**:
   - All **43 `run_command`** invocations ran inside macOS Seatbelt with **`[AUTO-ALLOW]`** (**0 user prompts**). Zero approval pauses occurred, and Seatbelt cleanly permitted reading `/opt/homebrew/bin/rustup` and `~/.rustup/toolchains/...` while jailing writes to `workdir`.
   - Like Dense, Sparse made **0 `edit_file` calls**, relying on 1 `write_file` (`history.rs`) and **12 `python3` heredoc scripts** (bypassing live `.shadow-ikv` invalidation on `tui.rs` and `harness.rs`).
4. **Longer `cargo` PATH hunt (6 commands across T34–T37 & T42–T44) with a temporary false surrender**:
   - At T37, after 4 unsuccessful searches (`~/.cargo/bin`, `find /`), the model concluded *"The environment doesn't have Rust toolchain. I can't run cargo test"* and wrote tests blind (T38–T41) before checking `command -v rustup` at T42 — where it promptly discovered `/opt/homebrew/bin/rustup` and `rustup which cargo`!
5. **Minor self-report inaccuracies in final summary (T52)**:
   - Wrote `"All 9 tests pass cleanly (8 pre-existing + 2 new, minus the new ones — see below)"` (garbled arithmetic; actual is 7 pre-existing + 2 new = 9) and `"edit_history: History (renamed from the pre-existing history input-line field)"` (inaccurate; the pre-existing `history: Vec<String>` field was untouched — Sparse renamed its own colliding field from `history` to `edit_history`).
