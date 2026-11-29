# Edit History & Undo A/B Benchmark — Dense 128K Audit Report

Audit and archive of Inkling 2 Mini (`Inkling-2-Mini-Q4_K_M`) running under the **Dense FP16 128K** KV backend on the multi-file Rust TUI harness task (`edit_file`/`write_file` snapshot undo stack + `/diff` + `/undo` + `/help` + CPU-only unit tests), prepared for head-to-head A/B comparison against the **Kv256k-Sparse** run.

---

## Run Metadata

| Field | Value |
|---|---|
| **Benchmark ID** | `undo_ab_dense` |
| **Seeded Baseline Commit** | `inkling-ikv@9428f91` |
| **Model** | `Inkling-2-Mini-Q4_K_M` (`effort = 0.1`) |
| **KV Backend** | `DENSE 128.0K` (`ctx = 128000`) |
| **Source Workspace** | `/Users/eris/Documents/Programming/temp/dense` |
| **Completed Session Transcript** | `session_1795772741.md` (verbatim copy in [`transcript.md`](./transcript.md), 41,005 B / 787 lines) |
| **Run Window (UTC)** | `2026-11-27T09:45:41Z` – `2026-11-27T09:51:22Z` (**341 s / 5m 41s** wall clock, incl. 15 interactive `[ALLOW-ONCE]` approvals) |
| **Estimated Pure Compute Time** | **292.6 s** (`13.97 s` TTFT + `272.87 s` decode + `0.98 s` `.ikv` stitch + `4.75 s` shell cmds; ~48 s interactive prompt latency) |
| **External Crates Added** | **0** (`Cargo.toml` and `Cargo.lock` byte-for-byte identical to `9428f91`) |
| **Offline Unit Tests** | **9 passed, 0 failed, 0 ignored** (`cargo test --offline`, 0.00 s test runtime) |
| **Compiler Warnings (`inkling-ikv`)** | **0 warnings** (verified on both clean `cargo test --offline` and `cargo check --offline`) |
| **Compiler Warnings (external dep)** | 1 pre-existing warning in `../inkling-engine/src/offload.rs:21:69` (`unused import: NREL`) |

### Earlier Aborted Dense Attempts (Context Capacity Context)

Three earlier Dense transcripts exist in `.shadow-ikv/transcripts/` prior to the completed 128K run, illustrating why 32K and 64K dense windows were insufficient for a 4-file Rust coding task:

| Transcript | KV Backend | Window (UTC) | Bytes | Outcome |
|---|---|---|---:|---|
| `session_1795771606.md` | `DENSE 32.8K` (`32768`) | `09:26:46Z–09:30:52Z` | 5,609 | Attempt 1a aborted on truncated paste; Attempt 1b hit **`context window full (40932 / 32768 tok)`** while reading `tui.rs` after stitching `tools.rs`. |
| `session_1795771866.md` | `DENSE 65.5K` (`65536`) | `09:31:06Z–09:31:44Z` | 5,710 | Stitched `tools.rs` (13.2K) + `tui.rs` (25.9K) + `shadow.rs` (7.2K), then re-read `tui.rs` raw after a confused `grep`/`search_files` loop → hit **`context window full (65551 / 65536 tok)`**. |
| `session_1795771958.md` | `DENSE 65.5K` (`65536`) | `09:32:38Z` | 442 | Opened and immediately exited without a prompt before switching to `DENSE 128.0K`. |
| **`session_1795772741.md`** | **`DENSE 128.0K` (`128000`)** | **`09:45:41Z–09:51:22Z`** | **41,005** | **Completed run (archived here as [`transcript.md`](./transcript.md)).** |

---

## Diff Summary vs. Seeded `9428f91` Baseline

Full unified patch archived in [`dense.patch`](./dense.patch) (dry-run verified cleanly with `patch --dry-run -p1` against `9428f91`). Only 3 source files were added or modified; `Cargo.toml`, `Cargo.lock`, `README.md`, and all other `src/` files are untouched.

| File | Status | Delta | Purpose |
|---|---|---:|---|
| `src/harness/history.rs` | **Created** | `+103` | `EditSnapshot`, `capture_previous`, `compute_diff`, and `apply_undo` |
| `src/harness/tui.rs` | **Modified** | `+49 / -0` | `undo_stack: Vec<EditSnapshot>` on `AgentApp`, snapshot push on `EditFile`/`WriteFile`, `/diff`, `/undo`, `/clear`, `/help` |
| `src/harness.rs` | **Modified** | `+82 / -0` | `pub mod history;` registration + 2 CPU-only unit tests |
| **Total** | **3 files** | **`+234 / -0`** | Zero external crates added |

---

## Prompt Requirements Rubric (6 / 6 Pass)

| # | Requirement | Grade | Evidence & Assessment |
|---|---|---|---|
| **0** | Zero new external crates | **PASS** | `Cargo.toml` and `Cargo.lock` are byte-for-byte identical to `9428f91`. |
| **1** | Record snapshot before every successful `edit_file` & `write_file` (canonical path, relative path, tool name, `Option<String>` previous where `None` = non-existent, new contents) in LIFO `undo_stack` on `AgentApp` (cleared on `/clear`) | **PASS (Strong)** | `EditSnapshot` (`history.rs:8-14`) stores all 5 required fields. `AgentApp` adds `undo_stack: Vec<EditSnapshot>` (`tui.rs:386,443`) cleared on `/clear` (`tui.rs:1357`). In `execute_approved_tool` (`tui.rs:984-995`, `1033-1043`), `prev_contents` is captured before execution and pushed **only inside `Ok(...)`**, so failed edits/writes are never recorded. Works in both TUI and `--plain` loops. See minor edge cases below (`capture_previous` non-UTF-8 conflation). |
| **2** | `/diff` slash command showing clean readable `-`/`+` diff with line numbers or context for most recent edit/write, plus friendly empty message | **PASS (Adequate)** | `tui.rs:1331-1341` peeks `undo_stack.last()`, emits `"no edits recorded yet — nothing to diff"` when empty, otherwise renders `compute_diff` (`history.rs:22-56`) with `--- a/<rel>`, `+++ b/<rel>`, `(new file)` marker, and `-{:>5} \|` / `+{:>5} \|` numbered lines. **Limitation**: uses single-hunk common prefix/suffix trimming rather than LCS/Myers, so multi-hunk edits (`replace_all` or edits at both ends of a file) dump the entire unchanged middle span. |
| **3** | `/undo` slash command popping most recent entry, restoring atomically (or removing newly created file if `None`), notifying `ShadowStore`, and reporting what was undone | **PASS (Strong)** | `tui.rs:1342-1354` pops `undo_stack`, prints `"nothing to undo"` when empty, calls `history::apply_undo`, reports restored byte count or new-file removal, and **defensively re-pushes `snap` on `Err`**. `apply_undo` (`history.rs:60-103`) performs atomic sibling tmp-file write + `std::fs::rename` (cleaning up tmp on error) and calls `ShadowStore::mark_modified_and_prioritize`, or `remove_file` + `ShadowStore::mark_deleted` when `previous` is `None`. See subtle out-of-workdir shadow bug below. |
| **4** | Document `/diff` and `/undo` in `/help` | **PASS (Full)** | `tui.rs:1184-1185` adds cleanly formatted `/diff` and `/undo` entries to the `/help` table. (Minor polish: `/clear` help description still says `reset conversation context & transcript` without mentioning undo stack.) |
| **5** | CPU-only unit tests in `src/harness.rs` covering LIFO undo of `edit_file` & `write_file` (new file) + empty-stack behavior, and diff formatting for modified & newly created files | **PASS (Adequate)** | `src/harness.rs:616-694` adds `test_undo_lifo_edit_and_write_new_file_and_empty_stack` and `test_diff_formatting_modified_and_new_file`. Both are 100% CPU-only (`TestDir` + `ShadowStore::open`) and verify every required case. **Limitation**: shallow coverage — constructs `EditSnapshot` + local `Vec` manually rather than exercising `capture_previous`, asserting post-undo `ShadowStore` manifest/entry state, or testing `exec_edit_file`/`exec_write_file` integration. |
| **6** | `cargo test --offline` passes cleanly with zero warnings | **PASS (Full)** | Verified via both in-place `cargo test --offline` and clean-build `cargo test --offline --target-dir /tmp/dense_audit_target` plus `cargo check --offline`: **9/9 tests pass, 0 warnings in `inkling-ikv`** (only 1 pre-existing warning in external dep `../inkling-engine/src/offload.rs:21:69`). |

---

## Test & Compiler Verification Output

Executed offline with `RUSTC=/opt/homebrew/opt/rustup/bin/rustc /opt/homebrew/opt/rustup/bin/cargo test --manifest-path /Users/eris/Documents/Programming/temp/dense/Cargo.toml --offline` (and confirmed identically from a clean build in `/tmp/dense_audit_target` plus `cargo check --offline`):

- **Pass / Fail**: `9 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out` (`0.00s`).
  - Pre-existing (7): `test_dual_token_telemetry_accounting_math`, `test_native_inkling_tool_declare_and_parsing`, `test_tool_call_json_extraction_and_edit_file_exact_replacement`, `test_permission_policy_in_workdir_traversal_symlinks_protected_and_strict`, `test_shadow_store_scan_manifest_staleness_and_priority_requeue`, `verify_word_boundary_grader_precision`, `verify_all_suite_a_anchors_exist_and_are_far_from_eof`.
  - Newly added (2): `test_undo_lifo_edit_and_write_new_file_and_empty_stack`, `test_diff_formatting_modified_and_new_file`.
- **Warnings**:
  - `inkling-ikv` crate: **0 warnings**.
  - `inkling` external path dependency (`../inkling-engine`): 1 pre-existing warning:
    ```text
    warning: unused import: `NREL`
      --> /Users/eris/Documents/Programming/temp/inkling-engine/src/offload.rs:21:69
    ```

---

## Telemetry & Performance Metrics (`session_1795772741.md`)

### Aggregate Metrics

| Metric | Value |
|---|---:|
| **Model turns** | **23** (22 tool turns + 1 final response) |
| **Total generated tokens** | **9,710 tok** (mean 422.2 tok/turn; peak 2,702 tok at T06) |
| **Thinking blocks** | **12 blocks** (8,061 chars total; peak 4,301 chars at T06) |
| **TTFT — Sum** | **13,975 ms** (`13.97 s`) |
| **TTFT — Min / Median / Mean / Max** | **127 ms** / **422 ms** / **607.6 ms** / **2,129 ms** |
| **Decode tok/s — Start → End** | **59.3 tok/s** (T01) → **33.3 tok/s** (T23) (**-43.8%**) |
| **Decode tok/s — Token-weighted Avg** | **35.58 tok/s** |
| **Est. GPU Decode Time** | **272.87 s** |
| **`.ikv` Cache HITs** | **5 hits** (4 unique files + 1 duplicate `shadow.rs` read) |
| **`.ikv` Stitched Tokens / Data / Time** | **62,417 tok** / **470.7 MiB** / **978.3 ms** (~63.8K tok/s effective) |
| **Raw `read_file` Calls** | **1** (`tui.rs` lines 970..=1080, 111 lines / 6.2 KiB → caused 2,129 ms max TTFT at T12) |
| **Tool Calls Total** | **24** (`run_command`: 15, `read_file`: 6, `list_files`: 1, `search_files`: 1, `write_file`: 1, `edit_file`: **0**) |
| **Shell Execution Time (15 cmds)** | **4,745 ms** (`4.75 s`) |
| **Wall Clock Time** | **341 s** (`5m 41s`, incl. 15 interactive user modal approvals) |

### `.ikv` Stitch Breakdown

| Turn | File | Tokens | Disk Read | Stitch Latency | Notes |
|---:|---|---:|---:|---:|---|
| T02 | `src/harness.rs` | 8,748 | 74.4 MiB | 104.2 ms | First read |
| T02 | `src/harness/tools.rs` | 13,237 | 98.0 MiB | 135.7 ms | First read |
| T03 | `src/harness/tui.rs` | 25,940 | 165.1 MiB | 243.7 ms | First read |
| T03 | `src/harness/shadow.rs` | 7,246 | 66.6 MiB | 202.7 ms | First read |
| T04 | `src/harness/shadow.rs` | 7,246 | 66.6 MiB | 292.0 ms | **Duplicate re-read** (+89.3 ms slower at deeper ctx) |
| **Total** | **5 hits (4 unique)** | **62,417** | **470.7 MiB** | **978.3 ms** | |

### Turn-by-Turn Decode Throughput & Context Depth Progression

The signature **Dense FP16** behavior is clearly visible: every stitched `.ikv` cartridge expands the full KV cache scanned by the 8 global attention layers, dropping decode throughput monotonically from **59.3 tok/s** down to **33.3 tok/s** (-43.8%):

| Turn | TTFT (ms) | Gen (tok) | Decode (tok/s) | Think (ch) | Action / Event |
|---:|---:|---:|---:|---:|---|
| T01 | 856 | 41 | **59.3** | 29 | `list_files .` (15 entries) |
| T02 | 152 | 73 | **58.5** | 0 | `read_file` `harness.rs` + `tools.rs` → **+21,985 tok `.ikv`** |
| T03 | 393 | 75 | **49.5** | 0 | `read_file` `tui.rs` + `shadow.rs` → **+33,186 tok `.ikv`** (~56K ctx) |
| T04 | 659 | 190 | **40.0** | 592 | Duplicate `read_file shadow.rs` → **+7,246 tok `.ikv`** (~63K ctx) |
| T05 | 435 | 159 | **38.4** | 444 | `search_files` `'pub fn'` in `shadow.rs` (24 matches) |
| T06 | 810 | 2,702 | **36.5** | 4,301 | Architecture design + `write_file src/harness/history.rs` (103 lines) |
| T07 | 127 | 266 | **35.7** | 664 | `run_command`: `grep -n "pub mod" src/harness.rs src/main.rs` |
| T08 | 453 | 141 | **33.8** | 0 | `run_command`: `python3` add `pub mod history;` to `src/harness.rs` |
| T09 | 414 | 383 | **35.7** | 0 | `run_command`: `python3` add `undo_stack` field/init to `tui.rs` |
| T10 | 372 | 96 | **35.7** | 152 | `run_command`: `grep -n "EditFile\|WriteFile" src/harness/tui.rs` |
| T11 | 366 | 55 | **35.4** | 0 | Raw `read_file src/harness/tui.rs` (lines 970..=1080, 6.2 KiB) |
| T12 | **2,129** | 943 | **35.2** | 0 | `run_command`: `python3` hook snapshot capture in `EditFile`/`WriteFile` |
| T13 | 382 | 990 | **34.7** | 440 | `run_command`: `python3` add `/diff`, `/undo`, `/clear`, `/help` to `tui.rs` |
| T14 | 372 | 1,736 | **34.8** | 773 | `run_command`: `python3` insert 2 unit tests into `src/harness.rs` |
| T15 | 415 | 276 | **34.6** | 288 | `run_command`: fix `!d2.contains("-")` → `!starts_with('-')` + `cargo test` (cargo not in PATH) |
| T16 | 176 | 89 | **34.2** | 0 | `run_command`: PATH discovery #1 (`ls ~/.cargo/bin; find / -maxdepth 4`) |
| T17 | 366 | 93 | **34.4** | 0 | `run_command`: PATH discovery #2 (`find / -maxdepth 6`, 2,412 ms) |
| T18 | 422 | 102 | **34.5** | 92 | `run_command`: PATH discovery #3 (`ls ~/.rustup/toolchains/*/bin`) |
| T19 | 546 | 77 | **34.3** | 0 | `run_command`: `cargo test --offline` → compile error (moved `snap_edit`/`snap_write`) |
| T20 | 1,034 | 207 | **34.2** | 0 | `run_command`: fix `.clone()` + `cargo test --offline` → diff test failure (`---` header) |
| T21 | 1,301 | 329 | **34.0** | 166 | `run_command`: fix header check with invalid Rust char literal `'- '` → compile error |
| T22 | 985 | 327 | **33.8** | 0 | `run_command`: simplify to `l.starts_with('-') && ...is_ascii_digit()` + `cargo test` → **9/9 PASS** |
| T23 | 810 | 360 | **33.3** | 120 | Final concise summary response |

---

## Code Review: Strengths, Bugs & Edge Cases

### Strengths
1. **Clean testability decomposition (`src/harness/history.rs`)**: Recognizing that `AgentApp::new` requires a live GPU `WorkerHandle`, the model cleanly factored `EditSnapshot`, `capture_previous`, `compute_diff`, and `apply_undo` into a standalone `history` module used by both `tui.rs` and CPU-only unit tests in `harness.rs`.
2. **Atomic undo restoration**: `apply_undo` writes to a sibling temporary file (`.{fname}.undo.tmp.{pid}`) and performs atomic `std::fs::rename`, cleaning up the temp file on failure — matching `tools.rs::write_atomic`.
3. **Defensive error recovery in `/undo`**: If `apply_undo` returns `Err(e)`, `tui.rs:1347` pushes `snap` back onto `self.undo_stack` so history is preserved instead of silently lost.
4. **Strict failure exclusion**: Snapshots are pushed exclusively in the `Ok(...)` arms of `exec_edit_file` and `exec_write_file`, so failed tool calls never pollute `undo_stack`.
5. **Clean compilation**: Zero warnings in `inkling-ikv` across both `cargo test --offline` and `cargo check --offline`, with zero new crates.

### Bugs & Edge Cases Found
1. **Out-of-workdir `ShadowStore` leak on `/undo` (subtle bug, `history.rs:79-81`, `94-96` & `tui.rs:987,1036`)**:
   - When an edit/write targets a file outside `workdir` (approved via permission modal), `tui.rs` falls back `rel` to the raw `path` string (e.g., `../outside.txt`). While `tui.rs:996,1044` properly guards `ShadowStore` updates with `if let Some(rel) = self.policy.rel_to_workdir(&canon)`, `apply_undo` unconditionally calls `st.mark_modified_and_prioritize(&snap.rel_path)` / `st.mark_deleted(&snap.rel_path)`. Because `ShadowStore::mark_modified_and_prioritize` runs `self.workdir_canon.join(rel_path)`, undoing an approved external edit can index an outside-workdir file into `.shadow-ikv/manifest.tsv`.
2. **Prefix/suffix-only diff algorithm (`history.rs:22-56`)**:
   - `compute_diff` trims only the common prefix and suffix lines. While clean for single-hunk edits and new files, any multi-hunk edit (e.g., `edit_file` with `replace_all: true` or `write_file` changing lines near both ends of a file) displays every unchanged intervening line as removed (`-`) and re-added (`+`). Also prints `(no changes)` if only a trailing newline changed (due to `.lines()`), and prints both `(new file)` and `(no changes)` for a 0-byte new file.
3. **`capture_previous` conflates missing file with unreadable / non-UTF-8 file (`history.rs:17-19`)**:
   - `std::fs::read_to_string(abs_path).ok()` returns `None` both when a file does not exist and when an existing file contains invalid UTF-8 or hits a read error. If `write_file` overwrites a pre-existing binary/non-UTF-8 file, `/undo` will treat `previous: None` as newly created and delete the original file.
4. **Missing parent directory creation on restore (`history.rs:66-78`)**:
   - If a file's parent directory is removed externally between edit and `/undo`, `apply_undo` fails cleanly (and re-pushes `snap`) rather than recreating parent dirs.
5. **Redundant disk read & path lookup in `tui.rs`**:
   - `self.policy.rel_to_workdir(&canon)` is called twice back-to-back in both `EditFile` (`tui.rs:987,996`) and `WriteFile` (`tui.rs:1036,1044`). `EditFile` re-reads the updated file from disk with `.unwrap_or_default()`.
6. **Shallow unit tests (`src/harness.rs:616-694`)**:
   - `test_undo_lifo_edit_and_write_new_file_and_empty_stack` manually instantiates `EditSnapshot`s and tests `Vec::pop()` twice (lines 651-656 are redundant `Vec::pop()` assertions), never calls `capture_previous`, never checks that `ShadowStore` actually recorded `ShadowState::Stale` / entry deletion after `apply_undo`, and does not test `AgentApp` `/clear` or failed-edit exclusion.

### Behavioral Observations (for A/B Comparison vs. Sparse 256K)
1. **Zero `edit_file` usage — heavy reliance on `run_command` + `python3` heredocs**: Despite `edit_file` being auto-allowed with zero user prompts, the model used `write_file` once (`history.rs`) and executed **9 `python3` patching scripts + 2 `grep`s via `run_command`** (forcing 15 manual `[ALLOW-ONCE]` user approvals and bypassing live `.shadow-ikv` invalidation hooks on `harness.rs` and `tui.rs`).
2. **Duplicate `.ikv` stitch of `src/harness/shadow.rs` (T04)**: Thinking text intended to inspect `worker.rs` and `permissions.rs`, but the model re-read `shadow.rs` (already stitched in T03), burning an unnecessary 7,246 tokens of context and 292 ms, then ran `search_files 'pub fn'` on `shadow.rs` anyway at T05.
3. **4-turn `cargo` PATH search (T15–T18)**: Non-login `/bin/sh` lacked `cargo` in `PATH`; model spent 3 exploratory shell commands (`~2.9 s` shell time) locating `~/.rustup/toolchains/stable-aarch64-apple-darwin/bin`.
4. **4 iterative self-fixes on its own unit tests (T15, T20–T22)**: Caught and repaired a move-before-clone compile error (`snap_edit`), a `--- a/new.txt` false-positive on `starts_with('-')`, and a Python-style multi-char single-quoted literal `'- '` syntax error — recovering autonomously on every error.
