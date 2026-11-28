# `matrix_v2` Batch 1 (`M1`–`M4`) Code & Telemetry Audit

Audit of the four Batch 1 runs under [`benchmarks/matrix_v2/`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/):
- **`M1`** — [`M1_dense_128k_ikv_slice`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M1_dense_128k_ikv_slice/) (`--dense -c 128000 --no-shadow`)
- **`M2`** — [`M2_dense_128k_no_ikv`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M2_dense_128k_no_ikv/) (`--dense -c 128000 --no-ikv`)
- **`M3`** — [`M3_sparse_128k_kv4pool_ikv_slice`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M3_sparse_128k_kv4pool_ikv_slice/) (`--sparse -c 131072 --pool-bits 4 --no-shadow`)
- **`M4`** — [`M4_sparse_128k_kv4pool_no_ikv`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M4_sparse_128k_kv4pool_no_ikv/) (`--sparse -c 131072 --pool-bits 4 --no-ikv`)

All 4 runs used `Inkling-2-Mini-Q4_K_M`, `effort=0.1`, `temp=1`, `top_p=0.95`, `top_k=64`, baseline `k3v2`, and completed with `rc=0`.

---

## 1. Executive Telemetry & Verification Summary

| Metric | `M1` Dense + `.ikv` + slice | `M2` Dense `--no-ikv` | `M3` Sparse KV4 + `.ikv` + slice | `M4` Sparse KV4 `--no-ikv` |
|---|---:|---:|---:|---:|
| **KV Backend** | DENSE 128.0K | DENSE 128.0K | SPARSE 131.1K (KV4·P64·TopK=128) | SPARSE 131.1K (KV4·P64·TopK=128) |
| **Wall Time (s)** | 551.51 s | 402.25 s | **366.37 s** *(fastest)* | 467.66 s |
| **TTFT Sum / Med / Max** | **27.63 s** / 301 ms / 3.45 s | 39.73 s / 277 ms / 23.91 s | 28.65 s / 917 ms / 8.42 s | 112.19 s / 985 ms / 53.43 s |
| **Est. Decode Time (s)** | 520.64 s (94.4% wall) | 360.17 s (89.5% wall) | **335.36 s** (91.5% wall) | 352.97 s (75.5% wall) |
| **Decode Speed (start → end / weighted)** | 60.4 → 29.9 / 31.80 tok/s | 62.2 → 37.6 / **39.44 tok/s** | 45.6 → 30.9 / 31.13 tok/s | 45.5 → 30.7 / 31.23 tok/s |
| **Turns / Gen Tokens** | 42 / 16,558 tok | **14** / 14,206 tok | 22 / **10,441 tok** | 17 / 11,024 tok |
| **Thinking Blocks / Chars** | 25 / 23,965 | 11 / 14,363 | 14 / 12,845 | **9** / **12,694** |
| **`.ikv` Hits (Slices) / Tok / Stitch Time** | 10 (5 slices) / 87,574 tok / 1.516 s | 0 / 0 / 0.0 s | 4 (1 slice) / 46,703 tok / 0.578 s | 0 / 0 / 0.0 s |
| **First Edit Turn (Exploration Cost)** | T22 (7,827 tok, ~255.6 s) | **T04** (188 tok, ~15.3 s) | T12 (2,803 tok, ~106.2 s) | T09 (3,558 tok, ~220.5 s) |
| **Compile-Error Fix Cycles** | 0 (passed 1st try) | 1 (T12 → T13) | 1 (T20 → T21) | 0 (1 dead-code cleanup T15) |
| **Shell Time / Nonzero Exits** | 1.84 s / 2 *(BSD `sed -i`)* | 1.56 s / 0* | 1.71 s / 0* | 1.48 s / 0 |
| **Changed Files / Patch Size** | 3 files / 17.8 KB | 3 files *(+`history.rs`)* / 18.9 KB | 2 files / 14.8 KB | 2 files / 15.1 KB |
| **`cargo test --offline` (New Tests)** | **10/10 (+3)**, 0 warn | 9/9 (+2), 0 warn | 9/9 (+2), 0 warn | 8/8 (+1 combined), 0 warn |
| **`cargo check --offline` Warnings (`inkling-ikv`)** | 1 (`dead_code`: `is_empty`, `len`) | 1 (`dead_code`: `len`, `is_empty`) | **0** | **0** |
| **`meta.json` Flags vs Ground Truth** | all true *(accurate)* | `shadow_notify=false` **(FALSE NEG)** | `atomic_undo=false` **(TRUE POS)** | all true *(accurate)* |
| **Strict 6-Point Rubric Score** | **5.5 / 6** *(Req 6 partial; diff bug)* | **5.5 / 6** *(Req 6 partial; LCS cap)* | **5.0 / 6** *(Req 3 FAIL: non-atomic)* | **6.0 / 6** *(passes all 6 cleanly)* |

*\*Note on `shell_nonzero`: `M2` (T12) and `M3` (T20) each had 1 `cargo test` compilation failure, but piped `cargo test --offline 2>&1 | tail -40` without `pipefail`, so the shell returned exit `0`.*

---

## 2. Strict 6-Point Prompt Requirements Rubric Audit

### Rubric Matrix

| Req | Prompt Requirement | `M1` | `M2` | `M3` | `M4` |
|---|---|---|---|---|---|
| **0** | Zero new external crates (`Cargo.toml` & `Cargo.lock` identical) | **PASS** | **PASS** | **PASS** | **PASS** |
| **1** | Snapshot before every successful `edit_file`/`write_file` (5 fields, `Option<String>` prev) in LIFO stack on `AgentApp`, cleared on `/clear` | **PASS** | **PASS** | **PASS** | **PASS** |
| **2** | `/diff` readable `-`/`+` diff with line numbers/context for most recent edit/write, friendly empty message | **PASS\*** *(uncapped suffix context bug)* | **PASS\*** *(true LCS; falls back on >1,732-line files like `tui.rs`)* | **PASS** *(prefix/suffix; dead `if` branch)* | **PASS** *(prefix/suffix + 200-line cap)* |
| **3** | `/undo` LIFO pop, **atomic** restore (or remove new file), notify `ShadowStore`, report undone, error recovery | **PASS** *(best: reuses `write_atomic` + **only run with error rollback**)* | **PASS** *(atomic + shadow via `mark_modified_and_prioritize`; no rollback)* | **FAIL** *(bare `std::fs::write` — non-atomic!; no rollback)* | **PASS** *(atomic + cleanest external-file shadow guard; no rollback)* |
| **4** | Document `/diff` and `/undo` in `/help` | **PASS** | **PASS** | **PASS** | **PASS** |
| **5** | CPU-only unit tests in `src/harness.rs` (LIFO `edit_file` + new `write_file`, empty stack, diff modified + new) | **PASS** *(best: 3 tests, incl. dedicated `ShadowStore` test)* | **PASS** *(strong: 2 tests, tests `ShadowStore` + line numbers)* | **PASS** *(2 tests; uses `exec_*`, no `ShadowStore` asserts)* | **PASS** *(minimal: 1 combined test, no `ShadowStore` asserts)* |
| **6** | `cargo test --offline` & `cargo check --offline` clean (zero warnings in `inkling-ikv`) | **PARTIAL** *(0 test warn, **1 `check` `dead_code` warn**)* | **PARTIAL** *(0 test warn, **1 `check` `dead_code` warn**)* | **PASS** *(0 `check`, 0 `test` warn)* | **PASS** *(0 `check`, 0 `test` warn)* |

*(All 4 runs have 1 pre-existing warning in external dependency `inkling/src/offload.rs:21` unused `NREL`, which all 4 agents properly ignored.)*

---

### Per-Run Code Audit Details

#### `M1_dense_128k_ikv_slice` — [`run.patch`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M1_dense_128k_ikv_slice/run.patch) · [`cargo_verify.txt`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M1_dense_128k_ikv_slice/cargo_verify.txt)
- **Architecture**: Exposes existing `tools::write_atomic` as `pub(crate)` ([`run.patch#L8-L9`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M1_dense_128k_ikv_slice/run.patch#L8-L9)) and defines `EditRecord`, `EditHistory`, `format_diff`, and `undo_record` in `src/harness/tui.rs`.
- **Strengths**:
  - **Best Req 3 (`/undo`) implementation in Batch 1**: Reuses `tools::write_atomic` (tmp + rename + tmp cleanup), handles `ErrorKind::NotFound` gracefully on new-file removal, explicitly calls `mark_modified_and_prioritize` vs `mark_deleted`, and is the **only run that preserves the popped snapshot on I/O failure** via `self.edit_history.push_back(rec)` ([`run.patch#L231-L236`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M1_dense_128k_ikv_slice/run.patch#L231-L236)).
  - **Deepest Req 5 unit tests (10/10, +3 new)**: Includes a dedicated `test_undo_record_marks_shadow_stale_and_removes_new_entry` verifying `ShadowStore` state transitions on both restore and deletion ([`run.patch#L356-L404`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M1_dense_128k_ikv_slice/run.patch#L356-L404)).
- **Bugs / Gaps**:
  - **`format_diff` uncapped trailing context bug** ([`run.patch#L101-L108`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M1_dense_128k_ikv_slice/run.patch#L101-L108)): Leading context is capped at 3 lines (`prefix.saturating_sub(3)`), but trailing context uses `.take(suffix)` instead of `.take(3)`. Editing line 5 of a 2,131-line file dumps 2,126 unchanged trailing lines into the TUI. Also, for non-empty unchanged files (`old == new`), leading context emits 3 lines, making `if out.is_empty()` (`"  (no changes)\n"`) unreachable.
  - **Req 6 `cargo check` warning**: `EditHistory::is_empty()` and `EditHistory::len()` ([`run.patch#L62-L68`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M1_dense_128k_ikv_slice/run.patch#L62-L68)) are only called inside `#[cfg(test)]`, so `cargo test` passed cleanly while `cargo check --offline` emitted 1 `dead_code` warning.
  - Minor: If a newly created file was externally deleted before `/undo` (`NotFound`), `mark_deleted` is skipped; external files (`rel_to_workdir == None`) pass a full path string into `ShadowStore`.

#### `M2_dense_128k_no_ikv` — [`run.patch`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M2_dense_128k_no_ikv/run.patch) · [`cargo_verify.txt`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M2_dense_128k_no_ikv/cargo_verify.txt)
- **Architecture**: Cleanest modularization — creates dedicated `src/harness/history.rs` (`pub mod history;`) containing `EditSnapshot`, `EditHistory`, `compute_diff`, `format_diff`, `atomic_write`, `restore_snapshot`, and `undo_latest`.
- **Strengths**:
  - **True LCS diff (`compute_diff`, [`run.patch#L74-L124`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M2_dense_128k_no_ikv/run.patch#L74-L124))**: Mathematically exact DP table and backtracking (handles multi-hunk edits without marking unchanged intervening lines as removed/added, emits exact 1-based old/new line numbers).
  - **Real `ShadowStore` notification — `meta.json` `has_shadow_notify: false` is a FALSE NEGATIVE**: `undo_latest` ([`run.patch#L205-L209`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M2_dense_128k_no_ikv/run.patch#L205-L209)) lives in `src/harness/history.rs` and calls `st.mark_modified_and_prioritize(&snap.rel_path)` for both restore and delete, relying on `ShadowStore::mark_modified_and_prioritize` internally delegating to `mark_deleted` when the file is gone on disk. M2 explicitly verified this in `test_edit_history_lifo_undo_and_empty_stack` ([`run.patch#L410`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M2_dense_128k_no_ikv/run.patch#L410): `assert!(store.entry("src/new.rs").is_none())` and [`#L415`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M2_dense_128k_no_ikv/run.patch#L415): `assert_eq!(store.entry("src/a.rs").unwrap().status, ShadowState::Stale)`), which passed!
  - Strong Req 5 tests (9/9, +2 new) verifying LIFO order, `ShadowStore` both paths, empty-stack error, and exact line-numbered diff output.
- **Bugs / Gaps**:
  - **Practical LCS cap pitfall** ([`run.patch#L77`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M2_dense_128k_no_ikv/run.patch#L77)): `compute_diff` checks `old.len() * new.len() > 3_000_000` *before* stripping common prefix/suffix lines. For `src/harness/tui.rs` (2,131 lines), `2131 × 2131 = 4,541,161 > 3,000,000`, so **any 1-line edit to `tui.rs` triggers the naive fallback** and prints all 2,131 old lines (`-`) plus all 2,131 new lines (`+`), overflowing the 4,000-line TUI scrollback buffer!
  - **Req 6 `cargo check` warning**: Same trap as M1 — `EditHistory::len()` and `is_empty()` ([`run.patch#L47-L53`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M2_dense_128k_no_ikv/run.patch#L47-L53)) are only called in `#[cfg(test)]`, causing 1 `dead_code` warning under `cargo check --offline`.
  - **No error rollback on `/undo`**: `history.pop()` runs before `restore_snapshot(&snap)?`, dropping the snapshot if restore fails. Also passes fallback `rel_path` to `ShadowStore` on `/undo` for out-of-workdir files (despite guarding recording on T10). Minor harmless tautology in test at [`run.patch#L438`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M2_dense_128k_no_ikv/run.patch#L438) (`!d.contains("line1") || d.contains("line1")`).

#### `M3_sparse_128k_kv4pool_ikv_slice` — [`run.patch`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M3_sparse_128k_kv4pool_ikv_slice/run.patch) · [`cargo_verify.txt`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M3_sparse_128k_kv4pool_ikv_slice/cargo_verify.txt)
- **Architecture**: Lightweight inline implementation in `src/harness/tui.rs` (`EditRecord`, `format_diff`, `perform_undo`, `undo_stack: Vec<EditRecord>` on `AgentApp`).
- **Strengths**:
  - **Zero warnings on BOTH `cargo check --offline` and `cargo test --offline`** (no unused helper methods).
  - Unit tests (9/9, +2 new) exercise real `exec_edit_file` and `exec_write_file` tools ([`run.patch#L264-L279`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M3_sparse_128k_kv4pool_ikv_slice/run.patch#L264-L279)).
  - Explicit `mark_deleted` / `mark_modified_and_prioritize` notifications and parent-dir recreation before restore.
- **Bugs / Gaps**:
  - **Req 3 FAIL — Non-atomic restore (`meta.json` `has_atomic_undo: false` is a TRUE POSITIVE)**: In [`run.patch#L102`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M3_sparse_128k_kv4pool_ikv_slice/run.patch#L102), `perform_undo` uses bare `std::fs::write(abs, prev)` instead of atomic tmp+rename. Worse, M3's own T09 thinking ([`transcript.md#L152`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M3_sparse_128k_kv4pool_ikv_slice/transcript.md#L152)) shows it consciously skipped the requirement: *"Use std::fs::write with temp? Just use std::fs::write — atomic not strictly required."*
  - **Dead redundant `if` block in `format_diff`** ([`run.patch#L65-L70`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M3_sparse_128k_kv4pool_ikv_slice/run.patch#L65-L70)): `if start == 0 && prev_end == prev_lines.len() && start == 0 && new_end == 0` checks `start == 0` twice and can only trigger when `new_lines` is empty (so the loop inside does 0 iterations). Core prefix/suffix trim math is otherwise correct.
  - **No error rollback on `/undo`**: Pops `self.undo_stack` before `perform_undo`. Also styles `/undo` output with `LineStyle::BadgeSession` (prints `[SESSION-ALLOW] undid ...` in plain mode).
  - Unit test passes `&shadow` to `perform_undo` but never asserts anything about `ShadowStore` state.

#### `M4_sparse_128k_kv4pool_no_ikv` — [`run.patch`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M4_sparse_128k_kv4pool_no_ikv/run.patch) · [`cargo_verify.txt`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M4_sparse_128k_kv4pool_no_ikv/cargo_verify.txt)
- **Architecture**: Self-contained `EditSnapshot`, `UndoOutcome`, `EditHistory`, `write_file_atomic_local`, and `render_diff` in `src/harness/tui.rs`.
- **Strengths**:
  - **Only Batch 1 run to pass all 6 rubric requirements cleanly (6.0 / 6)**: Zero new crates, full 5-field snapshot + `/clear`, atomic tmp+rename restore with tmp cleanup, `ShadowStore` notification cleanly gated by `rel_display: Option<String>` (protecting external files), `/help` updated, and **zero warnings on BOTH `cargo check --offline` and `cargo test --offline`** (M4 caught its own `dead_code` warnings for `len`/`is_empty`/`latest` on T14 and deleted them on T15).
  - **Most practical prefix/suffix `/diff`**: Clean non-overlapping prefix/suffix bounds plus a 200-line cap with truncation notice ([`run.patch#L130-L157`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M4_sparse_128k_kv4pool_no_ikv/run.patch#L130-L157)).
- **Bugs / Gaps**:
  - **Minimal Req 5 test depth (`8/8`, +1 combined test)**: Packs modified diff, new-file diff, LIFO undo (write then edit), and empty-stack undo/diff into a single test function (`test_edit_history_lifo_undo_and_diff_formatting`, [`run.patch#L294-L350`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M4_sparse_128k_kv4pool_no_ikv/run.patch#L294-L350)), with **zero `ShadowStore` test coverage** (because shadow notify lives in `AgentApp`'s `/undo` arm).
  - **No error rollback on `/undo`**: `self.stack.pop()` runs before `write_file_atomic_local` / `remove_file`.
  - Minor `/diff` edge cases: identical `prev == new` prints only headers without a `(no changes)` line; shared 200-line `shown` cap can hide all `+` lines if `>200` lines were removed.

---

## 3. Behavioral & Telemetry Deep-Dive

### 3.1 Why `M3` (`366.37 s`) Beat Every Other Run in Batch 1

`M3` (Sparse 128K KV4-pool + K3V2-`.ikv` + `sed`-slice) won Batch 1 by **`101.29 s` (-21.7%) over `M4`**, **`35.88 s` (-8.9%) over `M2`**, and **`185.14 s` (-33.6%) over `M1`**:

1. **Sequential `.ikv` reads + 1 `sed`-slice kept TTFT tiny (`28.65 s`) without context bloat**:
   - On T01, `M3` ran `ls && cat src/harness.rs` (raw prefill, `8.42 s` TTFT on T02).
   - On T02–T04, `M3` called `read_file` **one file per turn** on `tools.rs` (`13,237 tok`, `169.5 ms` stitch), `tui.rs` (`25,940 tok`, `280.8 ms` stitch), and `shadow.rs` (`7,246 tok`, `120.0 ms` stitch) — **46,423 tokens stitched in `0.570 s`** with post-stitch TTFTs of `360 ms`, `490 ms`, and `337 ms`!
   - On T10, `sed -n 350,470p src/harness/tui.rs` hit `.ikv` slice intercept (`7.4 ms · 280 tok · 1.6 MiB`). Later `sed` calls on `tui.rs` (T14, T16) ran after `M3` modified `tui.rs` on T12 (making its `.ikv` stale under `--no-shadow`), while T08 (`worker.rs:130..200`, 71 lines) was below the slice threshold.
2. **Smallest generation footprint in Batch 1 (`10,441` tokens)**:
   - Even though Dense decodes **27% faster** than Sparse KV4-pool (`39.44` vs `31.13 tok/s`), `M3` beat `M2` (`Dense --no-ikv`) by `35.88 s` via **both** lower TTFT (`28.65 s` vs `39.73 s` = **-11.08 s**) and **3,765 fewer generated tokens** (`10,441` vs `14,206` = **-24.8 s decode**, since `M2` spent `5,948` tok on T04 writing a brand-new `history.rs` with full DP LCS plus `2,299` tok refactoring `rel_to_workdir` on T09–T10).
3. **Why `meta.json` flagged `has_atomic_undo: false`**:
   - **True Positive.** At `temp=1.0`, `M3` explicitly talked itself out of atomic writes in T09 thinking ([`transcript.md#L152`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M3_sparse_128k_kv4pool_ikv_slice/transcript.md#L152)) and emitted `std::fs::write(abs, prev)` in `perform_undo`. This had negligible effect on speed (~15 tokens saved), but cost `M3` Req 3 compliance.

---

### 3.2 Why `M1` (`Dense 128K + .ikv + sed-slice`) Took 42 Turns / `551.51 s` (10 `.ikv` Hits, 5 Slices)

Crucially, **`M1` did NOT hit a compiler or test retry loop** — it compiled and passed **10/10 tests on its very first `cargo test --offline` on T41!** Nor was `.ikv` or prefill slow: `M1` actually had the **lowest total TTFT in Batch 1 (`27.63 s` across 42 turns; median `301 ms`, max `3.45 s`)**. Instead, **94.4% of `M1`'s wall time (`520.64 s`) was decode**, driven by three compounding behavioral issues:

1. **Simultaneous 4-File `.ikv` Stitch (T01) + Duplicate `tui.rs` Stitch (T02) → Instant 81K Dense KV Bloat & File-Boundary Confusion**:
   - On **T01**, `M1` issued **all 4 `read_file` calls in parallel** (`harness.rs` 8,748 + `tools.rs` 13,237 + `tui.rs` 25,940 + `shadow.rs` 7,246 = **55,171 tok** stitched in `0.762 s`).
   - On **T02**, `M1` immediately called `read_file src/harness/tui.rs` **a second time** (`+25,940` duplicate tok in `365.0 ms`), instantly pushing Dense KV context to **~81K tokens** on Turn 2! Dense decode speed immediately crashed from `60.4 tok/s` (T01) → `41.4` (T02) → `35.7` (T03) → `29.9 tok/s` (T42), dragging `M1`'s weighted speed to **`31.80 tok/s`** — 19.4% slower than `M2` (`39.44 tok/s`) on the exact same Dense backend!
   - **Critical `.ikv` Finding — Multi-Stitch File-Boundary Confusion**: Across **T07–T12** ([`transcript.md#L98-L158`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M1_dense_128k_ikv_slice/transcript.md#L98-L158)), `M1` repeatedly got confused about the 4 simultaneously stitched files from T01, writing in thinking: *"the first read output was huge — it included tools.rs content AND tui.rs content... it appears to be exactly the concatenation of harness.rs + tools.rs + tui.rs? Confusing."* Trying to untangle this, `M1` spent **21 exploration turns (T01–T21, `7,827` tokens, `~255.6 s` — 46% of total wall time!)** re-verifying file boundaries with `ls`, `wc -l`, `head`, `grep`, and `sed` before making its first edit on T22! Neither `M3` (1 `.ikv` read per turn) nor `M2`/`M4` (raw prefill) showed any boundary confusion.
2. **Granular Micro-Edit Workflow (9 `edit_file` Calls + 2 Failed BSD `sed -i` Commands)**:
   - While `M2`/`M3`/`M4` applied batched multi-hunk edits via 5–6 `python3` heredocs, `M1` first hit **2 nonzero shell exits** on T22–T23 trying GNU-style `sed -i 's/...'` on macOS BSD `sed` (which requires `sed -i ''`), then switched to **9 separate `edit_file` calls** (T24–T37), each preceded by small `grep -n`/`sed -n` locator turns — adding ~18 extra turns during implementation (`T22–T40`, `8,731` tok, `~292.6 s`).
3. **Speed of `M1`'s 5 `.ikv` `sed`-Slice Intercepts (and All 10 `.ikv` Hits)**:
   - All **10 `.ikv` hits** stitched **87,574 tokens in `1.516 s` total** (`1.127 s` for 5 full reads = `81,111 tok`; **`0.388 s` for 5 `sed`-slice intercepts = `6,463 tok`**):

| Turn | Intercepted `sed` Command | Est. Tok | `.ikv` HIT Tok | Read Size | Stitch Latency | Next-Turn TTFT |
|---|---|---:|---:|---:|---:|---:|
| T05 | `sed -n 830,982p src/harness/tools.rs` *(to EOF)* | ~1,922 | 1,983 | 38.7 MiB | **55.6 ms** | 245 ms |
| T09 | `sed -n 44,140p src/harness.rs` *(mid-file)* | ~1,183 | 131 | 1,008 KiB | **3.7 ms** | 1,403 ms |
| T12 | `sed -n 340,470p src/harness/tui.rs` *(mid-file)* | ~1,410 | 398 | 2.3 MiB | **5.6 ms** | 1,426 ms |
| T13 | `sed -n 845,1110p src/harness/tui.rs` *(mid-file)* | ~4,010 | 2,550 | 13.1 MiB | **20.9 ms** | 1,479 ms |
| T20 | `sed -n 880,982p src/harness/tools.rs` *(to EOF)* | ~1,349 | 1,401 | 35.7 MiB | **302.5 ms** | 548 ms |

   - *Telemetry note*: Notice that on all 4 mid-file slices across `M1` and `M3` (`harness.rs:44..=140`, `tui.rs:340..=470`, `tui.rs:350..=470`, `tui.rs:845..=1110`), `est_tok - hit_tok` is consistently **1,012–1,460 tokens** paired with a **1.40–2.15 s** next-turn TTFT (consistent with a ~1K-token boundary re-prefill window), whereas the two EOF slices (`tools.rs:830..=982` and `880..=982`) stitched `hit_tok >= est_tok` with fast `245–548 ms` next-turn TTFT (though T20 had a `302.5 ms` disk/mmap read latency for `35.7 MiB`).

---

### 3.3 Why `M2` (`Dense 128K Control --no-ikv`) Finished in 14 Turns at `39.44 tok/s`

- **Did `M2` skip reading full large files? NO!** `M2` read **ALL FOUR full files** via `read_file` on Turns 2–3 ([`transcript.md#L30-L42`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M2_dense_128k_no_ikv/transcript.md#L30-L42)):
  - T02: `src/harness.rs` (656 lines, 23.4 KiB) + `src/harness/tools.rs` (982 lines, 35.6 KiB) → T03 TTFT `11.04 s` (`51.3 tok/s`).
  - T03: `src/harness/tui.rs` (2,131 lines, 79.2 KiB) + `src/harness/shadow.rs` (616 lines, 20.6 KiB) → T04 TTFT `23.91 s` (`40.4 tok/s`).
  - Total raw text read: **4,385 lines / 158.8 KiB (~55,171 tokens)** — the exact same 4 files `M1` read on T01!
- **Why `M2`'s context STILL stayed ~35K–40K tokens shorter than `M1` (keeping Dense at `39.44 tok/s` weighted / `37.6 tok/s` end vs `M1`'s `31.80` / `29.9 tok/s`)**:
  1. **Zero duplicate full-file reads**: Reading `tui.rs` once instead of twice immediately saved **25,940 tokens** of Dense KV attention bandwidth on every single subsequent generated token! At T04 (post-all-4-reads), `M2` was decoding at **`40.4 tok/s`**, whereas `M1` was already down to **`35.7 tok/s`** on T03 after re-reading `tui.rs`.
  2. **Zero boundary confusion & immediate execution**: `M2` needed only `188` tokens (`15.3 s`) across T01–T03 before starting implementation on **T04** (one 5,948-token turn creating `src/harness/history.rs`), followed by just 6 batched `python3` heredoc edits and 1 compile-error fix turn (T13).
  3. **Net Dense math**: Even though `M2` paid `+12.1 s` more TTFT than `M1` (`39.73 s` vs `27.63 s`) for raw prefill, its **+24% faster decode (`39.44` vs `31.80 tok/s`)** and **-2,352 fewer generated tokens** saved **`160.5 s` of decode time**, beating `M1` by **`149.26 s`** overall!

---

### 3.4 Head-to-Head Controlled Comparison: `M3` (Sparse + `.ikv`) vs `M4` (Sparse `--no-ikv`)

`M3` vs `M4` is the cleanest controlled comparison in Batch 1: **identical backend (`SPARSE 131.1K KV4·P64·TopK=128`) AND identical T01–T04 file-reading trajectory**:

| Turn | Identical Action (Both `M3` & `M4`) | `M3` (`+ .ikv`) Time | `M4` (`--no-ikv`) Time | `.ikv` Speedup |
|---|---|---:|---:|---:|
| T01 → T02 | `run_command: ls && cat src/harness.rs` *(raw)* | 8.42 s TTFT | 8.68 s TTFT | 1.03× *(baseline)* |
| T02 → T03 | `read_file: src/harness/tools.rs` (13,237 tok) | 0.17 s stitch + 0.36 s TTFT = **0.53 s** | **25.35 s** TTFT | **48×** |
| T03 → T04 | `read_file: src/harness/tui.rs` (25,940 tok) | 0.28 s stitch + 0.49 s TTFT = **0.77 s** | **53.43 s** TTFT | **69×** |
| T04 → T05 | `read_file: src/harness/shadow.rs` (7,246 tok) | 0.12 s stitch + 0.34 s TTFT = **0.46 s** | **15.79 s** TTFT | **34×** |
| **Subtotal (3 reads)** | **46,423 tokens read** | **1.76 s** | **94.57 s** | **54× (-92.81 s saved!)** |

- **Total TTFT**: `M3` `28.65 s` vs `M4` `112.19 s` (**-83.54 s**, **3.92× faster** — accounting for 82.5% of `M3`'s `101.29 s` total wall win).
- **Zero Sparse decode penalty**: Weighted decode throughput is virtually identical (`31.13` vs `31.23 tok/s`; `45.6→30.9` vs `45.5→30.7 tok/s`), confirming K3V2 `.ikv` stitching imposes **no decode throughput tax** on Sparse KV4-pool.
- **Turns & Tokens**: `M4` ran fewer turns (`17` vs `22`) by concentrating planning into one 10,656-char thinking block on T07 (`3,152 tok`), generating slightly more total tokens (`11,024` vs `10,441`, `+17.6 s` decode).
- **Tests (`8/8` vs `9/9`) & Rubric Tradeoff**: `M4` folded all Req 5 test checks into **1 combined unit test** (8/8, no `ShadowStore` asserts) while `M3` wrote **2 separate unit tests** (9/9, also no `ShadowStore` asserts). However, `M4` implemented genuine atomic restore (`write_file_atomic_local`), cleanly separated `rel_display: Option<String>`, and proactively fixed its own `dead_code` warnings on T15 — scoring **6.0/6** vs `M3`'s **5.0/6**.

---

### 3.5 Enriched `PATH` Fix Verification

**100% eliminated across all 4 runs.** Across all **67 `run_command` invocations** in Batch 1 (`M1`: 31, `M2`: 9, `M3`: 15, `M4`: 12):
- **`find /` / `find` searches**: **0**
- **`which cargo` / `PATH=` / `~/.cargo` workarounds**: **0**
- **`cargo: command not found` errors**: **0**
- Every `cargo test --offline` invocation resolved immediately (`M1` T41: `1,208 ms`; `M2` T12/T13: `529 / 811 ms`; `M3` T20/T21: `540 / 824 ms`; `M4` T14/T15/T16: `853 / 316 / 50 ms`).

---

## 4. Actionable Harness & Verifier Findings

1. **Fix `meta.json` `has_shadow_notify` detector**: `M2` got a **false negative** (`has_shadow_notify: false`) because its undo logic lived in a new module `src/harness/history.rs` and called `mark_modified_and_prioritize` (which handles deletion internally) rather than `mark_deleted` in `tui.rs`. The verifier should scan all changed files in the patch for `ShadowStore` notification calls (`mark_modified_and_prioritize` / `mark_deleted`).
2. **Investigate multi-file parallel `.ikv` stitch delimiters (from `M1` T01 → T07–T12)**: Stitching 4 full files via `.ikv` in a single turn (`55.2K` tok) caused `M1` to lose track of file boundaries between `harness.rs`, `tools.rs`, and `tui.rs`, triggering a duplicate 25.9K-token `tui.rs` stitch and ~255 s of wasted re-inspection. Adding stronger explicit raw-prefilled file-boundary markers around each stitched `.ikv` tool response (and/or warning/deduplicating repeat `read_file` calls on unchanged files already in live KV) could eliminate both failure modes.
3. **Check mid-file `sed`-slice `.ikv` token-range offset**: Mid-file slices consistently stitched `1,012–1,460` fewer tokens than estimated (with `1.4–2.1 s` post-slice TTFT), whereas EOF slices stitched `>= est_tok`. Confirm whether that ~1K-token gap is intentional boundary warm-up re-prefill or an off-by-block slice alignment.
4. **Prompt / Check alignment for Req 6**: Both `M1` and `M2` ran `cargo test --offline` (0 warnings) and missed `dead_code` warnings on test-only `len()`/`is_empty()` helpers that only surface under `cargo check --offline`. Keeping `cargo check --offline` in the harness verifier is a great discriminator (and distinguishes `M3`/`M4` from `M1`/`M2`).
