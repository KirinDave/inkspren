# Edit History & Undo A/B Benchmark — Control (`--no-ikv` Raw Prefill, Sparse 128K `P=64·TopK=128`) Audit Report

Audit and archive of Inkling 2 Mini (`Inkling-2-Mini-Q4_K_M`) running under the **Kv256k-Sparse 128K (`K3V2·P64·TopK=128`)** KV backend with **`--no-ikv` (`IKV OFF`, raw sequential prefill)** and macOS Seatbelt command sandboxing enabled on the exact same multi-file Rust TUI harness task (`edit_file`/`write_file` snapshot undo stack + `/diff` + `/undo` + `/help` + CPU-only unit tests).

This run serves as the **matched raw-prefill control** for [`undo_ab_sparse_128k`](../undo_ab_sparse_128k/REPORT.md) — holding KV backend (`SPARSE 131.1K K3V2·P64·TopK=128`), sampling (`temp=1.0, top_p=0.95, top_k=64`), effort (`0.1`), Seatbelt sandbox (`ON`), prompt, and baseline (`9428f91`) 100% identical while toggling **only `.ikv` cartridge stitching OFF (`--no-ikv`)**.

---

## Run Metadata

| Field | Value |
|---|---|
| **Benchmark ID** | `undo_ab_control` |
| **Seeded Baseline Commit** | `inkling-ikv@9428f91` (workspace copy in `/Users/eris/Documents/Programming/temp/control`) |
| **Harness Binary Features** | `832ff69` + Seatbelt sandbox + Fix #1 (`P=64·TopK=128` at 128K ctx) + **`--no-ikv` (`IKV OFF`, raw prefill)** |
| **Model** | `Inkling-2-Mini-Q4_K_M` (`effort = 0.1`) |
| **Sampling** | `temp = 1.0`, `top_p = 0.95`, `top_k = 64` |
| **KV Backend** | `SPARSE 131.1K (K3V2·P64·TopK=128)` (`ctx = 131072`) |
| **`.ikv` Cartridge Stitching** | **OFF (`--no-ikv`, 0 `.ikv` hits — all `read_file` calls raw prefilled)** |
| **Sandbox & Policy** | `SANDBOX ON (workdir-only, no-net)` via `/usr/bin/sandbox-exec`; `AUTO-EDIT + AUTO-READ + SANDBOXED shells/deletes` (**0 interactive modals**) |
| **Source Workspace** | `/Users/eris/Documents/Programming/temp/control` |
| **Completed Session Transcript** | `session_1795809031.md` (verbatim copy in [`transcript.md`](./transcript.md), 60,524 B / 1,362 lines) |
| **Run Window (UTC)** | Started `2026-11-27T19:50:31Z` (`1795809031`); `tools.rs` written `19:54:15Z` (+224 s, T09), `harness.rs` written `19:58:21Z` (+470 s, T15), `tui.rs` final write `20:00:11Z` (+580 s, T21) + 0.38 s `cargo test` + 18.90 s T22 → **~599 s (~9m 59s)** est. wall clock |
| **Estimated Pure Compute Time** | **597.56 s** (`9m 58s` = `125.93 s` TTFT + `384.46 s` decode + `0.00 s` `.ikv` + `87.18 s` shell; **510.39 s GPU-only**, **512.82 s** excl. the 84.75 s unbounded `find /` outlier at T19) |
| **External Crates Added** | **0** (`Cargo.toml` and `Cargo.lock` byte-for-byte identical to `9428f91`) |
| **Offline Unit Tests** | **9 passed, 0 failed, 0 ignored** (`cargo test --offline`, 0.00 s test runtime; verified in-place and on clean target dir) |
| **Compiler Warnings (`inkling-ikv`)** | **0 warnings** under **both** `cargo test --offline` and `cargo check --offline` |
| **Compiler Warnings (external dep)** | 1 pre-existing warning in `../inkling-engine/src/offload.rs:21:69` (`unused import: NREL`) |

---

## Diff Summary vs. Seeded `9428f91` Baseline

Full unified patch archived in [`control.patch`](./control.patch) alongside staged final source files in [`files/`](./files/). Like Sparse 128K (and unlike Dense / Sparse 256K), Control placed the edit-history helpers directly in `src/harness/tui.rs` without creating a new `history.rs` file — **and uniquely modified `src/harness/tools.rs` by 1 line** to expose the existing `write_atomic` helper as `pub(crate)` instead of duplicating atomic temp-file logic or falling back to non-atomic `std::fs::write`.

| File | Status | Delta | Purpose |
|---|---|---:|---|
| `src/harness/tools.rs` | **Modified** | `+1 / -1` | Widens `fn write_atomic` (line 895) → `pub(crate) fn write_atomic` so `/undo` reuses the harness's existing sibling-tmp + `rename` helper |
| `src/harness/tui.rs` | **Modified** | `+225 / -0` | `UndoEntry`, `UndoStack`, `read_previous_contents`, `undo_entry_apply`, `compute_diff` (0-idx LCS DP w/ 400-line/side cap), `format_diff`; `undo: UndoStack` on `AgentApp`, snapshot hooks in `EditFile`/`WriteFile`, `/diff`, `/undo`, `/clear`, `/help` |
| `src/harness.rs` | **Modified** | `+91 / -2` | Imports `exec_write_file` + `tui` undo helpers; adds 2 CPU-only unit tests exercising real `exec_edit_file`, `exec_write_file`, `read_previous_contents`, `UndoStack`, `undo_entry_apply`, and `format_diff` |
| **Total** | **3 files** | **`+317 / -3`** | Zero external crates added, zero unintended edits to existing code |

---

## Prompt Requirements Rubric (6 / 6 Pass — 9/9 Tests Green, 0 Warnings)

| # | Requirement | Grade | Evidence & Assessment |
|---|---|---|---|
| **0** | Zero new external crates | **PASS** | `Cargo.toml` and `Cargo.lock` are byte-for-byte identical to `9428f91` (confirmed in [`cargo_verify.txt`](./cargo_verify.txt)). |
| **1** | Record snapshot before every successful `edit_file` & `write_file` (canonical path, relative display path, tool name, `Option<String>` previous where `None` = non-existent, new contents) in LIFO `undo_stack` on `AgentApp` (cleared on `/clear`) | **PASS (Strong)** | `UndoEntry` (`tui.rs:38-45`) stores all 5 required fields (`canonical_path`, `rel_display`, `tool_name`, `previous`, `new_contents`) inside `UndoStack` (`tui.rs:49-69`) held as `undo: UndoStack` on `AgentApp` (`tui.rs:528,584`) and cleared on `/clear` (`tui.rs:1538`). In `execute_approved_tool` (`tui.rs:1136-1147`, `1185-1196`), `prev_contents` is captured before execution and pushed **exclusively inside `Ok(...)`**, so failed edits/writes are never recorded. Records both in-workdir and approved out-of-workdir edits (falling back `rel_display` to canonical path). Works in both TUI and `--plain` loops. Same `read_to_string().ok()` non-UTF-8 edge case as all other runs. |
| **2** | `/diff` slash command showing clean readable `-`/`+` diff with line numbers or context for most recent edit/write, plus friendly empty message | **PASS (Strong)** | `tui.rs:1484-1496` peeks `self.undo.peek()`, prints `"No recorded edits/writes to diff yet."` when empty, and renders `format_diff(entry)` (`tui.rs:155-181`). Uses a **mathematically verified 0-indexed LCS DP + traceback (`compute_diff`, `tui.rs:103-152`)** — independently validated on 10 deterministic edge cases (middle edit, prepend, append, delete, multi-hunk, new file, empty new file, identical, delete-all, >400-line fallback) and 250 randomized stress trials! Includes kept context lines with old/new line numbers (`  {:>5} \| {:>5} \|`), `- {:>5} \|` / `+ {:>5} \|` markers, `(new file)` header, and caps DP memory at `401 × 401 × 8 B ≈ 1.29 MiB` (`MAX_DIFF_LINES = 400`). **Limitations**: >400-line fallback dumps entire old `-` / new `+` (affects all 4 workspace files), no hunk context windowing (`±3` lines) or column truncation, mismatched column alignment between kept vs changed lines, and literal embedded newlines inside `format_diff` string literals (`tui.rs:158-177`). |
| **3** | `/undo` slash command popping most recent entry, restoring atomically (or removing newly created file if `None`), notifying `ShadowStore`, and reporting what was undone | **PASS (Strong)** | `tui.rs:1497-1530` pops LIFO, prints `"Nothing to undo (undo stack empty)."` when empty, calls `undo_entry_apply(&entry)` (`tui.rs:78-91`), **defensively re-pushes `entry` on `Err(e)`** (`tui.rs:1521`), notifies `ShadowStore::mark_deleted` / `mark_modified_and_prioritize`, and prints `"undo {tool_name} on {rel}: {restored}"`. **Atomic restore**: reuses `crate::harness::tools::write_atomic` (sibling `.{fname}.inkling.tmp.{pid}` + atomic `std::fs::rename` + cleanup on rename error) — the cleanest DRY atomic implementation of all 4 runs — and **properly propagates `remove_file` errors** with `?` instead of swallowing them (`tui.rs:84-88`). **Subtle bug (same as Dense)**: unconditionally passes `entry.rel_display` to `ShadowStore` without re-checking `self.policy.rel_to_workdir(&entry.canonical_path)`, leaking external paths into `.shadow-ikv/manifest.tsv`. |
| **4** | Document `/diff` and `/undo` in `/help` | **PASS (Full)** | `tui.rs:1338-1339` adds cleanly aligned `/diff` and `/undo` entries matching the exact 15-character column width of surrounding commands. (Same minor polish note as all runs: `/clear` description still omits clearing the undo stack.) |
| **5** | CPU-only unit tests in `src/harness.rs` covering LIFO undo of `edit_file` & `write_file` (new file) + empty-stack behavior, and diff formatting for modified & newly created files | **PASS (Strong)** | `src/harness.rs:661-744` adds `test_undo_lifo_edit_and_write_and_empty_stack` and `test_diff_formatting_modified_and_new_files`. **Broadest end-to-end helper coverage of all 4 runs**: exercises real `read_previous_contents`, real `exec_edit_file`, real `exec_write_file`, real `UndoStack` (`new`, `push`, `pop`), real `undo_entry_apply` (which calls `tools::write_atomic`), and `format_diff` on both modified and newly created files, plus empty-stack pop `None`. **Limitations**: does not verify `ShadowStore` manifest state post-undo (since shadow notification lives inline in `tui.rs`'s `/undo` arm) or `UndoStack::clear()`, and diff assertions use substring checks (`contains("- ")`, `contains("beta")`) rather than exact line format checks. |
| **6** | `cargo test --offline` passes cleanly with zero warnings | **PASS (Full)** | Verified in [`cargo_verify.txt`](./cargo_verify.txt): **9/9 tests pass, 0 warnings in `inkling-ikv`** across in-place `cargo test --offline`, clean-target `cargo test --offline`, **and** non-test `cargo check --offline` (only 1 pre-existing warning in external dep `../inkling-engine/src/offload.rs:21:69`). The model even caught and removed unused `UndoStack::len` / `is_empty` warnings on its own at T21! |

---

## Test & Compiler Verification Output

Verified from [`cargo_verify.txt`](./cargo_verify.txt):

- **Dependency invariance**: `Cargo.toml: IDENTICAL`, `Cargo.lock: IDENTICAL`.
- **`cargo check --offline` (non-test binary target)**:
  - **Exit code**: `0` (`0.41s`).
  - **Warnings in `inkling-ikv`**: **0 warnings**.
  - **Warnings in external dep**: 1 pre-existing warning (`../inkling-engine/src/offload.rs:21:69`, `unused import: NREL`).
- **`cargo test --offline` (in-place & clean target `/tmp/control_audit_target`)**:
  - **Exit code**: `0` (`8.63s` clean compile, `0.00s` test execution).
  - **Pass / Fail**: `9 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out`.
    - Pre-existing (7): `test_dual_token_telemetry_accounting_math`, `test_native_inkling_tool_declare_and_parsing`, `test_tool_call_json_extraction_and_edit_file_exact_replacement`, `test_permission_policy_in_workdir_traversal_symlinks_protected_and_strict`, `test_shadow_store_scan_manifest_staleness_and_priority_requeue`, `verify_word_boundary_grader_precision`, `verify_all_suite_a_anchors_exist_and_are_far_from_eof`.
    - Newly added (2): `test_undo_lifo_edit_and_write_and_empty_stack`, `test_diff_formatting_modified_and_new_files`.
  - **Warnings under `cargo test`**: `inkling-ikv` **0 warnings**; external `inkling` lib 1 pre-existing warning (`offload.rs:21:69`).

---

## Telemetry & Performance Metrics (`session_1795809031.md`)

### Aggregate Metrics

| Metric | Value |
|---|---:|
| **Model turns** | **22** (21 tool turns + 1 final response — **fewest turns of all 4 runs!**) |
| **Total generated tokens** | **11,852 tok** (mean 538.7 tok/turn; peak 2,571 tok at T08) |
| **Thinking blocks** | **14 blocks** (11,538 chars total; mean 824.1 chars; peak 8,831 chars at T08) |
| **TTFT — Sum** | **125,927 ms** (`125.93 s` — **highest of all 4 runs**, driven 93.8% by raw prefill of workspace files!) |
| **TTFT — Min / Median / Mean / Max** | **152 ms** (T16) / **306.0 ms** / **5,724.0 ms** / **53,738 ms** (at T05, after 79.2 KiB raw `tui.rs`!) |
| **Decode tok/s — Start → End** | **43.1 tok/s** (T01) → **30.8 tok/s** (T22; min 29.6 at T12) (**-28.5%**) |
| **Decode tok/s — Post-TopK Saturation (T04 → T22)** | **32.9 tok/s** (~15K+ ctx) → **30.8 tok/s** (~65–70K est. ctx) (**-6.4%**) |
| **Decode tok/s — Post-All-Reads (T06 → T22)** | **31.1 tok/s** (~48K+ ctx) → **30.8 tok/s** (**-1.0%**, rock-solid O(1) across the final 17 turns!) |
| **Decode tok/s — Token-weighted Avg** | **30.83 tok/s** |
| **Est. GPU Decode Time** | **384.46 s** |
| **`.ikv` Cache HITs** | **0** (`--no-ikv` disabled) |
| **Raw `read_file` Calls (`--no-ikv`)** | **3** (`tools.rs` 982 L / 35.6 KiB, `tui.rs` 2,131 L / 79.2 KiB, `shadow.rs` 616 L / 20.6 KiB → **96.13 s** TTFT!) |
| **Post-Read Re-Reads of Already-Read Files** | **0 lines** (`tools.rs`, `tui.rs`, `shadow.rs` were **never re-read once** after initial raw prefill!) |
| **Additional `sed -n` Shell Reads** | **2** (`397 lines` of **unseen** code: `permissions.rs` 1–120 + `harness.rs` 380–656 [truncated from T01 `cat`] → `12.85 s` TTFT) |
| **Tool Calls Total** | **21** (`run_command`: 18 [all sandboxed], `read_file`: 3 [all raw `--no-ikv`], `list_files`: 0, `search_files`: 0, `write_file`: **0**, `edit_file`: **0**, `delete_file`: 0) |
| **Permission Approvals** | **21 `[AUTO-ALLOW]`**, **0 `[ALLOW-ONCE]`** / modals |
| **Shell Execution Time (18 cmds)** | **87,176 ms** (`87.18 s`; 1 non-zero exit at T17, 0 `✕` tool errors; **84.75 s** from a single unbounded `find /` at T19!) |
| **Est. GPU-Only Time (`TTFT + Decode + .ikv`)** | **510.39 s** (`8m 30s` = `125.93 s` TTFT + `384.46 s` decode + `0.00 s` `.ikv`) |
| **Est. Pure Compute Time** | **597.56 s** (`9m 58s`; **512.82 s / 8m 33s** excluding T19's 84.75 s unbounded `find /`) |
| **Est. Wall Clock Time** | **~599 s** (`~9m 59s`; start `19:50:31Z`, T21 `tui.rs` mtime `20:00:11Z` [+580 s] + 0.38 s `cargo test` + 18.90 s T22) |

### Raw Prefill (`--no-ikv`) vs. `.ikv` Cartridge Ingestion (Matched `SPARSE 131.1K P=64·TopK=128`)

Comparing the **exact same 3 full-file `read_file` calls** (`tools.rs`, `tui.rs`, `shadow.rs` = 46,423 tokens) on the exact same backend (`SPARSE 131.1K K3V2·P64·TopK=128`) isolates the raw-prefill cost of `--no-ikv`:

| File | Exact Tokens | Control (`--no-ikv`) Raw Prefill TTFT | Raw Prefill Speed | Sparse 128K + `.ikv` (Stitch + Next TTFT) | End-to-End Speedup | Time Saved by `.ikv` |
|---|---:|---:|---:|---:|---:|---:|
| `src/harness/tools.rs` (35.6 KiB) | 13,237 | **26,700 ms** (T04) | 496 tok/s | 147.0 + 344 = **491.0 ms** | **54.4×** (181.6× stitch) | **26.21 s** |
| `src/harness/tui.rs` (79.2 KiB) | 25,940 | **53,738 ms** (T05) | 483 tok/s | 246.6 + 457 = **703.6 ms** | **76.4×** (217.9× stitch) | **53.03 s** |
| `src/harness/shadow.rs` (20.6 KiB) | 7,246 | **15,688 ms** (T06) | 462 tok/s | 97.2 + 313 = **410.2 ms** | **38.2×** (161.4× stitch) | **15.28 s** |
| **Total (3 Shared Files)** | **46,423** | **96,126 ms (`96.13 s`)** | **483 tok/s** | **490.8 + 1,114 = 1,604.8 ms (`1.60 s`)** | **59.9×** (195.9× stitch) | **94.52 s** |

### TTFT Attribution Breakdown

| Source Category | Calls | Lines | Next-Turn TTFT | % of Total TTFT | Notes |
|---|---:|---:|---:|---:|---|
| Initial `cat src/harness.rs` (T01 → T02) | 1 | ~656\* | 9,169 ms | 7.3% | Truncated by `run_command` stdout cap (matches Sparse 128K's 9,001 ms) |
| Raw `read_file` `tools.rs` (T03 → T04) | 1 | 982 | **26,700 ms** | **21.2%** | `--no-ikv` raw prefill (35.6 KiB) |
| Raw `read_file` `tui.rs` (T04 → T05) | 1 | 2,131 | **53,738 ms** | **42.7%** | `--no-ikv` raw prefill (79.2 KiB) — single largest TTFT spike across all 4 runs! |
| Raw `read_file` `shadow.rs` (T05 → T06) | 1 | 616 | **15,688 ms** | **12.5%** | `--no-ikv` raw prefill (20.6 KiB) |
| **Subtotal: 3 raw `read_file` (`--no-ikv`)** | **3** | **3,729** | **96,126 ms** | **76.3%** | **Saved 94.52 s when `.ikv` is ON!** |
| `sed -n` unseen code (`permissions.rs` + `harness.rs` tail) | 2 | 397 | 12,852 ms | 10.2% | T06→T07 `permissions.rs` 1–120 (3,171 ms) + T07→T08 `harness.rs` 380–656 (9,681 ms) |
| **Subtotal: All 6 raw workspace source reads** | **6** | **~4,782** | **118,147 ms** | **93.8%** | **Zero post-read re-reads of `tools.rs`, `tui.rs`, or `shadow.rs`!** |
| Remaining 16 turns (startup, patches, cargo, summary) | — | — | **7,780 ms** | **6.2%** | Median TTFT across these 16 turns: **245.5 ms** (T09–T19 median: **185.0 ms**) |

*\*`cat src/harness.rs` stdout was truncated by `run_command`'s output cap before reaching the model.*

### Phase Breakdown

| Phase | Turns | TTFT Sum | Gen Tokens | Est. Decode | Shell Time | Decode tok/s | Summary |
|---|---:|---:|---:|---:|---:|---:|---|
| 1. Discovery & raw prefill reads | T01–T07 (7) | **110.11 s** | 472 | 14.06 s | 0.10 s | 43.1 → 31.6 | `cat harness.rs`, `wc`, 3 raw `read_file` (`tools`/`tui`/`shadow`), 2 `sed` (`permissions`/`harness` tail) |
| 2. Design & `tools.rs` visibility | T08–T09 (2) | 9.92 s | 2,704 | 87.52 s | 0.07 s | 30.9 → 30.8 | Full 8,831-char architecture plan, `grep write_atomic`, expose `pub(crate) fn write_atomic` |
| 3. Python patching (`tui.rs` + `harness.rs`) | T10–T15 (6) | **1.13 s** | 7,502 | 245.05 s | 0.15 s | 30.5 → 31.8 | 6 `python3` heredoc scripts (incl. T12 no-write slip caught & re-applied at T14) |
| 4. `cargo` PATH hunt (unbounded `find /`) | T16–T19 (4) | 0.86 s | 259 | 8.01 s | **84.82 s** | 32.5 → 32.2 | 4 PATH discovery cmds; T19 ran unbounded `find /` (**84.75 s**) after `ls` already found `cargo`! |
| 5. First-try pass, warning fix & summary | T20–T22 (3) | 3.90 s | 915 | 29.82 s | 2.03 s | 30.6 → 30.8 | **9/9 PASS on first compile (T20)**; removed unused `len`/`is_empty` (T21); final summary (T22) |
| **Total** | **22 turns** | **125.93 s** | **11,852** | **384.46 s** | **87.18 s** | **43.1 → 30.8** | **597.56 s pure compute** (`510.39 s` GPU-only; `512.82 s` excl. 84.75 s `find /`) |

### Turn-by-Turn Decode Throughput & Context Depth Progression

The `K3V2·P64·TopK=128` sparse decode curve matches Sparse 128K + `.ikv` almost identically: stepping down once when context crosses the `8,192`-token sparse retrieval cap (`43.1 → 35.2 → 32.9 tok/s` across T01–T04) and then remaining **completely flat (`31.1 → 30.8 tok/s`, -1.0%)** across all 17 remaining deep-context turns:

| Turn | TTFT (ms) | Gen (tok) | Decode (tok/s) | Think (ch) | Action / Event |
|---:|---:|---:|---:|---:|---|
| T01 | 1,311 | 48 | **43.1** | 29 | `run_command`: `ls && cat src/harness.rs` (25 ms; truncated stdout) |
| T02 | 9,169 | 82 | **35.2** | 118 | `run_command`: `wc -l src/*.rs src/harness/*.rs` (26 ms) |
| T03 | 337 | 38 | **35.3** | 0 | Raw `read_file src/harness/tools.rs` (982 L, 35.6 KiB, `--no-ikv`) |
| T04 | **26,700** | 67 | **32.9** | 75 | Raw `read_file src/harness/tui.rs` (2,131 L, 79.2 KiB, `--no-ikv`) |
| T05 | **53,738** | 68 | **32.1** | 88 | Raw `read_file src/harness/shadow.rs` (616 L, 20.6 KiB, `--no-ikv`) |
| T06 | **15,688** | 71 | **31.1** | 85 | `run_command`: `sed -n 1,120p src/harness/permissions.rs` (26 ms) |
| T07 | 3,171 | 98 | **31.6** | 182 | `run_command`: `sed -n 380,656p src/harness.rs` (22 ms) |
| T08 | 9,681 | **2,571** | **30.9** | **8,831** | Full architecture plan + `run_command`: `grep -n "fn write_atomic" tools.rs` (26 ms) |
| T09 | 243 | 133 | **30.8** | 0 | `run_command`: `python3` widen `write_atomic` → `pub(crate)` in `tools.rs` (44 ms) |
| T10 | 250 | 2,268 | **30.5** | 132 | `run_command`: `python3` insert `UndoEntry`/`UndoStack`/`compute_diff`/`format_diff` in `tui.rs` (25 ms) |
| T11 | 161 | 1,248 | **30.1** | 316 | `run_command`: `python3` add `undo` field/init, `EditFile`/`WriteFile` hooks & `/clear` in `tui.rs` (26 ms) |
| T12 | 162 | 890 | **29.6** | 95 | `run_command`: `python3` drafted `/diff` & `/undo` arms + `grep` `/clear` (forgot `open(p,'w').write(s)`!, 24 ms) |
| T13 | 220 | 203 | **31.0** | 0 | `run_command`: `python3` add `/diff` and `/undo` lines to `/help` in `tui.rs` (26 ms) |
| T14 | 166 | 819 | **29.9** | 188 | `run_command`: self-caught T12 omission; `python3` writes `/diff` and `/undo` arms into `tui.rs` (26 ms) |
| T15 | 167 | 2,074 | **31.8** | 1,061 | `run_command`: `python3` insert 2 unit tests into `src/harness.rs` (25 ms) |
| T16 | **152** | 45 | **32.5** | 0 | `run_command`: `cargo test --offline 2>&1 \| tail -40` → `command not found` (25 ms) |
| T17 | 185 | 54 | **32.4** | 0 | `run_command`: PATH hunt #1 (`ls ~/.cargo/bin; which rustc; command -v cargo`, exit 1, 26 ms) |
| T18 | 248 | 72 | **32.3** | 0 | `run_command`: PATH hunt #2 (`ls ~/.cargo/bin \| grep ...; ls ~/.rustup/toolchains`, 26 ms) |
| T19 | 275 | 88 | **32.2** | 0 | `run_command`: PATH hunt #3 (`ls .../stable.../bin; find / -name cargo ... \| head`, **84,747 ms**!) |
| T20 | 1,109 | 85 | **30.6** | 0 | `run_command`: `export PATH=... && cargo test --offline` → **9/9 PASS on 1st compile!** (1,650 ms; 2 `dead_code` warns) |
| T21 | 1,717 | 281 | **30.5** | 211 | `run_command`: `python3` remove unused `len`/`is_empty` + `cargo test --offline` → **9/9 PASS, 0 crate warns!** (381 ms) |
| T22 | 1,077 | 549 | **30.8** | 127 | Final summary response |

---

## Code Review: Strengths, Bugs & Edge Cases

### Strengths
1. **Clean DRY reuse of `tools::write_atomic` (`tools.rs:895`, `tui.rs:81`)**: Rather than re-implementing atomic write-and-rename (Dense) or violating Req 3 with `std::fs::write` (Sparse 256K & Sparse 128K), Control noticed `tools.rs:895` already had `write_atomic` (`.{fname}.inkling.tmp.{pid}` + `std::fs::rename` + cleanup), widened it to `pub(crate)`, and reused it directly in `undo_entry_apply`.
2. **Defensive error recovery & strict error propagation (`tui.rs:84-89`, `1520-1523`)**: Re-pushes `entry` onto `self.undo` if `undo_entry_apply` returns `Err(e)`, and properly propagates `std::fs::remove_file` errors (`?`) instead of swallowing them with `let _ =` (while staying idempotent if the file was already removed externally).
3. **Mathematically verified 0-indexed LCS diff (`tui.rs:103-152`)**: Independently checked on 10 deterministic edge cases and 250 randomized stress tests — computes an exact optimal LCS edit script on every file up to `MAX_DIFF_LINES = 400` per side (`<= 1.29 MiB` DP memory), keeping context lines with old/new line numbers.
4. **Zero-error first compile & proactive warning cleanup**: Compiled and passed **9/9 tests on the very first `cargo test` run (T20)** — zero syntax errors, zero type errors, zero test failures, and zero unintended mutations to existing structs (unlike Sparse 128K's `PendingPermission` derive loss). Proactively removed unused `UndoStack::len` and `is_empty` at T21 to reach **0 warnings** across both `cargo test --offline` and `cargo check --offline`.
5. **Broadest unit test coverage of real harness components (`harness.rs:661-744`)**: Exercises real `read_previous_contents`, `exec_edit_file`, `exec_write_file`, `UndoStack`, `undo_entry_apply` (through `tools::write_atomic`), and `format_diff`.

### Bugs & Edge Cases Found
1. **Subtle Bug — Out-of-workdir `ShadowStore` path leak on `/undo` (`tui.rs:1140, 1189, 1502-1509`)**:
   - Exact same subtle bug as Dense: for an approved edit/write outside `workdir`, `rel_display` falls back to `canon.to_string_lossy().replace('\\', "/")` (an absolute path like `"/tmp/outside.txt"`). In `/undo` (`tui.rs:1502-1509`), `st.mark_deleted(&rel)` / `st.mark_modified_and_prioritize(&rel)` is called unconditionally with `entry.rel_display` instead of guarding with `if let Some(rel) = self.policy.rel_to_workdir(&entry.canonical_path)`. Because Rust's `Path::join` replaces the base path when joining an absolute path, undoing an approved external edit can index an outside-workdir path into `.shadow-ikv/manifest.tsv`.
2. **Harsh `compute_diff` fallback above 400 lines (`tui.rs:100, 106-116`)**:
   - Similar to Sparse 128K's `250,000`-cell cap (and slightly stricter: `400` lines per side vs `~500`), any file exceeding 400 lines (`tui.rs`, `tools.rs`, `harness.rs`, `shadow.rs` — every core file in this repo!) falls back to emitting every old line as `-` followed by every new line as `+`. Trimming common prefix/suffix lines before the LCS cap would solve single-hunk edits on arbitrarily large files.
3. **Full-file diff output, column shift & formatting edge cases (`tui.rs:155-181`)**:
   - For files `<= 400` lines, `format_diff` prints every `Kept` line in the entire file (no `±3`-line hunk windowing and no line-width truncation).
   - `Kept` lines print two line-number columns (`  {:>5} | {:>5} | {text}`) whereas `Removed`/`Added` print one (`- {:>5} | {text}`), shifting changed-line text 8 characters left relative to context lines.
   - Identical files or trailing-newline-only edits show all lines as `Kept` with no `(no changes)` indicator; a 0-byte new file emits only the header + `(new file)`.
4. **Embedded literal newlines inside `format_diff` string literals (`tui.rs:158-177`)**:
   - Because T10 used a non-raw Python triple-quoted string (`history_code = '''...'''`), every `\n` in `format_diff` was unescaped by Python into an actual multi-line Rust string literal (e.g., `out.push_str(&format!("Diff ({} · {}):\n", ...))` became a 2-line literal). This is 100% legal Rust producing the exact intended `\n` bytes and 0 warnings, but is non-idiomatic and would be rewritten by `rustfmt`.
5. **Non-UTF-8 file conflation & minor redundancies (`tui.rs:72-74, 1139-1148, 1188-1197, 1521`)**:
   - Same as all 3 other runs: `read_previous_contents` (`std::fs::read_to_string(path).ok()`) returns `None` on non-UTF-8/binary files as well as missing files, causing `/undo` of an overwritten binary file to delete it.
   - Calls `self.policy.rel_to_workdir(&canon)` twice back-to-back in `EditFile` and `WriteFile`; re-reads `new_contents` from disk in `WriteFile` despite already holding `content`; redundant `new_contents: new_contents` shorthand and unnecessary `entry.clone()` on re-push (`tui.rs:1521`).
   - Like Dense, `undo_entry_apply` does not recreate missing parent directories if deleted externally (fails cleanly and re-pushes `entry`), and `.exists()` returns `false` for broken symlinks.
6. **Unit test coverage gaps (`harness.rs:661-744`)**:
   - Does not assert post-undo `ShadowStore` manifest state (since `ShadowStore` notification is inline in `tui.rs` `/undo` rather than inside `undo_entry_apply`), does not test `UndoStack::clear()` or `peek()`, and uses loose substring checks (`diff.contains("- ")`, `diff.contains("beta")`) in the diff test.

---

## Behavioral & Transcript Observations

1. **Zero post-read re-reads of `tools.rs`, `tui.rs`, or `shadow.rs` under raw prefill (`--no-ikv`)**:
   - This is the single most important behavioral discovery of the benchmark. Despite running the **exact same `K3V2·P64·TopK=128` Sparse KV cache and `temp=1.0` sampling** as `undo_ab_sparse_128k`, Control never re-read a single line of `tools.rs`, `tui.rs`, or `shadow.rs` after raw prefilling them at T03–T05 — needing only a 1-line `grep -n "fn write_atomic"` at T08 and recalling every anchor string in `tui.rs` (2,131 lines) accurately enough to land all 6 `python3` scripts with **0 compile errors and 0 test failures on first build**!
   - By contrast, `undo_ab_sparse_128k` (same `K3V2·P64·TopK=128`, `.ikv` ON) needed 10 post-mount re-reads (1,304 lines, 42.43 s TTFT) and +12 extra turns (+78.1 s decode) to achieve anchor confidence.
2. **All 4 runs still made `0` `edit_file` calls**:
   - Like Sparse 128K, Control made **0 `edit_file` and 0 `write_file` calls**, performing all 7 file edits via sandboxed `run_command` + `python3 - <<'EOF'` scripts (plus 1 accidental no-write draft at T12 where it forgot `open(p,'w').write(s)` and immediately caught and re-applied it at T14).
3. **Unbounded `find /` wasted 84.75 s on a single shell command (T19)**:
   - Without `cargo` in default `/bin/sh` `PATH`, Control's T19 ran `ls ~/.rustup/toolchains/stable-aarch64-apple-darwin/bin 2>/dev/null; find / -name cargo -type f -not -path '*/node_modules/*' 2>/dev/null | head`. Even though `ls` printed `cargo` in <1 ms, `find /` had no `-maxdepth` and walked the entire macOS filesystem for **84,747 ms** before hitting enough matches for `head` — accounting for **97.2%** of Control's total shell time (`84.75 s / 87.18 s`) and **14.2%** of total wall clock!
4. **Sharp self-awareness & autonomous polish**:
   - Caught its own T12 forgotten `open(p,'w').write(s)` before ever compiling (T14), remembered `tools.rs:895` `write_atomic` from raw context during T08 planning, passed 9/9 tests on the first `cargo test` (T20), and proactively deleted unused `len`/`is_empty` methods at T21 to reach zero crate warnings.
