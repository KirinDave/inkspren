# Edit History & Undo Benchmark — 4-Way Comparison (Dense 128K + `.ikv` vs. Control Sparse 128K `--no-ikv` vs. Sparse 128K + `.ikv` vs. Sparse 256K + `.ikv`)

Four-way audit comparing Inkling 2 Mini (`Inkling-2-Mini-Q4_K_M`, `effort = 0.1`) on the exact same multi-file Rust TUI harness coding task (seeded baseline `inkling-ikv@9428f91`) across four KV-cache and `.ikv` cartridge configurations:

- **Dense 128K + `.ikv`** (`undo_ab_dense`): **Dense FP16 128K** (`ctx = 128,000`, `.ikv` ON, `temp = 0.0`, Seatbelt OFF) — [`REPORT.md`](./undo_ab_dense/REPORT.md), [`dense.patch`](./undo_ab_dense/dense.patch), [`transcript.md`](./undo_ab_dense/transcript.md)
- **Control (`--no-ikv`)** (`undo_ab_control`): **Kv256k-Sparse 128K (`K3V2·P64·TopK=128`)** (`ctx = 131,072`, **`--no-ikv` raw prefill**, `temp = 1.0`, Seatbelt ON) — [`REPORT.md`](./undo_ab_control/REPORT.md), [`control.patch`](./undo_ab_control/control.patch), [`transcript.md`](./undo_ab_control/transcript.md)
- **Sparse 128K + `.ikv`** (`undo_ab_sparse_128k`): **Kv256k-Sparse 128K (`K3V2·P64·TopK=128`)** (`ctx = 131,072`, **`.ikv` ON**, `temp = 1.0`, Seatbelt ON) — [`REPORT.md`](./undo_ab_sparse_128k/REPORT.md), [`sparse_128k.patch`](./undo_ab_sparse_128k/sparse_128k.patch), [`transcript.md`](./undo_ab_sparse_128k/transcript.md)
- **Sparse 256K + `.ikv`** (`undo_ab_sparse`): **Kv256k-Sparse 256K (`K3V2·P128·TopK=64`)** (`ctx = 262,144`, **`.ikv` ON**, `temp = 1.0`, Seatbelt ON) — [`REPORT.md`](./undo_ab_sparse/REPORT.md), [`sparse.patch`](./undo_ab_sparse/sparse.patch), [`transcript.md`](./undo_ab_sparse/transcript.md)

---

## Executive Summary — Four Decisive Findings

Adding the **Control (`--no-ikv` raw prefill)** run on the exact same **`SPARSE 131.1K (K3V2·P64·TopK=128)`** backend + `temp=1.0` + Seatbelt sandbox creates **two clean, single-variable ablations** (`Control --no-ikv` vs. `Sparse 128K + .ikv` for `.ikv` impact, and `Sparse 128K + .ikv` vs. `Sparse 256K + .ikv` for `P=64·TopK=128` vs. `P=128·TopK=64`) and resolves every open question from the earlier 3-way study:

1. **`.ikv` cartridge stitching slashes per-file ingestion latency by `~60×` (`94.52 s` saved on 3 files!) and cuts total session TTFT nearly in half (`-48.8%`)**:
   - On the exact same 3 files (`tools.rs` 13.2K + `tui.rs` 25.9K + `shadow.rs` 7.2K = **46,423 tokens**) under identical `SPARSE 131.1K (P64·K128)`:
     - **Control (`--no-ikv` raw prefill)**: **`96.13 s`** of GPU prefill (`~483 tok/s`; peaking at **`53.74 s`** for `tui.rs` alone!).
     - **Sparse 128K + `.ikv`**: **`0.49 s` stitch + `1.11 s` TTFT = `1.60 s`** total — **`59.9×` faster end-to-end (`195.9×` faster stitch-only)**, saving **`94.52 s`** immediately!
   - Across the entire session, `.ikv` cut total TTFT from **`125.93 s`** (Control) to **`64.43 s`** (Sparse 128K + `.ikv`, **`-48.8%` / `-61.50 s`**, or **`-60.89 s`** net of `0.61 s` stitch time) and beat Control's wall clock (**`~548 s`** vs **`~599 s`**, **-8.5%** — though Control's wall clock carried an **`84.75 s`** unbounded `find /` shell anomaly at T19!).
2. **THE BOMBSHELL DIAGNOSTIC — Raw-prefilled `K3V2·P64·TopK=128` (Control) needed ZERO re-reads, FEWEST turns (`22`), LESS GPU-only time (`510.4 s` vs `527.6 s`), and scored a PERFECT `6/6 PASS` even at `temp = 1.0`!**
   - This **refutes** the hypothesis that `K3V2` quantization itself or `temp = 1.0` prevented sharp verbatim recall and 6/6 coding discipline:
     - **Control (`--no-ikv`, `K3V2·P64·TopK=128`, `temp = 1.0`)**: after raw-prefilling `tools.rs`/`tui.rs`/`shadow.rs`, it made **0 lines of re-reads** of those 3 files, finished in **22 turns** (beating even Dense's 23 turns!), compiled and passed **9/9 tests on the very first `cargo test`** (0 compile errors, 0 test failures, 0 warnings on both `test` and `check`), cleanly reused `tools::write_atomic` for atomic `/undo`, and achieved **`6/6 PASS`**.
     - **Sparse 128K + `.ikv` (identical `K3V2·P64·TopK=128`, `temp = 1.0`)**: saved **`94.52 s`** upfront via `.ikv`, but then gave back **`42.43 s`** in 10 post-mount re-reads (`1,304 lines`) + **`78.11 s`** in 12 extra decode turns (`+2,038` gen tok) — ending **`+17.22 s` (+3.4%) slower in GPU-only time** (`527.61 s` vs `510.39 s`) and dropping from `6/6` to `5/6`!
   - **Root-cause pinpointed**: The fidelity gap between Sparse + `.ikv` and raw prefill is **NOT `K3V2` quantization alone** — it is specifically **`.ikv` standalone-compilation / stitching fidelity under K3V2 Sparse KV** (contrasting with Dense FP16 + `.ikv`, which needed only 111 re-read lines and finished in **`287.8 s` GPU-only** — `1.77×` faster than Control and `1.83×` faster than Sparse 128K + `.ikv`!).
3. **Fix #1 (`P=64·TopK=128` vs. `P=128·TopK=64`) remains a massive, clean win among `.ikv` Sparse configs (-21% compute / -24% wall clock / -35% turns / 0 attribution blur / -1.0% decode)**:
   - Under `P=128·TopK=64` (Sparse 256K), coarse 128-token pages caused **T09 cross-file attribution blur** (`harness.rs` vs `shadow.rs`), triggering a 2,689-line `sed` storm (70.28 s TTFT, 52 turns, 680.2 s GPU-only, 4/6 rubric).
   - Switching to `P=64·TopK=128` (Sparse 128K) eliminated attribution blur and duplicate `.ikv` reads completely, cutting turns `-34.6%`, TTFT `-31.6%`, GPU-only time `-22.4%`, and raising code quality from `4/6` → `5/6` (0 warnings) at only **-1.0% decode cost** (`30.03` vs `30.34 tok/s`).
4. **Code Quality Ranking Across All 4 Runs**:
   - **Tied 1st (`6/6 PASS`, 0 warnings)**: **Dense 128K + `.ikv`** and **Control (`--no-ikv`, Sparse 128K)** — both deliver atomic `/undo`, defensive error re-push, propagated `remove_file` errors, and 0 warnings across `cargo check` and `cargo test`. Control actually edges out Dense on **DRY `tools::write_atomic` reuse**, **verified multi-hunk LCS diff** (for files `<= 400` L), and **real `exec_edit_file`/`exec_write_file` unit tests**, while Dense edges out Control on **>400-line diff usability** (prefix/suffix trim vs full-file dump) and clean source formatting (no embedded literal newlines). Both share the exact same subtle out-of-workdir `ShadowStore` path leak.
   - **3rd (`5 PASS / 1 PARTIAL`, 0 warnings)**: **Sparse 128K + `.ikv`** — verified 0-indexed LCS diff + strong unit tests + 0 warnings, held back by non-atomic `std::fs::write` `/undo` (+ lost snap / swallowed `remove_file`) and accidental loss of `Debug` on `PendingPermission`.
   - **4th (`4 PASS / 2 PARTIAL`, 1 `check` warning)**: **Sparse 256K + `.ikv`** — broken 1-idx/0-idx LCS traceback, unbounded $O(nm)$ diff, non-atomic `/undo`, and `dead_code` warning on `History::is_empty`.

---

## Experimental Matrix & Clean Ablation Pairs

| Variable | Dense 128K + `.ikv` (`undo_ab_dense`) | Control `--no-ikv` (`undo_ab_control`) | Sparse 128K + `.ikv` (`undo_ab_sparse_128k`) | Sparse 256K + `.ikv` (`undo_ab_sparse`) |
|---|---|---|---|---|
| **KV Backend & Paging** | `DENSE 128.0K` (FP16 exact) | `SPARSE 131.1K (K3V2·P64·TopK=128)` | `SPARSE 131.1K (K3V2·P64·TopK=128)` | `SPARSE 262.1K (K3V2·P128·TopK=64)` |
| **Attn Cap (`P × TopK`)** | Full dense (`128,000`) | `64 × 128 = 8,192` tok (`131,072`) | `64 × 128 = 8,192` tok (`131,072`) | `128 × 64 = 8,192` tok (`262,144`) |
| **`.ikv` Cartridge Stitching** | **ON** (5 hits, 62.4K tok) | **OFF (`--no-ikv`, raw prefill)** | **ON** (4 hits, 55.2K tok) | **ON** (5 hits, 62.4K tok) |
| **Sampling** | **`temp = 0.0` (greedy)** | `temp = 1.0`, `top_p = 0.95`, `top_k = 64` | `temp = 1.0`, `top_p = 0.95`, `top_k = 64` | `temp = 1.0`, `top_p = 0.95`, `top_k = 64` |
| **Command Sandbox** | **OFF** (15 modals, ~48 s) | **Seatbelt ON** (0 modals, 21/21 auto) | **Seatbelt ON** (0 modals, 33/33 auto) | **Seatbelt ON** (0 modals, 51/51 auto) |
| **Workspace & Prompt** | `inkling-ikv@9428f91`, verbatim | Identical | Identical | Identical |

> **Two clean controlled ablations inside this 4-way dataset (all N=1)**:
> 1. **Ablation A (`.ikv` ON vs. OFF)**: **Control (`--no-ikv`) vs. Sparse 128K + `.ikv`** — 100% matched (`P=64·TopK=128`, 128K ctx, `temp=1.0`, Seatbelt ON), isolating `.ikv` cartridge stitching vs. raw sequential prefill.
> 2. **Ablation B (Paging Granularity)**: **Sparse 256K + `.ikv` (`P128·K64`) vs. Sparse 128K + `.ikv` (`P64·K128`)** — 100% matched (`.ikv` ON, `temp=1.0`, Seatbelt ON, `8,192`-tok cap), isolating finer 64-token paging.
> 3. Comparisons against **Dense 128K + `.ikv`** retain the `temp=0.0` vs `temp=1.0` and Seatbelt OFF vs ON confounders.

---

## 4-Way Performance, `.ikv` Savings & KV Scaling Metrics

| Metric | Dense 128K + `.ikv` | Control (`--no-ikv`) | Sparse 128K + `.ikv` | Sparse 256K + `.ikv` | Ablation A (`.ikv` vs `--no-ikv`) | Ablation B (`P64` vs `P128`) |
|---|---:|---:|---:|---:|---:|---:|
| **Transcript Size** | 41,005 B / 787 L | 60,524 B / 1,362 L | 66,243 B / 1,338 L | 73,474 B / 1,201 L | +9.4% bytes | -9.8% bytes |
| **Model Turns** | 23 (22+1) | **22 (21+1)** | 34 (33+1) | 52 (51+1) | **+54.5%** (+12 turns) | **-34.6%** (-18 turns) |
| **Total Generated Tokens** | **9,710** (422.2/t) | 11,852 (538.7/t) | 13,890 (408.5/t) | 17,758 (341.5/t) | +17.2% (+2,038 tok) | **-21.8%** (-3,868 tok) |
| **Peak Single-Turn Gen** | 2,702 (T06) | 2,571 (T08) | **2,277** (T19) | 3,441 (T19) | -11.4% | **-33.8%** |
| **Thinking Blocks / Chars** | **12 / 8,061** | 14 / 11,538 | 22 / 17,902 | 32 / 25,117 | +57.1% / +55.2% | -31.3% / -28.7% |
| **TTFT — Sum** | **13.98 s** | 125.93 s | **64.43 s** | 94.24 s | **-48.8% (-61.50 s!)** | **-31.6%** (-29.81 s) |
| **TTFT — Min / Med / Mean / Max (ms)** | 127 / 422 / 608 / **2,129** | 152 / **306** / 5,724 / **53,738** | 165 / 479 / 1,895 / 17,414 | 144 / 755 / 1,812 / 10,835 | Mean **-66.9%**; Max **-67.6%** | Med **-36.6%**; Max +60.7% |
| **3-File Ingestion (`tools`+`tui`+`shadow`)** | ~1.5 s (`.ikv`) | **96.13 s** (raw, 483 tok/s) | **1.60 s** (0.49 s + 1.11 s) | **1.66 s** (0.51 s + 1.15 s) | **59.9× faster (-94.52 s!)** | -3.6% |
| **Decode — Start (T01)** | **59.3 tok/s** | 43.1 tok/s | 43.8 tok/s | 42.3 tok/s | +1.6% | +3.5% |
| **Decode — Post-TopK Cap (T04)** | ~55 tok/s | 32.9 tok/s | 32.5 tok/s | 32.6 tok/s | -1.2% (matched) | -0.3% (matched) |
| **Decode — Post-Reads / Mounts** | 38.4 (T05) | 31.1 (T06) | 31.5 (T06) / 29.5 (T13) | 31.7 (T08) | +1.3% (at T06) | -0.6% |
| **Decode — Final Turn** | **33.3 tok/s** (~75K) | 30.8 tok/s (~65–70K) | 29.8 tok/s (~90K+) | 30.2 tok/s (~110K+) | -3.2% (deeper ctx) | -1.3% |
| **Decode — Start → End Drift** | -43.8% | **-28.5%** | -32.0% | -28.6% | -3.5 pp | -3.4 pp |
| **Decode — Post-TopK Drift** | -13.3% (post-62K) | **-6.4%** (T04→T22) | -8.3% (T04→T34) | -7.4% (T04→T52) | -1.9 pp (both O(1)) | +0.9 pp |
| **Decode — Token-Weighted Avg** | **35.58 tok/s** | 30.83 tok/s | 30.03 tok/s | 30.34 tok/s | -2.6% | -1.0% |
| **Est. GPU Decode Time** | **272.87 s** | 384.46 s | 462.57 s | 585.25 s | **+20.3%** (+78.11 s) | **-21.0%** (-122.68 s) |
| **`.ikv` Hits (Unique) / Stitch Time** | 5 (4) / 978.3 ms | **0 (OFF)** / 0 ms | **4 (4, 0 dup)** / **613.5 ms** | 5 (4) / 737.2 ms | +0.61 s (89.9K tok/s) | -16.8% ms (+6.1% tok/s) |
| **Cross-File Attribution Blur** | **None** | **None** | **None** | **Severe (T09)** | Both clean | **100% eliminated** |
| **Post-Read Re-Reads (already-read files)** | 111 L (`2.13 s` TTFT) | **0 L (`0.00 s` TTFT!)** | 1,304 L (`42.43 s` TTFT) | 2,689 L (`70.28 s` TTFT) | **+1,304 L (+42.43 s!)** | **-51.5%** (`-39.6%` TTFT) |
| **Est. GPU-Only Time (`TTFT+Dec+.ikv`)** | **287.82 s** (`4m 48s`) | **510.39 s** (`8m 30s`) | 527.61 s (`8m 48s`) | 680.23 s (`11m 20s`) | **+3.4% (+17.22 s)\*** | **-22.4%** (-152.62 s) |
| **Shell Exec Time (cmds)** | **4.75 s** (15) | **87.18 s** (18; `84.75 s` `find /`) | 13.45 s (22; `10.64 s` `find`) | 5.83 s (43) | **-84.6%** (-73.73 s) | +130.7% |
| **Est. Pure Compute Time** | **292.57 s** (`4m 53s`) | 597.56 s (`9m 58s`)\*\* | **541.05 s** (`9m 1s`) | 686.06 s (`11m 26s`) | -9.5% (-56.51 s)\*\* | **-21.1%** (-145.01 s) |
| **Wall Clock Time** | **341 s** (`5m 41s`, 15 modals) | ~599 s (`~9m 59s`, 0 modals)\*\* | **~548 s** (`~9m 8s`, 0 modals) | ~719 s (`~12m 0s`, 0 modals) | **-8.5% (~51 s faster)\*\*** | **-23.8%** (~171 s saved) |

*\*Why Sparse 128K + `.ikv` was 17.22 s slower in GPU-only time despite saving 94.52 s on the 3 initial file reads: it gave back `42.43 s` in post-mount re-read TTFT + `78.11 s` in extra decode tokens across 12 extra turns (`-94.52 + 42.43 + 78.11 - 8.80 other ≈ +17.22 s`).*
*\*\*Control's wall clock (~599 s) and pure compute (597.56 s) include an **84.75 s** unbounded `find /` shell anomaly at T19 (`~514 s` wall clock / `512.82 s` pure compute excluding that outlier — vs `~537 s` wall clock / `530.42 s` pure compute for Sparse 128K excluding its `10.64 s` `find /` hunt).*

### Time Budget Decomposition Across All 4 Runs

```text
Run                        TTFT     Decode    .ikv    GPU-Only    Shell    Pure Compute   Wall Clock
──────────────────────────────────────────────────────────────────────────────────────────────────────
Dense 128K + .ikv         13.98 s   272.87 s  0.98 s  287.82 s    4.75 s     292.57 s      341 s (15 modals)
Control (--no-ikv)       125.93 s   384.46 s  0.00 s  510.39 s   87.18 s*    597.56 s*    ~599 s* (~514 s ex-find)
Sparse 128K + .ikv        64.43 s   462.57 s  0.61 s  527.61 s   13.45 s     541.05 s     ~548 s  (~537 s ex-find)
Sparse 256K + .ikv        94.24 s   585.25 s  0.74 s  680.23 s    5.83 s     686.06 s     ~719 s
```

*`84.75 s` of Control's `87.18 s` shell time was a single unbounded `find /` at T19.*

### KV Scaling Progression Across Context Depth

```text
Context Depth      Dense 128K + .ikv   Control (--no-ikv)     Sparse 128K + .ikv     Sparse 256K + .ikv
                                       (P64·K128, raw)        (P64·K128, .ikv)       (P128·K64, .ikv)
────────────────────────────────────────────────────────────────────────────────────────────────────────
  ~1K  (start)     59.3 tok/s          43.1 tok/s             43.8 tok/s             42.3 tok/s
  ~9K  (TopK cap)  ~55  tok/s          32.9 tok/s             32.5 tok/s             32.6 tok/s
 ~44K  (+2-3 files)40.0 tok/s          32.1 tok/s             32.0 tok/s             32.6 tok/s
 ~52-63K (reads)   38.4 tok/s          31.1 tok/s             31.5 tok/s             31.7 tok/s
 ~65-75K           33.3 tok/s (end)    30.8 tok/s (end)       ~30.0 tok/s            ~31.5 tok/s
 ~90K+             ~28-30 (extrap.)    ~30.0 (extrap.)        29.8 tok/s (end)       ~30.3 tok/s
~110K+             ~25-27 (extrap.)    ~29.8 (extrap.)        ~29.8 (extrap.)        30.2 tok/s (end)
 128K+             WINDOW FULL         WINDOW FULL (131.1K)   WINDOW FULL (131.1K)   ~29-30 tok/s (262.1K)
```

---

## Tool Usage, Behavioral Stability & Execution Efficiency

| Dimension | Dense 128K + `.ikv` | Control (`--no-ikv`) | Sparse 128K + `.ikv` | Sparse 256K + `.ikv` |
|---|---:|---:|---:|---:|
| **Total Tool Calls** | 24 | **21** | 33 | 51 |
| `read_file` (`.ikv` / raw) | 6 (5 `.ikv` + 1 raw) | **3 (0 `.ikv` + 3 raw)** | 8 (4 `.ikv` + 4 raw) | 5 (5 `.ikv` + 0 raw) |
| `list_files` | 1 | 0 | 0 | 0 |
| `search_files` | 1 | 0 | 3 | 2 |
| `write_file` | 1 (`history.rs`) | **0** (inline in `tui.rs`) | **0** (inline in `tui.rs`) | 1 (`history.rs`) |
| `edit_file` | **0** | **0** | **0** | **0** |
| `delete_file` | 0 | 0 | 0 | 0 |
| `run_command` | **15** | 18 (all sandboxed) | 22 (all sandboxed) | 43 (all sandboxed) |
| — `python3` patching scripts | 9 (4 w/ `cargo test`) | 8\* (1 w/ `cargo test`) | **6** (2 w/ `cargo test`) | 12 (4 w/ `cargo test`) |
| — `sed -n` file reads (lines) | **0** (0 L) | **2** (397 L unseen\*\*) | 6 (605 L re-reads) | 15 (2,629 L re-reads) |
| — `grep` inspections | 2 | **1** (`write_atomic`) | 2 | 3 |
| — `ls`/`wc`/`cat`/`head`/`tail` | 0 | 2 | 2 | 4 |
| — `cargo`/PATH discovery cmds | 3 (2.87 s) | 4 (**84.82 s** `find /`) | 4 (10.64 s `find /`) | 6 (3.01 s) |
| — standalone `cargo test` cmds | 1 (0.44 s) | 1 (1.65 s — **1st-try pass!**) | 2 (1.23 s) | 3 (0.72 s) |
| **Compile / Test Failure Cycles** | 3 (T19–T21) | **0 (9/9 PASS on T20!)** | 2 (T27, T29 derive) | 3 (T45, T47, T49) |
| **Permission Approvals** | 9 auto + **15 modals** | **21 auto** + 0 modals | **33 auto** + 0 modals | **51 auto** + 0 modals |
| **Non-zero Shell Exits / Tool `✕`** | 0 / 0 | 1 (T17 PATH) / 0 | 1 (T24 PATH) / 0 | 0 / 0 |

*\*Includes 1 accidental no-write draft at T12 that Control caught and re-applied at T14.*
*\*\*Control's 2 `sed` calls read `permissions.rs` (1–120, never read before) and `harness.rs` tail (380–656, truncated by T01 `cat`) — **0 lines** were re-reads of `tools.rs`, `tui.rs`, or `shadow.rs`.*

### Key Behavioral Insights Across All 4 Runs

1. **Raw prefill (`--no-ikv`) vs. Sparse `.ikv` reveals a verbatim-anchoring fidelity gap specific to Sparse `.ikv` stitching**:
   - Control (raw prefill on `K3V2·P64·TopK=128`) ingested `tools.rs`, `tui.rs`, and `shadow.rs` sequentially in full context, and then **never re-read a single line of any of them** — writing all edits with exact anchors in 6 `python3` scripts and compiling **9/9 PASS on the first try** (0 compile errors, 0 test failures).
   - Sparse 128K + `.ikv` (identical `K3V2·P64·TopK=128`) stitched those same files 60× faster via `.ikv`, had zero cross-file attribution blur, yet still pulled **1,304 lines** across 10 raw `read_file`/`sed` calls to verify exact code strings before patching — giving back all 94.5 s of `.ikv` ingestion savings plus 17.2 s more in GPU compute.
   - Meanwhile, **Dense FP16 + `.ikv`** stitched the exact same `.ikv` cartridges and needed only **111 lines** (1 raw slice, `2.13 s` TTFT), proving `.ikv` stitching works with high verbatim fidelity under FP16 Dense KV and isolating the degradation specifically to the **interaction of `.ikv` cartridge stitching + K3V2 Sparse KV** (e.g., standalone per-file KV quantization scales/sinks, RoPE re-offsetting under K3V2, or page-summary scoring of stitched cartridges).
2. **`0 / 129` tool calls across all 4 runs used `edit_file`**:
   - Across Dense (24), Control (21), Sparse 128K (33), and Sparse 256K (51), Inkling 2 Mini invoked **`edit_file` zero times**, using **35 `python3 - <<'EOF'` scripts** via `run_command` instead (bypassing live `.shadow-ikv` invalidation hooks on modified files).
3. **`cargo` PATH discovery hit ALL 4 runs — peaking at an absurd `84.75 s` in Control**:
   - Non-login `/bin/sh` lacked `/opt/homebrew/bin` and `~/.rustup` in `PATH` in 4 out of 4 runs, wasting 3–6 turns in every run and costing `2.87 s` (Dense), `3.01 s` (Sparse 256K), `10.64 s` (Sparse 128K, `find / -maxdepth 8`), and **`84.82 s`** (Control, unbounded `find /`!).

---

## 4-Way Code Quality & Prompt Requirements Comparison

### 6-Point Prompt Requirements Rubric

| # | Requirement | Dense 128K + `.ikv` | Control (`--no-ikv`) | Sparse 128K + `.ikv` | Sparse 256K + `.ikv` | Best |
|---|---|---|---|---|---|---|
| **0** | Zero new external crates | **PASS** | **PASS** | **PASS** | **PASS** | Tie |
| **1** | Snapshot before successful `edit_file`/`write_file`, LIFO stack on `AgentApp`, `/clear` clears it | **PASS (Strong)** | **PASS (Strong)** | **PASS (Minor Gap)**\* | **PASS (Strong)** | Dense / Control / Sparse 256K |
| **2** | `/diff` readable `-`/`+` diff w/ line numbers or context + empty msg | **PASS (Adequate)** (prefix/suffix) | **PASS (Strong)** (verified 0-idx LCS, ≤400 L) | **PASS (Strong)** (verified 0-idx LCS, ≤500 L) | **PARTIAL (Buggy LCS)** | **Sparse 128K / Control** (≤400–500 L) · **Dense** (>500 L) |
| **3** | `/undo` LIFO restore **atomically** / remove new file + `ShadowStore` notify + report | **PASS (Strong)** | **PASS (Strong)** (reuses `write_atomic`!) | **PARTIAL (Non-Atomic)** | **PARTIAL (Non-Atomic)** | **Control & Dense** |
| **4** | Document `/diff` & `/undo` in `/help` | **PASS (Full)** | **PASS (Full)** | **PASS (Full)** | **PASS (Full)** | Tie |
| **5** | CPU-only unit tests in `src/harness.rs` (LIFO edit+new write+empty, diff mod+new) | **PASS (Adequate)** | **PASS (Strong)** (real `exec_*` + `UndoStack`) | **PASS (Strong)** (real `exec_*` + exact diff) | **PASS (Adequate)** | **Control & Sparse 128K** |
| **6** | `cargo test --offline` passes cleanly w/ zero warnings | **PASS (Full)** (0 test / 0 check) | **PASS (Full)** (0 test / 0 check) | **PASS (Full)** (0 test / 0 check) | **PASS w/ Caveat** (0 test / **1 check warn**) | **Dense, Control & Sparse 128K** |
| | **Overall Score** | **6 / 6 PASS** | **6 / 6 PASS** | **5 PASS / 1 PARTIAL** | **4 PASS / 2 PARTIAL** | **Dense & Control tied 1st · Sparse 128K 3rd · Sparse 256K 4th** |

*\*Sparse 128K gates `undo_stack.push(...)` inside `if let Some(rel) = self.policy.rel_to_workdir(&canon)`, silently skipping approved external-file edits/writes.*

### Deep Technical Code Comparison

| Aspect | Dense (`+234/-0`, 3 files) | Control (`+317/-3`, 3 files) | Sparse 128K (`+302/-0`, 2 files) | Sparse 256K (`+253/-0`, 3 files) |
|---|---|---|---|---|
| **Architecture & State** | Standalone `history.rs` free fns + `undo_stack: Vec<EditSnapshot>` (`tui.rs: +49`) | Inline `UndoEntry` + `UndoStack` struct in `tui.rs` (`+225`) + `pub(crate) write_atomic` in `tools.rs` (`+1/-1`) | Inline `pub(crate)` free fns + `EditSnapshot` in `tui.rs` (`+206`, no new file) | Standalone `history.rs` `History` manager struct + `edit_history: History` (`tui.rs: +28`) |
| **Diff Algorithm** | Prefix/suffix trimming. Always correct; multi-hunk edits dump unchanged middle. | **Correct 0-indexed 2D LCS DP** (verified on 250+ random & multi-hunk cases!), capped at `400` L/side (~1.29 MiB). Prints all kept context lines; **>400-line fallback dumps all `-`/`+`**. Embedded literal newlines in `format_diff`. | **Correct 0-indexed 2D LCS DP** (verified on 200+ random cases), capped at `n*m <= 250_000` (~2 MiB), 100-col truncation, changed lines only. **>500-line fallback dumps all `-`/`+`**. | 2D LCS DP. **Broken off-by-one** (1-idx DP / 0-idx traceback corrupts unchanged lines!); unbounded $O(nm)$ (~37 MiB on `tui.rs`), full-file dump. |
| **Atomic Restore (`/undo`)** | **Atomic** custom sibling tmp `.{fname}.undo.tmp.{pid}` + `rename` + cleanup | **Atomic (DRY!)**: reuses `tools::write_atomic` (`.{fname}.inkling.tmp.{pid}` + `rename` + cleanup) | **Non-atomic** `std::fs::write` | **Non-atomic** `std::fs::write` |
| **Error Handling on `/undo`** | **Re-pushes `snap` on `Err`**; propagates `remove_file` error | **Re-pushes `entry` on `Err`**; propagates `remove_file` error (idempotent if missing) | Drops `snap` on write `Err`; ignores `remove_file` error (`let _ =`) | Drops `snap` on write `Err`; ignores `remove_file` error (`let _ =`) |
| **Out-of-Workdir `ShadowStore`** | **Subtle bug**: unconditionally passes `rel_path` to `ShadowStore` | **Subtle bug**: unconditionally passes `rel_display` (absolute canon path) to `ShadowStore` | Skips recording external edits entirely (safe via `tui.rs`, but Req 1 gap) | **Best**: records external edits AND safely skips `ShadowStore` via `rel_opt` |
| **Failed-Edit Exclusion** | Correct (`Ok(...)` only) | Correct (`Ok(...)` only) | Correct (`Ok(...)` only) | Correct (`Ok(...)` only) |
| **Non-UTF-8 / Binary Edge Case** | `read_to_string().ok()` conflation | Same conflation | Same conflation | Same conflation |
| **Side-Effects on Existing Code** | None | None (intentional 1-line `pub(crate)` on `tools::write_atomic`) | Accidentally stripped `Debug` from `PendingPermission` | None |
| **Unit Tests (`harness.rs`)** | 2 tests (`+82` L); raw `std::fs::write` + `Vec`, exact diff asserts | **Broadest API integration** (`+91/-2` L): real `read_previous_contents`, `exec_edit_file`, `exec_write_file`, `UndoStack`, `undo_entry_apply` (`write_atomic`), `format_diff`; loose diff asserts | **Strongest diff asserts** (`+96` L): real `exec_edit_file` & `exec_write_file`, exact diff line asserts; raw `Vec` | 2 tests (`+68` L); exercises `History` API, loose diff asserts missed LCS bug |
| **Compiler Warnings (`inkling-ikv`)** | **0 test / 0 check** | **0 test / 0 check** (self-removed `len`/`is_empty`!) | **0 test / 0 check** | 0 test / **1 `dead_code` (`check`)** |

---

## Overall Conclusions & Engineering Roadmap for `inkling-ikv`

1. **Highest-Priority Investigation — Why does Sparse `.ikv` trigger 1,304 lines of verbatim re-reads when raw-prefilled Sparse (`Control --no-ikv`) needs 0?!**
   - This 4-way matrix delivers a **crystal-clear diagnostic**:
     - `.ikv` itself delivers an extraordinary **`59.9×` ingestion speedup** (`96.13 s → 1.60 s` on `tools.rs`+`tui.rs`+`shadow.rs`, saving **`94.52 s`**!).
     - `K3V2·P64·TopK=128` Sparse KV itself sustains **0 re-reads, 22 turns, 0 compile errors, and `6/6 PASS` even at `temp = 1.0`** when files are raw-prefilled (Control).
     - Dense FP16 + `.ikv` sustains **only 111 re-read lines, 23 turns, `287.8 s` GPU-only, and `6/6 PASS`** with `.ikv` ON.
     - Therefore, the remaining `+17.2 s` GPU-only penalty and `5/6` rubric dip in **Sparse 128K + `.ikv`** comes specifically from **`.ikv` cartridge representation / stitching under K3V2 Sparse KV** (e.g., standalone cartridge KV compiled without conversation prefix / attention sinks, K3V2 quantization noise compounded by RoPE re-offsetting on stitch, or page-summary quality of stitched vs natively prefilled pages).
   - **Prize if solved**: Combining **Sparse 128K + `.ikv`'s `1.60 s` ingestion** with **Control's `0`-re-read / `22`-turn / `384 s` decode trajectory** would drop Sparse 128K GPU-only time from **`527.6 s` → `~415 s`** (beating `--no-ikv` Control by **`~95 s` / `-19%` end-to-end** while matching Control's **`6/6 PASS`** quality!).
2. **Keep `P=64·TopK=128` as the Sparse default (Fix #1 fully validated)**:
   - Finer 64-token paging eliminated `P=128`'s cross-file attribution blur and duplicate mounts for only **-1.0% decode throughput** (`30.03–30.83 tok/s` flat O(1) floor). Testing **`P=64·TopK=128` at 256K** is the natural follow-up once Sparse `.ikv` stitching fidelity matches raw prefill.
3. **`temp = 1.0` + Seatbelt sandbox is NOT a quality blocker**:
   - Control proved that `temp = 1.0` + Seatbelt sandbox achieves **`6/6 PASS`**, atomic `write_atomic` reuse, zero warnings, and 0 interactive modals — while saving ~48 s of manual modal clicks vs Dense's Seatbelt-OFF run. (A matched `temp = 0.0` + Seatbelt ON run across Dense 128K, Control `--no-ikv`, and Sparse 128K + `.ikv` would further remove stochasticity on N=1 comparisons.)
4. **Immediate High-ROI Harness Fixes (Validated Across All 4 Runs)**:
   - **Fix default shell `PATH` in `exec_run_command`** (Priority #1 quick win!): Every single run burned 3–6 turns hunting for `cargo`, wasting `2.87 s` (Dense), `3.01 s` (Sparse 256K), `10.64 s` (Sparse 128K), and **`84.82 s`** (Control's unbounded `find /`!). Inheriting/injecting `~/.cargo/bin`, `/opt/homebrew/bin`, and `rustup` toolchain paths saves up to **~1.4 minutes** of dead wall clock immediately.
   - **Deduplicate `.ikv` mounts in `read_file`**: Prevent re-stitching already-mounted files (wasted 7,246 tok in Dense and Sparse 256K).
   - **Investigate why `edit_file` was used `0 / 129` times across all 4 runs**: Prompt/schema tuning to encourage `edit_file` over `python3` heredocs will preserve live `.shadow-ikv` invalidation hooks and cut edit-turn token volume.
   - **Production merge baseline for the undo feature**: Combine **Control's** `pub(crate) tools::write_atomic` reuse + `UndoStack` + error re-push + real `exec_*` tests with **Dense's** prefix/suffix pre-trimming (before Control/Sparse 128K's verified LCS cap, plus `±3`-line context hunks and clean `\n` escapes) and **Sparse 256K's** `rel_opt` out-of-workdir `ShadowStore` guard.
