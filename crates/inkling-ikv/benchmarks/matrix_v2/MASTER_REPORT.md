# `inkling-ikv` `matrix_v2` Controlled 9-Run Master Benchmark Report

Comprehensive telemetry, ablation, and line-by-line code audit of all **9 controlled runs (`M1`–`M9`)** under [`benchmarks/matrix_v2/`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/), synthesizing Batch 1 ([`BATCH1_AUDIT.md`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/BATCH1_AUDIT.md), `M1`–`M4`), Batch 2 (`M5`–`M9`), and before/after comparisons against the 4 pre-fix baseline runs ([`undo_ab_comparison.md`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/undo_ab_comparison.md)).

- **Model & Task**: `Inkling-2-Mini-Q4_K_M`, `effort = 0.1`, Seatbelt sandbox ON (`workdir-only, no-net`), enriched `PATH` fix ON, verbatim 6-requirement Rust TUI harness edit-history/diff/undo coding prompt on seeded workspace `inkling-ikv@9428f91`.
- **Completion Rate**: **9 / 9 (`100%`)** completed with `rc = 0`, `0` timeouts, `0` test failures, `0` new external crates, and `0` `cargo` PATH/discovery errors across **165 `run_command` invocations**.

---

## 1. Executive Summary & Headline Winners

### Headline Winners

| Category | Winner | Configuration | Key Result |
|---|---|---|---|
| **Fastest Wall Clock & GPU-Only** | **`M3`** | Sparse 128K `KV4`-pool + `K3V2`-`.ikv` + slice | **`366.37 s`** wall / **`364.59 s`** GPU-only — beats Sparse Control `M4` by **`-101.29 s` (-21.7%)**, Dense Control `M2` by **`-35.88 s` (-8.9%)**, and Pre-Fix Sparse 128K by **`-181.6 s` (-33.1%)** *(caveat: `5.0/6` rubric, non-atomic `/undo`)* |
| **Lowest Total TTFT** | **`M9`** | Sparse 128K `KV4`-pool + **`KV4`-`.ikv`** + slice | **`24.93 s`** total TTFT (`469 ms` med / `4.00 s` max) — **`4.50×` faster** than Sparse Control `M4` (`112.19 s`), **`1.59×` faster** than Dense Control `M2` (`39.73 s`), and **0 pre-edit raw re-reads** across 101.4K stitched tokens |
| **Highest Rubric Quality & Cleanest Patch** | **`M9`** | Sparse 128K `KV4`-pool + **`KV4`-`.ikv`** + slice | **`6.0 / 6 PASS`**, **0 `check` / 0 `test` warnings**, standalone `history.rs`, atomic restore + **error rollback** + **external-file `ShadowStore` guard** + `9/9` tests exercising real `exec_*` & `ShadowStore` assertions |
| **Fastest Decode & Fewest Turns** | **`M2`** | Dense 128K Control `--no-ikv` | **`39.44 tok/s`** weighted decode (`62.2 → 37.6`), **`14` turns**, **`402.25 s`** wall *(caveat: `5.5/6`, 1 `check` warn, `23.91 s` max TTFT)* |
| **Best Overall Balance (Production Default)** | **`M9`** *(config)* | `--sparse -c 131072 --kv-bits 4 --pool-bits 4` | Only `.ikv` run combining **perfect `6.0/6` quality**, **zero warnings**, **zero attribution blur**, **zero pre-edit raw re-reads**, and **lowest TTFT (`24.93 s`)**; `KV4`-on-disk `.ikv` adds only `+2–5%` stitch latency (`+14–34 ms`) over `K3V2` despite `+55%` disk footprint |

### Five Decisive Benchmark Findings

1. **The Pre-Fix Sparse + `.ikv` Deficit Is Solved — Sparse + `.ikv` Now Beats Both Sparse Control (`-21.7%`) AND Dense Control (`-8.9%`)**:
   - Before `matrix_v2`, Sparse 128K + `.ikv` (`undo_ab_sparse_128k`, `K3V2`-pool, no `sed`-slicing, broken `PATH`) lost GPU-only time to `--no-ikv` Control (`527.6 s` vs `510.4 s`).
   - With **`KV4`-pool (`--pool-bits 4`) + hybrid `.ikv` `sed`/range-slicing + enriched `PATH`**, `M3` (`366.37 s` wall / `364.59 s` GPU-only) crushed Sparse Control `M4` (`467.66 s` / `465.16 s`) by **`-101.29 s` (-21.7%)** and even beat Dense Control `M2` (`402.25 s` / `399.90 s`) by **`-35.88 s` (-8.9%)** — while cutting total TTFT by **`-74.5%`** (`28.65 s` vs `112.19 s`, **`54×` faster** on the identical 3-file read sequence!).
2. **`KV4` On-Disk `.ikv` (`M9`) Eliminated Cross-File Attribution Blur & Pre-Edit Raw Re-Reads While Delivering the Lowest TTFT (`24.93 s`) and Cleanest `6.0/6` Patch**:
   - Every single `K3V2`-on-disk `.ikv` run that mounted all 4 workspace files (`M1`, `M5`, `M7`, `M8`) exhibited explicit cross-file/file-boundary confusion in its thinking trace — even sequentially (`M7`, `M8`).
   - `M9` (`--kv-bits 4 --pool-bits 4`, native `KV4 → KV4` stitching with zero cross-bitwidth re-quantization) mounted all 4 core files + `worker.rs` (`101,439` tokens in `1.233 s`) with **zero attribution blur**, **zero pre-edit raw re-reads** of `tui.rs`/`tools.rs`/`harness.rs`, first-try exact Python anchor matches on `tui.rs`, **lowest TTFT of all 9 runs (`24.93 s`)**, and a **perfect `6.0/6` zero-warning patch**. Its `+54.9%` larger `.ikv` cartridges (`626.1` vs `404.1 MiB` for the 4 core files) added only **`+14–34 ms` (+2–5%)** stitch latency (`712.0 ms` vs `678.5–698.1 ms`).
3. **256K Sparse (`P=64·K=128·KV4`, `M7`) Is Production-Viable — `-31.9%` Faster Wall Clock and `-65.1%` Lower TTFT Than Pre-Fix 256K (`P=128·K=64·K3V2`)**:
   - Moving 256K Sparse to `P=64·TopK=128·KV4-pool` + slicing cut wall clock from `~719 s` → **`489.54 s` (-229.5 s)**, GPU-only from `680.2 s` → **`486.93 s` (-193.3 s)**, TTFT from `94.24 s` → **`32.89 s` (-61.35 s)**, turns from `52` → **`29` (-44.2%)**, raw re-reads from `2,689 L` → **`~400 L` (-85.1%)**, and raised code quality from `4.0/6` (broken LCS + non-atomic undo) → **`5.5/6`** (atomic undo + binary guard). Doubling context capacity from 128K (`M3`) → 256K (`M7`) cost only **`-6.6%`** weighted decode (`29.09` vs `31.13 tok/s`).
4. **Hybrid `.ikv` `sed`/Range-Slicing Worked Live Across 6 Runs (`25` Slices, `75,473` Tok in `1.210 s`) With Clean EOF vs. Mid-File Physics**:
   - Across `M1`, `M3`, `M6`, `M7`, `M8`, `M9`, slicing stitched **16 `sed` intercepts (`18,468 tok`, `581.0 ms`)** and **9 `read_file` ranges (`57,005 tok`, `629.1 ms`)** at **`62.4K tok/s`** effective throughput.
   - EOF slices ran at **`245–548 ms`** next-turn TTFT (`hit ≈ est`); mid-file slices paid a constant **`~1K`-token right-boundary re-prefill (`1.40–1.48 s` Dense, `2.15–2.44 s` Sparse)** independent of slice size — yielding **`3×–8×` speedups** on 250–650-line reads (`M5` raw `sed` took `6.48–7.10 s` for the same ~250-line `tui.rs` spans!).
5. **Enriched `PATH` Was a 100% Fix, While `--greedy (temp=0)` (`M8`) Hurt Both Speed and Quality**:
   - **0 `find /` searches**, **0 `PATH=` / `which cargo` workarounds**, and **0 `cargo: command not found` errors** across all 165 `run_command` calls in `M1`–`M9` (eliminating up to `84.8 s` of pre-fix dead shell time).
   - `--greedy` (`M8`) finished **`+110.72 s` (+30.2%) slower** than `M3` (`477.09 s` vs `366.37 s`), looped through 5 overlapping `tui.rs` slices (`57.98 s` TTFT, 37 turns), and still deterministically wrote non-atomic `std::fs::write` + 1 `check` warning — scoring the **lowest rubric grade of all 9 runs (`4.5/6`)**.

---

## 2. Complete 9-Run Master Table (`M1`–`M9`)

| Run | Configuration *(all `effort=0.1`, sandbox ON, enriched `PATH`)* | Wall (s) | GPU-Only (s) | TTFT Sum / Med / Max | Est. Decode (s) & Wt tok/s (`start→end`) | Turns | Gen Tok | `.ikv` Hits (`slices`) / Tok / Stitch | Tests (+new) | `check` Warn | Strict Rubric |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **[`M1`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M1_dense_128k_ikv_slice/)** | Dense 128K + `K3V2`-`.ikv` + slice (`temp=1`) | 551.51 | 549.79 | 27.63 s / 301 ms / **3.45 s** | 520.64 s · 31.80 (`60.4→29.9`) | 42 | 16,558 | 10 (`5s`) / 87,574 / 1.516 s | 10/10 (+3) | 1 | **5.5 / 6** |
| **[`M2`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M2_dense_128k_no_ikv/)** | Dense 128K Control `--no-ikv` (`temp=1`) | 402.25 | 399.90 | 39.73 s / **277 ms** / 23.91 s | 360.17 s · **39.44** (`62.2→37.6`) | **14** | 14,206 | 0 (`0s`) / 0 / 0.000 s | 9/9 (+2) | 1 | **5.5 / 6** |
| **[`M3`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M3_sparse_128k_kv4pool_ikv_slice/)** | Sparse 128K `KV4`-pool + `K3V2`-`.ikv` + slice (`temp=1`) | **366.37** | **364.59** | 28.65 s / 917 ms / 8.42 s | **335.36 s** · 31.13 (`45.6→30.9`) | 22 | **10,441** | 4 (`1s`) / 46,703 / 0.578 s | 9/9 (+2) | **0** | **5.0 / 6** *(Req 3 FAIL)* |
| **[`M4`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M4_sparse_128k_kv4pool_no_ikv/)** | Sparse 128K `KV4`-pool Control `--no-ikv` (`temp=1`) | 467.66 | 465.16 | 112.19 s / 985 ms / 53.43 s | 352.97 s · 31.23 (`45.5→30.7`) | 17 | 11,024 | 0 (`0s`) / 0 / 0.000 s | 8/8 (+1) | **0** | **6.0 / 6** |
| **[`M5`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M5_sparse_128k_kv4pool_ikv_noslice/)** | Sparse 128K `KV4`-pool + `K3V2`-`.ikv` `--no-slice-ikv` (`temp=1`) | 747.67 | 744.09 | 39.15 s / 414 ms / 7.10 s | 704.01 s · 30.20 (`45.3→29.7`) | 39 | 21,264 | 6 (`0s`) / 69,663 / 0.936 s | **11/11 (+4)** | 1 | **5.5 / 6** |
| **[`M6`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M6_sparse_128k_k3v2pool_ikv_slice/)** | Sparse 128K `K3V2`-pool *(old)* + `K3V2`-`.ikv` + slice (`temp=1`) | 465.84 | 463.13 | 45.40 s / 1,090 ms / 8.64 s | 417.45 s · 32.03 (`45.0→30.8`) | 30 | 13,372 | 9 (`8s`/`7i`)\* / 21,227 / 0.286 s | 9/9 (+2) | 1 | **5.5 / 6** |
| **[`M7`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M7_sparse_256k_kv4pool_ikv_slice/)** | Sparse **256K** `P64·K128` `KV4`-pool + `K3V2`-`.ikv` + slice (`temp=1`) | 489.54 | 486.93 | 32.89 s / 720 ms / 4.29 s | 453.30 s · 29.09 (`38.8→28.8`) | 29 | 13,185 | 6 (`2s`) / 58,549 / 0.738 s | 9/9 (+2) | 1 | **5.5 / 6** |
| **[`M8`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M8_sparse_128k_kv4pool_ikv_greedy/)** | Sparse 128K `KV4`-pool + `K3V2`-`.ikv` + slice **`--greedy` (`temp=0`)** | 477.09 | 475.14 | 57.98 s / 1,072 ms / 8.76 s | 416.11 s · 28.99 (`39.2→29.3`) | 37 | 12,065 | 11 (`7s`) / 85,559 / 1.052 s | 9/9 (+2) | 1 | **4.5 / 6** *(Req 3 FAIL)* |
| **[`M9`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M9_sparse_128k_kv4disk_kv4pool_ikv_slice/)** | Sparse 128K `KV4`-pool + **`KV4`-`.ikv`** + slice (`temp=1`) | 488.13 | 486.68 | **24.93 s** / 469 ms / 4.00 s | 460.51 s · 29.23 (`45.5→29.3`) | 24 | 13,462 | 7 (`2s`) / 101,439 / 1.233 s | 9/9 (+2) | **0** | **6.0 / 6** |

*\*Note on `M6` slices*: `meta.json` counts `7` intercepted `sed` commands (`slice_intercepts = 7`); T06 chained two `sed` commands with `&&` (`tui.rs:280..=340 && tui.rs:840..=1000`), yielding `8` individual `.ikv HIT` slice stitches + `1` full `read_file` (`tools.rs`) = `9` total `.ikv` hits. All 9 runs had `0` `cargo test` warnings in `inkling-ikv` (all had 1 pre-existing unused `NREL` warning in external `inkling/src/offload.rs:21`).

### Before vs. After Progression (Pre-Fix `undo_ab_*` vs. Post-Fix `matrix_v2`)

| Configuration Family | Pre-Fix Baseline ([`undo_ab_comparison.md`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/undo_ab_comparison.md)) | Post-Fix `matrix_v2` | Wall Δ | GPU-Only Δ | TTFT Δ | Shell Time Δ (`find /` fix) | Rubric Δ |
|---|---|---|---|---:|---:|---:|---:|---|
| **Sparse 128K Control (`--no-ikv`)** | `undo_ab_control` (`K3V2`-pool): `~599 s` wall (`510.4 s` GPU, `125.93 s` TTFT, `87.18 s` shell, `6.0/6`) | **`M4`** (`KV4`-pool): **`467.66 s`** wall (**`465.16 s`** GPU, **`112.19 s`** TTFT, **`1.48 s`** shell, **`6.0/6`**) | **-21.9%** (-131.3 s) | **-8.9%** (-45.2 s) | **-10.9%** (-13.7 s) | **-98.3%** (-85.7 s!) | `6.0 → 6.0` |
| **Sparse 128K + `.ikv` (`K3V2`-disk)** | `undo_ab_sparse_128k` (`K3V2`-pool, no slice): `~548 s` wall (`527.6 s` GPU, `64.43 s` TTFT, `13.45 s` shell, `5.0/6`) | **`M3`** (`KV4`-pool + slice): **`366.37 s`** wall (**`364.59 s`** GPU, **`28.65 s`** TTFT, **`1.71 s`** shell, `5.0/6`) | **-33.1%** (-181.6 s) | **-30.9%** (-163.0 s) | **-55.5%** (-35.8 s) | **-87.3%** (-11.7 s) | `5.0 → 5.0` |
| **Sparse 128K + `.ikv` (`KV4`-disk)** | `undo_ab_sparse_128k` (`K3V2`-pool + `K3V2`-disk): `~548 s` wall (`527.6 s` GPU, `64.43 s` TTFT, `5.0/6`) | **`M9`** (`KV4`-pool + `KV4`-disk + slice): **`488.13 s`** wall (**`486.68 s`** GPU, **`24.93 s`** TTFT, **`1.92 s`** shell, **`6.0/6`**) | **-10.9%** (-59.9 s) | **-7.8%** (-40.9 s) | **-61.3%** (-39.5 s) | **-85.7%** (-11.5 s) | **`5.0 → 6.0`** |
| **Sparse 256K + `.ikv`** | `undo_ab_sparse` (`P128·K64·K3V2`, no slice): `~719 s` wall (`680.2 s` GPU, `94.24 s` TTFT, `52` turns, `4.0/6`) | **`M7`** (`P64·K128·KV4` + slice): **`489.54 s`** wall (**`486.93 s`** GPU, **`32.89 s`** TTFT, **`29` turns**, **`5.5/6`**) | **-31.9%** (-229.5 s) | **-28.4%** (-193.3 s) | **-65.1%** (-61.4 s) | **-57.3%** (-3.3 s) | **`4.0 → 5.5`** |
| **Dense 128K + `.ikv`** | `undo_ab_dense` (`temp=0`, Seatbelt OFF): `341 s` wall (`287.8 s` GPU, `13.98 s` TTFT, `23` turns, `6.0/6`) | **`M1`** (`temp=1`, Seatbelt ON): `551.51 s` wall (`549.79 s` GPU, `27.63 s` TTFT, `42` turns, `5.5/6`)\* | +61.7%\* | +91.0%\* | +97.6%\* | -61.3% (-2.9 s) | `6.0 → 5.5` |

*\*`M1` vs `undo_ab_dense` reflects `temp=1.0` parallel-4-file T01 blur + T02 duplicate `tui.rs` stitch inflating Dense KV to 81K+ tok (`31.80` vs `35.58 tok/s`, `16,558` vs `9,710` gen tok); see Ablation 1 and Section 5.*

---

## 3. Seven Controlled Pairwise Ablation Studies

### Ablation 1: `.ikv` Cartridge Stitching ON vs. Control (`--no-ikv`)

#### 1A. Dense 128K (`M1` vs. `M2`) & Sparse 128K `KV4`-Pool (`M3` & `M9` vs. `M4`)

| Metric | Dense + `.ikv` (`M1`) | Dense `--no-ikv` (`M2`) | Dense Δ (`.ikv` vs ctrl) | Sparse `K3V2`-`.ikv` (`M3`) | Sparse `KV4`-`.ikv` (`M9`) | Sparse `--no-ikv` (`M4`) | Sparse Δ (`M3` vs `M4`) | Sparse Δ (`M9` vs `M4`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Wall Time (s)** | 551.51 | **402.25** | +37.1% (+149.3 s)\* | **366.37** | 488.13 | 467.66 | **-21.7% (-101.3 s)** | +4.4% (+20.5 s) |
| **GPU-Only (s)** | 549.79 | **399.90** | +37.5% (+149.9 s)\* | **364.59** | 486.68 | 465.16 | **-21.6% (-100.6 s)** | +4.6% (+21.5 s) |
| **TTFT Sum (s)** | **27.63** | 39.73 | **-30.5% (-12.1 s)** | 28.65 | **24.93** | 112.19 | **-74.5% (-83.5 s)** | **-77.8% (-87.3 s)** |
| **TTFT Max (s)** | **3.45** | 23.91 | **6.9× faster** | 8.42 | **4.00** | 53.43 | **6.3× faster** | **13.4× faster** |
| **Decode (s) / Wt tok/s** | 520.64 / 31.80 | **360.17 / 39.44** | +44.6% / -19.4%\* | **335.36** / 31.13 | 460.51 / 29.23 | 352.97 / 31.23 | **-5.0%** / -0.3% | +30.5% / -6.4% |
| **Turns / Gen Tok** | 42 / 16,558 | **14 / 14,206** | +28 / +2,352 | 22 / **10,441** | 24 / 13,462 | **17** / 11,024 | +5 / **-583** | +7 / +2,438 |
| **`.ikv` Tok / Stitch (s)** | 87,574 / 1.516 | 0 / 0.000 | +87.6K / +1.52 s | 46,703 / 0.578 | 101,439 / 1.233 | 0 / 0.000 | +46.7K / +0.58 s | +101.4K / +1.23 s |
| **Strict Rubric** | 5.5 / 6 | 5.5 / 6 | Tie | 5.0 / 6 | **6.0 / 6** | **6.0 / 6** | -1.0 | **Tie (6.0/6)** |

- **Sparse 3-file ingestion (`tools.rs` + `tui.rs` + `shadow.rs` = 46,423 tok)**: `M3` took **`1.76 s`** (`0.57 s` stitch + `1.19 s` TTFT) and `M9` took **`1.76 s`** (`0.57 s` stitch + `1.19 s` TTFT) vs. `M4` **`94.57 s`** raw prefill — a **`54×` ingestion speedup (-92.81 s saved upfront!)**.
- **Why `M1` lost wall clock despite `-30.5%` TTFT**: On T01, `M1` stitched all 4 files in parallel (`55.2K tok`), suffered file-boundary confusion (T07–T12), immediately duplicated `tui.rs` on T02 (`+25.9K tok`), and pushed Dense KV past 81K tokens — collapsing Dense decode speed by `-19.4%` (`31.80` vs `39.44 tok/s`) and burning 21 turns (`~256 s`) re-verifying file boundaries.
- **Why `M9` was `+20.5 s` behind `M4` despite saving `87.3 s` TTFT**: `M9` had a duplicate T06 `read_file tui.rs (from line 1)` (`+25.9K tok`) + T08 `worker.rs` (`+19.3K tok`) pushing Sparse ctx past ~115K (`-6.4%` decode) and wrote a standalone `history.rs` + `ShadowStore` tests (`+2,438` gen tok = `+107.5 s` decode). Without that single duplicate `tui.rs` mount, `M9` easily undercuts `M4`.

---

### Ablation 2: `KV4` Pool vs. Old `K3V2` Pool (Double-Quantization Fix) — `M3` vs. `M6`

| Metric | `M3` (`KV4`-pool, `--pool-bits 4`) | `M6` (`K3V2`-pool, `--pool-bits 3`) | Δ (`M3` vs `M6`) | Context: Pre-Fix `undo_ab_sparse_128k` (`K3V2`-pool, no slice) |
|---|---:|---:|---:|---:|
| **Wall Time (s)** | **366.37** | 465.84 | **-21.4% (-99.47 s)** | ~548 |
| **GPU-Only (s)** | **364.59** | 463.13 | **-21.3% (-98.54 s)** | 527.61 |
| **TTFT Sum / Med / Max** | **28.65 s** / **917 ms** / **8.42 s** | 45.40 s / 1,090 ms / 8.64 s | **-36.9% (-16.75 s)** | 64.43 s / 479 ms / 17.41 s |
| **Est. Decode (s) / Wt tok/s** | **335.36 s** / 31.13 (`45.6→30.9`) | 417.45 s / **32.03** (`45.0→30.8`) | **-19.7%** / -2.8% | 462.57 s / 30.03 (`43.8→29.8`) |
| **Turns / Gen Tok** | **22 / 10,441** | 30 / 13,372 | **-26.7% / -21.9%** | 34 / 13,890 |
| **`.ikv` Hits (`slices`) / Tok** | 4 (`1s`) / 46,703 | 9 (`8s`/`7i`) / **21,227** | -5 / +25,476 | 4 (`0s`) / 55,171 |
| **Compile-Error Cycles** | 1 (T20→T21) | **0** (1 warn-cleanup T28) | +1 | 2 |
| **`check` Warnings / Rubric** | **0** / 5.0 / 6 *(non-atomic)* | 1 / **5.5 / 6** *(atomic)* | **-1 warn** / -0.5 | 0 / 5.0 / 6 |

- **Takeaway**: `M3` (`KV4`-pool) beat `M6` (`K3V2`-pool) by **`99.47 s` (-21.4%)** with `-16.75 s` lower TTFT and `-8` fewer turns. Notably, `M6` avoided full-file `tui.rs`/`shadow.rs` mounts entirely — relying on **8 surgical `sed` slices (`7,990 tok` in `103.2 ms`)**, which kept `M6`'s live KV tiny and gave it the **highest weighted Sparse decode speed (`32.03 tok/s`)** — yet paying `~2.25 s` right-boundary TTFT on 7 mid-file slices plus 5 post-edit raw `sed` calls still pushed `M6`'s TTFT to `45.40 s`. Crucially, **`M6` still beat Pre-Fix `undo_ab_sparse_128k` (same `K3V2`-pool!) by `-82 s` wall / `-64.5 s` GPU-only** thanks to the enriched `PATH` fix and hybrid `sed`-slicing.

---

### Ablation 3: `KV4` On-Disk `.ikv` vs. `K3V2` On-Disk `.ikv` — `M9` vs. `M3` (and All `K3V2` `.ikv` Runs)

| Metric | `M9` (`KV4`-disk + `KV4`-pool) | `M3` (`K3V2`-disk + `KV4`-pool) | Δ (`M9` vs `M3`) | All 4-File `K3V2`-`.ikv` Runs (`M1`/`M5`/`M7`/`M8`) |
|---|---:|---:|---:|---:|
| **4-File `.ikv` Disk Size** *(harness+tools+tui+shadow)* | 626.1 MiB | 404.1 MiB | +54.9% (+222.0 MiB) | 404.1 MiB |
| **4-File `.ikv` Stitch Time** *(55,171 tok)* | **712.0 ms** *(~879 MiB/s)* | ~698 ms *(3 files: 570.3 ms)* | **+2.0%–4.9% (+14–34 ms)** | 678.5–762.3 ms |
| **Cross-File Attribution Blur** | **NONE (0)** | **NONE (0)** *(raw `harness.rs`)* | **Tie (clean)** | **4 / 4 HAD BLUR** (`M1`, `M5`, `M7`, `M8`) |
| **Pre-Edit Raw Re-Reads** *(already-mounted core files)* | **0** *(2 post-edit/sig `sed` total)* | 5 raw `sed` | **-100% pre-edit!** | 6–12 raw reads per run |
| **Total TTFT / Med / Max** | **24.93 s / 469 ms / 4.00 s** | 28.65 s / 917 ms / 8.42 s | **-13.0% (-3.72 s)** | 27.63–57.98 s |
| **Wall / GPU-Only (s)** | 488.13 / 486.68 | **366.37 / 364.59** | +33.2% (+121.8 s)\* | 477.09–747.67 s |
| **Decode (s) / Wt tok/s** | 460.51 / 29.23 (`45.5→29.3`) | **335.36 / 31.13** (`45.6→30.9`) | +37.3% / -6.1%\* | 28.99–31.80 tok/s |
| **Turns / Gen Tok** | 24 / 13,462 | **22 / 10,441** | +2 / +3,021 | 29–42 / 12,065–21,264 |
| **Tests / `check` Warn / Strict Rubric** | **9/9 (`ShadowStore`) / 0 / 6.0 / 6** | 9/9 / **0** / 5.0 / 6 | **+1.0 rubric (PERFECT)** | 4.5–5.5 / 6 (all had 1 `check` warn!) |

- **Headline Mechanistic Insight**: Native **`KV4`-disk → `KV4`-pool** stitching (`M9`) eliminates cross-bitwidth dequant/requant noise (`K3V2 → KV4`). On disk, `KV4` costs `+55%` storage (`256.2` vs `165.1 MiB` for `tui.rs`), yet stitching 55.2K tokens costs only **`+14–34 ms`** total — practically free — while eliminating cross-file attribution blur across all 4 core files and enabling **first-try exact multi-hunk Python edits to `tui.rs` (T12–T13) with ZERO pre-edit raw re-reads**!
- *\*Why `M9` trailed `M3` in wall clock*: Purely context/generation trajectory — `M9` redundantly sliced `tui.rs:1..=2131` (T06, `+25.9K tok`) + mounted `worker.rs` (T08, `+19.3K tok`), pushing context past ~115K (`-6.1%` decode), and generated `+3,021` more tokens writing a standalone `history.rs` + `ShadowStore` tests (`+125 s` decode).

---

### Ablation 4: Hybrid `sed`/Range-Slicing ON vs. OFF — `M3` vs. `M5` + All 6 Slicing-Enabled Runs

#### 4A. Direct Ablation (`M3` Slice ON vs. `M5` `--no-slice-ikv`)

| Metric | `M3` (Slice ON) | `M5` (`--no-slice-ikv`) | Δ (`M3` vs `M5`) | Direct Slice Effect vs. Behavioral Variance |
|---|---:|---:|---:|---|
| **Wall Time (s)** | **366.37** | 747.67 | **-51.0% (-381.30 s)** | ~`12–15 s` direct raw-`sed` TTFT tax; ~`365 s` from `M5` decode volume |
| **TTFT Sum / Max** | **28.65 s** / 8.42 s | 39.15 s / **7.10 s** | **-26.8% (-10.50 s)** | `M5` paid `6.48 s` (T09 `sed 1100,1360p`), `3.18 s` (T11 `340,480p`), `7.10 s` (T12 `847,1100p`) raw! |
| **Est. Decode (s) / Wt tok/s** | **335.36 s / 31.13** | 704.01 s / 30.20 | **-52.4%** / +3.1% | `M5` generated `21,264 tok` (+103.7%!) writing `WorkerHandle::stub()` + full `AgentApp` tests + 3 fix cycles |
| **Turns / Raw `sed`/`read` Calls** | **22 / 6** | 39 / 13 | **-43.6% / -53.8%** | `M5` also suffered T03 parallel-2-file blur → 2 duplicate `shadow.rs` stitches (`+14.5K tok`) |
| **Tests / `check` Warn / Rubric** | 9/9 / **0** / 5.0 / 6 | **11/11 (+4)** / 1 / **5.5 / 6** | -2 tests / **-1 warn** / -0.5 | `M5` built the deepest end-to-end `AgentApp` test suite of all 9 runs |

#### 4B. Complete Live Slice Telemetry Across All 6 Slicing-Enabled Runs (`M1`, `M3`, `M6`, `M7`, `M8`, `M9`)

Across all 6 runs with slicing enabled, `.ikv` slicing executed **25 slice stitches** (**16 `sed` intercepts** = `18,468 tok` in `581.0 ms`; **9 `read_file` ranges** = `57,005 tok` in `629.1 ms`; **combined `75,473 tok` in `1.210 s` = `62.4K tok/s`**):

| Run | Turn | Sliced Origin | Est. Tok | `.ikv` HIT Tok | Boundary Gap (`est-hit`) | Read Size | Stitch ms | Next-Turn TTFT | Type |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `M1` | T05 | `sed: src/harness/tools.rs:830..=982` | ~1,922 | 1,983 | -61 | 38.7 MiB | 55.6 ms | **245 ms** | EOF |
| `M1` | T09 | `sed: src/harness.rs:44..=140` | ~1,183 | 131 | 1,052 | 1008 KiB | 3.7 ms | 1,403 ms | Mid (Dense) |
| `M1` | T12 | `sed: src/harness/tui.rs:340..=470` | ~1,410 | 398 | 1,012 | 2.3 MiB | 5.6 ms | 1,426 ms | Mid (Dense) |
| `M1` | T13 | `sed: src/harness/tui.rs:845..=1110` | ~4,010 | 2,550 | 1,460 | 13.1 MiB | 20.9 ms | 1,479 ms | Mid (Dense) |
| `M1` | T20 | `sed: src/harness/tools.rs:880..=982` | ~1,349 | 1,401 | -52 | 35.7 MiB | 302.5 ms | **548 ms** | EOF |
| `M3` | T10 | `sed: src/harness/tui.rs:350..=470` | ~1,314 | 280 | 1,034 | 1.6 MiB | 7.4 ms | 2,153 ms | Mid (Sparse) |
| `M6` | T05 | `sed: src/harness/tui.rs:340..=500` | ~1,715 | 705 | 1,010 | 3.9 MiB | 9.2 ms | 2,154 ms | Mid (Sparse) |
| `M6` | T06 | `sed: tui.rs:280..=340` + `840..=1000` *(2 hits)* | ~3,115 | 719 + 1,139 | 1,257 | 10.1 MiB | 9.3 + 12.5 ms | 2,191 ms | Mid (Compound) |
| `M6` | T07 | `sed: src/harness/tui.rs:1000..=1340` | ~4,762 | 3,288 | 1,474 | 17.1 MiB | 32.8 ms | 2,196 ms | Mid (Sparse) |
| `M6` | T08 | `sed: tui.rs:280..=360` *(+ `1090..=1170` raw)* | ~1,878 | 920 | 958 | 4.9 MiB | 12.4 ms | 2,378 ms | Mid (Compound) |
| `M6` | T09 | `sed: tui.rs:1..=60` *(+ `350..=390` raw)* | ~1,225 | 184 | 1,041 | 1.3 MiB | 7.7 ms | 2,244 ms | Mid (Compound) |
| `M6` | T11 | `sed: src/harness/tui.rs:970..=1070` | ~1,616 | 401 | 1,215 | 2.6 MiB | 8.8 ms | 2,268 ms | Mid (Sparse) |
| `M6` | T16 | `sed: src/harness/tui.rs:847..=965` | ~1,903 | 634 | 1,269 | 3.6 MiB | 10.5 ms | 2,306 ms | Mid (Sparse) |
| `M7` | T10 | `read_file: src/harness/tui.rs:900..=1130` | ~3,370 | 1,949 | 1,421 | 10.5 MiB | 21.5 ms | 2,237 ms | Mid (256K) |
| `M7` | T11 | `read_file: src/harness/tui.rs:1141..=1330` | ~2,865 | 1,429 | 1,436 | 7.5 MiB | 18.0 ms | 2,440 ms | Mid (256K) |
| `M8` | T11 | `read_file: src/harness/tui.rs:1..=500` | ~5,330 | 4,636 | 694 | 24.0 MiB | 43.4 ms | 2,279 ms | Mid (Sparse) |
| `M8` | T12 | `read_file: src/harness/tui.rs:500..=1150` | ~9,063 | 6,841 | 2,222 | 35.4 MiB | 61.5 ms | 2,332 ms | Mid (Sparse) |
| `M8` | T13 | `read_file: src/harness/tui.rs:1150..=1420` | ~3,586 | 2,233 | 1,353 | 11.8 MiB | 24.8 ms | 2,311 ms | Mid (Sparse) |
| `M8` | T14 | `read_file: src/harness/tui.rs:700..=1150` | ~6,207 | 4,491 | 1,716 | 23.3 MiB | 41.0 ms | 2,348 ms | Mid (Sparse) |
| `M8` | T16 | `read_file: src/harness/tui.rs:850..=1110` | ~4,003 | 2,488 | 1,515 | 12.8 MiB | 27.9 ms | 2,344 ms | Mid (Sparse) |
| `M8` | T19 | `sed: src/harness/tools.rs:780..=982` | ~2,573 | 2,688 | -115 | 42.3 MiB | 67.7 ms | **245 ms** | EOF |
| `M8` | T20 | `read_file: src/harness.rs:150..=656` | ~7,008 | 7,011 | -3 | 64.2 MiB | 106.7 ms | **273 ms** | EOF |
| `M9` | T06 | `read_file: src/harness/tui.rs:1..=2131` | ~26,004 | 25,927 | 77 | 252.5 MiB | 284.3 ms | **446 ms** | EOF (`KV4`) |
| `M9` | T09 | `sed: src/harness/worker.rs:1..=200` | ~1,951 | 1,047 | 904 | 8.8 MiB | 14.4 ms | 2,373 ms | Mid (`KV4`) |

- **Consistent Hybrid-Slicing Signature**:
  - **5 / 5 EOF slices**: `hit_tok ≈ est_tok`, **`245–548 ms`** next-turn TTFT — e.g., `M8` T20 (`harness.rs:150..=656`, `7,011 tok`) ran in **`0.38 s` total** vs **`~14.5 s`** raw Sparse prefill (**`38×` faster**!).
  - **20 / 20 mid-file slices**: Consistent `~1K`-token right-boundary raw warm-up (`1.40–1.48 s` Dense, `2.15–2.44 s` Sparse) regardless of span size — turning `M8` T12 (`~9,063 tok`) into **`2.39 s`** total vs `~18.8 s` raw (**`7.9×` faster**), and `M6` T07 (`~4,762 tok`) into **`2.23 s`** vs `~9.9 s` raw (**`4.4×` faster**). Only tiny `<1,400`-tok mid-file slices (like `M3` T10 `280` stitched tok) barely break even against raw prefill.

---

### Ablation 5: Sparse 256K (`P=64·K=128·KV4`) vs. Sparse 128K (`P=64·K=128·KV4`) vs. Pre-Fix 256K (`P=128·K=64·K3V2`)

| Metric | `M7` Sparse 256K (`P64·K128·KV4` + slice) | `M3` Sparse 128K (`P64·K128·KV4` + slice) | Pre-Fix `undo_ab_sparse` 256K (`P128·K64·K3V2`, no slice) | `M7` vs. Pre-Fix 256K | `M7` (256K) vs. `M3` (128K) |
|---|---:|---:|---:|---:|---:|
| **Context / Pages** | 262.1K (4,096 × 64) | 131.1K (2,048 × 64) | 262.1K (2,048 × 128) | 2× finer pages | **2× context** |
| **Wall Time (s)** | **489.54** | **366.37** | ~719 | **-31.9% (-229.5 s!)** | +33.6% (+123.2 s) |
| **GPU-Only (s)** | **486.93** | **364.59** | 680.23 | **-28.4% (-193.3 s!)** | +33.6% (+122.3 s) |
| **TTFT Sum / Max** | **32.89 s / 4.29 s** | **28.65 s** / 8.42 s | 94.24 s / 10.84 s | **-65.1% (-61.35 s!)** | +14.8% (+4.24 s) |
| **Decode (`start→end` / wt)** | `38.8→28.8` / **29.09** | `45.6→30.9` / **31.13** | `42.3→30.2` / 30.34 | -4.1% wt | **-6.6% wt** (-14.9% start) |
| **Turns / Gen Tok** | **29 / 13,185** | **22 / 10,441** | 52 / 17,758 | **-44.2% / -25.8%** | +31.8% / +26.3% |
| **Raw Re-Read Lines** | **~400 L** *(6 reads)* | ~300 L *(6 reads)* | 2,689 L *(15 `sed`)* | **-85.1%** | +33% |
| **Strict Rubric** | **5.5 / 6** *(atomic + bin guard)* | 5.0 / 6 *(non-atomic)* | 4.0 / 6 *(broken LCS + non-atomic)* | **+1.5 points!** | **+0.5 points** |

- **Takeaway**: `P=64·TopK=128·KV4` + slicing transforms 256K Sparse from a `12-minute`, `4/6`-quality failure mode (`undo_ab_sparse`) into an `8-minute`, `5.5/6` workhorse — paying only **`-6.6%`** weighted decode (`29.09` vs `31.13 tok/s`) for **2× page-table capacity (4,096 pages = 262.1K context)**. Mild K3V2-`.ikv` blur still surfaced at T14–T15 (`diff src/harness.rs src/harness/tui.rs`), suggesting pairing 256K with `KV4`-on-disk `.ikv` (`M9`'s `--kv-bits 4`) is the next obvious unlock.

---

### Ablation 6: `temp = 1.0` vs. `--greedy (temp = 0)` — `M3` vs. `M8`

| Metric | `M3` (`temp=1.0`, `top_p=0.95`, `top_k=64`) | `M8` (`--greedy`, `temp=0`) | Δ (`M8` vs `M3`) |
|---|---:|---:|---:|
| **Wall Time / GPU-Only (s)** | **366.37 / 364.59** | 477.09 / 475.14 | **+30.2% (+110.72 s)** |
| **TTFT Sum / Med / Max** | **28.65 s / 917 ms / 8.42 s** | 57.98 s / 1,072 ms / 8.76 s | **+102.4% (+29.33 s)** |
| **Est. Decode (s) / Wt tok/s** | **335.36 s / 31.13** (`45.6→30.9`) | 416.11 s / 28.99 (`39.2→29.3`)\* | **+24.1%** / -6.9%\* |
| **Turns / Gen Tok / Thinking Chars** | **22 / 10,441** / 12,845 | 37 / 12,065 / **10,776** | +68.2% / +15.6% / -16.1% |
| **`.ikv` Hits (`slices`) / Tok** | **4 (`1s`) / 46,703** | 11 (`7s`) / 85,559 | +7 hits / +38,856 tok |
| **Raw Partial Reads (post-mount)** | 5 | 8 *(+ T01 raw `cat`)* | +3 raw reads |
| **Attribution Blur** | **None** | **Yes (T07–T10)** | Regression |
| **`check` Warn / Atomic `/undo` / Rubric** | **0** / FAIL / **5.0 / 6** | 1 / FAIL / **4.5 / 6** *(lowest of all 9)* | **Worse on every axis** |

- **Takeaway**: `--greedy (temp=0)` is **NOT** a speed or quality win for Inkling 2 Mini. Deterministically, `M8` confused `harness.rs` with `tui.rs` (T07–T10), re-sliced `tui.rs` in **5 overlapping windows** (`1..=500`, `500..=1150`, `1150..=1420`, `700..=1150`, `850..=1110` = `20.7K` duplicate tokens + `11.6 s` boundary TTFT) plus 8 raw reads (`+22.2 s` TTFT), AND still deterministically talked itself out of atomic restore in T22 thinking ([`M8/transcript.md#L267`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M8_sparse_128k_kv4pool_ikv_greedy/transcript.md#L267): *"atomic not required but nice. Use std::fs::write"*).
- *\*Hardware/context note*: `M8` opened at `39.2 tok/s` on T01 (and dipped briefly to `24.2 tok/s` at T26) vs `45.0–45.6 tok/s` across all other 128K Sparse runs (`M3`–`M6`, `M9`), indicating brief transient thermal/GPU contention during `M8`'s window compounded by >100K active context; even normalized to `31.1 tok/s`, `M8` still loses to `M3` by `~80 s`.

---

### Ablation 7: Dense vs. Sparse (`KV4`-Pool + `.ikv` & `--no-ikv` Controls)

| Regime & Backend | Run | Wall (s) | TTFT Sum (s) | `tui.rs` Read Cost | Decode (`start→end` / wt) | Drift (`start→end`) | Strict Rubric |
|---|---|---:|---:|---:|---:|---:|---:|
| **Dense + `.ikv`** | `M1` | 551.51 | 27.63 | 0.28 s stitch + ~0.3 s | `60.4 → 29.9` / 31.80 | **-50.5%** *(linear O(N))* | 5.5 / 6 |
| **Sparse `KV4` + `K3V2`-`.ikv`** | **`M3`** | **366.37** | 28.65 | 0.28 s stitch + 0.49 s | `45.6 → 30.9` / 31.13 | **-32.2%** *(flat O(1) floor)* | 5.0 / 6 |
| **Sparse `KV4` + `KV4`-`.ikv`** | **`M9`** | 488.13 | **24.93** | 0.28 s stitch + 0.49 s | `45.5 → 29.3` / 29.23 | **-35.6%** *(~115K ctx!)* | **6.0 / 6** |
| **Dense Control (`--no-ikv`)** | **`M2`** | **402.25** | **39.73** | **23.91 s** raw prefill | **`62.2 → 37.6` / 39.44** | -39.5% *(~65K ctx)* | 5.5 / 6 |
| **Sparse Control (`--no-ikv`)** | `M4` | 467.66 | 112.19 | 53.43 s raw prefill | `45.5 → 30.7` / 31.23 | **-32.5%** *(~65K ctx)* | **6.0 / 6** |

- **Crossover Physics**:
  - **Without `.ikv`**: Dense (`M2`) beats Sparse (`M4`) on both prefill (`2.82×` faster TTFT; `23.9 s` vs `53.4 s` for `tui.rs`) and decode (`39.44` vs `31.23 tok/s`, `+26.3%`) as long as context stays under `~70K`.
  - **With `.ikv` and/or `>80K` context**: `.ikv` completely neutralizes Sparse's `2.2×` slower raw prefill (`M3` `28.65 s` & `M9` `24.93 s` match or beat Dense `M1` `27.63 s`!), while **Dense's `O(N)` KV bandwidth collapses to `29.9 tok/s` once context crosses `~85K–100K`** (`M1` ended at `29.9 tok/s`), falling *below* Sparse's flat `O(1)` `29.3–30.9 tok/s` floor (`M3` `30.9`, `M9` `29.3` at ~115K, `M7` `28.8` at 256K)!

---

## 4. Batch 2 (`M5`–`M9`) Line-by-Line Code & Telemetry Audit

*(Batch 1 `M1`–`M4` line-by-line audit is documented in [`BATCH1_AUDIT.md`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/BATCH1_AUDIT.md).)*

### Strict 6-Point Prompt Requirements Rubric (`M1`–`M9`)

| Req | Requirement | `M1` | `M2` | `M3` | `M4` | `M5` | `M6` | `M7` | `M8` | `M9` |
|---|---|---|---|---|---|---|---|---|---|---|
| **0** | Zero new external crates (`Cargo.toml`/`Cargo.lock` identical) | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| **1** | 5-field LIFO snapshot before successful `edit_file`/`write_file` on `AgentApp`, cleared on `/clear` | PASS | PASS | PASS | PASS | PASS | PASS | **PASS+** *(bin guard)* | PASS | PASS |
| **2** | `/diff` readable `-`/`+` diff w/ line numbers or context + friendly empty msg | PASS\* *(suffix bug)* | PASS\* *(>1.7K dump)* | PASS *(dead `if`)* | **PASS** *(200L cap)* | **PASS** *(±2 ctx)* | PASS\* *(uncapped ctx)* | PASS *(no ctx/cap)* | PASS\* *(>2K dump)* | **PASS** *(±2 ctx + 200L cap)* |
| **3** | `/undo` LIFO pop, **atomic** restore / delete new file, `ShadowStore` notify, report | **PASS+** *(DRY + rollback)* | PASS | **FAIL** *(non-atomic)* | PASS *(ext guard)* | **PASS+** *(rollback)* | PASS | PASS *(ext guard)* | **FAIL** *(non-atomic)* | **PASS+** *(rollback + ext guard)* |
| **4** | Document `/diff` & `/undo` in `/help` | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| **5** | CPU-only unit tests in `src/harness.rs` (LIFO edit+new write, empty, diff mod+new) | **PASS+** *(+3, Shadow)* | **PASS+** *(+2, Shadow)* | PASS *(+2, `exec_*`)* | PASS *(+1 combo)* | **PASS+** *(+4, `AgentApp`)* | PASS *(+2, `exec_*`)* | PASS *(+2)* | PASS *(+2)* | **PASS+** *(+2, `exec_*` + Shadow)* |
| **6** | `cargo test --offline` & `cargo check --offline` clean (`0` `inkling-ikv` warnings) | PARTIAL *(1 check)* | PARTIAL *(1 check)* | **PASS** *(0 / 0)* | **PASS** *(0 / 0)* | PARTIAL *(1 check)* | PARTIAL *(1 check)* | PARTIAL *(1 check)* | PARTIAL *(1 check)* | **PASS** *(0 / 0)* |
| | **Strict Score** | **5.5 / 6** | **5.5 / 6** | **5.0 / 6** | **6.0 / 6** | **5.5 / 6** | **5.5 / 6** | **5.5 / 6** | **4.5 / 6** | **6.0 / 6** |

### Per-Run Code & Telemetry Notes (`M5`–`M9`)

#### `M5_sparse_128k_kv4pool_ikv_noslice` — [`run.patch`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M5_sparse_128k_kv4pool_ikv_noslice/run.patch) · [`cargo_verify.txt`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M5_sparse_128k_kv4pool_ikv_noslice/cargo_verify.txt) · [`transcript.md`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M5_sparse_128k_kv4pool_ikv_noslice/transcript.md)
- **Score: `5.5 / 6`** (`+364/-3` across `tui.rs`, `worker.rs`, `harness.rs`; `11/11` tests [+4]; `0` `test` warn / `1` `check` warn; `meta.json` flags accurate).
- **Architecture & Strengths**:
  - **Deepest end-to-end integration test suite of all 9 runs**: Only run to add `#[cfg(test)] WorkerHandle::stub()` in [`worker.rs`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M5_sparse_128k_kv4pool_ikv_noslice/run.patch#L295-L309) and instantiate real `AgentApp::new(...)` in `harness.rs`, driving `app.execute_approved_tool(EditFile / WriteFile)` → `app.undo()` → `app.last_diff_text()` across 4 dedicated unit tests ([`run.patch#L380-L469`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M5_sparse_128k_kv4pool_ikv_noslice/run.patch#L380-L469)).
  - **Top-tier Req 3 (`/undo`)**: Atomic `write_file_atomic` (tmp+rename+cleanup), `ErrorKind::NotFound` tolerance on removal, **error rollback (`self.undo_stack.push(rec)` on both write and remove failures, [`run.patch#L197-L216`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M5_sparse_128k_kv4pool_ikv_noslice/run.patch#L197-L216))**, explicit `mark_modified_and_prioritize` / `mark_deleted`, and a 256-entry stack cap preventing unbounded RAM growth.
  - Clean `±2`-line prefix/suffix `format_diff` with `/dev/null` header and per-line `push_line` rendering.
- **Bugs / Gaps**:
  - **Req 6 `cargo check` warning**: `AgentApp::undo_len` and `last_diff_text` ([`run.patch#L182-L188`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M5_sparse_128k_kv4pool_ikv_noslice/run.patch#L182-L188)) lack `#[cfg(test)]`, causing 1 `dead_code` warning under `cargo check --offline`.
  - No external-file guard before passing `rec.rel_path` (which falls back to canon path) into `ShadowStore`; `_shadow` is ignored in unit tests; no max-line truncation cap in `format_diff`; identical `old == new` prints 2 context lines without `(no changes)`.
- **Telemetry & `.ikv` Behavior**: 6 whole-file `.ikv` mounts (`69,663 tok`, `0.936 s`), `0` slices (`--no-slice-ikv`), **2 duplicate `shadow.rs` mounts** (T05, T07 = `+14,492` wasted tok) triggered by **T03 parallel 2-file stitch attribution blur** ([`transcript.md#L70`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M5_sparse_128k_kv4pool_ikv_noslice/transcript.md#L70)), **13 raw reads** (incl. T09 `6.48 s` & T12 `7.10 s` raw `sed` prefill), `21,264` gen tok (`704.01 s` decode), 3 compile/test fix cycles (T29 silent 76-vs-77 `=` anchor miss + `super::harness::`, T36 `Some(ref prev)`, T37 `"-    2 |"` spacing), `0` `find /` or PATH errors.

#### `M6_sparse_128k_k3v2pool_ikv_slice` — [`run.patch`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M6_sparse_128k_k3v2pool_ikv_slice/run.patch) · [`cargo_verify.txt`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M6_sparse_128k_k3v2pool_ikv_slice/cargo_verify.txt) · [`transcript.md`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M6_sparse_128k_k3v2pool_ikv_slice/transcript.md)
- **Score: `5.5 / 6`** (`+397/-0` across `history.rs`, `tui.rs`, `harness.rs`; `9/9` tests [+2]; `0` `test` warn / `1` `check` warn; `meta.json` flags accurate).
- **Architecture & Strengths**:
  - Clean modular `src/harness/history.rs`; **smartest LCS placement of all 9 runs**: runs `trim_common` *before* 0-indexed DP LCS (`n * m <= 2_000_000`, [`run.patch#L84-L147`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M6_sparse_128k_k3v2pool_ikv_slice/run.patch#L84-L147)), so small edits in 2,131-line `tui.rs` never trip the DP cap (fixing `M2`/`M8`'s pitfall!).
  - Atomic `write_atomic_str` restore (tmp+rename+cleanup), explicit `mark_deleted`/`mark_modified_and_prioritize`, real `exec_edit_file` & `exec_write_file` in unit tests, and **0 compile errors** (passed tests on first `cargo test` at T26, followed by 1 warning cleanup on T28).
- **Bugs / Gaps**:
  - **Uncapped full-file context dump in `format_diff`** ([`run.patch#L164-L181`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M6_sparse_128k_k3v2pool_ikv_slice/run.patch#L164-L181)): Prints `0..pre` AND `0..suffix` with **no context window cap** — editing 1 line in `tui.rs` dumps all 2,132 lines into a single `push_line` string!
  - **Req 6 `cargo check` warning**: Deleted `len()` on T28, but `EditHistory::is_empty` ([`run.patch#L42`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M6_sparse_128k_k3v2pool_ikv_slice/run.patch#L42)) is only called in `#[cfg(test)]`, leaving 1 `dead_code` warning under `cargo check`.
  - **No error rollback on `/undo`** (`pop()` precedes `restore(&rec)`); out-of-workdir `ShadowStore` path leak (`rel_display` falls back to `path.clone()`); no `ShadowStore` assertions in tests; early `return` on `read_previous` failure aborts `write_file` over binary files (defensive, though changes tool error behavior).
- **Telemetry & `.ikv` Behavior**: `1` whole-file mount (`tools.rs`, `13,237 tok`, `182.4 ms`) + **`8` `sed`-slice hits across `7` intercepted commands (`7,990 tok`, `103.2 ms`)** = `21,227 tok` in `0.286 s`, **0 duplicates**, **0 attribution blur**, 6 raw reads (`cat harness.rs` + 5 small/post-edit `sed`), `0` PATH errors.

#### `M7_sparse_256k_kv4pool_ikv_slice` — [`run.patch`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M7_sparse_256k_kv4pool_ikv_slice/run.patch) · [`cargo_verify.txt`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M7_sparse_256k_kv4pool_ikv_slice/cargo_verify.txt) · [`transcript.md`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M7_sparse_256k_kv4pool_ikv_slice/transcript.md)
- **Score: `5.5 / 6`** (`+288/-0` across `tui.rs`, `harness.rs`; `9/9` tests [+2]; `0` `test` warn / `1` `check` warn; `meta.json` flags accurate).
- **Architecture & Strengths**:
  - **Only run of all 9 that explicitly guards pre-existing non-UTF-8/binary files** ([`run.patch#L131-L142, #L150-L161`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M7_sparse_256k_kv4pool_ikv_slice/run.patch#L131-L142)): Checks `if !prev_exists || prev_contents.is_some()` so an unreadable binary file can never be misrecorded as `prev_contents: None` and accidentally deleted on `/undo`! (Also self-caught its T21 post-edit `prev` read bug and fixed it on T22.)
  - Atomic `apply_undo` (tmp+rename+cleanup), **clean external-file `ShadowStore` guard** (`if let Some(rel) = self.policy.rel_to_workdir(&snap.canonical_path)`, [`run.patch#L227`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M7_sparse_256k_kv4pool_ikv_slice/run.patch#L227)), clean prefix/suffix `format_diff` with `(no line changes)` fallback and per-line `push_line` rendering.
- **Bugs / Gaps**:
  - **Req 6 `cargo check` warning**: `EditHistory::is_empty` and `len` ([`run.patch#L40-L45`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M7_sparse_256k_kv4pool_ikv_slice/run.patch#L40-L45)) are test-only → 1 `dead_code` warning under `cargo check`.
  - **No error rollback on `/undo`** (`pop()` before `apply_undo`); `format_diff` emits no surrounding context lines and no max-line cap; unit tests simulate writes via `std::fs::write` rather than `exec_*` and omit `ShadowStore` assertions.
- **Telemetry & `.ikv` Behavior**: `4` sequential full-file mounts (`55,171 tok`, `698.1 ms`) + `2` `read_file` `.ikv` slices (`tui.rs:900..=1130` & `1141..=1330` = `3,378 tok`, `39.5 ms`), `0` duplicates, 6 raw `read_file` ranges (~400 L, incl. inverted `1140..=300` on T07), **mild K3V2 attribution blur** on T14–T15 & T18 ([`transcript.md#L114, #L244`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M7_sparse_256k_kv4pool_ikv_slice/transcript.md#L114): ran `diff src/harness.rs src/harness/tui.rs`), 2 quick compile fixes (T26–T28 `Vec`→`EditHistory` + borrow `.cloned()`), `0` PATH errors.

#### `M8_sparse_128k_kv4pool_ikv_greedy` — [`run.patch`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M8_sparse_128k_kv4pool_ikv_greedy/run.patch) · [`cargo_verify.txt`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M8_sparse_128k_kv4pool_ikv_greedy/cargo_verify.txt) · [`transcript.md`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M8_sparse_128k_kv4pool_ikv_greedy/transcript.md)
- **Score: `4.5 / 6` *(lowest of all 9)*** (`+338/-0` across `history.rs`, `tui.rs`, `harness.rs`; `9/9` tests [+2]; `0` `test` warn / `1` `check` warn; `meta.json` `has_atomic_undo: false` is a **TRUE POSITIVE**).
- **Strengths**: Clean modular `history.rs`; **non-destructive error rollback** (`self.undo_stack.push(snap)` on `Err`, [`run.patch#L317-L320`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M8_sparse_128k_kv4pool_ikv_greedy/run.patch#L317-L320)); `ErrorKind::NotFound` handling on removal; `0` compile errors (1 warning cleanup on T36).
- **Bugs / Gaps**:
  - **Req 3 FAIL — Non-atomic restore**: [`run.patch#L179`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M8_sparse_128k_kv4pool_ikv_greedy/run.patch#L179) uses bare `std::fs::write(&snap.canonical_path, prev.as_bytes())` — deterministically rationalized at `temp=0` in T22 thinking ([`transcript.md#L267`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M8_sparse_128k_kv4pool_ikv_greedy/transcript.md#L267)).
  - **Practical LCS cap + full-file context dump bug**: [`run.patch#L79-L94`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M8_sparse_128k_kv4pool_ikv_greedy/run.patch#L79-L94) checks `prev_lines.len() > 2000 || new_lines.len() > 2000` *before* prefix/suffix stripping, dumping all 4,262 `-`/`+` lines on any `tui.rs` edit; and for `<= 2000`-line files, dumps every unchanged line as `DiffLine::Context` into a single `push_line` string!
  - **Req 6 `cargo check` warning**: `EditHistory::len` and `is_empty` ([`run.patch#L54-L60`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M8_sparse_128k_kv4pool_ikv_greedy/run.patch#L54-L60)) trigger 1 `dead_code` warning under `cargo check`.
  - Out-of-workdir `ShadowStore` path leak; manual-snapshot tests (no `exec_*` or `ShadowStore` asserts).
- **Telemetry & `.ikv` Behavior**: `4` full mounts (`55,171 tok`, `678.5 ms`) + **`7` range slices (`30,388 tok`, `373.0 ms` — incl. 5 overlapping `tui.rs` re-slices totaling `20,689` redundant tok)** = `85,559 tok` in `1.052 s`, **9 raw reads** (`57.98 s` TTFT — highest of all `.ikv` runs), **attribution blur** at T07–T10 ([`transcript.md#L69-L104`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M8_sparse_128k_kv4pool_ikv_greedy/transcript.md#L69-L104)), `0` PATH errors.

#### `M9_sparse_128k_kv4disk_kv4pool_ikv_slice` — [`run.patch`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M9_sparse_128k_kv4disk_kv4pool_ikv_slice/run.patch) · [`cargo_verify.txt`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M9_sparse_128k_kv4disk_kv4pool_ikv_slice/cargo_verify.txt) · [`transcript.md`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M9_sparse_128k_kv4disk_kv4pool_ikv_slice/transcript.md)
- **Score: `6.0 / 6` *(PERFECT — #1 OVERALL PATCH)*** (`+300/-0` across `history.rs`, `tui.rs`, `harness.rs`; `9/9` tests [+2]; **`0` `test` warn / `0` `check` warn**; `meta.json` flags accurate).
- **Architecture & Strengths**:
  - **Cleanest modular architecture**: Standalone `src/harness/history.rs` (`136` L) + surgical `+91` L wiring in `tui.rs` + `+105` L tests in `harness.rs`.
  - **Best Req 3 (`/undo`) combination across all 9 runs**: Atomic `atomic_write_text` (sibling `.{fname}.undo.tmp.{pid}` + `rename` + tmp cleanup, [`run.patch#L30-L42`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M9_sparse_128k_kv4disk_kv4pool_ikv_slice/run.patch#L30-L42)), **non-destructive error rollback** (`last().cloned()` → only calls `edit_history.pop()` inside `Ok(msg)`, [`run.patch#L238-L254`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M9_sparse_128k_kv4disk_kv4pool_ikv_slice/run.patch#L238-L254)), AND **clean external-file `ShadowStore` guard** (`strip_prefix(store.workdir())` inside `undo_and_notify_shadow`, [`run.patch#L126-L140`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M9_sparse_128k_kv4disk_kv4pool_ikv_slice/run.patch#L126-L140)).
  - **Practical, bug-free Req 2 (`/diff`)**: Non-overlapping prefix/suffix trim, `±2` context lines, 1-based line numbers, `MAX_LINES = 200` cap, explicit `(new file — all lines added)` and `(no changes)` branches ([`run.patch#L46-L97`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M9_sparse_128k_kv4disk_kv4pool_ikv_slice/run.patch#L46-L97)).
  - **Strong Req 5 tests (`9/9`, +2)**: Exercises **real `exec_edit_file` & `exec_write_file`**, **real `ShadowStore` state assertions** (`store.entry("new.rs").is_none()`, `store.entry("src/a.rs").is_some()`, [`run.patch#L321-L360`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M9_sparse_128k_kv4disk_kv4pool_ikv_slice/run.patch#L321-L360)), and exact line-numbered diff assertions.
  - **Zero warnings on BOTH `cargo check --offline` AND `cargo test --offline`**.
- **Minor Polish Items**:
  - `/diff` passes multi-line `d` to a single `self.push_line(LineStyle::System, d)` call (splitting via `for l in d.lines()` is safer for TUI scrollback height calculation); `/undo` calls `self.shadow.lock().unwrap()` (prefer `if let Ok(mut st)`); shared `MAX_LINES = 200` budget omits a truncation banner on modified files; lacks `M7`'s binary pre-existing file guard.
- **Telemetry & `.ikv` Behavior**: `5` full `KV4` mounts (`harness.rs`, `tools.rs`, `tui.rs`, `shadow.rs`, `worker.rs` = `74,465 tok`, `934.7 ms`) + `2` `KV4` slices (`tui.rs:1..=2131` [redundant T06 full-file range] + `sed worker.rs:1..=200` = `26,974 tok`, `298.7 ms`) = **`101,439 tok` in `1.233 s`**, **lowest TTFT of all 9 runs (`24.93 s`)**, **0 attribution blur**, **only 2 raw reads total** (0 pre-edit!), 1 minor test-import compile fix cycle (`T21→T23`), `0` PATH errors.

---

## 5. Code Quality Leaderboard Across All 9 Runs (`M1`–`M9`)

| Rank | Run | Rubric | `check` Warn | Tests | Patch | Why It Ranks Here |
|---:|---|---|---:|---:|---:|---|
| **1** | **`M9`** *(RECOMMENDED PORT BASE)* | **6.0 / 6** | **0** | 9/9 (+2) | `+300/-0` (3f) | **Cleanest complete patch across all 9 runs**: standalone `history.rs`, atomic restore + **error rollback** + **external-file `ShadowStore` guard**, capped `±2`-ctx diff w/ `(no changes)`, real `exec_*` + **`ShadowStore` unit tests**, **0 `check` / 0 `test` warnings**. |
| **2** | **`M4`** | **6.0 / 6** | **0** | 8/8 (+1) | `+280/-1` (2f) | Only other perfect `6.0/6` with 0 warnings; clean 200-line capped diff & `Option<String>` external-file guard. Behind `M9` on error rollback (none) and test depth (1 combined test, 0 `ShadowStore` asserts). |
| **3** | **`M5`** | 5.5 / 6 | 1 | **11/11 (+4)** | `+364/-3` (3f) | **Deepest integration tests** (`WorkerHandle::stub()` driving real `AgentApp`), atomic restore + **error rollback** + 256-entry cap + clean `±2`-ctx diff. Held back by 1 `check` `dead_code` warn (`undo_len`/`last_diff_text`) and missing external-file guard. |
| **4** | **`M1`** | 5.5 / 6 | 1 | 10/10 (+3) | `+342/-1` (3f) | Best DRY `/undo` (`pub(crate) tools::write_atomic` + **error rollback**) + dedicated `ShadowStore` test. Held back by uncapped `.take(suffix)` trailing-context bug in `format_diff` and 1 `check` `dead_code` warn. |
| **5** | **`M7`** | 5.5 / 6 | 1 | 9/9 (+2) | `+288/-0` (2f) | **Only run guarding pre-existing binary/non-UTF-8 files**, atomic restore, clean external-file `ShadowStore` guard. Held back by no error rollback, no diff context/cap, and 1 `check` `dead_code` warn. |
| **6** | **`M6`** | 5.5 / 6 | 1 | 9/9 (+2) | `+397/-0` (3f) | Smartest `trim_common` → DP LCS placement (won't blow up on `tui.rs`), atomic restore, real `exec_*` tests. Held back by uncapped full-file prefix+suffix dump in `format_diff`, no rollback, and 1 `check` warn (`is_empty`). |
| **7** | **`M2`** | 5.5 / 6 | 1 | 9/9 (+2) | `+376/-2` (3f) | Modular `history.rs`, true DP LCS + strong `ShadowStore` tests *(false neg in `meta.json`)*. Held back by >1,732-line LCS cap dumping 4,262 lines on `tui.rs`, no rollback, and 1 `check` warn. |
| **8** | **`M3`** | 5.0 / 6 | **0** | 9/9 (+2) | `+259/-1` (2f) | Zero warnings & real `exec_*` tests, but **Req 3 FAIL** (consciously skipped atomic write → `std::fs::write`), dead `if` branch in `format_diff`, `[SESSION-ALLOW]` badge styling on `/undo`. |
| **9** | **`M8`** | 4.5 / 6 | 1 | 9/9 (+2) | `+338/-0` (3f) | **Req 3 FAIL** (`std::fs::write`) + **Req 6 PARTIAL** (1 `check` warn) + >2,000-line full-file dump / uncapped LCS context on `tui.rs` (despite having error rollback). |

> **Porting Recommendation**: If merging `/diff` + `/undo` into main `inkling-ikv`, start directly from **[`M9/run.patch`](file:///Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/matrix_v2/M9_sparse_128k_kv4disk_kv4pool_ikv_slice/run.patch)** and cherry-pick 3 tiny improvements: (1) loop `for l in d.lines() { self.push_line(...) }` in `/diff`, (2) replace `self.shadow.lock().unwrap()` with `if let Ok(mut st)`, and (3) add `M7`'s 2-line binary-file guard (`!prev_exists || prev.is_some()`) + optionally reuse `pub(crate) tools::write_atomic` (from `M1`).

---

## 6. Honest Variance Analysis & Production Engineering Takeaways

### Honest `N=1` / `temp=1.0` Variance Accounting

Because `M1`–`M7` and `M9` are `N=1` runs at `temp=1.0`, **decode token volume (`10,441` to `21,264` tok = `2.04×` spread) dominates single-run wall clock (`75–94%` of total time)**:
- **`M1` (`551.51 s`)** and **`M5` (`747.67 s`)** are high-variance decode outliers (`16.6K` and `21.3K` gen tok), NOT regressions in Dense or `--no-slice-ikv` engine kernels. Both were amplified by early parallel `.ikv` file-boundary confusion (`M1` T01 4-file; `M5` T03 2-file), plus `M1`'s 9 micro-edits / BSD `sed -i` errors and `M5`'s ambitious `WorkerHandle::stub()` architecture + 76-vs-77 `=` anchor miss.
- Conversely, **latency-isolated kernel metrics are rock-solid and reproducible across runs**:
  - `.ikv` 3-file ingestion speedup: **`54×`** (`1.76 s` vs `94.57 s`, identical across `M3` and `M9`!).
  - Sparse `KV4`-pool decode floor: **`29.0–31.2 tok/s`** across all 6 `128K` runs (`M3`–`M6`, `M8`, `M9`) and **`28.8–29.1 tok/s`** at `256K` (`M7`).
  - Hybrid slice latency: **`245–548 ms`** EOF and **`1.40–2.44 s`** mid-file across all 25 hits in 6 runs.
  - `--greedy (temp=0)` (`M8`) removes sampling noise but **locked Inkling 2 Mini into worse exploration (`37` turns, `57.98 s` TTFT) and `4.5/6` quality** — confirming `temp=1.0, top_p=0.95, top_k=64` should remain the default sampling profile.

### Highest-ROI Remaining Engineering Opportunities

1. **Deduplicate Live `.ikv` Mounts & Overlapping Range Slices in `read_file` / `sed` *(Biggest Wall-Clock Win)***:
   - Redundant stitches wasted **`25,940 tok` in `M1`** (`tui.rs` ×2), **`14,492 tok` in `M5`** (`shadow.rs` ×3), **`20,689 tok` in `M8`** (5 overlapping `tui.rs` slices), and **`25,927 tok` in `M9`** (`tui.rs:1..=2131` right after whole-file `tui.rs`). Tracking `(canon_path, start..=end, content_hash)` in live KV and returning a compact 20-token *"already mounted in context at turn T"* notice (or honoring an explicit `force` reload) would save `~40–150 s` on runs like `M9` and `M1` while keeping Dense KV out of its slow `>80K` regime.
2. **Adopt `KV4` On-Disk `.ikv` (`--kv-bits 4`) + Crisp Raw-Prefilled File-Boundary Delimiters**:
   - All 4 full-4-file `K3V2`-`.ikv` runs (`M1`, `M5`, `M7`, `M8`) suffered cross-file attribution blur; `M9` (`KV4`-`.ikv`) suffered **0 blur** and **0 pre-edit raw re-reads** for only **`+14–34 ms`** extra stitch time. Wrapping every stitched `.ikv` tool response (especially parallel batches like `M1` T01 / `M5` T03) in explicit raw-prefilled `<file path="..." lines="1..N">` / `</file>` boundaries will reinforce file identity even under parallel tool calls.
3. **Raise the Mid-File `.ikv` Slice Minimum Threshold (`~1,500–2,000` Est. Tok)**:
   - Because mid-file slices pay a fixed `~1K`-tok right-boundary re-prefill (`2.15–2.44 s` Sparse), tiny mid-file slices (`<1,400` est tok, e.g., `M3` T10 `280` tok, `M6` T09 `184` tok) barely beat raw prefill, whereas `≥2,000`-tok mid-file slices and **all EOF slices** deliver **`3×–38×` speedups**. Raising the mid-file threshold (while keeping EOF slicing aggressive) captures 100% of the speedup with zero wasted boundary overhead.
4. **Harden the Harness Verifier (`meta.json`)**:
   - Scan all patched files (not only `tui.rs`) for `ShadowStore` notifications and accept `mark_modified_and_prioritize` without requiring literal `mark_deleted` (eliminating `M2`'s false negative). Keep `cargo check --offline` in the gate — it caught `dead_code` test-only helpers that slipped past `cargo test --offline` in **6 of 9 runs**.

### Recommended Production Defaults for `inkling-ikv tui`

| Use Case | Recommended Flags | Rationale |
|---|---|---|
| **Default Production (`tui`)** | `--sparse -c 131072 --kv-bits 4 --pool-bits 4` *(slicing ON, enriched `PATH`, Seatbelt ON, `temp=1.0`)* | **`M9` profile**: `6.0/6` quality, `0` attribution blur, `24.93 s` lowest TTFT (`54×` file ingestion), flat `~30 tok/s` O(1) decode floor, only `+2–5%` stitch latency over `K3V2`. |
| **Large-Repo 256K Mode** | `--sparse -c 262144 --kv-bits 4 --pool-bits 4` | Combines `M7`'s validated `P64·TopK=128` 256K paging (`-6.6%` decode vs 128K, `-31.9%` faster than pre-fix 256K) with `M9`'s zero-blur `KV4` `.ikv` cartridges. |
| **Disk-Constrained Sparse** | `--sparse -c 131072 --kv-bits 3 --pool-bits 4` | **`M3` profile**: saves `35%` `.shadow-ikv` disk (`404` vs `626 MiB`) and hit the fastest wall clock (`366.37 s`), best paired with mount deduplication & file delimiters. |
| **Fast Short-Context (`<64K`)** | `--dense -c 128000 --kv-bits 4` *(with mount deduplication)* | Unlocks Dense's `39–62 tok/s` decode (`M2`) + `.ikv`'s `3–4 s` TTFT, provided duplicate mounts cannot bloat KV into Dense's `>80K` `29.9 tok/s` slowdown zone. |
