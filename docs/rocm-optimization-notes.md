# Making Inkling 2 Mini Fast on RDNA 4 (`gfx1201`): Methodology, Wins, and Dead Ends

On a single 16 GiB Radeon RX 9070 XT (`gfx1201`, 64 CUs, 640 GB/s GDDR6), `inkspren` runs Unsloth's 11.66 GB `Inkling-2-Mini-UD-IQ3_XXS` checkpoint (48 logical execution slots, 128-expert top-8 MoE, `LoopCD-Hidden`, `KV8`, `loop-escape` implant, `DFlash2` drafter) at **145.6 tok/s** Criterion 15-sample pure greedy decode (**137.8 tok/s** 5-prompt sampled CLI mean, peaking over **162 tok/s** on structured code), **3,574–3,904 tok/s** prefill out to 33.6K tokens, **123.2 tok/s** pure short-context `--kv4 sparse` decode, and **90–149 tok/s** decode even when >90% of `KV4` pages spill to system RAM (`45K–267K` tokens, `92–98%` `ColdCache` hit rate).

Getting there took several optimization passes across the ROCm stack—from replacing GGML with native IQ3/WMMA kernels, host-side zero-alloc scheduling, and whole-step HIP graphs, through three deeper RDNA 4 kernel and speculation waves—plus several plausible ideas that made the GPU slower once measured. This document records the methodology, the full sequence of changes that improved throughput, and the dead ends we reverted.

## Benchmark Results (Full-LTO Release, `--model iq3`)

All Wave 3 benchmarks ran sequentially on one RX 9070 XT under identical settings (`--model iq3`, `KV8`, `LoopCD-Hidden`, `loop-escape`, 256 generated tokens per prompt across a fixed 5-prompt suite: Python Dijkstra, C++17 red-black tree, prime-number proof, TCP congestion control, and creative prose).

| Workload | Pre-Wave 3 (Post-Wave 2) | Wave 3A (`routed_mmvq` only) | Wave 3 Final (Full LTO) | Wave 3 Delta |
| :--- | ---: | ---: | ---: | ---: |
| **Decode — Sampled (`--temp 0.7`, 5-prompt mean)** | 111.54 tok/s | 120.23 tok/s | **137.80 tok/s** | **+23.5%** |
| **Decode — Greedy (5-prompt mean, AR parity = `True`)** | 123.41 tok/s | 130.27 tok/s | **138.62 tok/s** | **+12.3%** |
| **Prefill — 2.9K (2,866 tok, `--drafter off`)** | 773.2 ms (3,706.5 tok/s) | — | 785.2 ms (3,649.8 tok/s)* | ~flat |
| **Prefill — 11.4K (11,391 tok, `--drafter off`)** | 2,958.6 ms (3,848.4 tok/s) | — | 2,994.6 ms (3,803.8 tok/s)* | ~flat |
| **Prefill — 32.7K (32,691 tok, `--drafter off`)** | 9,406.9 ms (3,474.7 tok/s) | — | **9,011.7 ms (3,627.6 tok/s)** | **-395 ms (+4.4%)** |

*\*On clean `LTO=off` runs at lower background GPU load, 3.0K prefill reached `3,818.7 tok/s`, 12.0K reached `3,904.4 tok/s`, and 32.5K reached `3,683.7 tok/s` (+6.0% over baseline).*

Per-prompt full-LTO Wave 3 decode breakdown (256 tokens each):

```mermaid
xychart-beta
    title "Wave 3 Decode Progression (5-Prompt Mean, RX 9070 XT, --model iq3)"
    x-axis ["Pre-Wave 3 (Post-Wave 2)", "Wave 3A (routed_mmvq)", "Wave 3 Final (Full LTO)"]
    y-axis "Throughput (tok/s)" 100 --> 150
    bar [111.54, 120.23, 137.80]
    line [123.41, 130.27, 138.62]
```

*(Bars: Sampled `--temp 0.7 --seed 42`; Line: Greedy with strict AR parity.)*

| Prompt | Greedy (`--greedy`) | Sampled (`--temp 0.7 --seed 42`) | Verify Graph Builds |
| :--- | ---: | ---: | ---: |
| Python Dijkstra | 132.84 tok/s (`AR_parity=True`) | 134.45 tok/s | 3–4 |
| C++17 Red-Black Tree | **162.49 tok/s** | **161.84 tok/s** | 4 |
| Prime Proof (3 mod 4) | 131.16 tok/s | 123.76 tok/s | 4 |
| TCP Congestion Control | 129.96 tok/s | 134.06 tok/s | 3–4 |
| Creative Prose | 136.67 tok/s | 134.88 tok/s | 4 |
| **5-Prompt Mean** | **138.62 tok/s** | **137.80 tok/s** | **3–4** |

## Methodology: How We Kept Ourselves Honest

GPU benchmarks on a live workstation are noisy, and small kernel changes often cause unexpected register or LDS regressions. Five practices kept measurements reliable:

1. **Inspect the generated ISA (`hipcc -S`) before benchmarking.** Every kernel edit went through `hipcc --genco --offload-arch=gfx1201 -O3 -DINK_KV8 -S` to inspect `.vgpr_count`, `.sgpr_count`, `.group_segment_fixed_size` (LDS), `.private_segment_fixed_size` (scratch spills), and instruction counts for `flat_load`, `global_load`, `ds_load`, and `s_wait_loadcnt_dscnt`.[^rdna4-occ] Checking the assembly caught two large regressions before benchmarking.
2. **Profile with `rocprofv3`, and normalize against untouched anchor kernels.** Desktop GPU utilization on a live workstation fluctuates (`rocm-smi --showuse` caught a background `.voxtype-wrapper` daemon intermittently using 10–25% of `GPU[0]`, depressing clocks by ~15–20%). Whenever we evaluated a single kernel change in `rocprofv3`, we compared its ratio against an untouched heavy kernel in the same trace—`df2_q5k_lm_head_m7_kernel` or `k_mmvq_grouped_down_nvfp4` for decode, and `k_routed_down_mmq_nvfp4_direct_pair` for prefill.
3. **Iterate with `LTO=off`, lock numbers with full LTO.** Full `lto = "fat"` takes ~1m 44s per build; `CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16` drops rebuilds to 15–37 seconds. We used fast builds for A/B kernel experiments (with runtime env toggles like `INK_CONF_GATE=0/1` so both arms ran from the same binary) and full LTO for final verification.
4. **Never run two GPU binaries concurrently.** The IQ3 checkpoint + DFlash2 + KV cache occupies ~12.5 GiB of a 16 GiB card; all GPU tests run strictly with `--test-threads=1`.
5. **Maintain hard correctness invariants on every change.** Every decode optimization had to preserve:
   - zero extra VRAM,
   - zero compiler warnings across the workspace (`-Wall -Wextra -Werror` on HIP kernels),
   - strict bit-exact greedy parity (`--drafter off --greedy` == DFlash2 `--greedy`), and
   - passing GPU oracle and witness tests (`integer_oracle_on_device`, `sampled_w4_head_matches_scalar_bits_and_continuation`, `trial_sidecar_matches_live_amp_and_publishes_only_the_kept_prefix`, `matrix_and_sparse_prefill_agree_with_reversed_singletons`, `synthetic_live_growth`).

## Earlier Passes: Leaving GGML, Host Cleanup, Graphs, and Waves 1–2

Wave 3 sat on top of four earlier rounds of work that built the native ROCm IQ3 fast path from scratch:

### Pass 0: Native IQ3 Experts, Integer WMMA Prefill, and Packed Dense

- **Replacing the GGML bridge with native GGUF kernels:** Early ROCm IQ3 runs called out to an external GGML companion library (`iq3_bridge.rs`) for routed experts. Implementing native HIP decoders for `IQ3_XXS`, `IQ2_S`, `IQ2_XXS`, `IQ2_XS`, `IQ1_S`, `NVFP4`, `IQ4_NL`, and `Q2_0`—plus native `Q4_K`/`Q5_K`/`Q6_K` dense projections—removed the GGML dependency entirely.
- **Counted expert dispatch and paired Q8 WMMA tiles:** A device-side counting sort (`k_wmma_group`) grouped the `B × 8` token-expert routes by expert ID without host readback, sending busy experts (`count >= 8`) to Wave32 integer `Q8` WMMA (`routed_gu.hip`, `routed_down_q8.hip`) and sparse tails to grouped vector kernels. Sharing one quantized activation buffer between gate/up and down, reusing decoded weights across paired tiles, widening the down grid, and trimming unused final-visit FFN rows formed the core prefill speedup.
- **Packed dense WMMA and bounded wide leases:** Adding packed FP16 WMMA for `Q5_K`/`Q6_K` dense projections (`qk_wmma.hip`), bounding prefill projection grids, leasing bounded wide scratch, replaying bounded native prefill HIP graphs, and staging cold expert banks when VRAM is tight.

### Pass 1: Zero-Alloc Host Scheduling, Whole-Step Graphs, and `W4` Verification

- **Host-side hot-path cleanup:** Replaced string-keyed kernel table lookups with an integer-indexed `KernelId` table (`model/kernel.rs`), moved per-step schedule builders onto stack-allocated `ArrayVec`s (zero heap allocations per decode step), and removed redundant host-side defensive copies and dead code.
- **Whole-step scalar graphs and transactional `W4` verification:** Captured the entire 48-slot scalar decode (`whole_B1`) and 4-row speculative verify step (`W4`) into HIP graphs with bounded `Undo` rollback and `DSpark` / `DFlash2` native drafting, including compatibility with stock `loop-escape`.
- **Batched exact `Q5_K` verify head:** Projected all verify rows in one `Q5_K` head dispatch (sharing weight reads across rows) for greedy verification first, then reused the exact same batched head logits for sampled verification, plus reading back only the requested prediction.
- **Native `KV8` and `KV4` (`WHT2`) paging:** Built encoded `KV8` storage and resident 4-bit `KV4` (`WHT2`) paging with lossless RAM/file spill and live migration from dense KV under VRAM pressure.

### Wave 1: KV8 Default, GQA FlashAttention, Multi-Row `Q8_1` MMVQ, and `W2..W8` Adaptive Verify

- **KV8 from token zero + GQA-packed FlashAttention:** Switched default dense KV on native ROCm IQ3 Fast/Hidden from FP16 to `KV8 -> sparse KV4` with full drafting support. Rewrote `tensor_attention.hip` around a GQA-packed `BM=128 × BN=32` Wave32 WMMA kernel (zero VGPR spills, span lifted `128 → 1024`, parallel upfront K/V loads, bit-exact IEEE-754 `ink_kv8::scale` without `ldexpf`, and packed `v_pk_mul_f16` dequant).
- **Parallel FIR convs, `Q8_0` controllers, and multi-row MMVQ:** Parallelized 4-tap FIR SConv prefill kernels (`8–16×` faster), quantized loop controllers and the MoE router to `Q8_0` at load time (`-33.2 MiB` VRAM + `MvQ8Wmma` prefill), extended `routed_mmvq.hip` to multi-row `T = 2..8` `Q8_1` grouped MMVQ, and added 3-pass wavefront loop-fused prefill (`wavefront.rs`).
- **`W2..W8` verify graphs and 2 KiB GPU sampling:** Generalized verify graphs from fixed `W4` to lazy-captured `W2..W8` over shared `MAX_WIDTH = 8` buffers (`+12.7 MiB` peak VRAM) driven by `AdaptiveSpecWidth`, and added the 2-stage GPU top-candidate sampler (`state.hip`) cutting sampled D2H traffic from 800 KiB to 2 KiB per row.

### Wave 2: LDS-Tiled WMMA, KV8 INT8 Attention, and Zero-Repack DFlash2 (`-934 MiB`)

- **LDS-tiled WMMA and INT8 attention:** Replaced a 47 KiB LDS blowup in `q8_wmma.hip` with a 9.2 KiB shared union (119 VGPRs, 0 spills, 12 waves/SIMD), moved `qk_wmma.hip` to 4-tile (64 tokens/CTA) 8 KiB LDS FP16 staging (`184 → 86` VGPRs, 16 waves/SIMD), ported `k_mix` and `k_mix_b1_attn` to 192 threads × 3 `float4`s, and added INT8 WMMA `S = K * Q^T` over 4 KiB raw `int8` LDS tiles in `tensor_attention.hip` (`3,507 tok/s` at 40K tokens, `+244 tok/s` faster than FP16 at half VRAM).
- **Zero-repack `DFlash2` (`-934 MiB` VRAM):** Flipped `--drafter auto` to DFlash2 and eliminated its 934 MiB `Q8_0` repack of `tok_embd` and `lm_head` by uploading one 1,296-byte anchor row per draft and running a 7-row `Q5_K` `fdot2` kernel (`df2_q5k_lm_head_m7_kernel`, `1,782 → 830 µs`, 16 waves/SIMD) directly over the target's resident `output.weight`.
- **Dense and MMVQ micro-optimizations:** Loaded 16-byte `Q4_K`/`Q5_K` block headers as `uint4` (eliminating 50× `global_load_u8`), shared `x` loads across 2 rows in `k_verify_q5_head` (`953 → 806 µs`), fixed an 80 B/lane scratch spill in `k_mv_qk_proj`, and added carry-free bit-hack sign application in `routed_q8.h`.

That brought the engine to **111.54 tok/s** sampled / **123.41 tok/s** greedy decode and **3,475–3,848 tok/s** prefill. Wave 3 targeted the remaining bottlenecks from that baseline.

## What Worked in Wave 3

### 1. Eliminating `flat_load` via `address_space(1)` (`routed_mmvq.hip` & Prefill MoE)

Inspecting `hipcc -S` on `routed_mmvq.hip` showed a large compiler overhead: because weight pointers entered device helpers as generic `const uint8_t *` (CUDA/HIP default address space 0), Clang emitted `flat_load_*` instructions followed by combined `s_wait_loadcnt_dscnt` stalls—even though the weights live strictly in global VRAM, never in LDS or scratch.[^flat-why]

Defining `INK_GLOBAL_ADDR(T)` as `const T __attribute__((address_space(1))) *__restrict__` (via C-style `(INK_GLOBAL_ADDR(T))(uintptr_t)(p)` casts because Clang rejects `reinterpret_cast` across address spaces) immediately drove `flat_load` and `s_wait_loadcnt_dscnt` to **zero**. Combined with five changes in `routed_mmvq.hip`:

- `#pragma unroll 1` on the outer K-loop to stop code bloat from thrashing the instruction cache,
- merged `gate` + `up` weight loads,
- scalarized `le16` helper (avoiding misaligned vector-load legalization),
- separate singleton (`T = 1`) vs. multi-token specializations, and
- batched `subwarp_xor<4>` reductions,

`routed_mmvq.hip` dropped to **59–63 VGPRs** (full 16 waves/SIMD occupancy) with zero `flat_load` and zero `s_wait_loadcnt_dscnt`. That single file lifted decode from **111.54 → 120.23 tok/s** sampled (**+7.8%**) and **123.41 → 130.27 tok/s** greedy (**+5.6%**).

Backporting `INK_GLOBAL_ADDR` across the prefill MoE headers and kernels (`routed_gu_layout.h`, `routed_iq2_q8.h`, `routed_down_q8_layout.h`, `lowbit_quant.h`, `routed_gu.hip`, `routed_down_q8.hip`)—and replacing `const float *inputs[Width]` pointer arrays in `routed_gu.hip` with `int64_t x_off[Width]` offsets—eliminated **874 → 0** `flat_load`s in `routed_gu.hip` and **32 → 0** in `routed_down_q8.hip`.

### 2. Kernel Fusions and Eliminating ~11,500 Launches per 256-Token Run

Profiling a 256-token speculative decode trace in `rocprofv3` showed thousands of tiny 2–6 µs kernels sitting back-to-back inside the 48-slot verify graph:

- **Specialized `RHS = 4` matvec + fused `VerifierPrefix` (`matvec.hip`):** Speculative decode spends almost all its time at `W <= 4`. Setting `RHS = 4` eliminated dynamic tile loops (`mv_q8_tile_dyn`, `mv_qk_tile_dyn`), split small-`M` `k_mv_q8_proj_1r` (54 VGPRs, 6.0 µs avg) from `k_mv_q8_proj` (`NR = 2`, 84 VGPRs, sharing `x` loads across 2 rows), dropped `k_mv_qk_proj` from 156 → 95 VGPRs with shared `x` loads for `Q4_K`/`Q5_K`/`BF16`, and split `k_verify_q5_head` (57 VGPRs, `820 → 776 µs`, **-5.3%**) from `k_verify_q5_head_wide` (`width > 4`). Fusing the `VerifierPrefix` attention post-conv epilogue (`epi == 1`) directly into `k_mv_q8_proj` and `k_mv_qk_proj` for `tokens = 2..=4` removed **~3,552–4,032 launches** per 256-token run.
- **Fused Wave32 `k_routed_reduce_post_prefix` (`routed_gu.hip`):** Replaced `k_routed_reduce` (3.0 µs) + `k_moe_post_chunk_prefix` (2.8 µs) with one 32-thread warp-shuffle kernel (`grid = (E/32, 1, 1)`, templated on `Tokens ∈ {2, 3, 4}`) that gathers all `Tokens × 8` route scales/weights via `ink_shfl32`, folds the routed sum, runs the chronological 4-tap conv, and writes the `VerifierPrefix` journal in one pass: **5.8 µs (2 launches) → 4.3 µs (1 launch, -26%)**, removing another **~4,032 launches**.
- **Single-launch `k_copy_2d_u16` (`attn_output.hip`):** `Undo::save` and `Undo::restore` previously used `hipMemcpy2DAsync` (`pitched()`), which ROCclr expanded into ~3,735 separate `__amd_rocclr_copyBuffer` kernel launches per run. Replacing it with a tiny `k_copy_2d_u16` kernel (`grid = (planes, 1, 1)`, `block = 128`) cut that to one launch per KV bank.
- **Parallel `k_verify_swa_kv_prepare` (`attention.hip`, under `INK_KV8`):** The old SWA verify prepare kernel launched `(width, 1, NKV)` = 32 CTAs and then immediately exited on 24 of them (`if (blockIdx.x != 0) return;`) to walk rows serially. Switching to `kv_prepare_par<true>` put all 32 CTAs to work in parallel, letting `attn_partial<true, true>` read KV8 rows directly from `history.row(a.pos)` and updating `CS` in `k_verify_swa_kv_commit` on `row == 0`. That cut `k_verify_swa_kv_prepare` by **>2×** (`23.35 ms → <13 ms`).

### 3. Host-Sync Elimination (`verify_graph.rs`)

Three hidden CPU-GPU synchronization stalls were sitting on the critical path of every verify window:

1. `Undo::restore` had an unnecessary `stream.synchronize()?` before returning, even though every subsequent operation runs on the same HIP stream. Removed.
2. When implants with dynamic gates were active, `verify_collect` did one synchronous `clone_dtoh` for argmax tokens `[8..8+width]` and a second `clone_dtoh` for `receipt[DETECTOR]`. Merged into one `clone_dtoh(8..RECEIPT_WORDS)`.
3. `step.device.check_experts()?` ran a synchronous 4-byte `memcpy_dtoh` on *every* verify window—forcing a stall right between `verify_graph` and the GPU sampler on non-greedy decode, and a second round-trip after `verify_collect` on greedy decode. Because `native.failed` is a sticky `atomicOr(failed, 1u)` flag (and NaN logits are independently trapped by `k_sample_cands_stage1`), polling it on window 1, every 16th window, and on `keep == 0` / stop / error eliminates 94% of those stalls without losing fault detection.

### 4. Prefill: Interior-Tile Attention, LDS Codebooks, and Vectorized `k_ctrl_post_norm`

Profiling 11.4K and 32.7K prefill identified three changes:

- **Branchless interior-tile FlashAttention (`tensor_attention.hip`):** At 32.7K context, `k_full_attn_tensor` scales quadratically (~1,400 ms at 32.7K). For ~95% of full-attention key tiles, every key column in the tile sits strictly below the causal diagonal and outside the 16-token relative-bias window (`!Sliding && !tile_has_rel && (kb + BN - 1) <= tile_pos_min`). Adding a branchless interior-tile fast path that skips causal checks, SWA bounds, rel-bias loads, and `isfinite()` shaved **~293 ms** off 32.7K prefill (`9,406.9 → 9,113.8 ms`).
- **Cooperative LDS codebook staging (`routed_gu.hip`):** On CUDA, `INK_CODEBOOK` uses hardware `__constant__` memory; on HIP (`gfx1201`), `routed_codebooks.h` placed `grid_iq2_s[1024]` (8 KiB), `grid_iq2_xs[512]` (4 KiB), `grid_iq2_xxs[256]` (2 KiB), `grid_iq3_xxs[256]` (1 KiB), and `grid_iq1_s[2048]` (4 KiB) in `__device__ const` global memory. Inside `k_wmma_q8_gu_*_pair`, every lane performed random per-octet gather lookups against those tables inside the innermost WMMA loop, thrashing L1D cache. Staging the codebook cooperatively into LDS once per workgroup before `launch_tiles` (uniform early exit when `blockIdx.y >= counts[2]`) turned random global gathers into `ds_load_b32`/`ds_load_b64` and sped up `k_wmma_q8_gu_iq2_s_direct_pair` by **-7.3%** (taking 32.5K prefill up to `3,683.7 tok/s` on `LTO=off`, and `9,011.7 ms` / `3,627.6 tok/s` on full LTO).
- **Vectorized `k_ctrl_post_norm` (`ctrl_row.hip`):** Converted from 256 threads doing 9 scalar loads across 4 buffers + 3-barrier `tg_sum` to 192 threads × 3 `float4`s (matching `k_mix`'s coalesced layout, 1 `__syncthreads()`), achieving ~494 GB/s (close to GDDR6 saturation).

### 5. Wave 3D: Per-Window Confidence Gating + Eliminating Mid-Turn Graph Wipes

The largest single decode gain in Wave 3 came from per-window confidence gating paired with fixing repeated KV-growth graph invalidations:

- **DFlash2 `conf[0..6]` dynamic verify width:** `DFlash2Drafter::draft()` was *already* computing `conf[0..6]` (Top-16 softmax probability for each of the 7 proposed tokens) on GPU—and `bridge.hip` was simply throwing the pointer away. Exposing `conf` through `ink_draft_propose` and having `k_verify_pack` copy those 7 floats into `receipt[8..15]` let `verify_proposals` read both the valid token prefix and all 7 confidences in the **exact same single 60-byte D2H transfer** (zero extra kernels, zero extra syncs, zero extra VRAM). On the CPU, `AdaptiveSpecWidth::choose_with_conf` calibrates each depth online (`alpha_d = (conf_accepted_d + prior) / (conf_sum_d + prior)`) and picks `W ∈ 2..=cap` maximizing `E[keep(W) | conf] / cost(W)`. Uncertain tokens shrink to `W2`/`W3`; high-confidence boilerplate widens to `W5`.
- **The 64-token KV-growth graph-wipe bug (`lib.rs`):** While inspecting the first Wave 3D diagnostics, we noticed a single 256-token prompt was printing **`whole W4 HIP graph: build_ms=3.7` six times**—between **11 and 23 total HIP graph builds** (~70–90 ms wasted) in one short generation. The culprit was `cache::reserve_dense`, which grows KV by `required + required / 16` rounded up to `MIN_CAP = 64`—i.e., linear `+64`-row steps (`64 → 128 → 192 → 256 → 320`), interleaved with `grow_tape` resizing `toks` at `65 → 130 → 260`. Every single resize called `clear_whole_decode()` and wiped every cached verify graph `W2..W8`. Pre-reserving dense KV and token-tape capacity once at `Session::generate` entry (capped at `+512 + WIDTH` rows, leaving `reserve_dense` untouched for its unit tests and `serve` admission budgets) dropped builds from **11–23 → 3–4** per 256-token turn.

Measured head-to-head (`INK_CONF_GATE=0` vs `INK_CONF_GATE=1`, same `LTO=off` binary, with turn pre-reserve active), Wave 3D won **10 out of 10 runs**:

| Mode | `INK_CONF_GATE=0` | `INK_CONF_GATE=1` | Gain |
| :--- | ---: | ---: | ---: |
| Greedy 5-prompt mean | 132.92 tok/s | **141.76 tok/s** | **+6.66%** |
| Sampled (`--temp 0.7`) 5-prompt mean | 126.10 tok/s | **134.52 tok/s** | **+6.68%** |

## What Worked in Wave 4: `KV4 Sparse` Segmented Graphs, GPU `ColdCache`, Spilling Wide Prefill, and WHT2 Fast Paths

After Wave 3 saturated short-context dense `KV8`, the largest remaining gap was `KV4 sparse` (`--kv4 sparse` and automatic `KV8 → KV4` long-context migration), which previously ran ungraphed at **56.7 tok/s** short-context and thrashed PCIe (`221.7 GiB` H2D, `731 tok/s`) when spilling to system RAM. Four coordinated changes closed that gap:

1. **Segmented paged HIP verify graphs (`verify_graph.rs`):** Captured the 9 non-full-attention segments around the 8 WHT2 full-attention pager cuts into reusable HIP graphs with a pre-allocated `EXT` SWA ring and coalesced empty cold-batch centroid folds. Pure short-context `--kv4 sparse` decode jumped **+117.1%** (**`56.7 → 123.2 tok/s`**, 93% of FP16, 85% of dense KV8).
2. **GPU-resident scan-resistant `ColdCache` (`cache/pager/wht/cold.rs`):** Replaced per-step full PCIe fetches of spilled RAM pages with a GPU-resident cold-page cache (`COLD_CACHE_TIERS = [2048, 1536, 1024, 768, 512, 256, 128, 64]` sized proportionally to headroom), double-buffered dynamic page tables, coalesced contiguous-slot H2D DMAs, single-pass `fold` over `0..hot.start`, and frequency-capped (`4`, aged `>>= 1` every `32` calls) + MRU-probation eviction (eliminating cyclic 8-visit Belady thrashing under pure LRU, where hit rate was `0.0%` whenever the `~1,520`-page 8-visit working set exceeded a small cache). Verified against the GPU oracle (`3.353e-9` max abs attention error, `0` H2D bytes on warm pass 2).
3. **Persistent spilling wide prefill & `max_split=1` KV4 arenas (`serve/quantum.rs`, `model/arena.rs`, `serve/concurrent.rs`):** Kept WHT wide prefill alive across `Phase::Capture` (avoiding ROCm `sysfs` `pci_free` stale-allocator false OOMs that previously dropped `w=2176` back to `w=256` at `pos=10,880`), enabled `solo` wide prefill and decode graphs under `--active-device-kv-mib`, and specialized pure KV4 wide arenas to `max_split=1` (**-26%** wide arena VRAM: `-173 MiB` at `B1024`, `-347 MiB` at `B2048`).
4. **Hoisted WHT2 HIP kernels (`wht_attention.hip`):** Hoisted 2-bit `Wht2` sketch loads/decoding out of the `r=0..16` query-group and `h=0..3` head loops in `k_wht_select`, specialized `accumulate_centroid` for `sp::Wht2` (`logf(128)` fast path), and hoisted KV4 scales out of inner loops in `dot_kv4_group` and `accumulate_page<true>`.

| Wave 4 Workload (RX 9070 XT, `--model iq3`) | Before Wave 4 | After Wave 4 (`56ddedf6`) | Gain |
| :--- | ---: | ---: | ---: |
| **Pure short-context `--kv4 sparse` decode (Criterion)** | 56.7 tok/s | **123.2 tok/s** | **+117.1% (2.17×)** |
| **`129.5K` forced RAM spill prefill (512 MiB cap, 91% RAM)** | 731 tok/s (`177.1 s`, `B256`) | **1,380 tok/s (`93.8 s`, `B2048`)** | **+88.8%** |
| **`129.5K` forced RAM spill PCIe H2D traffic** | 221.7 GiB | **66.1 GiB (`81.0%` hit, 768-pg)** | **-70.2% (3.36× less)** |
| **`129.5K` forced RAM spill post-prefill decode** | 48.8 tok/s | **53.9 tok/s** (exact recall) | **+10.5%** |
| **Live uncapped `KV8→KV4` RAM spill decode (`45K–267K`)** | — | **90–149 tok/s (`92–98%` hit, 2048-pg)** | resident-like decode |
| **`kv4_sparse` verbatim needle wall time (`4K / 32K / 129.6K / 259.1K`)** | `8.3 / 38.6 / 165.0 / 369.5 s` | **`4.2 / 21.8 / 99.9 / 266.7 s`** (39/39 exact) | **-28% to -50% wall** |

## What Didn't Work (and Why)

The changes below looked plausible before profiling, lost in A/B measurements, and were reverted:

### 1. Fighting the Compiler with `__builtin_amdgcn_sched_barrier(0)`

- **Where it hurt (`matvec.hip`):** Adding `__builtin_amdgcn_sched_barrier(0)` inside the 4-token loop of `k_mv_q8_proj` and `k_mv_qk_proj` looked promising in `hipcc -S`—VGPRs dropped from **84 → 56** (jumping occupancy from 12 to 16 waves/SIMD). On the GPU, however, it **regressed `k_mv_q8_proj` by +38%**, `k_mv_qk_proj` by **+26%**, and 32.7K prefill by **+300 ms**. The barrier prevented LLVM from overlapping activation loads across the 4 tokens, turning a pipelined memory loop into four serial wait-for-load stalls.
- **Where it helped (`k_verify_q5_head` and `routed_gu.hip`):** In `k_verify_q5_head`, keeping `sched_barrier(0)` dropped VGPRs to **57** and sped the kernel up **-5.3%** (`820 → 776 µs`) because that kernel streams 318 MiB of `Q5_K` head weights from GDDR6 and benefits directly from wave-level DRAM latency hiding. Conversely, in `routed_gu.hip` (`k_wmma_q8_gu_*_pair`), *removing* the existing `sched_barrier(0)` caused LLVM to hoist live ranges across WMMA accumulators, raising VGPRs from **~91 → 217–248 VGPRs with 36 bytes/lane of scratch spills** (and `routed_down_q8.hip` jumped from 91 → 102 VGPRs).

**Takeaway:** `sched_barrier(0)` is a live-range containment tool, not a universal occupancy switch. Use it only when LLVM's scheduler would otherwise spill or starve a pure DRAM-streaming kernel; never blindly paste it into multi-token inner loops that rely on cross-token load pipelining.

### 2. Lowering `k_mv_q8_proj` from `NR = 2` to `NR = 1`

Dropping `k_mv_q8_proj` from 2 output rows per wave (`NR = 2`, 84 VGPRs) to 1 row (`NR = 1`, 57 VGPRs) raised theoretical occupancy to 16 waves/SIMD—and made the kernel **5.9% slower** (normalized ratio against `k_mmvq_grouped_down_nvfp4`: `0.905` for `NR = 2` vs. `0.958` for `NR = 1`). `NR = 2` halves activation `x` L1 loads and cuts workgroup dispatch overhead in half, which beats the extra 4 waves/SIMD on `gfx1201`. We kept `NR = 1` (`k_mv_q8_proj_1r`) strictly for small projections (`<= 256` rows) where `NR = 2` wouldn't even fill the 64 CUs.

### 3. Batching `k_ctrl_norm` Across 4 Tokens (`k_ctrl_norm_batch`)

In decode verification, `k_ctrl_norm` runs across 4 tokens; loading the controller weight matrix once and looping over all 4 tokens inside one grid seemed like an easy 4× weight-bandwidth win. In `rocprofv3`, it **regressed `k_ctrl_norm` from 2.3% → 3.0% of total decode time**. The reason: `k_ctrl_norm` uses a last-arrival workgroup reduction; batching 4 tokens forced 4 serial `__syncthreads()` and left one last-arrival CTA normalizing `4 × 2,304` channels serially, whereas 4 independent token CTAs ran in parallel and already hit the weight matrix in L2/MALL cache.

### 4. Dual ACE Compute Queues (Both Decode and Prefill)

RDNA 4 exposes multiple asynchronous compute engines (ACEs), so we tested two separate multi-queue overlap schemes:

- **Decode (fork/join inside captured verify HIP graphs):** Forking independent kernel pairs (`VerifySwaKvCommit || VerifyAttnCombine`, `mv_q8 || mv_qk`, `quantize_x_batch || route_group`) onto a second HIP stream using `hipEventRecord`/`hipStreamWaitEvent` inside graph capture regressed throughput by **-9.5%** (`122.77 → 111.07 tok/s`). Across 48 execution slots, that introduced **272 cross-queue HSA barrier nodes per verify window**; each hardware queue barrier costs ~8–10 µs, outweighing 3–6 µs of overlapped kernel time.
- **Prefill (coarse 1-fork / 1-join per layer):** To avoid barrier overhead, we tested one single fork/join per MoE layer in prefill, running the small sparse expert tail (`k_grouped_gu → k_grouped_down`) on stream 2 concurrently with the heavy dense WMMA expert path (`k_route_quantize_q8 → k_wmma_q8_gu_*_pair → k_routed_down_quant_q8 → k_routed_down_mmq_*_pair`) on stream 1. Even with only 48 forks total across the entire forward pass, it regressed **-5% to -14%** at every prompt length (32.7K: `9,113.8 ms` OFF vs. `9,808.2 ms` ON). On a 64-CU GPU, dense WMMA already saturates every CU and the MALL/GDDR6 bus; running sparse tails concurrently steals CU slots from the critical-path WMMA tiles and thrashes L2/MALL.

**Takeaway:** Multi-queue overlap on a single GPU only pays off when the primary stream leaves large CU bubbles *and* the overlap window is much longer than ~10 µs. Neither holds in Inkling's decode verify graph or `B256` prefill.

### 5. Accidental 49 KiB LDS Stack Promotion in `k_ctrl_post_norm`

While vectorizing `k_ctrl_post_norm` to 192 threads × 3 `float4`s, adding `#pragma unroll 1` to the `for (uint k = 0; k < 3; ++k)` loop over `float4 o[3]` looked harmless in C++. `hipcc -S` immediately caught `.group_segment_fixed_size` increasing from **24 bytes → 49,184 bytes** (48 KiB). Because `o[k]` became dynamically indexed under `#pragma unroll 1`, LLVM promoted the local array out of registers into LDS, which would have limited occupancy to 1 workgroup/CU. Replacing `float4 o[3]` with three explicit locals (`o0`, `o1`, `o2`) and a helper lambda restored `.group_segment_fixed_size: 24` with zero spills.

### 6. Earlier Retired Experiments (GGML Precomputed Gate/Up and CPU SIMD Offload)

Two earlier experiments were also retired after measurement:

- **GGML bridge precomputed gate/up:** Precomputing quantized inputs to feed into the GGML companion bridge added maintenance and staging complexity while native paired Q8 WMMA kernels (`routed_gu.hip`) beat it directly on `gfx1201`. Removed.
- **CPU SIMD projection offload:** Offloading small projections from packed multistream LoRA training onto bounded CPU SIMD kernels proved slower than keeping them on the GPU; kept only as a benchmark fixture rather than an active runtime path.

## Where the Remaining Headroom Lives

After Wave 3, the RX 9070 XT is close to GDDR6 and CU limits on `IQ3_XXS`:

- **Decode (`~138 tok/s` mean, `~162 tok/s` peak):** At `W4`, each verify window takes ~19–21 ms to read ~8–10 GB of unique active MoE experts + dense projections + 318 MiB `Q5_K` head across 48 slots—already running near effective GDDR6 + MALL bandwidth. Further large decode gains would require either higher drafter acceptance (e.g., training/distilling a stronger drafter or tree-structured verification) or lower-bit quantization (`IQ2`/`NVFP4` across more dense layers).
- **Prefill (`~3,630–3,900 tok/s`):** The top four kernels (`k_routed_down_mmq_nvfp4_direct_pair`, `k_wmma_q8_gu_iq3_xxs_direct_pair`, `k_mv_q8_wmma`, `k_wmma_q8_gu_iq2_s_direct_pair`) account for ~60% of 11K prefill time and are already running 64-token integer WMMA with LDS staging and zero `flat_load`s. At 32K+, `k_full_attn_tensor` becomes the dominant quadratic term, where sparse `KV4`/`WHT2` paging or hardware-native FP8/INT8 attention extensions become the main lever.

[^rdna4-occ]: On `gfx1201` (RDNA 4 Wave32), each CU has two SIMDs with 1,024 VGPRs per SIMD (maximum 16 waves/SIMD = 32 waves/CU) and 64 KiB of LDS per CU. Crossing 64 VGPRs drops occupancy from 16 waves/SIMD; crossing 80 drops below 12; crossing 96 drops below 10. Higher occupancy does *not* automatically win—as our `NR=1` and `sched_barrier` experiments proved—so ISA inspection is a diagnostic, never a substitute for timing.

[^flat-why]: In AMDGPU generic addressing, the hardware must check aperture tags on every `flat_load` to determine whether the pointer targets global memory, LDS, or private scratch, and the compiler must issue heavier combined waitcounts (`s_wait_loadcnt_dscnt`) because it cannot prove the load won't alias LDS.
