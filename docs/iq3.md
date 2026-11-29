# ROCm IQ3 Fast Path

Default Linux builds include `rocm-iq3`, `serve` (with `vision`), and `cartridge`. For a minimal ROCm + IQ3 build, use `--no-default-features --features rocm-iq3`. See [ggml-license.txt](ggml-license.txt) for the embedded quantization codebook notice.

## Quick start

Omitting `--model` lets `--model auto` pick a registered checkpoint based on free VRAM (`iq3` on 16 GiB GPUs), or point `--model` at a local GGUF file:

```sh
nix develop --command cargo build --release --locked
./target/release/inkspren chat --model iq3
```

The native ROCm backend handles all dense, MoE, attention, and speculative-drafting kernels directly—no GGML library or companion bridge is required.

## Kernel architecture (`--profile fast`, default)

### Dense projections and norms
- **GGUF formats:** Decodes `Q4_K`, `Q5_K`, `Q6_K`, and `Q8_0` natively from GGUF without dequantizing weights to FP16 in VRAM.
- **Prefill:** Eligible `Q5_K` and `Q6_K` dense projections run packed FP16 Wave Matrix Multiply-Accumulate (WMMA) kernels (`qk_wmma.hip`).
- **Decode and verify:** Single-token and multi-token verify dense projections quantize activations on the fly to `Q8_1` and run vectorized `Q8_1` GEMV (`mv_q8_proj`).

### Routed MoE experts
Native ROCm expert kernels decode mixed-quant Unsloth GGUF expert stacks directly (`IQ3_XXS`, `IQ2_S`, `IQ2_XXS`, `IQ2_XS`, and `IQ1_S` for gate/up; `NVFP4`, `IQ4_NL`, and `Q2_0` for down):
- **Prefill (`native_experts.rs`):** High-occupancy expert tiles use fused `Q8` integer WMMA (`k_wmma_q8_gu_*` and `k_routed_down_mmq_*`, including paired gate/up + down tiles where eligible). Low-occupancy routes and ragged tails use grouped sparse / FP16 WMMA fallbacks.
- **Decode and speculative verify (`routed_mmvq.hip`):** Single-token decode and `W2..W8` speculative verification use grouped `Q8_1` MMVQ kernels with fused SiLU-gated activation and routed reduction.

### Attention, KV cache, and HIP graphs
- **KV cache:** Native ROCm IQ3 Fast/Hidden sessions (`run`, `chat`, `serve`) default to dense 8-bit KV (`KV8`) from token zero—halving KV VRAM and speeding up long-context attention—and automatically migrate older full-attention pages to sparse 4-bit Walsh-Hadamard KV (`KV4` with `WHT2` page selection) under VRAM pressure. Pass `--kv-exact` for guaranteed FP16 end-to-end, or `--kv4 full` / `--kv4 sparse` to start in 4-bit KV from token zero.
- **HIP graphs:** Wide prefill chunks, whole-step scalar decode (`whole_B1`), and adaptive `W2..W8` speculative verification (`verify_graph`) are captured into HIP graphs to minimize launch overhead.

Because the `fast` profile uses quantized activation dot products, WMMA accumulation, and different reduction orders, outputs won't match FP16, FP32, or GGML bit for bit. Pass `--profile reference` to compare against the reference schedule.

### Speculative drafting (`--drafter auto`)
- **`DFlash2` (default):** Native 5-layer bidirectional SWA-2048 drafter (~549 MiB total VRAM, 1 static HIP graph) that shares the target's resident `Q5_K` output head directly via a 7-row `fdot2` kernel (`df2_q5k_lm_head_m7_kernel`) with no head repacking, paired with an adaptive `W2..W8` verifier. Its tagged 2048-token sliding-window ring can also seek cleanly to any position on target-only resumes and mounted `IKV1` cartridges.
- **`DSpark` (fallback):** Native 3-layer (2 local + 1 global) drafter used if only DSpark is cached or explicitly requested via `--drafter dspark`.

### Cold expert staging under tight VRAM
If the full model doesn't fit in VRAM alongside KV headroom, `inkspren` keeps dense projections, the output head, and hot middle-layer expert banks resident on the GPU while streaming remaining cold expert banks on demand through one bounded staging buffer. Live KV paging is separate and does not evict resident expert banks after startup.

## Fine-grained native kernel overrides

To keep the `fast` schedule while disabling individual native kernels for debugging or measurement, use these environment variables:

| Override | Effect |
| --- | --- |
| `INK_IQ3_Q8_GU=0` | Use FP16 WMMA instead of Q8 WMMA for busy gate/up tiles. Set to `1` to enable Q8 on `IQ3_XXS` only (`all` is the `fast` default). |
| `INK_IQ3_Q8_DOWN=0` | Use FP16 WMMA instead of Q8 MMQ for busy down tiles. |
| `INK_IQ3_MMVQ=off` | Use FP32 expert kernels for single-token / grouped decode. Set to `gu` to use `Q8_1` for gate/up only (`full` is the `fast` default). |
| `INK_IQ3_PACKED_DENSE=0` | Disable packed `Q5_K` and `Q6_K` WMMA attention/dense projections. |

## Comparing against a pinned GGML build

To benchmark or validate native experts against an external pinned GGML build (requires all weights to fit in VRAM), set `INK_IQ3_EXPERTS=ggml` (full GGML experts) or `INK_IQ3_EXPERTS=hybrid` (GGML prefill + native decode):

```sh
nix develop "path:$PWD#iq3"
export INK_GGML_SOURCE=/path/to/pinned/ggml-source
export INK_GGML_LIB_DIR=/path/to/pinned/ggml-libraries
export INK_IQ3_COMPANION_SOURCE=/path/to/pinned/companion-source
cargo build --locked --release --features rocm-iq3
tools/build-iq3-companion.sh target/iq3-companion
export INK_IQ3_BRIDGE="$PWD/target/iq3-companion/liberisinky-iq3-bridge.so"
export LD_LIBRARY_PATH="$INK_GGML_LIB_DIR:$INK_IQ3_RUNTIME_LIBS"
INK_IQ3_EXPERTS=ggml ./target/release/inkspren chat --model "$IQ3_MODEL" --greedy
```
