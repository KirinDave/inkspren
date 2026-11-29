# Running IQ3 models on ROCm

Default Linux builds already include `rocm-iq3`, `serve` (with `vision`), and `cartridge`. If you want a minimal build with only ROCm + IQ3, build with `--no-default-features --features rocm-iq3`. Dense projections decode `Q5_K` and `Q8_0` natively from GGUF; see [ggml-license.txt](ggml-license.txt) for the embedded quantization codebook notice.

## Quick start

Point `IQ3_MODEL` at your local IQ3 GGUF file (or omit `--model` to let `auto` pick based on free VRAM), then build and launch chat:

```sh
nix develop "path:$PWD"
cargo build --locked --release
./target/release/inkspren chat --model "$IQ3_MODEL" --greedy
```

The native ROCm expert kernels are the default. You don't need a GGML library, companion bridge, or GGML environment variables to use them.

Under the `fast` profile, the engine uses staged 8-bit (`Q8`) tiles for busy gate/up and down projections, `Q8_1` for single-token generation, and packed Wave Matrix Multiply-Accumulate (WMMA) kernels for eligible `Q5_K` and `Q6_K` attention projections. Sparse routes, short batches, and ragged rows fall back to the existing kernels. Because these paths use different arithmetic and reduction orders, they won't match FP16, FP32, or GGML outputs bit for bit.

### Handling VRAM pressure with cold expert staging

If the full native model doesn't fit in VRAM, `inkspren` keeps the dense projections and output head resident on the GPU and prioritizes keeping expert weight banks from the repeated middle layers resident as well. Any remaining cold expert banks stay in the GGUF file and are loaded on demand through one bounded GPU staging buffer. Staging lowers initial VRAM usage at the cost of extra host-to-device transfers. Live KV cache paging is separate and won't evict resident expert banks after startup. Note that the GGML and hybrid comparison modes below still require all weights to fit in VRAM.

## Comparing against a pinned GGML build

If you want to benchmark or validate native experts against GGML, set `INK_IQ3_EXPERTS=ggml`. This mode requires local, trusted GGML sources, libraries, and companion bridge sources (they aren't bundled in this repository):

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

### Hybrid comparison mode

With that same pinned companion setup, you can set `INK_IQ3_EXPERTS=hybrid` to run prompt prefill through GGML and single-token generation through the native projections. It shares the resident weights and only allocates single-token native scratch space. This exists for side-by-side comparison, not as a fallback for the native path.

### Fine-grained native kernel overrides

Passing `--profile reference` switches the whole run to the Reference policy. If you want to stay on the `fast` schedule while turning off individual kernels for debugging or measurement, use these environment variables:

| Override | Effect |
| --- | --- |
| `INK_IQ3_Q8_GU=0` | Use FP16 WMMA instead of Q8 for busy gate/up tiles. Set to `1` to enable Q8 on `IQ3_XXS` only. |
| `INK_IQ3_Q8_DOWN=0` | Use FP16 WMMA instead of Q8 for busy down tiles. |
| `INK_IQ3_MMVQ=off` | Use FP32 expert kernels for single-token generation. Set to `gu` to use `Q8_1` for gate/up projections only. |
| `INK_IQ3_PACKED_DENSE=0` | Use unpacked `Q5_K` and `Q6_K` attention projections. |
