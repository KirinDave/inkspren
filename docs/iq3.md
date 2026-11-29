# Building with IQ3 on ROCm

Build with `rocm-iq3` for `run`, `chat`, `bench`, and `check` on `gfx1201`.
Use `rocm-iq3,serve` to enable the loopback Messages API. The Q4 build does
not need the IQ3 companion. Dense projections use native GGUF decoding for
Q5_K and Q8_0; see the [GGML notice](ggml-license.txt).

## Quick start

Set `IQ3_MODEL` to the path of your IQ3 GGUF.

```sh
nix develop "path:$PWD"
cargo build --locked --release --features rocm-iq3
./target/release/inkspren chat -m "$IQ3_MODEL" --greedy
```

Native experts are the default and need no GGML library, companion, or
GGML environment variables. Fast uses staged Q8 for busy gate/up and down
tiles, Q8_1 for single-token generation, and packed WMMA for eligible
Q5_K/Q6_K attention projections. Sparse routes, short batches and ragged
rows keep their existing fallback kernels. These paths need not agree
bitwise with the FP16, FP32, or GGML paths. See the [MIT notice](ggml-license.txt)
for the embedded quantization codebooks.

When the native weights do not fit, dense projections and the output head
stay resident. Placement favours expert banks in the repeated layers; the
cold banks remain in the GGUF, and requested experts share one bounded GPU
staging allocation. Staging reduces initial VRAM requirements at the cost
of host-to-device transfers. Live KV paging is separate and does not evict
expert banks after startup. The explicit GGML and hybrid comparisons still
require resident weights.

## Pinned GGML comparison

Select `INK_IQ3_EXPERTS=ggml` explicitly to compare with the GGML companion.
It requires trusted local GGML and bridge inputs; they are not distributed here.

```sh
nix develop "path:$PWD#iq3"
export INK_GGML_SOURCE=/path/to/pinned/ggml-source
export INK_GGML_LIB_DIR=/path/to/pinned/ggml-libraries
export INK_IQ3_COMPANION_SOURCE=/path/to/pinned/companion-source
cargo build --locked --release --features rocm-iq3
tools/build-iq3-companion.sh target/iq3-companion
export INK_IQ3_BRIDGE="$PWD/target/iq3-companion/liberisinky-iq3-bridge.so"
export LD_LIBRARY_PATH="$INK_GGML_LIB_DIR:$INK_IQ3_RUNTIME_LIBS"
INK_IQ3_EXPERTS=ggml ./target/release/inkspren chat -m "$IQ3_MODEL" --greedy
```

### Hybrid comparison

With the same pinned companion setup, `INK_IQ3_EXPERTS=hybrid` uses GGML
for all prompt work and native projections for single-token generation.
It shares the resident weights and adds only single-token native scratch.
This is a comparison mode, not a required fallback for the native path.

### Native comparison controls

`--profile reference` keeps the Reference policy. To keep Fast scheduling
while disabling individual kernels, set any of these overrides:

| Override | Effect |
| --- | --- |
| `INK_IQ3_Q8_GU=0` | Use FP16 WMMA for busy gate/up tiles. Use `1` for Q8 on IQ3_XXS only. |
| `INK_IQ3_Q8_DOWN=0` | Use FP16 WMMA for busy down tiles. |
| `INK_IQ3_MMVQ=off` | Use FP32 experts for native generation. Use `gu` for Q8_1 gate/up only. |
| `INK_IQ3_PACKED_DENSE=0` | Use unpacked Q5_K/Q6_K attention projections. |
