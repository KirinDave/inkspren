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
./target/release/inkling chat -m "$IQ3_MODEL" --greedy
```

Native experts are the default and need no GGML library, companion, or
GGML environment variables. Fast uses staged Q8 for busy gate/up and down
tiles, Q8_1 for single-token generation, and packed WMMA for eligible
Q5_K/Q6_K attention projections. Sparse routes, short batches and ragged
rows keep their existing fallback kernels. These paths need not agree
bitwise with the FP16, FP32, or GGML paths. See the [MIT notice](ggml-license.txt)
for the embedded quantization codebooks.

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
INK_IQ3_EXPERTS=ggml ./target/release/inkling chat -m "$IQ3_MODEL" --greedy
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

### Experimental native gate/up for IQ3_XXS

With `INK_IQ3_EXPERTS=ggml`, you can compare just the native IQ3_XXS
gate/up kernel. Build the companion with its optional GU-input entry point:

```sh
tools/build-iq3-companion.sh target/iq3-companion --native-gu
INK_IQ3_EXPERTS=ggml INK_IQ3_NATIVE_GU=iq3-xxs \
  ./target/release/inkling chat -m "$IQ3_MODEL" --profile fast
```

This only replaces IQ3_XXS gate/up during single-token generation. It uses
the same native IQ3_XXS magnitude codebook. It keeps activations in FP32 instead of quantizing to Q8, so outputs need
not match GGML bitwise.
Other gate/up types, all down projections, scales, and prefill still use
the same companion code. Unset `INK_IQ3_NATIVE_GU` to compare against
GGML for all expert projections.
