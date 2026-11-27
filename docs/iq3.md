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
GGML environment variables. They cover all four gate/up formats,
both down formats and physical expert scales. Busy prefill tiles use FP16
WMMA operands with FP32 accumulation; sparse tiles and singleton generation
keep the native FP32 path. Neither path promises bitwise GGML agreement.
The embedded quantization codebook data is from the pinned GGML revision;
see the [MIT notice](ggml-license.txt).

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

### Packed dense prefill

`INK_IQ3_PACKED_DENSE=1` opts native IQ3 Fast prefill into wave32 WMMA for
supported Q5_K/Q6_K attention input and output projections. Rows use FP16
operands with FP32 accumulation; results are not bit-exact against the vector
path. Short batches, ragged tails, Reference, and single-token generation
retain their existing kernels. The default and Q4 are unchanged.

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
