# Building with IQ3 on ROCm

Build with `rocm-iq3` for `run`, `chat`, `bench`, and `check` on `gfx1201`.
Use `rocm-iq3,serve` to enable the loopback Messages API. The Q4 build does
not need the IQ3 companion. Dense projections use native GGUF decoding for
Q5_K and Q8_0; see the [GGML notice](ggml-license.txt).

These sources and libraries are supplied locally, not included in a fresh clone. From the repository root:

```sh
nix develop "path:$PWD#iq3"
```

Build and run with the local GGML and bridge sources:

```sh
ggml="$PWD/experiments/012-stock-rocm-comparison/runs/20261123T024607Z"
export INK_GGML_SOURCE="$ggml/source"
export INK_GGML_LIB_DIR="$ggml/build/bin"
export INK_IQ3_COMPANION_SOURCE="$PWD/experiments/139-native-b1-expert-epilogue/runs/20261125T0225-guarded-build/companion/source"
cargo build --locked --release --features rocm-iq3
tools/build-iq3-companion.sh target/iq3-companion
export INK_IQ3_BRIDGE="$PWD/target/iq3-companion/liberisinky-iq3-bridge.so"
export LD_LIBRARY_PATH="$INK_GGML_LIB_DIR:$INK_IQ3_RUNTIME_LIBS"
./target/release/inkling chat -m "$IQ3_MODEL" --greedy --reuse-prefix-tokens 1024
```

With `rocm-iq3,serve`, start the [Messages API](../README.md#messages-api):

```sh
./target/release/inkling serve -m "$IQ3_MODEL" --port 8899
```
### Experimental native gate/up for IQ3_XXS

The default uses the pinned GGML companion for all expert projections. To
try the native wave32 kernel, build the companion with its optional GU-input
entry point, then set `INK_IQ3_NATIVE_GU`:

```sh
tools/build-iq3-companion.sh target/iq3-companion --native-gu
INK_IQ3_NATIVE_GU=iq3-xxs ./target/release/inkling chat -m "$IQ3_MODEL" --profile fast
```

This only replaces IQ3_XXS gate/up during single-token generation. It uses
the IQ3_XXS magnitude codebook from the SHA-256-pinned MIT-licensed GGML
header. The kernel and wave reduction are native; they keep activations in
FP32 instead of quantizing to Q8, so outputs need not match GGML bitwise.
Other gate/up types, all down projections, scales, and prefill still use
the same companion code. Unset `INK_IQ3_NATIVE_GU` to restore GGML.
