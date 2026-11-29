# Seven-channel LoRA on NVIDIA CUDA

Use a Linux x86-64 Colab runtime and the notebook's NVIDIA Torch. Start with the saved-prefix bundle: capture and training are separate processes, so GPU weight residency from capture does not carry into training. This trains only the shared rank-limited Work159 suffix; it does not train the frozen native prefix or replace it with a Python approximation.

## Inputs and decoder

- Use the Work161 source revision and the sealed `saved-prefix` bundle. The bundle contains the one 21-tick teacher-forced episode, source readout, original row and tensor bytes, and `pins.json`. Keep those files together. Use the canonical `unsloth/Inkling-2-Mini-GGUF` snapshot `8078d149286eec7193795413b9e0643da6d11fa1`, `Inkling-2-Mini-UD-IQ3_XXS.gguf`. Copy the model to local notebook storage before training; the decoder mmaps it and revisits selected matrices in backward.
- Python 3.11+, NumPy and NVIDIA Torch are the only Python runtime dependencies. No `transformers`, GGUF wheel, bitsandbytes, BF16 autocast, HIP, or Nix. The shared trainer computes in FP32 (including factors and AdamW) with the existing straight-through FP16 boundaries. This applies to T4/compute 7.5, which has no native BF16. `colab.py` records capability, Torch wheel archs, CUDA runtime, native BF16 support and VRAM, and refuses CUDA if the selected interpreter lacks it. If the preinstalled wheel cannot execute on T4, use a separate Python 3.12 virtual environment with PyTorch's `torch==2.8.0` from `https://download.pytorch.org/whl/cu126` and NumPy `==2.1.3`; keep the default environment intact. Check the actual wheel and driver in `launch.json`, not just the notebook GPU label.
- Build the CPU dequantization library from the pinned llama.cpp archive. The trainer uses only exported CPU reference functions for Q4_K and IQ2/IQ3, not a CUDA GGML backend or GGML forward. The archive hash is for the GitHub commit tarball (`codeload`), and the build hash is for the actual library at runtime.

```bash
set -euo pipefail
commit=8a97fa98ab1a454709bbf5ac979661feaeadec40
curl -fL "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$commit" -o llama-ggml.tar.gz
printf '9fe50dd4e04ce5f8d0776735c6c548a21bf12478b834317ec7e479856031d2b2  llama-ggml.tar.gz\n' | sha256sum -c -
tar -xzf llama-ggml.tar.gz
cmake -S "llama.cpp-$commit" -B ggml-cpu -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DGGML_CPU=OFF -DGGML_CUDA=OFF \
  -DGGML_HIP=OFF -DGGML_OPENMP=OFF -DGGML_CCACHE=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF \
  -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_COMMON=OFF
cmake --build ggml-cpu --target ggml-base --parallel 4
GGML=$(realpath ggml-cpu/bin/libggml-base.so)
GGML_SHA=$(sha256sum "$GGML" | cut -d ' ' -f 1)
```

## Train and compare

From the Inkling checkout (use the selected `python` interpreter consistently):

```bash
TOOL=tools/multistream-lora
INPUT=/content/saved-prefix
MODEL=/content/Inkling-2-Mini-UD-IQ3_XXS.gguf
common=("$INPUT" --model "$MODEL" --ggml-library "$GGML" --ggml-sha256 "$GGML_SHA")
python "$TOOL/colab.py" "${common[@]}" --out /content/train-cuda --check
# Run on a GPU only after its resource scope is approved.
python "$TOOL/colab.py" "${common[@]}" --device cuda:0 --cache-gib 4 --out /content/train-cuda
python "$TOOL/colab.py" "${common[@]}" --device cpu --out /content/train-cpu
python "$TOOL/compare_runs.py" /content/train-cpu /content/train-cuda "$INPUT/readout.imsa"
```

`--check` validates bytes without initializing CUDA or creating an output. The actual runs require new directories. `--cache-gib` bounds retained GPU weight tensors, not total peak; use the allocator/RSS and copy records in `phases.jsonl`. A single lane can be run at a time. The comparison uses actual FP32 gradients and post-step A/B, verifies the two native zero-LoRA gates, and checks the pass-2 half payload and untouched readout bytes. It reports differences rather than assuming device bitwise equality. Match the Torch version, input/model/decoder bytes and the identical CPU RNG seed. Preserve `settings.json`, `runtime.json`, `launch.json`, `zero-parity.json`, `phases.jsonl`, `updates.json`, the two `step-*.pt` files and `trained.imsa`.

## Capture a new training prefix on NVIDIA

This is the same native seven-channel teacher-forced `Fast`/`Hidden` forward as the ROCm capture. Build the ignored capture test with native CUDA IQ3 (`nvcc`, Rust toolchain and locked Cargo dependencies); it does not enable a public CUDA `multistream` CLI.

```bash
INK_CUDA_ARCHS=75,89 cargo test --locked --release --no-default-features \
  --features cuda-iq3,serve --bin inkspren --no-run
# On an approved device. Use the same CUDA visibility for build and invocation if needed.
CUDA_VISIBLE_DEVICES=0 INK_MS_LORA_MODEL="$MODEL" \
  INK_MS_LORA_EPISODE=/content/new/episode.jsonl \
  INK_MS_LORA_READOUT=/content/new/readout.imsa \
  INK_MS_LORA_CAPTURE=/content/new/trace \
  INK_CUDA_ARCHS=75,89 cargo test --locked --release --no-default-features \
  --features cuda-iq3,serve --bin inkspren -- --exact \
  gpu::multistream::prefix_trace::capture_lora_prefix --ignored --nocapture --test-threads=1
```

Export the three trace files together, with the exact model, episode and readout identities. On the capture host run `python "$TOOL/seal_prefix.py" /content/new "$MODEL"` before moving the bundle. This checks the episode and readout against the capture’s original paths, then pins their bytes, the model and the trace. The raw manifest, rows and tensors must agree on the episode, tick traversal, cut and sizes; the shared trainer also checks native logits and downstream states before any update. For a newly captured prefix compare CUDA and CPU training from that **same** prefix; comparing CPU from a ROCm prefix with CUDA from a different capture confounds the training and capture backends.
