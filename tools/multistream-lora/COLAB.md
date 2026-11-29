# Training seven-channel LoRA adapters on NVIDIA CUDA

Run this workflow on a Linux x86-64 Colab runtime with the notebook's NVIDIA PyTorch installation. Start from a `saved-prefix` bundle: prefix capture and LoRA training run in separate processes, so GPU weight residency from capture doesn't carry over into training. The trainer only updates the shared rank-limited suffix—it doesn't train the frozen native prefix or replace it with a Python approximation.

## Inputs and CPU dequantization library

1. **Bundle and model weights:** Use the matching source revision together with the sealed `saved-prefix` bundle (which contains the 21-tick teacher-forced episode, source readout, original row and tensor bytes, and `pins.json`—keep those files together). Download the canonical `unsloth/Inkling-2-Mini-GGUF` snapshot `8078d149286eec7193795413b9e0643da6d11fa1` (`Inkling-2-Mini-UD-IQ3_XXS.gguf`) and copy it to local notebook storage before training, since the decoder memory-maps it and rereads selected matrices during the backward pass.
2. **Python dependencies:** You only need Python 3.11+, NumPy, and NVIDIA PyTorch—no `transformers`, GGUF wheels, `bitsandbytes`, BF16 autocast, HIP, or Nix. The shared trainer computes in FP32 (including LoRA factors and AdamW) while keeping the existing straight-through FP16 boundaries, which works on T4 (`sm_75`) even without native BF16 support. `colab.py` logs GPU capability, PyTorch wheel architectures, CUDA runtime version, native BF16 support, and VRAM, and refuses to run on CUDA if your selected interpreter doesn't support it. If the preinstalled wheel can't execute on T4, create a separate Python 3.12 virtual environment with `torch==2.8.0` from `https://download.pytorch.org/whl/cu126` and `numpy==2.1.3` instead of modifying the default environment. Always check the actual wheel and driver recorded in `launch.json` rather than trusting the notebook GPU label.
3. **CPU reference dequantizer:** Build `libggml-base.so` from the pinned `llama.cpp` archive. The trainer only calls its exported CPU reference dequantization functions for `Q4_K` and `IQ2`/`IQ3`, not a CUDA GGML backend or GGML forward pass. The archive checksum below verifies the GitHub commit tarball (`codeload`), and `GGML_SHA` records the hash of the built library at runtime:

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

## Training and comparing CPU vs. CUDA runs

From the repository root (using the same `python` interpreter for every command):

```bash
TOOL=tools/multistream-lora
INPUT=/content/saved-prefix
MODEL=/content/Inkling-2-Mini-UD-IQ3_XXS.gguf
common=("$INPUT" --model "$MODEL" --ggml-library "$GGML" --ggml-sha256 "$GGML_SHA")
python "$TOOL/colab.py" "${common[@]}" --out /content/train-cuda --check
python "$TOOL/colab.py" "${common[@]}" --device cuda:0 --cache-gib 4 --out /content/train-cuda
python "$TOOL/colab.py" "${common[@]}" --device cpu --out /content/train-cpu
python "$TOOL/compare_runs.py" /content/train-cpu /content/train-cuda "$INPUT/readout.imsa"
```

What to expect:

- `--check` validates input checksums without initializing CUDA or creating output directories. Actual training runs require fresh output directories.
- `--cache-gib` caps retained GPU weight tensors, not total peak memory; inspect the allocator, RSS, and copy records in `phases.jsonl` for full memory behavior. You can run a single device arm at a time.
- `compare_runs.py` compares FP32 gradients and post-step `A`/`B` weights, verifies both native zero-LoRA gates, and checks the pass-2 FP16 payload and untouched readout bytes. It reports measured differences rather than assuming CPU and GPU match bit for bit.
- Keep the PyTorch version, input/model/decoder bytes, and CPU RNG seed identical between runs, and keep `settings.json`, `runtime.json`, `launch.json`, `zero-parity.json`, `phases.jsonl`, `updates.json`, both `step-*.pt` snapshots, and `trained.imsa` for the record.

## Capturing a new training prefix on NVIDIA

You can capture a fresh prefix using the same native seven-channel teacher-forced `Fast`/`Hidden` forward pass as ROCm. Build the ignored capture test with native CUDA IQ3 (requires `nvcc`, the Rust toolchain, and locked Cargo dependencies; this doesn't enable a public CUDA `multistream` CLI):

```bash
INK_CUDA_ARCHS=75,89 cargo test --locked --release --no-default-features \
  --features cuda-iq3,serve --bin inkspren --no-run
# Use the same CUDA visibility for build and invocation if needed.
CUDA_VISIBLE_DEVICES=0 INK_MS_LORA_MODEL="$MODEL" \
  INK_MS_LORA_EPISODE=/content/new/episode.jsonl \
  INK_MS_LORA_READOUT=/content/new/readout.imsa \
  INK_MS_LORA_CAPTURE=/content/new/trace \
  INK_CUDA_ARCHS=75,89 cargo test --locked --release --no-default-features \
  --features cuda-iq3,serve --bin inkspren -- --exact \
  gpu::multistream::prefix_trace::capture_lora_prefix --ignored --nocapture --test-threads=1
```

Export all three trace files together with the exact model, episode, and readout files. Before moving the bundle off the capture host, seal it with `python "$TOOL/seal_prefix.py" /content/new "$MODEL"`—this checks the episode and readout against the capture's original paths and pins their hashes along with the model and trace. The manifest, rows, and tensors must all agree on the episode, tick traversal, cut point, and sizes, and the trainer re-verifies native logits and downstream states before applying any update. When validating a newly captured prefix, always compare CPU and CUDA training against that **same** prefix; mixing a ROCm capture with a CUDA capture confounds capture differences with training differences.
