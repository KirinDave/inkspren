# Packed frozen weights on CUDA and ROCm

Running `train.py --weight-store packed --packed-module PATH --device cuda:N` keeps the shared differentiable suffix and FP32 LoRA optimizer while reading frozen model weights directly in their packed GGUF layout. Instead of dequantizing on the CPU, it uploads only the requested packed tensor or expert slices, decodes them to FP32 on the active PyTorch stream, and runs native GPU projections (`Y = X Wᵀ` and `dX = dY W`). The LoRA `A`/`B` matrices and the rest of the suffix still use the standard PyTorch autograd graph. These operators take arbitrary activation rows with no channel or visit semantics, and they aren't a full native model backward pass.

Two flags control how packed projections execute:

- `--packed-projection fused` runs on-the-fly packed projections without materializing decoded matrices.
- `--routed-dispatch serial|grouped|auto` controls routed experts independently. Grouped expert banks share the same packed cache budget, falling back to per-expert slices when a bank isn't resident. `auto` promotes only reused banks that fit without evicting unrelated weights, and is the default for fused packed training when `--device-budget-mib` and a nonzero cache are set (other setups default to `serial`).

## Building the GPU module

Compile from the repository root. Only the resulting device module is loaded at runtime—CUDA loads symbols through `libcuda`, and ROCm loads them from PyTorch's installed HIP runtime, so the module doesn't bundle a separate GPU runtime:

```sh
src=tools/multistream-lora/packed_decode.cu
inc=src/gpu/kernels
nvcc -x cu --fatbin -std=c++17 -O3 --fmad=false -I"$inc" \
  -gencode arch=compute_75,code=sm_75 -gencode arch=compute_89,code=sm_89 \
  "$src" -o packed.cuda
hipcc -x hip --genco --offload-arch=gfx1201 -mno-wavefrontsize64 \
  -mcode-object-version=5 -std=c++17 -O3 -ffp-contract=off -I"$inc" \
  "$src" -o packed.bundle
clang-offload-bundler -unbundle -type=o -targets=hipv4-amdgcn-amd-amdhsa--gfx1201 \
  -input=packed.bundle -output=packed.hsaco
```

## Validating and training

Start with `check_packed.py --model MODEL --packed-module MODULE --ggml-library ABS_LIB --ggml-sha256 SHA`. It uses the independent CPU decoder solely as a numerical reference, testing real model slices, `Q5_K` output-head row order, noncontiguous inputs, and input gradients.

Next, run both the CPU reference and the packed GPU arm on the same saved prefix (`episode.jsonl`, `trace/`, `readout.imsa`) and canonical GGUF:

```sh
common=(--model "$MODEL" --episode "$INPUT/episode.jsonl" --trace "$INPUT/trace" --readout "$INPUT/readout.imsa")
python tools/multistream-lora/train.py "${common[@]}" --device cpu \
  --ggml-library "$GGML" --ggml-sha256 "$GGML_SHA" --out cpu-reference
python tools/multistream-lora/train.py "${common[@]}" --device cuda:0 \
  --weight-store packed --packed-module "$MODULE" --cache-gib 4 --out packed-device
```

The packed arm refuses CPU dequantization library flags and unsupported packed types rather than silently falling back. `--cache-gib` caps persistent packed caching, decoded scratch holds at most one active matrix at a time, and two pinned upload slots are fenced before reuse. `phases.jsonl` tracks scratch, cache, actual packed host-to-device bytes, and wait counts separately.

Compare the packed run against the CPU reference using the same seed, rank, and 21 ticks—checking the zero-LoRA gate, full-vocabulary loss, full `A`/`B` gradients and updates (`step-*.pt`), and native IMSA export. Record the SHA-256 of the module and all inputs alongside your results, and don't infer GPU performance or numerical parity just from a successful compile.

For the portable input bundle, use the same `colab.py` preflight and receipt wrapper for both arms:

```sh
TOOL=tools/multistream-lora
module_sha=$(sha256sum "$MODULE" | cut -d ' ' -f 1)
python "$TOOL/colab.py" "$INPUT" --model "$MODEL" --device cpu \
  --ggml-library "$GGML" --ggml-sha256 "$GGML_SHA" --out cpu-reference
python "$TOOL/colab.py" "$INPUT" --model "$MODEL" --device cuda:0 \
  --packed-module "$MODULE" --packed-sha256 "$module_sha" --cache-gib 4 --out packed-device
python "$TOOL/compare_runs.py" cpu-reference packed-device "$INPUT/readout.imsa"
```

## Training across multiple episodes

To train across several episodes in sequence, repeat `--episode` and `--trace` in matching order. A single `--steps N` applies to every episode (default `2`), or you can repeat `--steps` once per episode for different step counts—for example, `--episode A.jsonl --trace trace-A --steps 1 --episode B.jsonl --trace trace-B --steps 2` trains on A once and B twice.

Every trace must match the same `--readout` and native Fast/Hidden contract. The trainer loads and validates each trace in order while keeping the model, weight store, LoRA module, and AdamW optimizer state alive across episode transitions, then writes a single `trained.imsa` after the final episode.

`phases.jsonl` breaks down runtime initialization, model `mmap`, store creation, optimizer setup, each episode's load/upload and zero-LoRA check, and each step's forward, backward, update, and recording costs. Step snapshots keep global zero-based numbering, and `settings.json` records the ordered episode identities. Measure overall command wall time separately to account for process startup and teardown.
