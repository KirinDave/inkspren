# Packed frozen weights on CUDA and ROCm

`train.py --weight-store packed --packed-module PATH --device cuda:N` keeps the shared differentiable suffix and FP32 LoRA optimizer. It reads packed tensor or expert ranges from the GGUF, uploads only the requested packed bytes, decodes FP32 on the active Torch stream, and runs native GPU projections `Y = X Wᵀ` and `dX = dY W`. A/B and the rest of the suffix use the existing autograd graph. These operators consume arbitrary activation rows and have no channel or visit semantics. This is not a complete native model backward pass.

`--packed-projection fused` selects on-the-fly packed projections. Routed experts can independently use `--routed-dispatch serial`, `grouped`, or `auto`. Grouped banks use the same packed cache budget; unavailable banks use selected per-expert slices. `auto` promotes only reused banks that fit without evicting unrelated weights. It is the default for fused packed training with `--device-budget-mib` and a nonzero cache; other configurations default to serial.

Build from the repo root. Only the resulting device module is loaded: CUDA uses `libcuda`, while ROCm loads symbols from Torch’s own installed HIP runtime. No separate linked GPU runtime is carried in the module.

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

On the approved device, start with `check_packed.py --model MODEL --packed-module MODULE --ggml-library ABS_LIB --ggml-sha256 SHA`; this uses an independent CPU decoder for the reference only. It exercises real model slices, Q5_K head row order, noncontiguous inputs and actual input gradients. Then use the exact Work161 saved prefix (`episode.jsonl`, `trace/`, `readout.imsa`) and canonical GGUF for all arms:

```sh
common=(--model "$MODEL" --episode "$INPUT/episode.jsonl" --trace "$INPUT/trace" --readout "$INPUT/readout.imsa")
python tools/multistream-lora/train.py "${common[@]}" --device cpu \
  --ggml-library "$GGML" --ggml-sha256 "$GGML_SHA" --out cpu-reference
python tools/multistream-lora/train.py "${common[@]}" --device cuda:0 \
  --weight-store packed --packed-module "$MODULE" --cache-gib 4 --out packed-device
```

The packed arm refuses CPU dequant library arguments and unsupported packed types; no silent fallback. The byte budget bounds persistent packed caching; decoded scratch contains at most one active matrix and two pinned upload slots are fenced before reuse. Scratch, cache, actual packed H2D bytes and wait counts are separate in `phases.jsonl`. Compare against the CPU run at the same seed, rank and 21 ticks: zero-LoRA gate, full-vocabulary loss, full A/B gradients and updates (`step-*.pt`), and native IMSA export. Hash the selected module and inputs with results. Do not infer GPU performance or parity from module compilation alone.

For the portable input packet use the same preflight and receipt wrapper for both arms:

```sh
TOOL=tools/multistream-lora
module_sha=$(sha256sum "$MODULE" | cut -d ' ' -f 1)
python "$TOOL/colab.py" "$INPUT" --model "$MODEL" --device cpu \
  --ggml-library "$GGML" --ggml-sha256 "$GGML_SHA" --out cpu-reference
python "$TOOL/colab.py" "$INPUT" --model "$MODEL" --device cuda:0 \
  --packed-module "$MODULE" --packed-sha256 "$module_sha" --cache-gib 4 --out packed-device
python "$TOOL/compare_runs.py" cpu-reference packed-device "$INPUT/readout.imsa"
```

### Multiple episodes

Repeat `--episode` and `--trace` in the same order. A single `--steps N` applies to every episode (default 2); repeat it once per episode for different counts. For example, add `--episode A.jsonl --trace trace-A --steps 1 --episode B.jsonl --trace trace-B --steps 2` to train A/B/B. Both traces must match the same `--readout` and native Fast/Hidden contract. Each trace is loaded and checked in order; the model and Store, LoRA module and AdamW state stay live across transitions. The trainer exports one `trained.imsa` after the final episode.

`phases.jsonl` separates runtime initialisation, model mmap, Store creation, optimiser setup, each episode's load/upload and zero-LoRA check, and each step's forward/backward/update/record costs. Step snapshots keep their global zero-based numbering; settings record the ordered episode identities. Measure command wall time separately for process start and teardown.
