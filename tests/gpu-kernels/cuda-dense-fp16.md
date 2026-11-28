# CUDA dense FP16 projection differential

Run on the board matching `sm_75` (T4) or `sm_89` (L4):

```sh
nvcc -arch=sm_75 -std=c++17 -O3 --fmad=false -Isrc/gpu/kernels \
  tests/gpu-kernels/cuda_dense_fp16.cu -o /tmp/cuda-dense-fp16
/tmp/cuda-dense-fp16
```

The test compares the actual CUDA projection kernels using the native lane layout and the prior GFX12 adapter against an independent scalar oracle. It covers Q8_0, Q5_K and Q6_K; K512, 128 output channels, 16/32/48 tokens; both weight pointers; and input/output offsets and untouched guards. Dyadic inputs make this an exact test, without assuming arbitrary FP16 matrix products are exact against a scalar reduction. No GGUF file or inference session is needed.

For a comparison binary, compile both `q8_wmma.hip` and `qk_wmma.hip` with `-DINK_CUDA_DENSE_GFX12_LAYOUT`. Changing only the outer Rust environment without forwarding that define to the compiler does not select the adapter. The symbol names and dispatcher are identical. HIP always uses its original path. This test covers projections, not attention, routed experts, or single-token decode.
