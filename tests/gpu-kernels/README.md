# Shared GPU kernel numerical smoke

Build from the repository root. Run the resulting executable only on an authorised device; compiling does not run it. Repeat the command with `-DINK_KV8` and a different output path for the encoded-cache case.

```sh
nvcc -arch=sm_75 -std=c++17 -O3 --fmad=false -Isrc/gpu/kernels \
  tests/gpu-kernels/oracle.cu -o /tmp/ink-gpu-oracle-t4
nvcc -arch=sm_89 -std=c++17 -O3 --fmad=false -Isrc/gpu/kernels \
  tests/gpu-kernels/oracle.cu -o /tmp/ink-gpu-oracle-l4
hipcc --offload-arch=gfx1201 -mno-wavefrontsize64 -x hip -std=c++17 \
  -O3 -ffp-contract=off -Wall -Wextra -Werror -Isrc/gpu/kernels \
  tests/gpu-kernels/oracle.cu -o /tmp/ink-gpu-oracle-rocm
```

The tensor fixture compares all 256 outputs for both the signed-byte and FP16 matrix adapters against scalar dots, using nonzero accumulators and three consecutive K tiles. The attention fixture runs the production scalar paged kernels with a pitched dense prefix, a published device page, a ragged page staged from host, and the current token. Its independent scalar softmax checks all 24 heads and includes the 1,024-row relative-score cutoff, current-row offset, gate and one sink. FP16 and KV8 are checked separately against their own encoded inputs. This does not exercise Rust pager admission, CUDA graph capture or end-to-end inference.
