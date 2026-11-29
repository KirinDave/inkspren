# CUDA qualification on Colab

To run CUDA smoke tests and kernel oracles on Google Colab, enter the `#colab` Nix shell, which provides Python, Git, OpenSSH, and Colab CLI 0.8.0.

The test runner doesn't configure authentication for you, so you'll need an already-configured Colab CLI and SSH identity before running anything remotely. The Colab VM needs `nvidia-smi` and an `nvcc` that supports the target GPU architecture (SM). The Rust driver smoke test also needs NVRTC, CUDA driver API 12.0 or newer, `cargo`, and `rustc`. If Rust isn't installed on the VM, pass `--bootstrap-rust` to install Rust 1.99.1 there. Accelerator availability and compute-unit costs depend on your Colab account.

## Driver smoke test

Set `REV` to the reviewed Git commit containing the CUDA driver test. Every command runs in dry-run mode by default, so neither example below contacts Colab:

```sh
nix develop .#colab --command python3 tools/colab_test.py test --gpu T4 -s inkling-t4 --rev "$REV"
nix develop .#colab --command python3 tools/colab_test.py test --gpu L4 -s inkling-l4 --rev "$REV"
```

Add `--execute` to run against an **existing** named session. The runner checks that the VM has a matching GPU, compiles only for that architecture (`sm_75` on T4, `sm_89` on L4), and verifies that `gpu::driver::tests::graph_and_event_roundtrip` exists as an ignored Rust test before running it (a missing test fails the run rather than passing with zero tests).

Keep in mind what this smoke test actually covers: it exercises CUDA graph and event operations without loading a model. Passing it doesn't qualify tensor instructions, attention numerics, KV paging or `KV8`, or end-to-end model output. To run another reviewed ignored test on a supported GPU, pass `--exact-test MODULE::TEST`, and add `--iq3` only if that test needs the `cuda-iq3` feature. Neither switch downloads weights or runs model inference.

## Kernel oracle (FP16 and KV8)

Set `REV` to the reviewed Git commit containing [tests/gpu-kernels/oracle.cu](../tests/gpu-kernels/oracle.cu) and its matching kernel headers. This test needs `nvcc`, not Rust:

```sh
nix develop .#colab --command python3 tools/colab_test.py oracle --gpu T4 -s inkling-t4 --rev "$REV"
nix develop .#colab --command python3 tools/colab_test.py oracle --gpu L4 -s inkling-l4 --rev "$REV"
```

Add `--execute` to run on the existing named session. The runner ships only that committed oracle and the kernel sources, checks the GPU, and builds and runs two separate binaries—one for FP16 and one with `-DINK_KV8`. Both must pass. They validate the tensor adapters and scalar paged attention against numerical references, but they don't cover tensor paged attention, the Rust KV pager, CUDA graphs, or full inference.

## Session and source management

Every subcommand is a dry run unless you pass `--execute`. Commands that allocate a new VM (`up` and `burst`) also require `--allow-allocation`, append a random suffix to your session prefix, and print the actual session name:

- `burst` runs the test and stops the session afterward, even if the test fails. If allocation or cleanup gets interrupted, check the printed session name before retrying.
- `up` leaves the session running; stop it later with `down` using the **actual** printed name.

For example, when you're ready to allocate a VM and potentially spend compute units:

```sh
nix develop .#colab --command python3 tools/colab_test.py burst --gpu T4 -s inkling-t4 --rev "$REV" --execute --allow-allocation --bootstrap-rust
```

`test`, `burst`, and `sync` upload only the selected commit's three root Cargo build files and allowlisted text source files under `src/`. They never upload your working tree, `.git`, `tools/`, `experiments/`, models, or credentials. Still, review the printed file manifest and commit before executing, and don't put secrets in source files. The VM checks the archive hash before unpacking it. Test runs delete their temporary directory when finished; `sync --execute` prints the remote directory path and leaves it on the VM for inspection.

## Optional model transfer

Use these commands only when you want to place large GGUF files on the remote VM:

```sh
nix develop .#colab --command python3 tools/colab_test.py fetch-model -s inkling-l4 iq3 --execute
nix develop .#colab --command python3 tools/colab_test.py copy-model -s inkling-l4 /path/to/model.gguf --execute
```

`fetch-model` accepts `iq3` or `q4` and downloads the pinned public Unsloth `IQ3_XXS` or `UD-Q4_K_M` weights directly onto the VM. `copy-model` streams a single local `.gguf` file (it rejects directories, symlinks, and arbitrary destination paths). Both verify SHA-256 checksums and refuse to overwrite a different file already in `/content/inkling-models/`. Transferring a model doesn't check whether it fits or runs on that GPU.

To run the offline unit tests for the Colab runner itself:

```sh
python3 -B -m unittest -v tools.test_colab_test
```
