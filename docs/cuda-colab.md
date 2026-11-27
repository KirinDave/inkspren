# CUDA qualification on Colab

Use the `#colab` Nix shell for Python, Git, OpenSSH and Colab CLI 0.8.0.
The runner does not set up authentication. For execution, use an already
configured Colab CLI and SSH identity. The VM needs `nvidia-smi` and an `nvcc`
that supports the selected SM. The Rust driver smoke also needs NVRTC, CUDA
driver API 12.0 or newer, `cargo`, and `rustc`. If Rust is missing, explicitly
add `--bootstrap-rust` to install Rust 1.99.1 on the VM. Colab accelerator
availability and compute-unit charges depend on your account.

## Driver smoke

Set `REV` to the reviewed Git commit that contains the CUDA driver witness.
The default is dry-run; neither example contacts Colab:

```sh
nix develop .#colab --command python3 tools/colab_test.py test --gpu T4 -s inkling-t4 --rev "$REV"
nix develop .#colab --command python3 tools/colab_test.py test --gpu L4 -s inkling-l4 --rev "$REV"
```

Add `--execute` to test an **existing** named session. The runner verifies one
matching board and builds only for its SM (T4: `sm_75`; L4: `sm_89`). It checks
that `gpu::driver::tests::graph_and_event_roundtrip` is present as an ignored
Rust test before running it. A missing test is a failure, not a zero-test pass.
The smoke checks driver graph/event operations; no model is loaded. Neither
board's smoke result qualifies tensor instructions, numerical attention,
KV paging/KV8, or real-model output. For a reviewed oracle on a supported
board, select its fully qualified ignored test with `--exact-test MODULE::TEST`
and add `--iq3` only if that test needs the `cuda-iq3` feature. The switch does
not download weights or run model inference.

## Kernel oracle (FP16 and KV8)

Set `REV` to the reviewed Git commit containing `tests/gpu-kernels/oracle.cu`
and the matching kernel sources. This test needs `nvcc`, but not Rust:

```sh
nix develop .#colab --command python3 tools/colab_test.py oracle --gpu T4 -s inkling-t4 --rev "$REV"
nix develop .#colab --command python3 tools/colab_test.py oracle --gpu L4 -s inkling-l4 --rev "$REV"
```

Add `--execute` to use the existing named session. The archive contains only
that committed oracle and kernel sources. The runner checks the board, then
builds and runs separate FP16 and `-DINK_KV8` binaries; both must pass. These
check tensor adapters and scalar paged attention against numerical references.
They do not cover tensor paged attention, the Rust pager, graphs, or inference.

## Session and source management

All commands are dry-run unless you pass `--execute`. `up` and `burst` also
require `--allow-allocation`, append a random suffix to the supplied session
prefix, and print the actual name. `burst` stops the session it created after
its test, including a test failure. If allocation or cleanup is interrupted,
check the printed name before retrying. `up` leaves the session running; use
`down` with the **actual** name to stop it. For example, only when ready to
allocate and potentially pay:

```sh
nix develop .#colab --command python3 tools/colab_test.py burst --gpu T4 -s inkling-t4 --rev "$REV" --execute --allow-allocation --bootstrap-rust
```

`test`, `burst` and `sync` send only the selected commit's three root Cargo
build files and allowlisted text source under `src/`. They do not send the
working tree, `.git`, tools, experiments, models or credentials. Review the
printed manifest and the commit before opting in; don't put secrets in source.
The VM verifies the archive hash before extraction. Tests clean up their
scratch directory; `sync --execute` prints the new directory and leaves it on
the named VM for inspection.

## Optional model transfer

Use these only if you mean to store large GGUFs on the selected VM:

```sh
nix develop .#colab --command python3 tools/colab_test.py fetch-model -s inkling-l4 iq3 --execute
nix develop .#colab --command python3 tools/colab_test.py copy-model -s inkling-l4 /path/to/model.gguf --execute
```

`fetch-model` accepts `iq3` and `q4` and downloads pinned public Unsloth
IQ3_XXS / UD-Q4_K_M weights directly on the VM. `copy-model` streams one
explicit regular `.gguf` from the local machine; it does not accept directories,
symlinks or arbitrary destinations. Both verify SHA-256 and refuse to overwrite
an existing different file in `/content/inkling-models/`. Transferring a model
does not verify that it fits or runs on that board.

Run the offline runner tests with `python3 -B -m unittest -v tools.test_colab_test`.
