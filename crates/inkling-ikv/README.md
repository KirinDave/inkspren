# Inkspren cartridges

Use `inkspren cartridge --help` for the command group. There is no separate executable.

```sh
inkspren cartridge inspect snapshot.ikv
inkspren cartridge pack --model /path/to/model.gguf --input notes.txt --output snapshot.ikv
inkspren cartridge read --model /path/to/model.gguf --ikv snapshot.ikv --prompt 'Summarize the notes.'
```

`inspect` works without a model or GPU. `pack` and `read` need Metal on macOS or a Linux x86-64 build with the `cartridge` feature (ROCm; use `rocm-iq3` for native IQ3). ROCm imports require `--import-known-cartridge`; use only a cartridge made with the same weights, guidance, and cache layout. To compare against fresh text prefill, use `read --source notes.txt --raw-source` instead. `verify` is the ROCm round-trip diagnostic; `check`, `task-bench`, `harness`, and `tui` require Metal.

`--kv-bits` selects the file codec (3, 4, or 16); it is independent of the live cache pool codec. In the Metal harness, `--top-k-pages` sets the sparse retrieval budget, not the sampler's candidate count.
