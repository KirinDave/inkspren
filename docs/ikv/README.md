# Inkspren cartridges

An `.ikv` cartridge is a pre-compiled key-value (KV) cache snapshot of a file or directory that `inkspren` can mount directly instead of re-prefilling the text from scratch. All cartridge commands live under `inkspren cartridge`—there isn't a separate executable. Run `inkspren cartridge --help` to see every action and option.

```sh
inkspren cartridge inspect snapshot.ikv
inkspren cartridge pack --model /path/to/model.gguf --input notes.txt --output snapshot.ikv
inkspren cartridge read --model /path/to/model.gguf --ikv snapshot.ikv --prompt 'Summarize the notes.'
```

What each action needs:

- `inspect` reads cartridge metadata without loading a model or touching a GPU.
- `pack` and `read` require either Metal on macOS or a Linux x86-64 build with `--features cartridge` (for ROCm; add `rocm-iq3` for native IQ3 models).
- On ROCm, mounting an existing cartridge requires `--import-known-cartridge` to confirm that you built it with the same model weights, guidance mode, and cache layout. If you want to compare against fresh text prefill instead, pass `read --source notes.txt --raw-source`.
- On ROCm native IQ3 builds, `cartridge read` keeps **DFlash2** speculative drafting active after mounting `IKV1` cartridges (`--drafter auto`, default; pass `--drafter off` to disable). DFlash2 seeks its tagged 2048-token sliding-window ring to the mounted end position and populates from the question and generated tokens while the target verifies against the full mounted KV cache. (A future `IKV2` format can store an optional trailing DFlash2 ring section for warm token-1 drafting; **DSpark** cannot skip its global attention history and falls back to target-only decoding on mounted cartridges.)
- `verify` is the ROCm round-trip diagnostic.
- `pack --plain` (Linux) stores one file's text alone: no `// === FILE` frame line and no conditioning prefix. Use it for a cartridge that a stream mounts (`"cartridges": [...]` in `POST /v1/streams`): a stream mounts at position 0 with nothing in front, so a plain 16-bit cartridge gives it what a prefill of the same text gives. Without `--plain`, a cartridge is made for a place inside a chat prompt. `read --source` compares against the framed text, so it refuses a plain cartridge; mount one without `--source`.
- `check`, `task-bench`, `harness`, and `tui` require Metal.

Two flags that are easy to mix up: `--kv-bits` chooses the on-disk cartridge precision (`3`, `4`, or `16` bits) and is independent of the precision used by the live KV cache in memory. In the Metal harness, `--top-k-pages` sets how many sparse attention pages to retrieve, not the sampler's top-k token count.
