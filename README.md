# inkling

A native inference engine for Thinking Machines’ Inkling 2 Mini. It reads GGUF
weights and runs on Apple Silicon (Metal 4) or Linux (ROCm, `gfx1201`).

## Quick start

On macOS, build with `cargo build --release --locked`. On Linux, use the ROCm
shell:

```sh
nix develop --command cargo build --release --locked
```

Start a conversation with a Q4_K_M model:

```sh
./target/release/inkling chat -m /path/to/Inkling-2-Mini-Q4_K_M.gguf
```

Chat keeps context between turns; `/reset` starts over. For a single prompt,
use `run -p "your question"` or `run -f prompt.txt`. Use `-c` to set the context
window (default 16,384), `-n` to limit new tokens, and `--effort low` for a
shorter reasoning pass. `inkling --help` lists the other options.

## Linux (ROCm)

`run`, `chat`, and `serve` use LoopCD-Hidden guidance by default. Pass
`--loopcd off` for unguided generation. `INK_ROCM_DEVICE` selects the device
ordinal (default `0`). For IQ3 weights, build with `--features rocm-iq3`;
the default native backend needs no GGML installation. See [IQ3 setup](docs/iq3.md).

ROCm `run`, `chat` (including `/reuse`), `serve`, and `bench` default to the
Fast profile. Pass `--profile reference` to compare against the reference
schedule. Fast can use smaller kernels for short chunks or when a cache or
weight layout rules out an optimized kernel. Ordinary dense Q4 prefill can use
spare VRAM for wider chunks without changing weight placement. The scratch is
released before generation; cancellable requests keep their existing chunk size.
`check --ref` compares the selected
profile’s prompt logits against a supplied dump; `bench` remains greedy and
unguided.

Fast Q4 uses integer gate/up projections for busy experts during grouped
prefill. Set `INK_Q4_INTEGER_GU=0` to compare the original floating-point
projection without changing the profile. Sparse experts and single-token
decode keep their existing kernels.

`run`, `chat`, and `serve` accept `--kv-v8-on-spill`. The default is exact FP16.
With the flag, the pager can compress older sealed GPU values to lossy int8
when the next page would spill. Dense KV, keys, SWA, and recent/current pages
keep their original format. If a safe conversion cannot make room, pages
spill as usual. Private `/reuse` chat stays dense.

```sh
inkling run -m /path/to/model.gguf --kv-v8-on-spill -f prompt.txt
```

In ordinary local Q4 `chat`, enter `/reload` to reopen the model and clear
the conversation.

To reuse a fixed prefix in ROCm chat, add `--reuse-prefix-tokens 1024`. Enter
`/reuse` before sending a new prompt with the same first 1,024 tokens. The
prefix length must be a multiple of 16 and leave room for a suffix. `/reset`
discards the checkpoint.

For up to four private conversations in one local chat, add `--local-slots
--greedy`. Use `/slot NAME` to create or switch, `/slots` to list, and
`/drop NAME` to delete a parked conversation. `/reset` clears only the active
conversation. Slots live in RAM until exit and cannot be combined with
`--reuse-prefix-tokens`. A switch leaves everything in place if the active
context is paged or saving it would exceed 2 GiB.

### Messages API

```sh
nix develop --command cargo build --release --locked --features serve
./target/release/inkling serve -m /path/to/model.gguf
```

The server accepts one request at a time at `127.0.0.1:8899`:

```sh
curl http://127.0.0.1:8899/v1/messages -H 'content-type: application/json' \
  -d '{"model":"inkling-2-mini","max_tokens":256,"messages":[{"role":"user","content":"What is a tide pool?"}]}'
```

Set `"stream": true` for server-sent events. For tool use, the client runs
the requested tool and returns a `tool_result` with its `tool_use_id`.

Send the full conversation history with each request. The loopback worker reuses
its longest compatible checkpoint only if every saved token matches the start
of the request, including tools, system instructions, and message framing. It
still processes a suffix and generates a new response. Input usage counts the
full prompt. Abbreviated or unrelated histories prefill from scratch.

Reuse is shared across trusted local clients. No session header is required;
`X-Conversation-ID`, `X-OpenCode-Session-Id`, `X-Claude-Code-Session-Id`, or the
`X-Polytoken-Session` / `X-Polytoken-Conversation` pair only breaks ties between
matching checkpoints, not isolates clients. Use one scheme with 1–128 ASCII
bytes per ID (no spaces, controls, or commas). Malformed or ambiguous recognised
IDs bypass reuse. Do not expose this worker as a cache shared by untrusted users.

Set top-level `"cache_control":{"type":"ephemeral"}` to mark the last supported
content block, or put `cache_control` on a custom tool, a text block (including
system and tool-result text), a `tool_use`, or a `tool_result`. Marked parallel
tool results must be in call order. TTL is `"5m"` (default) or `"1h"`; any `"1h"`
markers must precede `"5m"`. Use at most four breakpoints, including the
automatic breakpoint unless it matches the final explicit marker and TTL.

A marker narrows where the worker may save or reuse a prefix. It does not add
model tokens or identify a session. At most one new checkpoint is saved per
completed turn, on a whole prefill chunk at or before a marked boundary.
A token spanning the boundary is excluded. TTL starts on successful save or
reuse, and a checkpoint can be evicted sooner to meet the shared budget.
Small or incompatible prefixes may run cold. Unmarked requests retain automatic
exact-prefix reuse. There is no cloud billing or block-lookback simulation.

The server retains up to eight checkpoints in a shared 512 MiB host budget.
Use `--parking-sessions` or `--parking-ram-mib` to change those limits (zero
turns reuse off). `--parking-disk DIR` allows anonymous temporary checkpoints
on a filesystem that supports `O_TMPFILE`, under RAM pressure or after
`--parking-disk-after` seconds without a completed turn (default 900).
`--parking-disk-mib` caps that tier (default 2048 MiB). Closing the server
loses all checkpoints. Checkpoints preserve packed V8 pages when present; if
restore cannot place them, the server prefills again. `--parking-device-after` sets the separate shared GPU
KV idle timeout (default 60 seconds; zero keeps the allocations). Model
weights stay loaded.

## Metal

`--kv-disk` trades generation speed for lower memory use without changing
cache precision. `--kv8` halves KV storage by quantizing it and can change
output. See [Metal implementation and benchmarks](docs/metal.md) for the
kernel design, measurements, and profiling commands.

## License

Licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** — Copyright (C) 2026 Eris. See [LICENSE](LICENSE) for the full text.

This license covers the engine source code only; Inkling 2 Mini model weights are not included in this repository and remain under their own terms.
