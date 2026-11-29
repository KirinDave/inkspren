# inkspren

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
./target/release/inkspren chat --model /path/to/Inkling-2-Mini-Q4_K_M.gguf
```

Chat keeps context between turns; `/reset` starts over. For a single prompt,
use `run --prompt "your question"` or `run --file prompt.txt`. By default there is no
configured context cap: token and KV storage grow with use. Set `--ctx N` to cap
input and generated tokens together, or `--max-tokens N` to limit new tokens only.
Every command and setting is described in [docs/cli.md](docs/cli.md); settings are
spelled in full (`inkspren help` lists them).
The GGUF context length describes the model, not a guarantee of recall beyond
that range. Available storage and backend indexing still limit what fits.
Use `--effort low` for a shorter reasoning pass.

For CUDA smoke testing on T4 or L4, see [Colab qualification](docs/cuda-colab.md).

Use `inkspren policy` to evaluate a designer-authored policy from JSONL game state
and observations. See the [shopkeeper and lift examples](examples/policies/README.md)
for the CPU interpreter and native GPU commands.

## Configuration

Every option of `run`, `chat`, `serve`, `bench`, and `check` comes from four layers, highest
first: the command line; `INKSPREN__<FIELD>` environment variables (`INKSPREN__TEMP=0.7`,
`INKSPREN__PARKING_RAM_MIB=1024`); `--cfg FILE`, or `$XDG_CONFIG_HOME/inkspren/config.jsonc` when
present; then the defaults that `inkspren help` lists. A missing `--cfg` file is an error; the
XDG file is optional. Unknown `INKSPREN__*` variables and unknown file keys are errors rather
than being ignored, and a higher value replaces a lower one as a whole (a repeated `--patch`
does not extend a list set in the environment).

```jsonc
// ~/.config/inkspren/config.jsonc
{
  "model": "iq3",
  "n": 1024,
  "effort": "low",
  "patch": ["loop-escape"],
  "port": 8899
}
```

`--max-tokens` and `--temp` stay optional: omitted means the command's own default (`2048` new tokens,
`128` for `bench`; temperature `0.7`), while an explicit `0` is kept. A setting a backend has no use
for warns once on stderr with the fallback that applies; a request that would change exactness is an
error there instead. The repeatable lists (`--patch`,
`--tool-prefix-file`) are flags only. `serve` uses the configured sampling
as the default for requests that omit `temperature`, `top_p`, or `top_k`; a request's own
values win for that request.

## Linux (ROCm)

`run`, `chat`, and `serve` use LoopCD-Hidden guidance by default. Pass
`--loopcd off` for unguided generation. `INK_ROCM_DEVICE` selects the device
ordinal (default `0`). For IQ3 weights, build with `--features rocm-iq3`;
the default native backend needs no GGML installation. See [IQ3 setup](docs/iq3.md).
The same build supports the pinned Unsloth `Inkling-2-Mini-UD-IQ2_XXS.gguf`
for ordinary Fast/Hidden FP16-cache inference through the native backend.
Mixed IQ does not support the GGML expert bridge, multistream, or KV4.
CUDA builds this path, but CUDA execution is not qualified.

ROCm inference uses the Fast profile for both sampled and greedy generation.
Use `--greedy` when you want the highest-scoring token at every step, or
`--profile reference` to compare execution schedules. `bench` uses greedy
decode; `check --ref` compares prompt logits against a reference dump.

Fast uses spare VRAM for wider prompt batches. On Q4, set `INK_Q4_INTEGER_GU=0`
to compare against floating-point gate/up projections without changing the
rest of the profile.

`run`, `chat`, and `serve` accept `--kv-v8-on-spill`. The default is exact FP16.
With the flag, the pager can compress older sealed GPU values to lossy int8
when the next page would spill. Dense KV, keys, SWA, and recent/current pages
keep their original format. If a safe conversion cannot make room, pages
spill as usual. Private `/reuse` chat stays dense.

```sh
inkspren run --model /path/to/model.gguf --kv-v8-on-spill --file prompt.txt
```

### Target models and native drafting

Omit `--model` to use the registered model for the build (IQ3 on ROCm IQ3,
otherwise Q4). Use `--model iq3|iq2|q4` for a named checkpoint, or `--model
/path/to/model.gguf` to load a local file without downloading it. Registered
artifacts are checked against pinned digests and cached on first use.
`INK_ASSET_CACHE` overrides the cache directory; set `INK_OFFLINE=1` to refuse
cache misses without downloading.

`--drafter auto` chooses packed DSpark when compatible. `--drafter dspark` and
`--drafter dflash2` require a compatible native IQ3 target, a resident output
head, and Fast/Hidden. Drafting is for single-stream `run`, `chat`, and `serve`,
not `multistream` ticks. Draft IDs are only offers; the target's sampler and
installed patches remain in effect. The explicit options report unavailable
configurations. `--drafter off` prevents draft asset resolution but still
permits compatible whole-step scalar decode. Draft history is bounded without
limiting the target's context. A target-only restored prefix continues without
a drafter because it lacks committed draft features.

For lossy 8-bit storage of both keys and values from the first token, use
`--kv8` with ROCm `run`, `chat`, or `serve`. It applies to both sliding-window
and full attention, including pages that spill. It cannot be combined with
`--kv-v8-on-spill`. Model weights and other buffers are unchanged.

```sh
inkspren run --model /path/to/model.gguf --kv8 --file prompt.txt
```

### ROCm growing KV

Resident native IQ3 `run`, ordinary `chat`, and Messages on ROCm start
with FP16 KV. In Fast/Hidden sessions, dense growth pressure can move older
Full-attention pages to sparse WHT KV4 without changing patches or adapters.
Recent Full and sliding-window KV stay FP16; cold pages use RAM or a private
backing file. Messages does not publish migrated state as an exact checkpoint.
Use `--kv-exact` to keep FP16 storage even when paging. Explicit KV formats,
local slots, and private prefix reuse retain their existing policies.

### ROCm and CUDA KV4 from the first token (opt-in)

```sh
inkspren run --model /path/to/model.gguf --kv4 full --file prompt.txt
inkspren run --model /path/to/model.gguf --kv4 sparse --file prompt.txt
```

Both store lossy 4-bit keys and values for full attention from the first token;
sliding-window attention stays FP16. `full` scans every page. `sparse` uses WHT2
summaries to select up to 24 older pages per KV head and query group. Recent
pages are always read. Both modes grow with the input; pass `-c` to set an
explicit context limit.

KV4 requires native ROCm or CUDA `run` with the Fast profile. Long prompts use
wider prefill batches when there is room after allocating the KV cache. Under VRAM
pressure, sealed older pages move to RAM, then to a private temporary file in
the cache directory. `full` streams every backed page; `sparse` fetches only
selected pages and uses the same summaries for unselected pages. KV4 cannot
be combined with `--kv8`, `--kv-v8-on-spill`, checkpoints, slots, cartridges,
or exact forks. The default remains FP16.

### Local chat

For follow-up questions, just keep typing in `chat`: it retains the preceding
turns without any reuse flag or `--greedy`. In ordinary ROCm chat, `/new` starts
a fresh conversation but can reuse a saved input prefix when the next prompt
starts with the same long input. It does not carry over generated history.
At most two checkpoints share 512 MiB in the process. `/reset` forgets both
the conversation and checkpoints. In ordinary Q4 chat, `/reload` also reopens
the model.

To start *different* prompts from the same fixed prefix, use
`--reuse-prefix-tokens N`, then enter `/reuse` before the next prompt. Choose a
multiple of 16 and leave room for a suffix. `/reset` discards the checkpoint.

Use `--local-slots` for named chats. `/slot NAME` creates or switches chats,
`/slots` lists them, and `/drop NAME` deletes a parked chat. Each slot keeps its
own sampling state. `/reset` clears only the active slot and restarts its RNG
from the configured seed.
Up to four slots share a 2 GiB RAM budget. A switch that cannot save the
current chat leaves it active. Slots and fixed-prefix mode are mutually exclusive.

### Local exact fork

With `--features serve,rocm-iq3`, run two local continuations from one shared
FP16 prefix:

```sh
inkspren fork-exact --model /path/to/iq3.gguf --plan fork.json
```

```json
{
  "prefix": "The depot register is stamped 8762.\n\n",
  "device_mib": 512,
  "branches": [
    {"suffix": "Question: What is the stamp?\nAnswer:", "tail_rows": 128, "max_tokens": 64},
    {"suffix": "Question: Which register is stamped?\nAnswer:", "tail_rows": 128, "max_tokens": 64}
  ]
}
```

Inputs are raw UTF-8, with no chat template or inserted separator. Each full
prompt must tokenize with exactly the supplied prefix's token IDs. `tail_rows`
includes the branch suffix and all forwarded generation tokens. There is no
configured context cap; the combined position and each dense FP16 KV buffer
must fit the native position and row-address limits. The GGUF training context
is not an allocation limit. `device_mib` budgets only the shared and private
KV, convolution and tape buffers, not model weights or workspaces. The command interleaves greedy generations on one stream
and retires each branch at EOS or its own cap. It prints one JSON result with
both responses, selected IDs and EOS flags. No state survives the process.

### Messages API

For image input, build the native ROCm server with the native CPU projector:

```sh
nix develop .#iq3 --command cargo build --release --locked --features rocm-iq3,vision --bin inkspren
```

User content and tool-result content can interleave text with Base64 PNG or JPEG
image blocks (`source.type: "base64"`, `source.media_type`, `source.data`).
The matching `mmproj-F16.gguf` is verified and resolved through the existing asset
cache on the first image; a text-only request never opens it. Image turns retain
the selected native sampler and use ordinary target decode rather than drafting.

- Text and JSON framing, excluding canonical Base64 image data: 8 MiB.
- For image requests, the entire JSON body plus the compressed image bytes after
  Base64 decoding must fit within 32 MiB.
- Before decoding, each image header is limited to 64 Mi pixels and 16,384 pixels
  per edge. The model uses a separate 40×40 pixel grid per image token. The pinned
  projector pads to that grid and downsamples only when needed to fit its budget,
  preserving aspect ratio without cropping. A request can use at most 4,096
  image tokens, which count toward the ordinary context limit.


```sh
nix develop --command cargo build --release --locked --features serve
./target/release/inkspren serve --model /path/to/model.gguf
```

The server listens at `127.0.0.1:8899`:

```sh
curl http://127.0.0.1:8899/v1/messages -H 'content-type: application/json' \
  -d '{"model":"inkling-2-mini","max_tokens":256,"messages":[{"role":"user","content":"What is a tide pool?"}]}'
```

Set `"stream": true` for server-sent events. For tool use, the client runs
the requested tool and returns a `tool_result` with its `tool_use_id`. For a
failure, set `"is_error": true` and send the failure text as `content`. The
server keeps it in the tool role and uses Inkling's native tool-error marker;
`false` or omitted means a regular tool result.

The optional `temperature`, `top_k`, and `top_p` fields configure sampling for that
request independently. `temperature: 0` uses greedy selection; `top_k` must be
positive and `top_p` must be between 0 and 1. Omitting them preserves the CLI
sampling defaults. These settings do not change the retained prompt or another
request's sampler. Only `tool_choice: {"type":"auto"}` is supported.

`stop_sequences` is not yet wired into the worker and returns a 400 error rather
than being silently ignored. Responses never claim a stop sequence matched.
Other forced tool choices (`any`, `tool`, `none`), forced content/tool modes,
images, server-side or deferred tools, and Anthropic beta options are rejected.
This runtime supports its own trained text/tool protocol, not arbitrary forced
logits or schema-constrained JSON. Unsupported fields must not be silently
ignored.

Send the full conversation history with each request. The loopback worker reuses
its longest compatible checkpoint only if every saved token matches the start
of the request, including tools, system instructions, and message framing. It
still processes a suffix and generates a new response. Input usage counts the
full prompt. Abbreviated or unrelated histories prefill from scratch.

Reuse is shared across trusted local clients. No session header is required;
`X-Conversation-ID`, `X-OpenCode-Session-Id`, `X-Claude-Code-Session-Id`, or the
`X-Polytoken-Session` / `X-Polytoken-Conversation` pair can break ties between
matching checkpoints. These headers do not isolate clients. Use one scheme with 1–128 ASCII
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
exact-prefix reuse.

Without a marker, the server prefers to save a complete input turn. A scoped
conversation can retain one older exact anchor alongside its latest checkpoint
when both fit. A fork with a different ID can reuse the older anchor if its
canonical input matches, then prefill from the point where it diverges.

The server retains up to eight checkpoints in a shared 512 MiB host budget.
Use `--parking-sessions` or `--parking-ram-mib` to change those limits (zero
turns reuse off). `--parking-disk DIR` allows anonymous temporary checkpoints
on a filesystem that supports `O_TMPFILE`, under RAM pressure or after
`--parking-disk-after` seconds without a completed turn (default 900).
`--parking-disk-mib` caps that tier (default 2048 MiB). Closing the server
loses all checkpoints. Checkpoints preserve packed V8 pages when present; if
restore cannot place them, the server prefills again. In serial mode,
`--parking-device-after` releases idle GPU KV after 60 seconds by default
(zero keeps the allocations). The cooperative worker releases per-request GPU
state when the request ends. Model weights stay loaded.

The server interleaves up to three live requests on one model by default.
Peers join at prompt chunk or decode-window boundaries. With peers active,
prefill uses smaller chunks. Each decode turn advances at most one native
W4 window or one scalar token for one request; requests do not share history.
Pass `--active-requests 1` to use the serial path. Messages `max_tokens` is an
output ceiling, not a reservation; `--max-tokens` sets an optional server output limit and
`--ctx` limits the context actually used.

On the concurrent resident native Fast IQ3 server with dense FP16 KV and no
patches, `--tool-prefix-file FILE` authorizes a UTF-8 file snapshot (up to
256 KiB; repeat up to eight times). The server prepares exact tool-result
checkpoints at idle after a successful request returns matching content. It
never opens paths named in Messages requests. Reuse requires the same framed
prompt through a cut inside the returned content; a real remaining suffix is
still prefetched from the request. `Cache-Control: private` or `no-store`
bypasses preparation and reuse. The snapshots are read once at startup; restart
to change which content can trigger preparation.

- `--active-kv-mib` limits the combined reservation for overlapping requests
  (default 2048 MiB), including each native draft context when enabled. Active
  requests are charged for their prompt and growing state, not their reply
  ceiling. A lone request may grow beyond the overlap budget.
  `--active-device-kv-mib` can additionally cap live device state; without it,
  device placement uses available VRAM. Active histories can spill separately
  from the completed checkpoint store.
- `--admitted-requests` limits active plus waiting requests (default 8).
  `--output-buffer-kib` caps queued text per response (default 64 KiB).

## Metal

`--kv-disk` trades generation speed for lower memory use without changing
cache precision. `--kv8` halves KV storage by quantizing it and can change
output. See [Metal implementation and benchmarks](docs/metal.md) for the
kernel design, measurements, and profiling commands.

The upstream Metal release also includes sparse KV, sharing, batching, expert
offload, and two opt-in loopback WebUIs. See the [Metal release commands and
backend map](docs/metal-upstream.md) and [upstream technical report](docs/technical_report.html).

## License

Licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** — Copyright (C) 2026 Eris. See [LICENSE](LICENSE) for the full text.

This license covers the engine source code only; Inkling 2 Mini model weights are not included in this repository and remain under their own terms.
