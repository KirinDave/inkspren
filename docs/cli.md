# The inkspren command line

`inkspren` is one typed tree. Figue derives the whole grammar from `startup::Cli` in
`src/startup.rs`: a help flag, the `Command` subcommand, two per-invocation lists
(`--patch`, `--tool-prefix-file`) and the shared `Settings` as the single configuration
root. Nothing is rewritten on the way in: what the schema declares is what parses, what
`--help` prints, and what this document describes. A test (`tests/cli_config.rs`) checks
that every flag named here appears in the executable's generated help.

## Commands

| Command | Backend | Dispatch |
|---|---|---|
| `run` | all | one prompt, streamed (`cli_runtime::run`) |
| `chat` | all | interactive; `--local-slots` / `--reuse-prefix-tokens` on GPU backends |
| `serve` | Linux x86_64 + `serve`, macOS + `metal` | Messages HTTP service on Linux; the loopback Multi-Stream WebUI on Metal (`--adapter` required) |
| `bench` | all | greedy prefill + decode benchmark |
| `check` | all | logits against a llama.cpp reference dump (`--reference PREFIX`) |
| `policy` | all | typed policy JSONL through the CPU reference (`--reference`) or native GPU inference (`-m MODEL`) |
| `multistream` | Linux x86_64 + `rocm`, macOS + `metal` | tick script (`--tick-script`) or WebUI (`--webui`) on Linux; prompt-driven transcript runner on Metal |
| `fork-exact` | Linux x86_64 + `serve` + `rocm-iq3` | two greedy local continuations from a branch plan (`-m MODEL`, `--plan FILE`) |
| `cartridge <action>` | all (actions name their backend in `cartridge --help`) | `inspect`, `pack`, `read`, `verify` (ROCm cartridge), `check`, `task-bench`, `harness`/`tui` (Metal) |
| `debug <action>` | macOS + `metal` | 18 typed diagnostics (`state`, `bw`, `kbench`, ... `vcost`); `routes` and `kvdump` need `--reference` |
| `batch`, `bench-batch`, `check-batch`, `prof-batch`, `kbatch`, `bench-offload`, `bench-moe-opt`, `bench-256k`, `needle-10m`, `kv-probe`, `kv-share-probe`, `persona-serve`, `persona-check` | macOS + `metal` | release modes with typed arguments; all need an explicit `--model` and validate before anything loads |
| `help` | all | the root help, exit 0 |

A subcommand's `--help` is scoped to it and names the shared settings it relies on; the
root `--help` lists every setting. Metal-only names are absent from the Linux help and
fail as unknown commands there.

## Layers

Every setting is a flag, an `INKSPREN__<FIELD>` environment variable in
SCREAMING_SNAKE_CASE, and a key of the JSONC config file. Highest layer wins, a value
replacing a lower one as a whole:

1. the command line;
2. the environment (`INKSPREN__TEMP=0.7`, `INKSPREN__PARKING_RAM_MIB=1024`; escape a
   comma inside a text value as `\,`);
3. `--cfg FILE`, else `$XDG_CONFIG_HOME/inkspren/config.jsonc` when present. A missing
   explicit `--cfg` is an error; the XDG file is optional;
4. the defaults below.

Unknown `INKSPREN__*` variables and unknown file keys are errors (strict layers). The
two per-invocation lists, `--patch` and `--tool-prefix-file`, are flags only.

Two settings interact by position when both are set in the same layer: `--greedy` and
`--temp` (the one written last wins, a higher layer otherwise), and `--file` and
`--prompt` (same rule).

## Shared settings

Omitted optionals keep their meaning: `--max-tokens` omitted is the command's default
(2048; `bench` 128; `serve`: the request's), `--temp` omitted is 1.0 (the WebUI 0.4),
`--ctx` omitted is no cap, `--port` omitted is 8899 for Messages and 8765 for a WebUI.
An explicit `0` is kept.

| Flag | Type | Default | Used by |
|---|---|---|---|
| `--model` | text | `auto` | inference commands; named quant (`iq3`, `iq2`, `q4`) or GGUF path |
| `--prompt`, `--file` | text, path | haiku, none | `run`, `bench`, `chat`, cartridge `read`/`verify` |
| `--max-tokens` | count | omitted | inference commands, Metal modes |
| `--ctx` | count ≥ 64 | omitted | inference commands (Metal Multi-Stream uses `--max-kv` instead) |
| `--effort`, `--system` | text | `high`, none | inference commands |
| `--temp`, `--greedy`, `--top-p`, `--top-k`, `--seed` | f32, flag, f32, count, u64 | omitted, off, 0.95, 64, clock | sampling; `serve` applies them as the request default |
| `--hide-thinking`, `--raw`, `--quiet` | flags | off | output rendering |
| `--reference` | text | none | `check`, `debug routes`/`kvdump` |
| `--drafter` | `auto`/`dspark`/`dflash2`/`off` | `auto` | `dspark`/`dflash2` require the ROCm IQ3 backend (else error) |
| `--kv8` | flag | off | lossy 8-bit K/V: GPU `run`/`chat`/`serve`, Metal |
| `--kv-disk` | flag | off | Metal: half the exact cache on disk; ignored on GPU (warn) |
| `--loopcd` | `hidden`/`off` | hidden on GPU `run`/`chat`/`serve` | GPU backends; ignored on Metal (warn) |
| `--profile` | `fast`/`reference` | `fast` | GPU backends; ignored on Metal (warn) |
| `--kv-v8-on-spill` | flag | off | GPU `run`/`chat`/`serve`; error on Metal |
| `--kv4` | `full`/`sparse` | none | ROCm native IQ3 `run`; error elsewhere |
| `--kv-exact` | flag | off | ROCm `run`/`chat`/`serve`; error on Metal, redundant on CUDA (warn) |
| `--local-slots`, `--reuse-prefix-tokens` | flag, count (multiple of 16) | off, none | GPU `chat`; error on Metal |
| `--port` | 0..65535 | omitted | `serve`, `multistream --webui` (implies the WebUI) |
| `--adapter`, `--max-kv`, `--max-ticks`, `--silence-penalty` | path, count, count, f32 | none, 4096, omitted (Metal 96), 0 | `serve` and `multistream` on Metal; ignored by Messages (warn) |
| `--tool-prefix-file` (repeatable) | path | none | Linux `serve` |
| `--parking-ram-mib`, `--parking-sessions`, `--parking-device-after`, `--parking-disk`, `--parking-disk-mib`, `--parking-disk-after` | MiB, count, s, path, MiB, s | 512, 8, 60, none, 2048, 900 | Linux `serve` |
| `--active-requests`, `--active-kv-mib`, `--active-device-kv-mib`, `--admitted-requests`, `--output-buffer-kib` | counts | 3, 2048, headroom, 8, 64 | Linux `serve` |
| `--patch` (repeatable), `--no-patch` | text, flag | none, off | runtime implants (flags only) |
| `--cfg` | path | none | explicit JSONC file |

## Backend policy

A setting given to a backend that has no use for it warns once on stderr, naming the
option as given, its origin, the backend and the fallback that applies; defaults never
warn. A request that would change exactness or a semantic mode is an error instead
(exit 2), so nothing exact is silently dropped and nothing lossy silently substituted.
The table lives in `startup::ignored` and `startup::unsupported`; `tests` check it for
every backend on any machine.

| Setting | Metal | ROCm | CUDA |
|---|---|---|---|
| `--kv-disk` | used | warn: GPU pager keeps exact K/V in its own tiers | warn |
| `--loopcd` | warn: native hidden guidance | used | used |
| `--profile` | warn: native kernel selection | used | used |
| `--kv-exact` | error (no pager; cache already exact) | used | warn: never migrates |
| `--kv4` | error | used (native IQ3 `run`) | error |
| `--kv-v8-on-spill` | error | used | used |
| `--local-slots`, `--reuse-prefix-tokens` | error: GPU chat mode | used (`chat`) | used (`chat`) |
| `--drafter dspark`/`dflash2` | error | used (IQ3 build), else error | error |
| `--adapter`, `--max-kv`, `--max-ticks`, `--silence-penalty` | required by `serve`/`multistream` | warn on `serve` (Messages has none of these) | warn |
| `--max-tokens`, `--max-ticks` on `serve` | warn: WebUI starts paused | used | used |
| Linux `serve` budgets on Metal `serve` | warn: WebUI has no Messages scheduler or parking | used | used |
| `--tick-script`, `--layout`, `--scheduling`, `--device` | warn (prompt-driven runner, adapter's layout, Metal device) | used (`multistream`) | used |
| `--ctx` on `serve`/`multistream` | warn: `--max-kv` is the key cache | used | used |
| `--prompt`, `--file`, `--system`, `--effort` on `serve` | warn: browser supplies inputs | error on the command line (Messages carries them per request); unused from env/file | error / unused |
| `--system`, `--effort` on `multistream` | warn: adapter frames the prompt | used | used |

A setting given on the command line to a command that does not take it is a usage error
(`--port is only supported by serve and multistream`); the same key from the environment
or the config file is merely unused by that command.

## Exit codes and feedback

`0` for help (including no command at all); `2` for usage: unknown option or command,
invalid value, missing `--cfg`, unknown layer key, a missing required argument (Figue's
scoped help plus its corrected-command hint), command scope, every validation rule; `1`
for runtime failures after parsing, with the underlying cause (`read prompt file
/nonexistent/x: No such file or directory (os error 2)`). Parse and config feedback is
Figue's own report, rendered with origin spans and hints, on stderr, with stdout clean.

Dependencies: `figue` 4.0.5 + `facet` 0.46 derive the tree and the reports; errors at the
boundary stay `Box<dyn Error>` with `Display`/`source` (facet-error is already locked and
is the natural next step if callers need to match on variants); no miette/eyre/ariadne
stacking (Figue already renders ariadne reports); `tracing` was considered for opt-in
runtime spans and is not added yet: warnings and errors must never depend on logging,
and prompt or config contents are never logged.

## Grammar changes from the previous CLI

- Shared settings are spelled in full: `-n` → `--max-tokens`, `-c` → `--ctx`, `-m` →
  `--model`, `-p` → `--prompt`, `-f` → `--file`, `-q` → `--quiet`; `--ref` →
  `--reference`; `--ticks PATH` → `--tick-script PATH` while `--max-ticks` is a count
  on both backends. Figue 4.0.5 cannot attach a short flag to a configuration-root
  field; shorts remain on subcommand arguments (`policy -m`, `fork-exact -m`).
- A scalar flag given twice is an error instead of last-wins; `--file` and `--prompt`
  follow layer then position.
- `--port` omitted is 8899 for Messages and 8765 for a WebUI (one spelling).
- `--tool-prefix-file` and `--patch` are flags only (no env/file).
- Figue 4.0.5 warts accepted rather than worked around: help colours section headers
  even when piped (tests normalize; `less -R` renders them), and the root help lists
  every setting twice, as `--flag` and as the dotted override `--cfg.flag`.

## Verifying without a model

```sh
nix develop --command cargo test --locked --features cartridge,rocm-iq3,serve
# integration tests drive the real executable with INK_OFFLINE=1, missing model paths
# and blank HIP/ROCR/CUDA visibility: help scopes, exit codes, precedence, warnings per origin
./target/debug/inkspren --help
./target/debug/inkspren serve --help
./target/debug/inkspren cartridge inspect /nonexistent/x.ikv --temp 0.7   # warning + cause, exit 1
```

## Apple Silicon smoke (native, after integration)

Prerequisites: Xcode command-line tools, `cargo build --release --locked` on the pin
(the Metal feature is default on macOS), and for the last step a local Q4_K_M or IQ3 GGUF
plus a `.imsa` adapter.

```sh
cargo build --release --locked
./target/release/inkspren --help | less -R            # lists debug and the release modes
./target/release/inkspren debug --help                # 18 typed diagnostics
./target/release/inkspren serve --help                # names --adapter, --port, --max-kv
./target/release/inkspren cartridge inspect some.ikv  # model-free; path + cause on failure
./target/release/inkspren debug state --model /path/to/model.gguf        # one real Metal dispatch
./target/release/inkspren serve --model /path/to/model.gguf --adapter /path/to/adapter.imsa --port 8765
```

`debug state` loads the engine once and dumps intermediate state; `serve` binds the
loopback WebUI. Both print the ignored-setting warnings for anything the WebUI or the
diagnostic does not use (for example `--ctx` on `serve`).
