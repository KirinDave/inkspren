# The inkspren command line

`inkspren` parses its entire command line from a single typed schema (`startup::Cli` in [src/startup.rs](../src/startup.rs)), derived with Figue. That schema defines the help flag, the active `Command` subcommand, two repeatable per-invocation list flags (`--patch` and `--tool-prefix-file`), and a shared `Settings` root (which also holds their configured base lists `patches` and `tool_prefix_files`). Nothing gets rewritten or massaged before parsing: the same schema drives argument parsing, `--help` output, and this reference.

## Commands

| Command | Supported backends | What it does |
|---|---|---|
| `run` | all | Streams a single prompt (`cli_runtime::run`). |
| `chat` | all | Runs an interactive multi-turn chat. Supports `--local-slots` and `--reuse-prefix-tokens` on Linux GPU backends. |
| `serve` | Linux x86_64 (`serve` feature), macOS (`metal`) | Starts the loopback Messages HTTP API on Linux, or the loopback Multi-Stream WebUI on Metal (requires `--adapter`). |
| `bench` | all | Runs a greedy prefill and decode throughput benchmark. |
| `check` | all | Compares logits against a `llama.cpp` reference dump (`--reference PREFIX`). |
| `policy` | all | Evaluates typed policy JSONL through the CPU reference interpreter (`--reference`) or native Linux GPU inference (`-m MODEL`). |
| `multistream` | Linux x86_64 (`rocm`), macOS (`metal`) | Runs a tick script (`--tick-script`) or WebUI (`--webui`) on Linux, or the prompt-driven transcript runner on Metal. |
| `fork-exact` | Linux x86_64 (`serve` + `rocm-iq3`) | Runs two greedy local continuations from a shared FP16 prefix (`-m MODEL`, `--plan FILE`). |
| `cartridge <action>` | all (each action names its backend in `cartridge --help`) | `inspect`, `pack`, `read`, `verify` (ROCm cartridge), `check`, `task-bench`, `harness`, and `tui` (Metal). |
| `debug <action>` | macOS (`metal`) | 18 typed Metal diagnostics (`state`, `bw`, `kbench`, through `vcost`). `routes` and `kvdump` require `--reference`. |
| `batch`, `bench-batch`, `check-batch`, `prof-batch`, `kbatch`, `bench-offload`, `bench-moe-opt`, `bench-256k`, `needle-10m`, `kv-probe`, `kv-share-probe`, `persona-serve`, `persona-check` | macOS (`metal`) | Typed Metal release modes. All require an explicit `--model` and validate arguments before loading anything. |
| `help` | all | Prints the root help text and exits with code `0`. |

Running `<command> --help` shows help scoped to that subcommand and lists the shared settings it uses, while `inkspren --help` lists every setting. Metal-only subcommands don't appear in Linux help and are rejected as unknown commands on Linux.

## Configuration layers

Every shared setting can be provided as a CLI flag, an `INKSPREN__<FIELD>` environment variable in `SCREAMING_SNAKE_CASE`, or a key in a JSONC config file. Higher layers override lower layers as a whole:

1. **Command-line flags.**
2. **Environment variables**, such as `INKSPREN__TEMP=0.7` or `INKSPREN__PARKING_RAM_MIB=1024`. If a text value contains a comma, escape it as `\,`.
3. **Config file**, either `--cfg FILE` or `$XDG_CONFIG_HOME/inkspren/config.jsonc` when present. Passing a missing path to `--cfg` is an error; the default XDG file is optional.
4. **Built-in defaults**, listed in the table below.

Both the environment and config-file layers are strict: unknown `INKSPREN__*` variables and unknown JSONC keys cause an error instead of being ignored. The two list settings compose with their repeatable CLI flags differently by design:

- **`patches` / `--patch`:** A JSONC `"patches": [...]` array (or comma-separated `INKSPREN__PATCHES`) applies *before* any `--patch` CLI repeats in order. Including `off` or `none` in either layer resets the merged list.
- **`tool_prefix_files` / `--tool-prefix-file`:** A JSONC `"tool_prefix_files": [...]` array (or `INKSPREN__TOOL_PREFIX_FILES`) sets the configured authorization list for Linux `serve`; passing any `--tool-prefix-file` CLI repeat replaces that configured list completely instead of merging. On commands other than `serve`, configured `tool_prefix_files` are left unused, while passing `--tool-prefix-file` on the CLI is a usage error.

Two pairs of settings interact by position when both appear in the same layer: `--greedy` vs. `--temp`, and `--file` vs. `--prompt`. Within the same layer, whichever one you write last wins; across different layers, the higher layer always wins.

## Shared settings

Omitted optional settings keep their per-command defaults:

- `--max-tokens` defaults to `16384` for `run`/`chat`, `4096` for `cartridge read`, `128` for `bench`, and the request's own `max_tokens` for `serve`.
- `--temp` defaults to `0.7` for inference commands and `0.4` for the WebUI.
- `--ctx` has no cap when omitted.
- `--port` defaults to `8899` for the Messages server and `8765` for a WebUI.
- Passing an explicit `0` is always preserved.

| Flag | Type | Default | Used by |
|---|---|---|---|
| `--model` | text | `auto` | Inference commands; takes `auto`, a named quant (`iq3`, `iq2`, `q4`), or a local GGUF path. `auto` picks by free VRAM + KV headroom (≥20 GiB: `q4`, ≥13 GiB: `iq3`, ≥10 GiB: `iq2`; under 10 GiB or unknown falls back to `iq3` on IQ3 builds because `iq3` currently has cold-bank staging, drafting, and growing `KV4` while `iq2` does not yet). |
| `--prompt`, `--file` | text, path | built-in haiku prompt, none | `run`, `bench`, `chat`, and `cartridge read`/`verify`. |
| `--max-tokens` | count | omitted | Inference commands and Metal modes. |
| `--ctx` | count ≥ 64 | omitted | Inference commands (Metal Multi-Stream uses `--max-kv` instead). |
| `--effort`, `--system` | text | `high`, none | Inference commands. |
| `--temp`, `--greedy`, `--top-p`, `--top-k`, `--seed` | f32, flag, f32, count, u64 | omitted, off, `0.95`, `64`, clock | Sampling; `serve` uses these as defaults for requests that omit them. |
| `--hide-thinking`, `--raw`, `--quiet` | flags | off | Output rendering. |
| `--reference` | text | none | `check`, `debug routes`, and `debug kvdump`. |
| `--drafter` | `auto` / `dspark` / `dflash2` / `off` | `auto` | Speculative drafting on `run`, `chat`, `serve`, and ROCm `cartridge read` (`auto` prefers `dflash2`, falling back to `dspark`); `dspark` and `dflash2` require the ROCm IQ3 backend (error elsewhere). |
| `--kv8` | flag | off (auto-enabled on ROCm IQ3 Fast/Hidden) | Lossy 8-bit K/V cache on GPU `run`/`chat`/`serve` and Metal. |
| `--kv-disk` | flag | off | Metal: keeps half of the exact cache on disk; ignored with a warning on Linux GPU backends. |
| `--loopcd` | `hidden` / `off` | `hidden` on GPU `run`/`chat`/`serve` | GPU backends; ignored with a warning on Metal. |
| `--profile` | `fast` / `reference` | `fast` | GPU backends; ignored with a warning on Metal. |
| `--kv-v8-on-spill` | flag | off | GPU `run`/`chat`/`serve`; error on Metal. |
| `--kv4` | `full` / `sparse` | none | ROCm native IQ3 `run` and `chat` (including `/new` checkpoints, `--local-slots`, and `--reuse-prefix-tokens`); error elsewhere. |
| `--kv-exact` | flag | off | ROCm `run`/`chat`/`serve`; error on Metal, redundant warning on CUDA. |
| `--local-slots`, `--reuse-prefix-tokens` | flag, count (multiple of 16) | off, none | GPU `chat`; error on Metal. |
| `--port` | `0..65535` | omitted | `serve`, and Linux `multistream --webui` (setting `--port` implies `--webui`). |
| `--adapter`, `--max-kv`, `--max-ticks`, `--silence-penalty` | path, count, count, f32 | none, `4096`, omitted (Metal `96`), `0` | `serve` and `multistream` on Metal, and `multistream` on Linux ROCm (`--silence-penalty` is WebUI-only); ignored with a warning by the Linux Messages server. |
| `--tool-prefix-file` (repeatable), `tool_prefix_files` (JSONC/env) | path list | none | Linux `serve` (any CLI `--tool-prefix-file` replaces configured `tool_prefix_files`). |
| `--parking-ram-mib`, `--parking-sessions`, `--parking-device-after`, `--parking-disk`, `--parking-disk-mib`, `--parking-disk-after` | MiB, count, s, path, MiB, s | `512`, `8`, `60`, none, `2048`, `900` | Linux `serve`. |
| `--active-requests`, `--active-kv-mib`, `--active-device-kv-mib`, `--admitted-requests`, `--output-buffer-kib` | counts | `3`, `2048`, headroom, `8`, `64` | Linux `serve`. |
| `--patch` (repeatable), `patches` (JSONC/env), `--no-patch` | text list, flag | none, off | Runtime implants/patches (configured `patches` apply before CLI `--patch` repeats in order). |
| `--cfg` | path | none | Explicit JSONC config file. |

## Backend policy

When you explicitly set an option that the active backend doesn't use, `inkspren` warns once on stderr, naming the option as you provided it, which layer it came from, the backend, and the fallback it chose. Unset defaults never trigger warnings.

When an option would change numerical exactness or request an unsupported semantic mode, `inkspren` exits with code `2` instead of warning, so you never silently lose exactness or get a lossy cache you didn't ask for. The full matrix lives in `startup::ignored` and `startup::unsupported`, and unit tests verify it for every backend on any host.

| Setting | Metal | ROCm | CUDA |
|---|---|---|---|
| `--kv-disk` | used | warn: GPU pager keeps exact K/V in its own tiers | warn |
| `--loopcd` | warn: uses native hidden guidance | used | used |
| `--profile` | warn: uses native kernel selection | used | used |
| `--kv-exact` | error (no pager; cache is already exact) | used | warn: CUDA never migrates KV |
| `--kv4` | error | used (native IQ3 `run` / `chat`) | error |
| `--kv-v8-on-spill` | error | used | used |
| `--local-slots`, `--reuse-prefix-tokens` | error: GPU chat mode | used (`chat`) | used (`chat`) |
| `--drafter dspark` / `dflash2` | error | used (IQ3 build), else error | error |
| `--adapter`, `--max-kv`, `--max-ticks`, `--silence-penalty` | required by `serve` / `multistream` | warn on `serve` (Messages doesn't use them) | warn |
| `--max-tokens`, `--max-ticks` on `serve` | warn: WebUI starts paused | used | used |
| Linux `serve` budgets on Metal `serve` | warn: WebUI has no Messages scheduler or parking | used | used |
| `--tick-script`, `--layout`, `--scheduling`, `--device` | warn (uses prompt-driven runner, adapter layout, Metal device) | used (`multistream`) | used |
| `--ctx` on `serve` / `multistream` | warn: `--max-kv` sets the key cache | used | used |
| `--prompt`, `--file`, `--system`, `--effort` on `serve` | warn: browser supplies inputs | error on CLI (Messages carries them per request); unused from env/file | error / unused |
| `--system`, `--effort` on `multistream` | warn: adapter frames the prompt | used | used |

Passing a command-specific setting on the command line to a command that doesn't accept it is a usage error (for example, `--port is only supported by serve and multistream`). Having that same key in your environment or shared config file is fine—commands that don't need it simply leave it unused.

## Exit codes and diagnostics

- **`0`:** Help output (including running `inkspren` with no command) or a successful run.
- **`2`:** Usage and configuration errors—unknown commands or flags, invalid values, a missing `--cfg` file, unknown environment or config-file keys, missing required arguments (Figue prints scoped help plus a suggested fix), wrong-command flags, and validation failures.
- **`1`:** Runtime failures after parsing succeeds, printed with the underlying OS or I/O cause (for example, `could not read prompt file /nonexistent/x: No such file or directory (os error 2)`).

All parse and configuration diagnostics go to stderr with origin spans and hints, keeping stdout clean for model output.

Under the hood, `figue` 4.0.5 and `facet` 0.46 derive the CLI schema and render diagnostics (so we don't stack extra error-formatting crates like `miette`, `eyre`, or `ariadne` on top). Boundary errors stay `Box<dyn Error>` with `Display` and `source`, and `facet-error` handles structured error types. Warnings and errors never depend on logging, and prompt or config contents are never logged.

## Migrating from the previous CLI

If you have scripts written for the older `inkspren` CLI, here's what changed:

- **Full flag names for shared settings:** `-n` is now `--max-tokens`, `-c` is `--ctx`, `-m` is `--model`, `-p` is `--prompt`, `-f` is `--file`, `-q` is `--quiet`, `--ref` is `--reference`, and `--ticks PATH` is `--tick-script PATH` (while `--max-ticks` is a tick count on both backends). Because Figue 4.0.5 can't attach short flags to fields on a configuration root, short flags only remain on subcommand-specific arguments (`policy -m` and `fork-exact -m`).
- **No duplicate scalar flags:** Passing the same scalar flag twice is now an error instead of silently taking the last one. `--file` and `--prompt` follow layer priority first, then position within a layer.
- **Unified `--port`:** Omitting `--port` defaults to `8899` for Messages and `8765` for a WebUI.
- **Configured lists and repeatable flags:** JSONC/env use the plural keys `patches` and `tool_prefix_files` while CLI repeats use the singular `--patch` and `--tool-prefix-file`. Configured `patches` apply before `--patch` repeats; any `--tool-prefix-file` repeat replaces `tool_prefix_files`.
- **Known Figue 4.0.5 quirks:** Help output still emits ANSI colors for section headers when piped (use `less -R` to view it; tests strip color codes); root `--help` lists each shared setting twice—once as `--flag` and once as the dotted override `--cfg.flag`; and the configuration-root plural twins (`--patches`, `--tool-prefix-files`) appear in help but require two or more repeats, while a single-element `INKSPREN__PATCHES=x` (with no comma) is parsed as a scalar error—use JSONC arrays or singular `--patch` / `--tool-prefix-file` CLI flags instead.

## Testing the CLI without a model

You can run the CLI test suite offline without a model or GPU:

```sh
nix develop --command cargo test --locked
```

The integration tests execute the real binary with `INK_OFFLINE=1`, missing model paths, and empty GPU visibility to check help scopes, exit codes, layer precedence, and origin-tagged warnings. You can also spot-check help and error output directly:

```sh
./target/debug/inkspren --help
./target/debug/inkspren serve --help
./target/debug/inkspren cartridge inspect /nonexistent/x.ikv --temp 0.7   # warns on unused shared --temp, prints cause, exits 1
```

## Apple Silicon smoke test

On macOS, you'll need Xcode Command Line Tools and `cargo build --release --locked` (the `metal` feature is enabled by default on macOS). The final two commands also require a local `Q4_K_M` or `IQ3` GGUF and a `.imsa` adapter:

```sh
cargo build --release --locked
./target/release/inkspren --help | less -R            # lists debug and the Metal release modes
./target/release/inkspren debug --help                # 18 typed diagnostics
./target/release/inkspren serve --help                # names --adapter, --port, --max-kv
./target/release/inkspren cartridge inspect some.ikv  # works without a model; shows path + cause on failure
./target/release/inkspren debug state --model /path/to/model.gguf        # runs one real Metal dispatch
./target/release/inkspren serve --model /path/to/model.gguf --adapter /path/to/adapter.imsa --port 8765
```

`debug state` loads the engine once and dumps intermediate model state, while `serve` starts the loopback Multi-Stream WebUI. Both print ignored-setting warnings for any options they don't use (such as `--ctx` on `serve`).
