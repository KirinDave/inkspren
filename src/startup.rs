//! The command line as one typed tree.
//!
//! Figue derives everything from [`Cli`]: a help flag, the [`Command`] subcommand, and the shared
//! [`Settings`] as the single configuration root, so every setting is a flag, an `INKSPREN__FIELD`
//! environment variable, and a key of the optional JSONC file (`--cfg FILE`, else
//! `$XDG_CONFIG_HOME/inkspren/config.jsonc`), with the command line over the environment over the
//! file over the defaults declared here. Subcommand variants carry only the arguments that belong
//! to that command alone; those are flags only. Figue 4.0.5 cannot attach a short flag to a
//! configuration-root field, so shared settings spell their long names and nothing is rewritten on
//! the way in.

use facet::Facet;
use figue::{self as args, Driver, DriverError, MockEnv};
use std::path::{Path, PathBuf};

use super::multistream_args::MultistreamArgs;
use super::policy_cli::PolicyArgs;
use inkspren::guidance::Guidance;

/// The optional configuration file, relative to the XDG configuration home.
pub(crate) const CONFIG_FILE: &str = "inkspren/config.jsonc";
const ENV_PREFIX: &str = "INKSPREN";

#[derive(Debug, Facet)]
#[repr(u8)]
pub(crate) enum Command {
    /// one prompt, streamed. Settings it uses: --model, --prompt/--file, --max-tokens, --ctx,
    /// --effort, --system, sampling (--temp/--greedy/--top-p/--top-k/--seed), --patch,
    /// --drafter, the cache options, --loopcd and --profile (GPU). `inkspren --help` lists them.
    Run,
    /// interactive multi-turn chat (KV cache reused across turns). As `run`, plus --local-slots
    /// and --reuse-prefix-tokens (GPU); `/reset` clears the context.
    Chat,
    /// loopback service: Messages on Linux (port, --parking-*, --active-*, --admitted-requests,
    /// --output-buffer-kib, --tool-prefix-file), the Multi-Stream WebUI on Metal (--adapter
    /// required, --port, --max-kv, --temp, --seed, --top-k, --top-p, --silence-penalty).
    Serve,
    /// greedy prefill + decode benchmark (--prompt/--file, --max-tokens defaults to 128, --ctx,
    /// --patch, cache options, --loopcd, --profile).
    Bench,
    /// compare logits against a llama.cpp reference dump (--reference PREFIX, --model, --patch).
    Check,
    /// typed policy JSONL (see `inkspren policy --help`)
    Policy(#[facet(flatten)] PolicyArgs),
    /// Multi-Stream ticks: a tick script on Linux (--tick-script, --base or --adapter), a
    /// decorated transcript on Metal (--adapter required). Shared settings: --adapter, --port and
    /// --webui (Linux), --max-kv, --max-ticks, --temp, --seed, --patch; `inkspren --help` lists them.
    #[cfg(any(
        all(target_os = "linux", target_arch = "x86_64", feature = "rocm"),
        all(target_os = "macos", feature = "metal")
    ))]
    Multistream(#[facet(flatten)] MultistreamArgs),
    /// local shared-FP16 fork (see `inkspren fork-exact --help`)
    #[cfg(all(
        feature = "serve",
        feature = "rocm-iq3",
        target_os = "linux",
        target_arch = "x86_64"
    ))]
    ForkExact(#[facet(flatten)] crate::gpu::local_fork::ForkExactArgs),
    /// pre-compiled IKV cartridges: inspect, pack, read, verify, check, task-bench, harness
    Cartridge(#[facet(flatten)] crate::cartridge_cli::CartridgeArgs),
    /// Metal diagnostics: state, bw, kbench, kgemm, kmode, kmoe, kmoepf, kpeak, ksg, kvdump,
    /// kvprune, kvscreen, lazytest, prof, prof-pf, qclip, routes, vcost
    #[cfg(all(target_os = "macos", feature = "metal"))]
    Debug(#[facet(flatten)] super::metal_startup::DebugArgs),
    /// Metal: shared or independent batch generation
    #[cfg(all(target_os = "macos", feature = "metal"))]
    Batch(super::metal_startup::BatchRunArgs),
    /// Metal: batch prefill/decode throughput sweep
    #[cfg(all(target_os = "macos", feature = "metal"))]
    BenchBatch(super::metal_startup::BatchModeArgs),
    /// Metal: batch logits against a reference dump
    #[cfg(all(target_os = "macos", feature = "metal"))]
    CheckBatch(super::metal_startup::BatchArgs),
    /// Metal: batch GPU profile
    #[cfg(all(target_os = "macos", feature = "metal"))]
    ProfBatch(super::metal_startup::BatchModeArgs),
    /// Metal: batch kernel probe
    #[cfg(all(target_os = "macos", feature = "metal"))]
    Kbatch,
    /// Metal: offload policy sweep
    #[cfg(all(target_os = "macos", feature = "metal"))]
    BenchOffload(super::metal_startup::OffloadArgs),
    /// Metal: MoE GEMM sweep
    #[cfg(all(target_os = "macos", feature = "metal"))]
    BenchMoeOpt(super::metal_startup::BatchArgs),
    /// Metal: sparse 256k context benchmark
    #[cfg(all(target_os = "macos", feature = "metal"))]
    #[facet(rename = "bench-256k")]
    Bench256k(super::metal_startup::SparseBenchArgs),
    /// Metal: needle retrieval over a local corpus
    #[cfg(all(target_os = "macos", feature = "metal"))]
    #[facet(rename = "needle-10m")]
    Needle10m(super::metal_startup::NeedleArgs),
    /// Metal: KV quantization and pruning ablation
    #[cfg(all(target_os = "macos", feature = "metal"))]
    KvProbe(super::metal_startup::ProbeArgs),
    /// Metal: Zero-RoPE paste and KVCOMM probe
    #[cfg(all(target_os = "macos", feature = "metal"))]
    KvShareProbe,
    /// Metal: persona archive check
    #[cfg(all(target_os = "macos", feature = "metal"))]
    PersonaCheck(super::metal_startup::PersonaArgs),
    /// Metal: persona WebUI
    #[cfg(all(target_os = "macos", feature = "metal"))]
    PersonaServe(super::metal_startup::PersonaServeArgs),
    /// print this help
    Help,
}

impl Command {
    pub(crate) fn as_str(&self) -> &'static str {
        match self {
            Self::Run => "run",
            Self::Chat => "chat",
            Self::Serve => "serve",
            Self::Bench => "bench",
            Self::Check => "check",
            Self::Policy(_) => "policy",
            #[cfg(any(
                all(target_os = "linux", target_arch = "x86_64", feature = "rocm"),
                all(target_os = "macos", feature = "metal")
            ))]
            Self::Multistream(_) => "multistream",
            #[cfg(all(
                feature = "serve",
                feature = "rocm-iq3",
                target_os = "linux",
                target_arch = "x86_64"
            ))]
            Self::ForkExact(_) => "fork-exact",
            Self::Cartridge(args) => args.name(),
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Debug(_) => "debug",
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Batch(_) => "batch",
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::BenchBatch(_) => "bench-batch",
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::CheckBatch(_) => "check-batch",
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::ProfBatch(_) => "prof-batch",
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Kbatch => "kbatch",
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::BenchOffload(_) => "bench-offload",
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::BenchMoeOpt(_) => "bench-moe-opt",
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Bench256k(_) => "bench-256k",
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Needle10m(_) => "needle-10m",
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::KvProbe(_) => "kv-probe",
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::KvShareProbe => "kv-share-probe",
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::PersonaCheck(_) => "persona-check",
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::PersonaServe(_) => "persona-serve",
            Self::Help => "help",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Facet)]
#[repr(u8)]
pub(crate) enum DrafterChoice {
    #[facet(rename = "auto")]
    #[default]
    Auto,
    #[facet(rename = "dspark")]
    DSpark,
    #[facet(rename = "dflash2")]
    DFlash2,
    #[facet(rename = "off")]
    Off,
}

impl DrafterChoice {
    pub(crate) fn explicit(self) -> bool {
        matches!(self, Self::DSpark | Self::DFlash2)
    }
}

/// Execution profile of the GPU backends; Metal always dispatches its own kernels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Facet)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub(crate) enum Profile {
    #[default]
    Fast,
    Reference,
}

/// Lossy Full-attention K/V for the ROCm native IQ3 backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Facet)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub(crate) enum Kv4 {
    Full,
    Sparse,
}

/// Every setting shared by the inference commands. Doc comments are the help text; the defaults
/// are the lowest layer. Backend-specific meaning is decided by [`policy`], never by omission.
#[derive(Debug, Facet)]
pub(crate) struct Settings {
    /// named quant (auto, iq3, iq2, q4) or local GGUF path
    #[facet(default = "auto")]
    pub(crate) model: String,
    /// prompt text for run/bench
    #[facet(default = "Write a haiku about the ocean.")]
    pub(crate) prompt: String,
    /// read the prompt from this file instead
    #[facet(default)]
    pub(crate) file: Option<PathBuf>,
    /// max new tokens; omitted means the command's own default (2048, bench 128, serve: request)
    #[facet(default)]
    pub(crate) max_tokens: Option<usize>,
    /// logical context cap, at least 64; omitted means no configured cap
    #[facet(default)]
    pub(crate) ctx: Option<usize>,
    /// reasoning effort: none|minimal|low|medium|high|xhigh|<0..0.99>
    #[facet(default = "high")]
    pub(crate) effort: String,
    /// system prompt
    #[facet(default)]
    pub(crate) system: String,
    /// temperature; omitted means 1.0, 0 means greedy
    #[facet(default)]
    pub(crate) temp: Option<f32>,
    /// same as --temp 0
    #[facet(default)]
    pub(crate) greedy: bool,
    /// nucleus sampling threshold
    #[facet(default = 0.95f32)]
    pub(crate) top_p: f32,
    /// nucleus sampling candidate count
    #[facet(default = 64)]
    pub(crate) top_k: usize,
    /// sampling seed; 0 (the default) draws one from the clock
    #[facet(default)]
    pub(crate) seed: u64,
    /// do not print the reasoning stream
    #[facet(default)]
    pub(crate) hide_thinking: bool,
    /// do not apply the chat template; print special tokens
    #[facet(default)]
    pub(crate) raw: bool,
    /// suppress token output
    #[facet(default)]
    pub(crate) quiet: bool,
    /// llama.cpp reference dump prefix for check
    #[facet(default)]
    pub(crate) reference: String,
    /// native drafter: auto, dspark, dflash2, or off (dspark/dflash2 need the ROCm IQ3 backend)
    #[facet(default)]
    pub(crate) drafter: DrafterChoice,
    /// 8-bit K/V cache: half the cache memory, NOT exact
    #[facet(default)]
    pub(crate) kv8: bool,
    /// (Metal) keep half of the exact K/V cache in memory and the older half in a temporary file
    #[facet(default)]
    pub(crate) kv_disk: bool,
    /// generation guidance: hidden or off (GPU backends)
    #[facet(default)]
    pub(crate) loopcd: Option<Guidance>,
    /// GPU execution profile (GPU backends)
    #[facet(default)]
    pub(crate) profile: Option<Profile>,
    /// GPU run/chat/serve: allow lossy V8 on old GPU pages before spill
    #[facet(default)]
    pub(crate) kv_v8_on_spill: bool,
    /// ROCm native IQ3 run: lossy Full-attention K/V, FP16 sliding window
    #[facet(default)]
    pub(crate) kv4: Option<Kv4>,
    /// ROCm: keep FP16 KV at all context lengths (may page to RAM/file)
    #[facet(default)]
    pub(crate) kv_exact: bool,
    /// up to four private RAM-backed chats (GPU chat)
    #[facet(default)]
    pub(crate) local_slots: bool,
    /// keep this many tokens' state across /reuse (GPU chat; positive multiple of 16)
    #[facet(default)]
    pub(crate) reuse_prefix_tokens: Option<usize>,
    /// serve port, 0 selects a free one; omitted means 8899 (Messages) or 8765 (WebUI)
    #[facet(default)]
    pub(crate) port: Option<u16>,
    /// Multi-Stream adapter (.imsa); required by serve and multistream on Metal
    #[facet(default)]
    pub(crate) adapter: Option<PathBuf>,
    /// Multi-Stream shared KV capacity in keys
    #[facet(default = 4096)]
    pub(crate) max_kv: usize,
    /// Multi-Stream tick count: a script's limit on Linux, the WebUI's run length on Metal
    #[facet(default)]
    pub(crate) max_ticks: Option<u32>,
    /// Multi-Stream WebUI silence penalty
    #[facet(default = 0.0f32)]
    pub(crate) silence_penalty: f32,
    /// total host checkpoint budget in MiB (Linux serve; 0 disables)
    #[facet(default = 512)]
    pub(crate) parking_ram_mib: u64,
    /// retained checkpoint count (Linux serve; at most 64)
    #[facet(default = 8)]
    pub(crate) parking_sessions: usize,
    /// release idle device KV after this many seconds (Linux serve; 0 disables)
    #[facet(default = 60)]
    pub(crate) parking_device_after: u64,
    /// opt in to anonymous temporary checkpoints in this directory (Linux serve)
    #[facet(default)]
    pub(crate) parking_disk: Option<PathBuf>,
    /// total temporary checkpoint budget in MiB (Linux serve)
    #[facet(default = 2048)]
    pub(crate) parking_disk_mib: u64,
    /// demote after this many seconds idle, or under RAM pressure (Linux serve)
    #[facet(default = 900)]
    pub(crate) parking_disk_after: u64,
    /// maximum live requests (Linux serve; 1 selects serial)
    #[facet(default = 3)]
    pub(crate) active_requests: usize,
    /// charged KV/state budget for overlapping requests in MiB (Linux serve)
    #[facet(default = 2048)]
    pub(crate) active_kv_mib: usize,
    /// cap aggregate live device KV/state in MiB (Linux serve; default: device headroom)
    #[facet(default)]
    pub(crate) active_device_kv_mib: Option<usize>,
    /// total active and waiting HTTP requests in concurrent mode (Linux serve)
    #[facet(default = 8)]
    pub(crate) admitted_requests: usize,
    /// per-response queued text bytes in concurrent mode (Linux serve), in KiB
    #[facet(default = 64)]
    pub(crate) output_buffer_kib: usize,
}

/// a native inference engine for Thinking Machines Inkling 2 Mini
#[derive(Debug, Facet)]
pub(crate) struct Cli {
    /// print this help and exit
    #[facet(args::named, args::short = 'h', args::help, default)]
    help: bool,
    #[facet(args::subcommand)]
    command: Command,
    /// attach a runtime implant/patch (repeatable: loop-escape, loopcd, policy:<path>, off, ...)
    #[facet(args::named, default)]
    pub(crate) patch: Vec<String>,
    /// disable default runtime implants (e.g. loop-escape)
    #[facet(args::named, default)]
    pub(crate) no_patch: bool,
    /// authorize one file snapshot for idle tool-prefix preparation (Linux serve; repeatable)
    #[facet(args::named, default)]
    pub(crate) tool_prefix_file: Vec<PathBuf>,
    #[facet(args::config, args::env_prefix = "INKSPREN")]
    #[facet(flatten)]
    pub(crate) cfg: Settings,
}

/// Where a setting came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Origin {
    File,
    Env,
    Cli,
}

impl Origin {
    pub(crate) fn describe(self) -> &'static str {
        match self {
            Self::File => "config.jsonc",
            Self::Env => "environment",
            Self::Cli => "command line",
        }
    }
}

/// What `parse` hands back: the typed command line, plus where each setting came from.
#[derive(Debug)]
pub(crate) struct Parsed {
    pub(crate) command: Command,
    pub(crate) patch: Vec<String>,
    pub(crate) no_patch: bool,
    pub(crate) tool_prefix_file: Vec<PathBuf>,
    pub(crate) startup: Settings,
    /// The setting layers that were read, lowest priority first: file, environment, command line.
    layers: [Option<figue::ConfigValue>; 3],
}

impl Parsed {
    fn layer<'a>(&'a self, field: &'a str) -> impl Iterator<Item = (usize, &'a figue::ConfigValue)> + 'a {
        self.layers.iter().enumerate().filter_map(move |(index, layer)| {
            layer
                .as_ref()
                .and_then(|layer| layer.get_by_path(&vec!["cfg".to_string(), field.to_string()]))
                .map(|value| (index, value))
        })
    }

    /// The origin of an explicitly set setting, `None` when it keeps its default. The root lists
    /// (`patch`, `tool_prefix_file`) live beside the settings in the command-line layer.
    pub(crate) fn origin(&self, field: &str) -> Option<Origin> {
        if let Some((index, _)) = self.layer(field).max_by_key(|(index, _)| *index) {
            return Some([Origin::File, Origin::Env, Origin::Cli][index]);
        }
        self.layers[2]
            .as_ref()
            .filter(|cli| cli.get_by_path(&vec![field.to_string()]).is_some())
            .map(|_| Origin::Cli)
    }

    /// The text of an explicitly set setting as its highest layer wrote it.
    pub(crate) fn startup_field_value(&self, field: &str) -> Option<String> {
        self.layer(field)
            .max_by_key(|(index, _)| *index)
            .map(|(_, value)| match value {
                figue::ConfigValue::String(text) => text.value.clone(),
                figue::ConfigValue::Bool(flag) => flag.value.to_string(),
                figue::ConfigValue::Integer(number) => number.value.to_string(),
                _ => String::new(),
            })
    }

    /// Where in its layer `field` was written, in the order the layer was read; ties are impossible.
    fn position(&self, field: &str) -> usize {
        self.layer(field)
            .find_map(|(index, _)| {
                let object = self.layers[index].as_ref()?.get_by_path(&vec!["cfg".to_string()])?;
                let figue::ConfigValue::Object(object) = object else { return None };
                object.value.keys().position(|key| key == field)
            })
            .unwrap_or(usize::MAX)
    }

    /// The temperature to run with. `--greedy` means 0; when both it and `--temp` are set, the
    /// one from the higher layer wins and, within one layer, the one written last.
    pub(crate) fn temperature(&self, default: f32) -> f32 {
        match (self.startup.greedy, self.startup.temp) {
            (false, temp) => temp.unwrap_or(default),
            (true, None) => 0.0,
            (true, Some(temp)) => match self.origin("greedy").cmp(&self.origin("temp")) {
                std::cmp::Ordering::Greater => 0.0,
                std::cmp::Ordering::Less => temp,
                std::cmp::Ordering::Equal if self.position("greedy") > self.position("temp") => 0.0,
                std::cmp::Ordering::Equal => temp,
            },
        }
    }

    /// Whether the prompt comes from `--file` rather than `--prompt`: when both are set, the one
    /// from the higher layer wins and, within one layer, the one written last.
    pub(crate) fn prompt_from_file(&self) -> bool {
        match self.origin("file").cmp(&self.origin("prompt")) {
            std::cmp::Ordering::Greater => true,
            std::cmp::Ordering::Less => false,
            std::cmp::Ordering::Equal => self.origin("file").is_some() && self.position("file") > self.position("prompt"),
        }
    }
}

/// The execution backend a setting reaches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Backend {
    Metal,
    Rocm,
    Cuda,
}

impl Backend {
    pub(crate) fn current() -> Self {
        #[cfg(all(target_os = "macos", feature = "metal"))]
        {
            Self::Metal
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "rocm"))]
        {
            Self::Rocm
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64", not(feature = "rocm"), feature = "cuda"))]
        {
            Self::Cuda
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Metal => "Metal",
            Self::Rocm => "ROCm",
            Self::Cuda => "CUDA",
        }
    }
}

impl std::fmt::Display for Backend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// Every setting, by field name, in help order; the warning pass walks this list.
pub(crate) const SETTING_FIELDS: &[&str] = &[
    "model", "prompt", "file", "max_tokens", "ctx", "effort", "system", "temp", "greedy", "top_p", "top_k",
    "seed", "hide_thinking", "raw", "quiet", "reference", "drafter", "kv8", "kv_disk", "loopcd", "profile",
    "kv_v8_on_spill", "kv4", "kv_exact", "local_slots", "reuse_prefix_tokens", "port", "adapter", "max_kv",
    "max_ticks", "silence_penalty", "parking_ram_mib", "parking_sessions",
    "parking_device_after", "parking_disk", "parking_disk_mib", "parking_disk_after", "active_requests",
    "active_kv_mib", "active_device_kv_mib", "admitted_requests", "output_buffer_kib",
];

/// What a backend does with an explicitly set setting it has no use for: the fallback that
/// applies instead. `None` means the backend uses the setting (or rejects it, see [`unsupported`]).
pub(crate) fn ignored(setting: &str, backend: Backend, command: &str) -> Option<&'static str> {
    match (backend, setting, command) {
        (Backend::Metal, "loopcd", _) => Some("Metal runs its native hidden guidance"),
        (Backend::Metal, "profile", _) => Some("using the native Metal kernel selection"),
        (Backend::Metal, "kv_exact", _) => None, // rejected by `unsupported`: exactness is not negotiable
        (_, "adapter", "serve") if backend != Backend::Metal => {
            Some("the Messages service has no Multi-Stream adapter")
        }
        (_, "max_kv", "serve") if backend != Backend::Metal => {
            Some("KV capacity follows --ctx and the concurrency budgets")
        }
        (_, "max_ticks", "serve") if backend != Backend::Metal => {
            Some("the Messages service runs one request at a time")
        }
        (_, "silence_penalty", "serve") if backend != Backend::Metal => {
            Some("the Messages service samples per request")
        }
        (Backend::Metal, "max_tokens" | "max_ticks", "serve") => {
            Some("the WebUI starts paused; the browser controls ticks")
        }
        (Backend::Metal, "parking_ram_mib" | "parking_sessions" | "parking_device_after"
            | "parking_disk" | "parking_disk_mib" | "parking_disk_after" | "active_requests" | "active_kv_mib"
            | "active_device_kv_mib" | "admitted_requests" | "output_buffer_kib", "serve") => {
            Some("the loopback Multi-Stream WebUI has no Messages request scheduler or checkpoint parking")
        }
        (Backend::Metal, "tick_script", "multistream") => Some("using the prompt-driven Metal tick runner"),
        (Backend::Metal, "layout" | "scheduling", "multistream") => {
            Some("the adapter declares its layout and arithmetic")
        }
        (Backend::Metal, "device", "multistream") => Some("Metal selects the device"),
        (Backend::Metal, "ctx", "serve" | "multistream") => {
            Some("the Multi-Stream engine uses --max-kv for its shared key cache")
        }
        (Backend::Metal, "prompt" | "file" | "system" | "effort", "serve") => {
            Some("the browser supplies the channel inputs")
        }
        (Backend::Metal, "system" | "effort", "multistream") => {
            Some("the adapter frames the prompt; the chat template is not applied")
        }
        (Backend::Rocm | Backend::Cuda, "kv_disk", _) => {
            Some("the GPU pager keeps exact K/V in its own host and file tiers (--parking-disk DIR for serve)")
        }
        (Backend::Cuda, "kv_exact", _) => Some("CUDA never migrates KV, so the cache is exact regardless"),
        _ => None,
    }
}

/// Requests a backend must refuse rather than quietly not honour: exactness guarantees and
/// semantic modes.
pub(crate) fn unsupported(setting: &str, backend: Backend, value: &str) -> Option<String> {
    match (backend, setting) {
        (Backend::Metal, "kv_v8_on_spill" | "kv_exact") => Some(format!(
            "--{} is a GPU pager option; Metal's cache is exact and has no pager",
            setting.replace('_', "-")
        )),
        (Backend::Metal | Backend::Cuda, "kv4") => {
            Some("--kv4 requires the ROCm native IQ3 backend".to_string())
        }
        (Backend::Metal, "local_slots" | "reuse_prefix_tokens") => Some(format!(
            "--{} is a GPU chat mode",
            setting.replace('_', "-")
        )),
        (_, "drafter", ) if value == "dspark" || value == "dflash2" => {
            if backend == Backend::Rocm && cfg!(feature = "rocm-iq3") {
                None
            } else {
                Some(format!("--drafter {value} requires an x86_64 Linux ROCm IQ3 build; use --drafter off"))
            }
        }
        _ => None,
    }
}

/// Why parsing stopped before producing a [`Parsed`].
#[derive(Debug)]
pub(crate) enum ParseError {
    /// `--help` or no command at all: figue's help for the requested scope, printed, exit 0.
    Help(String),
    /// A required argument is missing; the rendered diagnostics go to stderr, exit code 2.
    Missing(String),
    /// An invalid invocation; the rendered diagnostics are meant for stderr, exit code 2.
    Usage(String),
    /// Anything else that stopped the configured layers from being read.
    Other(String),
}

/// The directory holding [`CONFIG_FILE`] when the XDG convention applies.
pub(crate) fn xdg_config_home() -> Option<PathBuf> {
    std::env::var_os("XDG_CONFIG_HOME")
        .filter(|dir| Path::new(dir).is_absolute())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".config")))
}

/// How the layers and the backend policy behave, shown under every help.
const DESCRIPTION: &str = "Settings come from four layers, highest first: this command line; \
     INKSPREN__<FIELD> environment variables in SCREAMING_SNAKE_CASE (escape a comma inside a text \
     value as `\\,`); --cfg FILE or $XDG_CONFIG_HOME/inkspren/config.jsonc (JSON with comments); then \
     the defaults shown. A missing --cfg file is an error and the XDG file is optional. A value \
     replaces a lower one as a whole. An option a backend has no use for is reported once on \
     stderr with the fallback that applies; an option that would change exactness is an error \
     there instead.";

/// Help for the whole command line, rendered from the same schema that parses it.
pub(crate) fn help_text() -> String {
    figue::generate_help::<Cli>(&args::HelpConfig {
        program_name: Some("inkspren".into()),
        version: None,
        description: Some(DESCRIPTION.to_string()),
        width: 80,
    })
}

/// Parse the command line against the environment and the optional config file.
///
/// `None` reads the process environment and looks for no default file; tests pass a [`MockEnv`]
/// and a temporary directory so nothing leaks in from the machine running them.
pub(crate) fn parse(
    argv: impl IntoIterator<Item = String>,
    env: Option<MockEnv>,
    config_home: Option<PathBuf>,
) -> Result<Parsed, ParseError> {
    let builder = args::builder::<Cli>()
        .map_err(|error| ParseError::Other(error.to_string()))?
        .cli(|cli| cli.args(argv))
        .env(|env_layer| {
            let env_layer = env_layer.strict();
            match env {
                Some(env) => env_layer.source(env),
                None => env_layer,
            }
        })
        .help(|help| help.program_name("inkspren").description(DESCRIPTION))
        .file(|file| {
            let file = file.format(args::JsoncFormat).strict();
            match config_home.and_then(|dir| dir.join(CONFIG_FILE).into_os_string().into_string().ok()) {
                Some(path) => file.default_paths([path]),
                None => file,
            }
        })
        .build();
    match Driver::new(builder).run().into_result() {
        Ok(output) => {
            output.print_warnings();
            let report = output.report;
            let layers = report.layers;
            Ok(Parsed {
                command: output.value.command,
                patch: output.value.patch,
                no_patch: output.value.no_patch,
                tool_prefix_file: output.value.tool_prefix_file,
                startup: output.value.cfg,
                layers: [layers.file.value, layers.env.value, layers.cli.value],
            })
        }
        Err(DriverError::Help { text, suggestion: Some(suggestion), .. }) => {
            Err(ParseError::Missing(format!("{text}
{}", suggestion.render_pretty())))
        }
        Err(DriverError::Help { text, .. }) => Err(ParseError::Help(text)),
        Err(DriverError::Failed { report }) => Err(ParseError::Usage(report.render_pretty())),
        Err(error) => Err(ParseError::Other(error.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_with(args: &[&str], env: &[(&str, &str)], config_home: Option<PathBuf>) -> Result<Parsed, ParseError> {
        parse(
            args.iter().map(|s| s.to_string()),
            Some(MockEnv::from_pairs(env.iter().map(|(k, v)| (k.to_string(), v.to_string())))),
            config_home,
        )
    }

    fn write_config(dir: &Path, body: &str) {
        std::fs::create_dir_all(dir.join("inkspren")).unwrap();
        std::fs::write(dir.join(CONFIG_FILE), body).unwrap();
    }

    #[test]
    fn no_command_is_help_and_unknown_commands_are_usage_errors() {
        assert!(matches!(parse_with(&[], &[], None), Err(ParseError::Help(_))));
        match parse_with(&["chatt"], &[], None) {
            Err(ParseError::Usage(report)) => assert!(report.contains("chatt"), "{report}"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn cli_beats_env_beats_file_beats_defaults_and_origins_are_named() {
        let dir = tempfile::tempdir().unwrap();
        write_config(dir.path(), r#"{"temp": 0.7, "top_p": 0.1, "max_tokens": 5}"#);
        let parsed = parse_with(
            &["run", "--temp", "0"],
            &[("INKSPREN__TEMP", "0.8"), ("INKSPREN__MAX_TOKENS", "9")],
            Some(dir.path().to_path_buf()),
        )
        .unwrap();
        assert_eq!(parsed.temperature(1.0), 0.0, "an explicit zero on the CLI wins");
        assert_eq!(parsed.startup.top_p, 0.1, "untouched by the higher layers");
        assert_eq!(parsed.startup.max_tokens, Some(9), "the environment beats the file");
        assert_eq!(parsed.origin("temp"), Some(Origin::Cli));
        assert_eq!(parsed.origin("max_tokens"), Some(Origin::Env));
        assert_eq!(parsed.origin("top_p"), Some(Origin::File));
        assert_eq!(parsed.origin("seed"), None, "a default has no origin");
    }

    #[test]
    fn explicit_cfg_must_exist_while_the_xdg_file_is_optional() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("missing.jsonc");
        match parse_with(&["run", "--cfg", missing.to_str().unwrap()], &[], None) {
            Err(ParseError::Usage(report)) => assert!(report.contains("config file not found"), "{report}"),
            other => panic!("{other:?}"),
        }
        assert!(parse_with(&["run"], &[], Some(dir.path().to_path_buf())).is_ok());
        write_config(dir.path(), "{ // comments allowed\n \"temp\": 0.25 }");
        assert_eq!(parse_with(&["run"], &[], Some(dir.path().to_path_buf())).unwrap().startup.temp, Some(0.25));
    }

    #[test]
    fn omitted_optionals_stay_omitted_and_explicit_zero_is_kept() {
        let parsed = parse_with(&["run"], &[], None).unwrap();
        assert_eq!((parsed.startup.temp, parsed.startup.max_tokens, parsed.startup.ctx), (None, None, None));
        assert_eq!(parse_with(&["run", "--temp", "0", "--max-tokens", "0"], &[], None).unwrap().startup.temp, Some(0.0));
        assert_eq!(parse_with(&["run", "--max-tokens", "0"], &[], None).unwrap().startup.max_tokens, Some(0));
        assert_eq!(parse_with(&["run", "--patch", "a", "--patch", "b"], &[], None).unwrap().patch, ["a", "b"]);
        assert_eq!(parse_with(&["run", "--patch", "a"], &[], None).unwrap().patch, ["a"]);
    }

    #[test]
    fn strict_layers_reject_unknown_keys_and_mistyped_values() {
        match parse_with(&["run"], &[("INKSPREN__TEMPP", "1")], None) {
            Err(ParseError::Usage(report)) => assert!(report.contains("INKSPREN__TEMPP"), "{report}"),
            other => panic!("{other:?}"),
        }
        let dir = tempfile::tempdir().unwrap();
        write_config(dir.path(), r#"{"tempp": 1}"#);
        match parse_with(&["run"], &[], Some(dir.path().to_path_buf())) {
            Err(ParseError::Usage(report)) => assert!(report.contains("tempp"), "{report}"),
            other => panic!("{other:?}"),
        }
        match parse_with(&["run", "--temp", "abc"], &[], None) {
            Err(ParseError::Usage(report)) => assert!(report.contains("abc"), "{report}"),
            other => panic!("{other:?}"),
        }
        match parse_with(&["run", "--bogus"], &[], None) {
            Err(ParseError::Usage(report)) => assert!(report.contains("--bogus"), "{report}"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn greedy_and_prompt_file_follow_layer_then_position() {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), "from a file").unwrap();
        let path = file.path().to_str().unwrap();
        let parsed = parse_with(&["run", "--temp", "0.7", "--greedy"], &[], None).unwrap();
        assert_eq!(parsed.temperature(1.0), 0.0);
        let parsed = parse_with(&["run", "--greedy", "--temp", "0.7"], &[], None).unwrap();
        assert_eq!(parsed.temperature(1.0), 0.7);
        assert!(parse_with(&["run", "--prompt", "hi", "--file", path], &[], None).unwrap().prompt_from_file());
        assert!(!parse_with(&["run", "--file", path, "--prompt", "hi"], &[], None).unwrap().prompt_from_file());
        // a higher layer wins regardless of position: the file sets --file, the CLI sets --prompt
        let dir = tempfile::tempdir().unwrap();
        write_config(dir.path(), &format!(r#"{{"file": {path:?}}}"#));
        assert!(!parse_with(&["run", "--prompt", "hi"], &[], Some(dir.path().to_path_buf())).unwrap().prompt_from_file());
    }
}
