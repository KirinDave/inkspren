#[path = "cli_runtime.rs"]
pub(crate) mod cli_runtime;
#[cfg(any(test, target_os = "linux"))]
#[path = "context.rs"]
pub(crate) mod context;
#[cfg(all(target_os = "macos", feature = "metal"))]
use inkspren::{engine, metal, session};
use inkspren::{guidance, tokenizer};
#[cfg(all(target_os = "macos", feature = "metal"))]
#[path = "metal_cli.rs"]
pub(crate) mod metal_cli;
#[cfg(all(target_os = "macos", feature = "metal"))]
#[path = "metal_release_cli.rs"]
pub(crate) mod metal_release_cli;
#[cfg(all(target_os = "macos", feature = "metal"))]
use metal_startup::ReleaseAction;
#[cfg(all(
    target_os = "linux",
    any(feature = "rocm", feature = "cuda")
))]
use crate::gpu;
#[path = "policy_cli.rs"]
pub(crate) mod policy_cli;
#[cfg(any(
    all(target_os = "linux", feature = "rocm"),
    all(target_os = "macos", feature = "metal")
))]
#[path = "multistream_args.rs"]
pub(crate) mod multistream_args;
#[cfg(all(
    feature = "serve",
    any(feature = "rocm", feature = "cuda"),
    target_os = "linux"
))]
use crate::serve;
#[path = "startup.rs"]
pub(crate) mod startup;
#[cfg(all(target_os = "macos", feature = "metal"))]
#[path = "metal_startup.rs"]
pub(crate) mod metal_startup;
#[cfg(test)]
#[path = "cli_parse_tests.rs"]
mod parse_tests;

use std::error::Error;
pub(crate) use startup::DrafterChoice;
pub(crate) use tokenizer::Tokenizer;

pub(crate) type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[cfg(all(feature = "serve", target_os = "linux"))]
pub(crate) struct ConcurrencyOptions {
    pub(crate) active_requests: usize,
    pub(crate) active_kv_mib: usize,
    pub(crate) active_device_kv_mib: Option<usize>,
    pub(crate) admitted_requests: usize,
    pub(crate) output_buffer_kib: usize,
}

/// The runtime's view of the startup configuration: backend code reads this, never the layers.
pub(crate) struct Opts {
    /// serve / Multi-Stream WebUI port; omitted means 8899 for Messages, 8765 for a WebUI
    pub(crate) port: u16,
    /// whether --port was set by any layer (on Linux multistream it implies the WebUI)
    pub(crate) port_configured: bool,
    /// Metal diagnostics step stop (kept for the diagnostics handlers)
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) stop: usize,
    #[cfg(all(feature = "serve", target_os = "linux"))]
    pub(crate) parking: serve::parking::Options,
    #[cfg(all(feature = "serve", target_os = "linux"))]
    pub(crate) tool_prefix_files: Vec<std::path::PathBuf>,
    #[cfg(all(feature = "serve", target_os = "linux"))]
    pub(crate) concurrency: ConcurrencyOptions,
    pub(crate) kv8: bool, pub(crate) kv_disk: bool,
    #[cfg(all(
        target_os = "linux",
        any(feature = "rocm", feature = "cuda")
    ))]
    pub(crate) kv_v8_on_spill: bool,
    #[cfg(all(
        target_os = "linux",
        any(feature = "rocm", feature = "cuda")
    ))]
    pub(crate) kv4: Option<gpu::Kv4Selection>,
    #[cfg(all(target_os = "linux", feature = "rocm"))]
    pub(crate) kv_exact: bool,
    pub(crate) reuse_prefix_tokens: Option<usize>,
    pub(crate) local_slots: bool,
    #[cfg(all(
        target_os = "linux",
        any(feature = "rocm", feature = "cuda")
    ))]
    pub(crate) guidance: guidance::Guidance,
    #[cfg(all(
        target_os = "linux",
        any(feature = "rocm", feature = "cuda")
    ))]
    pub(crate) gpu_profile: Option<gpu::Profile>,
    pub(crate) patches: Vec<String>,
    pub(crate) no_patch: bool,
    pub(crate) drafter: DrafterChoice,
    pub(crate) registered_iq3: bool,
    pub(crate) model: String, pub(crate) prompt: String, pub(crate) n: usize, pub(crate) ctx: Option<usize>, pub(crate) raw: bool, pub(crate) effort: String, pub(crate) reference: String, pub(crate) quiet: bool,
    pub(crate) system: String, pub(crate) temp: f32, pub(crate) top_p: f32, pub(crate) top_k: usize, pub(crate) seed: u64, pub(crate) hide_thinking: bool, pub(crate) n_set: bool,
    /// Multi-Stream: adapter, shared KV capacity in keys, tick limit, WebUI silence penalty
    pub(crate) adapter: Option<std::path::PathBuf>, pub(crate) max_kv: usize, pub(crate) max_ticks: Option<u32>, pub(crate) silence_penalty: f32,
}

fn supports_private_chat(command: &str) -> bool {
    cfg!(all(
        target_os = "linux",
        any(feature = "rocm", feature = "cuda")
    )) && command == "chat"
}

/// Settings that belong to particular commands: giving one to another command on the command
/// line is a usage error, while the same key from the environment or the config file is merely
/// unused there (a file is shared by every command).
const COMMAND_SETTINGS: &[(&str, &[&str], &str)] = &[
    ("port", &["serve", "multistream"], "serve and multistream"),
    ("parking_ram_mib", &["serve"], "serve"),
    ("parking_sessions", &["serve"], "serve"),
    ("parking_device_after", &["serve"], "serve"),
    ("parking_disk", &["serve"], "serve"),
    ("parking_disk_mib", &["serve"], "serve"),
    ("parking_disk_after", &["serve"], "serve"),
    ("active_requests", &["serve"], "serve"),
    ("active_kv_mib", &["serve"], "serve"),
    ("active_device_kv_mib", &["serve"], "serve"),
    ("admitted_requests", &["serve"], "serve"),
    ("output_buffer_kib", &["serve"], "serve"),
    ("adapter", &["serve", "multistream"], "serve and multistream"),
    ("max_kv", &["serve", "multistream"], "serve and multistream"),
    ("max_ticks", &["serve", "multistream"], "serve and multistream"),
    ("silence_penalty", &["serve", "multistream"], "serve and multistream"),
    ("tool_prefix_files", &["serve"], "serve"),
    ("reference", &["check"], "check"),
];

/// Generation-only settings that `serve` on Linux has no use for at all (the Messages API carries
/// them per request). On Metal the WebUI warns instead (see `startup::ignored`).
#[cfg(all(target_os = "linux", feature = "rocm"))]
const SERVE_GENERATION_SETTINGS: &[&str] = &["system", "raw", "prompt", "file", "quiet", "hide_thinking"];

/// The rules that need both the command and the layers, checked before anything is read.
pub(crate) fn validate(command: &str, parsed: &startup::Parsed) -> std::result::Result<(), startup::UsageError> {
    use startup::UsageError;
    let c = &parsed.startup;
    let backend = startup::Backend::current();
    for (setting, commands, names) in COMMAND_SETTINGS {
        if !commands.contains(&command) && parsed.origin(setting) == Some(startup::Origin::Cli) {
            return Err(UsageError::CommandScope { flag: UsageError::flag(setting), commands: names });
        }
    }
    if command != "serve" && parsed.origin("tool_prefix_file") == Some(startup::Origin::Cli) {
        return Err(UsageError::CommandScope { flag: "tool-prefix-file".into(), commands: "serve" });
    }
    #[cfg(all(target_os = "linux", feature = "rocm"))]
    if command == "serve" {
        for flag in SERVE_GENERATION_SETTINGS {
            if parsed.origin(*flag) == Some(startup::Origin::Cli) {
                return Err(UsageError::ServeGenerationFlag { flag });
            }
        }
    }
    for setting in startup::SETTING_FIELDS {
        if let Some(value) = explicit_value(parsed, setting) {
            if let Some(error) = startup::unsupported(setting, backend, &value) {
                return Err(error);
            }
        }
    }
    if c.ctx.is_some_and(|ctx| ctx < 64) {
        return Err(UsageError::CtxMinimum);
    }
    let private_chat = supports_private_chat(command);
    if c.local_slots && !private_chat {
        return Err(UsageError::LocalSlotsBackend);
    }
    if c.reuse_prefix_tokens.is_some() {
        if !private_chat {
            return Err(UsageError::ReusePrefixBackend);
        }
        if !c.reuse_prefix_tokens.is_some_and(|n| n.is_multiple_of(16)) {
            return Err(UsageError::ReusePrefixMultiple);
        }
    }
    if c.local_slots && c.reuse_prefix_tokens.is_some() {
        return Err(UsageError::SlotsAndReuse);
    }
    if let Some(cap) = c.ctx {
        if c.reuse_prefix_tokens.is_some_and(|prefix| prefix >= cap) {
            return Err(UsageError::ReusePrefixCap { cap });
        }
    }
    if c.kv8 && c.kv_disk {
        return Err(UsageError::Kv8AndKvDisk);
    }
    #[cfg(all(
        target_os = "linux",
        any(feature = "rocm", feature = "cuda")
    ))]
    {
        use gpu::Profile;
        if c.profile.is_some() && !Profile::selectable(command) {
            return Err(UsageError::ProfileCommand);
        }
        if !matches!(command, "run" | "chat" | "serve") {
            if c.kv_v8_on_spill {
                return Err(UsageError::SpillFlagCommand);
            }
            #[cfg(feature = "rocm")]
            if c.kv_exact {
                return Err(UsageError::ExactFlagCommand);
            }
        }
        #[cfg(feature = "rocm")]
        if c.kv_exact && (c.kv8 || c.kv4.is_some() || c.kv_v8_on_spill) {
            return Err(UsageError::ExactWithLossy);
        }
        if guidance::select(c.loopcd, true, command).is_err() {
            return Err(UsageError::LoopcdCommand);
        }
    }
    if c.drafter.explicit()
        && !matches!(command, "run" | "chat" | "serve")
        && !matches!(&parsed.command, startup::Command::Cartridge(args) if args.uses_setting("drafter"))
    {
        return Err(UsageError::DrafterCommand);
    }
    #[cfg(all(feature = "serve", target_os = "linux"))]
    if command == "serve" {
        if c.active_requests > c.admitted_requests {
            return Err(UsageError::ActiveExceedsAdmitted);
        }
        for (flag, value, maximum) in [
            ("--active-requests", c.active_requests, 64),
            ("--active-kv-mib", c.active_kv_mib, 1_048_576),
            ("--admitted-requests", c.admitted_requests, 256),
            ("--output-buffer-kib", c.output_buffer_kib, 1024),
        ] {
            if !(1..=maximum).contains(&value) {
                return Err(UsageError::Range { flag, maximum });
            }
        }
        if c.active_device_kv_mib.is_some_and(|mib| !(1..=1_048_576).contains(&mib)) {
            return Err(UsageError::DeviceKvCapacity);
        }
    }
    Ok(())
}

/// The text of an explicitly set setting, for the few rules that depend on the value.
fn explicit_value(parsed: &startup::Parsed, setting: &str) -> Option<String> {
    parsed.startup_field_value(setting)
}

/// The settings this backend has no use for, as typed values; the caller prints them.
pub(crate) fn ignored_warnings(command: &str, parsed: &startup::Parsed) -> Vec<startup::IgnoredSetting> {
    ignored_warnings_on(startup::Backend::current(), command, parsed)
}

/// [`ignored_warnings`] for an explicit backend, so the policy can be checked on any machine.
pub(crate) fn ignored_warnings_on(backend: startup::Backend, command: &str, parsed: &startup::Parsed) -> Vec<startup::IgnoredSetting> {
    let mut warnings: Vec<startup::IgnoredSetting> = startup::SETTING_FIELDS
        .iter()
        .filter_map(|setting| {
            let origin = parsed.origin(setting)?;
            let fallback = startup::ignored(setting, backend, command)?;
            Some(startup::IgnoredSetting { setting, origin, backend, fallback })
        })
        .collect();
    if backend == startup::Backend::Metal && command == "serve" {
        if let Some(origin) = parsed.origin("tool_prefix_file") {
            warnings.push(startup::IgnoredSetting {
                setting: "tool_prefix_file",
                origin,
                backend,
                fallback: startup::Fallback::WebuiNoScheduler,
            });
        }
    }
    warnings
}

/// Warnings for explicitly set settings the cartridge action does not use.
fn cartridge_warnings(args: &crate::cartridge_cli::CartridgeArgs, parsed: &startup::Parsed) -> Vec<startup::IgnoredSetting> {
    let backend = startup::Backend::current();
    startup::SETTING_FIELDS
        .iter()
        .filter_map(|setting| {
            let origin = parsed.origin(setting)?;
            if args.uses_setting(setting) {
                return None;
            }
            Some(startup::IgnoredSetting { setting, origin, backend, fallback: startup::Fallback::CartridgeAction(args.name()) })
        })
        .collect()
}

/// Resolve the typed layers into [`Opts`] for one command, after [`validate`] accepted them.
pub(crate) fn startup_options(command: &str, parsed: &startup::Parsed) -> std::result::Result<Opts, startup::StartupError> {
    let c = &parsed.startup;
    let prompt = match c.file.as_ref().filter(|_| parsed.prompt_from_file()) {
        Some(path) => std::fs::read_to_string(path).map_err(|source| startup::StartupError::PromptFile {
            path: path.display().to_string(),
            source,
        })?,
        None => c.prompt.clone(),
    };
    let webui = matches!(command, "serve" | "multistream");
    #[cfg(all(target_os = "linux", feature = "rocm"))]
    let (kv4, kv_exact) = (c.kv4.map(|kv4| match kv4 { startup::Kv4::Full => gpu::Kv4Selection::Full, startup::Kv4::Sparse => gpu::Kv4Selection::Sparse }), c.kv_exact);
    #[cfg(not(all(target_os = "linux", feature = "rocm")))]
    let (kv4, kv_exact) = (None, false);
    let mut o = Opts {
        port: c.port.unwrap_or(if backend_is_metal() || command == "multistream" { 8765 } else { 8899 }),
        port_configured: c.port.is_some(),
        stop: 1,
        #[cfg(all(feature = "serve", target_os = "linux"))]
        parking: serve::parking::Options {
            ram_mib: c.parking_ram_mib,
            sessions: c.parking_sessions,
            device_after_s: c.parking_device_after,
            disk_dir: c.parking_disk.clone(),
            disk_mib: c.parking_disk_mib,
            disk_after_s: c.parking_disk_after,
        },
        #[cfg(all(feature = "serve", target_os = "linux"))]
        tool_prefix_files: match parsed.tool_prefix_file.as_slice() {
            [] => c.tool_prefix_files.clone(),
            repeated => repeated.to_vec(),
        },
        #[cfg(all(feature = "serve", target_os = "linux"))]
        concurrency: ConcurrencyOptions {
            active_requests: c.active_requests,
            active_kv_mib: c.active_kv_mib,
            active_device_kv_mib: c.active_device_kv_mib,
            admitted_requests: c.admitted_requests,
            output_buffer_kib: c.output_buffer_kib,
        },
        kv8: c.kv8,
        kv_disk: c.kv_disk,
        #[cfg(all(
            target_os = "linux",
            any(feature = "rocm", feature = "cuda")
        ))]
        kv_v8_on_spill: c.kv_v8_on_spill,
        #[cfg(all(
            target_os = "linux",
            any(feature = "rocm", feature = "cuda")
        ))]
        kv4,
        #[cfg(all(target_os = "linux", feature = "rocm"))]
        kv_exact,
        reuse_prefix_tokens: c.reuse_prefix_tokens,
        local_slots: c.local_slots,
        #[cfg(all(
            target_os = "linux",
            any(feature = "rocm", feature = "cuda")
        ))]
        guidance: guidance::select(c.loopcd, true, command).expect("validated"),
        #[cfg(all(
            target_os = "linux",
            any(feature = "rocm", feature = "cuda")
        ))]
        gpu_profile: c.profile.map(|profile| match profile { startup::Profile::Fast => gpu::Profile::Fast, startup::Profile::Reference => gpu::Profile::Reference }),
        patches: c.patches.iter().cloned().chain(parsed.patch.iter().cloned()).collect(),
        no_patch: parsed.no_patch,
        drafter: c.drafter,
        registered_iq3: false,
        model: c.model.clone(),
        prompt,
        n: c.max_tokens.unwrap_or(16384),
        n_set: c.max_tokens.is_some(),
        ctx: c.ctx,
        raw: c.raw,
        effort: c.effort.clone(),
        reference: c.reference.clone(),
        quiet: c.quiet,
        system: c.system.clone(),
        temp: parsed.temperature(if webui && backend_is_metal() { 0.4 } else { 0.7 }),
        top_p: c.top_p,
        top_k: c.top_k,
        seed: c.seed,
        hide_thinking: c.hide_thinking,
        adapter: c.adapter.clone(),
        max_kv: c.max_kv,
        max_ticks: c.max_ticks,
        silence_penalty: c.silence_penalty,
    };
    if o.seed == 0 {
        o.seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
    }
    Ok(o)
}

#[cfg(all(target_os = "macos", feature = "metal"))]
fn backend_is_metal() -> bool {
    true
}
#[cfg(not(all(target_os = "macos", feature = "metal")))]
fn backend_is_metal() -> bool {
    false
}

/// A command's own validation failure is a usage error: reported on stderr, exit code 2.
pub(crate) fn usage<E: Into<startup::UsageError>>(result: std::result::Result<(), E>) -> Result<()> {
    match result {
        Ok(()) => Ok(()),
        Err(error) => {
            let error = error.into();
            tracing::error!(error = ?error, "usage error");
            eprintln!("{error}");
            std::process::exit(2);
        }
    }
}

/// Parse the command line the way the executable does: help prints and exits 0, an invalid
/// invocation reports and exits 2, anything else becomes the command's [`Opts`].
#[cfg(test)]
pub(crate) fn parse_args(
    argv: impl IntoIterator<Item = String>,
) -> Result<(String, Opts)> {
    let parsed = parse_layers(argv)?;
    let command = parsed.command.as_str().to_string();
    let options = startup_options(&command, &parsed)?;
    Ok((command, options))
}

/// The layers and their validation, with the executable's exit codes. `help` prints and exits.
fn parse_layers(argv: impl IntoIterator<Item = String>) -> Result<startup::Parsed> {
    let parsed = startup::parse(argv, None, startup::xdg_config_home()).and_then(|parsed| match parsed.command {
        startup::Command::Help => Err(startup::ParseError::Help(startup::help_text())),
        _ => Ok(parsed),
    });
    let parsed = match parsed {
        Ok(parsed) => parsed,
        Err(startup::ParseError::Help(text)) => {
            println!("{text}");
            std::process::exit(0);
        }
        Err(startup::ParseError::Missing(report)) => {
            eprintln!("{report}");
            std::process::exit(2);
        }
        Err(startup::ParseError::Usage(report)) => {
            eprintln!("{report}");
            std::process::exit(2);
        }
        Err(startup::ParseError::Other(error)) => return Err(error.into()),
    };
    let command = parsed.command.as_str();
    if let Err(error) = validate(command, &parsed) {
        tracing::error!(error = ?error, "usage error");
        eprintln!("{error}");
        std::process::exit(2);
    }
    Ok(parsed)
}

/// reasoning effort as rendered by the GGUF chat template
pub(crate) fn effort_str(e: &str) -> String {
    let v = match e.trim() {
        "none" => 0.0, "minimal" => 0.1, "low" => 0.2, "medium" => 0.7, "high" => 0.9, "xhigh" | "max" => 0.99,
        x => x.parse::<f64>().unwrap_or(0.9).clamp(0.0, 0.99),
    };
    if v == 0.0 { "0".into() } else { format!("{v}") }
}

pub(crate) fn first_turn(o: &Opts, user: &str) -> String {
    let mut s = String::new();
    if !o.system.is_empty() { s += &format!("<|message_system|><|content_text|>{}<|end_message|>", o.system); }
    s += &format!("<|message_system|><|content_text|>Thinking effort level: {}<|end_message|>", effort_str(&o.effort));
    s += &format!("<|message_user|><|content_text|>{user}<|end_message|>");
    s
}

pub(crate) fn softcap(x: f32, c: f32) -> f32 { if c > 0.0 { c * (x / c).tanh() } else { x } }

const GIB: u64 = 1024 * 1024 * 1024;
// Weight sizes plus ~2-3.5 GiB headroom for KV cache and scratch:
// Q4_K_M is ~16.3 GiB, IQ3_XXS is ~10.9 GiB, IQ2_XXS is ~7.9 GiB.
const Q4_VRAM_THRESHOLD: u64 = 20 * GIB;
const IQ3_VRAM_THRESHOLD: u64 = 13 * GIB;
const IQ2_VRAM_THRESHOLD: u64 = 10 * GIB;

fn auto_target_for_vram(
    available_vram: Option<u64>,
    has_q4: bool,
    has_iq3: bool,
) -> crate::assets::TargetKind {
    use crate::assets::TargetKind;
    if !has_iq3 {
        return TargetKind::Q4;
    }
    match available_vram {
        Some(vram) if has_q4 && vram >= Q4_VRAM_THRESHOLD => TargetKind::Q4,
        Some(vram) if vram >= IQ3_VRAM_THRESHOLD => TargetKind::Iq3,
        Some(vram) if vram >= IQ2_VRAM_THRESHOLD => TargetKind::Iq2,
        // When no model fits cleanly in VRAM + KV headroom (or VRAM cannot be queried),
        // fall back to IQ3 rather than IQ2 for now: IQ3 currently has cold expert bank
        // staging, speculative drafting, and growing KV4, while IQ2 does not yet.
        // Switch this fallback to IQ2 once IQ2 has parity with the IQ3 optimizations.
        _ => TargetKind::Iq3,
    }
}

pub(crate) fn resolve_model_path(value: &str) -> Result<(String, bool)> {
    let has_iq3 = cfg!(all(target_os = "linux", feature = "iq3"));
    let has_q4 = cfg!(any(
        all(target_os = "macos", feature = "metal"),
        all(target_os = "linux", feature = "q4")
    ));
    let default = if value == "auto" {
        auto_target_for_vram(available_vram_bytes(), has_q4, has_iq3)
    } else if has_iq3 {
        crate::assets::TargetKind::Iq3
    } else {
        crate::assets::TargetKind::Q4
    };
    let choice = target_choice(value, default);
    let registered_iq3 = matches!(
        choice,
        crate::assets::TargetChoice::Registered(crate::assets::TargetKind::Iq3)
    );
    let path = crate::assets::resolve_target(choice)?
        .into_os_string()
        .into_string()
        .map_err(|_| "target GGUF path is not UTF-8")?;
    Ok((path, registered_iq3))
}

fn available_vram_bytes() -> Option<u64> {
    #[cfg(all(
        target_os = "linux",
        any(feature = "rocm", feature = "cuda")
    ))]
    {
        gpu::available_vram_bytes()
    }
    #[cfg(not(all(
        target_os = "linux",
        any(feature = "rocm", feature = "cuda")
    )))]
    {
        None
    }
}

fn target_choice(value: &str, default: crate::assets::TargetKind) -> crate::assets::TargetChoice {
    use crate::assets::{TargetChoice, TargetKind};
    let named = match value {
        "auto" => default,
        "iq3" | "IQ3_XXS" | "UD-IQ3_XXS" => TargetKind::Iq3,
        "iq2" | "IQ2_XXS" | "UD-IQ2_XXS" => TargetKind::Iq2,
        "q4" | "Q4_K_M" => TargetKind::Q4,
        _ => return TargetChoice::Local(value.into()),
    };
    TargetChoice::Registered(named)
}

pub(crate) fn resolve_startup(command: &str, options: &mut Opts) -> Result<()> {
    if !matches!(command, "run" | "chat" | "serve" | "bench" | "check") {
        return Err(format!("unknown command {command:?}; use inkspren help").into());
    }
    #[cfg(all(target_os = "linux", not(feature = "serve")))]
    if command == "serve" {
        return Err("serve requires building with the serve feature".into());
    }
    if options.drafter.explicit() {
        if !cfg!(all(target_os = "linux", feature = "rocm", feature = "iq3")) {
            return Err("a native drafter requires a Linux ROCm IQ3 build; use --drafter off".into());
        }
        if !matches!(command, "run" | "chat" | "serve") {
            return Err("native drafters are available for run, chat, serve, and ROCm cartridge read".into());
        }
    }
    if options.kv8 && options.kv_disk {
        return Err("--kv8 and --kv-disk are mutually exclusive".into());
    }
    let (model, registered_iq3) = resolve_model_path(&options.model)?;
    options.registered_iq3 = registered_iq3;
    options.model = model;
    Ok(())
}

/// Opt-in structured events on stderr: `INKSPREN_LOG=info` (or `RUST_LOG`), off otherwise.
/// Warnings and errors never depend on it, and no prompt or setting value is ever logged.
pub(crate) fn init_tracing() {
    use tracing_subscriber::EnvFilter;
    let filter = EnvFilter::try_from_env("INKSPREN_LOG").or_else(|_| EnvFilter::try_from_default_env());
    if let Ok(filter) = filter {
        tracing_subscriber::fmt().with_env_filter(filter).with_writer(std::io::stderr).init();
    }
}

pub(crate) fn main() -> Result<()> {
    let span = tracing::info_span!("startup");
    let _guard = span.enter();
    let argv = std::env::args_os()
        .skip(1)
        .map(|arg| arg.into_string())
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| startup::StartupError::NonUtf8Args)?;
    let parsed = parse_layers(argv)?;
    let command = parsed.command.as_str().to_string();
    let backend = startup::Backend::current();
    let set_in = |origin| startup::SETTING_FIELDS.iter().filter(|s| parsed.origin(s) == Some(origin)).count();
    tracing::info!(command, backend = %backend, cli = set_in(startup::Origin::Cli), env = set_in(startup::Origin::Env), file = set_in(startup::Origin::File), "layers resolved");
    let mut options = startup_options(&command, &parsed)?;
    for warning in ignored_warnings(&command, &parsed) {
        tracing::warn!(setting = warning.setting, origin = ?warning.origin, backend = %warning.backend, fallback = %warning.fallback, "setting ignored");
        eprintln!("{warning}");
    }
    tracing::info!(command, "dispatch");
    // Everything that borrows the layers happens before a match arm moves the command away.
    if let startup::Command::Cartridge(args) = &parsed.command {
        let settings = cartridge_settings(&parsed);
        usage(args.validate(&settings))?;
        for warning in cartridge_warnings(args, &parsed) {
            eprintln!("{warning}");
        }
        let startup::Command::Cartridge(args) = parsed.command else { unreachable!() };
        return crate::cartridge_cli::run(args, settings);
    }
    #[cfg(all(target_os = "macos", feature = "metal"))]
    let model_explicit = parsed.origin("model").is_some();
    #[cfg(all(target_os = "macos", feature = "metal"))]
    let release = release_options(&parsed, &options);
    #[cfg(all(target_os = "linux", feature = "rocm"))]
    if let startup::Command::Multistream(args) = &parsed.command {
        usage(args.validate(&options, &parsed))?;
    }
    #[cfg(all(target_os = "macos", feature = "metal"))]
    if let startup::Command::Multistream(args) = &parsed.command {
        usage(args.validate(&options, &parsed))?;
    }
    match parsed.command {
        startup::Command::Help => unreachable!("handled by parse_layers"),
        startup::Command::Policy(args) => {
            usage(args.validate())?;
            return policy_cli::run(args);
        }
        startup::Command::Cartridge(_) => unreachable!("handled above"),
        #[cfg(all(target_os = "linux", feature = "rocm"))]
        startup::Command::Multistream(args) => return gpu::run_multistream(args, &options),
        #[cfg(all(
            feature = "serve",
            all(feature = "rocm", feature = "iq3"),
            target_os = "linux"
        ))]
        startup::Command::ForkExact(args) => return gpu::local_fork::run(args),
        #[cfg(all(target_os = "macos", feature = "metal"))]
        startup::Command::Multistream(args) => {
            let release = metal_startup::ReleaseOptions {
                interrupt: args.interrupt,
                interrupt_at: args.interrupt_at,
                peer_kv: args.peer_kv,
                ..release
            };
            return metal_release(ReleaseAction::Multistream, release, &options, model_explicit);
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        startup::Command::Debug(debug) => {
            usage(debug.action.validate(&options.reference))?;
            return metal_cli::diagnostics(debug.action, &options);
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        startup::Command::Batch(args) => {
            let mut release = release;
            usage(args.apply(&mut release))?;
            return metal_release(ReleaseAction::Batch, release, &options, model_explicit);
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        startup::Command::BenchBatch(args) => {
            let mut release = release;
            usage(args.apply(&mut release))?;
            return metal_release(ReleaseAction::BenchBatch, release, &options, model_explicit);
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        startup::Command::ProfBatch(args) => {
            let mut release = release;
            usage(args.apply(&mut release))?;
            return metal_release(ReleaseAction::ProfBatch, release, &options, model_explicit);
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        startup::Command::CheckBatch(args) => {
            let mut release = release;
            usage(args.apply(&mut release))?;
            return metal_release(ReleaseAction::CheckBatch, release, &options, model_explicit);
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        startup::Command::BenchMoeOpt(args) => {
            let mut release = release;
            usage(args.apply(&mut release))?;
            return metal_release(ReleaseAction::BenchMoeOpt, release, &options, model_explicit);
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        startup::Command::Kbatch => return metal_release(ReleaseAction::Kbatch, release, &options, model_explicit),
        #[cfg(all(target_os = "macos", feature = "metal"))]
        startup::Command::KvShareProbe => return metal_release(ReleaseAction::KvShareProbe, release, &options, model_explicit),
        #[cfg(all(target_os = "macos", feature = "metal"))]
        startup::Command::BenchOffload(args) => {
            let mut release = release;
            args.apply(&mut release);
            return metal_release(ReleaseAction::BenchOffload, release, &options, model_explicit);
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        startup::Command::Bench256k(args) => {
            let mut release = release;
            usage(args.apply(&mut release))?;
            return metal_release(ReleaseAction::Bench256k, release, &options, model_explicit);
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        startup::Command::Needle10m(args) => {
            let mut release = release;
            args.apply(&mut release);
            return metal_release(ReleaseAction::Needle10m, release, &options, model_explicit);
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        startup::Command::KvProbe(args) => {
            let mut release = release;
            args.apply(&mut release);
            return metal_release(ReleaseAction::KvProbe, release, &options, model_explicit);
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        startup::Command::PersonaCheck(args) => {
            let mut release = release;
            args.apply(&mut release);
            return metal_release(ReleaseAction::PersonaCheck, release, &options, model_explicit);
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        startup::Command::PersonaServe(args) => {
            let mut release = release;
            args.apply(&mut release);
            return metal_release(ReleaseAction::PersonaServe, release, &options, model_explicit);
        }
        startup::Command::Run
        | startup::Command::Chat
        | startup::Command::Serve
        | startup::Command::Bench
        | startup::Command::Check => {}
    }
    resolve_startup(&command, &mut options)?;
    #[cfg(all(target_os = "macos", feature = "metal"))]
    if command == "serve" {
        return metal_release(ReleaseAction::Serve, release_options(&parsed, &options), &options, model_explicit);
    }
    #[cfg(all(target_os = "macos", feature = "metal"))]
    metal_cli::command(&command, &options)?;
    #[cfg(all(
        target_os = "linux",
        any(feature = "rocm", feature = "cuda")
    ))]
    gpu::command(&command, &options)?;
    Ok(())
}

/// The effective explicitly set shared settings a cartridge action may use.
fn cartridge_settings(parsed: &startup::Parsed) -> crate::cartridge_cli::CartridgeSettings {
    let c = &parsed.startup;
    let explicit = |setting: &str| parsed.origin(setting).is_some();
    crate::cartridge_cli::CartridgeSettings {
        model: explicit("model").then(|| c.model.clone()),
        ctx: c.ctx.filter(|_| explicit("ctx")),
        max_tokens: c.max_tokens,
        prompt: explicit("prompt").then(|| c.prompt.clone()),
        file: c.file.clone(),
        system: explicit("system").then(|| c.system.clone()),
        temp: (explicit("temp") || explicit("greedy")).then(|| parsed.temperature(1.0)),
        top_p: explicit("top_p").then_some(c.top_p),
        effort: explicit("effort").then(|| c.effort.clone()),
        loopcd: c.loopcd,
        drafter: explicit("drafter").then_some(c.drafter),
    }
}



#[cfg(all(target_os = "macos", feature = "metal"))]
fn release_options(parsed: &startup::Parsed, options: &Opts) -> metal_startup::ReleaseOptions {
    use metal_startup::ReleaseOptions;
    let c = &parsed.startup;
    ReleaseOptions {
        adapter: c.adapter.as_ref().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default(),
        port: options.port,
        max_kv: options.max_kv,
        max_ticks: options.max_ticks.unwrap_or(96),
        silence_penalty: options.silence_penalty,
        temp_set: parsed.origin("temp").is_some() || parsed.origin("greedy").is_some(),
        ..Default::default()
    }
}

/// A Metal release mode: its own validation runs before anything is resolved or loaded.
#[cfg(all(target_os = "macos", feature = "metal"))]
fn metal_release(
    action: metal_startup::ReleaseAction,
    release: metal_startup::ReleaseOptions,
    options: &Opts,
    model_explicit: bool,
) -> Result<()> {
    if !model_explicit {
        usage(Err(startup::UsageError::MetalModelRequired))?;
    }
    usage(release.validate(action, &options.reference))?;
    metal_release_cli::command(action, options, &release)
}

#[cfg(not(any(
    all(target_os = "macos", feature = "metal"),
    all(
        target_os = "linux",
        any(feature = "rocm", feature = "cuda")
    )
)))]
compile_error!(
    "inkspren requires the metal feature on macOS or the rocm/cuda feature on Linux"
);

#[cfg(test)]
mod auto_model_tests {
    use super::{auto_target_for_vram, GIB};
    use crate::assets::TargetKind;

    #[test]
    fn auto_target_selects_by_vram() {
        // Both Q4 and IQ3 enabled:
        // 24 GiB GPU (~22 GiB free) -> Q4
        assert_eq!(auto_target_for_vram(Some(22 * GIB), true, true), TargetKind::Q4);
        // 16 GiB GPU (~14.2 GiB free with desktop usage) -> IQ3
        assert_eq!(auto_target_for_vram(Some(14 * GIB), true, true), TargetKind::Iq3);
        // 12 GiB GPU (~11 GiB free) -> IQ2
        assert_eq!(auto_target_for_vram(Some(11 * GIB), true, true), TargetKind::Iq2);
        // Below 10 GiB or unknown VRAM -> falls back to IQ3 until IQ2 has parity
        assert_eq!(auto_target_for_vram(Some(8 * GIB), true, true), TargetKind::Iq3);
        assert_eq!(auto_target_for_vram(None, true, true), TargetKind::Iq3);
        // IQ3-only build never selects Q4 even with 24+ GiB free
        assert_eq!(auto_target_for_vram(Some(22 * GIB), false, true), TargetKind::Iq3);
        assert_eq!(auto_target_for_vram(Some(11 * GIB), false, true), TargetKind::Iq2);
        assert_eq!(auto_target_for_vram(None, false, true), TargetKind::Iq3);
        // Q4-only / Metal builds always default to Q4
        assert_eq!(auto_target_for_vram(Some(14 * GIB), true, false), TargetKind::Q4);
        assert_eq!(auto_target_for_vram(None, true, false), TargetKind::Q4);
    }
}
