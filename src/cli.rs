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
    target_arch = "x86_64",
    any(feature = "rocm", feature = "cuda")
))]
use crate::gpu;
#[path = "policy_cli.rs"]
pub(crate) mod policy_cli;
#[cfg(any(
    all(target_os = "linux", target_arch = "x86_64", feature = "rocm"),
    all(target_os = "macos", feature = "metal")
))]
#[path = "multistream_args.rs"]
pub(crate) mod multistream_args;
#[cfg(all(
    feature = "serve",
    any(feature = "rocm", feature = "cuda"),
    target_os = "linux",
    target_arch = "x86_64"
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

#[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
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
    pub(crate) stop: usize,
    #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
    pub(crate) parking: serve::parking::Options,
    #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
    pub(crate) tool_prefix_files: Vec<std::path::PathBuf>,
    #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
    pub(crate) concurrency: ConcurrencyOptions,
    pub(crate) kv8: bool, pub(crate) kv_disk: bool,
    #[cfg(all(
        target_os = "linux",
        target_arch = "x86_64",
        any(feature = "rocm", feature = "cuda")
    ))]
    pub(crate) kv_v8_on_spill: bool,
    #[cfg(all(
        target_os = "linux",
        target_arch = "x86_64",
        any(feature = "rocm", feature = "cuda")
    ))]
    pub(crate) kv4: Option<gpu::Kv4Selection>,
    #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "rocm"))]
    pub(crate) kv_exact: bool,
    pub(crate) reuse_prefix_tokens: Option<usize>,
    pub(crate) local_slots: bool,
    #[cfg(all(
        target_os = "linux",
        target_arch = "x86_64",
        any(feature = "rocm", feature = "cuda")
    ))]
    pub(crate) guidance: guidance::Guidance,
    #[cfg(all(
        target_os = "linux",
        target_arch = "x86_64",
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
        target_arch = "x86_64",
        any(feature = "rocm", feature = "cuda")
    )) && command == "chat"
}

/// Settings that belong to particular commands: giving one to another command on the command
/// line is a usage error, while the same key from the environment or the config file is merely
/// unused there (a file is shared by every command).
const COMMAND_SETTINGS: &[(&str, &[&str])] = &[
    ("port", &["serve", "multistream"]),
    ("parking_ram_mib", &["serve"]),
    ("parking_sessions", &["serve"]),
    ("parking_device_after", &["serve"]),
    ("parking_disk", &["serve"]),
    ("parking_disk_mib", &["serve"]),
    ("parking_disk_after", &["serve"]),
    ("active_requests", &["serve"]),
    ("active_kv_mib", &["serve"]),
    ("active_device_kv_mib", &["serve"]),
    ("admitted_requests", &["serve"]),
    ("output_buffer_kib", &["serve"]),
    ("adapter", &["serve", "multistream"]),
    ("max_kv", &["serve", "multistream"]),
    ("max_ticks", &["serve", "multistream"]),
    ("silence_penalty", &["serve", "multistream"]),
    ("reference", &["check"]),
];

/// Generation-only settings that `serve` on Linux has no use for at all (the Messages API carries
/// them per request). On Metal the WebUI warns instead (see `startup::ignored`).
#[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "rocm"))]
const SERVE_GENERATION_SETTINGS: &[&str] = &["system", "raw", "prompt", "file", "quiet", "hide_thinking"];

/// The rules that need both the command and the layers, checked before anything is read.
pub(crate) fn validate(command: &str, parsed: &startup::Parsed) -> std::result::Result<(), String> {
    let c = &parsed.startup;
    let backend = startup::Backend::current();
    for (setting, commands) in COMMAND_SETTINGS.iter().filter(|(setting, _)| *setting != "tool_prefix_file") {
        if !commands.contains(&command) && parsed.origin(setting) == Some(startup::Origin::Cli) {
            return Err(format!(
                "--{} is only supported by {}",
                setting.replace('_', "-"),
                commands.join(" and ")
            ));
        }
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "rocm"))]
    if command == "serve" {
        for setting in SERVE_GENERATION_SETTINGS {
            if parsed.origin(setting) == Some(startup::Origin::Cli) {
                return Err(format!("--{setting} is not supported by serve", setting = setting.replace('_', "-")));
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
        return Err("--ctx must be an integer of at least 64 tokens".into());
    }
    if command != "serve" && parsed.origin("tool_prefix_file") == Some(startup::Origin::Cli) {
        return Err("--tool-prefix-file is only supported by serve".into());
    }
    let private_chat = supports_private_chat(command);
    if c.local_slots && !private_chat {
        return Err("--local-slots is only supported by native GPU chat".into());
    }
    if c.reuse_prefix_tokens.is_some() {
        if !private_chat {
            return Err("--reuse-prefix-tokens is only supported by native GPU chat".into());
        }
        if !c.reuse_prefix_tokens.is_some_and(|n| n.is_multiple_of(16)) {
            return Err("--reuse-prefix-tokens expects a positive multiple of 16".into());
        }
    }
    if c.local_slots && c.reuse_prefix_tokens.is_some() {
        return Err("--local-slots cannot be combined with --reuse-prefix-tokens".into());
    }
    if let Some(cap) = c.ctx {
        if c.reuse_prefix_tokens.is_some_and(|prefix| prefix >= cap) {
            return Err(format!(
                "--reuse-prefix-tokens must be less than the context cap ({cap})"
            ));
        }
    }
    if c.kv8 && c.kv_disk {
        return Err("--kv8 and --kv-disk are mutually exclusive".into());
    }
    #[cfg(all(
        target_os = "linux",
        target_arch = "x86_64",
        any(feature = "rocm", feature = "cuda")
    ))]
    {
        use gpu::Profile;
        if c.profile.is_some() && !Profile::selectable(command) {
            return Err("--profile requires a native GPU inference command".into());
        }
        if !matches!(command, "run" | "chat" | "serve") {
            if c.kv_v8_on_spill {
                return Err("--kv-v8-on-spill is only supported by run, chat, and serve".into());
            }
            #[cfg(feature = "rocm")]
            if c.kv_exact {
                return Err("--kv-exact is only supported by run, chat, and serve".into());
            }
        }
        #[cfg(feature = "rocm")]
        if c.kv_exact && (c.kv8 || c.kv4.is_some() || c.kv_v8_on_spill) {
            return Err("--kv-exact cannot be combined with lossy cache options".into());
        }
        if let Err(error) = guidance::select(c.loopcd, true, command) {
            return Err(error.into());
        }
    }
    if c.drafter.explicit() && !matches!(command, "run" | "chat" | "serve") {
        return Err("native drafters are available for run, chat, and serve".into());
    }
    #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
    if command == "serve" {
        if c.active_requests > c.admitted_requests {
            return Err("--active-requests cannot exceed --admitted-requests".into());
        }
        for (flag, value, maximum) in [
            ("--active-requests", c.active_requests, 64),
            ("--active-kv-mib", c.active_kv_mib, 1_048_576),
            ("--admitted-requests", c.admitted_requests, 256),
            ("--output-buffer-kib", c.output_buffer_kib, 1024),
        ] {
            if !(1..=maximum).contains(&value) {
                return Err(format!("{flag} expects a value from 1 to {maximum}"));
            }
        }
        if c.active_device_kv_mib.is_some_and(|mib| !(1..=1_048_576).contains(&mib)) {
            return Err("--active-device-kv-mib expects a nonzero capacity in MiB".into());
        }
    }
    Ok(())
}

/// The text of an explicitly set setting, for the few rules that depend on the value.
fn explicit_value(parsed: &startup::Parsed, setting: &str) -> Option<String> {
    parsed.startup_field_value(setting)
}

/// The warnings for explicitly set settings this backend has no use for, one line each.
pub(crate) fn ignored_warnings(command: &str, parsed: &startup::Parsed) -> Vec<String> {
    ignored_warnings_on(startup::Backend::current(), command, parsed)
}

/// [`ignored_warnings`] for an explicit backend, so the policy can be checked on any machine.
pub(crate) fn ignored_warnings_on(backend: startup::Backend, command: &str, parsed: &startup::Parsed) -> Vec<String> {
    let mut warnings: Vec<String> = startup::SETTING_FIELDS
        .iter()
        .filter_map(|setting| {
            let origin = parsed.origin(setting)?;
            let fallback = startup::ignored(setting, backend, command)?;
            Some(ignored_warning(setting, origin, backend, fallback))
        })
        .collect();
    if backend == startup::Backend::Metal && command == "serve" {
        if let Some(origin) = parsed.origin("tool_prefix_file") {
            warnings.push(ignored_warning(
                "tool_prefix_file",
                origin,
                backend,
                "the loopback Multi-Stream WebUI has no Messages request scheduler or checkpoint parking",
            ));
        }
    }
    warnings
}

/// One line per ignored setting: the option as it was given, its origin, the backend and the
/// fallback that applies. Subcommand handlers use the same shape for anything only they know.
pub(crate) fn warn_ignored_setting(setting: &str, origin: startup::Origin, backend: startup::Backend, fallback: &str) {
    eprintln!("{}", ignored_warning(setting, origin, backend, fallback));
}

fn ignored_warning(setting: &str, origin: startup::Origin, backend: startup::Backend, fallback: &str) -> String {
    let option = match origin {
        startup::Origin::Cli => format!("--{}", setting.replace('_', "-")),
        startup::Origin::Env => format!("INKSPREN__{}", setting.to_uppercase()),
        startup::Origin::File => setting.to_string(),
    };
    format!("[inkspren] {option} ({}) is ignored on {backend}; {fallback}", origin.describe())
}

/// Resolve the typed layers into [`Opts`] for one command, after [`validate`] accepted them.
pub(crate) fn startup_options(command: &str, parsed: &startup::Parsed) -> Result<Opts> {
    let c = &parsed.startup;
    let prompt = match c.file.as_ref().filter(|_| parsed.prompt_from_file()) {
        Some(path) => std::fs::read_to_string(path)
            .map_err(|error| format!("read prompt file {}: {error}", path.display()))?,
        None => c.prompt.clone(),
    };
    let webui = matches!(command, "serve" | "multistream");
    #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "rocm"))]
    let (kv4, kv_exact) = (c.kv4.map(|kv4| match kv4 { startup::Kv4::Full => gpu::Kv4Selection::Full, startup::Kv4::Sparse => gpu::Kv4Selection::Sparse }), c.kv_exact);
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64", feature = "rocm")))]
    let (kv4, kv_exact) = (None, false);
    let mut o = Opts {
        port: c.port.unwrap_or(if backend_is_metal() || command == "multistream" { 8765 } else { 8899 }),
        port_configured: c.port.is_some(),
        stop: 1,
        #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
        parking: serve::parking::Options {
            ram_mib: c.parking_ram_mib,
            sessions: c.parking_sessions,
            device_after_s: c.parking_device_after,
            disk_dir: c.parking_disk.clone(),
            disk_mib: c.parking_disk_mib,
            disk_after_s: c.parking_disk_after,
        },
        #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
        tool_prefix_files: parsed.tool_prefix_file.clone(),
        #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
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
            target_arch = "x86_64",
            any(feature = "rocm", feature = "cuda")
        ))]
        kv_v8_on_spill: c.kv_v8_on_spill,
        #[cfg(all(
            target_os = "linux",
            target_arch = "x86_64",
            any(feature = "rocm", feature = "cuda")
        ))]
        kv4,
        #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "rocm"))]
        kv_exact,
        reuse_prefix_tokens: c.reuse_prefix_tokens,
        local_slots: c.local_slots,
        #[cfg(all(
            target_os = "linux",
            target_arch = "x86_64",
            any(feature = "rocm", feature = "cuda")
        ))]
        guidance: guidance::select(c.loopcd, true, command).expect("validated"),
        #[cfg(all(
            target_os = "linux",
            target_arch = "x86_64",
            any(feature = "rocm", feature = "cuda")
        ))]
        gpu_profile: c.profile.map(|profile| match profile { startup::Profile::Fast => gpu::Profile::Fast, startup::Profile::Reference => gpu::Profile::Reference }),
        patches: parsed.patch.clone(),
        no_patch: parsed.no_patch,
        drafter: c.drafter,
        registered_iq3: false,
        model: c.model.clone(),
        prompt,
        n: c.max_tokens.unwrap_or(2048),
        n_set: c.max_tokens.is_some(),
        ctx: c.ctx,
        raw: c.raw,
        effort: c.effort.clone(),
        reference: c.reference.clone(),
        quiet: c.quiet,
        system: c.system.clone(),
        temp: parsed.temperature(if webui && backend_is_metal() { 0.4 } else { 1.0 }),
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
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos() as u64;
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
fn usage(result: std::result::Result<(), String>) -> Result<()> {
    match result {
        Ok(()) => Ok(()),
        Err(message) => {
            eprintln!("{message}");
            std::process::exit(2);
        }
    }
}

/// Parse the command line the way the executable does: help prints and exits 0, an invalid
/// invocation reports and exits 2, anything else becomes the command's [`Opts`].
pub(crate) fn parse_args(argv: impl IntoIterator<Item = String>) -> Result<(String, Opts)> {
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
    if let Err(message) = validate(command, &parsed) {
        eprintln!("{message}");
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
        if !cfg!(all(target_os = "linux", target_arch = "x86_64", feature = "rocm-iq3")) {
            return Err("a native drafter requires an x86_64 Linux ROCm IQ3 build; use --drafter off".into());
        }
        if !matches!(command, "run" | "chat" | "serve") {
            return Err("native drafters are available for run, chat, and serve".into());
        }
    }
    if options.kv8 && options.kv_disk {
        return Err("--kv8 and --kv-disk are mutually exclusive".into());
    }
    let default = if matches!(command, "run" | "chat" | "serve")
        && cfg!(all(target_os = "linux", target_arch = "x86_64", feature = "rocm-iq3")) {
        crate::assets::TargetKind::Iq3
    } else {
        crate::assets::TargetKind::Q4
    };
    let choice = target_choice(&options.model, default);
    options.registered_iq3 = matches!(choice, crate::assets::TargetChoice::Registered(crate::assets::TargetKind::Iq3));
    options.model = crate::assets::resolve_target(choice)?
        .into_os_string().into_string().map_err(|_| "target GGUF path is not UTF-8")?;
    Ok(())
}

pub(crate) fn main() -> Result<()> {
    let argv = std::env::args_os()
        .skip(1)
        .map(|arg| arg.into_string())
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| "command-line arguments must be valid UTF-8".to_string())?;
    let parsed = parse_layers(argv)?;
    let command = parsed.command.as_str().to_string();
    let mut options = startup_options(&command, &parsed)?;
    for warning in ignored_warnings(&command, &parsed) {
        eprintln!("{warning}");
    }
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
    #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "rocm"))]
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
        #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "rocm"))]
        startup::Command::Multistream(args) => return gpu::run_multistream(args, &options),
        #[cfg(all(
            feature = "serve",
            feature = "rocm-iq3",
            target_os = "linux",
            target_arch = "x86_64"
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
            usage(debug.action.validate(&options.reference).map_err(str::to_string))?;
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
        target_arch = "x86_64",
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
    }
}

/// Warnings for explicitly set settings the cartridge action does not use.
fn cartridge_warnings(args: &crate::cartridge_cli::CartridgeArgs, parsed: &startup::Parsed) -> Vec<String> {
    startup::SETTING_FIELDS
        .iter()
        .filter_map(|setting| {
            let origin = parsed.origin(setting)?;
            if args.uses_setting(setting) {
                return None;
            }
            Some(warn_cartridge_setting(setting, origin, args.name()))
        })
        .collect()
}

fn warn_cartridge_setting(setting: &str, origin: startup::Origin, action: &str) -> String {
    let option = match origin {
        startup::Origin::Cli => format!("--{}", setting.replace('_', "-")),
        startup::Origin::Env => format!("INKSPREN__{}", setting.to_uppercase()),
        startup::Origin::File => setting.to_string(),
    };
    format!("[inkspren] {option} ({}) is ignored by cartridge {action}; that action does not use it", origin.describe())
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
        usage(Err("--model PATH is required by Metal serve and the release modes".to_string()))?;
    }
    usage(release.validate(action, &options.reference).map_err(str::to_string))?;
    metal_release_cli::command(action, options, &release)
}

#[cfg(not(any(
    all(target_os = "macos", feature = "metal"),
    all(
        target_os = "linux",
        target_arch = "x86_64",
        any(feature = "rocm", feature = "cuda")
    )
)))]
compile_error!(
    "inkspren requires the metal feature on macOS or the rocm/cuda feature on x86_64 Linux"
);
