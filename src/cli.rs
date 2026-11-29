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
#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    any(feature = "rocm", feature = "cuda")
))]
use crate::gpu;
#[path = "policy_cli.rs"]
pub(crate) mod policy_cli;
#[cfg(all(
    feature = "serve",
    any(feature = "rocm", feature = "cuda"),
    target_os = "linux",
    target_arch = "x86_64"
))]
use crate::serve;
#[path = "startup.rs"]
pub(crate) mod startup;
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
    #[cfg(all(target_os = "macos", feature = "metal"))]
    release: Option<metal_release_cli::Options>,
    #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
    pub(crate) port: u16,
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
    pub(crate) model: String, pub(crate) prompt: String, pub(crate) n: usize, pub(crate) ctx: Option<usize>, pub(crate) raw: bool, pub(crate) effort: String, pub(crate) reference: String, pub(crate) quiet: bool, pub(crate) stop: usize,
    pub(crate) system: String, pub(crate) temp: f32, pub(crate) top_p: f32, pub(crate) top_k: usize, pub(crate) seed: u64, pub(crate) hide_thinking: bool, pub(crate) n_set: bool,
}

fn supports_private_chat(command: &str) -> bool {
    cfg!(all(
        target_os = "linux",
        target_arch = "x86_64",
        any(feature = "rocm", feature = "cuda")
    )) && command == "chat"
}

/// The rules that need both the command and the layers, checked before anything is read.
///
/// Rules about flags a command does not accept look at what the command line itself set: a value
/// that arrived through the environment or the config file is simply unused by that command.
pub(crate) fn validate(command: &str, parsed: &startup::Parsed) -> std::result::Result<(), String> {
    let c = &parsed.startup;
    let given = |field: &str| parsed.given_on_cli(field);
    #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "rocm"))]
    if command == "serve" {
        for (field, flag) in [
            ("system", "--system"),
            ("raw", "--raw"),
            ("prompt", "--prompt"),
            ("file", "--file"),
            ("quiet", "--quiet"),
            ("hide_thinking", "--hide-thinking"),
            ("ref", "--ref"),
            ("stop", "--stop"),
        ] {
            if given(field) {
                return Err(format!("{flag} is not supported by serve"));
            }
        }
    }
    #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
    if command != "serve" {
        for field in [
            "port", "tool_prefix_file", "parking_ram_mib", "parking_sessions", "parking_device_after",
            "parking_disk", "parking_disk_mib", "parking_disk_after", "active_requests", "active_kv_mib",
            "active_device_kv_mib", "admitted_requests", "output_buffer_kib",
        ] {
            if given(field) {
                return Err(format!("--{} is only supported by serve", field.replace('_', "-")));
            }
        }
    }
    if c.ctx.is_some_and(|ctx| ctx < 64) {
        return Err("--ctx must be an integer of at least 64 tokens".into());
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
    #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
    {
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

/// Resolve the typed layers into [`Opts`] for one command, after [`validate`] accepted them.
pub(crate) fn startup_options(command: &str, parsed: &startup::Parsed) -> Result<Opts> {
    let c = &parsed.startup;
    let prompt = match c.file.as_ref().filter(|_| parsed.prompt_from_file()) {
        Some(path) => std::fs::read_to_string(path)
            .map_err(|error| format!("read prompt file {}: {error}", path.display()))?,
        None => c.prompt.clone(),
    };
    #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "rocm"))]
    let (kv4, kv_exact) = (c.kv4, c.kv_exact);
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64", feature = "rocm")))]
    let (kv4, kv_exact) = (None, false);
    let mut o = Opts {
        #[cfg(all(target_os = "macos", feature = "metal"))]
        release: metal_release_cli::supports(command)
            .then(|| metal_release_cli::Options::from_startup(c.temp.is_some())),
        #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
        port: c.port,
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
        tool_prefix_files: c.tool_prefix_file.clone(),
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
        guidance: guidance::Guidance::Off,
        #[cfg(all(
            target_os = "linux",
            target_arch = "x86_64",
            any(feature = "rocm", feature = "cuda")
        ))]
        gpu_profile: c.profile,
        patches: c.patch.clone(),
        no_patch: c.no_patch,
        drafter: c.drafter,
        registered_iq3: false,
        model: c.model.clone(),
        prompt,
        n: c.n.unwrap_or(2048),
        n_set: c.n.is_some(),
        ctx: c.ctx,
        raw: c.raw,
        effort: c.effort.clone(),
        reference: c.reference.clone(),
        quiet: c.quiet,
        stop: c.stop,
        system: c.system.clone(),
        temp: parsed.temperature(),
        top_p: c.top_p,
        top_k: c.top_k,
        seed: c.seed,
        hide_thinking: c.hide_thinking,
    };
    #[cfg(all(
        target_os = "linux",
        target_arch = "x86_64",
        any(feature = "rocm", feature = "cuda")
    ))]
    {
        o.guidance = guidance::select(c.loopcd, true, command).expect("validated");
    }
    if o.seed == 0 {
        o.seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos() as u64;
    }
    Ok(o)
}

/// Parse the command line the way the executable does: help prints and exits 0, an invalid
/// invocation reports and exits 2, anything else becomes the command's [`Opts`].
pub(crate) fn parse_args(argv: impl IntoIterator<Item = String>) -> Result<(String, Opts)> {
    let parsed = startup::parse(argv, None, startup::xdg_config_home()).and_then(|parsed| match parsed.command {
        startup::Command::Help => Err(startup::ParseError::Help),
        _ => Ok(parsed),
    });
    let parsed = match parsed {
        Ok(parsed) => parsed,
        Err(startup::ParseError::Help) => {
            println!("{}", startup::help_text());
            std::process::exit(0);
        }
        Err(startup::ParseError::Usage(report)) => {
            eprintln!("{report}");
            std::process::exit(2);
        }
        Err(startup::ParseError::Other(error)) => return Err(error.into()),
    };
    let command = parsed.command.as_str().to_string();
    if let Err(message) = validate(&command, &parsed) {
        eprintln!("{message}");
        std::process::exit(2);
    }
    let options = startup_options(&command, &parsed)?;
    Ok((command, options))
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
    #[cfg(all(target_os = "macos", feature = "metal"))]
    let resolve = options.release.is_none();
    #[cfg(not(all(target_os = "macos", feature = "metal")))]
    let resolve = true;
    if resolve {
        let choice = target_choice(&options.model, default);
        options.registered_iq3 = matches!(choice, crate::assets::TargetChoice::Registered(crate::assets::TargetKind::Iq3));
        options.model = crate::assets::resolve_target(choice)?
            .into_os_string().into_string().map_err(|_| "target GGUF path is not UTF-8")?;
    }
    Ok(())
}

pub(crate) fn main() -> Result<()> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "rocm"))]
    {
        let mut args = std::env::args().skip(1);
        if args.next().as_deref() == Some("multistream") {
            return gpu::run_multistream(args);
        }
    }
    let mut args = std::env::args_os().skip(1).peekable();
    match args.peek().and_then(|arg| arg.to_str()) {
        Some("policy") => {
            args.next();
            return policy_cli::run(args);
        }
        #[cfg(all(
            feature = "serve",
            feature = "rocm-iq3",
            target_os = "linux",
            target_arch = "x86_64"
        ))]
        Some("fork-exact") => {
            args.next();
            return gpu::local_fork::run(args);
        }
        _ => {}
    }
    let argv = args
        .map(|arg| arg.into_string())
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| "command-line arguments must be valid UTF-8".to_string())?;
    let (command, mut options) = parse_args(argv)?;
    resolve_startup(&command, &mut options)?;
    #[cfg(all(target_os = "macos", feature = "metal"))]
    if options.release.is_some() {
        metal_release_cli::command(&command, &options)?;
    } else {
        metal_cli::command(&command, &options)?;
    }
    #[cfg(all(
        target_os = "linux",
        target_arch = "x86_64",
        any(feature = "rocm", feature = "cuda")
    ))]
    gpu::command(&command, &options)?;
    Ok(())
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
