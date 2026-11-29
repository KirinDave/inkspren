#[path = "cli_runtime.rs"]
pub(crate) mod cli_runtime;
#[cfg(any(test, target_os = "linux"))]
#[path = "context.rs"]
pub(crate) mod context;
#[cfg(all(target_os = "macos", feature = "metal"))]
use inkling::{engine, metal, session};
use inkling::{guidance, tokenizer};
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

use std::error::Error;
pub(crate) use tokenizer::Tokenizer;

pub(crate) type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum DrafterChoice {
    #[default]
    Auto,
    DSpark,
    DFlash2,
    Off,
}

impl DrafterChoice {
    pub(crate) fn explicit(self) -> bool {
        matches!(self, Self::DSpark | Self::DFlash2)
    }
}

impl std::str::FromStr for DrafterChoice {
    type Err = &'static str;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        match value {
            "auto" => Ok(Self::Auto),
            "dspark" => Ok(Self::DSpark),
            "dflash2" => Ok(Self::DFlash2),
            "off" => Ok(Self::Off),
            _ => Err("--drafter must be auto, dspark, dflash2, or off"),
        }
    }
}

pub(crate) const USAGE: &str = "inkling - a native inference engine for Thinking Machines Inkling 2 Mini

usage: inkling <command> [options]

commands:
  chat              interactive multi-turn chat (KV cache reused across turns)
  run -p TEXT       one prompt, streamed
  serve             opt-in loopback service (Messages on Linux; Multi-Stream on Metal)
  bench             greedy prefill + decode benchmark
  check --ref P     compare logits against a llama.cpp reference dump (tools/ref_logits)
  policy            typed policy JSONL (see inkling policy --help)

options:
  -m, --model MODEL  named quant or local GGUF (default: auto)
      --drafter MODE  auto (default), dspark, dflash2, or off
  -p, --prompt TEXT prompt text (run/bench)      -f FILE  read the prompt from a file
  -n N              max new tokens (default 2048, bench 128)
  -c, --ctx N       logical context cap (default: no configured cap)
  --effort E        reasoning effort: none|minimal|low|medium|high|xhigh|<0..0.99> (default high)
  --system TEXT     system prompt
  --temp T          temperature (default 0.7; 0 = greedy)
  --top-p P, --top-k K, --seed S
  --greedy          same as --temp 0
  --hide-thinking   do not print the reasoning stream
  --kv-disk         (Metal) keep only half of the (exact) K/V cache in memory while generating; the older half lives in a
                    temporary file and is read back for every token (slower generation)
  --port PORT       serve on 127.0.0.1 (default 8899; 0 selects a free port)
  --patch SPEC      attach a runtime model implant/patch (repeatable: loop-escape, loopcd,
                    policy:<path>, imsa:<path>, persona:<p0>,<p1>, manifest:<path.json>, off)
  --no-patch        disable default runtime implants (e.g. loop-escape)
  --raw             do not apply the chat template; print special tokens";

#[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
pub(crate) struct ConcurrencyOptions {
    pub(crate) active_requests: usize,
    pub(crate) active_kv_mib: usize,
    pub(crate) active_device_kv_mib: Option<usize>,
    pub(crate) admitted_requests: usize,
    pub(crate) output_buffer_kib: usize,
}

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

fn print_usage(command: &str) {
    println!("{USAGE}");
    #[cfg(all(
        feature = "serve",
        feature = "rocm-iq3",
        target_os = "linux",
        target_arch = "x86_64"
    ))]
    println!("  fork-exact       local shared-FP16 fork (see inkling fork-exact --help)");
    #[cfg(all(target_os = "macos", feature = "metal"))]
    metal_release_cli::print_usage(command);
    #[cfg(all(target_os = "macos", feature = "metal"))]
    println!("  --kv8             (Metal) 8-bit K/V cache: half the cache memory, NOT exact (the default fp16 cache is)");
    #[cfg(all(
        target_os = "linux",
        target_arch = "x86_64",
        any(feature = "rocm", feature = "cuda")
    ))]
    {
        println!("  --loopcd hidden|off  ROCm/CUDA run/chat/serve guidance (default: hidden, alpha=0.30)\n  --kv-v8-on-spill     ROCm/CUDA run/chat/serve: allow lossy V8 on old GPU pages before spill");
        println!("  --kv8                ROCm/CUDA run/chat/serve: store both K and V as lossy 8-bit vectors from the first token");
        if gpu::Profile::selectable(command) || matches!(command, "help" | "--help" | "-h") {
            println!("  --profile fast|reference  ROCm/CUDA inference profile (default: fast)");
        }
    }
    #[cfg(all(
        target_os = "linux",
        target_arch = "x86_64",
        any(feature = "rocm", feature = "cuda")
    ))]
    if matches!(command, "run" | "help" | "--help" | "-h") {
        println!("  --kv4 full|sparse    ROCm/CUDA run: lossy Full-attention K/V, FP16 sliding window");
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "rocm"))]
    if matches!(command, "run" | "chat" | "serve" | "help" | "--help" | "-h") {
        println!("  --kv-exact           ROCm: keep FP16 KV at all context lengths (may page to RAM/file)");
    }
    #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
    if command == "serve" {
        println!("  --parking-ram-mib N    total host checkpoint budget (default 512; 0 disables)
  --parking-sessions N   retained checkpoint count (default 8, max 64)
  --tool-prefix-file FILE  authorize one file snapshot for idle tool-prefix preparation (repeatable)
  --parking-device-after S release idle device KV after S seconds (default 60; 0 disables)
  --parking-disk DIR     opt in to anonymous temporary checkpoints in DIR
  --parking-disk-mib N   total temporary checkpoint budget (default 2048)
  --parking-disk-after S demote after S seconds idle, or under RAM pressure (default 900)
  --active-requests N    maximum live requests (default 3; 1 selects serial)
  --active-kv-mib N      charged KV/state budget for overlapping requests (default 2048)
  --active-device-kv-mib N cap aggregate live device KV/state (default: device headroom)
  --admitted-requests N total active and waiting HTTP requests in concurrent mode (default 8)
  --output-buffer-kib N per-response queued text bytes in concurrent mode (default 64)");
    }
    if supports_private_chat(command) {
        println!("  --local-slots            up to four private RAM-backed chats with independent sampling");
        println!("  --reuse-prefix-tokens N  keep N tokens' state across /reuse (positive multiple of 16, less than context length)");
    }
}

fn parse_value<T: std::str::FromStr>(option: &str, value: &str) -> T {
    value.parse().unwrap_or_else(|_| {
        eprintln!("invalid value for {option}: {value}");
        std::process::exit(2);
    })
}

pub(crate) fn parse_args(mut args: impl Iterator<Item = String>) -> (String, Opts) {
    let cmd = args.next().unwrap_or_else(|| "help".into());
    let mut guidance = None;
    let mut o = Opts {
        #[cfg(all(target_os = "macos", feature = "metal"))]
        release: metal_release_cli::supports(&cmd).then(metal_release_cli::Options::default),
        #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
        port: 8899,
        #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
        parking: Default::default(),
        #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
        tool_prefix_files: Vec::new(),
        #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
        concurrency: ConcurrencyOptions { active_requests: 3, active_kv_mib: 2048, active_device_kv_mib: None, admitted_requests: 8, output_buffer_kib: 64 },
        reuse_prefix_tokens: None,
        local_slots: false,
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
        gpu_profile: None,
        #[cfg(all(
            target_os = "linux",
            target_arch = "x86_64",
            any(feature = "rocm", feature = "cuda")
        ))]
        kv_v8_on_spill: false,
        #[cfg(all(
            target_os = "linux",
            target_arch = "x86_64",
            any(feature = "rocm", feature = "cuda")
        ))]
        kv4: None,
        #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "rocm"))]
        kv_exact: false,
        kv8: false, kv_disk: false, patches: Vec::new(), no_patch: false, drafter: DrafterChoice::Auto, registered_iq3: false, model: "auto".into(), prompt: "Write a haiku about the ocean.".into(), n: 2048, ctx: None,
                       raw: false, effort: "high".into(), reference: String::new(), quiet: false, stop: 1, system: String::new(),
                       temp: 0.7, top_p: 0.95, top_k: 64, seed: 0, hide_thinking: false, n_set: false };
    while let Some(a) = args.next() {
        if cfg!(target_os = "linux") && cmd == "serve" && matches!(a.as_str(), "--system" | "--raw" | "-p" | "--prompt" | "-f" | "--file" | "-q" | "--hide-thinking" | "--ref" | "--stop") {
            eprintln!("{a} is not supported by serve");
            std::process::exit(2);
        }
        let mut v = || args.next().unwrap_or_else(|| { eprintln!("missing value for {a}"); std::process::exit(2) });
        match a.as_str() {
            "-m" | "--model" => o.model = v(),
            "-p" | "--prompt" => o.prompt = v(),
            "-f" | "--file" => o.prompt = std::fs::read_to_string(v()).expect("read prompt file"),
            "-n" => { o.n = parse_value(&a, &v()); o.n_set = true; }
            "-c" | "--ctx" => {
                o.ctx = Some(v().parse::<usize>().ok().filter(|&n| n >= 64).unwrap_or_else(|| {
                    eprintln!("--ctx must be an integer of at least 64 tokens");
                    std::process::exit(2);
                }));
            }
            #[cfg(all(
                target_os = "linux",
                target_arch = "x86_64",
                any(feature = "rocm", feature = "cuda")
            ))]
            "--profile" => {
                if !gpu::Profile::selectable(&cmd) {
                    eprintln!("--profile requires a native GPU inference command");
                    std::process::exit(2);
                }
                if o.gpu_profile.is_some() {
                    eprintln!("--profile may only be specified once");
                    std::process::exit(2);
                }
                o.gpu_profile = Some(v().parse().unwrap_or_else(|error| {
                    eprintln!("{error}");
                    std::process::exit(2);
                }));
            }
            "--loopcd" => {
                if guidance.is_some() {
                    eprintln!("--loopcd may only be specified once");
                    std::process::exit(2);
                }
                guidance = Some(v().parse().unwrap_or_else(|error| {
                    eprintln!("{error}");
                    std::process::exit(2);
                }));
            }
            "--patch" => o.patches.push(v()),
            "--no-patch" => o.no_patch = true,
            "--drafter" => o.drafter = v().parse().unwrap_or_else(|error| {
                eprintln!("{error}");
                std::process::exit(2);
            }),
            "--raw" => o.raw = true,
            #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
            "--port" if cmd == "serve" => o.port = v().parse().unwrap_or_else(|_| { eprintln!("--port expects an integer from 0 to 65535"); std::process::exit(2) }),
            #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
            "--tool-prefix-file" if cmd == "serve" => o.tool_prefix_files.push(v().into()),
            #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
            "--parking-ram-mib" | "--parking-sessions" | "--parking-device-after" | "--parking-disk" | "--parking-disk-mib" | "--parking-disk-after" if cmd == "serve" => {
                let value = v();
                let number = || value.parse::<u64>().unwrap_or_else(|_| {
                    eprintln!("{a} expects a nonnegative integer");
                    std::process::exit(2);
                });
                match a.as_str() {
                    "--parking-ram-mib" => o.parking.ram_mib = number(),
                    "--parking-sessions" => o.parking.sessions = number().try_into().unwrap(),
                    "--parking-device-after" => o.parking.device_after_s = number(),
                    "--parking-disk" => o.parking.disk_dir = Some(value.into()),
                    "--parking-disk-mib" => o.parking.disk_mib = number(),
                    "--parking-disk-after" => o.parking.disk_after_s = number(),
                    _ => unreachable!(),
                }
            }
            #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
            "--active-device-kv-mib" if cmd == "serve" => {
                o.concurrency.active_device_kv_mib = Some(v().parse().ok().filter(|n| (1..=1_048_576).contains(n)).unwrap_or_else(|| {
                    eprintln!("{a} expects a nonzero capacity in MiB");
                    std::process::exit(2);
                }));
            }
            #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
            "--active-requests" | "--active-kv-mib" | "--admitted-requests" | "--output-buffer-kib" if cmd == "serve" => {
                let (target, maximum) = match a.as_str() {
                    "--active-requests" => (&mut o.concurrency.active_requests, 64),
                    "--active-kv-mib" => (&mut o.concurrency.active_kv_mib, 1_048_576),
                    "--admitted-requests" => (&mut o.concurrency.admitted_requests, 256),
                    "--output-buffer-kib" => (&mut o.concurrency.output_buffer_kib, 1024),
                    _ => unreachable!(),
                };
                *target = v().parse().ok().filter(|n| (1..=maximum).contains(n)).unwrap_or_else(|| {
                    eprintln!("{a} expects a value from 1 to {maximum}");
                    std::process::exit(2);
                });
            }
            "--local-slots" => {
                if !supports_private_chat(&cmd) {
                    eprintln!("--local-slots is only supported by native GPU chat");
                    std::process::exit(2);
                }
                o.local_slots = true;
            }
            "--reuse-prefix-tokens" => {
                if !supports_private_chat(&cmd) {
                    eprintln!("--reuse-prefix-tokens is only supported by native GPU chat");
                    std::process::exit(2);
                }
                let tokens = v()
                    .parse::<usize>()
                    .ok()
                    .filter(|&n| n > 0 && n.is_multiple_of(16));
                o.reuse_prefix_tokens = Some(tokens.unwrap_or_else(|| {
                    eprintln!("--reuse-prefix-tokens expects a positive multiple of 16");
                    std::process::exit(2);
                }));
            }
            #[cfg(all(
                target_os = "linux",
                target_arch = "x86_64",
                any(feature = "rocm", feature = "cuda")
            ))]
            "--kv-v8-on-spill" if matches!(cmd.as_str(), "run" | "chat" | "serve") => {
                o.kv_v8_on_spill = true;
            }
            #[cfg(all(
                target_os = "linux",
                target_arch = "x86_64",
                any(feature = "rocm", feature = "cuda")
            ))]
            "--kv4" => {
                if o.kv4.is_some() {
                    eprintln!("--kv4 may be specified only once");
                    std::process::exit(2);
                }
                o.kv4 = Some(v().parse().unwrap_or_else(|error| {
                    eprintln!("{error}");
                    std::process::exit(2);
                }));
            }
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "rocm"))]
            "--kv-exact" if matches!(cmd.as_str(), "run" | "chat" | "serve") => o.kv_exact = true,
            "--kv8" => o.kv8 = true,
            "--kv-disk" => o.kv_disk = true,
            "--effort" => o.effort = v(),
            "--system" => o.system = v(),
            "--temp" => {
                o.temp = parse_value(&a, &v());
                #[cfg(all(target_os = "macos", feature = "metal"))]
                if let Some(release) = &mut o.release { release.temp_set = true; }
            }
            "--top-p" => o.top_p = parse_value(&a, &v()),
            "--top-k" => o.top_k = parse_value(&a, &v()),
            "--seed" => o.seed = parse_value(&a, &v()),
            "--greedy" => {
                o.temp = 0.0;
                #[cfg(all(target_os = "macos", feature = "metal"))]
                if let Some(release) = &mut o.release { release.temp_set = true; }
            }
            "--hide-thinking" => o.hide_thinking = true,
            "--ref" => o.reference = v(),
            "-q" => o.quiet = true,
            "--stop" => o.stop = parse_value(&a, &v()),
            "-h" | "--help" => {
                print_usage(&cmd);
                std::process::exit(0);
            }
            _ => {
                #[cfg(all(target_os = "macos", feature = "metal"))]
                if let Some(release) = &mut o.release {
                    match release.parse(&a, &mut v) {
                        Ok(true) => continue,
                        Ok(false) => {},
                        Err(error) => {
                            eprintln!("invalid {a}: {error}");
                            std::process::exit(2);
                        }
                    }
                }
                eprintln!("unknown option {a}\n\n{USAGE}");
                std::process::exit(2);
            }
        }
    }
    #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
    if o.concurrency.active_requests > o.concurrency.admitted_requests {
        eprintln!("--active-requests cannot exceed --admitted-requests");
        std::process::exit(2);
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "rocm"))]
    if o.kv_exact && (o.kv8 || o.kv4.is_some() || o.kv_v8_on_spill) {
        eprintln!("--kv-exact cannot be combined with lossy cache options");
        std::process::exit(2);
    }
    if o.local_slots && o.reuse_prefix_tokens.is_some() {
        eprintln!("--local-slots cannot be combined with --reuse-prefix-tokens");
        std::process::exit(2);
    }
    if let (Some(prefix), Some(cap)) = (o.reuse_prefix_tokens, o.ctx) {
        if prefix >= cap {
            eprintln!("--reuse-prefix-tokens must be less than the context cap ({cap})");
            std::process::exit(2);
        }
    }
    let _selected = guidance::select(
        guidance,
        cfg!(all(
            target_os = "linux",
            target_arch = "x86_64",
            any(feature = "rocm", feature = "cuda")
        )),
        &cmd,
    ).unwrap_or_else(|error| {
        eprintln!("{error}");
        std::process::exit(2);
    });
    #[cfg(all(
        target_os = "linux",
        target_arch = "x86_64",
        any(feature = "rocm", feature = "cuda")
    ))]
    { o.guidance = _selected; }
    if o.seed == 0 { o.seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64; }
    (cmd, o)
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
        return Err(format!("unknown command {command:?}; use inkling help").into());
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
    let mut args = std::env::args_os().skip(1);
    match args.next().as_deref().and_then(std::ffi::OsStr::to_str) {
        Some("policy") => return policy_cli::run(args),
        #[cfg(all(
            feature = "serve",
            feature = "rocm-iq3",
            target_os = "linux",
            target_arch = "x86_64"
        ))]
        Some("fork-exact") => return gpu::local_fork::run(args),
        _ => {}
    }
    let (command, mut options) = parse_args(std::env::args().skip(1));
    if matches!(command.as_str(), "help" | "--help" | "-h") {
        print_usage(&command);
        return Ok(());
    }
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
    "inkling requires the metal feature on macOS or the rocm/cuda feature on x86_64 Linux"
);

#[cfg(test)]
mod drafter_options_tests {
    use super::*;
    use crate::assets::{TargetChoice, TargetKind};

    #[test]
    fn options_keep_existing_sampling_seed_and_unmapped_local_model() {
        let args = ["chat", "--drafter", "dflash2", "--temp", "0.6", "--seed", "41", "--model", "./q4"];
        let (command, mut opts) = parse_args(args.into_iter().map(String::from));
        assert_eq!(command, "chat");
        assert_eq!(opts.temp, 0.6);
        assert_eq!(opts.seed, 41);
        assert_eq!(opts.drafter, DrafterChoice::DFlash2);
        assert!(resolve_startup(&command, &mut opts).is_err());
        assert!(matches!(target_choice("./q4", TargetKind::Iq3), TargetChoice::Local(path) if path == std::path::PathBuf::from("./q4")));
        assert!(matches!(target_choice("UD-IQ2_XXS", TargetKind::Iq3), TargetChoice::Registered(TargetKind::Iq2)));
        assert!("unknown".parse::<DrafterChoice>().is_err());
    }
}
