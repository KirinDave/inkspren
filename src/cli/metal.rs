//! Typed Metal-only actions and options. The startup schema is testable without a Metal device.
#![cfg_attr(not(target_os = "macos"), allow(dead_code))]

use facet::Facet;
use figue as args;
use std::path::PathBuf;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Facet)]
pub(crate) struct DebugArgs {
    #[facet(args::subcommand)]
    pub(crate) action: DebugAction,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Facet)]
#[repr(u8)]
pub(crate) enum DebugAction {
    /// Inspect intermediate model state.
    State,
    /// Measure weight bandwidth.
    Bw,
    /// Sweep matvec kernels.
    Kbench,
    /// Sweep tensor GEMM kernels.
    Kgemm,
    /// Compare scalar, SIMD and tensor kernel modes.
    Kmode,
    /// Benchmark expert projections.
    Kmoe,
    /// Benchmark expert projections on real prefill routing.
    Kmoepf,
    /// Measure memory and math peaks.
    Kpeak,
    /// Benchmark simdgroup kernels.
    Ksg,
    /// Dump KV cache planes.
    Kvdump,
    /// Probe KV pruning against the dense reference.
    Kvprune,
    /// Screen KV quantization.
    Kvscreen,
    /// Test lazy tensor loading.
    Lazytest,
    /// Profile decode.
    Prof,
    /// Profile prefill.
    ProfPf,
    /// Probe projection clipping.
    Qclip,
    /// Dump expert routes.
    Routes,
    /// Measure vocabulary projection cost.
    Vcost,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ReleaseAction {
    Serve,
    Multistream,
    PersonaServe,
    PersonaCheck,
    Batch,
    BenchBatch,
    CheckBatch,
    ProfBatch,
    Kbatch,
    BenchOffload,
    BenchMoeOpt,
    Bench256k,
    Needle10m,
    KvProbe,
    KvShareProbe,
}

/// Arguments shared by the Metal batch-generation and profiling variants.
#[derive(Debug, Facet)]
pub(crate) struct BatchArgs {
    /// Batch width or comma-separated sweep; defaults to 64. Single-width modes use the first value.
    #[facet(args::named, default = "64")]
    pub(crate) batch: String,
    /// Optional GPU working-memory cap in GiB.
    #[facet(args::named, default)]
    pub(crate) max_mem_gib: Option<f64>,
}

#[derive(Debug, Facet)]
pub(crate) struct BatchRunArgs {
    #[facet(flatten)]
    pub(crate) batch: BatchArgs,
    /// Read one prompt per line from this file.
    #[facet(args::named, default)]
    pub(crate) prompts: Option<PathBuf>,
}

#[derive(Debug, Facet)]
pub(crate) struct BatchModeArgs {
    #[facet(flatten)]
    pub(crate) batch: BatchArgs,
    /// Use shared-prefix attention (the default).
    #[facet(args::named, default)]
    pub(crate) shared: bool,
    /// Use independent prompt streams.
    #[facet(args::named, default)]
    pub(crate) independent: bool,
}

#[derive(Debug, Facet)]
pub(crate) struct OffloadArgs {
    /// Expert-placement policy for the SSD comparison.
    #[facet(args::named, default = "sweep")]
    pub(crate) offload_policy: String,
    /// Optional GPU working-memory cap in GiB.
    #[facet(args::named, default)]
    pub(crate) max_mem_gib: Option<f64>,
}

#[derive(Debug, Facet)]
pub(crate) struct SparseBenchArgs {
    #[facet(flatten)]
    pub(crate) batch: BatchArgs,
    /// Bits per key for the long-context WHT page pool (3 or 4).
    #[facet(args::named, default = 4)]
    pub(crate) kv_bits: u32,
    /// Number of far pages selected per KV head; not the sampler's top-k.
    #[facet(args::named, default = 64)]
    pub(crate) topk_pages: usize,
}

#[derive(Debug, Facet)]
pub(crate) struct ProbeArgs {
    /// Diagnostic subset; defaults to all.
    #[facet(args::named, default = "all")]
    pub(crate) subtest: String,
}

#[derive(Debug, Facet)]
pub(crate) struct NeedleArgs {
    /// UTF-8 corpus used to build the repeated haystack.
    #[facet(args::named)]
    pub(crate) input: PathBuf,
    #[facet(flatten)]
    pub(crate) probe: ProbeArgs,
    /// Number of far pages selected per KV head; not the sampler's top-k.
    #[facet(args::named, default = 64)]
    pub(crate) topk_pages: usize,
}

#[derive(Debug, Facet)]
pub(crate) struct PersonaArgs {
    /// Path to the Eris persona adapter.
    #[facet(args::named)]
    pub(crate) eris: String,
    /// Path to the Ziz persona adapter.
    #[facet(args::named)]
    pub(crate) ziz: String,
}

#[derive(Debug, Facet)]
pub(crate) struct PersonaServeArgs {
    #[facet(flatten)]
    pub(crate) persona: PersonaArgs,
    /// Directory with the persona WebUI assets.
    #[facet(args::named)]
    pub(crate) webui_dir: String,
    /// Directory with persona context files.
    #[facet(args::named)]
    pub(crate) contexts: String,
}

impl BatchArgs {
    pub(crate) fn apply(self, options: &mut ReleaseOptions) -> Result<(), String> {
        options.batch = self
            .batch
            .split(',')
            .map(|word| {
                word.trim()
                    .parse::<std::num::NonZeroUsize>()
                    .map(|size| size.get())
                    .map_err(|_| {
                        format!("invalid --batch size {word:?}; expected a positive integer")
                    })
            })
            .collect::<Result<_, _>>()?;
        options.max_mem_gib = self.max_mem_gib;
        Ok(())
    }
}

impl BatchRunArgs {
    pub(crate) fn apply(self, options: &mut ReleaseOptions) -> Result<(), String> {
        self.batch.apply(options)?;
        options.prompts = self.prompts;
        Ok(())
    }
}

impl BatchModeArgs {
    pub(crate) fn apply(self, options: &mut ReleaseOptions) -> Result<(), String> {
        self.batch.apply(options)?;
        options.shared = self.shared;
        options.independent = self.independent;
        Ok(())
    }
}

impl OffloadArgs {
    pub(crate) fn apply(self, options: &mut ReleaseOptions) {
        options.offload_policy = self.offload_policy;
        options.max_mem_gib = self.max_mem_gib;
    }
}

impl SparseBenchArgs {
    pub(crate) fn apply(self, options: &mut ReleaseOptions) -> Result<(), String> {
        self.batch.apply(options)?;
        options.kv_bits = self.kv_bits;
        options.topk_pages = self.topk_pages;
        Ok(())
    }
}

impl ProbeArgs {
    pub(crate) fn apply(self, options: &mut ReleaseOptions) {
        options.subtest = self.subtest;
    }
}

impl NeedleArgs {
    pub(crate) fn apply(self, options: &mut ReleaseOptions) {
        self.probe.apply(options);
        options.input = Some(self.input);
        options.topk_pages = self.topk_pages;
    }
}

impl PersonaArgs {
    pub(crate) fn apply(self, options: &mut ReleaseOptions) {
        options.eris = self.eris;
        options.ziz = self.ziz;
    }
}

impl PersonaServeArgs {
    pub(crate) fn apply(self, options: &mut ReleaseOptions) {
        self.persona.apply(options);
        options.webui_dir = self.webui_dir;
        options.contexts = self.contexts;
    }
}

/// Already validated options consumed by the native Metal release handlers.
#[derive(Clone, Debug)]
pub(crate) struct ReleaseOptions {
    pub(crate) batch: Vec<usize>,
    pub(crate) prompts: Option<PathBuf>,
    pub(crate) input: Option<PathBuf>,
    pub(crate) shared: bool,
    pub(crate) independent: bool,
    pub(crate) max_mem_gib: Option<f64>,
    pub(crate) adapter: String,
    pub(crate) port: u16,
    pub(crate) max_ticks: u32,
    pub(crate) max_kv: usize,
    pub(crate) silence_penalty: f32,
    pub(crate) interrupt: String,
    pub(crate) interrupt_at: u32,
    pub(crate) peer_kv: String,
    pub(crate) temp_set: bool,
    pub(crate) eris: String,
    pub(crate) ziz: String,
    pub(crate) webui_dir: String,
    pub(crate) contexts: String,
    pub(crate) offload_policy: String,
    pub(crate) subtest: String,
    pub(crate) kv_bits: u32,
    pub(crate) topk_pages: usize,
}

impl Default for ReleaseOptions {
    fn default() -> Self {
        Self {
            batch: vec![64],
            prompts: None,
            input: None,
            shared: false,
            independent: false,
            max_mem_gib: None,
            adapter: String::new(),
            port: 8765,
            max_ticks: 96,
            max_kv: 4096,
            silence_penalty: 0.,
            interrupt: String::new(),
            interrupt_at: 14,
            peer_kv: String::new(),
            temp_set: false,
            eris: String::new(),
            ziz: String::new(),
            webui_dir: String::new(),
            contexts: String::new(),
            offload_policy: "sweep".into(),
            subtest: "all".into(),
            kv_bits: 4,
            topk_pages: 64,
        }
    }
}

impl ReleaseOptions {
    pub(crate) fn validate(
        &self,
        action: ReleaseAction,
        reference: &str,
    ) -> Result<(), &'static str> {
        use ReleaseAction::*;
        match action {
            Serve | Multistream if self.adapter.is_empty() => {
                Err("--adapter PATH is required for Metal Multi-Stream")
            }
            Serve | Multistream if self.max_kv == 0 => Err("--max-kv must be positive"),
            Multistream if self.max_ticks == 0 => Err("--max-ticks must be positive"),
            Serve | Multistream if !self.silence_penalty.is_finite() => {
                Err("--silence-penalty must be finite")
            }
            PersonaCheck | PersonaServe if self.eris.is_empty() || self.ziz.is_empty() => {
                Err("--eris PATH and --ziz PATH are required")
            }
            PersonaServe if self.webui_dir.is_empty() || self.contexts.is_empty() => {
                Err("--webui-dir PATH and --contexts PATH are required")
            }
            CheckBatch if reference.is_empty() => Err("--ref PREFIX is required for check-batch"),
            Needle10m if self.input.is_none() => Err("--input PATH is required for needle-10m"),
            Batch | BenchBatch | CheckBatch | ProfBatch | BenchMoeOpt | Bench256k
                if self.batch.is_empty() || self.batch.contains(&0) =>
            {
                Err("--batch needs positive sizes")
            }
            Bench256k if !matches!(self.kv_bits, 3 | 4) => {
                Err("--kv-bits must be 3 or 4 for bench-256k")
            }
            Batch | BenchBatch | CheckBatch | ProfBatch | BenchMoeOpt | Bench256k
            | BenchOffload
                if self
                    .max_mem_gib
                    .is_some_and(|cap| !cap.is_finite() || cap <= 0.) =>
            {
                Err("--max-mem-gib must be positive and finite")
            }
            _ => Ok(()),
        }
    }
}

impl DebugAction {
    pub(crate) fn validate(self, reference: &str) -> Result<(), &'static str> {
        if matches!(self, Self::Routes | Self::Kvdump) && reference.is_empty() {
            return Err("--ref PATH is required for this diagnostic output");
        }
        Ok(())
    }
}

#[cfg(all(target_os = "macos", feature = "metal"))]
impl From<DebugAction> for inkspren_metal::diagnostics::DebugAction {
    fn from(value: DebugAction) -> Self {
        match value {
            DebugAction::State => Self::State,
            DebugAction::Bw => Self::Bw,
            DebugAction::Kbench => Self::Kbench,
            DebugAction::Kgemm => Self::Kgemm,
            DebugAction::Kmode => Self::Kmode,
            DebugAction::Kmoe => Self::Kmoe,
            DebugAction::Kmoepf => Self::Kmoepf,
            DebugAction::Kpeak => Self::Kpeak,
            DebugAction::Ksg => Self::Ksg,
            DebugAction::Kvdump => Self::Kvdump,
            DebugAction::Kvprune => Self::Kvprune,
            DebugAction::Kvscreen => Self::Kvscreen,
            DebugAction::Lazytest => Self::Lazytest,
            DebugAction::Prof => Self::Prof,
            DebugAction::ProfPf => Self::ProfPf,
            DebugAction::Qclip => Self::Qclip,
            DebugAction::Routes => Self::Routes,
            DebugAction::Vcost => Self::Vcost,
        }
    }
}

#[cfg(all(target_os = "macos", feature = "metal"))]
impl From<ReleaseAction> for inkspren_metal::commands::ReleaseAction {
    fn from(value: ReleaseAction) -> Self {
        match value {
            ReleaseAction::Serve => Self::Serve,
            ReleaseAction::Multistream => Self::Multistream,
            ReleaseAction::PersonaServe => Self::PersonaServe,
            ReleaseAction::PersonaCheck => Self::PersonaCheck,
            ReleaseAction::Batch => Self::Batch,
            ReleaseAction::BenchBatch => Self::BenchBatch,
            ReleaseAction::CheckBatch => Self::CheckBatch,
            ReleaseAction::ProfBatch => Self::ProfBatch,
            ReleaseAction::Kbatch => Self::Kbatch,
            ReleaseAction::BenchOffload => Self::BenchOffload,
            ReleaseAction::BenchMoeOpt => Self::BenchMoeOpt,
            ReleaseAction::Bench256k => Self::Bench256k,
            ReleaseAction::Needle10m => Self::Needle10m,
            ReleaseAction::KvProbe => Self::KvProbe,
            ReleaseAction::KvShareProbe => Self::KvShareProbe,
        }
    }
}

#[cfg(all(target_os = "macos", feature = "metal"))]
impl From<ReleaseOptions> for inkspren_metal::commands::ReleaseOptions {
    fn from(value: ReleaseOptions) -> Self {
        Self {
            batch: value.batch,
            prompts: value.prompts,
            input: value.input,
            shared: value.shared,
            independent: value.independent,
            max_mem_gib: value.max_mem_gib,
            adapter: value.adapter,
            port: value.port,
            max_ticks: value.max_ticks,
            max_kv: value.max_kv,
            silence_penalty: value.silence_penalty,
            interrupt: value.interrupt,
            interrupt_at: value.interrupt_at,
            peer_kv: value.peer_kv,
            temp_set: value.temp_set,
            eris: value.eris,
            ziz: value.ziz,
            webui_dir: value.webui_dir,
            contexts: value.contexts,
            offload_policy: value.offload_policy,
            subtest: value.subtest,
            kv_bits: value.kv_bits,
            topk_pages: value.topk_pages,
        }
    }
}
