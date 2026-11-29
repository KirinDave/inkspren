//! Arguments of the `multistream` subcommand that belong to it alone. Everything it shares with
//! `serve` (adapter, port, max-kv, max-ticks, silence-penalty, temperature, seed, patches) is a
//! root setting, so the two backends spell those the same way.

use super::{Opts, startup};
use figue as args;
use std::path::PathBuf;
use facet::Facet;

#[derive(Clone, Debug, Facet)]
pub(crate) struct MultistreamArgs {
    /// tick script, one JSON object per line ('-' reads stdin); Linux
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[facet(args::named, default)]
    pub(crate) tick_script: Option<PathBuf>,
    /// no learned deltas, exclusive with --adapter; Linux
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[facet(args::named, default)]
    pub(crate) base: bool,
    /// ordered channel JSON array for --base (default: legacy seven); Linux
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[facet(args::named, default)]
    pub(crate) layout: Option<PathBuf>,
    /// adaptive (default) or strict per-row arithmetic; Linux
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[facet(args::named, default)]
    pub(crate) scheduling: Option<crate::gpu::Scheduling>,
    /// GPU ordinal (default 0); Linux
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[facet(args::named, default)]
    pub(crate) device: Option<usize>,
    /// launch the 7-channel Multi-Stream HTTP+SSE WebUI on 127.0.0.1 (--port implies it); Linux
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[facet(args::named, default)]
    pub(crate) webui: bool,
    /// text queued as the peer's reply at --interrupt-at ticks (default none); Metal
    #[cfg(all(target_os = "macos", feature = "metal"))]
    #[facet(args::named, default)]
    pub(crate) interrupt: String,
    /// tick at which --interrupt is injected (default 14); Metal
    #[cfg(all(target_os = "macos", feature = "metal"))]
    #[facet(args::named, default = 14)]
    pub(crate) interrupt_at: u32,
    /// peer KV snapshot pasted before the ticks (default none); Metal
    #[cfg(all(target_os = "macos", feature = "metal"))]
    #[facet(args::named, default)]
    pub(crate) peer_kv: String,
}

impl MultistreamArgs {
    /// The rules that need both the arguments and the shared settings.
    pub(crate) fn validate(&self, options: &Opts, parsed: &startup::Parsed) -> std::result::Result<(), String> {
        if options.max_kv == 0 {
            return Err("--max-kv must be a positive number of keys".into());
        }
        if matches!(options.max_ticks, Some(0)) {
            return Err("--max-ticks must be a positive tick count".into());
        }
        let adapter_given = parsed.origin("adapter").is_some();
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            if self.base && adapter_given {
                return Err("--base and --adapter are exclusive".into());
            }
            if self.layout.is_some() && !self.base {
                return Err("--layout is only supported with --base; the adapter declares its layout".into());
            }
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        {
            let _ = self;
            if !adapter_given {
                return Err("--adapter PATH is required on Metal".into());
            }
        }
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
        {
            if !adapter_given {
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                if !self.base {
                    return Err("one of --adapter PATH or --base is required".into());
                }
                #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
                return Err("--adapter PATH is required".into());
            }
        }
        Ok(())
    }
}
