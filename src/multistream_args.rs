//! Arguments of the `multistream` subcommand that belong to it alone. Everything it shares with
//! `serve` (adapter, port, max-kv, max-ticks, silence-penalty, temperature, seed, patches) is a
//! root setting, so the two backends spell those the same way.

use super::startup;
use crate::Opts;
use figue as args;
use std::path::PathBuf;
use facet::Facet;

#[derive(Clone, Debug, Facet)]
pub(crate) struct MultistreamArgs {
    /// Path to a JSONL tick script, one JSON object per line, or `-` for stdin (Linux).
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[facet(args::named, default)]
    pub(crate) tick_script: Option<PathBuf>,
    /// Run the base model without an adapter; cannot be combined with --adapter (Linux).
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[facet(args::named, default)]
    pub(crate) base: bool,
    /// Path to a JSON array declaring custom channels for --base (defaults to the 7-channel layout; Linux).
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[facet(args::named, default)]
    pub(crate) layout: Option<PathBuf>,
    /// Projection scheduling policy: adaptive (default) or strict per-row arithmetic (Linux).
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[facet(args::named, default)]
    pub(crate) scheduling: Option<crate::gpu::Scheduling>,
    /// GPU device index, defaulting to 0 (Linux).
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[facet(args::named, default)]
    pub(crate) device: Option<usize>,
    /// Start the 7-channel Multi-Stream HTTP+SSE WebUI on 127.0.0.1; implied by --port (Linux).
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[facet(args::named, default)]
    pub(crate) webui: bool,
    /// Text queued as the peer's reply at --interrupt-at ticks (Metal).
    #[cfg(all(target_os = "macos", feature = "metal"))]
    #[facet(args::named, default)]
    pub(crate) interrupt: String,
    /// Tick number at which to inject --interrupt; defaults to 14 (Metal).
    #[cfg(all(target_os = "macos", feature = "metal"))]
    #[facet(args::named, default = 14)]
    pub(crate) interrupt_at: u32,
    /// Peer KV snapshot pasted before ticks begin (Metal).
    #[cfg(all(target_os = "macos", feature = "metal"))]
    #[facet(args::named, default)]
    pub(crate) peer_kv: String,
}

impl MultistreamArgs {
    /// The rules that need both the arguments and the shared settings.
    pub(crate) fn validate(&self, options: &Opts, parsed: &startup::Parsed) -> std::result::Result<(), startup::UsageError> {
        use startup::UsageError;
        if options.max_kv == 0 {
            return Err(UsageError::MaxKvPositive);
        }
        if matches!(options.max_ticks, Some(0)) {
            return Err(UsageError::MaxTicksPositive);
        }
        let adapter_given = parsed.origin("adapter").is_some();
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            if self.base && adapter_given {
                return Err(UsageError::BaseAndAdapter);
            }
            if self.layout.is_some() && !self.base {
                return Err(UsageError::LayoutWithoutBase);
            }
            if !adapter_given && !self.base {
                return Err(UsageError::AdapterOrBaseRequired);
            }
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        {
            let _ = self;
            if !adapter_given {
                return Err(UsageError::AdapterRequired);
            }
        }
        #[cfg(not(any(all(target_os = "linux", target_arch = "x86_64"), all(target_os = "macos", feature = "metal"))))]
        {
            let _ = self;
            if !adapter_given {
                return Err(UsageError::AdapterRequired);
            }
        }
        Ok(())
    }
}
