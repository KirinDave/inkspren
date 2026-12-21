//! Arguments of the `dump-hidden` subcommand (batch pre-`lm_head` activation extractor).

use super::startup::UsageError;
use facet::Facet;
use figue as args;
use inkspren_core::{DumpHiddenConfig, HiddenDtype, HiddenTapSet};
use std::path::PathBuf;

/// `inkspren dump-hidden`: batch extract exact post-RMSNorm pre-`lm_head` (and optional loop-2/3)
/// hidden states into a `.safetensors` shard + `.manifest.jsonl`.
#[derive(Clone, Debug, Facet)]
pub(crate) struct DumpHiddenArgs {
    /// Path to input trajectories JSONL (`{id, tokens, offsets}` or `{id, steps}`).
    #[facet(args::named)]
    pub(crate) input: PathBuf,
    /// Path to output `.safetensors` shard (companion `.manifest.jsonl` written alongside).
    #[facet(args::named)]
    pub(crate) output: PathBuf,
    /// Optional `.ikv` cartridge prefix path (repeatable; stitched in order before each trajectory).
    #[facet(args::named, default)]
    pub(crate) ikv: Vec<PathBuf>,
    /// Optional directory used to resolve bare names in per-line `ikv_prefixes`.
    #[facet(args::named, default)]
    pub(crate) ikv_dir: Option<PathBuf>,
    /// Comma-separated hidden taps to record: `fout` (default) or any subset of `fout,loop2,loop3`.
    #[facet(args::named, default = "fout")]
    pub(crate) taps: String,
    /// Output tensor dtype: `f16` (default), `bf16`, or `f32`.
    #[facet(args::named, default = "f16")]
    pub(crate) dtype: String,
}

impl DumpHiddenArgs {
    pub(crate) fn into_config(self) -> std::result::Result<DumpHiddenConfig, UsageError> {
        let taps = HiddenTapSet::parse(&self.taps).map_err(UsageError::from)?;
        let dtype = HiddenDtype::parse(&self.dtype).map_err(UsageError::from)?;
        Ok(DumpHiddenConfig {
            input: self.input,
            output: self.output,
            ikv: self.ikv,
            ikv_dir: self.ikv_dir,
            taps,
            dtype,
        })
    }
}
