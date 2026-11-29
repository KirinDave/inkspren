//! Inkling model metadata and portable text utilities, plus the Apple Metal engine API.

pub mod gguf;
pub mod guidance;
pub mod implant;
pub mod multistream_imsa;
pub mod multistream_tick;
pub mod policy;
pub mod renderer;
pub mod sampler;
pub mod tokenizer;
pub mod traversal;
pub mod unicode_tables;
pub mod webui;

#[cfg(all(target_os = "macos", feature = "metal"))]
pub mod batch;
#[cfg(all(target_os = "macos", feature = "metal"))]
mod context;
#[cfg(all(target_os = "macos", feature = "metal"))]
pub mod engine;
#[cfg(all(target_os = "macos", feature = "metal"))]
pub mod kv256k;
#[cfg(all(target_os = "macos", feature = "metal"))]
pub mod kv_probe;
#[cfg(all(target_os = "macos", feature = "metal"))]
pub mod kv_share;
#[cfg(all(target_os = "macos", feature = "metal"))]
pub mod metal;
#[cfg(all(target_os = "macos", feature = "metal"))]
pub mod metal_implant;
#[cfg(all(target_os = "macos", feature = "metal"))]
pub mod multistream;
#[cfg(all(target_os = "macos", feature = "metal"))]
pub mod offload;
#[cfg(all(target_os = "macos", feature = "metal"))]
pub mod persona;
#[cfg(all(target_os = "macos", feature = "metal"))]
pub mod session;

// The companion and executable have one native engine source. Without the
// opt-in feature the executable owns the entry and the library stays portable.
#[cfg(all(feature = "cartridge", target_os = "linux", target_arch = "x86_64"))]
extern crate self as inkspren;
#[cfg(all(feature = "cartridge", target_os = "linux", target_arch = "x86_64"))]
mod assets;
#[cfg(all(feature = "cartridge", target_os = "linux", target_arch = "x86_64"))]
mod cli;
#[cfg(all(feature = "cartridge", target_os = "linux", target_arch = "x86_64"))]
pub mod gpu;
#[cfg(all(feature = "cartridge", target_os = "linux", target_arch = "x86_64"))]
pub(crate) use cli::{cli_runtime, context, first_turn, softcap, Opts, Result, Tokenizer};
#[cfg(all(
    all(feature = "cartridge", target_os = "linux", target_arch = "x86_64"),
    feature = "serve"
))]
mod serve;
#[cfg(all(feature = "vision", target_os = "linux", target_arch = "x86_64"))]
pub mod vision;
#[cfg(all(
    all(feature = "cartridge", target_os = "linux", target_arch = "x86_64"),
    feature = "serve"
))]
pub(crate) use cli::effort_str;
#[cfg(all(feature = "cartridge", target_os = "linux", target_arch = "x86_64"))]
pub fn run_cli() -> std::result::Result<(), Box<dyn std::error::Error>> {
    cli::main()
}
