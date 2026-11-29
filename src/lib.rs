//! Inkling 2 Mini portable core re-exports (and Metal backend on macOS).

pub use inkspren_core::*;

#[cfg(all(target_os = "macos", feature = "metal"))]
pub use inkspren_metal::{
    batch, cache, cartridge as metal_cartridge, engine, implant as metal_implant, kv256k, kv_probe,
    kv_share, metal, multistream as metal_multistream, offload, persona, session,
};

#[cfg(all(target_os = "linux", feature = "vision"))]
pub use inkspren_vision as vision;
