//! Apple Silicon Metal 4 backend for Inkling 2 Mini.

#![cfg(target_os = "macos")]

pub mod batch;
pub mod cache;
pub mod cartridge;
pub mod commands;
pub mod diagnostics;
pub mod engine;
pub mod implant;
pub mod metal;
pub mod multistream;
pub mod session;

pub use cache::{kv256k, kv_probe, kv_share, offload};
pub use diagnostics::command;
pub use multistream::persona;
