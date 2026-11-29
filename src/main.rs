mod assets;
mod cartridge_cli;
mod cli;
#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    any(feature = "rocm", feature = "cuda")
))]
mod gpu;
#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    any(feature = "rocm", feature = "cuda"),
    feature = "serve"
))]
mod serve;
#[cfg(all(
    feature = "vision",
    target_os = "linux",
    target_arch = "x86_64",
    any(feature = "rocm", feature = "cuda")
))]
use inkspren::vision;
#[cfg(any(test, target_os = "linux"))]
use cli::context;
#[cfg(any(
    all(feature = "serve", target_os = "linux"),
    all(feature = "metal", target_os = "macos")
))]
use cli::effort_str;
use cli::{cli_runtime, first_turn, softcap, Opts, Result, Tokenizer};
#[cfg(all(target_os = "macos", feature = "metal"))]
use inkspren::{engine, metal, session};
use inkspren::{gguf, guidance, policy, renderer, sampler, traversal};

fn main() -> std::process::ExitCode {
    cli::init_tracing();
    match cli::main() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            let reported = matches!(
                error.downcast_ref::<cli::startup::StartupError>(),
                Some(cli::startup::StartupError::Reported)
            );
            if !reported {
                eprintln!("Error: {error}");
            }
            std::process::ExitCode::FAILURE
        }
    }
}
