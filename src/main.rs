#[cfg(any(
    test,
    not(all(feature = "cartridge", target_os = "linux", target_arch = "x86_64"))
))]
mod cli;
#[cfg(any(
    test,
    not(all(feature = "cartridge", target_os = "linux", target_arch = "x86_64"))
))]
mod assets;
#[cfg(all(
    any(
        test,
        not(all(feature = "cartridge", target_os = "linux", target_arch = "x86_64"))
    ),
    target_os = "linux",
    target_arch = "x86_64",
    any(feature = "rocm", feature = "cuda")
))]
mod gpu;
#[cfg(all(
    any(
        test,
        not(all(feature = "cartridge", target_os = "linux", target_arch = "x86_64"))
    ),
    target_os = "linux",
    target_arch = "x86_64",
    any(feature = "rocm", feature = "cuda"),
    feature = "serve"
))]
mod serve;
#[cfg(all(feature = "vision", target_os = "linux", target_arch = "x86_64", any(feature = "rocm", feature = "cuda"), any(test, not(feature = "cartridge"))))]
use inkling::vision;
#[cfg(all(
    any(
        test,
        not(all(feature = "cartridge", target_os = "linux", target_arch = "x86_64"))
    ),
    any(test, target_os = "linux")
))]
use cli::context;
#[cfg(all(
    any(
        test,
        not(all(feature = "cartridge", target_os = "linux", target_arch = "x86_64"))
    ),
    any(
        all(feature = "serve", target_os = "linux"),
        all(feature = "metal", target_os = "macos")
    )
))]
use cli::effort_str;
#[cfg(all(target_os = "macos", feature = "metal"))]
use cli::USAGE;
#[cfg(any(
    test,
    not(all(feature = "cartridge", target_os = "linux", target_arch = "x86_64"))
))]
use cli::{cli_runtime, first_turn, softcap, Opts, Result, Tokenizer};
#[cfg(all(target_os = "macos", feature = "metal"))]
use inkling::{engine, metal, session};
use inkling::{gguf, guidance, policy, renderer, sampler, traversal};

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    #[cfg(any(
        test,
        not(all(feature = "cartridge", target_os = "linux", target_arch = "x86_64"))
    ))]
    {
        cli::main()
    }
    #[cfg(not(any(
        test,
        not(all(feature = "cartridge", target_os = "linux", target_arch = "x86_64"))
    )))]
    {
        inkling::run_cli()
    }
}
