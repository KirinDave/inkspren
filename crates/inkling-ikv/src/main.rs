#[cfg(target_os = "macos")]
mod harness;
#[cfg(target_os = "macos")]
mod ikv;
#[cfg(target_os = "macos")]
mod task_bench;

#[cfg(target_os = "macos")]
include!("metal_main.rs");

#[cfg(all(feature = "native", target_os = "linux", target_arch = "x86_64"))]
use inkling_ikv::{ikv, slice};
#[cfg(all(feature = "native", target_os = "linux", target_arch = "x86_64"))]
mod native;

#[cfg(not(target_os = "macos"))]
fn main() -> std::process::ExitCode {
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        #[cfg(all(feature = "native", target_os = "linux", target_arch = "x86_64"))]
        Some(command @ ("pack" | "read" | "verify")) => match native::run(command, args) {
            Ok(()) => std::process::ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("{err}");
                std::process::ExitCode::FAILURE
            }
        },
        Some("inspect") => {
            let mut paths = args.peekable();
            if paths.peek().is_none() {
                eprintln!("usage: inkling-ikv inspect CARTRIDGE [CARTRIDGE ...]");
                return std::process::ExitCode::FAILURE;
            }
            let mut ok = true;
            for path in paths {
                if let Err(err) = inkling_ikv::ikv::inspect_ikv(&path) {
                    eprintln!("{err}");
                    ok = false;
                }
            }
            if ok {
                std::process::ExitCode::SUCCESS
            } else {
                std::process::ExitCode::FAILURE
            }
        }
        Some("--help" | "-h") | None => {
            println!("usage: inkling-ikv inspect CARTRIDGE [CARTRIDGE ...]");
            #[cfg(all(feature = "native", target_os = "linux", target_arch = "x86_64"))]
            println!("       inkling-ikv pack -m MODEL --loopcd hidden -i INPUT -o FILE [--kv-bits 3|4|16]\n\npack conditions file KV on the canonical sink and archives only the file rows.");
            std::process::ExitCode::SUCCESS
        }
        Some(command) => {
            eprintln!("{command}: requires a supported cartridge inference backend");
            std::process::ExitCode::FAILURE
        }
    }
}
