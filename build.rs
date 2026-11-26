use std::{env, path::PathBuf, process::Command};

fn main() {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux")
        || env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("x86_64")
        || env::var_os("CARGO_FEATURE_ROCM").is_none()
    {
        return;
    }

    println!("cargo:rerun-if-changed=src/rocm/decode_common.h");
    println!("cargo:rerun-if-env-changed=HIPCC");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    let compiler = env::var_os("HIPCC").unwrap_or_else(|| "hipcc".into());
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo OUT_DIR"));
    for module in ["state", "matvec", "attention", "loopcd"] {
        let source = format!("src/rocm/{module}.hip");
        println!("cargo:rerun-if-changed={source}");
        let status = Command::new(&compiler)
            .args([
                "--genco",
                "--offload-arch=gfx1201",
                "-mno-wavefrontsize64",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-Wall",
                "-Wextra",
                "-Werror",
                &source,
                "-o",
            ])
            .arg(out.join(format!("{module}.hsaco")))
            .status()
            .unwrap_or_else(|error| {
                panic!("could not run {compiler:?}; use the ROCm dev shell: {error}")
            });
        assert!(status.success(), "HIP compilation failed for {source}");
    }
    if let Some(path) = env::var_os("ROCM_PATH") {
        let lib = PathBuf::from(path).join("lib");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
    }
}
