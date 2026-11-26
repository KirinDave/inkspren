use std::{env, path::PathBuf, process::Command};

fn main() {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux")
        || env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("x86_64")
        || env::var_os("CARGO_FEATURE_ROCM").is_none()
    {
        return;
    }

    println!("cargo:rerun-if-changed=src/rocm/decode_common.h");
    println!("cargo:rerun-if-changed=src/rocm/controller_common.h");
    println!("cargo:rerun-if-changed=src/rocm/paged_attention.h");
    println!("cargo:rerun-if-changed=src/rocm/attention.hip");
    println!("cargo:rerun-if-env-changed=HIPCC");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    let compiler = env::var_os("HIPCC").unwrap_or_else(|| "hipcc".into());
    println!("cargo:rerun-if-env-changed=INK_GGML_SOURCE");
    println!("cargo:rerun-if-env-changed=INK_IQ3_ROCM_INCLUDES");
    let ggml = env::var_os("CARGO_FEATURE_ROCM_IQ3").map(|_| {
        let source = PathBuf::from(
            env::var_os("INK_GGML_SOURCE")
                .expect("rocm-iq3 requires a local pinned GGML source tree (INK_GGML_SOURCE)"),
        );
        const PINS: &str = "tools/iq3-ggml-headers.sha256";
        println!("cargo:rerun-if-changed={PINS}");
        let manifest =
            PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("Cargo manifest dir"));
        let status = Command::new("sha256sum")
            .args(["--strict", "--quiet", "-c"])
            .arg(manifest.join(PINS))
            .current_dir(&source)
            .status()
            .expect("run sha256sum for the IQ3 source headers");
        assert!(
            status.success(),
            "INK_GGML_SOURCE does not match the IQ3 header pins"
        );
        for line in include_str!("tools/iq3-ggml-headers.sha256").lines() {
            let (_, header) = line.split_once("  ").unwrap();
            println!("cargo:rerun-if-changed={}", source.join(header).display());
        }
        source
    });
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo OUT_DIR"));
    if let Some(root) = &ggml {
        let table = std::fs::read_to_string(root.join("ggml/src/ggml-common.h"))
            .expect("read pinned GGML format tables");
        let (_, tail) = table
            .split_once("GGML_TABLE_BEGIN(uint32_t, iq3xxs_grid, 256)")
            .expect("pinned IQ3_XXS codebook");
        let (data, _) = tail.split_once("GGML_TABLE_END()").expect("codebook end");
        std::fs::write(out.join("iq3-xxs-grid.inc"), data).expect("write IQ3_XXS codebook");
        println!("cargo:rerun-if-changed=src/rocm/routed_gu_layout.h");
    }
    for (module, stem, defines) in [
        ("state", "state", &[][..]),
        ("matvec", "matvec", &[][..]),
        ("routed_gu", "routed_gu", &[][..]),
        ("attention", "attention", &[][..]),
        ("loopcd", "loopcd", &[][..]),
        ("ctrl_b1", "ctrl_b1", &[][..]),
        ("ctrl_row", "ctrl_row", &[][..]),
        ("mix_b1", "mix_b1", &[][..]),
        ("paged_attention", "paged_attention", &[][..]),
        ("paged_tensor", "paged_tensor", &[][..]),
        ("attn_output", "attn_output", &[][..]),
        ("q8_wmma", "q8_wmma", &[][..]),
        (
            "attn_combine",
            "attention",
            &["-DINK_BATCH_COMBINE_ONLY"][..],
        ),
        ("full_attention", "attention", &["-DINK_FULL_ATTN_ONLY"][..]),
        (
            "sliding_attention",
            "attention",
            &["-DINK_SWA_ATTN_ONLY"][..],
        ),
        ("tensor_attention", "tensor_attention", &[][..]),
        (
            "swa_tensor_attention",
            "tensor_attention",
            &["-DINK_SWA_TENSOR"][..],
        ),
    ] {
        let source = format!("src/rocm/{stem}.hip");
        println!("cargo:rerun-if-changed={source}");
        let mut command = Command::new(&compiler);
        if module == "routed_gu" {
            if ggml.is_none() {
                continue;
            }
            command.arg("-I").arg(&out);
        }
        if let Some(root) = ggml.as_ref().filter(|_| module == "matvec") {
            command
                .args(["-DINK_ROCM_IQ3", "-DGGML_USE_HIP"])
                .arg("-isystem")
                .arg(root.join("ggml/include"))
                .arg("-isystem")
                .arg(root.join("ggml/src"));
            if let Some(paths) = env::var_os("INK_IQ3_ROCM_INCLUDES") {
                for path in env::split_paths(&paths) {
                    command.arg("-isystem").arg(path);
                }
            }
        }
        let status = command
            .args(defines)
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
