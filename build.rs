use std::{env, path::PathBuf, process::Command};

fn main() {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux")
        || env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("x86_64")
        || env::var_os("CARGO_FEATURE_ROCM").is_none()
    {
        return;
    }

    println!("cargo:rerun-if-changed=src/gpu/kernels/gpu_compat.h");
    println!("cargo:rerun-if-changed=src/gpu/kernels/decode_common.h");
    println!("cargo:rerun-if-changed=src/gpu/kernels/dense_dequant.h");
    println!("cargo:rerun-if-changed=src/gpu/kernels/controller_common.h");
    println!("cargo:rerun-if-changed=src/gpu/kernels/paged_attention.h");
    println!("cargo:rerun-if-changed=src/gpu/kernels/paged_v8.h");
    println!("cargo:rerun-if-changed=src/gpu/kernels/attention.hip");
    println!("cargo:rerun-if-env-changed=HIPCC");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    let compiler = env::var_os("HIPCC").unwrap_or_else(|| "hipcc".into());
    let iq3 = env::var_os("CARGO_FEATURE_ROCM_IQ3").is_some();
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo OUT_DIR"));
    println!("cargo:rerun-if-changed=src/gpu/kernels/routed_gu_layout.h");
    println!("cargo:rerun-if-changed=src/gpu/kernels/routed_q8.h");
    println!("cargo:rerun-if-changed=src/gpu/kernels/routed_q4_layout.h");
    println!("cargo:rerun-if-changed=src/gpu/kernels/routed_q4_scratch.h");
    println!("cargo:rerun-if-changed=src/gpu/kernels/routed_mmvq.h");
    println!("cargo:rerun-if-changed=src/gpu/kernels/routed_iq2_q8.h");
    println!("cargo:rerun-if-changed=src/gpu/kernels/routed_down_q8_layout.h");
    println!("cargo:rerun-if-changed=src/gpu/kernels/routed_codebooks.h");
    println!("cargo:rerun-if-changed=src/gpu/kernels/kv8.h");
    println!("cargo:rerun-if-changed=src/gpu/kernels/kv8_device.h");
    for (module, stem, defines) in [
        ("state", "state", &[][..]),
        ("matvec", "matvec", &[][..]),
        ("routed_q4", "routed_q4", &[][..]),
        ("routed_gu", "routed_gu", &[][..]),
        ("routed_down_q8", "routed_down_q8", &[][..]),
        ("routed_mmvq", "routed_mmvq", &[][..]),
        ("attention", "attention", &[][..]),
        ("kv8_attention", "attention", &["-DINK_KV8"][..]),
        (
            "kv8_full_attention",
            "attention",
            &["-DINK_KV8", "-DINK_FULL_ATTN_ONLY"][..],
        ),
        (
            "kv8_sliding_attention",
            "attention",
            &["-DINK_KV8", "-DINK_SWA_ATTN_ONLY"][..],
        ),
        (
            "kv8_tensor_attention",
            "tensor_attention",
            &["-DINK_KV8"][..],
        ),
        (
            "kv8_swa_tensor_attention",
            "tensor_attention",
            &["-DINK_KV8", "-DINK_SWA_TENSOR"][..],
        ),
        ("loopcd", "loopcd", &[][..]),
        ("ctrl_b1", "ctrl_b1", &[][..]),
        ("ctrl_row", "ctrl_row", &[][..]),
        ("mix_b1", "mix_b1", &[][..]),
        ("paged_attention", "paged_attention", &[][..]),
        ("kv8_paged_attention", "paged_attention", &["-DINK_KV8"][..]),
        ("paged_tensor", "paged_tensor", &[][..]),
        ("kv8_paged_tensor", "paged_tensor", &["-DINK_KV8"][..]),
        ("attn_output", "attn_output", &[][..]),
        ("q8_wmma", "q8_wmma", &[][..]),
        ("qk_wmma", "qk_wmma", &[][..]),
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
        let source = format!("src/gpu/kernels/{stem}.hip");
        println!("cargo:rerun-if-changed={source}");
        let mut command = Command::new(&compiler);
        if matches!(
            module,
            "routed_gu" | "routed_down_q8" | "routed_mmvq" | "qk_wmma"
        ) && !iq3
        {
            continue;
        }
        if module == "matvec" && iq3 {
            command.arg("-DINK_ROCM_IQ3");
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
