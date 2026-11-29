use std::{
    env,
    ffi::OsString,
    path::{Path, PathBuf},
    process::Command,
    sync::Mutex,
    thread,
};

#[path = "src/gpu/native_draft/build.rs"]
mod draft_build;

const KERNELS: &[(&str, &str, &[&str])] = &[
    ("state", "state", &[]),
    ("prefill_graph_state", "state", &["-DINK_PREFILL_GRAPH"]),
    ("prefill_graph_attention", "attention", &["-DINK_PREFILL_GRAPH"]),
    ("prefill_graph_combine", "attention", &["-DINK_PREFILL_GRAPH", "-DINK_BATCH_COMBINE_ONLY"]),
    ("prefill_graph_full", "attention", &["-DINK_PREFILL_GRAPH", "-DINK_FULL_ATTN_ONLY"]),
    ("prefill_graph_swa", "attention", &["-DINK_PREFILL_GRAPH", "-DINK_SWA_ATTN_ONLY"]),
    ("prefill_graph_tensor", "tensor_attention", &["-DINK_PREFILL_GRAPH"]),
    ("prefill_graph_swa_tensor", "tensor_attention", &["-DINK_PREFILL_GRAPH", "-DINK_SWA_TENSOR"]),
    ("multistream", "multistream", &[]),
    ("typed_policy", "typed_policy", &[]),
    ("matvec", "matvec", &[]),
    ("routed_q4", "routed_q4", &[]),
    ("routed_gu", "routed_gu", &[]),
    ("routed_down_q8", "routed_down_q8", &[]),
    ("routed_mmvq", "routed_mmvq", &[]),
    ("wsp_sparse", "wsp_sparse", &[]),
    ("persona_lora", "persona_lora", &[]),
    ("attention", "attention", &[]),
    ("kv8_attention", "attention", &["-DINK_KV8"]),
    (
        "kv8_full_attention",
        "attention",
        &["-DINK_KV8", "-DINK_FULL_ATTN_ONLY"],
    ),
    (
        "kv8_sliding_attention",
        "attention",
        &["-DINK_KV8", "-DINK_SWA_ATTN_ONLY"],
    ),
    ("kv8_tensor_attention", "tensor_attention", &["-DINK_KV8"]),
    (
        "kv8_swa_tensor_attention",
        "tensor_attention",
        &["-DINK_KV8", "-DINK_SWA_TENSOR"],
    ),
    ("loopcd", "loopcd", &[]),
    ("ctrl_b1", "ctrl_b1", &[]),
    ("ctrl_row", "ctrl_row", &[]),
    ("mix_b1", "mix_b1", &[]),
    ("paged_attention", "paged_attention", &[]),
    ("wht_attention", "wht_attention", &[]),
    ("kv8_paged_attention", "paged_attention", &["-DINK_KV8"]),
    ("paged_tensor", "paged_tensor", &[]),
    ("kv8_paged_tensor", "paged_tensor", &["-DINK_KV8"]),
    ("attn_output", "attn_output", &[]),
    ("q8_wmma", "q8_wmma", &[]),
    ("qk_wmma", "qk_wmma", &[]),
    ("attn_combine", "attention", &["-DINK_BATCH_COMBINE_ONLY"]),
    ("full_attention", "attention", &["-DINK_FULL_ATTN_ONLY"]),
    ("sliding_attention", "attention", &["-DINK_SWA_ATTN_ONLY"]),
    ("tensor_attention", "tensor_attention", &[]),
    (
        "swa_tensor_attention",
        "tensor_attention",
        &["-DINK_SWA_TENSOR"],
    ),
];

// The vision projector links llama.cpp's mtmd from a pinned installation: the
// packaging sets INK_MTMD_ROOT to a prefix holding include/ and lib/.
fn build_vision() {
    if env::var_os("CARGO_FEATURE_VISION").is_none()
        || env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux")
        || env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("x86_64")
    {
        return;
    }
    println!("cargo:rerun-if-changed=src/vision/bridge.cpp");
    println!("cargo:rerun-if-env-changed=INK_MTMD_ROOT");
    println!("cargo:rerun-if-env-changed=CXX");

    let root = env::var_os("INK_MTMD_ROOT").unwrap_or_else(|| {
        panic!(
            "feature `vision` needs INK_MTMD_ROOT pointing at the installed llama.cpp mtmd \
             prefix (a directory holding include/ and lib/)"
        )
    });
    let include = PathBuf::from(&root).join("include");
    let lib = PathBuf::from(&root).join("lib");
    for header in ["llama.h", "mtmd.h", "mtmd-helper.h"] {
        assert!(
            include.join(header).is_file(),
            "INK_MTMD_ROOT has no include/{header}: {}",
            include.display()
        );
    }

    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo OUT_DIR"));
    let object = out.join("vision_bridge.o");
    let compiler = env::var_os("CXX").unwrap_or_else(|| "c++".into());
    let status = Command::new(&compiler)
        .args(["-std=c++17", "-O2", "-fPIC", "-Wall", "-Wextra", "-Werror", "-c"])
        .arg("src/vision/bridge.cpp")
        .arg("-o")
        .arg(&object)
        .arg(format!("-I{}", include.display()))
        .status()
        .unwrap_or_else(|error| {
            panic!("could not run C++ compiler {compiler:?} for the vision shim: {error}")
        });
    assert!(status.success(), "vision shim failed to compile");

    let archive = out.join("libink_vision_bridge.a");
    let _ = std::fs::remove_file(&archive);
    let status = Command::new(env::var_os("AR").unwrap_or_else(|| "ar".into()))
        .arg("crs")
        .arg(&archive)
        .arg(&object)
        .status()
        .unwrap_or_else(|error| panic!("could not run `ar` for the vision shim: {error}"));
    assert!(status.success(), "could not archive the vision shim");

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=ink_vision_bridge");
    println!("cargo:rustc-link-search=native={}", lib.display());
    // Link the shared objects by file: a libllama elsewhere in the environment
    // must never win by library name.
    for name in [
        "libmtmd.so",
        "libllama.so",
        "libggml.so",
        "libggml-base.so",
        "libggml-cpu.so",
    ] {
        let path = lib.join(name);
        assert!(
            path.exists(),
            "INK_MTMD_ROOT has no lib/{name}: {}",
            lib.display()
        );
        println!("cargo:rustc-link-arg={}", path.display());
    }
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
    // The shim uses std::string and catches exceptions from the library.
    println!("cargo:rustc-link-arg=-lstdc++");
}

fn cuda_gencode_args(nvcc: &OsString) -> Vec<String> {
    if let Ok(raw) = env::var("INK_CUDA_ARCHS") {
        return raw
            .split(',')
            .map(str::trim)
            .map(|arch| {
                let digits = arch.strip_prefix("sm_").unwrap_or(arch);
                let sm = digits.parse::<u16>().ok().filter(|&n| n >= 75);
                assert!(
                    sm.is_some() && digits.bytes().all(|c| c.is_ascii_digit()),
                    "invalid INK_CUDA_ARCHS entry {arch:?}; expected SM 75 or newer"
                );
                format!("--generate-code=arch=compute_{digits},code=sm_{digits}")
            })
            .collect();
    }

    let list = Command::new(nvcc)
        .arg("--list-gpu-code")
        .output()
        .unwrap_or_else(|error| panic!("could not run CUDA compiler {nvcc:?}: {error}"));
    assert!(
        list.status.success(),
        "nvcc --list-gpu-code failed: {}",
        String::from_utf8_lossy(&list.stderr)
    );
    let supported = String::from_utf8_lossy(&list.stdout);
    let targets: Vec<_> = ["75", "80", "86", "89", "120"]
        .into_iter()
        .filter(|arch| supported.lines().any(|l| l.trim() == format!("sm_{arch}")))
        .collect();
    assert!(
        !targets.is_empty(),
        "nvcc at {nvcc:?} reported none of sm_75/80/86/89/120; set INK_CUDA_ARCHS for another supported architecture"
    );
    let mut args: Vec<_> = targets
        .iter()
        .map(|arch| format!("--generate-code=arch=compute_{arch},code=sm_{arch}"))
        .collect();
    let ptx = targets
        .iter()
        .rev()
        .find(|&&arch| arch != "120")
        .unwrap_or_else(|| targets.last().unwrap());
    args.push(format!(
        "--generate-code=arch=compute_{ptx},code=compute_{ptx}"
    ));
    args
}

fn compile_rocm(
    compiler: &OsString,
    source: &str,
    defines: &[&str],
    iq3: bool,
    module: &str,
    output: &Path,
) {
    let mut command = Command::new(compiler);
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
            source,
            "-o",
        ])
        .arg(output)
        .status()
        .unwrap_or_else(|error| {
            panic!("could not run {compiler:?}; use the ROCm dev shell: {error}")
        });
    assert!(status.success(), "HIP compilation failed for {source}");
}

fn compile_cuda(
    compiler: &OsString,
    gencodes: &[String],
    source: &str,
    defines: &[&str],
    iq3: bool,
    module: &str,
    output: &Path,
) {
    let mut command = Command::new(compiler);
    if module == "matvec" && iq3 {
        command.arg("-DINK_ROCM_IQ3");
    }
    let status = command
        .args(defines)
        .args(gencodes)
        .args([
            "-x",
            "cu",
            "--fatbin",
            "-std=c++17",
            "-O3",
            "--fmad=false",
            "-Xcompiler=-Wall,-Wextra,-Wno-unused-parameter",
            "-Isrc/gpu/kernels",
            source,
            "-o",
        ])
        .arg(output)
        .status()
        .unwrap_or_else(|error| {
            panic!("could not run {compiler:?}; ensure CUDA nvcc is on PATH: {error}")
        });
    assert!(status.success(), "CUDA compilation failed for {source}");
}

fn main() {
    build_vision();
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux")
        || env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("x86_64")
    {
        return;
    }
    let rocm = env::var_os("CARGO_FEATURE_ROCM").is_some();
    let cuda = env::var_os("CARGO_FEATURE_CUDA").is_some();
    assert!(
        !(rocm && cuda),
        "enable either the `rocm` or `cuda` Cargo feature on Linux, not both"
    );
    if !rocm && !cuda {
        return;
    }

    println!("cargo:rerun-if-changed=src/gpu/kernels");
    println!("cargo:rerun-if-env-changed=HIPCC");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=INK_CUDA_ARCHS");

    let iq3 = env::var_os("CARGO_FEATURE_IQ3").is_some()
        || env::var_os("CARGO_FEATURE_ROCM_IQ3").is_some()
        || env::var_os("CARGO_FEATURE_CUDA_IQ3").is_some();
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo OUT_DIR"));

    let mut jobs = Vec::new();
    for &(module, stem, defines) in KERNELS {
        if (module == "wht_attention" && !rocm)
            || (module.starts_with("prefill_graph_")
                && !(rocm && env::var_os("CARGO_FEATURE_ROCM_IQ3").is_some()))
        {
            continue;
        }
        let source = format!("src/gpu/kernels/{stem}.hip");
        if matches!(
            module,
            "routed_gu" | "routed_down_q8" | "routed_mmvq" | "qk_wmma"
        ) && !iq3
        {
            continue;
        }
        jobs.push((
            module,
            source,
            defines,
            out.join(format!("{module}.module")),
        ));
    }

    let compiler = if cuda {
        env::var_os("NVCC").unwrap_or_else(|| "nvcc".into())
    } else {
        env::var_os("HIPCC").unwrap_or_else(|| "hipcc".into())
    };
    let gencodes = if cuda {
        cuda_gencode_args(&compiler)
    } else {
        Vec::new()
    };

    let cargo_jobs = env::var("NUM_JOBS")
        .ok()
        .and_then(|n| n.parse::<std::num::NonZeroUsize>().ok())
        .map_or(1, |n| n.get());
    let workers = thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(cargo_jobs)
        .min(jobs.len());
    let queue = Mutex::new(jobs.into_iter());
    thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                let Some((module, source, defines, output)) = queue.lock().unwrap().next() else {
                    break;
                };
                if cuda {
                    compile_cuda(&compiler, &gencodes, &source, defines, iq3, module, &output);
                } else {
                    compile_rocm(&compiler, &source, defines, iq3, module, &output);
                }
            });
        }
    });

    if rocm {
        if env::var_os("CARGO_FEATURE_ROCM_IQ3").is_some() {
            draft_build::compile(&compiler, &out);
        }
        if let Some(path) = env::var_os("ROCM_PATH") {
            let lib = PathBuf::from(path).join("lib");
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
        }
    }
}
