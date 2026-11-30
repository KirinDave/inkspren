use std::path::{Path, PathBuf};

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use inkspren_core::gguf::{Gguf, T_IQ3_XXS, T_Q5_K};
use inkspren_core::ikv::{
    fnv1a_bytes, IkvHeader, IKV_MAGIC, IKV_N_FULL, IKV_N_SWA, IKV_PAGE_TOKS, IKV_VERSION,
    KV_FMT_WHT_KV4,
};
use inkspren_core::implant::{ModelFingerprint, PatchPlan};
use inkspren_core::policy::Policy;
use inkspren_core::sampler::Sampler;
use inkspren_core::Tokenizer;

const VOCAB_SIZE: usize = 200_058;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn find_cached_gguf() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("INK_BENCH_GGUF") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    let home = std::env::var_os("HOME")?;
    let candidates = [
        PathBuf::from(&home).join(".cache/erisinky/23c938b028945d4b0fa9f71fb603b5cd1a683e71/Inkling-2-Mini-Q4_K_M.gguf"),
        PathBuf::from(&home).join(".cache/huggingface/hub/models--unsloth--Inkling-2-Mini-GGUF"),
    ];
    for c in &candidates {
        if c.is_file() {
            return Some(c.clone());
        }
    }
    // Search ~/.cache/inkling/assets and ~/.cache/erisinky for any Inkling GGUF.
    for root in [
        PathBuf::from(&home).join(".cache/inkling/assets"),
        PathBuf::from(&home).join(".cache/erisinky"),
    ] {
        if let Ok(entries) = std::fs::read_dir(&root) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.extension().and_then(|e| e.to_str()) == Some("gguf") {
                    return Some(p);
                }
                if p.is_dir() {
                    if let Ok(sub) = std::fs::read_dir(&p) {
                        for s in sub.flatten() {
                            let sp = s.path();
                            if sp.extension().and_then(|e| e.to_str()) == Some("gguf") {
                                return Some(sp);
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

fn synth_logits(n: usize) -> Vec<f32> {
    let mut logits = vec![-6.0f32; n];
    let mut x = 0x1234_5678_9ABC_DEF0u64;
    for v in &mut logits {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((x >> 40) as f32) / ((1u64 << 24) as f32);
        *v = -8.0 + 10.0 * u;
    }
    // Realistic peaked distribution near the top of a 200K vocabulary.
    for (rank, &idx) in [42usize, 1337, 9001, 24000, 51200, 100001, 150000, 199999]
        .iter()
        .enumerate()
    {
        logits[idx] = 16.0 - (rank as f32) * 0.45;
    }
    logits
}

fn build_gpu_candidate_buf(logits: &[f32], temp: f32, softcap: f32) -> Vec<u32> {
    let mut top: Vec<(f32, u32)> = logits
        .iter()
        .enumerate()
        .filter(|&(_, &v)| v >= 2.0)
        .map(|(i, &v)| (v, i as u32))
        .collect();
    top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    top.truncate(96);
    let gmax = top[0].0;
    let sc = |x: f32| if softcap > 0.0 { softcap * (x / softcap).tanh() } else { x };
    let m = sc(gmax) / temp;
    let z: f32 = top.iter().map(|&(raw, _)| ((sc(raw) / temp) - m).exp()).sum();

    let mut buf = vec![0u32; 516];
    buf[0] = top.len() as u32;
    buf[1] = sc(gmax).to_bits();
    buf[2] = z.to_bits();
    buf[3] = 0;
    for (i, &(raw, id)) in top.iter().enumerate() {
        buf[4 + 2 * i] = raw.to_bits();
        buf[4 + 2 * i + 1] = id;
    }
    buf
}

fn bench_sampler(c: &mut Criterion) {
    let mut group = c.benchmark_group("sampler");
    let logits = synth_logits(VOCAB_SIZE);
    let cand_buf = build_gpu_candidate_buf(&logits, 0.7, 30.0);

    group.throughput(Throughput::Elements(VOCAB_SIZE as u64));
    group.bench_function("sample_full_200k_topk64", |b| {
        let mut s = Sampler::new(0.7, 64, 0.95, 30.0, 42);
        b.iter(|| black_box(s.sample(black_box(&logits))))
    });

    group.throughput(Throughput::Elements(1));
    group.bench_function("sample_gpu_candidates_2k", |b| {
        let mut s = Sampler::new(0.7, 64, 0.95, 30.0, 42);
        b.iter(|| black_box(s.sample_candidates(black_box(&cand_buf)).unwrap()))
    });

    group.finish();
}

fn bench_policy(c: &mut Criterion) {
    let root = repo_root();
    let shopkeeper_src =
        std::fs::read_to_string(root.join("examples/policies/shopkeeper.json"))
            .expect("read shopkeeper.json");
    let lift_src =
        std::fs::read_to_string(root.join("examples/policies/lift.json")).expect("read lift.json");
    let shopkeeper_inputs: Vec<String> =
        std::fs::read_to_string(root.join("examples/policies/shopkeeper.input.jsonl"))
            .expect("read shopkeeper.input.jsonl")
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(str::to_string)
            .collect();

    let mut group = c.benchmark_group("policy");
    group.bench_function("compile_shopkeeper_21rules", |b| {
        b.iter(|| black_box(Policy::parse(black_box(&shopkeeper_src)).unwrap()))
    });
    group.bench_function("compile_lift", |b| {
        b.iter(|| black_box(Policy::parse(black_box(&lift_src)).unwrap()))
    });

    let policy = Policy::parse(&shopkeeper_src).unwrap();
    group.throughput(Throughput::Elements(shopkeeper_inputs.len() as u64));
    group.bench_function("eval_shopkeeper_batch", |b| {
        b.iter(|| {
            let mut acc = 0usize;
            for line in &shopkeeper_inputs {
                let tick = policy.parse_tick(black_box(line)).unwrap();
                let enc = policy.encode(&tick);
                let out = policy.reference(&tick);
                acc ^= enc.len() ^ out.to_string().len();
            }
            black_box(acc)
        })
    });
    group.finish();
}

fn bench_implant(c: &mut Criterion) {
    let fp = ModelFingerprint::inkling2_mini(T_Q5_K, T_IQ3_XXS);
    let raw: Vec<String> = vec!["loopcd:0.30".to_string()];
    let plan = PatchPlan::resolve_for_cli("run", &raw, false, &fp).unwrap();

    let mut group = c.benchmark_group("implant");
    group.bench_function("resolve_default_loop_escape_plus_loopcd", |b| {
        b.iter(|| {
            black_box(
                PatchPlan::resolve_for_cli("run", black_box(&raw), false, black_box(&fp)).unwrap(),
            )
        })
    });
    group.bench_function("patch_plan_cache_key_fnv1a", |b| {
        b.iter(|| black_box(black_box(&plan).cache_key()))
    });
    group.finish();
}

fn bench_ikv(c: &mut Criterion) {
    let hdr = IkvHeader {
        magic: IKV_MAGIC,
        version: IKV_VERSION,
        flags: 0,
        kv_format: KV_FMT_WHT_KV4,
        n_tokens: 65_536,
        swa_tail_len: 1024,
        n_full_slots: IKV_N_FULL as u32,
        n_swa_slots: IKV_N_SWA as u32,
        nkv: 8,
        hd: 128,
        page_toks: IKV_PAGE_TOKS as u32,
        content_hash: 0xDEAD_BEEF_CAFE_BABE,
        model_vocab: VOCAB_SIZE as u32,
        source_name_len: 16,
        tokens_off: 4096,
        tokens_len: 65_536 * 4,
        dc_mean_off: 4096 + 262_144,
        dc_mean_len: 4096,
        full_pages_off: 4096 + 266_240,
        full_pages_len: 1024 * 64 * 8 * 8 * 132,
        page_sketch_off: 4096 + 266_240 + 1024 * 64 * 8 * 8 * 132,
        page_sketch_len: 1024 * 8 * 8 * 144,
        swa_tail_off: 4096 + 266_240 + 1024 * 64 * 8 * 8 * 132 + 1024 * 8 * 8 * 144,
        swa_tail_len_bytes: 1024 * 40 * 8 * 132,
        cs_tail_off: 4096
            + 266_240
            + 1024 * 64 * 8 * 8 * 132
            + 1024 * 8 * 8 * 144
            + 1024 * 40 * 8 * 132,
        cs_tail_len: 1_916_928,
        source_name: "bench-corpus.txt".to_string(),
    };
    let serialized = hdr.serialize_page();
    let payload = vec![0x5Au8; 65_536];

    let mut group = c.benchmark_group("ikv");
    group.bench_function("header_serialize_deserialize_4k", |b| {
        b.iter(|| {
            let page = black_box(&hdr).serialize_page();
            black_box(IkvHeader::deserialize(black_box(&page)).unwrap())
        })
    });
    group.bench_function("header_deserialize_4k", |b| {
        b.iter(|| black_box(IkvHeader::deserialize(black_box(&serialized)).unwrap()))
    });
    group.throughput(Throughput::Bytes(payload.len() as u64));
    group.bench_function("fnv1a_64k_page", |b| {
        b.iter(|| black_box(fnv1a_bytes(black_box(&payload))))
    });
    group.finish();
}

fn bench_tokenizer_and_gguf(c: &mut Criterion) {
    let Some(gguf_path) = find_cached_gguf() else {
        eprintln!("skipping tokenizer/gguf criterion benchmarks (no cached Inkling GGUF found)");
        return;
    };
    let gguf_str = gguf_path.to_string_lossy().to_string();
    let gguf = Gguf::open(&gguf_str).expect("open cached GGUF");
    let tok = Tokenizer::load(&gguf);

    let root = repo_root();
    let long_prompt =
        std::fs::read_to_string(root.join("ref/long_prompt.txt")).expect("read ref/long_prompt.txt");
    let rust_code =
        std::fs::read_to_string(root.join("crates/inkspren-core/src/sampler.rs"))
            .expect("read sampler.rs");
    let long_ids = tok.encode(&long_prompt, false);

    let mut group = c.benchmark_group("tokenizer_gguf");
    group.sample_size(20);
    group.bench_function("gguf_open_mmap_metadata", |b| {
        b.iter(|| black_box(Gguf::open(black_box(&gguf_str)).unwrap().tensors.len()))
    });

    group.sample_size(60);
    for (name, text) in [
        ("long_prompt_6.4kb", long_prompt.as_str()),
        ("rust_code_5.7kb", rust_code.as_str()),
    ] {
        group.throughput(Throughput::Bytes(text.len() as u64));
        group.bench_with_input(BenchmarkId::new("encode", name), text, |b, input| {
            b.iter(|| black_box(tok.encode(black_box(input), false)))
        });
    }

    group.throughput(Throughput::Elements(long_ids.len() as u64));
    group.bench_function("decode_bytes_stream", |b| {
        b.iter(|| {
            let mut total = 0usize;
            for &id in black_box(&long_ids) {
                total += tok.decode_bytes(id).len();
            }
            black_box(total)
        })
    });
    group.finish();
}

criterion_group!(
    benches,
    bench_sampler,
    bench_policy,
    bench_implant,
    bench_ikv,
    bench_tokenizer_and_gguf
);
criterion_main!(benches);
