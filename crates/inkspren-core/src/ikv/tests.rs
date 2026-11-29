use super::*;
use std::ops::Range;

struct Synthetic;
impl Synthetic {
    fn planes(heads: usize, range: Range<usize>) -> (Vec<u16>, Vec<u16>) {
        let mut k = Vec::new();
        let mut v = Vec::new();
        for h in 0..heads {
            for r in range.clone() {
                for c in 0..HD {
                    k.push(f32_to_f16(
                        ((h * 3 + r * 11 + c * 5) % 21) as f32 / 8. - 1.25,
                    ));
                    v.push(f32_to_f16(
                        ((h * 7 + r * 3 + c * 11) % 17) as f32 / 8. - 1.0,
                    ));
                }
            }
        }
        (k, v)
    }
}
impl ReadState for Synthetic {
    fn full(&self, range: Range<usize>) -> StateResult<(Vec<u16>, Vec<u16>)> {
        Ok(Self::planes(IKV_N_FULL * NKV, range))
    }
    fn sliding(&self, range: Range<usize>) -> StateResult<(Vec<u16>, Vec<u16>)> {
        Ok(Self::planes(IKV_N_SWA * NKV, range))
    }
    fn conv(&self) -> StateResult<Vec<f32>> {
        Ok((0..(IKV_N_FULL + IKV_N_SWA) * NCH * 3)
            .map(|i| i as f32 / 923_521.)
            .collect())
    }
}

#[test]
fn roundtrip_exported_planes_and_preserve_previous_file_on_refusal() {
    let sequence = (1..=67).collect::<Vec<_>>();
    let mut guards = TempFileGuard::new();
    let state = Synthetic;
    for format in [KV_FMT_FP16, KV_FMT_WHT_KV4, KV_FMT_WHT_K3V2] {
        let dest = guards.track(
            std::env::temp_dir()
                .join(format!("ikv-compile-{}-{format}", std::process::id()))
                .to_string_lossy()
                .to_string(),
        );
        let h = write_cartridge_checked(
            Path::new(&dest),
            "écho.txt",
            37,
            100,
            &sequence,
            format,
            true,
            &state,
            || Ok(()),
        )
        .unwrap();
        let cart = MountedIkv::open(&dest).unwrap();
        assert_ne!(cart.header.flags & IKV_FLAG_PREFIX_CONDITIONED, 0);
        assert_eq!(cart.header.source_name, "écho.txt");
        assert_eq!(cart.read_all_tokens().unwrap(), sequence);
        let (k, v, pages, bytes) = cart.decode_full_kv_range(61, 66).unwrap();
        assert_eq!((pages, bytes), (2, 2 * cart.full_page_bytes() as u64));
        let (sk, sv, _) = cart.decode_sliding_range(59..67).unwrap();
        let (cs, bytes) = cart.decode_convolution_tail().unwrap();
        assert_eq!(bytes, h.cs_tail_len);
        for ((a, b), heads, r) in [
            ((k, v), IKV_N_FULL * NKV, 61..66),
            ((sk, sv), IKV_N_SWA * NKV, 59..67),
        ] {
            let (x, y) = Synthetic::planes(heads, r);
            for (a, b) in [(a, x), (b, y)] {
                assert_eq!(a.len(), b.len());
                if format == KV_FMT_FP16 {
                    assert_eq!(a, b);
                } else {
                    let lut = h2f_lut();
                    let rmse = (a
                        .iter()
                        .zip(&b)
                        .map(|(&a, &b)| (lut[a as usize] - lut[b as usize]).powi(2) as f64)
                        .sum::<f64>()
                        / a.len() as f64)
                        .sqrt();
                    assert!(rmse < 0.35, "format={format} rmse={rmse}");
                    assert!(a.iter().any(|&x| x != 0));
                }
            }
        }
        for (a, b) in cs.iter().zip(state.conv().unwrap()) {
            let v = if format == KV_FMT_FP16 {
                b
            } else {
                h2f_lut()[f32_to_f16(b) as usize]
            };
            assert_eq!(a.to_bits(), v.to_bits());
        }
        let mut bad = h.clone();
        bad.full_pages_off = bad.dc_mean_off;
        assert!(bad.validate_sections(cart.file_bytes).is_err());
        let mut bad = h.clone();
        bad.n_tokens = u64::MAX;
        assert!(bad.validate_sections(cart.file_bytes).is_err());
        assert!(h
            .validate_sections(h.cs_tail_off + h.cs_tail_len - 1)
            .is_err());
        if format == KV_FMT_FP16 {
            let attempt = write_cartridge_checked(
                Path::new(&dest),
                "stale.txt",
                99,
                100,
                &sequence,
                format,
                false,
                &state,
                || Err(crate::IkvError::SourceChanged.into()),
            );
            assert!(matches!(
                attempt.unwrap_err().kind(),
                crate::CoreErrorKind::Ikv(crate::IkvError::SourceChanged)
            ));
            assert_eq!(MountedIkv::open(&dest).unwrap().header.content_hash, 37);
        }
    }
}

#[test]
#[ignore = "reads the pinned GGUF tokenizer specified by INK_TEST_MODEL, without a device"]
fn canonical_file_prefix_preserves_the_upstream_framing() -> StateResult<()> {
    let model = std::env::var("INK_TEST_MODEL")
        .map_err(|_| crate::ConfigError::MissingEnvVar { name: "INK_TEST_MODEL" })?;
    let g = crate::gguf::Gguf::open(&model)?;
    let tk = Tokenizer::load(&g);
    let ids = canonical_file_prefix(&tk);
    let decoded: Vec<u8> = ids
        .iter()
        .flat_map(|&id| tk.decode_bytes(id).iter().copied())
        .collect();
    assert_eq!(decoded, CANONICAL_SINK_PREFIX.as_bytes());
    assert_eq!(ids.iter().filter(|&&id| tk.is_special(id)).count(), 5);
    println!("canonical sink: {} IDs", ids.len());
    Ok(())
}
