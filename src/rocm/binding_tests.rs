use super::iq3::{Iq3, Iq3Experts, Iq3Model};
use super::*;
use crate::gguf::{T_IQ2_S, T_IQ2_XS, T_IQ2_XXS, T_IQ3_XXS, T_IQ4_NL, T_NVFP4, T_Q5_K};

fn check_sets<F: WeightFormat>(model: &BoundModel<F>, alignment: usize, has_guards: bool) {
    assert_eq!(model.weights.len(), N_PHYS + 2);
    for (i, set) in model.weights.iter().enumerate() {
        assert_eq!(set.alignment(), alignment);
        let mut end = 0usize;
        for p in set.parts() {
            let t = model.g.tensor(&p.name);
            assert_eq!(p.at, end.next_multiple_of(alignment));
            assert_eq!((p.file_off as u64, p.len as u64), (t.file_off, t.nbytes));
            let guard = if has_guards && i != EMBED_SET && t.ty != crate::gguf::T_BF16 {
                let (bytes, elements) = crate::gguf::type_block(t.ty);
                let k = t.ne[0] as usize;
                (k.next_multiple_of(512) - k) / elements * bytes
            } else {
                0
            };
            assert_eq!(p.guard, guard, "{}", p.name);
            let mut sample = vec![0xa5; 16 + guard];
            set.pack_range(&model.g, p.at + p.len - 16, &mut sample);
            assert_eq!(&sample[..16], &model.g.bytes(t)[p.len - 16..]);
            assert!(sample[16..].iter().all(|&byte| byte == 0));
            if t.ne.len() == 3 {
                let stride = p.len / NEXP;
                for expert in [1, 64, 127] {
                    let at = stride * expert;
                    let mut around = [0xa5; 16];
                    set.pack_range(&model.g, p.at + at - 8, &mut around);
                    assert_eq!(&around, &model.g.bytes(t)[at - 8..at + 8]);
                    assert_eq!(set.packed_span(&model.g, p.at + at, 8), &around[8..]);
                }
            }
            end = p.at + p.len + guard;
        }
        assert_eq!(set.size(), end.next_multiple_of(alignment));
    }
}

fn iq3_path() -> String {
    std::env::var("INK_TEST_IQ3_MODEL").expect("set INK_TEST_IQ3_MODEL")
}

#[test]
#[ignore = "requires INK_TEST_IQ3_MODEL; CPU-only"]
fn exact_iq3_binding() {
    let model = Iq3Model::load(&iq3_path()).unwrap();
    assert_eq!((model.layers.len(), model.loops.len()), (24, 12));
    assert_eq!((model.n_vocab, model.tok_embd.rows), (200058, 201024));
    assert_eq!(
        (model.tok_embd.ty, model.output.matrix().ty),
        (T_Q4_K, T_Q5_K)
    );
    use crate::rocm::SessionKind::{Command, Messages, PrivateChat};
    let path = iq3_path();
    let admission_error = |kind| {
        RuntimeModel::load_runtime(&path, kind)
            .err()
            .unwrap()
            .to_string()
    };
    assert_eq!(
        admission_error(PrivateChat),
        "IQ3 does not support --reuse-prefix-tokens"
    );
    assert_eq!(admission_error(Messages), "IQ3 does not support serve");
    #[cfg(not(feature = "rocm-iq3"))]
    assert_eq!(
        admission_error(Command),
        "IQ3 requires a build with --features rocm-iq3"
    );
    #[cfg(feature = "rocm-iq3")]
    {
        let runtime = RuntimeModel::load_runtime(&path, Command).unwrap();
        assert!(runtime.is_iq3());
        assert_eq!(runtime.pb, model.pb);
        assert_eq!(runtime.output.off, model.output.matrix().off);
        assert!(runtime
            .weights
            .iter()
            .map(WeightSet::size)
            .eq(model.weights.iter().map(WeightSet::size)));
    }
    assert_eq!(model.g.tensors.len(), 744);
    check_sets(&model, 128, true);
    assert_eq!(
        model.weights.iter().map(WeightSet::size).sum::<usize>(),
        11_503_837_312
    );
    let types = [
        T_IQ2_XXS, T_IQ2_S, T_IQ2_S, T_IQ2_S, T_IQ2_XS, T_IQ2_S, T_IQ2_S, T_IQ2_S, T_IQ2_S,
        T_IQ3_XXS, T_IQ3_XXS, T_IQ3_XXS, T_IQ2_S, T_IQ3_XXS, T_IQ3_XXS, T_IQ3_XXS, T_IQ3_XXS,
        T_IQ3_XXS, T_IQ2_S, T_IQ3_XXS, T_IQ3_XXS, T_IQ3_XXS, T_IQ3_XXS, T_IQ3_XXS,
    ];
    for (i, layer) in model.layers.iter().enumerate() {
        for (matrix, shape) in [
            (layer.wq.matrix(), (E, NH * HD)),
            (layer.wsink.matrix(), (E, NH)),
        ] {
            assert_eq!((matrix.k as usize, matrix.rows as usize), shape);
        }
        assert_eq!(layer.kconvp.is_none(), layer.swa);
        if let Some(conv) = layer.kconvp {
            assert_eq!(conv.matrix().rows as usize, 4 * NKV);
        }
        match layer.experts {
            Iq3Experts::Scaled {
                gu,
                down,
                gu_scale,
                down_scale,
            } => {
                assert!(i < 20);
                assert_eq!((gu.matrix().ty, down.matrix().ty), (types[i], T_NVFP4));
                for (kind, scale) in [("gate_up", gu_scale), ("down", down_scale)] {
                    let tensor = model.g.tensor(&format!("blk.{i}.ffn_{kind}_exps.scale"));
                    let at = scale.pb_offset() as usize;
                    let bytes = &model.pb[at..at + NEXP * 4];
                    assert_eq!(bytes, model.g.bytes(tensor));
                    assert!(bytes.as_chunks::<4>().0.iter().all(|&word| {
                        let v = f32::from_le_bytes(word);
                        v.is_finite() && v > 0.0
                    }));
                }
            }
            Iq3Experts::Unscaled { gu, down } => {
                assert!(i >= 20);
                assert_eq!((gu.matrix().ty, down.matrix().ty), (T_IQ3_XXS, T_IQ4_NL));
            }
        }
    }
}

#[test]
#[ignore = "requires INK_TEST_MODEL; CPU-only"]
fn exact_q4_binding_keeps_shipping_layout() {
    let path = std::env::var("INK_TEST_MODEL").expect("set INK_TEST_MODEL");
    let model = Model::load(&path).unwrap();
    assert_eq!(model.output.ty, T_Q6_K);
    check_sets(&model, 16, false);
    for (layer, set) in model.layers.iter().zip(&model.weights) {
        let [gu, down] = set.parts().last_chunk::<2>().unwrap();
        assert_eq!(layer.experts.gu.off as usize, gu.at);
        assert_eq!(layer.experts.dn.off as usize, down.at);
    }
}

#[test]
#[ignore = "requires INK_TEST_IQ3_MODEL; CPU-only"]
fn rejects_wrong_or_missing_iq3_roles() {
    let path = iq3_path();
    let mut g = Gguf::open(&path).unwrap();
    let name = "blk.9.ffn_gate_up_exps.scale";
    assert!(g.tensors.remove(name).is_some());
    assert_eq!(
        bind::<Iq3>(g).err().unwrap().to_string(),
        format!("missing tensor {name}")
    );

    let mut g = Gguf::open(&path).unwrap();
    let name = "blk.21.ffn_down_exps.weight";
    g.tensors.get_mut(name).unwrap().ty = T_NVFP4;
    assert_eq!(
        bind::<Iq3>(g).err().unwrap().to_string(),
        format!("{name}: expected IQ4_NL data, found NVFP4")
    );

    let mut g = Gguf::open(&path).unwrap();
    let mut extra = g.tensor("output_norm.weight").clone();
    extra.name = "unexpected.weight".into();
    g.tensors.insert(extra.name.clone(), extra);
    assert_eq!(
        bind::<Iq3>(g).err().unwrap().to_string(),
        "IQ3 binding: unexpected tensor unexpected.weight"
    );
}
