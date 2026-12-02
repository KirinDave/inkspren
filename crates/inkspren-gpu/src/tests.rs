use super::abi::{ArgPack, AttnArgs, CombineArgs};
use super::Result;
use crate::driver::{LaunchConfig, PushKernelArg};

#[test]
#[ignore = "requires a supported ROCm wave32 or CUDA GPU"]
fn attention_matches_closed_form_after_ring_wrap() -> Result<()> {
    let ctx = crate::driver::new_context(crate::driver::device_ordinal()?)?;
    let sysfs = crate::driver::validate_device(&ctx)?;
    let (hip_free, sysfs_free) = crate::driver::device_free(&ctx, &sysfs)?;
    assert!(hip_free.min(sysfs_free) >= 2 * (1 << 30));
    let stream = ctx.new_stream()?;
    let module = crate::driver::load_module(
        &ctx,
        include_bytes!(concat!(env!("OUT_DIR"), "/attention.module")),
    )?;
    let attn = module.load_function("k_attn")?;
    let combine = module.load_function("k_attn_combine")?;

    const HEADS: usize = 24;
    const KV_HEADS: usize = 8;
    const WIDTH: usize = 128;
    const CAP: usize = 1024;
    const V_BASE: usize = CAP * KV_HEADS * WIDTH;
    let weights = stream.alloc_zeros::<u8>(1)?;
    let parameters = stream.alloc_zeros::<u8>(128 * 1024)?;
    let mut conv = stream.alloc_zeros::<f32>(2 * KV_HEADS * WIDTH * 3)?;
    let mut token = stream.alloc_zeros::<i32>(1)?;
    let v = 2 * KV_HEADS * WIDTH + HEADS * WIDTH;
    let out = v + KV_HEADS * WIDTH + HEADS * WIDTH;
    let part = out + HEADS * WIDTH;

    for pos in [0, CAP] {
        let nkeys = (pos + 1).min(CAP);
        let splits = nkeys.div_ceil(32);
        let mut history = vec![0u16; V_BASE * 2];
        for head in 0..KV_HEADS {
            let base = V_BASE + head * CAP * WIDTH;
            history[base..base + WIDTH].fill(0xc000); // -2.0, the cell being overwritten
            history[base + WIDTH..base + CAP * WIDTH].fill(0x3800); // +0.5
        }
        let mut host = vec![0f32; part + HEADS * splits * (WIDTH + 2)];
        host[v..v + KV_HEADS * WIDTH].fill(1.0);
        host[out..out + HEADS * WIDTH].fill(f32::NAN);
        stream.memset_zeros(&mut conv)?;
        let mut kv = stream.clone_htod(&history)?;
        let mut a = stream.clone_htod(&host)?;
        let args = ArgPack::new(&[AttnArgs {
            pos: pos as u32,
            first_pos: (pos + 1 - nkeys) as u32,
            nkeys: nkeys as u32,
            ring: 1,
            cap: CAP as u32,
            v_base: V_BASE as u32,
            k_off: (HEADS * WIDTH) as u32,
            v_off: v as u32,
            kdyn_off: -1,
            vdyn_off: -1,
            part_off: part as u32,
            kps: 32,
            nsplit: splits as u32,
            tau: 1.0,
            pad: 1,
            gstr: (CAP * WIDTH) as u32,
            istr: WIDTH as u32,
            ..Default::default()
        }]);
        let config = |grid_dim| LaunchConfig {
            grid_dim,
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        // Input regions and dimensions above cover every access in both kernels.
        unsafe {
            stream
                .launch_builder(&attn)
                .arg(&weights)
                .arg(&parameters)
                .arg(&mut a)
                .arg(&mut kv)
                .arg(&mut conv)
                .arg(&mut token)
                .arg(&args)
                .launch(config((splits as u32, KV_HEADS as u32, 1)))?;
        }
        let args = ArgPack::new(&[CombineArgs {
            part_off: part as u32,
            nsplit: splits as u32,
            gate_off: 0,
            out_off: out as u32,
        }]);
        unsafe {
            stream
                .launch_builder(&combine)
                .arg(&weights)
                .arg(&parameters)
                .arg(&mut a)
                .arg(&mut kv)
                .arg(&mut conv)
                .arg(&mut token)
                .arg(&args)
                .launch(config((HEADS as u32, 1, 1)))?;
        }
        let expected =
            (0.5 * (nkeys - 1) as f64 + (1.0f64 + 5e-6).sqrt().recip()) / (nkeys + 1) as f64 * 0.5;
        let values = stream.clone_dtoh(&a.slice(out..out + HEADS * WIDTH))?;
        assert!(
            values
                .iter()
                .all(|&value| (f64::from(value) - expected).abs() < 2e-5),
            "position {pos}: got {}, want {expected}",
            values[0]
        );
        for head in 0..KV_HEADS {
            let base = V_BASE + head * CAP * WIDTH;
            let latest = stream.clone_dtoh(&kv.slice(base..base + WIDTH))?;
            assert!(
                latest.iter().all(|&bits| bits == 0x3c00),
                "slot zero at position {pos}"
            );
        }
        let history = stream.clone_dtoh(&conv)?;
        assert!(history[KV_HEADS * WIDTH * 3..]
            .as_chunks::<3>()
            .0
            .iter()
            .all(|s| *s == [0.0, 0.0, 1.0]));
    }
    Ok(())
}

#[test]
fn profile_keeps_layout_separate_from_chunk_width() {
    use super::{Layout, PrefillPolicy, Profile, SessionKind::*};
    for ctx in [64, 2_048, 65_472, 65_536, 65_600, 131_072] {
        for (kind, command) in [
            (Command, "run"),
            (Command, "bench"),
            (PrivateChat, "chat"),
            (Messages, "serve"),
        ] {
            let layout = if ctx == 65_536 && !matches!(kind, PrivateChat) {
                Layout::Exact64k
            } else {
                Layout::Elastic
            };
            if Profile::selectable(command) {
                assert_eq!(
                    kind.plan(Some(ctx), Profile::select(command, None)),
                    (layout, PrefillPolicy::Fast)
                );
            }
            let reference = if ctx == 65_536 && matches!(kind, Command) {
                PrefillPolicy::ReferenceWide
            } else {
                PrefillPolicy::Reference
            };
            assert_eq!(
                kind.plan(Some(ctx), Profile::Reference),
                (layout, reference)
            );
        }
    }
}
