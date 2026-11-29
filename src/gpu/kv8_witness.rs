use super::*;
use cache::{backing::PageBacking, Encoding};
use paged_prefix::{Restore, Restored};
use std::env;

fn head(engine: &Engine) -> Result<Vec<u32>> {
    let h = engine.logits()?;
    assert_eq!(h.len(), 200_058);
    assert!(h.iter().all(|x| x.is_finite()));
    Ok(h.into_iter().map(f32::to_bits).collect())
}

#[test]
#[ignore = "guarded gfx1201 KV8 state witness"]
fn encoded_dense_and_paged_checkpoints() -> Result<()> {
    let ids: Vec<u32> = fs::read_to_string(env::var("INK_TEST_KV8_TAPE")?)?
        .split_whitespace()
        .take(1603)
        .map(str::parse)
        .collect::<std::result::Result<_, _>>()?;
    assert_eq!(ids.len(), 1603);
    let path = env::var("INK_TEST_IQ3_MODEL")?;
    let mut engine = Engine::load_encoded(
        &path,
        4096,
        0,
        SessionKind::Messages,
        Guidance::Hidden,
        Profile::Fast,
        reload::Placement::Untracked,
        Encoding::Kv8,
    )?;
    assert!(engine.guidance() == Guidance::Hidden);
    let eos = Tokenizer::load(&engine.model.g).eos;
    let mut s = fresh_session(&mut engine, eos);
    assert_eq!(s.engine.cache.encoding(), Encoding::Kv8);
    s.prefill(&ids[..1], true)?;
    let initial = s.engine.device.capture_prefix_state(&s.engine.cache, 1)?;
    let kv = initial.test_kv_words();
    for plane in kv {
        assert!(plane.iter().any(|&x| x != 0));
        assert_eq!(plane.len() % 128, 0);
    }
    assert_eq!(
        [
            s.engine.device.swa.buffer().len(),
            s.engine.device.full.buffer().len()
        ],
        s.engine.cache.allocation()
    );
    let first = head(s.engine)?;
    s.prefill(&ids[1..1301], true)?;
    assert_eq!(s.engine.cache.capacities_now()[0], model::EXT);
    assert!(s.engine.pager.is_none());
    let dense = s
        .engine
        .device
        .capture_prefix_state(&s.engine.cache, s.pos)?;
    s.pending = Some(eos);
    s.prefill(&ids[1301..], true)?;
    assert_eq!(s.pos, ids.len() + 1);
    let dense_head = head(s.engine)?;
    s.reset()?;
    s.engine.release_idle_kv()?;
    s.engine.reserve(1301)?;
    s.engine.device.reserve_tokens(1302, 4097)?;
    s.engine
        .device
        .restore_prefix_state(&s.engine.cache, &dense)?;
    s.pos = 1301;
    s.pending = Some(eos);
    s.prefill(&ids[1301..], true)?;
    assert_eq!(head(s.engine)?, dense_head);

    const ORIGIN: usize = 333;
    const SAVE: usize = 1537;
    s.reset()?;
    s.engine.release_idle_kv()?;
    s.prefill(&ids[..ORIGIN], true)?;
    s.engine.pager_policy.contiguous_cap = Some(ORIGIN * 8 * Encoding::Kv8.row_words() * 2);
    s.engine.pager_policy.page_device_cap = Some(0);
    s.prefill(&ids[ORIGIN..SAVE], true)?;
    {
        let p = s.engine.pager.as_ref().unwrap();
        assert_eq!(
            (
                p.resident_rows,
                p.traffic.gpu_pages,
                p.traffic.ram_pages,
                p.traffic.disk_pages
            ),
            (ORIGIN, 0, 16, 0)
        );
        assert_eq!(
            p.current.len(),
            s.engine.prefill_width * Encoding::Kv8.row_words()
        );
        assert_eq!(p.allocated_workspace().1, 3 * 2_097_152);
    }
    assert!(s.engine.capture_checkpoint(SAVE, &|| true)?.is_none());
    let (shape, cp) = s.engine.capture_checkpoint(SAVE, &|| false)?.unwrap();
    assert_eq!(cp.bytes(), s.engine.checkpoint_size(SAVE));
    let mut disk = PageBacking::temporary(&env::current_dir()?, cp.bytes() as u64)?;
    cp.write_parked(&mut disk)?;
    assert_eq!(disk.len_bytes(), cp.bytes() as u64);
    let continue_from = |s: &mut Session<'_>| -> Result<Vec<u32>> {
        s.pending = Some(eos);
        s.prefill(&ids[SAVE..], true)?;
        assert_eq!(s.pos, ids.len() + 1);
        s.acceptance_step(ids[2])?;
        head(s.engine)
    };
    let expected = continue_from(&mut s)?;
    for source in [Restore::Ram(&cp), Restore::Disk(&disk)] {
        s.reset()?;
        s.engine.release_idle_kv()?;
        assert_eq!(
            s.engine.restore_checkpoint(&shape, source, &|| false)?,
            Restored::Ready
        );
        s.pos = SAVE;
        assert_eq!(continue_from(&mut s)?, expected);
    }

    s.reset()?;
    s.engine.release_idle_kv()?;
    s.engine.pager_policy.page_device_cap = None;
    s.prefill(&ids[..ORIGIN], true)?;
    s.prefill(&ids[ORIGIN..SAVE], true)?;
    {
        let p = s.engine.pager.as_ref().unwrap();
        assert_eq!(
            (p.resident_rows, p.traffic.gpu_pages, p.traffic.ram_pages),
            (ORIGIN, 16, 0)
        );
    }
    s.acceptance_step(ids[2])?;
    let _ = head(s.engine)?;
    drop(engine);

    let mut engine = Engine::load_encoded(
        &path,
        4096,
        0,
        SessionKind::Messages,
        Guidance::Hidden,
        Profile::Fast,
        reload::Placement::Untracked,
        Encoding::Fp16,
    )?;
    assert_eq!(
        engine.restore_checkpoint(&shape, Restore::Ram(&cp), &|| false)?,
        Restored::Incompatible
    );
    assert!(engine.pager.is_none());
    fresh_session(&mut engine, eos).prefill(&ids[..1], true)?;
    assert_ne!(head(&engine)?, first);
    println!("KV8 witness: first-row K/V, dense wrap/grow with pending EOS, ragged device and RAM pages, same-encoding RAM/disk replay, 200058 exact words, cross-mode rejection");
    Ok(())
}

#[test]
#[ignore = "guarded gfx1201 KV8 -> sparse KV4 live migration + DSpark test"]
fn kv8_to_sparse_kv4_migration_with_dspark() -> Result<()> {
    let path = env::var("INK_TEST_IQ3_MODEL")?;
    let mut engine = Engine::load_encoded(
        &path,
        4096,
        0,
        SessionKind::Command,
        Guidance::Hidden,
        Profile::Fast,
        reload::Placement::Untracked,
        Encoding::Kv8,
    )?;
    let (_, mut opts) = crate::cli::parse_args(
        ["run", "--model", &path, "--drafter", "dspark"]
            .into_iter()
            .map(String::from),
    )?;
    opts.registered_iq3 = true;
    engine.configure_decode(&opts, "run", true)?;
    assert!(engine.draft.is_some(), "expected DSpark drafter to attach on KV8");

    let tk = Tokenizer::load(&engine.model.g);
    let prompt = "Write a concise Rust function that implements binary search over a sorted slice of i64 values and handles empty slices cleanly. ".repeat(58);
    let ids = tk.encode(&prompt, true);
    assert!(ids.len() >= cache::pager::wht::RECENT_ROWS, "need >= RECENT_ROWS prompt tokens so migrate_sparse fires, got {}", ids.len());

    // 1) Prefill dense KV8, then force live KV8 -> sparse KV4 migration and decode 24 tokens with DSpark W4.
    let mut s = fresh_session(&mut engine, tk.eos);
    let first = s.prefill(&ids, true)?;
    assert!(s.engine.pager.is_none(), "should start dense KV8");
    assert_eq!(s.engine.cache.encoding(), Encoding::Kv8);

    s.engine.pager_policy.auto_sparse = true;
    s.engine.pager_policy.contiguous_cap = Some(0);
    s.engine.prepare_range(s.pos, s.pos + 1)?;
    let p = s.engine.pager.as_ref().expect("forced KV8 -> sparse KV4 migration should install pager");
    assert!(p.wht.is_some(), "migrated pager must be WHT sparse KV4");
    assert!(cache::pager::wht::far_pages(s.pos) > 0, "expected imported KV8->WHT far pages");

    let mut sampler = Sampler::new(0.0, 0, 1.0, s.softcap(), 42);
    let mut dspark_tokens = Vec::new();
    s.generate(first, 24, &mut sampler, |id| {
        dspark_tokens.push(id);
        true
    })?;
    let (draft_mode, draft_windows, draft_kept) = s.engine.draft_counts().expect("dspark counts");
    assert!(draft_windows > 0, "expected DSpark verify windows after KV8->sparse KV4 migration");
    let dspark_logits = head(s.engine)?;
    assert!(dspark_tokens.len() >= 16, "too few tokens generated: {}", dspark_tokens.len());

    // 2) Disable drafting, reset, repeat exact same prefill + live KV8 -> sparse KV4 migration, and compare AR greedy tokens.
    s.reset()?;
    s.engine.release_idle_kv()?;
    s.engine.pager_policy.contiguous_cap = None;
    let saved_draft = s.engine.draft.take();
    let first_ar = s.prefill(&ids, true)?;
    s.engine.pager_policy.contiguous_cap = Some(0);
    s.engine.prepare_range(s.pos, s.pos + 1)?;
    let mut sampler_ar = Sampler::new(0.0, 0, 1.0, s.softcap(), 42);
    let mut ar_tokens = Vec::new();
    s.generate(first_ar, 24, &mut sampler_ar, |id| {
        ar_tokens.push(id);
        true
    })?;
    let ar_logits = head(s.engine)?;
    s.engine.draft = saved_draft;

    assert_eq!(dspark_tokens, ar_tokens, "DSpark greedy tokens diverged from AR after live KV8->sparse KV4 migration!");
    println!(
        "KV8->sparse KV4 live migration + {draft_mode} parity PASSED: prompt={} tok, migrated_far_pages={}, {} greedy tokens bit-exact, windows={draft_windows}, kept={draft_kept}, logits_len={}",
        ids.len(),
        cache::pager::wht::far_pages(ids.len()),
        dspark_tokens.len(),
        dspark_logits.len().min(ar_logits.len())
    );
    Ok(())
}
