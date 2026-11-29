//! Work226 live migration qualification witness. One ordinary Fast/Hidden IQ3 session
//! prefills the Work167 retained fixture's exact archived fresh rows, decodes to its
//! first native EOS, and is forced onto the packed sparse pool at that committed
//! boundary: first with zeroed migration backing (bounded fault injection), then with
//! the real 32 MiB RAM / 512 MiB file caps. A resident exact-policy control replays the
//! same EOS+34 follow-up from the same captured boundary state.

use super::*;
use serde_json::{json, Value};
use std::{io::Write, path::Path};

const ARCHIVE_ROWS: usize = 21_250;
const FOLLOWUP_IDS: usize = 34;
const GENERATE_MAX: usize = 256;
const CONTEXT: usize = 32_768;
const PAYLOAD_CAP: usize = 128 << 20;
const RAM_CAP: u64 = 32 << 20;
const FILE_CAP: u64 = 512 << 20;
const SEED: u64 = 719;

fn fixture(dir: &Path) -> Result<(Vec<u32>, Vec<u32>)> {
    let ids = |name: &str| -> Result<Vec<u32>> {
        let file: Value = serde_json::from_reader(File::open(dir.join(name))?)?;
        Ok(file["ids"]
            .as_array()
            .ok_or_else(|| format!("{name}: missing ids array"))?
            .iter()
            .map(|id| {
                id.as_u64()
                    .map(|id| id as u32)
                    .ok_or_else(|| format!("{name}: bad token id"))
            })
            .collect::<std::result::Result<_, _>>()?)
    };
    Ok((ids("fixture.fresh.json")?, ids("fixture.followup.json")?))
}

fn env_record() -> Value {
    let var = |name: &str| {
        std::env::var(name)
            .ok()
            .map(Value::String)
            .unwrap_or(Value::Null)
    };
    json!({
        "HIP_VISIBLE_DEVICES": var("HIP_VISIBLE_DEVICES"),
        "ROCR_VISIBLE_DEVICES": var("ROCR_VISIBLE_DEVICES"),
        "INK_W226_MODEL": var("INK_W226_MODEL"),
        "INK_W226_FIXTURE": var("INK_W226_FIXTURE"),
        "INK_W226_MODE": var("INK_W226_MODE"),
        "INK_W226_OUTPUT": var("INK_W226_OUTPUT"),
    })
}

/// One ordinary turn: exact `Session` prefill of the pending EOS plus `ids`, then
/// sampled decode to the native EOS. Returns the generated tape.
fn turn(
    session: &mut Session<'_>,
    tk: &Tokenizer,
    ids: &[u32],
    sampler: &mut Sampler,
    output: &mut File,
    mut record: Value,
) -> Result<Vec<u32>> {
    let at = session.pos;
    let before = session.stats;
    let started = Instant::now();
    let input: Vec<_> = session
        .pending
        .into_iter()
        .chain(ids.iter().copied())
        .collect();
    let end = at + input.len();
    let first = session.prefill(ids, true)?;
    assert_eq!(session.pos, end);
    assert_eq!(
        session.stats.prompt_tokens - before.prompt_tokens,
        input.len()
    );

    let mark = tk.encode("<|content_text|>", true)[0];
    let mut trace = Vec::new();
    let mut visible = Vec::new();
    let mut first_visible = None;
    let mut in_text = false;
    session.generate(first, GENERATE_MAX, sampler, |id| {
        trace.push(id);
        if tk.is_special(id) {
            in_text = id == mark;
        } else if in_text {
            first_visible.get_or_insert(started.elapsed().as_secs_f64());
            visible.extend(tk.decode_bytes(id));
        }
        true
    })?;
    let eos = session.pending == Some(tk.eos);
    if eos {
        trace.push(tk.eos);
    }
    if !visible.is_empty() {
        let seal: Value = serde_json::from_slice(&visible)?;
        assert!(seal.get("seal").is_some(), "visible output carries no seal");
    }

    record["new_ids"] = json!(input.len());
    record["forwards"] = json!(session.pos - at - input.len());
    record["position"] = json!(session.pos);
    record["wall_s"] = json!(started.elapsed().as_secs_f64());
    record["prompt_s"] = json!((session.stats.prompt_time - before.prompt_time).as_secs_f64());
    record["gen_s"] = json!((session.stats.gen_time - before.gen_time).as_secs_f64());
    record["first_visible_s"] = json!(first_visible);
    record["trace"] = json!(trace);
    record["eos"] = json!(eos);
    let visible = String::from_utf8(visible)?;
    record["visible"] = json!(visible);
    writeln!(output, "{record}")?;
    output.flush()?;
    Ok(trace)
}

/// The committed target: what a failed or successful migration must leave untouched.
fn committed_state(session: &Session<'_>) -> Value {
    json!({
        "pos": session.pos,
        "pending": session.pending,
        "tape": session.engine.device.toks.len(),
        "swa_words": session.engine.device.swa.buffer().len(),
        "full_words": session.engine.device.full.buffer().len(),
        "caps": session.engine.cache.capacities_now(),
    })
}

fn assert_unchanged(before: &Value, after: &Value, stage: &str) -> Result<()> {
    if before != after {
        return Err(format!("{stage} moved the committed target: {before} -> {after}").into());
    }
    Ok(())
}

fn pool_record(session: &Session<'_>) -> Result<Value> {
    let pager = session
        .engine
        .pager
        .as_ref()
        .expect("sparse pager after crossing");
    let pool = pager.wht.as_ref().expect("WHT pool after crossing");
    let [ram, file] = pool.backing_bytes();
    assert_eq!(
        pool.cold.traffic.d2h,
        ram + file,
        "cold d2h must equal backing"
    );
    let t = &pool.cold.traffic;
    let recent = pool
        .recent
        .as_ref()
        .map(|_| session.engine.cache.capacities_now()[1]);
    let mode = pool.mode as u32;
    let full_slots: Vec<usize> = (0..N_SLOT)
        .filter(|&slot| session.engine.cache.is_full(slot))
        .collect();
    let visit_rows: Vec<(bool, usize)> = (0..N_SLOT)
        .map(|slot| (session.engine.cache.is_full(slot), pool.visits[slot].rows))
        .collect();
    Ok(json!({
        "mode": mode,
        "recent": recent,
        "resident_rows": pager.resident_rows,
        "payload": pool.bytes(),
        "payload_pages": pool.bytes() / pool.mode.page_bytes(),
        "device_bytes": pager.allocated_device_bytes(),
        "serving_memory": pager.serving_memory(),
        "backing": [ram, file],
        "cold_traffic": {
            "d2h": t.d2h, "h2d": t.h2d, "h2d_calls": t.h2d_calls,
            "ram_read": t.ram_read, "file_reads": t.disk_read, "file_writes": t.disk_written,
            "skipped_cold": t.skipped_cold, "selector_d2h": t.selector_readback,
            "table_h2d": t.table_h2d, "table_uploads": t.table_uploads,
        },
        "pager_traffic": {
            "h2d": pager.traffic.h2d, "d2h": pager.traffic.d2h,
            "gpu_pages": pager.traffic.gpu_pages,
            "ram_pages": pager.traffic.ram_pages, "disk_pages": pager.traffic.disk_pages,
        },
        "full_slots": full_slots,
        "visit_rows": visit_rows,
    }))
}

fn recent_words(session: &Session<'_>, begin: usize) -> Result<Vec<u16>> {
    use crate::gpu::model::{HD, NKV};
    let e = &session.engine;
    let mut output = Vec::new();
    for slot in (0..N_SLOT).filter(|&slot| e.cache.is_full(slot)) {
        let (k, v, cap) = e.cache.slot(slot);
        let cap = cap as usize;
        for base in [k as usize, v as usize] {
            for head in 0..NKV {
                let mut start = begin;
                while start < session.pos {
                    let physical = start % cap;
                    let stop = session.pos.min(start + cap - physical);
                    let first = base + (head * cap + physical) * HD;
                    let words = e
                        .device
                        .full
                        .buffer()
                        .slice(first..first + (stop - start) * HD);
                    output.extend(e.device.stream.clone_dtoh(&words)?);
                    start = stop;
                }
            }
        }
    }
    Ok(output)
}

#[test]
#[ignore = "requires ROCm target, local IQ3 model and the work226 retained fixture"]
fn live_sparse_migration() -> Result<()> {
    let var = |name: &str| -> Result<String> { Ok(std::env::var(name)?) };
    let model = var("INK_W226_MODEL")?;
    let fixture_dir = var("INK_W226_FIXTURE")?;
    let mode = var("INK_W226_MODE")?;
    let candidate = match mode.as_str() {
        "resident" => false,
        "candidate" => true,
        other => return Err(format!("unknown INK_W226_MODE {other:?}").into()),
    };
    let (fresh, followup) = fixture(Path::new(&fixture_dir))?;
    assert_eq!(fresh.len(), ARCHIVE_ROWS);
    assert_eq!(followup.len(), FOLLOWUP_IDS);

    let started = Instant::now();
    let mut engine = Engine::load_with_prefill(
        &model,
        Some(CONTEXT),
        0,
        SessionKind::Command,
        Guidance::Hidden,
        Profile::Fast,
        reload::Placement::Untracked,
    )?;
    let tk = Tokenizer::load(&engine.model.g);
    let weights = engine.device.weight_report();
    // The Work167 retained qualification's exact resident IQ3 placement.
    assert_eq!((weights.1, weights.2), (11_243_310_208, 0));
    assert_eq!(engine.prefill_width, prefill::FAST_PREFILL_WIDTH);
    assert!(engine.pager.is_none());
    let mut output = File::create(var("INK_W226_OUTPUT")?)?;
    writeln!(
        output,
        "{}",
        json!({
            "witness": "work226-live-sparse-kv",
            "revision": "89807a8d3cfb81dbaca3d82e5d32fb397fbcdc82",
            "mode": mode,
            "model": model,
            "fixture": fixture_dir,
            "profile": "Fast",
            "guidance": "Hidden",
            "prefill": engine.prefill.label(),
            "fast_width": engine.prefill_width,
            "context_cap": CONTEXT,
            "weights": {
                "placement": weights.0, "resident": weights.1,
                "staging": weights.2, "embedding_device": weights.3,
            },
            "caps": {
                "contiguous_cap_at_boundary": 0, "page_device_cap": PAYLOAD_CAP,
                "migration_ram_cap": RAM_CAP, "migration_file_cap": FILE_CAP,
            },
            "seed": SEED,
            "env": env_record(),
            "load_s": started.elapsed().as_secs_f64(),
        })
    )?;
    let mut session = fresh_session(&mut engine, tk.eos);
    let mut sampler = Sampler::new(0., 0, 1., session.softcap(), SEED);

    // Row 0: the exact archived fresh rows through the ordinary dense path.
    let archive_trace = turn(
        &mut session,
        &tk,
        &fresh,
        &mut sampler,
        &mut output,
        json!({"row": "archive", "arm": "dense"}),
    )?;
    assert!(
        session.pending == Some(tk.eos),
        "archive turn did not end at native EOS"
    );

    // Committed boundary: pending EOS, everything dense and unreplayed.
    let boundary = session.pos;
    let boundary_state = session
        .engine
        .device
        .capture_prefix_state(&session.engine.cache, boundary)?;
    let state = committed_state(&session);
    assert!(
        session.engine.cache.capacities_now()[1] > boundary,
        "original dense cover at or below the committed rows"
    );

    if candidate {
        // Bounded fault injection: zeroed migration backing must fail the forced
        // migration with the actual WHT backing error and move nothing.
        session.engine.pager_policy.auto_sparse = true;
        session.engine.pager_policy.contiguous_cap = Some(0);
        session.engine.pager_policy.page_device_cap = Some(PAYLOAD_CAP);
        session.engine.pager_policy.migration_ram_cap = Some(0);
        session.engine.pager_policy.migration_file_cap = Some(0);
        let message = match session.engine.prepare_range(boundary, boundary + 1) {
            Ok(()) => {
                return Err("zeroed migration backing did not fail the forced migration".into())
            }
            Err(error) => error.to_string(),
        };
        assert!(
            message.contains("backing"),
            "expected the WHT backing error, got {message:?}"
        );
        assert!(
            session.engine.pager.is_none(),
            "failed migration left a pager behind"
        );
        let after_fault = committed_state(&session);
        assert_unchanged(&state, &after_fault, "failed migration")?;
        let after = session
            .engine
            .device
            .capture_prefix_state(&session.engine.cache, boundary)?;
        assert!(boundary_state.exact_words(&after));
        drop(after);
        writeln!(
            output,
            "{}",
            json!({"row": "fault-injection", "error": message, "state": after_fault})
        )?;
        output.flush()?;

        // The real transfer under the deterministic caps.
        session.engine.pager_policy.migration_ram_cap = Some(RAM_CAP);
        session.engine.pager_policy.migration_file_cap = Some(FILE_CAP);
        let seam = cache::pager::wht::far_pages(boundary) * cache::pager::wht::PAGE_ROWS;
        let mut shape = session
            .engine
            .device
            .prefix_shape(&session.engine.cache, boundary);
        shape.dense_rows = 0;
        let before_aux = session
            .engine
            .device
            .capture_prefix_at(&session.engine.cache, shape)?;
        let before_recent = recent_words(&session, seam)?;
        let migrated_at = Instant::now();
        session.engine.prepare_range(boundary, boundary + 1)?;
        let migration_s = migrated_at.elapsed().as_secs_f64();
        assert!(before_aux.exact_words(
            &session
                .engine
                .device
                .capture_prefix_at(&session.engine.cache, shape)?
        ));
        assert_eq!(before_recent, recent_words(&session, seam)?);
        let pool = session
            .engine
            .pager
            .as_ref()
            .expect("sparse pager after crossing")
            .wht
            .as_ref()
            .expect("WHT pool after crossing");
        assert!(pool.recent.is_some(), "recent tier missing after migration");
        let [ram, file] = pool.backing_bytes();
        assert!(
            ram + file > 0,
            "cold backing empty: import was not seeded cold"
        );
        for slot in 0..N_SLOT {
            let expected = if session.engine.cache.is_full(slot) {
                seam
            } else {
                0
            };
            assert_eq!(
                pool.visits[slot].rows, expected,
                "slot {slot} import did not match the committed rows"
            );
        }
        // No replay and no model work: position, pending token and tape untouched.
        assert_eq!(session.pos, boundary);
        assert_eq!(session.pending, Some(tk.eos));
        let migrated = pool_record(&session)?;
        writeln!(
            output,
            "{}",
            json!({"row": "migrated", "pool": migrated, "elapsed_s":migration_s,
            "untouched_aux_and_recent":true, "recent_first":seam, "before":state,
            "after":committed_state(&session)})
        )?;
        output.flush()?;
    }

    // The fixture's own EOS+34 follow-up, through the pool when migrated.
    let arm = if candidate { "migrated" } else { "resident" };
    let follow_trace = turn(
        &mut session,
        &tk,
        &followup,
        &mut sampler,
        &mut output,
        json!({"row": "followup", "arm": arm}),
    )?;
    assert!(
        session.pending == Some(tk.eos),
        "follow-up did not end at native EOS"
    );
    if candidate {
        let pool = pool_record(&session)?;
        writeln!(output, "{}", json!({"row": "followup-pool", "pool": pool}))?;
        output.flush()?;
    }

    // Resident exact-policy control from the same captured boundary state.
    session.engine.pager_policy.auto_sparse = false;
    session.engine.pager_policy.contiguous_cap = None;
    session.engine.pager_policy.page_device_cap = None;
    session.engine.pager_policy.migration_ram_cap = None;
    session.engine.pager_policy.migration_file_cap = None;
    session.reset()?;
    session.engine.release_idle_kv()?;
    session.engine.reserve(boundary)?;
    session
        .engine
        .device
        .reserve_tokens(boundary + 1, session.engine.position_limit() + 1)?;
    session
        .engine
        .device
        .restore_prefix_state(&session.engine.cache, &boundary_state)?;
    session.pos = boundary;
    session.pending = Some(tk.eos);
    let control_trace = turn(
        &mut session,
        &tk,
        &followup,
        &mut sampler,
        &mut output,
        json!({"row": "resident-control"}),
    )?;
    assert!(
        session.pending == Some(tk.eos),
        "resident control did not end at native EOS"
    );
    if !candidate {
        // Same dense boundary, same seed: the exact policy must replay itself.
        assert_eq!(
            control_trace, follow_trace,
            "resident control diverged from the resident follow-up"
        );
    }
    writeln!(
        output,
        "{}",
        json!({
            "summary": {
                "archive_trace": archive_trace,
                "followup_trace": follow_trace,
                "control_trace": control_trace,
                "boundary": boundary,
            }
        })
    )?;
    Ok(())
}
