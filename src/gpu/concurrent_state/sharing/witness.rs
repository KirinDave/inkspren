use super::{fork, Engine, Live};
use crate::gpu::model::{EXT, HD, NKV, N_SLOT};
use crate::gpu::{reload, Guidance, InferenceSession, Profile, SessionKind, Tokenizer};
use crate::Result;
use serde_json::{json, Value};
use std::{
    env, fs,
    hash::{Hash, Hasher},
    io::Write,
    time::Instant,
};

const CAP: usize = 40;
const DROP_AFTER: usize = 4;

fn prefill(engine: &mut Engine, eos: u32, prefix: &[u32]) -> Result<Live> {
    let mut live = engine.new_live(prefix.len())?;
    engine.with_live(&mut live, eos, |s| -> Result<()> {
        s.prepare(prefix.len())?;
        let started = Instant::now();
        assert!(s.prefill_range(0, prefix, false, None::<&fn() -> bool>)?);
        s.commit_prefill(prefix.len(), prefix.len(), started);
        s.engine.device.stream.synchronize()?;
        assert!(s.engine.dense_covers(s.pos));
        Ok(())
    })?;
    Ok(live)
}

fn cold_step(
    engine: &mut Engine,
    live: &mut Live,
    eos: u32,
    id: u32,
    emit: bool,
    generation: bool,
) -> Result<()> {
    engine.with_live(live, eos, |s| {
        s.engine.set_tokens(s.pos, &[id])?;
        s.engine.step_inner(s.pos, id, emit, emit, generation)?;
        s.pos += 1;
        s.pending = if emit {
            Some(s.engine.next_token(s.pos)?)
        } else {
            None
        };
        Ok(())
    })
}

#[derive(Debug, Eq, PartialEq)]
struct PrivateState {
    kv: Vec<u16>,
    conv: Vec<u32>,
    tape: Vec<i32>,
}

impl PrivateState {
    fn bytes(&self) -> usize {
        self.kv.len() * 2 + (self.conv.len() + self.tape.len()) * 4
    }
}

fn state(engine: &Engine, live: &Live, seam: usize, compact: bool) -> Result<PrivateState> {
    let stream = &engine.device.stream;
    let mut kv = Vec::new();
    for slot in 0..N_SLOT {
        let ring = !live.cache.is_full(slot);
        let (k, v, cap) = live.cache.slot(slot);
        let cap = cap as usize;
        let start = if ring {
            seam.max(live.pos.saturating_sub(EXT))
        } else {
            seam
        };
        let len = live.pos - start;
        if len == 0 {
            continue;
        }
        let row = if ring {
            start % cap
        } else if compact {
            start - seam
        } else {
            start
        };
        let first = len.min(cap - row);
        let bank = live.buffers.history_bank(ring);
        for base in [k as usize, v as usize] {
            for head in 0..NKV {
                let base = base + head * cap * HD;
                let filled = kv.len();
                kv.resize(filled + len * HD, 0);
                stream.memcpy_dtoh(
                    &bank.slice(base + row * HD..base + (row + first) * HD),
                    &mut kv[filled..filled + first * HD],
                )?;
                if first < len {
                    stream.memcpy_dtoh(
                        &bank.slice(base..base + (len - first) * HD),
                        &mut kv[filled + first * HD..],
                    )?;
                }
            }
        }
    }
    Ok(PrivateState {
        kv,
        conv: stream
            .clone_dtoh(live.buffers.history_conv())?
            .into_iter()
            .map(f32::to_bits)
            .collect(),
        tape: stream.clone_dtoh(&live.buffers.history_tape().slice(..live.pos))?,
    })
}

fn fingerprint_master(engine: &Engine, live: &Live) -> Result<(u64, usize)> {
    let mut hash = std::hash::DefaultHasher::new();
    let mut bytes = 0;
    let mut host = vec![0u16; 1 << 19];
    for ring in [true, false] {
        let bank = live.buffers.history_bank(ring);
        for from in (0..bank.len()).step_by(host.len()) {
            let to = (from + host.len()).min(bank.len());
            let chunk = &mut host[..to - from];
            engine
                .device
                .stream
                .memcpy_dtoh(&bank.slice(from..to), chunk)?;
            chunk.hash(&mut hash);
            bytes += chunk.len() * 2;
        }
    }
    Ok((hash.finish(), bytes))
}

fn device_free(engine: &Engine) -> Result<[usize; 2]> {
    engine.device.stream.synchronize()?;
    let free = engine.device.cache_headroom(0)?;
    Ok([free.hip_free, free.pci_free])
}

fn compare_state(actual: &PrivateState, expected: &PrivateState) {
    assert!(
        actual.kv == expected.kv,
        "private K/V differs from the cold branch"
    );
    assert!(
        actual.conv == expected.conv,
        "private convolution differs from the cold branch"
    );
    assert_eq!(actual.tape, expected.tape);
}

fn mark(log: &mut fs::File, row: Value) -> Result<()> {
    serde_json::to_writer(&mut *log, &row)?;
    writeln!(log)?;
    log.flush()?;
    Ok(())
}

struct Reference {
    head: Vec<u32>,
    selected: Vec<u32>,
    state: PrivateState,
    bytes: usize,
}

fn cold(
    engine: &mut Engine,
    eos: u32,
    prefix: &[u32],
    suffix: &[u32],
    cap: usize,
) -> Result<Reference> {
    let mut live = prefill(engine, eos, prefix)?;
    for (i, &id) in suffix.iter().enumerate() {
        cold_step(engine, &mut live, eos, id, i + 1 == suffix.len(), false)?;
    }
    let head = engine.logits()?.into_iter().map(f32::to_bits).collect();
    let mut selected = Vec::new();
    for i in 0..cap {
        let id = live.pending.unwrap();
        selected.push(id);
        if id == eos || i + 1 == cap {
            break;
        }
        cold_step(engine, &mut live, eos, id, true, true)?;
    }
    Ok(Reference {
        head,
        selected,
        state: state(engine, &live, prefix.len(), false)?,
        bytes: live.buffers.bytes(),
    })
}

#[test]
#[ignore = "requires a serial guarded native IQ3 Fast/Hidden GPU slot"]
fn native_hidden_two_live_exact_fork() -> Result<()> {
    let mut engine = Engine::load_with_prefill(
        &env::var("INK_TEST_MODEL")?,
        4096,
        0,
        SessionKind::Command,
        Guidance::Hidden,
        Profile::Fast,
        reload::Placement::Untracked,
    )?;
    assert_eq!(engine.guidance(), Guidance::Hidden);
    engine.device.enter_sequence_mode()?;
    engine.device.serve_graphs_enabled(false);
    let tk = Tokenizer::load(&engine.model.g);
    let fixture: [String; 3] =
        serde_json::from_slice(&fs::read(env::var("INK_TEST_SHARED_INPUT")?)?)?;
    let [prefix, a, b] = fixture.map(|x| tk.encode(&x, false));
    assert!(prefix.len() > EXT && !a.is_empty() && !b.is_empty() && a != b);
    let mut log = fs::File::create(env::var("INK_TEST_SHARED_OUTPUT")?)?;
    let ref_a = cold(&mut engine, tk.eos, &prefix, &a, DROP_AFTER)?;
    let ref_b = cold(&mut engine, tk.eos, &prefix, &b, CAP)?;
    assert!(ref_a.selected.len() == DROP_AFTER && ref_b.selected.len() > DROP_AFTER);
    mark(
        &mut log,
        json!({"event":"controls", "retained":prefix.len(), "fresh":[a.len(),b.len()],
        "dense_final_bytes":[ref_a.bytes,ref_b.bytes], "reference_selected":[&ref_a.selected,&ref_b.selected]}),
    )?;
    let before_seed = device_free(&engine)?;
    let seed = prefill(&mut engine, tk.eos, &prefix)?;
    let seed_free = device_free(&engine)?;
    let (before_hash, hash_bytes) = fingerprint_master(&engine, &seed)?;
    let master_bytes = seed.buffers.bytes();
    let [mut branch_a, mut branch_b] = fork(
        &engine,
        seed,
        &prefix,
        [a.len() + CAP, b.len() + CAP],
        512 << 20,
    )?;
    let weak = std::sync::Arc::downgrade(&branch_a.master);
    assert!(std::sync::Arc::ptr_eq(&branch_a.master, &branch_b.master));
    assert_eq!(weak.strong_count(), 2);
    let a_bytes = branch_a.live.buffers.bytes();
    let b_bytes = branch_b.live.buffers.bytes();
    let seed_d2d = [branch_a.seed_d2d, branch_b.seed_d2d];
    mark(
        &mut log,
        json!({"event":"fork", "master_bytes":master_bytes, "private_bytes":[a_bytes,b_bytes],
        "seeding_h2d_bytes":0,"seeding_d2d_bytes":seed_d2d,"seeding_kv_copy_bytes":0,"authority_d2h_bytes":prefix.len()*4,
        "master_refs":weak.strong_count(), "master_kv_probe_d2h_bytes":hash_bytes,
        "free_bytes_hip_pci":{"before_seed":before_seed,"with_seed":seed_free,"both_live":device_free(&engine)?}}),
    )?;
    for i in 0..a.len().max(b.len()) {
        for (ids, branch, reference) in [(&a, &mut branch_a, &ref_a), (&b, &mut branch_b, &ref_b)] {
            let Some(&id) = ids.get(i) else {
                continue;
            };
            let emit = i + 1 == ids.len();
            branch.step(&mut engine, tk.eos, id, emit, false)?;
            if emit {
                let head = engine.logits()?;
                assert_eq!(head.len(), reference.head.len());
                assert!(head
                    .iter()
                    .zip(&reference.head)
                    .all(|(a, b)| a.to_bits() == *b));
            }
        }
    }
    let mut selection = [Vec::new(), Vec::new()];
    for i in 0..DROP_AFTER {
        for (n, branch, reference) in [(0, &mut branch_a, &ref_a), (1, &mut branch_b, &ref_b)] {
            let id = branch.live.pending.unwrap();
            assert_eq!(id, reference.selected[i]);
            selection[n].push(id);
            // A is cancelled with the final selected ID pending, as in its matched capped control.
            if n == 1 || i + 1 != DROP_AFTER {
                assert_ne!(id, tk.eos);
                branch.step(&mut engine, tk.eos, id, true, true)?;
            }
        }
    }
    let a_state = state(&engine, &branch_a.live, prefix.len(), true)?;
    compare_state(&a_state, &ref_a.state);
    let before_drop_a = device_free(&engine)?;
    drop(branch_a);
    let after_drop_a = device_free(&engine)?;
    assert_eq!(weak.strong_count(), 1);
    mark(
        &mut log,
        json!({"event":"drop-a", "freed_private_bytes":a_bytes, "master_refs":1,
        "compared_kv_words":a_state.kv.len(), "compared_cs_words":a_state.conv.len(),"compared_tape_ids":a_state.tape.len(),
        "tail_verify_d2h_bytes":a_state.bytes(), "selected":selection[0],
        "free_bytes_hip_pci":{"before":before_drop_a,"after":after_drop_a}}),
    )?;
    for i in DROP_AFTER..CAP {
        let id = branch_b.live.pending.unwrap();
        assert_eq!(id, ref_b.selected[i]);
        selection[1].push(id);
        if id == tk.eos || i + 1 == CAP {
            break;
        }
        branch_b.step(&mut engine, tk.eos, id, true, true)?;
    }
    let b_state = state(&engine, &branch_b.live, prefix.len(), true)?;
    compare_state(&b_state, &ref_b.state);
    assert_eq!(selection, [ref_a.selected, ref_b.selected]);
    let (after_hash, after_bytes) = fingerprint_master(&engine, &branch_b.master.seed)?;
    assert_eq!((after_hash, after_bytes), (before_hash, hash_bytes));
    let generation_forwards = [selection[0].len() - 1, selection[1].len() - 1];
    let private_rows = [
        a.len() + generation_forwards[0],
        b.len() + generation_forwards[1],
    ];
    let before_drop_b = device_free(&engine)?;
    drop(branch_b);
    let after_drop_b = device_free(&engine)?;
    assert!(weak.upgrade().is_none());
    mark(
        &mut log,
        json!({"event":"complete", "guidance":"hidden", "profile":"fast", "exact_head_words":[ref_a.head.len(),ref_b.head.len()],
        "exact_tapes":true,"selected":selection,"eos":[selection[0].last()==Some(&tk.eos),selection[1].last()==Some(&tk.eos)],
        "forwards_b_after_drop_a":selection[1].len()-DROP_AFTER-1,"freed_private_b_and_master_bytes":b_bytes+master_bytes,
        "master_refs":0, "master_kv_digest_identical":true,"master_kv_probe_d2h_bytes":after_bytes,
        "compared_kv_words":b_state.kv.len(),"compared_cs_words":b_state.conv.len(),"compared_tape_ids":b_state.tape.len(),
        "tail_verify_d2h_bytes":b_state.bytes(), "private_tail_kv_writes_bytes":private_rows.map(|n| n*N_SLOT*2*NKV*HD*2),
        "free_bytes_hip_pci":{"before":before_drop_b,"after":after_drop_b}}),
    )?;
    Ok(())
}
