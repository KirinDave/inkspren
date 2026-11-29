use super::cache::Encoding;
use super::concurrent_state::sharing::{Limits, Side};
use super::{driver, reload, Engine, Guidance, Profile, SessionKind, Tokenizer};
use crate::renderer::Renderer;
use crate::Result;
use serde_json::{json, Value};
use std::{
    fs::File,
    io::{self, Read, Write},
    num::NonZeroUsize,
};

use facet::Facet;
use figue as args;
use std::path::PathBuf;

const MAX_PLAN: usize = 512 << 10;

struct BranchPlan<'a> {
    suffix: &'a str,
    rows: NonZeroUsize,
    decisions: NonZeroUsize,
}

impl BranchPlan<'_> {
    fn check_suffix(&self, tokens: usize) -> Result<()> {
        if tokens
            .checked_add(self.decisions.get() - 1)
            .is_none_or(|required| required > self.rows.get())
        {
            return Err(
                "fork suffix and generation do not fit the branch's private tail_rows".into(),
            );
        }
        Ok(())
    }
}

struct Plan<'a> {
    prefix: &'a str,
    branches: [BranchPlan<'a>; 2],
    budget: NonZeroUsize,
}

fn is_object(value: &Value, keys: &[&str]) -> bool {
    value
        .as_object()
        .is_some_and(|o| o.len() == keys.len() && keys.iter().all(|key| o.contains_key(*key)))
}

fn positive(value: &Value) -> Option<NonZeroUsize> {
    usize::try_from(value.as_u64()?)
        .ok()
        .and_then(NonZeroUsize::new)
}

fn plan(value: &Value) -> Result<Plan<'_>> {
    if !is_object(value, &["prefix", "branches", "device_mib"]) {
        return Err("fork plan needs exactly prefix, branches, and device_mib".into());
    }
    let prefix = value["prefix"]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or("fork prefix must be a nonempty string")?;
    let budget = positive(&value["device_mib"])
        .and_then(|mib| mib.get().checked_mul(1 << 20))
        .and_then(NonZeroUsize::new)
        .ok_or("fork device_mib must be a positive representable budget")?;
    let [a, b] = value["branches"]
        .as_array()
        .map(Vec::as_slice)
        .ok_or("fork plan needs two branches")?
    else {
        return Err("fork plan needs two branches".into());
    };
    fn parse_branch(v: &Value) -> Result<BranchPlan<'_>> {
        if !is_object(v, &["suffix", "tail_rows", "max_tokens"]) {
            return Err("fork branch needs exactly suffix, tail_rows, and max_tokens".into());
        }
        let suffix = v["suffix"]
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or("fork suffix must be a nonempty string")?;
        let rows = positive(&v["tail_rows"]).ok_or("fork tail_rows must be a positive integer")?;
        let decisions = positive(&v["max_tokens"])
            .filter(|n| *n <= rows)
            .ok_or("fork max_tokens must be positive and no greater than tail_rows")?;
        Ok(BranchPlan {
            suffix,
            rows,
            decisions,
        })
    }
    Ok(Plan {
        prefix,
        branches: [parse_branch(a)?, parse_branch(b)?],
        budget,
    })
}

fn canonical_suffix(
    tk: &Tokenizer,
    prefix: &str,
    prefix_ids: &[u32],
    suffix: &str,
) -> Result<Vec<u32>> {
    let combined = tk.encode(&[prefix, suffix].concat(), false);
    let ids = combined.strip_prefix(prefix_ids).filter(|ids| !ids.is_empty())
        .ok_or("fork suffix changes the canonical shared token boundary; move the boundary or add a separator")?;
    Ok(ids.to_vec())
}

/// `inkspren fork-exact`: two greedy local continuations from one branch plan, no service.
#[derive(Clone, Debug, Facet)]
pub(crate) struct ForkExactArgs {
    /// Path to a native ROCm IQ3 model (runs in Fast/Hidden FP16 mode).
    #[facet(args::named, args::short = 'm')]
    pub(crate) model: PathBuf,
    /// Path to the branch plan JSON file (up to 512 KiB; see README.md for the schema).
    #[facet(args::named)]
    pub(crate) plan: PathBuf,
}

pub(crate) fn run(args: ForkExactArgs) -> Result<()> {
    let model = args.model.to_str().ok_or("model path must be valid UTF-8")?;
    let mut data = Vec::new();
    File::open(&args.plan)?
        .take(MAX_PLAN as u64 + 1)
        .read_to_end(&mut data)?;
    if data.len() > MAX_PLAN {
        return Err("fork plan exceeds 512 KiB".into());
    }
    let value: Value = serde_json::from_slice(&data)?;
    let config = plan(&value)?;
    let mut engine = Engine::load_encoded(
        model,
        None,
        driver::device_ordinal()?,
        SessionKind::Command,
        Guidance::Hidden,
        Profile::Fast,
        reload::Placement::Untracked,
        Encoding::Fp16,
    )?;
    let tk = Tokenizer::load(&engine.model.g);
    let prefix = tk.encode(config.prefix, false);
    let tails = [
        canonical_suffix(&tk, config.prefix, &prefix, config.branches[0].suffix)?,
        canonical_suffix(&tk, config.prefix, &prefix, config.branches[1].suffix)?,
    ];
    for (ids, spec) in tails.iter().zip(&config.branches) {
        spec.check_suffix(ids.len())?;
    }
    let limits = Limits {
        tail_rows: config.branches.each_ref().map(|b| b.rows),
        device_bytes: config.budget,
    };
    let mut fork = engine.fork_exact(&prefix, tk.eos, limits)?;
    for (side, ids) in Side::BOTH.into_iter().zip(&tails) {
        fork.start(side, ids)?;
    }
    let mut ids: [Vec<u32>; 2] = std::array::from_fn(|_| Vec::new());
    let mut done = [false; 2];
    while !done.iter().all(|&x| x) {
        for side in Side::BOTH {
            let i = side as usize;
            if done[i] {
                continue;
            }
            let next = fork.selected(side)?;
            ids[i].push(next);
            done[i] = next == tk.eos || ids[i].len() == config.branches[i].decisions.get();
            if done[i] {
                fork.retire(side);
            } else {
                fork.advance(side)?;
            }
        }
    }
    let rows = ids.map(|tape| {
        let mut renderer = Renderer::new(false,false);
        let mut bytes = Vec::new();
        for &id in &tape { renderer.push(&tk,id,&mut bytes); }
        renderer.end(&mut bytes);
        json!({"text":String::from_utf8_lossy(&bytes),"tokens":tape,"eos":tape.last()==Some(&tk.eos)})
    });
    let mut out = io::stdout().lock();
    serde_json::to_writer(&mut out, &json!({"retained":prefix.len(),"branches": rows}))?;
    writeln!(out)?;
    Ok(())
}

#[cfg(test)]
#[test]
fn local_fork_plan_requires_two_explicit_bounded_branches() {
    let valid = json!({"prefix":"register

","device_mib":512,"branches":[
        {"suffix":"Question A", "tail_rows":32,"max_tokens":4},
        {"suffix":"Question B", "tail_rows":80,"max_tokens":40},
    ]});
    assert_eq!(plan(&valid).unwrap().branches[1].decisions.get(), 40);
    let mut long = valid.clone();
    long["branches"][1]["tail_rows"] = json!(65_536);
    long["branches"][1]["max_tokens"] = json!(40_000);
    let long = plan(&long).unwrap();
    let branch = &long.branches[1];
    assert_eq!(branch.rows.get(), 65_536);
    branch.check_suffix(25_537).unwrap();
    assert!(branch.check_suffix(25_538).is_err());
    assert!(branch.check_suffix(usize::MAX).is_err());
    for (index, key, bad) in [
        (0, "tail_rows", json!(0)),
        (1, "max_tokens", json!(81)),
        (0, "suffix", json!("")),
    ] {
        let mut input = valid.clone();
        input["branches"][index][key] = bad;
        assert!(plan(&input).is_err());
    }
    let mut input = valid;
    input["device_mib"] = json!(0);
    assert!(plan(&input).is_err());
}

#[cfg(test)]
#[test]
#[ignore = "reads the pinned GGUF tokenizer and fork plan but does not access any GPU"]
fn local_fork_plan_canonical_real_model_seams() -> Result<()> {
    let g = crate::gguf::Gguf::open(&std::env::var("INK_TEST_MODEL")?)?;
    let tk = Tokenizer::load(&g);
    let value: Value = serde_json::from_reader(File::open(std::env::var("INK_TEST_FORK_PLAN")?)?)?;
    let config = plan(&value)?;
    let prefix = tk.encode(config.prefix, false);
    let lengths = config.branches.each_ref().map(|branch| -> Result<usize> {
        let tail = canonical_suffix(&tk, config.prefix, &prefix, branch.suffix)?;
        branch.check_suffix(tail.len())?;
        assert_eq!(tail, tk.encode(branch.suffix, false));
        Ok(tail.len())
    });
    let [a, b] = lengths;
    println!("{} prefix IDs, {} / {} fresh IDs", prefix.len(), a?, b?);

    let long = "Ledger entry.\n\n".repeat(12_000) + config.prefix;
    let prefix = tk.encode(&long, false);
    assert!(prefix.len() > 32_768);
    for branch in &config.branches {
        let tail = canonical_suffix(&tk, &long, &prefix, branch.suffix)?;
        branch.check_suffix(tail.len())?;
        assert_eq!(tail, tk.encode(branch.suffix, false));
    }
    println!("{} prefix IDs at the same canonical seams", prefix.len());
    Ok(())
}
