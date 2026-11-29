use super::{
    super::{cache::Encoding, concurrent_state::Live, Engine, Result},
    prefix,
};
use crate::serve::{cache_control::Ttl, prefix::PrefixAccess, tools::Turn, Request};
use std::{
    fs::OpenOptions,
    io::{self, Read},
    os::unix::fs::{MetadataExt, OpenOptionsExt},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

const MAX_FILES: usize = 8;
const MAX_SOURCE_BYTES: usize = 256 * 1024;
const MIN_BODY_ROWS: usize = 512;
const MAX_PACK_ROWS: usize = 4096;

#[derive(Clone, Copy)]
pub(super) struct Body {
    pub turn: usize,
    pub start: usize,
    pub end: usize,
}

impl Body {
    pub(super) fn contains_cut(self, start: usize, cut: usize) -> bool {
        self.start == start && start < cut && cut <= self.end
    }
}

#[derive(Default)]
pub(super) struct ApprovedFiles(Vec<String>);

impl ApprovedFiles {
    pub(super) fn load(paths: &[PathBuf]) -> io::Result<Self> {
        if paths.len() > MAX_FILES {
            return Err(io::Error::other(
                "too many --tool-prefix-file arguments (maximum 8)",
            ));
        }
        paths
            .iter()
            .map(|path| snapshot(path))
            .collect::<io::Result<_>>()
            .map(Self)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(super) fn schedule(
        &self,
        request: &Request,
        bodies: &[Body],
        tokens: &[u32],
        cache_boundary: usize,
        width: usize,
    ) -> Option<Plan> {
        if self.is_empty() || request.prefix_access == PrefixAccess::Cold {
            return None;
        }
        bodies.iter().rev().find_map(|body| {
            let Turn::Result {
                text,
                is_error: false,
                ..
            } = &request.messages[body.turn]
            else {
                return None;
            };
            let cuts = cuts(*body, cache_boundary.min(tokens.len() - 1), width)?;
            if !self.0.iter().any(|file| file.starts_with(text)) {
                return None;
            }
            Some(Plan {
                tokens: tokens[..*cuts.last().unwrap()].into(),
                start: body.start,
                cuts,
                ttl: None,
            })
        })
    }
}

pub(super) struct Plan {
    pub tokens: Box<[u32]>,
    pub start: usize,
    pub cuts: Vec<usize>,
    pub ttl: Option<Ttl>,
}

pub(super) fn supported(engine: &Engine) -> bool {
    engine.prefill.is_fast()
        && engine.prefill_width <= 256
        && engine.device.uses_native_iq3_prefill()
        && !engine.model.uses_mixed_iq()
        && engine.device.weight_report().2 == 0
        && engine.cache.encoding() == Encoding::Fp16
        && engine.device.patch_plan().is_empty()
        && !tool_prefix_imsa(engine)
}

#[cfg(any(feature = "rocm", feature = "cuda"))]
fn tool_prefix_imsa(engine: &Engine) -> bool {
    engine.device.has_imsa()
}

#[cfg(not(any(feature = "rocm", feature = "cuda")))]
fn tool_prefix_imsa(_: &Engine) -> bool {
    false
}

pub(super) struct Pack {
    plan: Plan,
    live: Live,
    next: usize,
    prefill: Duration,
}

impl Pack {
    pub(super) fn new(engine: &Engine, plan: Plan) -> Result<Self> {
        let live = engine.new_live(plan.tokens.len())?;
        Ok(Self {
            plan,
            live,
            next: 0,
            prefill: Duration::ZERO,
        })
    }

    pub(super) fn extent(&self) -> usize {
        self.plan.tokens.len()
    }

    /// Returns true if more work remains. Unlike request prefill, never emit or
    /// sample: the next request supplies its actual suffix and its own sampler.
    pub(super) fn advance(
        &mut self,
        engine: &mut Engine,
        cache: &mut prefix::Cache,
        eos: u32,
        now: Duration,
    ) -> Result<bool> {
        let cut = self.plan.cuts[self.next];
        let started = Instant::now();
        if self.live.pos == cut {
            let saved = engine.with_live(&mut self.live, eos, |session| {
                prefix::pack_cut(
                    session,
                    cache,
                    &self.plan.tokens[..cut],
                    self.plan.start,
                    self.plan.ttl,
                    now,
                )
            })?;
            eprintln!("[tool-prefix] event=prepared kind=exact cut={cut} body_rows={} saved={} prefill_us={} capture_us={}",
                cut - self.plan.start, usize::from(saved), self.prefill.as_micros(), started.elapsed().as_micros());
            self.next += 1;
            return Ok(self.next != self.plan.cuts.len());
        }
        let extent = self.extent();
        engine.with_live(&mut self.live, eos, |session| -> Result<()> {
            if session.pos == 0 {
                session.engine.reserve(extent)?;
            }
            if session.engine.pager.is_some() {
                return Err("tool prefix preparation requires dense placement".into());
            }
            let start = session.pos;
            let engine = &mut session.engine;
            let wide = engine.try_wide_prefill(cut, cut - start, true)?;
            let (_, width) = engine.device.prefill_geometry(engine.arena, engine.prefill_width);
            let end = (start + width).min(cut);
            let result = engine.prefill_range(
                start,
                &self.plan.tokens[start..end],
                false,
                Some(&|| false),
                None,
            );
            if let Err(error) = &result {
                super::quantum::fail_if_context_lost(error.as_ref());
            }
            // Wide scratch is shared; retire it before yielding to foreground admission.
            if wide {
                engine.device.finish_wide_prefill(engine.arena, false)?;
            }
            result?;
            session.pos = end;
            Ok(())
        })?;
        self.prefill += started.elapsed();
        Ok(true)
    }
}

fn cuts(body: Body, cache_boundary: usize, width: usize) -> Option<Vec<usize>> {
    let low = (body.start + MIN_BODY_ROWS).next_multiple_of(width);
    let high = body.end.min(cache_boundary).min(MAX_PACK_ROWS) / width * width;
    if low > high {
        return None;
    }
    let mut cuts = vec![low];
    if high - low >= MIN_BODY_ROWS {
        cuts.push(high);
    }
    Some(cuts)
}

fn snapshot(path: &Path) -> io::Result<String> {
    // Only explicit operator arguments reach open. Never follow a final symlink
    // or block on a FIFO while checking file type.
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_NOCTTY)
        .open(path)?;
    let before = file.metadata()?;
    if !before.is_file() || before.len() > MAX_SOURCE_BYTES as u64 {
        return Err(io::Error::other(
            "tool prefix source must be a regular file of at most 256 KiB",
        ));
    }
    let mut text = String::new();
    (&file)
        .take(MAX_SOURCE_BYTES as u64 + 1)
        .read_to_string(&mut text)?;
    let after = file.metadata()?;
    let generation = |m: &std::fs::Metadata| {
        (
            m.len(),
            m.mtime(),
            m.mtime_nsec(),
            m.ctime(),
            m.ctime_nsec(),
        )
    };
    if text.len() as u64 != before.len() || generation(&before) != generation(&after) {
        return Err(io::Error::other("tool prefix source changed while reading"));
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::device::Device;
    use crate::gpu::{Engine, Guidance, Profile, SessionKind, reload};
    #[test]
    #[ignore = "requires a real backend, INK_TEST_MODEL and INK_TEST_IMSA"]
    fn adapter_changes_eligibility() -> crate::gpu::Result<()> {
        let path = std::env::var("INK_TEST_MODEL")?;
        let adapter = std::env::var("INK_TEST_IMSA")?;
        let mut engine = Engine::load_encoded(&path, 256, 0, SessionKind::Command,
            Guidance::Hidden, Profile::Fast, reload::Placement::Untracked,
            crate::gpu::cache::Encoding::Fp16)?;
        assert!(!tool_prefix_imsa(&engine));
        let raw = inkspren::multistream_imsa::Adapter::parse(std::fs::read(adapter)?)?;
        engine.device.attach_imsa_raw(&engine.model, "fixture".into(), raw)?;
        assert!(tool_prefix_imsa(&engine));
        engine.device.set_patch_plan(&engine.model, inkspren::implant::PatchPlan::default())?;
        assert!(!tool_prefix_imsa(&engine));
        Ok(())
    }

    use super::*;

    #[test]
    fn approved_files_do_not_follow_a_replaced_source() {
        use std::{fs, os::unix::fs::symlink};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("source");
        fs::write(&path, "original\n").unwrap();
        let approved = ApprovedFiles::load(&[path.clone()]).unwrap();
        fs::write(&path, "changed\n").unwrap();
        assert_eq!(approved.0, ["original\n"]);
        assert!(snapshot(dir.path()).is_err());
        let link = dir.path().join("link");
        symlink(&path, &link).unwrap();
        assert!(snapshot(&link).is_err());
        fs::write(&path, vec![b'x'; MAX_SOURCE_BYTES + 1]).unwrap();
        assert!(snapshot(&path).is_err());
    }

    #[test]
    fn anchors_are_bounded_by_actual_body_and_marks() {
        let body = Body {
            turn: 0,
            start: 97,
            end: 1801,
        };
        assert_eq!(cuts(body, 1500, 256), Some(vec![768, 1280]));
        assert_eq!(cuts(body, 800, 256), Some(vec![768]));
        assert_eq!(cuts(body, 767, 256), None);
        assert!(!body.contains_cut(98, 768));
        assert!(Body { end: 800, ..body }.contains_cut(97, 768));
        assert!(!Body { end: 767, ..body }.contains_cut(97, 768));
    }
}
