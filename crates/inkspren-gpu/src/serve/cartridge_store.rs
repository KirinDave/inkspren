//! Pre-indexed `.ikv` cartridge store and token-span matcher for `inkspren serve`.
//!
//! Indexes `.ikv` files by 32-token stride-16 anchors so `Phase::Prefill` can
//! recognize both whole-file/prefix documents and mid-turn tool-result slices
//! (from `cat`, `sed`, `head`, `tail`, etc.) inside any uncached suffix, and
//! splice their precomputed KV rows directly into the live cache.

use inkspren_core::ikv::MountedIkv;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

const ANCHOR_LEN: usize = 32;
const ANCHOR_STRIDE: usize = 16;

pub(super) struct Entry {
    pub(super) name: String,
    pub(super) file_name: String,
    pub(super) cart: MountedIkv,
    pub(super) tokens: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Splice {
    pub(super) dst: Range<usize>,
    pub(super) cart_idx: usize,
    pub(super) src: Range<usize>,
    pub(super) is_eof: bool,
}

type CartridgeFingerprint = Vec<(PathBuf, u64, Option<SystemTime>)>;

pub(super) struct CartridgeStore {
    dirs: Vec<PathBuf>,
    model_vocab: usize,
    fingerprint: CartridgeFingerprint,
    entries: Vec<Entry>,
    anchors: FxHashMap<u64, SmallVec<[(u32, u32); 2]>>,
    min_tokens: usize,
    warm_tail: usize,
}

impl Default for CartridgeStore {
    fn default() -> Self {
        Self {
            dirs: Vec::new(),
            model_vocab: 0,
            fingerprint: Vec::new(),
            entries: Vec::new(),
            anchors: FxHashMap::default(),
            min_tokens: 128,
            warm_tail: 0,
        }
    }
}

fn hash_tokens(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

fn collect_ikv_paths(path: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    if path.is_file() {
        if path.extension().and_then(|s| s.to_str()) == Some("ikv") {
            out.push(path.to_path_buf());
        }
        return Ok(());
    }
    if path.is_dir() {
        let mut items: Vec<PathBuf> = std::fs::read_dir(path)?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .collect();
        items.sort();
        for item in items {
            collect_ikv_paths(&item, out)?;
        }
    }
    Ok(())
}

fn scan_fingerprint(dirs: &[PathBuf]) -> crate::Result<CartridgeFingerprint> {
    let mut paths = Vec::new();
    for dir in dirs {
        collect_ikv_paths(dir, &mut paths).map_err(|e| {
            inkspren_core::CoreError::io_context("scan cartridge directory", dir, e)
        })?;
    }
    paths.sort();
    paths.dedup();
    let mut fp = Vec::with_capacity(paths.len());
    for path in paths {
        let meta = std::fs::metadata(&path).map_err(|e| {
            inkspren_core::CoreError::io_context("stat cartridge file", &path, e)
        })?;
        fp.push((path, meta.len(), meta.modified().ok()));
    }
    Ok(fp)
}

impl CartridgeStore {
    pub(super) fn load(
        dirs: &[PathBuf],
        min_tokens: usize,
        warm_tail: usize,
        model_vocab: usize,
    ) -> crate::Result<Self> {
        let min_tokens = min_tokens.max(ANCHOR_LEN);
        if dirs.is_empty() {
            return Ok(Self {
                dirs: Vec::new(),
                model_vocab,
                fingerprint: Vec::new(),
                entries: Vec::new(),
                anchors: FxHashMap::default(),
                min_tokens,
                warm_tail,
            });
        }
        let fingerprint = scan_fingerprint(dirs)?;

        let mut store = Self {
            dirs: dirs.to_vec(),
            model_vocab,
            fingerprint: fingerprint.clone(),
            entries: Vec::new(),
            anchors: FxHashMap::default(),
            min_tokens,
            warm_tail,
        };
        let mut total_tokens: usize = 0;
        let mut skipped_vocab: usize = 0;
        let mut skipped_short: usize = 0;

        for (path, _, _) in &fingerprint {
            let p_str = path.to_string_lossy().to_string();
            let cart = MountedIkv::open(&p_str)?;
            if cart.header.model_vocab as usize != model_vocab {
                skipped_vocab += 1;
                continue;
            }
            let tokens = cart.read_all_tokens()?;
            if tokens.len() < min_tokens {
                skipped_short += 1;
                continue;
            }
            let file_name = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("cartridge.ikv")
                .to_string();
            let name = if !cart.header.source_name.is_empty() {
                cart.header.source_name.clone()
            } else {
                file_name.clone()
            };
            total_tokens += tokens.len();
            store.push_entry(Entry { name, file_name, cart, tokens });
        }
        eprintln!(
            "[cartridge-serve] event=index entries={} total_tokens={} anchors={} min_tokens={} warm_tail={} skipped_vocab={} skipped_short={}",
            store.entries.len(),
            total_tokens,
            store.anchors.len(),
            store.min_tokens,
            store.warm_tail,
            skipped_vocab,
            skipped_short
        );
        Ok(store)
    }

    /// Check configured `--cartridge-dir` paths for added, removed, or modified `.ikv` files
    /// (by path, byte length, and mtime) and reload the index if anything changed.
    ///
    /// Callers must ensure no in-flight request holds pending `Splice` indices referencing
    /// `self.entries` before invoking this method.
    pub(super) fn refresh_if_changed(&mut self) -> crate::Result<bool> {
        if self.dirs.is_empty() {
            return Ok(false);
        }
        let next_fp = scan_fingerprint(&self.dirs)?;
        if next_fp == self.fingerprint {
            return Ok(false);
        }
        let reloaded = Self::load(&self.dirs, self.min_tokens, self.warm_tail, self.model_vocab)?;
        eprintln!(
            "[cartridge-serve] event=refresh entries={} anchors={}",
            reloaded.entries.len(),
            reloaded.anchors.len(),
        );
        *self = reloaded;
        Ok(true)
    }

    fn push_entry(&mut self, entry: Entry) {
        let idx = self.entries.len() as u32;
        let n = entry.tokens.len();
        let mut off = 0usize;
        while off + ANCHOR_LEN <= n {
            let h = hash_tokens(&entry.tokens[off..off + ANCHOR_LEN]);
            let bucket = self.anchors.entry(h).or_default();
            if bucket.len() < 8 {
                bucket.push((idx, off as u32));
            }
            off += ANCHOR_STRIDE;
        }
        self.entries.push(entry);
    }

    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(super) fn entry(&self, idx: usize) -> &Entry {
        &self.entries[idx]
    }

    /// Resolve a cartridge by exact filename (e.g. `profile.ikv`), stem (`profile`),
    /// or `source_name` inside the loaded `CartridgeStore`.
    pub(super) fn find_by_name(&self, query: &str) -> Option<&Entry> {
        let stem = query.strip_suffix(".ikv").unwrap_or(query);
        self.entries.iter().find(|e| {
            e.file_name == query
                || e.name == query
                || e.file_name.strip_suffix(".ikv") == Some(stem)
                || e.name.strip_suffix(".ikv") == Some(stem)
        })
    }

    /// Find non-overlapping cartridge splices inside `tokens[start..end]`.
    pub(super) fn plan_splices(&self, tokens: &[u32], start: usize, end: usize) -> Vec<Splice> {
        let mut out = Vec::new();
        if self.entries.is_empty() || end <= start || end - start < self.min_tokens {
            return out;
        }
        let mut cursor = start;
        let mut pos = start;
        while pos + ANCHOR_LEN <= end {
            let h = hash_tokens(&tokens[pos..pos + ANCHOR_LEN]);
            if let Some(cands) = self.anchors.get(&h) {
                let mut best: Option<(usize, usize, usize, usize, usize)> = None;
                for &(cart_idx_u32, src_off_u32) in cands {
                    let ci = cart_idx_u32 as usize;
                    let src_anchor = src_off_u32 as usize;
                    let ctoks = &self.entries[ci].tokens;
                    if ctoks[src_anchor..src_anchor + ANCHOR_LEN]
                        != tokens[pos..pos + ANCHOR_LEN]
                    {
                        continue;
                    }
                    let mut p = pos;
                    let mut s = src_anchor;
                    while p > cursor && s > 0 && tokens[p - 1] == ctoks[s - 1] {
                        p -= 1;
                        s -= 1;
                    }
                    let mut q = pos + ANCHOR_LEN;
                    let mut t = src_anchor + ANCHOR_LEN;
                    while q < end && t < ctoks.len() && tokens[q] == ctoks[t] {
                        q += 1;
                        t += 1;
                    }
                    let len = q - p;
                    if len >= self.min_tokens && best.is_none_or(|b| len > b.1 - b.0) {
                        best = Some((p, q, ci, s, t));
                    }
                }
                if let Some((p, mut q, ci, s, mut t)) = best {
                    if self.warm_tail > 0 && q - p > self.warm_tail {
                        q -= self.warm_tail;
                        t -= self.warm_tail;
                    }
                    if q - p >= self.min_tokens {
                        let is_eof = t == self.entries[ci].tokens.len();
                        out.push(Splice {
                            dst: p..q,
                            cart_idx: ci,
                            src: s..t,
                            is_eof,
                        });
                        cursor = q;
                        pos = q;
                        continue;
                    }
                }
            }
            pos += 1;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan_from_token_vecs(
        cart_tokens: &[Vec<u32>],
        prompt: &[u32],
        start: usize,
        end: usize,
        min_tokens: usize,
        warm_tail: usize,
    ) -> Vec<Splice> {
        let mut anchors: FxHashMap<u64, SmallVec<[(u32, u32); 2]>> = FxHashMap::default();
        for (ci, toks) in cart_tokens.iter().enumerate() {
            let mut off = 0;
            while off + ANCHOR_LEN <= toks.len() {
                let h = hash_tokens(&toks[off..off + ANCHOR_LEN]);
                anchors.entry(h).or_default().push((ci as u32, off as u32));
                off += ANCHOR_STRIDE;
            }
        }
        let mut out = Vec::new();
        let mut cursor = start;
        let mut pos = start;
        while pos + ANCHOR_LEN <= end {
            let h = hash_tokens(&prompt[pos..pos + ANCHOR_LEN]);
            if let Some(cands) = anchors.get(&h) {
                let mut best: Option<(usize, usize, usize, usize, usize)> = None;
                for &(ci_u32, src_u32) in cands {
                    let ci = ci_u32 as usize;
                    let src_anchor = src_u32 as usize;
                    let ctoks = &cart_tokens[ci];
                    if ctoks[src_anchor..src_anchor + ANCHOR_LEN]
                        != prompt[pos..pos + ANCHOR_LEN]
                    {
                        continue;
                    }
                    let mut p = pos;
                    let mut s = src_anchor;
                    while p > cursor && s > 0 && prompt[p - 1] == ctoks[s - 1] {
                        p -= 1;
                        s -= 1;
                    }
                    let mut q = pos + ANCHOR_LEN;
                    let mut t = src_anchor + ANCHOR_LEN;
                    while q < end && t < ctoks.len() && prompt[q] == ctoks[t] {
                        q += 1;
                        t += 1;
                    }
                    let len = q - p;
                    if len >= min_tokens && best.is_none_or(|b| len > b.1 - b.0) {
                        best = Some((p, q, ci, s, t));
                    }
                }
                if let Some((p, mut q, ci, s, mut t)) = best {
                    if warm_tail > 0 && q - p > warm_tail {
                        q -= warm_tail;
                        t -= warm_tail;
                    }
                    if q - p >= min_tokens {
                        out.push(Splice {
                            dst: p..q,
                            cart_idx: ci,
                            src: s..t,
                            is_eof: t == cart_tokens[ci].len(),
                        });
                        cursor = q;
                        pos = q;
                        continue;
                    }
                }
            }
            pos += 1;
        }
        out
    }

    #[test]
    fn anchor_hash_is_deterministic_and_distinct() {
        let a: Vec<u32> = (100..132).collect();
        let b: Vec<u32> = (101..133).collect();
        assert_eq!(hash_tokens(&a), hash_tokens(&a));
        assert_ne!(hash_tokens(&a), hash_tokens(&b));
    }

    #[test]
    fn matches_unaligned_whole_and_slice_spans() {
        let file: Vec<u32> = (1000..1300).collect();
        // Prefix of 7 tokens (unaligned mod 16), then middle slice [50..220], then 13 gap tokens, then EOF slice [140..300]
        let mut prompt = vec![1, 2, 3, 4, 5, 6, 7];
        prompt.extend_from_slice(&file[50..220]);
        prompt.extend_from_slice(&[9, 8, 7, 6, 5, 4, 3, 2, 1, 9, 8, 7, 6]);
        prompt.extend_from_slice(&file[140..300]);
        prompt.push(42);
        let splices = plan_from_token_vecs(&[file], &prompt, 0, prompt.len() - 1, 128, 0);
        assert_eq!(splices.len(), 2);
        assert_eq!(splices[0].dst, 7..177);
        assert_eq!(splices[0].src, 50..220);
        assert!(!splices[0].is_eof);
        assert_eq!(splices[1].dst, 190..350);
        assert_eq!(splices[1].src, 140..300);
        assert!(splices[1].is_eof);
    }

    #[test]
    fn fingerprint_detects_create_modify_and_remove_and_empty_store_is_noop() {
        let mut empty = CartridgeStore::default();
        assert!(!empty.refresh_if_changed().unwrap());

        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "inkspren_cart_fp_{}_{}",
            std::process::id(),
            stamp
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let fp0 = scan_fingerprint(std::slice::from_ref(&dir)).unwrap();
        assert!(fp0.is_empty());

        let mut store = CartridgeStore::load(std::slice::from_ref(&dir), 128, 0, 1000).unwrap();
        assert!(!store.refresh_if_changed().unwrap());

        // Ignore non-.ikv files.
        std::fs::write(dir.join("notes.txt"), b"hello").unwrap();
        assert!(!store.refresh_if_changed().unwrap());

        // Adding or resizing a .ikv file changes the fingerprint.
        let ikv = dir.join("sample.ikv");
        std::fs::write(&ikv, b"not-a-valid-ikv").unwrap();
        let fp1 = scan_fingerprint(std::slice::from_ref(&dir)).unwrap();
        assert_eq!(fp1.len(), 1);
        assert_ne!(fp1, fp0);
        // Invalid .ikv triggers reload attempt and returns an error without mutating `store`.
        assert!(store.refresh_if_changed().is_err());
        assert_eq!(store.fingerprint, fp0);

        std::fs::write(&ikv, b"not-a-valid-ikv-longer").unwrap();
        let fp2 = scan_fingerprint(std::slice::from_ref(&dir)).unwrap();
        assert_ne!(fp2, fp1);

        std::fs::remove_file(&ikv).unwrap();
        let fp3 = scan_fingerprint(std::slice::from_ref(&dir)).unwrap();
        assert_eq!(fp3, fp0);
        assert!(!store.refresh_if_changed().unwrap());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
