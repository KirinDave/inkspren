//! Worker-owned, best-effort storage of scoped prompt checkpoints.

use crate::gpu::cache::backing::PageBacking;
use crate::serve::parking::Limits;
use std::{
    cell::Cell,
    io,
    rc::{Rc, Weak},
    time::Duration,
};

pub(super) trait Payload {
    fn bytes(&self) -> u64;
    fn write_disk(&self, target: &mut PageBacking) -> io::Result<()>;
}

pub(super) enum Residence<R> {
    Ram(R),
    Disk(PageBacking),
}

impl<R: Payload> Residence<R> {
    fn bytes(&self) -> u64 {
        match self {
            Self::Ram(data) => data.bytes(),
            Self::Disk(data) => data.len_bytes(),
        }
    }

    fn tier(&self) -> Tier {
        match self {
            Self::Ram(_) => Tier::Ram,
            Self::Disk(_) => Tier::Disk,
        }
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Tier {
    Ram,
    Disk,
}

#[derive(Default)]
struct Usage {
    ram: Cell<u64>,
    disk: Cell<u64>,
}

struct Image<M, R: Payload> {
    metadata: M,
    metadata_bytes: u64,
    payload: Residence<R>,
    usage: Rc<Usage>,
}

impl<M, R: Payload> Image<M, R> {
    fn ram_bytes(&self) -> u64 {
        self.metadata_bytes
            + if self.payload.tier() == Tier::Ram {
                self.payload.bytes()
            } else {
                0
            }
    }
}

impl<M, R: Payload> Drop for Image<M, R> {
    fn drop(&mut self) {
        self.usage.ram.set(self.usage.ram.get() - self.ram_bytes());
        if self.payload.tier() == Tier::Disk {
            self.usage
                .disk
                .set(self.usage.disk.get() - self.payload.bytes());
        }
    }
}

struct Entry<K, M, R: Payload> {
    key: K,
    image: Rc<Image<M, R>>,
    revision: u64,
    // An evicted newer entry must still fence any older live claim.
    fence: Option<Rc<Cell<u64>>>,
    anchor: bool,
    completed: Duration,
}

pub(super) struct Parking<K, M, R: Payload> {
    limits: Limits,
    // Oldest completed first, stable even when two jobs share one clock tick.
    entries: Vec<Entry<K, M, R>>,
    usage: Rc<Usage>,
    revision: u64,
    fences: Vec<(K, Weak<Cell<u64>>)>,
}

impl<K: Eq + Clone, M, R: Payload> Parking<K, M, R> {
    pub(super) fn new(limits: Limits) -> Self {
        Self {
            limits,
            entries: Vec::new(),
            usage: Rc::default(),
            revision: 0,
            fences: Vec::new(),
        }
    }

    pub(super) fn turn(&mut self, key: K, key_bytes: u64) -> Turn<'_, K, M, R> {
        let mut claim = self.claim(key, key_bytes);
        // Keep the legacy serial scoped response-age contract.
        claim.used();
        Turn {
            parking: self,
            claim,
        }
    }

    pub(super) fn claim(&mut self, key: K, key_bytes: u64) -> Claim<K, M, R> {
        let destination = key.clone();
        self.claim_by(key, key_bytes, |key, _| (*key == destination).then_some(()))
    }

    pub(super) fn claim_by<S: Ord>(
        &mut self,
        key: K,
        key_bytes: u64,
        score: impl FnMut(&K, &M) -> Option<S>,
    ) -> Claim<K, M, R> {
        let mut prior = [None, None];
        for entry in self
            .entries
            .iter()
            .filter(|e| e.fence.is_some() && e.key == key)
        {
            prior[usize::from(entry.anchor)] = Some(entry.image.clone());
        }
        let mut claim = self.claim_distinct(key, key_bytes, score);
        self.fences.retain(|(_, fence)| fence.strong_count() != 0);
        let fence = self
            .fences
            .iter()
            .find(|(dest, _)| dest == &claim.key)
            .map(|(_, fence)| fence.upgrade().unwrap())
            .unwrap_or_else(|| {
                let fence = Rc::new(Cell::new(0));
                self.fences.push((claim.key.clone(), Rc::downgrade(&fence)));
                fence
            });
        claim.fence = Some(fence);
        claim.prior = prior;
        claim
    }

    pub(super) fn turn_by<S: Ord>(
        &mut self,
        key: K,
        key_bytes: u64,
        score: impl FnMut(&K, &M) -> Option<S>,
    ) -> Turn<'_, K, M, R> {
        let claim = self.claim_by(key, key_bytes, score);
        Turn {
            parking: self,
            claim,
        }
    }

    pub(super) fn turn_distinct<S: Ord>(
        &mut self,
        hint: K,
        hint_bytes: u64,
        score: impl FnMut(&K, &M) -> Option<S>,
    ) -> Turn<'_, K, M, R> {
        let claim = self.claim_distinct(hint, hint_bytes, score);
        Turn {
            parking: self,
            claim,
        }
    }

    /// Content identity decides the read; hints only influence its score.
    /// A completed candidate appends instead of replacing entries with this hint.
    pub(super) fn claim_distinct<S: Ord>(
        &mut self,
        hint: K,
        hint_bytes: u64,
        mut score: impl FnMut(&K, &M) -> Option<S>,
    ) -> Claim<K, M, R> {
        let source = self
            .entries
            .iter()
            .filter_map(|e| score(&e.key, &e.image.metadata).map(|score| (e, score)))
            .max_by(|a, b| a.1.cmp(&b.1))
            .map(|(entry, _)| (entry.revision, entry.image.clone()));
        self.revision = self
            .revision
            .checked_add(1)
            .expect("Messages revision exhausted");
        Claim {
            key: hint,
            key_bytes: hint_bytes,
            revision: self.revision,
            fence: None,
            prior: [None, None],
            source,
            candidate: None,
            used: false,
            discard: false,
        }
    }

    pub(super) fn next_expiry(&self, ttl: impl Fn(&M) -> Option<Duration>) -> Option<Duration> {
        self.entries
            .iter()
            .filter_map(|entry| Some(entry.completed.saturating_add(ttl(&entry.image.metadata)?)))
            .min()
    }

    pub(super) fn expire(&mut self, now: Duration, ttl: impl Fn(&M) -> Option<Duration>) {
        // Active claims keep their immutable storage charged, even if expiry removes their entry.
        self.entries.retain(|entry| {
            ttl(&entry.image.metadata).is_none_or(|ttl| now < entry.completed.saturating_add(ttl))
        });
    }

    /// The worker can sleep until this deadline; pinned entries cannot demote.
    pub(super) fn next_deadline(&self) -> Option<Duration> {
        let disk = self.limits.disk.as_ref()?;
        self.entries
            .iter()
            .find(|e| evictable(e) && e.image.payload.tier() == Tier::Ram)
            .map(|e| e.completed.saturating_add(disk.after))
    }

    pub(super) fn maintain(&mut self, now: Duration) {
        if !self.next_deadline().is_some_and(|deadline| now >= deadline) {
            return;
        }
        let started = std::time::Instant::now();
        let (ram_before, disk_before) = (self.ram_bytes(), self.disk_bytes());
        let mut processed = 0;
        while self.next_deadline().is_some_and(|deadline| now >= deadline) {
            let i = self
                .entries
                .iter()
                .position(|e| evictable(e) && e.image.payload.tier() == Tier::Ram)
                .unwrap();
            self.demote_or_evict(i);
            processed += 1;
        }
        eprintln!("[inkling] Messages idle parking: processed={processed} ram_before={ram_before} ram_after={} disk_before={disk_before} disk_after={} elapsed_ms={:.3}",
            self.ram_bytes(), self.disk_bytes(), started.elapsed().as_secs_f64() * 1000.);
    }

    pub(super) fn ram_bytes(&self) -> u64 {
        self.usage.ram.get()
    }
    pub(super) fn disk_bytes(&self) -> u64 {
        self.usage.disk.get()
    }

    fn demote_or_evict(&mut self, mut i: usize) {
        let mut entry = self.entries.remove(i);
        let image = Rc::get_mut(&mut entry.image).unwrap();
        let Residence::Ram(source) = &image.payload else {
            unreachable!()
        };
        let len = source.bytes();
        let Some(disk) = &self.limits.disk else {
            return;
        };
        let Some(available) = disk.bytes.checked_sub(len) else {
            return;
        };
        let reclaimable = self.entries[..i]
            .iter()
            .filter(|e| evictable(e) && e.image.payload.tier() == Tier::Disk)
            .map(|e| e.image.payload.bytes())
            .sum::<u64>();
        if self.disk_bytes() - reclaimable > available {
            return;
        }
        while self.disk_bytes() > available {
            let older = self.entries[..i]
                .iter()
                .position(|e| evictable(e) && e.image.payload.tier() == Tier::Disk)
                .unwrap();
            self.entries.remove(older);
            i -= 1;
        }
        let demote = || -> io::Result<PageBacking> {
            let mut target = PageBacking::temporary(&disk.dir, len)?;
            source.write_disk(&mut target)?;
            assert_eq!(target.len_bytes(), len);
            Ok(target)
        };
        if let Ok(file) = demote() {
            image.payload = Residence::Disk(file);
            self.usage.ram.set(self.ram_bytes() - len);
            self.usage.disk.set(self.disk_bytes() + len);
            self.entries.insert(i, entry);
        }
    }

    fn make_ram_room(&mut self, bytes: u64) {
        let available = self.limits.ram_bytes - bytes;
        while self.ram_bytes() > available {
            if let Some(i) = self
                .entries
                .iter()
                .position(|e| evictable(e) && e.image.payload.tier() == Tier::Ram)
            {
                self.demote_or_evict(i);
            } else {
                let i = self.entries.iter().position(evictable).unwrap();
                self.entries.remove(i);
            }
        }
    }
}

fn evictable<K, M, R: Payload>(entry: &Entry<K, M, R>) -> bool {
    Rc::strong_count(&entry.image) == 1
}

pub(super) struct Claim<K, M, R: Payload> {
    key: K,
    key_bytes: u64,
    revision: u64,
    fence: Option<Rc<Cell<u64>>>,
    prior: [Option<Rc<Image<M, R>>>; 2],
    source: Option<(u64, Rc<Image<M, R>>)>,
    candidate: Option<Rc<Image<M, R>>>,
    used: bool,
    discard: bool,
}

impl<K: Eq + Clone, M, R: Payload> Claim<K, M, R> {
    pub(super) fn revision(&self) -> u64 {
        self.revision
    }

    pub(super) fn source_revision(&self) -> Option<u64> {
        self.source.as_ref().map(|(revision, _)| *revision)
    }

    pub(super) fn checkpoint(&self) -> Option<(&M, &Residence<R>)> {
        self.source
            .as_ref()
            .map(|(_, image)| (&image.metadata, &image.payload))
    }

    fn may_publish(&self) -> bool {
        self.fence
            .as_ref()
            .is_none_or(|fence| fence.get() <= self.revision)
    }

    pub(super) fn payload_budget(&self, parking: &Parking<K, M, R>) -> u64 {
        if parking.limits.sessions == 0 || !self.may_publish() {
            return 0;
        }
        let reclaimable = parking
            .entries
            .iter()
            .filter(|entry| evictable(entry))
            .map(|entry| entry.image.ram_bytes())
            .sum::<u64>();
        parking
            .limits
            .ram_bytes
            .saturating_sub(parking.ram_bytes() - reclaimable)
            .saturating_sub(self.key_bytes)
    }

    pub(super) fn capture<E>(
        &mut self,
        parking: &mut Parking<K, M, R>,
        metadata_bytes: u64,
        payload_bytes: u64,
        capture: impl FnOnce() -> Result<Option<(M, R)>, E>,
    ) -> Result<bool, E> {
        assert!(self.candidate.is_none());
        let budget = self.payload_budget(parking);
        if budget == 0
            || metadata_bytes
                .checked_add(payload_bytes)
                .is_none_or(|bytes| bytes > budget)
        {
            return Ok(false);
        }
        let metadata_bytes = metadata_bytes + self.key_bytes;
        let bytes = metadata_bytes + payload_bytes;
        parking.make_ram_room(bytes);
        let Some((metadata, payload)) = capture()? else {
            return Ok(false);
        };
        assert_eq!(payload.bytes(), payload_bytes);
        parking.usage.ram.set(parking.ram_bytes() + bytes);
        self.candidate = Some(Rc::new(Image {
            metadata,
            metadata_bytes,
            payload: Residence::Ram(payload),
            usage: parking.usage.clone(),
        }));
        Ok(true)
    }

    pub(super) fn used(&mut self) {
        self.used = true;
    }

    pub(super) fn discard(&mut self) {
        self.discard = true;
    }

    /// Returns whether this completed request published a new checkpoint.
    pub(super) fn complete(self, parking: &mut Parking<K, M, R>, at: Duration) -> bool {
        self.complete_with_anchor(parking, at, |_, _| false)
    }

    pub(super) fn complete_with_anchor(
        mut self,
        parking: &mut Parking<K, M, R>,
        at: Duration,
        matches_anchor: impl Fn(&M, &M) -> bool,
    ) -> bool {
        let source = self.source.take().and_then(|(_, image)| {
            parking
                .entries
                .iter()
                .position(|entry| Rc::ptr_eq(&entry.image, &image))
        });
        self.prior = [None, None];
        if let Some(i) = source.filter(|_| self.used || self.discard) {
            let mut entry = parking.entries.remove(i);
            if !self.discard {
                entry.completed = at;
                parking.entries.push(entry);
            }
        }
        let Some(image) = self.candidate.take().filter(|_| self.may_publish()) else {
            return false;
        };
        if let Some(fence) = &self.fence {
            let belongs = |entry: &Entry<K, M, R>| {
                entry
                    .fence
                    .as_ref()
                    .is_some_and(|owner| Rc::ptr_eq(owner, fence))
            };
            // Keep the oldest still-useful anchor, or promote the previous tip
            // without evicting an unrelated entry just to make an extra slot.
            let mut anchored = false;
            parking.entries.retain(|entry| {
                if !belongs(entry) || !entry.anchor {
                    return true;
                }
                anchored = matches_anchor(&entry.image.metadata, &image.metadata);
                anchored
            });
            if let Some(i) = parking
                .entries
                .iter()
                .position(|entry| belongs(entry) && !entry.anchor)
            {
                if !anchored
                    && parking.entries.len() < parking.limits.sessions
                    && matches_anchor(&parking.entries[i].image.metadata, &image.metadata)
                {
                    parking.entries[i].anchor = true;
                } else {
                    parking.entries.remove(i);
                }
            }
        }
        if parking.entries.len() >= parking.limits.sessions {
            let Some(i) = parking.entries.iter().position(evictable) else {
                return false;
            };
            parking.entries.remove(i);
        }
        if let Some(fence) = &self.fence {
            fence.set(self.revision);
        }
        parking.entries.push(Entry {
            key: self.key,
            image,
            revision: self.revision,
            fence: self.fence,
            anchor: false,
            completed: at,
        });
        true
    }
}

pub(super) struct Turn<'a, K, M, R: Payload> {
    parking: &'a mut Parking<K, M, R>,
    claim: Claim<K, M, R>,
}

impl<K: Eq + Clone, M, R: Payload> Turn<'_, K, M, R> {
    pub(super) fn checkpoint(&self) -> Option<(&M, &Residence<R>)> {
        self.claim.checkpoint()
    }
    pub(super) fn source_revision(&self) -> Option<u64> {
        self.claim.source_revision()
    }
    pub(super) fn payload_budget(&self) -> u64 {
        self.claim.payload_budget(self.parking)
    }
    pub(super) fn used(&mut self) {
        self.claim.used();
    }
    pub(super) fn discard(&mut self) {
        self.claim.discard();
    }
    pub(super) fn capture<E>(
        &mut self,
        metadata_bytes: u64,
        payload_bytes: u64,
        capture: impl FnOnce() -> Result<Option<(M, R)>, E>,
    ) -> Result<bool, E> {
        self.claim
            .capture(self.parking, metadata_bytes, payload_bytes, capture)
    }
    pub(super) fn complete(self, at: Duration) {
        self.claim.complete(self.parking, at);
    }
    pub(super) fn complete_with_anchor(
        self,
        at: Duration,
        matches_anchor: impl Fn(&M, &M) -> bool,
    ) {
        self.claim
            .complete_with_anchor(self.parking, at, matches_anchor);
    }
}

#[cfg(test)]
mod tests;
