//! Worker-owned, best-effort storage of completed prompt checkpoints.

use crate::rocm::cache::backing::PageBacking;
use crate::serve::parking::Limits;
use std::{io, time::Duration};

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

struct Entry<K, M, R> {
    id: u64,
    hint: K,
    metadata: M,
    metadata_bytes: u64,
    payload: Residence<R>,
    completed: Duration,
}

pub(super) struct Parking<K, M, R> {
    limits: Limits,
    // Oldest completed first, stable even when two jobs share one clock tick.
    entries: Vec<Entry<K, M, R>>,
    next_id: u64,
}

impl<K, M, R: Payload> Parking<K, M, R> {
    pub(super) fn new(limits: Limits) -> Self {
        Self {
            limits,
            entries: Vec::new(),
            next_id: 0,
        }
    }

    /// Pick one completed image using only in-memory metadata. The exclusive turn
    /// borrow and selected ID keep that image safe while staging a new candidate.
    pub(super) fn turn<S: Ord>(
        &mut self,
        hint: K,
        hint_bytes: u64,
        mut score: impl FnMut(&K, &M) -> Option<S>,
    ) -> Turn<'_, K, M, R> {
        let selected = self
            .entries
            .iter()
            .filter_map(|entry| Some((score(&entry.hint, &entry.metadata)?, entry.id)))
            .max_by(|(a, _), (b, _)| a.cmp(b))
            .map(|(_, id)| id);
        Turn {
            parking: self,
            hint,
            hint_bytes,
            selected,
            candidate: None,
            used: false,
            discard: false,
        }
    }

    pub(super) fn next_expiry(&self, ttl: impl Fn(&M) -> Option<Duration>) -> Option<Duration> {
        self.entries
            .iter()
            .filter_map(|entry| Some(entry.completed.saturating_add(ttl(&entry.metadata)?)))
            .min()
    }

    pub(super) fn expire(&mut self, now: Duration, ttl: impl Fn(&M) -> Option<Duration>) {
        self.entries.retain(|entry| {
            ttl(&entry.metadata).is_none_or(|ttl| now < entry.completed.saturating_add(ttl))
        });
    }

    /// The worker can sleep until this deadline; no per-scope timers.
    pub(super) fn next_deadline(&self) -> Option<Duration> {
        let disk = self.limits.disk.as_ref()?;
        self.entries
            .iter()
            .find(|entry| entry.payload.tier() == Tier::Ram)
            .map(|entry| entry.completed.saturating_add(disk.after))
    }

    pub(super) fn maintain(&mut self, now: Duration) {
        if !self.next_deadline().is_some_and(|deadline| now >= deadline) {
            return;
        }
        let started = std::time::Instant::now();
        let ram_before = self.ram_bytes();
        let disk_before = self.disk_bytes();
        let mut processed = 0;
        while self.next_deadline().is_some_and(|deadline| now >= deadline) {
            let i = self
                .entries
                .iter()
                .position(|entry| entry.payload.tier() == Tier::Ram)
                .unwrap();
            self.demote_or_evict(i, None);
            processed += 1;
        }
        eprintln!("[inkling] Messages idle parking: processed={processed} ram_before={ram_before} ram_after={} disk_before={disk_before} disk_after={} elapsed_ms={:.3}",
                  self.ram_bytes(), self.disk_bytes(), started.elapsed().as_secs_f64() * 1000.);
    }

    fn ram_bytes(&self) -> u64 {
        self.entries
            .iter()
            .map(|entry| {
                entry.metadata_bytes
                    + if entry.payload.tier() == Tier::Ram {
                        entry.payload.bytes()
                    } else {
                        0
                    }
            })
            .sum()
    }

    fn disk_bytes(&self) -> u64 {
        self.entries
            .iter()
            .filter(|entry| entry.payload.tier() == Tier::Disk)
            .map(|entry| entry.payload.bytes())
            .sum()
    }

    fn demote_or_evict(&mut self, mut i: usize, protected: Option<u64>) {
        let mut entry = self.entries.remove(i);
        let len = entry.payload.bytes();
        let Some(disk) = &self.limits.disk else {
            return;
        };
        let Some(available) = disk.bytes.checked_sub(len) else {
            return;
        };
        let protected_disk_bytes: u64 = self
            .entries
            .iter()
            .enumerate()
            .filter(|(index, other)| {
                other.payload.tier() == Tier::Disk && (*index >= i || protected == Some(other.id))
            })
            .map(|(_, other)| other.payload.bytes())
            .sum();
        if protected_disk_bytes > available {
            return;
        }
        while self.disk_bytes() > available {
            let older = self.entries[..i]
                .iter()
                .position(|other| other.payload.tier() == Tier::Disk && protected != Some(other.id))
                .unwrap();
            self.entries.remove(older);
            i -= 1;
        }
        let Residence::Ram(source) = &entry.payload else {
            unreachable!()
        };
        let demote = || -> io::Result<PageBacking> {
            let mut target = PageBacking::temporary(&disk.dir, len)?;
            source.write_disk(&mut target)?;
            assert_eq!(target.len_bytes(), len);
            Ok(target)
        };
        if let Ok(payload) = demote() {
            entry.payload = Residence::Disk(payload);
            self.entries.insert(i, entry);
        }
        // I/O failure makes the optional checkpoint cold; no partial file is kept.
    }

    fn make_ram_room(&mut self, bytes: u64, protected: Option<u64>) {
        let available = self.limits.ram_bytes - bytes;
        while self.ram_bytes() > available {
            if let Some(i) = self
                .entries
                .iter()
                .position(|entry| Some(entry.id) != protected && entry.payload.tier() == Tier::Ram)
            {
                self.demote_or_evict(i, protected);
            } else {
                let i = self
                    .entries
                    .iter()
                    .position(|entry| Some(entry.id) != protected)
                    .unwrap();
                self.entries.remove(i);
            }
        }
    }
}

pub(super) struct Turn<'a, K, M, R> {
    parking: &'a mut Parking<K, M, R>,
    hint: K,
    hint_bytes: u64,
    selected: Option<u64>,
    candidate: Option<Entry<K, M, R>>,
    used: bool,
    discard: bool,
}

impl<K: Clone, M, R: Payload> Turn<'_, K, M, R> {
    fn selected(&self) -> Option<&Entry<K, M, R>> {
        self.parking
            .entries
            .iter()
            .find(|entry| Some(entry.id) == self.selected)
    }

    pub(super) fn checkpoint(&self) -> Option<(&M, &Residence<R>)> {
        self.selected()
            .map(|entry| (&entry.metadata, &entry.payload))
    }

    pub(super) fn payload_budget(&self) -> u64 {
        if self.parking.limits.sessions == 0 {
            return 0;
        }
        let protected = self.selected().map_or(0, |entry| {
            entry.metadata_bytes
                + if entry.payload.tier() == Tier::Ram {
                    entry.payload.bytes()
                } else {
                    0
                }
        });
        self.parking
            .limits
            .ram_bytes
            .saturating_sub(self.hint_bytes + protected)
    }

    /// The candidate and the source must both fit until response completion.
    pub(super) fn capture<E>(
        &mut self,
        metadata_bytes: u64,
        payload_bytes: u64,
        capture: impl FnOnce() -> Result<Option<(M, R)>, E>,
    ) -> Result<bool, E> {
        assert!(self.candidate.is_none());
        let budget = self.payload_budget();
        if metadata_bytes
            .checked_add(payload_bytes)
            .is_none_or(|bytes| bytes > budget)
            || budget == 0
        {
            return Ok(false);
        }
        let metadata_bytes = metadata_bytes + self.hint_bytes;
        let bytes = metadata_bytes + payload_bytes;
        self.parking.make_ram_room(bytes, self.selected);
        let Some((metadata, payload)) = capture()? else {
            return Ok(false);
        };
        assert_eq!(payload.bytes(), payload_bytes);
        self.candidate = Some(Entry {
            id: self.parking.next_id,
            hint: self.hint.clone(),
            metadata,
            metadata_bytes,
            payload: Residence::Ram(payload),
            completed: Duration::MAX,
        });
        Ok(true)
    }

    pub(super) fn used(&mut self) {
        self.used = true;
    }

    pub(super) fn discard(&mut self) {
        self.discard = true;
    }

    /// Publish the new image and update the source's recency only after success.
    /// A cancellation drops the unpublished candidate without touching the source.
    pub(super) fn complete(mut self, at: Duration) {
        if self.used || self.discard {
            let i = self
                .parking
                .entries
                .iter()
                .position(|entry| Some(entry.id) == self.selected)
                .unwrap();
            let mut source = self.parking.entries.remove(i);
            if !self.discard {
                source.completed = at;
                self.parking.entries.push(source);
            }
        }
        if let Some(mut entry) = self.candidate.take() {
            if self.parking.entries.len() == self.parking.limits.sessions {
                self.parking.entries.remove(0);
            }
            self.parking.next_id += 1;
            entry.completed = at;
            self.parking.entries.push(entry);
        }
    }
}

#[cfg(test)]
mod tests;
