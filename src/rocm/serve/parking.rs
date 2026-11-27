//! Worker-owned, best-effort storage of scoped prompt checkpoints.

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
    key: K,
    metadata: M,
    metadata_bytes: u64,
    payload: Residence<R>,
    completed: Duration,
}

pub(super) struct Parking<K, M, R> {
    limits: Limits,
    // Oldest completed first, stable even when two jobs share one clock tick.
    entries: Vec<Entry<K, M, R>>,
}

impl<K: Eq, M, R: Payload> Parking<K, M, R> {
    pub(super) fn new(limits: Limits) -> Self {
        Self {
            limits,
            entries: Vec::new(),
        }
    }

    /// Exclusive to the serial worker. The active scope cannot be demoted or
    /// evicted by idle maintenance while this borrow exists.
    pub(super) fn turn(&mut self, key: K, key_bytes: u64) -> Turn<'_, K, M, R> {
        Turn {
            parking: self,
            key,
            key_bytes,
            candidate: None,
            discard: false,
        }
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

    fn demote_or_evict(&mut self, mut i: usize, protected: Option<&K>) {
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
                other.payload.tier() == Tier::Disk && (*index >= i || protected == Some(&other.key))
            })
            .map(|(_, other)| other.payload.bytes())
            .sum();
        if protected_disk_bytes > available {
            return;
        }
        while self.disk_bytes() > available {
            let older = self.entries[..i]
                .iter()
                .position(|other| {
                    other.payload.tier() == Tier::Disk && protected != Some(&other.key)
                })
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

    fn make_ram_room(&mut self, bytes: u64, protected: &K) {
        let available = self.limits.ram_bytes - bytes;
        while self.ram_bytes() > available {
            if let Some(i) = self
                .entries
                .iter()
                .position(|entry| &entry.key != protected && entry.payload.tier() == Tier::Ram)
            {
                self.demote_or_evict(i, Some(protected));
            } else {
                let i = self
                    .entries
                    .iter()
                    .position(|entry| &entry.key != protected)
                    .unwrap();
                self.entries.remove(i);
            }
        }
    }
}

pub(super) struct Turn<'a, K: Eq, M, R> {
    parking: &'a mut Parking<K, M, R>,
    key: K,
    key_bytes: u64,
    candidate: Option<Entry<K, M, R>>,
    discard: bool,
}

impl<K: Eq + Clone, M, R: Payload> Turn<'_, K, M, R> {
    pub(super) fn checkpoint(&self) -> Option<(&M, &Residence<R>)> {
        self.parking
            .entries
            .iter()
            .find(|entry| entry.key == self.key)
            .map(|entry| (&entry.metadata, &entry.payload))
    }

    pub(super) fn payload_budget(&self) -> u64 {
        if self.parking.limits.sessions == 0 {
            return 0;
        }
        let protected = self
            .parking
            .entries
            .iter()
            .find(|entry| entry.key == self.key)
            .map_or(0, |entry| {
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
            .saturating_sub(self.key_bytes + protected)
    }

    /// The candidate and prior checkpoint must both fit until response completion.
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
        let Some(metadata_bytes) = metadata_bytes.checked_add(self.key_bytes) else {
            return Ok(false);
        };
        let Some(bytes) = metadata_bytes.checked_add(payload_bytes) else {
            return Ok(false);
        };
        self.parking.make_ram_room(bytes, &self.key);
        let Some((metadata, payload)) = capture()? else {
            return Ok(false);
        };
        assert_eq!(payload.bytes(), payload_bytes);
        self.candidate = Some(Entry {
            key: self.key.clone(),
            metadata,
            metadata_bytes,
            payload: Residence::Ram(payload),
            completed: Duration::MAX,
        });
        Ok(true)
    }

    pub(super) fn discard(&mut self) {
        self.discard = true;
    }

    /// A completed response commits the new candidate (if any). On drop the
    /// unpublished candidate disappears and the authoritative entry stays intact.
    pub(super) fn complete(mut self, at: Duration) {
        let old = self
            .parking
            .entries
            .iter()
            .position(|entry| entry.key == self.key)
            .map(|i| self.parking.entries.remove(i));
        if let Some(mut entry) =
            self.candidate
                .take()
                .or_else(|| if self.discard { None } else { old })
        {
            while self.parking.entries.len() >= self.parking.limits.sessions {
                self.parking.entries.remove(0);
            }
            entry.completed = at;
            self.parking.entries.push(entry);
        }
    }
}

#[cfg(test)]
mod tests;
