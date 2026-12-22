//! Per-request state for the serial GPU owner. A swap moves owners, not their contents.
use crate::cache::pager::Pager;
use crate::device::SequenceBuffers;
use crate::model::{NCH, N_SLOT};
use crate::{Engine, Geometry, Session, Stats};
use crate::Result;

pub(crate) struct Live {
    pub(super) cache: Geometry,
    pub(crate) pager: Option<Pager>,
    pub(super) buffers: SequenceBuffers,
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(super) draft: Option<crate::draft::DraftRuntime>,
    pub(super) draft_charge: usize,
    pub pos: usize,
    pub pending: Option<u32>,
    pub stats: Stats,
}

impl Live {
    pub(crate) fn whole_b1_replays(&self) -> u64 {
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        return self.buffers.whole.replays;
        #[cfg(not(all(feature = "rocm", feature = "iq3")))]
        0
    }

    pub(crate) fn graph_count(&self) -> usize {
        self.buffers.graph_count()
    }

    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(crate) fn draft_counts(&self) -> Option<(&'static str, u64, u64)> {
        self.draft.as_ref().map(crate::draft::DraftRuntime::counts)
    }

    pub(crate) fn draft_bytes(&self) -> usize {
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        if self.draft.is_none() {
            return 0;
        }
        self.draft_charge
    }

    pub(crate) fn is_sparse(&self) -> bool {
        self.pager.as_ref().is_some_and(|pager| pager.wht.is_some())
    }

    pub(crate) fn total_bytes(&self) -> usize {
        let (device, host) = self.bytes();
        device + host
    }

    pub(crate) fn bytes(&self) -> (usize, usize) {
        let (device, host) = self.pager.as_ref().map_or((0, 0), |pager| {
            (
                pager.allocated_device_bytes(),
                pager.serving_host_bytes(),
            )
        });
        (self.buffers.bytes() + device + self.draft_bytes(), host)
    }
}

impl Engine {
    pub(crate) fn draft_charge(&self) -> usize {
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        if let Some(source) = &self.draft_source {
            return source.charge();
        }
        0
    }

    fn live_geometry(&self, extent: usize) -> Geometry {
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        if !self.pager_policy.auto_sparse && self.pager_policy.kv4.is_none() && self.draft_charge() != 0 {
            return self.cache.private_tail_geometry(extent);
        }
        self.cache.initial_sequence(extent)
    }

    pub(crate) fn sequence_charge(&self, extent: usize, draft_bytes: usize) -> usize {
        self.cache.sequence_charge(extent, self.position_limit())
            + N_SLOT * NCH * 3 * size_of::<f32>()
            + Self::pager_workspace(self.prefill_width, self.cache.encoding())
            + self.device.sequence_detector_bytes()
            + draft_bytes
    }

    pub(crate) fn live_device_minimum(&self, extent: usize) -> usize {
        self.live_geometry(extent)
            .allocation()
            .iter()
            .sum::<usize>()
            * size_of::<u16>()
            + self.device.sequence_fixed_bytes(extent + 1)
            + Self::pager_workspace(self.prefill_width, self.cache.encoding())
            + self.draft_charge()
    }

    pub(crate) fn new_live(&self, extent: usize) -> Result<Live> {
        let draft_charge = self.draft_charge();
        let cache = self.live_geometry(extent);
        let mut buffers = self.device.new_sequence(cache.allocation(), extent + 1)?;
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        {
            buffers.whole.enabled = self.device.whole_decode.enabled;
        }
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        let draft = if draft_charge != 0 {
            Some(self.draft_source.as_ref().unwrap().attach(self, &cache, &mut buffers)?)
        } else { None };
        #[cfg(not(all(feature = "rocm", feature = "iq3")))]
        let _ = &mut buffers;
        Ok(Live {
            cache,
            pager: None,
            buffers,
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            draft,
            draft_charge,
            pos: 0,
            pending: None,
            stats: Stats::default(),
        })
    }

    /// Allocate a non-generative `Live` spine for `StreamSession` (`draft = None`,
    /// zero drafter VRAM overhead).
    pub(crate) fn new_stream_live(&self, extent: usize) -> Result<Live> {
        let extent = extent.max(1);
        let cache = self.cache.initial_sequence(extent);
        let buffers = self.device.new_sequence(cache.allocation(), extent + 1)?;
        Ok(Live {
            cache,
            pager: None,
            buffers,
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            draft: None,
            draft_charge: 0,
            pos: 0,
            pending: None,
            stats: Stats::default(),
        })
    }

    pub(crate) fn with_live<T>(
        &mut self,
        live: &mut Live,
        eos: u32,
        operation: impl FnOnce(&mut Session<'_>) -> T,
    ) -> T {
        self.swap_live(live);
        let mut session = Session {
            engine: self,
            eos,
            pos: live.pos,
            pending: live.pending,
            stats: live.stats,
        };
        let result = operation(&mut session);
        live.pos = session.pos;
        live.pending = session.pending;
        live.stats = session.stats;
        self.swap_live(live);
        result
    }

    fn swap_live(&mut self, live: &mut Live) {
        self.device.swap_sequence(&mut live.buffers);
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        std::mem::swap(&mut self.draft, &mut live.draft);
        std::mem::swap(&mut self.pager, &mut live.pager);
        std::mem::swap(&mut self.cache, &mut live.cache);
    }
}

#[derive(Debug, Eq, PartialEq)]
pub(crate) enum Capacity {
    Available,
    Wait,
    TooLarge,
}

pub(crate) struct ActiveBudget {
    max_requests: usize,
    max_bytes: usize,
    pub active: usize,
    pub bytes: usize,
    pub pinned_bytes: usize,
}

impl ActiveBudget {
    pub(crate) fn new(max_requests: usize, max_bytes: usize) -> Self {
        assert!(max_requests > 0 && max_bytes > 0);
        Self {
            max_requests,
            max_bytes,
            active: 0,
            bytes: 0,
            pinned_bytes: 0,
        }
    }

    pub(crate) fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub(crate) fn fits_empty(&self, charge: usize) -> bool {
        charge <= self.max_bytes
    }

    pub(crate) fn check(&self, charge: usize) -> Capacity {
        if self.active == self.max_requests {
            Capacity::Wait
        } else if self.active == 0 && self.pinned_bytes == 0 {
            Capacity::Available
        } else if charge > self.max_bytes.saturating_sub(self.bytes) {
            Capacity::Wait
        } else {
            Capacity::Available
        }
    }

    pub(crate) fn acquire(&mut self, charge: usize) {
        assert_eq!(self.check(charge), Capacity::Available);
        self.active += 1;
        self.bytes += charge;
    }

    pub(crate) fn limit_with_others(&self, charge: usize) -> Option<usize> {
        (self.active > 1 || self.pinned_bytes > 0)
            .then(|| self.max_bytes.saturating_sub(self.bytes - charge))
    }

    pub(crate) fn resize(&mut self, old: usize, next: usize) -> bool {
        let others = self.bytes - old;
        if next > old
            && (self.active > 1 || self.pinned_bytes > 0)
            && next > self.max_bytes.saturating_sub(others)
        {
            return false;
        }
        self.bytes = others + next;
        true
    }

    pub(crate) fn release(&mut self, charge: usize) {
        self.active -= 1;
        self.bytes -= charge;
    }

    /// Reserve KV budget for a resident `StreamSession` without consuming a transient
    /// `--active-requests` slot. Strictly bounded by `max_bytes` even when `active == 0`.
    pub(crate) fn reserve_pinned_bytes(&mut self, bytes: usize) -> bool {
        let Some(next) = self.bytes.checked_add(bytes) else {
            return false;
        };
        if next > self.max_bytes {
            return false;
        }
        self.bytes = next;
        self.pinned_bytes += bytes;
        true
    }

    /// Resize an already-reserved `StreamSession`'s KV byte charge.
    pub(crate) fn resize_pinned_bytes(&mut self, old: usize, next: usize) -> bool {
        debug_assert!(self.bytes >= old && self.pinned_bytes >= old);
        let others = self.bytes - old;
        if next > self.max_bytes.saturating_sub(others) {
            return false;
        }
        self.bytes = others + next;
        self.pinned_bytes = (self.pinned_bytes - old) + next;
        true
    }

    /// Release KV budget owned by a deleted or TTL-evicted `StreamSession`.
    pub(crate) fn release_pinned_bytes(&mut self, bytes: usize) {
        debug_assert!(self.bytes >= bytes && self.pinned_bytes >= bytes);
        self.bytes -= bytes;
        self.pinned_bytes -= bytes;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn growth_is_charged_without_using_the_requested_output_ceiling() {
        let mut budget = ActiveBudget::new(3, 100);
        budget.acquire(40);
        budget.acquire(40);
        assert!(budget.resize(40, 60));
        assert!(!budget.resize(60, 61));
        assert_eq!(budget.bytes, 100);
        budget.release(40);
        assert!(budget.resize(60, 101));
        assert_eq!(budget.check(1), Capacity::Wait);
        assert!(budget.resize(101, 90));
        assert_eq!(budget.check(10), Capacity::Available);
    }

    #[test]
    fn packed_growth_limit_excludes_the_incumbents_original_reservation() {
        let mut budget = ActiveBudget::new(3, 100);
        budget.acquire(70);
        assert_eq!(budget.limit_with_others(70), None);
        budget.acquire(20);
        assert_eq!(budget.limit_with_others(70), Some(80));
        assert!(budget.resize(70, 35));
        assert_eq!(budget.limit_with_others(35), Some(80));
        assert_eq!(budget.check(45), Capacity::Available);
    }

    #[test]
    fn count_and_bytes_are_independent_and_failures_do_not_charge() {
        let mut budget = ActiveBudget::new(4, 100);
        budget.acquire(101);
        assert_eq!(budget.check(1), Capacity::Wait);
        budget.release(101);
        for bytes in [10, 20, 30] {
            budget.acquire(bytes);
        }
        assert_eq!(budget.check(41), Capacity::Wait);
        assert_eq!((budget.active, budget.bytes), (3, 60));
        budget.acquire(39);
        assert_eq!(budget.check(1), Capacity::Wait);
        budget.release(20);
        budget.acquire(21);
        assert_eq!(budget.check(1), Capacity::Wait);
        for bytes in [10, 30, 39, 21] {
            budget.release(bytes);
        }
        assert_eq!((budget.active, budget.bytes), (0, 0));
        assert_eq!(budget.check(100), Capacity::Available);
    }

    #[test]
    fn pinned_stream_bytes_enforce_budget_without_consuming_active_request_slots() {
        let mut budget = ActiveBudget::new(3, 100);
        assert!(budget.reserve_pinned_bytes(40));
        assert_eq!((budget.active, budget.bytes, budget.pinned_bytes), (0, 40, 40));
        // Second pinned stream cannot exceed max_bytes even when active == 0.
        assert!(!budget.reserve_pinned_bytes(61));
        assert!(budget.reserve_pinned_bytes(20));
        assert_eq!((budget.active, budget.bytes, budget.pinned_bytes), (0, 60, 60));

        // Lone transient request (active == 0) must respect pinned_bytes headroom (40 left).
        assert_eq!(budget.check(41), Capacity::Wait);
        assert_eq!(budget.check(40), Capacity::Available);
        budget.acquire(15);
        assert_eq!(budget.limit_with_others(15), Some(40));
        assert!(!budget.resize(15, 41));
        assert!(budget.resize(15, 25));

        // All 3 transient slots remain available if bytes fit.
        assert_eq!(budget.check(10), Capacity::Available);
        budget.acquire(10);
        assert_eq!(budget.check(5), Capacity::Available);
        budget.acquire(5);
        assert_eq!(budget.active, 3);
        assert_eq!(budget.check(0), Capacity::Wait);

        // Resizing a pinned stream enforces total bytes against active requests.
        assert!(!budget.resize_pinned_bytes(40, 41));
        assert!(budget.resize_pinned_bytes(40, 35));
        assert_eq!(budget.pinned_bytes, 55);
        assert_eq!(budget.bytes, 95);

        budget.release(25);
        budget.release(10);
        budget.release(5);
        budget.release_pinned_bytes(35);
        budget.release_pinned_bytes(20);
        assert_eq!((budget.active, budget.bytes, budget.pinned_bytes), (0, 0, 0));
        // With pinned_bytes == 0 and active == 0, lone oversized request is again allowed.
        assert_eq!(budget.check(150), Capacity::Available);
    }
}
