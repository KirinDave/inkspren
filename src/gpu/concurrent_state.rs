//! Per-request state for the serial GPU owner. A swap moves owners, not their contents.
use super::cache::pager::Pager;
use super::device::SequenceBuffers;
use super::model::{NCH, N_SLOT};
use super::{Engine, Geometry, Session, Stats};
use crate::Result;

#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(super) mod sharing;

pub(super) struct Live {
    cache: Geometry,
    pub(super) pager: Option<Pager>,
    buffers: SequenceBuffers,
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    draft: Option<super::draft_runtime::DraftRuntime>,
    draft_charge: usize,
    pub pos: usize,
    pub pending: Option<u32>,
    pub stats: Stats,
}

impl Live {
    pub(super) fn whole_b1_replays(&self) -> u64 {
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        return self.buffers.whole.replays;
        #[cfg(not(all(feature = "rocm", feature = "iq3")))]
        0
    }

    pub(super) fn graph_count(&self) -> usize {
        self.buffers.graph_count()
    }

    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(super) fn draft_counts(&self) -> Option<(&'static str, u64, u64)> {
        self.draft.as_ref().map(super::draft_runtime::DraftRuntime::counts)
    }

    pub(super) fn draft_bytes(&self) -> usize {
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        if self.draft.is_none() {
            return 0;
        }
        self.draft_charge
    }

    pub(super) fn is_sparse(&self) -> bool {
        self.pager.as_ref().is_some_and(|pager| pager.wht.is_some())
    }

    pub(super) fn total_bytes(&self) -> usize {
        let (device, host) = self.bytes();
        device + host
    }

    pub(super) fn bytes(&self) -> (usize, usize) {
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
    pub(super) fn draft_charge(&self) -> usize {
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        if let Some(source) = &self.draft_source {
            return source.charge();
        }
        0
    }

    fn live_geometry(&self, extent: usize) -> Geometry {
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        if !self.pager_policy.auto_sparse && self.draft_charge() != 0 {
            return self.cache.private_tail_geometry(extent);
        }
        self.cache.initial_sequence(extent)
    }

    pub(super) fn sequence_charge(&self, extent: usize, draft_bytes: usize) -> usize {
        self.cache.sequence_charge(extent, self.position_limit())
            + N_SLOT * NCH * 3 * size_of::<f32>()
            + Self::pager_workspace(self.prefill_width, self.cache.encoding())
            + self.device.sequence_detector_bytes()
            + draft_bytes
    }

    pub(super) fn live_device_minimum(&self, extent: usize) -> usize {
        self.live_geometry(extent)
            .allocation()
            .iter()
            .sum::<usize>()
            * size_of::<u16>()
            + self.device.sequence_fixed_bytes(extent + 1)
            + Self::pager_workspace(self.prefill_width, self.cache.encoding())
            + self.draft_charge()
    }

    pub(super) fn new_live(&self, extent: usize) -> Result<Live> {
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

    pub(super) fn with_live<T>(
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
pub(super) enum Capacity {
    Available,
    Wait,
    TooLarge,
}

pub(super) struct ActiveBudget {
    max_requests: usize,
    max_bytes: usize,
    pub active: usize,
    pub bytes: usize,
}

impl ActiveBudget {
    pub(super) fn new(max_requests: usize, max_bytes: usize) -> Self {
        assert!(max_requests > 0 && max_bytes > 0);
        Self {
            max_requests,
            max_bytes,
            active: 0,
            bytes: 0,
        }
    }

    pub(super) fn fits_empty(&self, charge: usize) -> bool {
        charge <= self.max_bytes
    }

    pub(super) fn check(&self, charge: usize) -> Capacity {
        if self.active == 0 {
            Capacity::Available
        } else if self.active == self.max_requests
            || charge > self.max_bytes.saturating_sub(self.bytes)
        {
            Capacity::Wait
        } else {
            Capacity::Available
        }
    }

    pub(super) fn acquire(&mut self, charge: usize) {
        assert_eq!(self.check(charge), Capacity::Available);
        self.active += 1;
        self.bytes += charge;
    }

    pub(super) fn limit_with_others(&self, charge: usize) -> Option<usize> {
        (self.active > 1).then(|| self.max_bytes.saturating_sub(self.bytes - charge))
    }

    pub(super) fn resize(&mut self, old: usize, next: usize) -> bool {
        let others = self.bytes - old;
        if next > old && self.active > 1 && next > self.max_bytes.saturating_sub(others) {
            return false;
        }
        self.bytes = others + next;
        true
    }

    pub(super) fn release(&mut self, charge: usize) {
        self.active -= 1;
        self.bytes -= charge;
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
}
