//! Per-request state for the serial GPU owner. A swap moves owners, not their contents.
use super::cache::pager::Pager;
use super::device::SequenceBuffers;
use super::model::{NCH, N_SLOT};
use super::{Engine, Geometry, Session, Stats};
use crate::Result;

#[cfg(all(test, feature = "iq3"))]
pub(super) mod sharing;

pub(super) struct Live {
    cache: Geometry,
    pub(super) pager: Option<Pager>,
    buffers: SequenceBuffers,
    pub pos: usize,
    pub pending: Option<u32>,
    pub stats: Stats,
}

impl Live {
    pub(super) fn graph_count(&self) -> usize {
        self.buffers.graph_count()
    }

    pub(super) fn bytes(&self) -> (usize, usize) {
        let (device, host) = self.pager.as_ref().map_or((0, 0), |pager| {
            (
                pager.allocated_device_bytes(),
                pager.allocated_workspace().1 + pager.serving_memory().1,
            )
        });
        (self.buffers.bytes() + device, host)
    }
}

impl Engine {
    pub(super) fn sequence_charge(&self, extent: usize) -> usize {
        self.cache.sequence_charge(extent, self.position_limit())
            + N_SLOT * NCH * 3 * size_of::<f32>()
            + Self::pager_workspace(self.prefill_width, self.cache.encoding())
    }

    pub(super) fn live_device_minimum(&self, extent: usize) -> usize {
        self.cache
            .initial_sequence(extent)
            .allocation()
            .iter()
            .sum::<usize>()
            * size_of::<u16>()
            + self.device.sequence_fixed_bytes(extent + 1)
            + Self::pager_workspace(self.prefill_width, self.cache.encoding())
    }

    pub(super) fn new_live(&self, extent: usize) -> Result<Live> {
        let cache = self.cache.initial_sequence(extent);
        let buffers = self.device.new_sequence(cache.allocation(), extent + 1)?;
        Ok(Live {
            cache,
            pager: None,
            buffers,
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

    pub(super) fn release(&mut self, charge: usize) {
        self.active -= 1;
        self.bytes -= charge;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
