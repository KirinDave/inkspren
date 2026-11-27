use super::pager::TILE_WORDS;
use rocmrc::hip::{
    result::{self, HipError},
    sys,
};
use rocmrc::{HipSlice, HipStream};
use std::sync::Arc;

const OOM: sys::hipError_t = sys::hipError_t::hipErrorOutOfMemory;

fn optional_allocation<T>(
    check_prior: impl FnOnce() -> Result<(), HipError>,
    allocate: impl FnOnce() -> Result<T, HipError>,
    acknowledge: impl FnOnce() -> Result<(), HipError>,
    settle: impl FnOnce() -> Result<(), HipError>,
) -> Result<Option<T>, HipError> {
    check_prior()?;
    match allocate() {
        Ok(value) => Ok(Some(value)),
        Err(error) if error.0 == OOM => {
            acknowledge()?;
            settle()?;
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

fn acknowledge_page_oom(
    peek: impl FnOnce() -> sys::hipError_t,
    take: impl FnOnce() -> sys::hipError_t,
) -> Result<(), HipError> {
    // Only the direct, checked call may own this thread-local status.
    let saved = peek();
    if saved != OOM {
        return saved.result();
    }
    let consumed = take();
    if consumed == OOM {
        Ok(())
    } else {
        consumed.result()
    }
}

fn adopt<T>(
    raw: u64,
    wrap: impl FnOnce(u64) -> Result<T, HipError>,
    free: impl FnOnce(u64),
) -> Result<T, HipError> {
    wrap(raw).inspect_err(|_| free(raw))
}

// The HIP slice supplies stream and event tracking, but this owner retires the
// allocation with hipFree, matching hipMalloc rather than the CLR pool API.
pub(in crate::rocm) struct DedicatedBuffer<T>(Option<HipSlice<T>>);
pub(super) type DevicePage = DedicatedBuffer<u16>;

impl DevicePage {
    pub(super) fn allocate(
        stream: &Arc<HipStream>,
        #[cfg(test)] inject: bool,
    ) -> Result<Option<Self>, HipError> {
        Self::allocate_words(
            stream,
            TILE_WORDS,
            #[cfg(test)]
            inject,
        )
    }
}

impl<T> DedicatedBuffer<T> {
    pub(in crate::rocm) fn allocate_words(
        stream: &Arc<HipStream>,
        words: usize,
        #[cfg(test)] inject: bool,
    ) -> Result<Option<Self>, HipError> {
        stream.context().bind_to_thread()?;
        let check_prior = || unsafe { sys::hipPeekAtLastError() }.result();
        let request = || result::malloc_sync(words * size_of::<T>());
        let acknowledge = || {
            acknowledge_page_oom(
                || unsafe { sys::hipPeekAtLastError() },
                || unsafe { sys::hipGetLastError() },
            )
        };
        #[cfg(test)]
        let request = || {
            if inject {
                Err(HipError(OOM))
            } else {
                request()
            }
        };
        #[cfg(test)]
        let acknowledge = || if inject { Ok(()) } else { acknowledge() };
        let Some(raw) =
            optional_allocation(check_prior, request, acknowledge, || stream.synchronize())?
        else {
            return Ok(None);
        };
        let buffer = adopt(
            raw,
            // Successful hipMalloc allocated the requested words on the stream device.
            |raw| unsafe { stream.upgrade_device_ptr(raw as sys::hipDeviceptr_t, words) },
            free,
        )?;
        Ok(Some(Self(Some(buffer))))
    }

    pub(in crate::rocm) fn buffer(&self) -> &HipSlice<T> {
        self.0.as_ref().unwrap()
    }

    pub(in crate::rocm) fn buffer_mut(&mut self) -> &mut HipSlice<T> {
        self.0.as_mut().unwrap()
    }
}

pub(in crate::rocm) struct DenseKv(DevicePage);

impl DenseKv {
    pub(in crate::rocm) fn allocate(
        stream: &Arc<HipStream>,
        words: usize,
    ) -> Result<Option<Self>, HipError> {
        let Some(page) = DevicePage::allocate_words(
            stream,
            words,
            #[cfg(test)]
            false,
        )?
        else {
            return Ok(None);
        };
        let mut dense = Self(page);
        stream.memset_zeros(dense.buffer_mut())?;
        Ok(Some(dense))
    }

    pub(in crate::rocm) fn buffer(&self) -> &HipSlice<u16> {
        self.0.buffer()
    }

    pub(in crate::rocm) fn buffer_mut(&mut self) -> &mut HipSlice<u16> {
        self.0.buffer_mut()
    }
}

impl Drop for DenseKv {
    fn drop(&mut self) {
        // Error paths also retire a partly copied candidate before freeing it.
        fence_for_drop(self.buffer().stream());
    }
}

pub(in crate::rocm) fn fence_for_drop(stream: &HipStream) {
    // Deferred wrapper errors must not skip the actual stream drain.
    if let Err(error) = result::device::set_device(stream.context().ordinal() as i32) {
        eprintln!("bind GPU KV pager for retirement: {error}");
    }
    if let Err(error) = result::stream::synchronize(stream.hip_stream()) {
        eprintln!("drain GPU KV pager: {error}");
    }
}

fn free(raw: u64) {
    if let Err(error) = result::free_sync(raw) {
        eprintln!("free synchronous GPU KV page: {error}");
    }
}

impl<T> DedicatedBuffer<T> {
    pub(in crate::rocm) fn retire(mut self) -> Result<(), HipError> {
        self.release()
    }

    fn release(&mut self) -> Result<(), HipError> {
        let Some(buffer) = self.0.take() else {
            return Ok(());
        };
        let stream = Arc::clone(buffer.stream());
        let (raw, _) = buffer.leak();
        result::device::set_device(stream.context().ordinal() as i32)?;
        result::free_sync(raw as u64)
    }
}

impl<T> Drop for DedicatedBuffer<T> {
    fn drop(&mut self) {
        if let Err(error) = self.release() {
            eprintln!("retire synchronous device allocation: {error}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn only_allocation_oom_runs_fallback_checks() {
        let error = sys::hipError_t::hipErrorInvalidValue;
        let outcome = optional_allocation(
            || Ok(()),
            || Err::<(), _>(HipError(error)),
            || panic!(),
            || panic!(),
        );
        assert_eq!(outcome.unwrap_err().0, error);
        assert_eq!(
            optional_allocation(|| Ok(()), || Ok(17), || panic!(), || panic!()).unwrap(),
            Some(17)
        );
        let step = Cell::new(0);
        let outcome = optional_allocation(
            || Ok(()),
            || Err::<(), _>(HipError(OOM)),
            || {
                assert_eq!(step.replace(1), 0);
                Ok(())
            },
            || {
                assert_eq!(step.replace(2), 1);
                Ok(())
            },
        );
        assert_eq!(outcome.unwrap(), None);
        assert_eq!(step.get(), 2);
    }

    #[test]
    fn independent_latch_or_async_error_propagates() {
        let error = sys::hipError_t::hipErrorIllegalAddress;
        let outcome = optional_allocation(
            || Ok(()),
            || Err::<(), _>(HipError(OOM)),
            || Err(HipError(error)),
            || panic!(),
        );
        assert_eq!(outcome.unwrap_err().0, error);
        let outcome = optional_allocation(
            || Ok(()),
            || Err::<(), _>(HipError(OOM)),
            || Ok(()),
            || Err(HipError(error)),
        );
        assert_eq!(outcome.unwrap_err().0, error);
    }

    #[test]
    fn dirty_prior_status_and_unrelated_latch_are_never_consumed() {
        let error = sys::hipError_t::hipErrorIllegalAddress;
        let failed = optional_allocation(
            || Err(HipError(error)),
            || panic!(),
            || panic!(),
            || panic!(),
        );
        let failed: Result<Option<()>, HipError> = failed;
        assert_eq!(failed.unwrap_err().0, error);
        assert_eq!(
            acknowledge_page_oom(|| error, || panic!()).unwrap_err().0,
            error
        );
        acknowledge_page_oom(|| OOM, || OOM).unwrap();
    }

    #[test]
    fn adoption_failure_frees_raw_allocation_once_and_never_falls_back() {
        let freed = Cell::new(0);
        let outcome = adopt(
            42,
            |raw| {
                assert_eq!(raw, 42);
                Err::<(), _>(HipError(OOM))
            },
            |raw| {
                assert_eq!(raw, 42);
                freed.set(freed.get() + 1);
            },
        );
        assert_eq!(freed.get(), 1);
        assert_eq!(outcome.unwrap_err().0, OOM);
        assert_eq!(adopt(42, Ok, |_| panic!()).unwrap(), 42);
    }
}
