use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[cfg(all(feature = "rocm", feature = "cuda"))]
compile_error!("enable either `rocm` or `cuda`, not both");

#[cfg(not(any(feature = "q4", feature = "iq3")))]
compile_error!("enable at least one weight format feature (`q4` and/or `iq3`, e.g. `rocm-q4`, `rocm-iq3`, or `rocm,q4,iq3`) with `rocm` or `cuda`");

#[cfg(feature = "rocm")]
#[path = "rocm.rs"]
mod imp;

#[cfg(feature = "cuda")]
#[path = "cuda.rs"]
mod imp;

pub(crate) use imp::*;

#[cfg(feature = "serve")]
pub(super) fn fail_if_context_lost(error: &crate::GpuError) {
    if error.is_context_lost() {
        inkspren_serve::worker_failed(error.safe_diagnostic());
    }
}

// Shared with non-server callers; only a serving worker owns the fail-stop policy.
pub(super) fn before_cleanup(_error: &crate::GpuError) {
    #[cfg(feature = "serve")]
    if inkspren_serve::driving_worker() {
        fail_if_context_lost(_error);
    }
}

pub(super) fn guard_cleanup<T>(result: Result<T, Error>) -> Result<T, Error> {
    if let Err(error) = &result {
        #[cfg(feature = "serve")]
        if inkspren_serve::driving_worker() && context_lost(error) {
            inkspren_serve::worker_failed(format!("{BACKEND_NAME} driver status {:?}", error.0));
        }
        let _ = error;
    }
    result
}

/// A live prefix of a page-locked host buffer. A DMA through it keeps the owner's copy
/// event: the copy waits for the previous reader and records itself, so `as_slice` fences it.
pub(crate) struct HostPrefix<'a, S: ?Sized>(pub &'a mut S, pub usize);

impl<T, S: HostSlice<T> + ?Sized> HostSlice<T> for HostPrefix<'_, S> {
    fn len(&self) -> usize {
        self.1
    }

    unsafe fn stream_synced_slice<'a>(&'a self, stream: &'a Stream) -> (&'a [T], SyncOnDrop<'a>) {
        let (values, guard) = unsafe { self.0.stream_synced_slice(stream) };
        (&values[..self.1], guard)
    }

    unsafe fn stream_synced_mut_slice<'a>(
        &'a mut self,
        stream: &'a Stream,
    ) -> (&'a mut [T], SyncOnDrop<'a>) {
        let (values, guard) = unsafe { self.0.stream_synced_mut_slice(stream) };
        (&mut values[..self.1], guard)
    }
}

pub(crate) struct HostRange<'a, S: ?Sized>(pub &'a mut S, pub std::ops::Range<usize>);

impl<T, S: HostSlice<T> + ?Sized> HostSlice<T> for HostRange<'_, S> {
    fn len(&self) -> usize {
        self.1.len()
    }

    unsafe fn stream_synced_slice<'a>(&'a self, stream: &'a Stream) -> (&'a [T], SyncOnDrop<'a>) {
        let (values, guard) = unsafe { self.0.stream_synced_slice(stream) };
        (&values[self.1.clone()], guard)
    }

    unsafe fn stream_synced_mut_slice<'a>(
        &'a mut self,
        stream: &'a Stream,
    ) -> (&'a mut [T], SyncOnDrop<'a>) {
        let (values, guard) = unsafe { self.0.stream_synced_mut_slice(stream) };
        (&mut values[self.1.clone()], guard)
    }
}

#[cfg(test)]
mod tests;
