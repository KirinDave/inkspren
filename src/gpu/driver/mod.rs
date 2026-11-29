use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[cfg(all(feature = "rocm", feature = "cuda"))]
compile_error!("enable either `rocm` or `cuda`, not both");

#[cfg(feature = "rocm")]
#[path = "rocm.rs"]
mod imp;

#[cfg(feature = "cuda")]
#[path = "cuda.rs"]
mod imp;

pub(in crate::gpu) use imp::*;

#[cfg(feature = "serve")]
pub(super) fn lost_context<'a>(mut error: &'a (dyn std::error::Error + 'static)) -> Option<&'a Error> {
    loop {
        let lost = error.downcast_ref::<Error>().filter(|err| context_lost(err));
        if lost.is_some() {
            return lost;
        }
        error = error.source()?;
    }
}

// Shared with non-server callers; only a serving worker owns the fail-stop policy.
pub(super) fn before_cleanup(_error: &(dyn std::error::Error + 'static)) {
    #[cfg(feature = "serve")]
    if crate::serve::driving_worker() {
        if let Some(error) = lost_context(_error) {
            crate::serve::worker_failed(error);
        }
    }
}

pub(super) fn guard_cleanup<T>(result: Result<T, Error>) -> Result<T, Error> {
    if let Err(error) = &result {
        before_cleanup(error);
    }
    result
}

/// A live prefix of a page-locked host buffer. A DMA through it keeps the owner's copy
/// event: the copy waits for the previous reader and records itself, so `as_slice` fences it.
pub(in crate::gpu) struct HostPrefix<'a, S: ?Sized>(pub &'a mut S, pub usize);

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

#[cfg(test)]
mod tests;
