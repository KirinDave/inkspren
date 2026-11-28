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
