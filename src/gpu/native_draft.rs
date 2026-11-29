//! ROCm producers with stream-ordered proposal and committed-feature borrowing.

use super::{driver, model::E, Engine, Result};
use crate::assets::{DraftAssets, DraftKind};
use crate::gguf::{T_F32, T_Q4_K, T_Q5_K};
use driver::{Buffer, DevicePtr, Stream};
use std::{
    ffi::{c_char, c_void, CStr, CString},
    os::unix::ffi::OsStrExt,
    ptr::{self, NonNull},
    sync::{Arc, Weak},
};

#[repr(C)]
struct Config {
    kind: u32,
    target_extent: i32,
    weights_path: *const c_char,
    shortlist_path: *const c_char,
    stream: *mut c_void,
    embedding: *const u8,
    head: *const u8,
    norm: *const f32,
}

unsafe extern "C" {
    fn ink_draft_open(config: &Config, error: *mut c_char, len: usize) -> *mut c_void;
    #[cfg(feature = "serve")]
    fn ink_draft_fork_context(draft: *const c_void, error: *mut c_char, len: usize) -> *mut c_void;
    #[cfg(feature = "serve")]
    fn ink_draft_context_bytes(draft: *const c_void) -> usize;
    fn ink_draft_close(draft: *mut c_void);
    fn ink_draft_reset(draft: *mut c_void, error: *mut c_char, len: usize) -> i32;
    fn ink_draft_seek_empty(draft: *mut c_void, pos: i32, error: *mut c_char, len: usize) -> i32;
    #[cfg(feature = "serve")]
    fn ink_draft_supports_seek_empty(draft: *const c_void) -> i32;
    fn ink_draft_commit(
        draft: *mut c_void,
        features: *const u16,
        ids: *const u32,
        pos: i32,
        n: i32,
        error: *mut c_char,
        len: usize,
    ) -> i32;
    fn ink_draft_propose(
        draft: *mut c_void,
        anchor: i32,
        pos: i32,
        tokens: &mut *const i32,
        error: *mut c_char,
        len: usize,
    ) -> i32;
    fn ink_draft_bytes(draft: *mut c_void, bytes: &mut [usize; 2]);
    fn ink_draft_checkpoint_bytes(draft: *const c_void, pos: i32) -> usize;
    fn ink_draft_checkpoint_save(
        draft: *mut c_void,
        pos: i32,
        error: *mut c_char,
        len: usize,
    ) -> *mut c_void;
    fn ink_draft_checkpoint_restore(
        draft: *mut c_void,
        snapshot: *const c_void,
        error: *mut c_char,
        len: usize,
    ) -> i32;
    fn ink_draft_checkpoint_close(snapshot: *mut c_void);
}

#[derive(Debug)]
struct NativeError {
    operation: &'static str,
    detail: String,
}

impl std::fmt::Display for NativeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "native draft {}: {}", self.operation, self.detail)
    }
}

impl std::error::Error for NativeError {}

fn native_error(operation: &'static str, buffer: &[c_char; 512]) -> Box<dyn std::error::Error> {
    // Native errors are NUL terminated within the supplied buffer.
    let detail = unsafe { CStr::from_ptr(buffer.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    Box::new(NativeError { operation, detail })
}

/// A single producer. Consumers enqueue on this stream and use a proposal before reset or reuse.
pub(in crate::gpu) struct Drafter {
    handle: NonNull<c_void>,
    stream: Arc<Stream>,
    identity: Arc<()>,
    aligned: Option<Weak<()>>,
    #[cfg(feature = "serve")]
    _weight_owner: Option<Arc<std::sync::Mutex<Self>>>,
}

// Ownership can move, but all submissions go through an exclusive mutable reference and bind the
// owning HIP context. Both target and producer lifetimes are kept by the engine owner.
unsafe impl Send for Drafter {}

impl Drafter {
    /// # Safety
    /// `e` must keep its stable host embedding mapping and resident head alive until the returned
    /// producer is dropped. Do not evict or replace those allocations while the producer is live.
    pub(in crate::gpu) unsafe fn open(
        e: &Engine,
        paths: &DraftAssets,
    ) -> Result<Self> {
        let g = &e.model.g;
        let emb = g.tensor("token_embd.weight");
        let head = g.tensor("output.weight");
        let norm = g.tensor("token_embd_norm.weight");
        if emb.ne != [E as u64, 201_024]
            || head.ne != emb.ne
            || norm.ne != [E as u64]
            || (emb.ty, head.ty, norm.ty) != (T_Q4_K, T_Q5_K, T_F32)
            || e.model.n_vocab != 200_058
        {
            return Err(
                "native drafts require the supported IQ3 target embedding, head and norm".into(),
            );
        }
        let weights_path = CString::new(paths.model.as_os_str().as_bytes())?;
        let shortlist_path = paths
            .shortlist
            .as_ref()
            .map(|path| CString::new(path.as_os_str().as_bytes()))
            .transpose()?;
        let stream = Arc::clone(&e.device.stream);
        driver::bind_stream_device(&stream)?;
        let config = Config {
            kind: match paths.kind {
                DraftKind::DSpark => 1,
                DraftKind::DFlash2 => 2,
            },
            target_extent: e.position_limit().try_into()?,
            weights_path: weights_path.as_ptr(),
            shortlist_path: shortlist_path
                .as_ref()
                .map_or(ptr::null(), |path| path.as_ptr()),
            stream: driver::raw_stream_ptr(&stream),
            embedding: g.bytes(emb).as_ptr(),
            head: e.device.resident_draft_head(e.model.output)?,
            norm: g.bytes(norm).as_ptr().cast(),
        };
        let mut error = [0; 512];
        let handle =
            NonNull::new(unsafe { ink_draft_open(&config, error.as_mut_ptr(), error.len()) })
                .ok_or_else(|| native_error("open", &error))?;
        Ok(Self {
            handle,
            stream,
            identity: Arc::new(()),
            aligned: None,
            #[cfg(feature = "serve")]
            _weight_owner: None,
        })
    }

    #[cfg(feature = "serve")]
    pub(in crate::gpu) fn fork_context(owner: &Arc<std::sync::Mutex<Self>>) -> Result<Self> {
        let parent = owner.lock().unwrap();
        let stream = Arc::clone(&parent.stream);
        driver::bind_stream_device(&stream)?;
        let mut error = [0; 512];
        let handle = NonNull::new(unsafe {
            ink_draft_fork_context(parent.handle.as_ptr(), error.as_mut_ptr(), error.len())
        }).ok_or_else(|| native_error("allocate context", &error))?;
        Ok(Self { handle, stream, identity: Arc::clone(&parent.identity), aligned: None, _weight_owner: Some(Arc::clone(owner)) })
    }

    #[cfg(feature = "serve")]
    pub(in crate::gpu) fn context_bytes(&self) -> usize {
        unsafe { ink_draft_context_bytes(self.handle.as_ptr()) }
    }

    pub(in crate::gpu) fn bytes(&self) -> [usize; 2] {
        let mut bytes = [0; 2];
        unsafe { ink_draft_bytes(self.handle.as_ptr(), &mut bytes) };
        bytes
    }

    pub(in crate::gpu) fn reset(&mut self) -> Result<()> {
        self.invalidate_checkpoint();
        driver::bind_stream_device(&self.stream)?;
        let mut error = [0; 512];
        if unsafe { ink_draft_reset(self.handle.as_ptr(), error.as_mut_ptr(), error.len()) } != 0 {
            return Err(native_error("reset", &error));
        }
        Ok(())
    }

    /// Resets a tagged sliding-window drafter (DFlash2) to an empty history at `pos`.
    /// Returns `Ok(false)` when the active drafter (DSpark) requires contiguous full history.
    pub(in crate::gpu) fn seek_empty(&mut self, pos: usize) -> Result<bool> {
        self.invalidate_checkpoint();
        let pos = i32::try_from(pos)?;
        driver::bind_stream_device(&self.stream)?;
        let mut error = [0; 512];
        match unsafe {
            ink_draft_seek_empty(self.handle.as_ptr(), pos, error.as_mut_ptr(), error.len())
        } {
            0 => Ok(true),
            1 => Ok(false),
            _ => Err(native_error("seek empty", &error)),
        }
    }

    #[cfg(feature = "serve")]
    pub(in crate::gpu) fn supports_seek_empty(&self) -> bool {
        unsafe { ink_draft_supports_seek_empty(self.handle.as_ptr()) != 0 }
    }

    /// Commits a contiguous prefix of the current device tap lease, starting at row zero.
    pub(in crate::gpu) fn commit(
        &mut self,
        stream: &Stream,
        pos: usize,
        ids: &[u32],
        buf: &Buffer<u16>,
    ) -> Result<()> {
        self.invalidate_checkpoint();
        assert!(ptr::eq(stream, &*self.stream));
        assert!(!ids.is_empty() && ids.len() <= buf.len() / (4 * E));
        let end = pos
            .checked_add(ids.len())
            .ok_or("draft position overflow")?;
        i32::try_from(end)?;
        let pos = i32::try_from(pos)?;
        let rows = i32::try_from(ids.len())?;
        driver::bind_stream_device(stream)?;
        let (features, _guard) = buf.device_ptr(stream);
        let mut error = [0; 512];
        let status = unsafe {
            ink_draft_commit(
                self.handle.as_ptr(),
                features as *const u16,
                ids.as_ptr(),
                pos,
                rows,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(native_error("commit", &error));
        }
        Ok(())
    }

    /// Enqueues a full seven-ID proposal; this address is valid on the same stream until reuse.
    pub(in crate::gpu) fn propose_device(&mut self, root: u32, pos: usize) -> Result<*const i32> {
        self.invalidate_checkpoint();
        driver::bind_stream_device(&self.stream)?;
        let mut error = [0; 512];
        let mut tokens = ptr::null();
        let status = unsafe {
            ink_draft_propose(
                self.handle.as_ptr(),
                root.try_into()?,
                pos.try_into()?,
                &mut tokens,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(native_error("propose", &error));
        }
        Ok(tokens)
    }
}

pub(in crate::gpu) struct Checkpoint {
    handle: NonNull<c_void>,
    producer: Arc<()>,
    aligned: Arc<()>,
    pos: usize,
}

impl Drop for Checkpoint {
    fn drop(&mut self) {
        // The snapshot has no device allocations and does not borrow the producer.
        unsafe { ink_draft_checkpoint_close(self.handle.as_ptr()) };
    }
}

impl Drafter {
    fn invalidate_checkpoint(&mut self) {
        self.aligned = None;
    }

    pub(super) fn checkpoint_bytes(&self, pos: usize) -> Option<u64> {
        let bytes =
            unsafe { ink_draft_checkpoint_bytes(self.handle.as_ptr(), pos.try_into().ok()?) };
        (bytes != 0).then_some((bytes + size_of::<Checkpoint>()) as u64)
    }

    pub(super) fn save_checkpoint(&mut self, pos: usize) -> Result<Checkpoint> {
        driver::bind_stream_device(&self.stream)?;
        let mut error = [0; 512];
        let handle = NonNull::new(unsafe {
            ink_draft_checkpoint_save(
                self.handle.as_ptr(),
                pos.try_into()?,
                error.as_mut_ptr(),
                error.len(),
            )
        })
        .ok_or_else(|| native_error("save checkpoint", &error))?;
        let aligned = Arc::new(());
        self.aligned = Some(Arc::downgrade(&aligned));
        Ok(Checkpoint {
            handle,
            producer: Arc::clone(&self.identity),
            aligned,
            pos,
        })
    }

    /// `Some(true)` reuses the unmodified live state; `Some(false)` transfers the image.
    pub(super) fn restore_checkpoint(
        &mut self,
        pos: usize,
        image: &Checkpoint,
    ) -> Result<Option<bool>> {
        if pos != image.pos || !Arc::ptr_eq(&self.identity, &image.producer) {
            return Ok(None);
        }
        if self
            .aligned
            .as_ref()
            .and_then(Weak::upgrade)
            .is_some_and(|state| Arc::ptr_eq(&state, &image.aligned))
        {
            return Ok(Some(true));
        }
        self.aligned = None;
        driver::bind_stream_device(&self.stream)?;
        let mut error = [0; 512];
        if unsafe {
            ink_draft_checkpoint_restore(
                self.handle.as_ptr(),
                image.handle.as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        } != 0
        {
            return Err(native_error("restore checkpoint", &error));
        }
        self.aligned = Some(Arc::downgrade(&image.aligned));
        Ok(Some(false))
    }
}

impl Drop for Drafter {
    fn drop(&mut self) {
        let _ = driver::bind_stream_device(&self.stream);
        // Native destruction drains the producer stream before releasing its allocations.
        unsafe { ink_draft_close(self.handle.as_ptr()) };
    }
}
