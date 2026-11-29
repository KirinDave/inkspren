use crate::experts::dispatch::{stack_span, ExpertRows, PostOffsets};
use crate::model::{ExpertScale, Iq3Experts, E, FF, NEXP, TOPK};
use crate::Result;
use inkspren_core::gguf::{T_IQ2_S, T_IQ2_XS, T_IQ2_XXS, T_IQ3_XXS, T_IQ4_NL, T_NVFP4};
use crate::driver::{Buffer, DevicePtr, DevicePtrMut, Event, Stream};
use std::ffi::{c_char, c_void, CStr};
use std::ptr::{self, NonNull};
use std::sync::Arc;

const EVENT_SLOTS: usize = 256;

#[repr(C)]
#[derive(Default)]
struct PostDesc {
    history: *mut f32,
    convw: *const f32,
    residual: *const f32,
    out: *mut f32,
}

#[repr(C)]
struct WeightDesc {
    gu: *const c_void,
    down: *const c_void,
    gu_bytes: usize,
    down_bytes: usize,
    gu_scale: *const f32,
    down_scale: *const f32,
    gu_type: u32,
    down_type: u32,
    beta: f32,
    linear_beta: f32,
    post: PostDesc,
}

type OpenFn = unsafe extern "C" fn(ordinal: i32, capacity: i32, out: *mut *mut c_void) -> i32;
type CloseFn = unsafe extern "C" fn(handle: *mut c_void);
type ErrorFn = unsafe extern "C" fn(status: i32) -> *const c_char;
type SubmitFn = unsafe extern "C" fn(
    handle: *mut c_void,
    weights: *const WeightDesc,
    native_stream: *mut c_void,
    ready: *mut c_void,
    done: *mut c_void,
    retired: *mut c_void,
    x: *const f32,
    x_stride: i32,
    routes: *const f32,
    route_stride: i32,
    y: *mut f32,
    y_stride: i32,
    tokens: i32,
) -> i32;
struct Library(NonNull<c_void>);

impl Drop for Library {
    fn drop(&mut self) {
        // The owning bridge drains work and closes its native handle first.
        unsafe { libc::dlclose(self.0.as_ptr()) };
    }
}

pub(crate) struct BridgeApi {
    _library: Library,
    open: OpenFn,
    close: CloseFn,
    error: ErrorFn,
    submit: SubmitFn,
}

impl BridgeApi {
    pub(crate) fn load(path: &std::path::Path) -> Result<Self> {
        use std::{ffi::CString, os::unix::ffi::OsStrExt};
        let path = path
            .canonicalize()
            .map_err(|error| crate::ModelError::BridgeLoadFailed {
                path: path.display().to_string().into(),
                detail: error.to_string().into(),
            })?;
        let filename = CString::new(path.as_os_str().as_bytes())?;
        let library = Library(
            NonNull::new(unsafe {
                // The GGML companion registers a process-global C++ terminate
                // handler. Keep its code mapped after the per-model handle closes.
                libc::dlopen(
                    filename.as_ptr(),
                    libc::RTLD_NOW | libc::RTLD_LOCAL | libc::RTLD_NODELETE,
                )
            })
            .ok_or_else(|| crate::ModelError::BridgeLoadFailed {
                path: path.display().to_string().into(),
                detail: loader_error().into(),
            })?,
        );
        macro_rules! symbol {
            ($ty:ty, $name:expr) => {{
                let ptr = unsafe { libc::dlsym(library.0.as_ptr(), $name.as_ptr()) };
                if ptr.is_null() {
                    return Err(crate::ModelError::BridgeLoadFailed {
                        path: path.display().to_string().into(),
                        detail: loader_error().into(),
                    }
                    .into());
                }
                // The companion uses the corresponding exported C ABI. Its
                // library stays open for the lifetime of every function pointer.
                unsafe { std::mem::transmute::<*mut c_void, $ty>(ptr) }
            }};
        }
        let abi = symbol!(unsafe extern "C" fn() -> u32, c"erisinky_iq3_abi");
        if unsafe { abi() } != 1 {
            return Err(crate::ModelError::BridgeUnsupportedAbi {
                path: path.display().to_string().into(),
            }
            .into());
        }
        Ok(Self {
            open: symbol!(OpenFn, c"erisinky_iq3_open"),
            close: symbol!(CloseFn, c"erisinky_iq3_close"),
            error: symbol!(ErrorFn, c"erisinky_iq3_error"),
            submit: symbol!(SubmitFn, c"erisinky_iq3_submit"),
            _library: library,
        })
    }
}

fn loader_error() -> String {
    let error = unsafe { libc::dlerror() };
    if error.is_null() {
        "unknown loader error".into()
    } else {
        unsafe { CStr::from_ptr(error) }
            .to_string_lossy()
            .into_owned()
    }
}

fn check(api: &BridgeApi, status: i32, op: &'static str) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    // HIP and the bridge return process-lifetime NUL-terminated error strings.
    let message = unsafe { CStr::from_ptr((api.error)(status)) }
        .to_string_lossy()
        .into_owned();
    Err(crate::ModelError::BridgeOperationFailed {
        op,
        status,
        message: message.into(),
    }
    .into())
}

fn scale_pointer(scale: ExpertScale, base: *const u8, len: usize) -> Result<*const f32> {
    let off = scale.pb_offset() as usize;
    if !off.is_multiple_of(size_of::<f32>()) || off + NEXP * size_of::<f32>() > len {
        return Err(crate::ModelError::BridgeInvalidScaleTable.into());
    }
    Ok(base.wrapping_add(off).cast())
}

struct Events {
    ready: Event,
    done: Event,
    retired: Event,
    used: bool,
}

pub(crate) struct Bridge {
    api: BridgeApi,
    raw: NonNull<c_void>,
    stream: Arc<Stream>,
    capacity: usize,
    events: Vec<Events>,
    next: usize,
}

impl Bridge {
    pub fn new(stream: &Arc<Stream>, capacity: usize, api: BridgeApi) -> Result<Self> {
        let ctx = stream.context();
        let ordinal = i32::try_from(ctx.ordinal())?;
        let events = (0..EVENT_SLOTS)
            .map(|_| -> Result<_> {
                Ok(Events {
                    ready: ctx.new_event(None)?,
                    done: ctx.new_event(None)?,
                    retired: ctx.new_event(None)?,
                    used: false,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut raw = ptr::null_mut();
        // The handle is exclusive to this Bridge and released in Drop.
        check(
            &api,
            unsafe { (api.open)(ordinal, i32::try_from(capacity)?, &mut raw) },
            "open",
        )?;
        Ok(Self {
            api,
            raw: NonNull::new(raw).ok_or(crate::ModelError::BridgeNullHandle)?,
            stream: Arc::clone(stream),
            capacity,
            events,
            next: 0,
        })
    }

    /// Enqueue resident GU → SITU → down → routed sum on the bridge, ordered
    /// after native producers and before every later consumer on this stream.
    ///
    /// # Safety
    /// `weights` and `pb` must contain the initialized, resident data for
    /// `experts`, including the exact zero guard following each expert stack.
    /// Each route row must come from the native top-k producer: eight distinct
    /// integral physical IDs in [0, NEXP) followed by eight route weights.
    /// Fused singleton post output and residual must be distinct from each other
    /// and from the routed input, weights and sum spans in the activation arena.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn submit(
        &mut self,
        weights: &Buffer<u8>,
        pb: &Buffer<u8>,
        experts: &Iq3Experts,
        arena: &mut Buffer<f32>,
        rows: ExpertRows,
        beta: f32,
        linear_beta: f32,
        post: Option<(&mut Buffer<f32>, PostOffsets)>,
    ) -> Result<()> {
        let stream = &self.stream;
        if ![weights.stream(), pb.stream(), arena.stream()]
            .into_iter()
            .all(|owner| Arc::ptr_eq(owner, stream))
        {
            return Err(crate::ModelError::BridgeStreamMismatch.into());
        }
        rows.validate(arena.len(), self.capacity)?;
        let (gu, down, scales) = match *experts {
            Iq3Experts::Scaled {
                gu,
                gu_scale,
                down,
                down_scale,
            } => (gu.matrix(), down.matrix(), Some((gu_scale, down_scale))),
            Iq3Experts::Unscaled { gu, down } => (gu.matrix(), down.matrix(), None),
            Iq3Experts::Mixed { .. } => {
                return Err(crate::ModelError::MixedIqRequiresNativeExperts.into())
            }
        };
        if !matches!(gu.ty, T_IQ2_XXS | T_IQ2_XS | T_IQ2_S | T_IQ3_XXS)
            || !matches!(down.ty, T_NVFP4 | T_IQ4_NL)
        {
            return Err(crate::ModelError::BridgeUnsupportedStackFormat.into());
        }
        let gu_span = stack_span(gu, E, weights.len())?;
        let down_span = stack_span(down, FF, weights.len())?;
        if gu_span.start < down_span.end && down_span.start < gu_span.end {
            return Err(crate::ModelError::BridgeOverlappingStacks.into());
        }
        let (w, _weights_read) = weights.device_ptr(stream);
        let (pb_ptr, _pb_read) = pb.device_ptr(stream);
        let (gu_scale, down_scale) = match scales {
            Some((gs, ds)) => (
                scale_pointer(gs, pb_ptr.cast(), pb.len())?,
                scale_pointer(ds, pb_ptr.cast(), pb.len())?,
            ),
            None => (ptr::null(), ptr::null()),
        };
        let mut desc = WeightDesc {
            gu: w.cast::<u8>().wrapping_add(gu_span.start).cast(),
            down: w.cast::<u8>().wrapping_add(down_span.start).cast(),
            gu_bytes: gu_span.len(),
            down_bytes: down_span.len(),
            gu_scale,
            down_scale,
            gu_type: gu.ty,
            down_type: down.ty,
            beta,
            linear_beta,
            post: PostDesc::default(),
        };
        let events = &mut self.events[self.next];
        if events.used && !crate::driver::event_is_complete(&events.retired)? {
            events.retired.synchronize()?;
        }
        // The router (graph or ordinary launch) and this projection share the native stream.
        // The companion's ready wait consumes the scratch; the done wait orders its next reuse.
        let arena_len = arena.len();
        let (a, _arena_access) = arena.device_ptr_mut(stream);
        let a = a.cast::<f32>();
        // CS is a native-stream operand as well, held through the retirement wait.
        let _history_access = if let Some((cs, post)) = post {
            let PostOffsets {
                history,
                convw,
                residual,
                out,
            } = post;
            let (history, convw, residual, out) = (
                history as usize,
                convw as usize,
                residual as usize,
                out as usize,
            );
            let fits =
                |offset: usize, width, len| offset.checked_add(width).is_some_and(|end| end <= len);
            if rows.tokens != 1
                || !Arc::ptr_eq(cs.stream(), stream)
                || !fits(history, 3 * E, cs.len())
                || !convw.is_multiple_of(size_of::<f32>())
                || !fits(convw, 4 * E * size_of::<f32>(), pb.len())
                || !fits(residual, E, arena_len)
                || !fits(out, E, arena_len)
                || [residual..residual + E, out..out + E]
                    .iter()
                    .enumerate()
                    .any(|(i, span)| {
                        let overlaps =
                            |start, width| span.start < start + width && start < span.end;
                        overlaps(rows.x, E)
                            || overlaps(rows.routes, 2 * TOPK)
                            || overlaps(rows.y, E)
                            || (i == 0 && overlaps(out, E))
                    })
            {
                return Err(crate::ModelError::BridgeInvalidFusedPost.into());
            }
            let (h, access) = cs.device_ptr_mut(stream);
            desc.post = PostDesc {
                history: h.cast::<f32>().wrapping_add(history),
                convw: pb_ptr.cast::<u8>().wrapping_add(convw).cast(),
                residual: a.wrapping_add(residual),
                out: a.wrapping_add(out),
            };
            Some(access)
        } else {
            None
        };
        // All pointer guards live until the native wait has been enqueued.
        // Retiring on the native stream proves both records and waits completed.
        let status = unsafe {
            (self.api.submit)(
                self.raw.as_ptr(),
                &desc,
                crate::driver::raw_stream_ptr(stream),
                crate::driver::raw_event_ptr(&events.ready),
                crate::driver::raw_event_ptr(&events.done),
                crate::driver::raw_event_ptr(&events.retired),
                a.wrapping_add(rows.x),
                rows.stride,
                a.wrapping_add(rows.routes),
                rows.stride,
                a.wrapping_add(rows.y),
                rows.stride,
                rows.tokens as i32,
            )
        };
        check(&self.api, status, "submit")?;
        events.used = true;
        self.next = (self.next + 1) % self.events.len();
        Ok(())
    }
}

impl Drop for Bridge {
    fn drop(&mut self) {
        if let Err(err) = self.stream.synchronize() {
            eprintln!("IQ3 expert bridge drain: {err}");
        }
        // Drain the private stream and free its scratch before dropping events.
        unsafe { (self.api.close)(self.raw.as_ptr()) };
    }
}
