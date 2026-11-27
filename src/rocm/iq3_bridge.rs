use super::model::{ExpertScale, Iq3Experts, E, FF, NEXP, QW, TOPK};
use super::Result;
use crate::gguf::{type_block, T_IQ2_S, T_IQ2_XS, T_IQ2_XXS, T_IQ3_XXS, T_IQ4_NL, T_NVFP4};
use rocmrc::hiprtc::Hsaco;
use rocmrc::{
    DevicePtr, DevicePtrMut, HipEvent, HipFunction, HipSlice, HipStream, LaunchConfig,
    PushKernelArg,
};
use std::ffi::{c_char, c_void, CStr};
use std::ops::Range;
use std::ptr::{self, NonNull};
use std::sync::Arc;

const EVENT_SLOTS: usize = 256;
const GUARD_WIDTH: usize = 512;

#[repr(C)]
#[derive(Default)]
struct PostDesc {
    history: *mut f32,
    convw: *const f32,
    residual: *const f32,
    out: *mut f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct PostOffsets {
    pub history: u32,
    pub convw: u32,
    pub residual: u32,
    pub out: u32,
}

// Matches the 16-byte kernel parameter in routed_gu.hip.
unsafe impl rocmrc::DeviceRepr for PostOffsets {}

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
type SubmitGuFn = unsafe extern "C" fn(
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
    gu: *const f32,
) -> i32;

struct Library(NonNull<c_void>);

impl Drop for Library {
    fn drop(&mut self) {
        // The owning bridge drains work and closes its native handle first.
        unsafe { libc::dlclose(self.0.as_ptr()) };
    }
}

pub(super) struct BridgeApi {
    _library: Library,
    open: OpenFn,
    close: CloseFn,
    error: ErrorFn,
    submit: SubmitFn,
    submit_gu: Option<SubmitGuFn>,
}

impl BridgeApi {
    pub(super) fn load(path: &std::path::Path) -> Result<Self> {
        use std::{ffi::CString, os::unix::ffi::OsStrExt};
        let path = path
            .canonicalize()
            .map_err(|error| format!("open IQ3 expert bridge {}: {error}", path.display()))?;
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
            .ok_or_else(|| {
                format!(
                    "open IQ3 expert bridge {}: {}",
                    path.display(),
                    loader_error()
                )
            })?,
        );
        macro_rules! symbol {
            ($ty:ty, $name:expr) => {{
                let ptr = unsafe { libc::dlsym(library.0.as_ptr(), $name.as_ptr()) };
                if ptr.is_null() {
                    return Err(format!(
                        "IQ3 expert bridge {}: {}",
                        path.display(),
                        loader_error()
                    )
                    .into());
                }
                // The companion uses the corresponding exported C ABI. Its
                // library stays open for the lifetime of every function pointer.
                unsafe { std::mem::transmute::<*mut c_void, $ty>(ptr) }
            }};
        }
        let abi = symbol!(unsafe extern "C" fn() -> u32, c"erisinky_iq3_abi");
        if unsafe { abi() } != 1 {
            return Err(format!("IQ3 expert bridge {}: unsupported ABI", path.display()).into());
        }
        let submit_gu = match std::env::var_os("INK_IQ3_NATIVE_GU").as_deref() {
            None => None,
            Some(mode) if mode == "iq3-xxs" => {
                Some(symbol!(SubmitGuFn, c"erisinky_iq3_submit_gu_v1"))
            }
            Some(_) => return Err("INK_IQ3_NATIVE_GU expects iq3-xxs".into()),
        };
        Ok(Self {
            submit_gu,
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

fn check(api: &BridgeApi, status: i32, op: &str) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    // HIP and the bridge return process-lifetime NUL-terminated error strings.
    let message = unsafe { CStr::from_ptr((api.error)(status)) }.to_string_lossy();
    Err(format!("IQ3 expert bridge {op}: {message} ({status})").into())
}

/// F32 element offsets for the oldest token in the native arena.
#[derive(Clone, Copy)]
pub(super) struct ExpertRows {
    pub x: usize,
    pub routes: usize,
    pub y: usize,
    pub stride: i32,
    pub tokens: usize,
}

impl ExpertRows {
    pub(super) fn validate(self, len: usize, capacity: usize) -> Result<()> {
        let invalid = "invalid IQ3 activation arena rows";
        if !(1..=capacity).contains(&self.tokens) {
            return Err(format!(
                "{invalid}: {} tokens exceed bridge capacity {capacity}",
                self.tokens
            )
            .into());
        }
        let mut spans = [
            self.x..self.x.checked_add(E).ok_or(invalid)?,
            self.routes..self.routes.checked_add(2 * TOPK).ok_or(invalid)?,
            self.y..self.y.checked_add(E).ok_or(invalid)?,
        ];
        spans.sort_unstable_by_key(|r| r.start);
        let first = spans[0].start;
        let end = spans[2].end;
        let stride = self.stride as isize;
        let last = stride * (self.tokens as isize - 1);
        if spans.windows(2).any(|pair| pair[0].end > pair[1].start)
            || (self.tokens > 1 && end - first > stride.unsigned_abs())
            || first.checked_add_signed(last.min(0)).is_none()
            || !end
                .checked_add_signed(last.max(0))
                .is_some_and(|e| e <= len)
        {
            return Err(invalid.into());
        }
        Ok(())
    }
}

pub(super) fn stack_span(w: QW, k: usize, len: usize) -> Result<Range<usize>> {
    let invalid = "invalid guarded IQ3 expert stack";
    let start = usize::try_from(w.off)?;
    let (bytes, block) = type_block(w.ty);
    let row = k / block * bytes;
    let expert = row * E;
    let guard = (GUARD_WIDTH - k % GUARD_WIDTH) / block * bytes;
    let end = start.checked_add(expert * NEXP + guard).ok_or(invalid)?;
    if w.k as usize != k
        || w.rows as usize != E
        || w.row_bytes as usize != row
        || w.expert_bytes != expert as u64
        || start % 128 != 0
        || end > len
    {
        return Err(invalid.into());
    }
    Ok(start..end)
}

fn scale_pointer(scale: ExpertScale, base: *const u8, len: usize) -> Result<*const f32> {
    let off = scale.pb_offset() as usize;
    if off % size_of::<f32>() != 0 || off + NEXP * size_of::<f32>() > len {
        return Err("invalid IQ3 expert scale table".into());
    }
    Ok(base.wrapping_add(off).cast())
}

struct Events {
    ready: HipEvent,
    done: HipEvent,
    retired: HipEvent,
    used: bool,
}

struct NativeGu {
    submit: SubmitGuFn,
    visits: usize,
    iq3_xxs: HipFunction,
    output: HipSlice<f32>,
}

impl NativeGu {
    fn new(stream: &Arc<HipStream>, submit: SubmitGuFn) -> Result<Self> {
        let ctx = stream.context();
        let module = ctx.load_module(Hsaco::from_binary(
            include_bytes!(concat!(env!("OUT_DIR"), "/routed_gu.hsaco")).to_vec(),
            ctx.gfx_version()?,
        ))?;
        Ok(Self {
            submit,
            visits: 0,
            iq3_xxs: module.load_function("k_routed_gu_iq3_xxs")?,
            output: stream.alloc_zeros(TOPK * E)?,
        })
    }

    fn project(
        &mut self,
        stream: &Arc<HipStream>,
        weights: &HipSlice<u8>,
        stack: Range<usize>,
        arena: &HipSlice<f32>,
        rows: ExpertRows,
    ) -> Result<()> {
        let stack = weights.slice(stack);
        let x = u32::try_from(rows.x)?;
        let routes = u32::try_from(rows.routes)?;
        // Same checked stack and arena spans as the bridge; this writes all eight GU rows.
        unsafe {
            stream
                .launch_builder(&self.iq3_xxs)
                .arg(&stack)
                .arg(arena)
                .arg(&mut self.output)
                .arg(&x)
                .arg(&routes)
                .launch(LaunchConfig {
                    grid_dim: (E.div_ceil(4) as u32, TOPK as u32, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }
}

pub(super) struct Bridge {
    api: BridgeApi,
    raw: NonNull<c_void>,
    stream: Arc<HipStream>,
    capacity: usize,
    events: Vec<Events>,
    next: usize,
    native: Option<NativeGu>,
}

impl Bridge {
    pub fn new(stream: &Arc<HipStream>, capacity: usize, api: BridgeApi) -> Result<Self> {
        let ctx = stream.context();
        let ordinal = i32::try_from(ctx.ordinal())?;
        let native = api
            .submit_gu
            .map(|submit| NativeGu::new(stream, submit))
            .transpose()?;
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
            raw: NonNull::new(raw).ok_or("IQ3 bridge open returned no handle")?,
            stream: Arc::clone(stream),
            capacity,
            events,
            next: 0,
            native,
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
    pub unsafe fn submit(
        &mut self,
        weights: &HipSlice<u8>,
        pb: &HipSlice<u8>,
        experts: &Iq3Experts,
        arena: &mut HipSlice<f32>,
        rows: ExpertRows,
        beta: f32,
        linear_beta: f32,
        post: Option<(&mut HipSlice<f32>, PostOffsets)>,
        generation: bool,
    ) -> Result<()> {
        let stream = &self.stream;
        if ![weights.stream(), pb.stream(), arena.stream()]
            .into_iter()
            .all(|owner| Arc::ptr_eq(owner, stream))
        {
            return Err("IQ3 expert bridge buffers must belong to its native stream".into());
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
        };
        if !matches!(gu.ty, T_IQ2_XXS | T_IQ2_XS | T_IQ2_S | T_IQ3_XXS)
            || !matches!(down.ty, T_NVFP4 | T_IQ4_NL)
        {
            return Err("unsupported IQ3 expert stack format".into());
        }
        let gu_span = stack_span(gu, E, weights.len())?;
        let down_span = stack_span(down, FF, weights.len())?;
        if gu_span.start < down_span.end && down_span.start < gu_span.end {
            return Err("overlapping IQ3 expert stacks".into());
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
        if events.used && !events.retired.is_complete()? {
            events.retired.synchronize()?;
        }
        // The router (graph or ordinary launch) and this projection share the native stream.
        // The companion's ready wait consumes the scratch; the done wait orders its next reuse.
        let native = self
            .native
            .as_mut()
            .filter(|_| generation && rows.tokens == 1 && gu.ty == T_IQ3_XXS);
        let scratch = if let Some(native) = native {
            native.project(stream, weights, gu_span, arena, rows)?;
            native.visits += 1;
            Some((native.submit, native.output.device_ptr(stream)))
        } else {
            None
        };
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
            let (history, convw, residual, out) =
                (history as usize, convw as usize, residual as usize, out as usize);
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
                return Err("invalid IQ3 fused post operands".into());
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
        macro_rules! invoke {
            ($submit:expr $(, $arg:expr)*) => {
                $submit(
                    self.raw.as_ptr(), &desc, stream.hip_stream().cast(),
                    events.ready.hip_event().cast(), events.done.hip_event().cast(),
                    events.retired.hip_event().cast(), a.wrapping_add(rows.x), rows.stride,
                    a.wrapping_add(rows.routes), rows.stride, a.wrapping_add(rows.y), rows.stride,
                    rows.tokens as i32 $(, $arg)*,
                )
            };
        }
        let status = unsafe {
            if let Some((submit, (gu_ptr, _access))) = &scratch {
                invoke!((*submit), gu_ptr.cast())
            } else {
                invoke!((self.api.submit))
            }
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
        if let Some(native) = &self.native {
            eprintln!("[inkling] native IQ3_XXS GU visits: {}", native.visits);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rocm::arena::Arena;
    use crate::rocm::prefill::PrefillPolicy;

    #[test]
    fn reversed_fast_rows_fit_the_opened_bridge_and_native_arena() {
        let count = PrefillPolicy::Fast.width();
        for guidance in [
            crate::guidance::Guidance::Off,
            crate::guidance::Guidance::Hidden,
        ] {
            let arena = Arena::new(8, 200_064, count, guidance);
            let stride = arena.stride as usize;
            let oldest = (count - 1) * stride;
            let rows = ExpertRows {
                x: oldest + arena.finc as usize,
                routes: oldest + arena.sel_log as usize + 47 * 2 * TOPK,
                y: oldest + arena.part as usize,
                stride: -(stride as i32),
                tokens: count,
            };
            assert!(rows.validate(count * stride, count).is_ok());
            assert!(rows.validate(count * stride, 32).is_err());
            assert!(rows.validate((count - 1) * stride, count).is_err());
            assert!(ExpertRows {
                stride: 2 * rows.stride,
                ..rows
            }
            .validate(count * stride, count)
            .is_err());
            assert!(ExpertRows {
                y: rows.x + E - 1,
                ..rows
            }
            .validate(count * stride, count)
            .is_err());
        }
    }
}
