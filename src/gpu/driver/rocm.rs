use super::*;
use rocmrc::hip::{result, sys};

/// A device pointer as the integer address the launch ABI takes.
pub(in crate::gpu) fn address(pointer: sys::hipDeviceptr_t) -> u64 {
    pointer as u64
}
pub(in crate::gpu) use rocmrc::{
    DevicePtr, DevicePtrMut, DeviceRepr, HipContext as Context, HipError as Error,
    HipFunction as Function, HipModule as Module, HipSlice as Buffer, HipStream as Stream,
    LaunchConfig, PinnedHostSlice as HostBuffer, PushKernelArg, ValidAsZeroBits,
};
pub(in crate::gpu) use rocmrc::{HostSlice, SyncOnDrop};

pub(in crate::gpu) const BACKEND_NAME: &str = "ROCm";
type RawStatus = sys::hipError_t;
pub(in crate::gpu) const OOM_STATUS: RawStatus = sys::hipError_t::hipErrorOutOfMemory;
#[cfg(test)]
pub(in crate::gpu) const INVALID_VALUE_STATUS: RawStatus = sys::hipError_t::hipErrorInvalidValue;
#[cfg(test)]
pub(in crate::gpu) const ILLEGAL_ADDRESS_STATUS: RawStatus =
    sys::hipError_t::hipErrorIllegalAddress;

#[cfg(feature = "serve")]
pub(in crate::gpu) fn context_lost(error: &Error) -> bool {
    matches!(
        error.0,
        RawStatus::hipErrorIllegalAddress
            | RawStatus::hipErrorLaunchTimeOut
            | RawStatus::hipErrorContextIsDestroyed
            | RawStatus::hipErrorAssert
            | RawStatus::hipErrorLaunchFailure
    )
}

pub(in crate::gpu) fn check_before_alloc(ctx: &Context) -> Result<(), Error> {
    ctx.check_err()?;
    unsafe { sys::hipPeekAtLastError().result() }
}

pub(in crate::gpu) fn acknowledge_oom(ctx: &Context) -> Result<(), Error> {
    let peek = unsafe { sys::hipPeekAtLastError() };
    if peek == OOM_STATUS {
        let taken = unsafe { sys::hipGetLastError() };
        if taken != OOM_STATUS {
            taken.result()?;
        }
    } else {
        peek.result()?;
    }
    ctx.check_err()
}

pub(in crate::gpu) fn malloc_sync(bytes: usize) -> std::result::Result<u64, Error> {
    result::malloc_sync(bytes)
}

pub(in crate::gpu) fn free_sync(raw: u64) -> std::result::Result<(), Error> {
    result::free_sync(raw)
}

pub(in crate::gpu) fn malloc_async(
    stream: &Stream,
    bytes: usize,
) -> std::result::Result<u64, Error> {
    result::malloc_async(bytes, stream.hip_stream())
}

pub(in crate::gpu) fn free_async(stream: &Stream, raw: u64) -> std::result::Result<(), Error> {
    result::free_async(raw, stream.hip_stream())
}

pub(in crate::gpu) unsafe fn upgrade_ptr<T>(
    stream: &Arc<Stream>,
    raw: u64,
    len: usize,
) -> std::result::Result<Buffer<T>, Error> {
    unsafe { stream.upgrade_device_ptr(raw as sys::hipDeviceptr_t, len) }
}

pub(in crate::gpu) fn leak_slice<T>(slice: Buffer<T>) -> u64 {
    let (raw, _) = slice.leak();
    raw as u64
}

pub(in crate::gpu) fn bind_stream_device(stream: &Stream) -> std::result::Result<(), Error> {
    result::device::set_device(stream.context().ordinal() as i32)
}

pub(in crate::gpu) fn sync_raw_stream(stream: &Stream) -> std::result::Result<(), Error> {
    result::stream::synchronize(stream.hip_stream())
}

pub(in crate::gpu) fn load_module(
    ctx: &Arc<Context>,
    bytes: &[u8],
) -> std::result::Result<Arc<Module>, Error> {
    ctx.load_module(rocmrc::hiprtc::Hsaco::from_binary(
        bytes.to_vec(),
        ctx.gfx_version()?,
    ))
}

#[cfg(test)]
pub(in crate::gpu) fn compile_module(
    ctx: &Arc<Context>,
    source: &str,
) -> crate::Result<Arc<Module>> {
    Ok(ctx.load_module(rocmrc::hiprtc::compile_hsaco(source, ctx.gfx_version()?)?)?)
}

pub(in crate::gpu) unsafe fn alloc_pinned<T: DeviceRepr>(
    ctx: &Arc<Context>,
    len: usize,
) -> std::result::Result<HostBuffer<T>, Error> {
    unsafe { ctx.alloc_pinned(len) }
}

/// Page-locked host memory with the normal cached mapping, for rows the CPU reads back.
/// rocmrc's [`HostBuffer`] is write-combined: fast to upload, slow to scan.
pub(in crate::gpu) struct ReadBack<T> {
    ptr: *mut T,
    len: usize,
    event: rocmrc::HipEvent,
}

unsafe impl<T: Send> Send for ReadBack<T> {}
unsafe impl<T: Sync> Sync for ReadBack<T> {}

impl<T> Drop for ReadBack<T> {
    fn drop(&mut self) {
        let ctx = rocmrc::HipEvent::context(&self.event).clone();
        ctx.record_err(self.event.synchronize());
        ctx.record_err(result::free_host(self.ptr.cast()));
    }
}

impl<T: rocmrc::ValidAsZeroBits> ReadBack<T> {
    /// # Safety
    /// All DMA into this buffer must have completed before borrowing it.
    pub unsafe fn completed_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl<T> AsMut<Self> for ReadBack<T> {
    fn as_mut(&mut self) -> &mut Self {
        self
    }
}

impl<T> rocmrc::HostSlice<T> for ReadBack<T> {
    fn len(&self) -> usize {
        self.len
    }

    unsafe fn stream_synced_slice<'a>(&'a self, stream: &'a Stream) -> (&'a [T], SyncOnDrop<'a>) {
        stream.context().record_err(stream.wait(&self.event));
        (
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) },
            SyncOnDrop::Record(Some((&self.event, stream))),
        )
    }

    unsafe fn stream_synced_mut_slice<'a>(
        &'a mut self,
        stream: &'a Stream,
    ) -> (&'a mut [T], SyncOnDrop<'a>) {
        stream.context().record_err(stream.wait(&self.event));
        (
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) },
            SyncOnDrop::Record(Some((&self.event, stream))),
        )
    }
}

/// Zeroed [`ReadBack`] rows: what a selection lands in before its first copy.
pub(in crate::gpu) fn read_back<T: rocmrc::DeviceRepr + rocmrc::ValidAsZeroBits>(
    stream: &Stream,
    len: usize,
) -> std::result::Result<ReadBack<T>, Error> {
    let ctx = stream.context();
    ctx.bind_to_thread()?;
    // hipHostMallocDefault: cached. hipEventBlockingSync: a host wait sleeps instead of spinning.
    let ptr = result::malloc_host(len * std::mem::size_of::<T>(), 0)?.cast::<T>();
    assert!(!ptr.is_null());
    let event = ctx.new_event(Some(0x1))?;
    let buffer = ReadBack { ptr, len, event };
    unsafe { std::ptr::write_bytes(ptr, 0, len) };
    Ok(buffer)
}

pub(in crate::gpu) fn device_ordinal() -> crate::Result<usize> {
    Ok(std::env::var("INK_ROCM_DEVICE")
        .ok()
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(0))
}

pub(in crate::gpu) fn validate_device(ctx: &Arc<Context>) -> crate::Result<PathBuf> {
    let arch = ctx.gfx_arch()?;
    let props = ctx.properties()?;
    if arch.split(':').next() != Some("gfx1201") || props.warpSize != 32 {
        return Err(format!(
            "ROCm requires gfx1201 wave32; found {arch}/wave{}",
            props.warpSize
        )
        .into());
    }
    Ok(PathBuf::from(format!(
        "/sys/bus/pci/devices/{:04x}:{:02x}:{:02x}.0",
        props.pciDomainID, props.pciBusID, props.pciDeviceID
    )))
}

pub(in crate::gpu) fn device_free(ctx: &Context, sysfs: &Path) -> crate::Result<(usize, usize)> {
    let (hip_free, _) = ctx.mem_get_info()?;
    let read = |name| -> crate::Result<usize> {
        Ok(std::fs::read_to_string(sysfs.join(name))?.trim().parse()?)
    };
    let total = read("mem_info_vram_total")?;
    let used = read("mem_info_vram_used")?;
    // HIP can report substantially more free memory than the desktop has left on the card.
    Ok((hip_free, total.saturating_sub(used)))
}

pub(in crate::gpu) fn available_vram_bytes() -> Option<u64> {
    let ordinal = device_ordinal().ok()?;
    let ctx = Context::new(ordinal).ok()?;
    let (hip_free, _) = ctx.mem_get_info().ok()?;
    let sysfs_free = ctx.properties().ok().and_then(|props| {
        let sysfs = PathBuf::from(format!(
            "/sys/bus/pci/devices/{:04x}:{:02x}:{:02x}.0",
            props.pciDomainID, props.pciBusID, props.pciDeviceID
        ));
        let total: usize = std::fs::read_to_string(sysfs.join("mem_info_vram_total"))
            .ok()?
            .trim()
            .parse()
            .ok()?;
        let used: usize = std::fs::read_to_string(sysfs.join("mem_info_vram_used"))
            .ok()?
            .trim()
            .parse()
            .ok()?;
        Some(total.saturating_sub(used))
    });
    Some(sysfs_free.map_or(hip_free, |sysfs| hip_free.min(sysfs)) as u64)
}

#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(in crate::gpu) fn raw_stream_ptr(stream: &Stream) -> *mut c_void {
    stream.hip_stream().cast()
}

#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(in crate::gpu) fn raw_event_ptr(event: &Event) -> *mut c_void {
    event.hip_event().cast()
}

#[cfg(any(test, all(feature = "rocm", feature = "iq3")))]
pub(in crate::gpu) fn event_is_complete(event: &Event) -> std::result::Result<bool, Error> {
    event.is_complete()
}

pub(in crate::gpu) type RawGraph = sys::hipGraph_t;
pub(in crate::gpu) type RawGraphExec = sys::hipGraphExec_t;
pub(in crate::gpu) type RawGraphNode = sys::hipGraphNode_t;

/// Capture only the owning stream. rocmrc otherwise inserts redundant waits
/// on events recorded before this capture. Existing buffer events keep their
/// normal lifetimes; no allocations or other streams participate in capture.
#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(in crate::gpu) fn without_capture_waits<R>(stream: &Stream, f: impl FnOnce() -> R) -> R {
    struct Restore<'a>(&'a Context);
    impl Drop for Restore<'_> {
        fn drop(&mut self) {
            // Only settings for future allocations and automatic waits change.
            unsafe { self.0.enable_event_tracking() };
        }
    }
    let ctx = stream.context();
    let _restore = ctx.is_event_tracking().then(|| {
        // All recorded operations read/write buffers owned by this same stream.
        unsafe { ctx.disable_event_tracking() };
        Restore(ctx)
    });
    f()
}

#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(in crate::gpu) fn begin_graph_capture(stream: &Stream) -> Result<(), Error> {
    stream.begin_capture(sys::hipStreamCaptureMode::hipStreamCaptureModeThreadLocal)
}

#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(in crate::gpu) fn end_graph_capture(stream: &Stream) -> Result<RawGraph, Error> {
    unsafe { result::stream::end_capture(stream.hip_stream()) }
}

#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(in crate::gpu) fn graph_nodes(graph: RawGraph) -> Result<usize, Error> {
    let mut nodes = 0;
    unsafe { sys::hipGraphGetNodes(graph, std::ptr::null_mut(), &mut nodes).result()? };
    Ok(nodes)
}

pub(in crate::gpu) fn new_graph() -> Result<RawGraph, Error> {
    let mut graph = std::ptr::null_mut();
    unsafe {
        sys::hipGraphCreate(&mut graph, 0).result()?;
    }
    Ok(graph)
}

pub(in crate::gpu) unsafe fn add_graph_node(
    graph: RawGraph,
    prev: &[RawGraphNode],
    function: &Function,
    config: LaunchConfig,
    params: &mut [*mut c_void],
) -> Result<RawGraphNode, Error> {
    let dims = |(x, y, z)| sys::dim3 { x, y, z };
    let node = sys::hipKernelNodeParams {
        func: function.hip_function().cast(),
        gridDim: dims(config.grid_dim),
        blockDim: dims(config.block_dim),
        sharedMemBytes: config.shared_mem_bytes,
        kernelParams: params.as_mut_ptr(),
        extra: std::ptr::null_mut(),
    };
    let mut out = std::ptr::null_mut();
    unsafe {
        sys::hipGraphAddKernelNode(&mut out, graph, prev.as_ptr(), prev.len(), &node).result()?;
    }
    Ok(out)
}

pub(in crate::gpu) unsafe fn instantiate_graph(graph: RawGraph) -> Result<RawGraphExec, Error> {
    let mut exec = std::ptr::null_mut();
    unsafe {
        sys::hipGraphInstantiateWithFlags(&mut exec, graph, 0).result()?;
    }
    Ok(exec)
}

pub(in crate::gpu) unsafe fn launch_graph(
    exec: RawGraphExec,
    stream: &Stream,
) -> Result<(), Error> {
    unsafe { result::graph::launch(exec, stream.hip_stream()) }
}
pub(in crate::gpu) unsafe fn destroy_graph(graph: RawGraph) -> Result<(), Error> {
    unsafe { result::graph::destroy(graph) }
}
pub(in crate::gpu) unsafe fn destroy_graph_exec(exec: RawGraphExec) -> Result<(), Error> {
    unsafe { result::graph::exec_destroy(exec) }
}

#[cfg(any(test, all(feature = "rocm", feature = "iq3")))]
pub(in crate::gpu) use rocmrc::HipEvent as Event;

pub(in crate::gpu) fn new_context(ordinal: usize) -> Result<Arc<Context>, Error> {
    let ctx = Context::new(ordinal)?;
    Ok(ctx)
}

#[allow(dead_code)]
pub(in crate::gpu) const Q4_FEATURE_ERROR: &str = "Q4_K_M requires a build with --features rocm-q4 (or default features)";
#[allow(dead_code)]
pub(in crate::gpu) const IQ3_FEATURE_ERROR: &str = "IQ3 requires a build with --features rocm-iq3 (or default features)";
