use super::*;
use cudarc::driver::{result, sys};

/// A device pointer as the integer address the launch ABI takes.
pub(in crate::gpu) fn address(pointer: u64) -> u64 {
    pointer
}
pub(in crate::gpu) use cudarc::driver::{
    CudaContext as Context, CudaFunction as Function, CudaModule as Module, CudaSlice as Buffer,
    CudaStream as Stream, DevicePtr, DevicePtrMut, DeviceRepr, DriverError as Error, LaunchConfig,
    PinnedHostSlice as HostBuffer, PushKernelArg, ValidAsZeroBits,
};
pub(in crate::gpu) use cudarc::driver::{HostSlice, SyncOnDrop};
pub(in crate::gpu) struct ReadBack<T> {
    owner: HostBuffer<T>,
    ptr: *mut T,
}

unsafe impl<T: Send> Send for ReadBack<T> {}

impl<T: cudarc::driver::ValidAsZeroBits> ReadBack<T> {
    /// # Safety
    /// All DMA into this buffer must have completed before borrowing it.
    pub unsafe fn completed_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.owner.len()) }
    }
}

impl<T> AsMut<HostBuffer<T>> for ReadBack<T> {
    fn as_mut(&mut self) -> &mut HostBuffer<T> {
        &mut self.owner
    }
}

pub(in crate::gpu) const BACKEND_NAME: &str = "CUDA";
type RawStatus = sys::CUresult;
pub(in crate::gpu) const OOM_STATUS: RawStatus = sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY;
#[cfg(test)]
pub(in crate::gpu) const INVALID_VALUE_STATUS: RawStatus = sys::CUresult::CUDA_ERROR_INVALID_VALUE;
#[cfg(test)]
pub(in crate::gpu) const ILLEGAL_ADDRESS_STATUS: RawStatus =
    sys::CUresult::CUDA_ERROR_ILLEGAL_ADDRESS;

#[cfg(feature = "serve")]
pub(in crate::gpu) fn context_lost(error: &Error) -> bool {
    matches!(
        error.0,
        RawStatus::CUDA_ERROR_ILLEGAL_ADDRESS
            | RawStatus::CUDA_ERROR_LAUNCH_TIMEOUT
            | RawStatus::CUDA_ERROR_CONTEXT_IS_DESTROYED
            | RawStatus::CUDA_ERROR_ASSERT
            | RawStatus::CUDA_ERROR_LAUNCH_FAILED
    )
}

pub(in crate::gpu) fn check_before_alloc(ctx: &Context) -> Result<(), Error> {
    ctx.check_err()?;
    Ok(())
}

pub(in crate::gpu) fn acknowledge_oom(ctx: &Context) -> Result<(), Error> {
    ctx.check_err()
}

pub(in crate::gpu) fn malloc_sync(bytes: usize) -> std::result::Result<u64, Error> {
    unsafe { result::malloc_sync(bytes) }
}

pub(in crate::gpu) fn free_sync(raw: u64) -> std::result::Result<(), Error> {
    unsafe { result::free_sync(raw) }
}

pub(in crate::gpu) fn malloc_async(
    stream: &Stream,
    bytes: usize,
) -> std::result::Result<u64, Error> {
    unsafe { result::malloc_async(stream.cu_stream(), bytes) }
}

pub(in crate::gpu) fn free_async(stream: &Stream, raw: u64) -> std::result::Result<(), Error> {
    unsafe { result::free_async(raw, stream.cu_stream()) }
}

pub(in crate::gpu) unsafe fn upgrade_ptr<T>(
    stream: &Arc<Stream>,
    raw: u64,
    len: usize,
) -> std::result::Result<Buffer<T>, Error> {
    Ok(unsafe { stream.upgrade_device_ptr(raw, len) })
}

pub(in crate::gpu) fn leak_slice<T>(slice: Buffer<T>) -> u64 {
    slice.leak()
}

pub(in crate::gpu) fn bind_stream_device(stream: &Stream) -> std::result::Result<(), Error> {
    let ctx = stream.context().cu_ctx();
    if result::ctx::get_current()? != Some(ctx) {
        unsafe { result::ctx::set_current(ctx)? };
    }
    Ok(())
}

pub(in crate::gpu) fn sync_raw_stream(stream: &Stream) -> std::result::Result<(), Error> {
    bind_stream_device(stream)?;
    unsafe { result::stream::synchronize(stream.cu_stream()) }
}

pub(in crate::gpu) fn load_module(
    ctx: &Arc<Context>,
    bytes: &[u8],
) -> std::result::Result<Arc<Module>, Error> {
    ctx.load_module(cudarc::nvrtc::Ptx::from_binary(bytes.to_vec()))
}

#[cfg(test)]
pub(in crate::gpu) fn compile_module(
    ctx: &Arc<Context>,
    source: &str,
) -> crate::Result<Arc<Module>> {
    Ok(ctx.load_module(cudarc::nvrtc::compile_ptx(source)?)?)
}

pub(in crate::gpu) unsafe fn alloc_pinned<T: DeviceRepr>(
    ctx: &Arc<Context>,
    len: usize,
) -> std::result::Result<HostBuffer<T>, Error> {
    unsafe { ctx.alloc_pinned_with_flags(len, 0) }
}

/// Zeroed page-locked rows for a selection; cudarc's flag `0` is the cached mapping.
pub(in crate::gpu) fn read_back<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(
    stream: &Stream,
    len: usize,
) -> std::result::Result<ReadBack<T>, Error> {
    let mut owner: HostBuffer<T> = unsafe { stream.context().alloc_pinned_with_flags(len, 0)? };
    let ptr = owner.as_mut_ptr()?;
    unsafe { ptr.write_bytes(0, len) };
    Ok(ReadBack { owner, ptr })
}

pub(in crate::gpu) fn device_ordinal() -> crate::Result<usize> {
    let raw = std::env::var("INK_CUDA_DEVICE").ok();
    Ok(raw.map(|s| s.parse()).transpose()?.unwrap_or(0))
}

pub(in crate::gpu) fn validate_device(ctx: &Arc<Context>) -> crate::Result<PathBuf> {
    let (major, minor) = ctx.compute_capability()?;
    let warp = ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_WARP_SIZE)?;
    if (major, minor) < (7, 5) || warp != 32 {
        return Err(format!(
            "CUDA requires sm_75+ (Turing or newer) warp32; found sm_{major}{minor}/warp{warp}"
        )
        .into());
    }
    let domain = ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID)?;
    let bus = ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PCI_BUS_ID)?;
    let dev = ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID)?;
    Ok(PathBuf::from(format!(
        "cuda:{domain:04x}:{bus:02x}:{dev:02x}.0"
    )))
}

pub(in crate::gpu) fn device_free(ctx: &Context, _sysfs: &Path) -> crate::Result<(usize, usize)> {
    let (free, _) = ctx.mem_get_info()?;
    Ok((free, free))
}

pub(in crate::gpu) fn available_vram_bytes() -> Option<u64> {
    let ordinal = device_ordinal().ok()?;
    let ctx = Context::new(ordinal).ok()?;
    let (free, _) = ctx.mem_get_info().ok()?;
    Some(free as u64)
}

#[cfg(test)]
pub(in crate::gpu) fn event_is_complete(event: &Event) -> std::result::Result<bool, Error> {
    event.try_is_complete()
}

pub(in crate::gpu) type RawGraph = sys::CUgraph;
pub(in crate::gpu) type RawGraphExec = sys::CUgraphExec;
pub(in crate::gpu) type RawGraphNode = sys::CUgraphNode;

pub(in crate::gpu) fn new_graph() -> Result<RawGraph, Error> {
    let mut graph = std::ptr::null_mut();
    unsafe {
        sys::cuGraphCreate(&mut graph, 0).result()?;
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
    let (gx, gy, gz) = config.grid_dim;
    let (bx, by, bz) = config.block_dim;
    let node = sys::CUDA_KERNEL_NODE_PARAMS {
        func: function.cu_function(),
        gridDimX: gx,
        gridDimY: gy,
        gridDimZ: gz,
        blockDimX: bx,
        blockDimY: by,
        blockDimZ: bz,
        sharedMemBytes: config.shared_mem_bytes,
        kernelParams: params.as_mut_ptr(),
        extra: std::ptr::null_mut(),
        kern: std::ptr::null_mut(),
        ctx: std::ptr::null_mut(),
    };
    let mut out = std::ptr::null_mut();
    unsafe {
        sys::cuGraphAddKernelNode_v2(&mut out, graph, prev.as_ptr(), prev.len(), &node).result()?;
    }
    Ok(out)
}

pub(in crate::gpu) unsafe fn instantiate_graph(graph: RawGraph) -> Result<RawGraphExec, Error> {
    let mut exec = std::ptr::null_mut();
    unsafe {
        sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0).result()?;
    }
    Ok(exec)
}

pub(in crate::gpu) unsafe fn launch_graph(
    exec: RawGraphExec,
    stream: &Stream,
) -> Result<(), Error> {
    unsafe { result::graph::launch(exec, stream.cu_stream()) }
}
pub(in crate::gpu) unsafe fn destroy_graph(graph: RawGraph) -> Result<(), Error> {
    unsafe { result::graph::destroy(graph) }
}
pub(in crate::gpu) unsafe fn destroy_graph_exec(exec: RawGraphExec) -> Result<(), Error> {
    unsafe { result::graph::exec_destroy(exec) }
}

pub(in crate::gpu) fn new_context(ordinal: usize) -> Result<Arc<Context>, Error> {
    let ctx = Context::new(ordinal)?;
    // Inference buffers are used only by their allocating stream. Avoid cudarc's
    // infallible event creation on raw-pointer adoption; explicit events still work.
    unsafe { ctx.disable_event_tracking() };
    Ok(ctx)
}

#[cfg(test)]
use cudarc::driver::CudaEvent as Event;

#[allow(dead_code)]
pub(in crate::gpu) const Q4_FEATURE_ERROR: &str = "Q4_K_M requires a build with --features cuda-q4";
#[allow(dead_code)]
pub(in crate::gpu) const IQ3_FEATURE_ERROR: &str = "IQ3 requires a build with --features cuda-iq3";
