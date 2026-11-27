use super::*;
use rocmrc::hip::{result, sys};
pub(in crate::gpu) use rocmrc::{
    DevicePtr, DeviceRepr, HipContext as Context, HipError as Error, HipFunction as Function,
    HipModule as Module, HipSlice as Buffer, HipStream as Stream, LaunchConfig,
    PinnedHostSlice as HostBuffer, PushKernelArg,
};

pub(in crate::gpu) const BACKEND_NAME: &str = "ROCm";
type RawStatus = sys::hipError_t;
pub(in crate::gpu) const OOM_STATUS: RawStatus = sys::hipError_t::hipErrorOutOfMemory;
#[cfg(test)]
pub(in crate::gpu) const INVALID_VALUE_STATUS: RawStatus = sys::hipError_t::hipErrorInvalidValue;
#[cfg(test)]
pub(in crate::gpu) const ILLEGAL_ADDRESS_STATUS: RawStatus =
    sys::hipError_t::hipErrorIllegalAddress;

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

#[cfg(feature = "rocm-iq3")]
pub(in crate::gpu) fn raw_stream_ptr(stream: &Stream) -> *mut c_void {
    stream.hip_stream().cast()
}

#[cfg(feature = "rocm-iq3")]
pub(in crate::gpu) fn raw_event_ptr(event: &Event) -> *mut c_void {
    event.hip_event().cast()
}

#[cfg(any(test, feature = "rocm-iq3"))]
pub(in crate::gpu) fn event_is_complete(event: &Event) -> std::result::Result<bool, Error> {
    event.is_complete()
}

pub(in crate::gpu) type RawGraph = sys::hipGraph_t;
pub(in crate::gpu) type RawGraphExec = sys::hipGraphExec_t;
pub(in crate::gpu) type RawGraphNode = sys::hipGraphNode_t;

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

#[cfg(feature = "rocm-iq3")]
pub(in crate::gpu) use rocmrc::DevicePtrMut;

#[cfg(any(test, feature = "rocm-iq3"))]
pub(in crate::gpu) use rocmrc::HipEvent as Event;

pub(in crate::gpu) fn new_context(ordinal: usize) -> Result<Arc<Context>, Error> {
    let ctx = Context::new(ordinal)?;
    Ok(ctx)
}


#[cfg(not(feature = "iq3"))]
pub(in crate::gpu) const IQ3_FEATURE_ERROR: &str = "IQ3 requires a build with --features rocm-iq3";
