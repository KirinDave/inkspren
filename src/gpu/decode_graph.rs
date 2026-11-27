use std::ptr;
use std::sync::Arc;

use rocmrc::hip::{result, sys};
use rocmrc::{HipFunction, HipStream, LaunchConfig};

use super::abi::{ArgPack, MoeArgs};
use super::Result;

// Owning native stream; the source graph must outlive the executable.
pub(super) struct DecodeGraph {
    graph: sys::hipGraph_t,
    exec: sys::hipGraphExec_t,
    stream: Arc<HipStream>,
    pub(super) route: (usize, MoeArgs),
    pub(super) next_vec: usize,
}

// The Device serializes launches and destruction. Each HIP operation binds its device.
unsafe impl Send for DecodeGraph {}

pub(super) struct GraphBuilder {
    inner: DecodeGraph,
    tail: Option<sys::hipGraphNode_t>,
    nodes: usize,
}

impl GraphBuilder {
    pub(super) fn new(stream: &Arc<HipStream>) -> Result<Self> {
        stream.context().bind_to_thread()?;
        let mut graph = ptr::null_mut();
        unsafe { sys::hipGraphCreate(&mut graph, 0).result()? };
        Ok(Self {
            inner: DecodeGraph {
                graph,
                exec: ptr::null_mut(),
                stream: stream.clone(),
                route: (0, MoeArgs::default()),
                next_vec: 0,
            },
            tail: None,
            nodes: 0,
        })
    }

    pub(super) fn add(
        &mut self,
        function: &HipFunction,
        config: LaunchConfig,
        pointers: &[usize; 6],
        args: &ArgPack,
    ) -> Result<()> {
        let mut params = [ptr::null_mut(); 7];
        for (arg, device_ptr) in params.iter_mut().zip(pointers) {
            *arg = ptr::from_ref(device_ptr).cast_mut().cast();
        }
        params[6] = ptr::from_ref(args).cast_mut().cast();
        let dims = |(x, y, z)| sys::dim3 { x, y, z };
        let node = sys::hipKernelNodeParams {
            func: function.hip_function().cast(),
            gridDim: dims(config.grid_dim),
            blockDim: dims(config.block_dim),
            sharedMemBytes: config.shared_mem_bytes,
            kernelParams: params.as_mut_ptr(),
            extra: ptr::null_mut(),
        };
        let prev = self.tail.as_slice();
        let mut tail = ptr::null_mut();
        // HIP copies all argument values during this call, using the module signature.
        unsafe {
            sys::hipGraphAddKernelNode(
                &mut tail,
                self.inner.graph,
                prev.as_ptr(),
                prev.len(),
                &node,
            )
            .result()?;
        }
        self.tail = Some(tail);
        self.nodes += 1;
        Ok(())
    }

    pub(super) fn node_count(&self) -> usize {
        self.nodes
    }

    pub(super) fn finish(
        mut self,
        route: (usize, MoeArgs),
        next_vec: usize,
    ) -> Result<DecodeGraph> {
        self.inner.route = route;
        self.inner.next_vec = next_vec;
        // rocmrc's flags enum has no zero discriminant; use the pinned API with flags=0.
        unsafe {
            sys::hipGraphInstantiateWithFlags(&mut self.inner.exec, self.inner.graph, 0)
                .result()?;
        }
        Ok(self.inner)
    }
}

impl DecodeGraph {
    pub(super) fn launch(&self) -> Result<()> {
        self.stream.context().bind_to_thread()?;
        unsafe { result::graph::launch(self.exec, self.stream.hip_stream())? };
        Ok(())
    }
}

impl Drop for DecodeGraph {
    fn drop(&mut self) {
        let ctx = self.stream.context();
        if let Err(err) = ctx.bind_to_thread() {
            ctx.record_err::<()>(Err(err));
            return;
        }
        if !self.exec.is_null() {
            ctx.record_err(unsafe { result::graph::exec_destroy(self.exec) });
        }
        if !self.graph.is_null() {
            ctx.record_err(unsafe { result::graph::destroy(self.graph) });
        }
    }
}
