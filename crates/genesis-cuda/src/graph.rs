use crate::context::{CudaContext, CudaStream};
use crate::ffi::{
    CUgraph, CUgraphConditionalHandle, CUgraphExec, CUgraphNode, CUgraphNodeParams,
    CUDA_CONDITIONAL_NODE_PARAMS, CudaDriverApi, CudaResult, CU_GRAPH_COND_TYPE_IF,
    CU_GRAPH_NODE_TYPE_CONDITIONAL, CU_STREAM_CAPTURE_MODE_RELAXED,
};
use std::ptr;

/// Pre-instantiated Single-Step CUDA Graph wrapped in a CUDA 12.4+ Conditional `IF` Guard Node!
///
/// Topology of outer graph:
///   `[Node A: step_guard_eval_kernel(ctrl, handle)]`
///         │
///         ▼
///   `[Node B: CU_GRAPH_COND_TYPE_IF(handle)]`
///         └─ `body_graph`: captured 48-visit decode step (with Blackwell PDL!)
///
/// Allows the host to enqueue 1..N single-step graphs back-to-back with zero GPU idle bubble,
/// while device-side EOS or host preemption (`ctrl->active = 0`) cleanly turns subsequent queued
/// step launches into ~1 µs hardware no-ops!
pub struct GuardedStepGraph {
    api: &'static CudaDriverApi,
    outer_graph: CUgraph,
    exec: CUgraphExec,
    cond_handle: CUgraphConditionalHandle,
    is_guarded: bool,
    body_node_count: usize,
}

impl GuardedStepGraph {
    /// Capture a plain (unguarded) single-step CUDA Graph with Blackwell PDL kernels.
    pub fn capture_plain<FB>(ctx: &CudaContext, stream: &CudaStream, emit_body: FB) -> CudaResult<Self>
    where
        FB: FnOnce(&CudaStream) -> CudaResult<()>,
    {
        ctx.make_current()?;
        let api = ctx.driver_api();

        struct CaptureAbortGuard {
            api: &'static CudaDriverApi,
            stream: crate::ffi::CUstream,
            active: bool,
        }
        impl Drop for CaptureAbortGuard {
            fn drop(&mut self) {
                if self.active {
                    let mut leaked: CUgraph = ptr::null_mut();
                    unsafe {
                        let _ = (self.api.cuStreamEndCapture)(self.stream, &mut leaked);
                        if !leaked.is_null() {
                            let _ = (self.api.cuGraphDestroy)(leaked);
                        }
                    }
                }
            }
        }

        unsafe {
            api.check(
                "cuStreamBeginCapture_v2",
                (api.cuStreamBeginCapture_v2)(stream.raw(), CU_STREAM_CAPTURE_MODE_RELAXED),
            )?;
        }
        let mut guard = CaptureAbortGuard {
            api,
            stream: stream.raw(),
            active: true,
        };
        let body_res = emit_body(stream);
        guard.active = false;
        let mut graph: CUgraph = ptr::null_mut();
        let end_res = unsafe {
            api.check(
                "cuStreamEndCapture",
                (api.cuStreamEndCapture)(stream.raw(), &mut graph),
            )
        };
        if let Err(e) = body_res {
            if !graph.is_null() {
                unsafe {
                    let _ = (api.cuGraphDestroy)(graph);
                }
            }
            return Err(e);
        }
        end_res?;

        let mut exec: CUgraphExec = ptr::null_mut();
        let inst_res = unsafe {
            api.check(
                "cuGraphInstantiateWithFlags",
                (api.cuGraphInstantiateWithFlags)(&mut exec, graph, 0),
            )
        };
        if let Err(e) = inst_res {
            unsafe {
                let _ = (api.cuGraphDestroy)(graph);
            }
            return Err(e);
        }

        let mut body_node_count: usize = 0;
        unsafe {
            let _ = (api.cuGraphGetNodes)(graph, ptr::null_mut(), &mut body_node_count);
        }
        Ok(Self {
            api,
            outer_graph: graph,
            exec,
            cond_handle: 0,
            is_guarded: false,
            body_node_count,
        })
    }

    /// Capture a true CUDA 12.4+ Conditional `IF`-guarded single-step graph:
    ///   `Node A (step_guard_eval_kernel)` ---> `Node B (IF cond_handle) { body_graph }`
    ///
    /// `emit_guard(stream, cond_handle)` emits Node A into `outer_graph`.
    /// `emit_body(stream, cond_handle)` emits the entire decode step into `body_graph`.
    pub fn capture_if_guarded<FG, FB>(
        ctx: &CudaContext,
        stream: &CudaStream,
        emit_guard: FG,
        emit_body: FB,
    ) -> CudaResult<Self>
    where
        FG: FnOnce(&CudaStream, CUgraphConditionalHandle) -> CudaResult<()>,
        FB: FnOnce(&CudaStream, CUgraphConditionalHandle) -> CudaResult<()>,
    {
        ctx.make_current()?;
        let api = ctx.driver_api();

        let mut outer_graph: CUgraph = ptr::null_mut();
        unsafe {
            api.check("cuGraphCreate", (api.cuGraphCreate)(&mut outer_graph, 0))?;
        }

        let mut cond_handle: CUgraphConditionalHandle = 0;
        if let Err(e) = unsafe {
            api.check(
                "cuGraphConditionalHandleCreate",
                (api.cuGraphConditionalHandleCreate)(
                    &mut cond_handle,
                    outer_graph,
                    ctx.raw_ctx(),
                    1,
                    0,
                ),
            )
        } {
            unsafe {
                let _ = (api.cuGraphDestroy)(outer_graph);
            }
            return Err(e);
        }

        // 1. Capture guard kernel into outer_graph
        let res_g = (|| -> CudaResult<()> {
            unsafe {
                api.check(
                    "cuStreamBeginCaptureToGraph(guard)",
                    (api.cuStreamBeginCaptureToGraph)(
                        stream.raw(),
                        outer_graph,
                        ptr::null(),
                        ptr::null(),
                        0,
                        CU_STREAM_CAPTURE_MODE_RELAXED,
                    ),
                )?;
            }
            let r1 = emit_guard(stream, cond_handle);
            let mut cap: CUgraph = ptr::null_mut();
            let r2 = unsafe {
                api.check(
                    "cuStreamEndCapture(guard)",
                    (api.cuStreamEndCapture)(stream.raw(), &mut cap),
                )
            };
            r1?;
            r2
        })();
        if let Err(e) = res_g {
            unsafe {
                let _ = (api.cuGraphDestroy)(outer_graph);
            }
            return Err(e);
        }

        // 2. Fetch guard node handle(s) from outer_graph so Node B strictly depends on Node A
        let mut num_nodes: usize = 0;
        unsafe {
            api.check(
                "cuGraphGetNodes(count)",
                (api.cuGraphGetNodes)(outer_graph, ptr::null_mut(), &mut num_nodes),
            )?;
        }
        let mut guard_nodes = vec![ptr::null_mut(); num_nodes];
        if num_nodes > 0 {
            unsafe {
                api.check(
                    "cuGraphGetNodes(fill)",
                    (api.cuGraphGetNodes)(outer_graph, guard_nodes.as_mut_ptr(), &mut num_nodes),
                )?;
            }
        }

        // 3. Add CU_GRAPH_COND_TYPE_IF node depending on guard_nodes
        // NOTE: CUDA populates `node_params.conditional.phGraph_out` with a CUDA-owned CUgraph* array!
        let cond_params = CUDA_CONDITIONAL_NODE_PARAMS {
            handle: cond_handle,
            cond_type: CU_GRAPH_COND_TYPE_IF,
            size: 1,
            phGraph_out: ptr::null_mut(),
            ctx: ctx.raw_ctx(),
        };
        let mut node_params = CUgraphNodeParams {
            node_type: CU_GRAPH_NODE_TYPE_CONDITIONAL,
            reserved0: [0; 3],
            payload: [0u8; 232],
            reserved2: 0,
        };
        unsafe {
            ptr::copy_nonoverlapping(
                &cond_params as *const CUDA_CONDITIONAL_NODE_PARAMS as *const u8,
                node_params.payload.as_mut_ptr(),
                std::mem::size_of::<CUDA_CONDITIONAL_NODE_PARAMS>(),
            );
        }

        let mut cond_node: CUgraphNode = ptr::null_mut();
        if let Err(e) = unsafe {
            api.check(
                "cuGraphAddNode_v2(IF)",
                (api.cuGraphAddNode_v2)(
                    &mut cond_node,
                    outer_graph,
                    if guard_nodes.is_empty() {
                        ptr::null()
                    } else {
                        guard_nodes.as_ptr()
                    },
                    ptr::null(),
                    guard_nodes.len(),
                    &mut node_params,
                ),
            )
        } {
            unsafe {
                let _ = (api.cuGraphDestroy)(outer_graph);
            }
            return Err(e);
        }

        // Read back CUDA-populated `phGraph_out[0]` from `node_params.payload`
        let body_graph_out: CUgraph = unsafe {
            let out_cond = ptr::read_unaligned(
                node_params.payload.as_ptr() as *const CUDA_CONDITIONAL_NODE_PARAMS
            );
            if out_cond.phGraph_out.is_null() {
                let _ = (api.cuGraphDestroy)(outer_graph);
                return Err(crate::ffi::CudaError::InvalidArgument(
                    "cuGraphAddNode_v2(IF) returned null phGraph_out".to_string(),
                ));
            }
            *out_cond.phGraph_out
        };

        // 4. Capture the 48-visit step body directly into `body_graph_out`
        let res_b = (|| -> CudaResult<()> {
            unsafe {
                api.check(
                    "cuStreamBeginCaptureToGraph(body)",
                    (api.cuStreamBeginCaptureToGraph)(
                        stream.raw(),
                        body_graph_out,
                        ptr::null(),
                        ptr::null(),
                        0,
                        CU_STREAM_CAPTURE_MODE_RELAXED,
                    ),
                )?;
            }
            let r1 = emit_body(stream, cond_handle);
            let mut cap: CUgraph = ptr::null_mut();
            let r2 = unsafe {
                api.check(
                    "cuStreamEndCapture(body)",
                    (api.cuStreamEndCapture)(stream.raw(), &mut cap),
                )
            };
            r1?;
            r2
        })();
        if let Err(e) = res_b {
            unsafe {
                let _ = (api.cuGraphDestroy)(outer_graph);
            }
            return Err(e);
        }

        // 5. Instantiate executable graph
        let mut exec: CUgraphExec = ptr::null_mut();
        if let Err(e) = unsafe {
            api.check(
                "cuGraphInstantiateWithFlags(IF)",
                (api.cuGraphInstantiateWithFlags)(&mut exec, outer_graph, 0),
            )
        } {
            unsafe {
                let _ = (api.cuGraphDestroy)(outer_graph);
            }
            return Err(e);
        }

        let mut body_node_count: usize = 0;
        unsafe {
            let _ = (api.cuGraphGetNodes)(body_graph_out, ptr::null_mut(), &mut body_node_count);
        }
        Ok(Self {
            api,
            outer_graph,
            exec,
            cond_handle,
            is_guarded: true,
            body_node_count,
        })
    }

    pub fn launch(&self, stream: &CudaStream) -> CudaResult<()> {
        unsafe {
            self.api
                .check("cuGraphLaunch", (self.api.cuGraphLaunch)(self.exec, stream.raw()))
        }
    }

    pub fn cond_handle(&self) -> CUgraphConditionalHandle {
        self.cond_handle
    }

    pub fn is_guarded(&self) -> bool {
        self.is_guarded
    }

    pub fn body_node_count(&self) -> usize {
        self.body_node_count
    }
}

impl Drop for GuardedStepGraph {
    fn drop(&mut self) {
        unsafe {
            if !self.exec.is_null() {
                let _ = (self.api.cuGraphExecDestroy)(self.exec);
            }
            if !self.outer_graph.is_null() {
                let _ = (self.api.cuGraphDestroy)(self.outer_graph);
            }
        }
    }
}
