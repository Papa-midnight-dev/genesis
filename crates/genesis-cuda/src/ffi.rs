#![allow(non_camel_case_types, non_snake_case, dead_code)]

use libloading::Library;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::sync::OnceLock;
use thiserror::Error;

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUgraph = *mut c_void;
pub type CUgraphNode = *mut c_void;
pub type CUgraphExec = *mut c_void;
pub type CUgraphConditionalHandle = u64;
pub type CUdeviceptr = u64;

pub const CUDA_SUCCESS: CUresult = 0;

pub const CU_STREAM_CAPTURE_MODE_RELAXED: c_int = 2;
pub const CU_GRAPH_NODE_TYPE_CONDITIONAL: c_int = 13;
pub const CU_GRAPH_COND_TYPE_IF: c_int = 0;
pub const CU_LAUNCH_ATTRIBUTE_COOPERATIVE: c_int = 2;
pub const CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION: c_int = 6;

pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;
pub const CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: c_int = 9;

// TMA Tensor Map enums & 128-byte-aligned descriptor (from cuda.h)
pub const CU_TENSOR_MAP_DATA_TYPE_UINT8: c_int = 0;
pub const CU_TENSOR_MAP_DATA_TYPE_UINT16: c_int = 1;
pub const CU_TENSOR_MAP_DATA_TYPE_FLOAT16: c_int = 6;
pub const CU_TENSOR_MAP_DATA_TYPE_FLOAT32: c_int = 7;
pub const CU_TENSOR_MAP_DATA_TYPE_BFLOAT16: c_int = 9;

pub const CU_TENSOR_MAP_INTERLEAVE_NONE: c_int = 0;

pub const CU_TENSOR_MAP_SWIZZLE_NONE: c_int = 0;
pub const CU_TENSOR_MAP_SWIZZLE_32B: c_int = 1;
pub const CU_TENSOR_MAP_SWIZZLE_64B: c_int = 2;
pub const CU_TENSOR_MAP_SWIZZLE_128B: c_int = 3;

pub const CU_TENSOR_MAP_L2_PROMOTION_NONE: c_int = 0;
pub const CU_TENSOR_MAP_L2_PROMOTION_L2_64B: c_int = 1;
pub const CU_TENSOR_MAP_L2_PROMOTION_L2_128B: c_int = 2;
pub const CU_TENSOR_MAP_L2_PROMOTION_L2_256B: c_int = 3;

pub const CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE: c_int = 0;

#[repr(C, align(128))]
#[derive(Clone, Copy)]
pub struct CUtensorMap {
    pub opaque: [u64; 16],
}

impl Default for CUtensorMap {
    fn default() -> Self {
        Self { opaque: [0u64; 16] }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CUlaunchAttribute {
    pub id: c_int,
    pub pad: [u8; 4],
    pub value: [u8; 64],
}

impl CUlaunchAttribute {
    pub fn cooperative(enabled: bool) -> Self {
        let mut value = [0u8; 64];
        let v: i32 = if enabled { 1 } else { 0 };
        value[0..4].copy_from_slice(&v.to_ne_bytes());
        Self {
            id: CU_LAUNCH_ATTRIBUTE_COOPERATIVE,
            pad: [0; 4],
            value,
        }
    }

    pub fn pdl_serialization_allowed(allowed: bool) -> Self {
        let mut value = [0u8; 64];
        let v: i32 = if allowed { 1 } else { 0 };
        value[0..4].copy_from_slice(&v.to_ne_bytes());
        Self {
            id: CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
            pad: [0; 4],
            value,
        }
    }
}

#[repr(C)]
pub struct CUlaunchConfig {
    pub gridDimX: c_uint,
    pub gridDimY: c_uint,
    pub gridDimZ: c_uint,
    pub blockDimX: c_uint,
    pub blockDimY: c_uint,
    pub blockDimZ: c_uint,
    pub sharedMemBytes: c_uint,
    pub hStream: CUstream,
    pub attrs: *mut CUlaunchAttribute,
    pub numAttrs: c_uint,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CUDA_CONDITIONAL_NODE_PARAMS {
    pub handle: CUgraphConditionalHandle,
    pub cond_type: c_int,
    pub size: c_uint,
    pub phGraph_out: *mut CUgraph,
    pub ctx: CUcontext,
}

#[repr(C)]
pub struct CUgraphNodeParams {
    pub node_type: c_int,
    pub reserved0: [c_int; 3],
    pub payload: [u8; 232],
    pub reserved2: i64,
}

// Selected CUdevice_attribute constants from cuda.h
pub const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 1;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: c_int = 8;
pub const CU_DEVICE_ATTRIBUTE_WARP_SIZE: c_int = 10;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: c_int = 97;
pub const CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE: c_int = 108;
pub const CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE: c_int = 109;

pub const CU_LIMIT_PERSISTING_L2_CACHE_SIZE: c_int = 0x06;
pub const CU_ACCESS_PROPERTY_NORMAL: c_int = 0;
pub const CU_ACCESS_PROPERTY_STREAMING: c_int = 1;
pub const CU_ACCESS_PROPERTY_PERSISTING: c_int = 2;
pub const CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW: c_int = 1;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CUaccessPolicyWindow {
    pub base_ptr: *mut c_void,
    pub num_bytes: usize,
    pub hitRatio: f32,
    pub hitProp: c_int,
    pub missProp: c_int,
}

#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub union CUstreamAttrValue {
    pub raw: [u8; 64],
    pub access_policy_window: CUaccessPolicyWindow,
}

const _: () = {
    assert!(std::mem::size_of::<CUaccessPolicyWindow>() == 32);
    assert!(std::mem::align_of::<CUaccessPolicyWindow>() == 8);
    assert!(std::mem::size_of::<CUstreamAttrValue>() == 64);
    assert!(std::mem::align_of::<CUstreamAttrValue>() == 8);
    assert!(std::mem::offset_of!(CUaccessPolicyWindow, base_ptr) == 0);
    assert!(std::mem::offset_of!(CUaccessPolicyWindow, num_bytes) == 8);
    assert!(std::mem::offset_of!(CUaccessPolicyWindow, hitRatio) == 16);
    assert!(std::mem::offset_of!(CUaccessPolicyWindow, hitProp) == 20);
    assert!(std::mem::offset_of!(CUaccessPolicyWindow, missProp) == 24);
};

impl CUstreamAttrValue {
    pub fn access_policy_window(win: CUaccessPolicyWindow) -> Self {
        let mut val = Self { raw: [0u8; 64] };
        val.access_policy_window = win;
        val
    }
}

pub const CU_STREAM_NON_BLOCKING: c_uint = 1;
pub const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 0x02;

#[derive(Debug, Error)]
pub enum CudaError {
    #[error("failed to dynamically load CUDA driver library (libcuda.so.1): {0}")]
    LibraryLoad(String),
    #[error("missing CUDA driver symbol {symbol}: {reason}")]
    MissingSymbol { symbol: &'static str, reason: String },
    #[error("CUDA driver error in {op}: {name} ({code}): {desc}")]
    Driver {
        op: &'static str,
        code: CUresult,
        name: String,
        desc: String,
    },
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
}

pub type CudaResult<T> = Result<T, CudaError>;

pub struct CudaDriverApi {
    _lib: Library,
    pub cuInit: unsafe extern "C" fn(flags: c_uint) -> CUresult,
    pub cuDriverGetVersion: unsafe extern "C" fn(driverVersion: *mut c_int) -> CUresult,
    pub cuDeviceGetCount: unsafe extern "C" fn(count: *mut c_int) -> CUresult,
    pub cuDeviceGet: unsafe extern "C" fn(device: *mut CUdevice, ordinal: c_int) -> CUresult,
    pub cuDeviceGetName:
        unsafe extern "C" fn(name: *mut c_char, len: c_int, dev: CUdevice) -> CUresult,
    pub cuDeviceGetAttribute:
        unsafe extern "C" fn(pi: *mut c_int, attrib: c_int, dev: CUdevice) -> CUresult,
    pub cuDeviceTotalMem_v2: unsafe extern "C" fn(bytes: *mut usize, dev: CUdevice) -> CUresult,
    pub cuDevicePrimaryCtxRetain:
        unsafe extern "C" fn(pctx: *mut CUcontext, dev: CUdevice) -> CUresult,
    pub cuDevicePrimaryCtxRelease_v2: unsafe extern "C" fn(dev: CUdevice) -> CUresult,
    pub cuCtxSetCurrent: unsafe extern "C" fn(ctx: CUcontext) -> CUresult,
    pub cuCtxSetLimit: unsafe extern "C" fn(limit: c_int, value: usize) -> CUresult,
    pub cuCtxSynchronize: unsafe extern "C" fn() -> CUresult,
    pub cuMemGetInfo_v2: unsafe extern "C" fn(free: *mut usize, total: *mut usize) -> CUresult,
    pub cuMemAlloc_v2: unsafe extern "C" fn(dptr: *mut CUdeviceptr, bytesize: usize) -> CUresult,
    pub cuMemFree_v2: unsafe extern "C" fn(dptr: CUdeviceptr) -> CUresult,
    pub cuMemAllocHost_v2:
        unsafe extern "C" fn(pp: *mut *mut c_void, bytesize: usize) -> CUresult,
    pub cuMemHostAlloc:
        unsafe extern "C" fn(pp: *mut *mut c_void, bytesize: usize, flags: c_uint) -> CUresult,
    pub cuMemHostGetDevicePointer_v2:
        unsafe extern "C" fn(pdptr: *mut CUdeviceptr, p: *mut c_void, flags: c_uint) -> CUresult,
    pub cuMemFreeHost: unsafe extern "C" fn(p: *mut c_void) -> CUresult,
    pub cuMemcpyHtoD_v2: unsafe extern "C" fn(
        dstDevice: CUdeviceptr,
        srcHost: *const c_void,
        ByteCount: usize,
    ) -> CUresult,
    pub cuMemcpyHtoDAsync_v2: unsafe extern "C" fn(
        dstDevice: CUdeviceptr,
        srcHost: *const c_void,
        ByteCount: usize,
        hStream: CUstream,
    ) -> CUresult,
    pub cuMemcpyDtoH_v2: unsafe extern "C" fn(
        dstHost: *mut c_void,
        srcDevice: CUdeviceptr,
        ByteCount: usize,
    ) -> CUresult,
    pub cuMemcpyDtoHAsync_v2: unsafe extern "C" fn(
        dstHost: *mut c_void,
        srcDevice: CUdeviceptr,
        ByteCount: usize,
        hStream: CUstream,
    ) -> CUresult,
    pub cuMemcpyDtoDAsync_v2: unsafe extern "C" fn(
        dstDevice: CUdeviceptr,
        srcDevice: CUdeviceptr,
        ByteCount: usize,
        hStream: CUstream,
    ) -> CUresult,
    pub cuMemsetD8Async: unsafe extern "C" fn(
        dstDevice: CUdeviceptr,
        uc: u8,
        N: usize,
        hStream: CUstream,
    ) -> CUresult,
    pub cuModuleLoadData:
        unsafe extern "C" fn(module: *mut CUmodule, image: *const c_void) -> CUresult,
    pub cuModuleUnload: unsafe extern "C" fn(hmod: CUmodule) -> CUresult,
    pub cuModuleGetFunction: unsafe extern "C" fn(
        hfunc: *mut CUfunction,
        hmod: CUmodule,
        name: *const c_char,
    ) -> CUresult,
    pub cuFuncSetAttribute:
        unsafe extern "C" fn(hfunc: CUfunction, attrib: c_int, value: c_int) -> CUresult,
    pub cuTensorMapEncodeTiled: unsafe extern "C" fn(
        tensorMap: *mut CUtensorMap,
        tensorDataType: c_int,
        tensorRank: c_uint,
        globalAddress: *mut c_void,
        globalDim: *const u64,
        globalStrides: *const u64,
        boxDim: *const c_uint,
        elementStrides: *const c_uint,
        interleave: c_int,
        swizzle: c_int,
        l2Promotion: c_int,
        oobFill: c_int,
    ) -> CUresult,
    pub cuStreamCreate: unsafe extern "C" fn(phStream: *mut CUstream, Flags: c_uint) -> CUresult,
    pub cuStreamSetAttribute: unsafe extern "C" fn(
        hStream: CUstream,
        attr: c_int,
        value: *const CUstreamAttrValue,
    ) -> CUresult,
    pub cuStreamDestroy_v2: unsafe extern "C" fn(hStream: CUstream) -> CUresult,
    pub cuStreamSynchronize: unsafe extern "C" fn(hStream: CUstream) -> CUresult,
    pub cuStreamWaitEvent:
        unsafe extern "C" fn(hStream: CUstream, hEvent: CUevent, Flags: c_uint) -> CUresult,
    pub cuEventCreate: unsafe extern "C" fn(phEvent: *mut CUevent, Flags: c_uint) -> CUresult,
    pub cuEventDestroy_v2: unsafe extern "C" fn(hEvent: CUevent) -> CUresult,
    pub cuEventRecord: unsafe extern "C" fn(hEvent: CUevent, hStream: CUstream) -> CUresult,
    pub cuEventQuery: unsafe extern "C" fn(hEvent: CUevent) -> CUresult,
    pub cuEventSynchronize: unsafe extern "C" fn(hEvent: CUevent) -> CUresult,
    pub cuEventElapsedTime:
        unsafe extern "C" fn(pMilliseconds: *mut f32, hStart: CUevent, hEnd: CUevent) -> CUresult,
    pub cuLaunchKernel: unsafe extern "C" fn(
        f: CUfunction,
        gridDimX: c_uint,
        gridDimY: c_uint,
        gridDimZ: c_uint,
        blockDimX: c_uint,
        blockDimY: c_uint,
        blockDimZ: c_uint,
        sharedMemBytes: c_uint,
        hStream: CUstream,
        kernelParams: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> CUresult,
    pub cuLaunchKernelEx: unsafe extern "C" fn(
        config: *const CUlaunchConfig,
        f: CUfunction,
        kernelParams: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> CUresult,
    pub cuStreamBeginCapture_v2:
        unsafe extern "C" fn(hStream: CUstream, mode: c_int) -> CUresult,
    pub cuStreamBeginCaptureToGraph: unsafe extern "C" fn(
        hStream: CUstream,
        hGraph: CUgraph,
        dependencies: *const CUgraphNode,
        dependencyData: *const c_void,
        numDependencies: usize,
        mode: c_int,
    ) -> CUresult,
    pub cuStreamEndCapture:
        unsafe extern "C" fn(hStream: CUstream, phGraph: *mut CUgraph) -> CUresult,
    pub cuGraphCreate: unsafe extern "C" fn(phGraph: *mut CUgraph, flags: c_uint) -> CUresult,
    pub cuGraphDestroy: unsafe extern "C" fn(hGraph: CUgraph) -> CUresult,
    pub cuGraphGetNodes: unsafe extern "C" fn(
        hGraph: CUgraph,
        nodes: *mut CUgraphNode,
        numNodes: *mut usize,
    ) -> CUresult,
    pub cuGraphConditionalHandleCreate: unsafe extern "C" fn(
        pHandle_out: *mut CUgraphConditionalHandle,
        hGraph: CUgraph,
        ctx: CUcontext,
        defaultLaunchValue: c_uint,
        flags: c_uint,
    ) -> CUresult,
    pub cuGraphAddNode_v2: unsafe extern "C" fn(
        phGraphNode: *mut CUgraphNode,
        hGraph: CUgraph,
        dependencies: *const CUgraphNode,
        dependencyData: *const c_void,
        numDependencies: usize,
        nodeParams: *mut CUgraphNodeParams,
    ) -> CUresult,
    pub cuGraphInstantiateWithFlags: unsafe extern "C" fn(
        phGraphExec: *mut CUgraphExec,
        hGraph: CUgraph,
        flags: u64,
    ) -> CUresult,
    pub cuGraphExecDestroy: unsafe extern "C" fn(hGraphExec: CUgraphExec) -> CUresult,
    pub cuGraphLaunch: unsafe extern "C" fn(hGraphExec: CUgraphExec, hStream: CUstream) -> CUresult,
    pub cuGetErrorName: unsafe extern "C" fn(error: CUresult, pStr: *mut *const c_char) -> CUresult,
    pub cuGetErrorString:
        unsafe extern "C" fn(error: CUresult, pStr: *mut *const c_char) -> CUresult,
}

// SAFETY: CUDA Driver API function pointers are process-global and thread-safe.
unsafe impl Send for CudaDriverApi {}
unsafe impl Sync for CudaDriverApi {}

static DRIVER: OnceLock<Result<CudaDriverApi, String>> = OnceLock::new();

macro_rules! load_sym {
    ($lib:expr, $name:ident) => {{
        let sym_name = concat!(stringify!($name), "\0");
        let sym = $lib
            .get(sym_name.as_bytes())
            .map_err(|e| format!("missing symbol {}: {e}", stringify!($name)))?;
        *sym
    }};
}

impl CudaDriverApi {
    pub fn get() -> CudaResult<&'static Self> {
        let res = DRIVER.get_or_init(|| unsafe {
            let lib = Library::new("libcuda.so.1")
                .or_else(|_| Library::new("libcuda.so"))
                .map_err(|e| e.to_string())?;

            let api = CudaDriverApi {
                cuInit: load_sym!(lib, cuInit),
                cuDriverGetVersion: load_sym!(lib, cuDriverGetVersion),
                cuDeviceGetCount: load_sym!(lib, cuDeviceGetCount),
                cuDeviceGet: load_sym!(lib, cuDeviceGet),
                cuDeviceGetName: load_sym!(lib, cuDeviceGetName),
                cuDeviceGetAttribute: load_sym!(lib, cuDeviceGetAttribute),
                cuDeviceTotalMem_v2: load_sym!(lib, cuDeviceTotalMem_v2),
                cuDevicePrimaryCtxRetain: load_sym!(lib, cuDevicePrimaryCtxRetain),
                cuDevicePrimaryCtxRelease_v2: load_sym!(lib, cuDevicePrimaryCtxRelease_v2),
                cuCtxSetCurrent: load_sym!(lib, cuCtxSetCurrent),
                cuCtxSetLimit: load_sym!(lib, cuCtxSetLimit),
                cuCtxSynchronize: load_sym!(lib, cuCtxSynchronize),
                cuMemGetInfo_v2: load_sym!(lib, cuMemGetInfo_v2),
                cuMemAlloc_v2: load_sym!(lib, cuMemAlloc_v2),
                cuMemFree_v2: load_sym!(lib, cuMemFree_v2),
                cuMemAllocHost_v2: load_sym!(lib, cuMemAllocHost_v2),
                cuMemHostAlloc: load_sym!(lib, cuMemHostAlloc),
                cuMemHostGetDevicePointer_v2: load_sym!(lib, cuMemHostGetDevicePointer_v2),
                cuMemFreeHost: load_sym!(lib, cuMemFreeHost),
                cuMemcpyHtoD_v2: load_sym!(lib, cuMemcpyHtoD_v2),
                cuMemcpyHtoDAsync_v2: load_sym!(lib, cuMemcpyHtoDAsync_v2),
                cuMemcpyDtoH_v2: load_sym!(lib, cuMemcpyDtoH_v2),
                cuMemcpyDtoHAsync_v2: load_sym!(lib, cuMemcpyDtoHAsync_v2),
                cuMemcpyDtoDAsync_v2: load_sym!(lib, cuMemcpyDtoDAsync_v2),
                cuMemsetD8Async: load_sym!(lib, cuMemsetD8Async),
                cuModuleLoadData: load_sym!(lib, cuModuleLoadData),
                cuModuleUnload: load_sym!(lib, cuModuleUnload),
                cuModuleGetFunction: load_sym!(lib, cuModuleGetFunction),
                cuFuncSetAttribute: load_sym!(lib, cuFuncSetAttribute),
                cuTensorMapEncodeTiled: load_sym!(lib, cuTensorMapEncodeTiled),
                cuStreamCreate: load_sym!(lib, cuStreamCreate),
                cuStreamSetAttribute: load_sym!(lib, cuStreamSetAttribute),
                cuStreamDestroy_v2: load_sym!(lib, cuStreamDestroy_v2),
                cuStreamSynchronize: load_sym!(lib, cuStreamSynchronize),
                cuStreamWaitEvent: load_sym!(lib, cuStreamWaitEvent),
                cuEventCreate: load_sym!(lib, cuEventCreate),
                cuEventDestroy_v2: load_sym!(lib, cuEventDestroy_v2),
                cuEventRecord: load_sym!(lib, cuEventRecord),
                cuEventQuery: load_sym!(lib, cuEventQuery),
                cuEventSynchronize: load_sym!(lib, cuEventSynchronize),
                cuEventElapsedTime: load_sym!(lib, cuEventElapsedTime),
                cuLaunchKernel: load_sym!(lib, cuLaunchKernel),
                cuLaunchKernelEx: load_sym!(lib, cuLaunchKernelEx),
                cuStreamBeginCapture_v2: load_sym!(lib, cuStreamBeginCapture_v2),
                cuStreamBeginCaptureToGraph: load_sym!(lib, cuStreamBeginCaptureToGraph),
                cuStreamEndCapture: load_sym!(lib, cuStreamEndCapture),
                cuGraphCreate: load_sym!(lib, cuGraphCreate),
                cuGraphDestroy: load_sym!(lib, cuGraphDestroy),
                cuGraphGetNodes: load_sym!(lib, cuGraphGetNodes),
                cuGraphConditionalHandleCreate: load_sym!(lib, cuGraphConditionalHandleCreate),
                cuGraphAddNode_v2: load_sym!(lib, cuGraphAddNode_v2),
                cuGraphInstantiateWithFlags: load_sym!(lib, cuGraphInstantiateWithFlags),
                cuGraphExecDestroy: load_sym!(lib, cuGraphExecDestroy),
                cuGraphLaunch: load_sym!(lib, cuGraphLaunch),
                cuGetErrorName: load_sym!(lib, cuGetErrorName),
                cuGetErrorString: load_sym!(lib, cuGetErrorString),
                _lib: lib,
            };

            let rc = (api.cuInit)(0);
            if rc != CUDA_SUCCESS {
                return Err(format!("cuInit(0) failed with code {rc}"));
            }
            Ok(api)
        });

        res.as_ref().map_err(|e| CudaError::LibraryLoad(e.clone()))
    }

    pub fn check(&self, op: &'static str, code: CUresult) -> CudaResult<()> {
        if code == CUDA_SUCCESS {
            return Ok(());
        }
        let mut name_ptr: *const c_char = std::ptr::null();
        let mut desc_ptr: *const c_char = std::ptr::null();
        let name = unsafe {
            if (self.cuGetErrorName)(code, &mut name_ptr) == CUDA_SUCCESS && !name_ptr.is_null() {
                CStr::from_ptr(name_ptr).to_string_lossy().into_owned()
            } else {
                "CUDA_ERROR_UNKNOWN".to_string()
            }
        };
        let desc = unsafe {
            if (self.cuGetErrorString)(code, &mut desc_ptr) == CUDA_SUCCESS && !desc_ptr.is_null() {
                CStr::from_ptr(desc_ptr).to_string_lossy().into_owned()
            } else {
                "no description".to_string()
            }
        };
        Err(CudaError::Driver {
            op,
            code,
            name,
            desc,
        })
    }
}
