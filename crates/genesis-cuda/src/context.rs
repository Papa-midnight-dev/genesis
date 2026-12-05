use crate::ffi::{
    CUaccessPolicyWindow, CUcontext, CUdevice, CUdeviceptr, CUfunction, CUlaunchAttribute,
    CUlaunchConfig, CUmodule, CUstream, CUstreamAttrValue, CUtensorMap, CudaDriverApi, CudaError,
    CudaResult, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
    CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE,
    CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
    CU_DEVICE_ATTRIBUTE_WARP_SIZE, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
    CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, CU_LIMIT_PERSISTING_L2_CACHE_SIZE,
    CU_MEMHOSTALLOC_DEVICEMAP, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, CU_STREAM_NON_BLOCKING,
    CU_TENSOR_MAP_DATA_TYPE_UINT8, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
    CU_TENSOR_MAP_INTERLEAVE_NONE,
};
use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::fmt;
use std::marker::PhantomData;
use std::mem;
use std::sync::atomic::{AtomicBool, Ordering};

static PDL_ENABLED: AtomicBool = AtomicBool::new(true);

mod sealed {
    pub trait Sealed {}
}

/// Sealed marker trait for plain-old-data GPU element types (`size_of::<Self>() > 0`,
/// `Copy + 'static`, no invalid bit patterns, all-zeros valid).
///
/// # Safety
/// Every all-zeros and arbitrary byte pattern must be a valid value of `Self`, and `Self`
/// must not be a zero-sized type.
pub unsafe trait DevicePod: Copy + 'static + sealed::Sealed {}

macro_rules! impl_device_pod {
    ($($t:ty),* $(,)?) => {
        $(
            impl sealed::Sealed for $t {}
            unsafe impl DevicePod for $t {}
        )*
    };
}

impl_device_pod!(
    u8, i8, u16, i16, u32, i32, u64, i64, f32, f64,
    half::bf16, half::f16,
    genesis_core::spec_decode::LeviathanRowDesc,
    genesis_core::spec_decode::TreeBlockVerifyTopology,
    crate::ops_decode::TokenSlotDesc,
    crate::ops_decode::StepControlBlock,
    crate::ops_dflash2::SampleControlBlock,
    crate::ops_dflash2::DFlash2MsSlotDesc,
    crate::ops_dflash2::DFlash2MsTapWriteDesc,
    crate::ops_moe_tma::TileDesc,
    crate::ops_ms::MsStreamDesc,
    crate::ops_ms::MsTokenMeta,
    crate::qwen4_batch::BatchVerifyRowInfo,
);

pub fn set_pdl_enabled(enabled: bool) {
    PDL_ENABLED.store(enabled, Ordering::Relaxed);
}

pub fn pdl_enabled() -> bool {
    PDL_ENABLED.load(Ordering::Relaxed)
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub ordinal: i32,
    pub name: String,
    pub driver_version: i32,
    pub sm_major: i32,
    pub sm_minor: i32,
    pub sm_count: i32,
    pub warp_size: i32,
    pub max_threads_per_block: i32,
    pub max_shared_mem_per_block: i32,
    pub max_shared_mem_per_block_optin: i32,
    pub total_vram_bytes: usize,
    pub free_vram_bytes: usize,
}

impl fmt::Display for DeviceInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let drv_maj = self.driver_version / 1000;
        let drv_min = (self.driver_version % 1000) / 10;
        let total_gib = self.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let free_gib = self.free_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        write!(
            f,
            "GPU {}: {} | sm_{}{} | {} SMs | CUDA driver {}.{} | VRAM {:.2}/{:.2} GiB free | max_smem_optin={} KiB",
            self.ordinal,
            self.name,
            self.sm_major,
            self.sm_minor,
            self.sm_count,
            drv_maj,
            drv_min,
            free_gib,
            total_gib,
            self.max_shared_mem_per_block_optin / 1024,
        )
    }
}

/// Safe RAII handle to a CUDA primary context on a single device.
pub struct CudaContext {
    api: &'static CudaDriverApi,
    device: CUdevice,
    ordinal: i32,
    ctx: CUcontext,
}

impl CudaContext {
    pub fn new(ordinal: i32) -> CudaResult<Self> {
        let api = CudaDriverApi::get()?;
        let mut count: c_int = 0;
        unsafe {
            api.check("cuDeviceGetCount", (api.cuDeviceGetCount)(&mut count))?;
        }
        if ordinal < 0 || ordinal >= count {
            return Err(CudaError::InvalidArgument(format!(
                "device ordinal {ordinal} out of range (detected {count} CUDA devices)"
            )));
        }

        let mut device: CUdevice = 0;
        unsafe {
            api.check("cuDeviceGet", (api.cuDeviceGet)(&mut device, ordinal))?;
        }

        // Verify Blackwell SM120 (`sm_120` / `sm_120a`) compute capability before retaining context,
        // because all compiled cubins target `sm_120a` instruction sets (TMA, mxf4nvf4, PDL).
        let mut sm_major: c_int = 0;
        let mut sm_minor: c_int = 0;
        unsafe {
            api.check(
                "cuDeviceGetAttribute(SM_MAJOR)",
                (api.cuDeviceGetAttribute)(
                    &mut sm_major,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                    device,
                ),
            )?;
            api.check(
                "cuDeviceGetAttribute(SM_MINOR)",
                (api.cuDeviceGetAttribute)(
                    &mut sm_minor,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                    device,
                ),
            )?;
        }
        if sm_major != 12 || sm_minor != 0 {
            return Err(CudaError::InvalidArgument(format!(
                "GENESIS requires NVIDIA Blackwell sm_120 (compute capability 12.0), found sm_{sm_major}{sm_minor} on device {ordinal}"
            )));
        }

        let mut ctx: CUcontext = std::ptr::null_mut();
        unsafe {
            api.check(
                "cuDevicePrimaryCtxRetain",
                (api.cuDevicePrimaryCtxRetain)(&mut ctx, device),
            )?;
            api.check("cuCtxSetCurrent", (api.cuCtxSetCurrent)(ctx))?;
        }

        Ok(Self {
            api,
            device,
            ordinal,
            ctx,
        })
    }

    pub fn make_current(&self) -> CudaResult<()> {
        unsafe {
            self.api
                .check("cuCtxSetCurrent", (self.api.cuCtxSetCurrent)(self.ctx))
        }
    }

    pub fn raw_ctx(&self) -> CUcontext {
        self.ctx
    }

    pub fn driver_api(&self) -> &'static CudaDriverApi {
        self.api
    }

    pub fn synchronize(&self) -> CudaResult<()> {
        self.make_current()?;
        unsafe {
            self.api
                .check("cuCtxSynchronize", (self.api.cuCtxSynchronize)())
        }
    }

    pub fn device_info(&self) -> CudaResult<DeviceInfo> {
        self.make_current()?;
        let mut driver_version: c_int = 0;
        unsafe {
            self.api.check(
                "cuDriverGetVersion",
                (self.api.cuDriverGetVersion)(&mut driver_version),
            )?;
        }

        let mut name_buf = [0u8; 256];
        unsafe {
            self.api.check(
                "cuDeviceGetName",
                (self.api.cuDeviceGetName)(
                    name_buf.as_mut_ptr() as *mut c_char,
                    name_buf.len() as c_int,
                    self.device,
                ),
            )?;
        }
        let nul = name_buf
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(name_buf.len());
        let name = String::from_utf8_lossy(&name_buf[..nul]).into_owned();

        let attr = |a: c_int| -> CudaResult<i32> {
            let mut val: c_int = 0;
            unsafe {
                self.api.check(
                    "cuDeviceGetAttribute",
                    (self.api.cuDeviceGetAttribute)(&mut val, a, self.device),
                )?;
            }
            Ok(val)
        };

        let mut total_vram_bytes: usize = 0;
        let mut free_vram_bytes: usize = 0;
        let mut ctx_total: usize = 0;
        unsafe {
            self.api.check(
                "cuDeviceTotalMem_v2",
                (self.api.cuDeviceTotalMem_v2)(&mut total_vram_bytes, self.device),
            )?;
            self.api.check(
                "cuMemGetInfo_v2",
                (self.api.cuMemGetInfo_v2)(&mut free_vram_bytes, &mut ctx_total),
            )?;
        }

        Ok(DeviceInfo {
            ordinal: self.ordinal,
            name,
            driver_version,
            sm_major: attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
            sm_minor: attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
            sm_count: attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?,
            warp_size: attr(CU_DEVICE_ATTRIBUTE_WARP_SIZE)?,
            max_threads_per_block: attr(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)?,
            max_shared_mem_per_block: attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)?,
            max_shared_mem_per_block_optin: attr(
                CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
            )?,
            total_vram_bytes,
            free_vram_bytes,
        })
    }

    pub fn create_stream(&self) -> CudaResult<CudaStream> {
        self.make_current()?;
        let mut handle: CUstream = std::ptr::null_mut();
        unsafe {
            self.api.check(
                "cuStreamCreate",
                (self.api.cuStreamCreate)(&mut handle, CU_STREAM_NON_BLOCKING),
            )?;
        }
        Ok(CudaStream {
            api: self.api,
            handle,
        })
    }

    pub fn load_module(&self, cubin: &[u8]) -> CudaResult<CudaModule> {
        self.make_current()?;
        let mut handle: CUmodule = std::ptr::null_mut();
        unsafe {
            self.api.check(
                "cuModuleLoadData",
                (self.api.cuModuleLoadData)(&mut handle, cubin.as_ptr() as *const c_void),
            )?;
        }
        Ok(CudaModule {
            api: self.api,
            handle,
        })
    }

    pub fn alloc<T: DevicePod>(&self, len: usize) -> CudaResult<DeviceBuffer<T>> {
        assert!(mem::size_of::<T>() > 0, "DeviceBuffer does not allow zero-sized types");
        self.make_current()?;
        let bytes = len
            .checked_mul(mem::size_of::<T>())
            .ok_or_else(|| CudaError::InvalidArgument("allocation byte size overflow".into()))?;
        let mut ptr: CUdeviceptr = 0;
        if bytes > 0 {
            unsafe {
                self.api
                    .check("cuMemAlloc_v2", (self.api.cuMemAlloc_v2)(&mut ptr, bytes))?;
            }
        }
        Ok(DeviceBuffer {
            api: self.api,
            ptr,
            len,
            owned: true,
            _marker: PhantomData,
        })
    }

    pub fn max_persisting_l2_cache_size(&self) -> CudaResult<usize> {
        let mut val: c_int = 0;
        unsafe {
            self.api.check(
                "cuDeviceGetAttribute(MAX_PERSISTING_L2_CACHE_SIZE)",
                (self.api.cuDeviceGetAttribute)(
                    &mut val,
                    CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE,
                    self.device,
                ),
            )?;
        }
        Ok(val.max(0) as usize)
    }

    pub fn max_access_policy_window_size(&self) -> CudaResult<usize> {
        let mut val: c_int = 0;
        unsafe {
            self.api.check(
                "cuDeviceGetAttribute(MAX_ACCESS_POLICY_WINDOW_SIZE)",
                (self.api.cuDeviceGetAttribute)(
                    &mut val,
                    CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE,
                    self.device,
                ),
            )?;
        }
        Ok(val.max(0) as usize)
    }

    pub fn set_persisting_l2_cache_size(&self, bytes: usize) -> CudaResult<()> {
        self.make_current()?;
        unsafe {
            self.api.check(
                "cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE)",
                (self.api.cuCtxSetLimit)(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, bytes),
            )
        }
    }

    /// Activate a stream persisting-L2 access policy window with RAII teardown:
    /// on drop, synchronizes `stream`, resets the stream's access policy window to `NORMAL` (0 bytes),
    /// and resets `CU_LIMIT_PERSISTING_L2_CACHE_SIZE` to `0` before the caller's backing slab is freed.
    pub fn activate_l2_persist_window(
        &self,
        stream: &CudaStream,
        base_ptr: u64,
        num_bytes: usize,
        hit_ratio: f32,
    ) -> CudaResult<L2PersistWindowGuard> {
        let clamped = num_bytes.min(58 * 1024 * 1024);
        self.set_persisting_l2_cache_size(clamped)?;
        if let Err(e) = stream.set_access_policy_window(
            base_ptr,
            clamped,
            hit_ratio,
            crate::ffi::CU_ACCESS_PROPERTY_PERSISTING,
            crate::ffi::CU_ACCESS_PROPERTY_NORMAL,
        ) {
            let _ = self.set_persisting_l2_cache_size(0);
            return Err(e);
        }
        Ok(L2PersistWindowGuard {
            api: self.api,
            ctx: self.ctx,
            stream: stream.raw(),
        })
    }

    /// Create a non-owning `DeviceBuffer<T>` sub-view inside a parent slab allocation and upload `data`.
    ///
    /// # Safety
    /// The caller MUST guarantee that `slab` outlives the returned non-owning `DeviceBuffer<T>`
    /// (for example, in `ModelWeights`, `layers` is declared before `_l2_persist_slab` so Rust's
    /// reverse-declaration drop order drops all sub-views before freeing `_l2_persist_slab`) and
    /// that no two sub-allocations alias overlapping mutable byte ranges.
    pub(crate) unsafe fn sub_alloc_from_slice<T: DevicePod>(
        &self,
        slab: &DeviceBuffer<u8>,
        byte_offset: usize,
        data: &[T],
    ) -> CudaResult<DeviceBuffer<T>> {
        assert!(mem::size_of::<T>() > 0);
        let bytes = data
            .len()
            .checked_mul(mem::size_of::<T>())
            .ok_or_else(|| CudaError::InvalidArgument("sub_alloc byte size overflow".into()))?;
        let end = byte_offset
            .checked_add(bytes)
            .ok_or_else(|| CudaError::InvalidArgument("sub_alloc offset overflow".into()))?;
        if end > slab.byte_len() {
            return Err(CudaError::InvalidArgument(format!(
                "sub_alloc out of bounds: {end} > {}",
                slab.byte_len()
            )));
        }
        let eff_ptr = slab
            .device_ptr()
            .checked_add(byte_offset as u64)
            .ok_or_else(|| CudaError::InvalidArgument("sub_alloc effective pointer overflow".into()))?;
        if eff_ptr % (mem::align_of::<T>() as u64) != 0 {
            return Err(CudaError::InvalidArgument(format!(
                "sub_alloc unaligned effective ptr 0x{eff_ptr:x} (base=0x{:x}, offset={byte_offset}) for align {}",
                slab.device_ptr(),
                mem::align_of::<T>()
            )));
        }
        self.make_current()?;
        let mut buf = DeviceBuffer {
            api: self.api,
            ptr: eff_ptr,
            len: data.len(),
            owned: false,
            _marker: PhantomData,
        };
        buf.copy_from_host(data)?;
        Ok(buf)
    }

    /// Create a non-owning `DeviceBuffer<T>` sub-view inside an already-allocated/zeroed parent slab.
    ///
    /// # Safety
    /// Same lifetime and non-aliasing requirements as `sub_alloc_from_slice`.
    pub(crate) unsafe fn sub_alloc_view<T: DevicePod>(
        &self,
        slab: &DeviceBuffer<u8>,
        byte_offset: usize,
        len: usize,
    ) -> CudaResult<DeviceBuffer<T>> {
        assert!(mem::size_of::<T>() > 0);
        let bytes = len
            .checked_mul(mem::size_of::<T>())
            .ok_or_else(|| CudaError::InvalidArgument("sub_alloc_view byte size overflow".into()))?;
        let end = byte_offset
            .checked_add(bytes)
            .ok_or_else(|| CudaError::InvalidArgument("sub_alloc_view offset overflow".into()))?;
        if end > slab.byte_len() {
            return Err(CudaError::InvalidArgument(format!(
                "sub_alloc_view out of bounds: {end} > {}",
                slab.byte_len()
            )));
        }
        let eff_ptr = slab
            .device_ptr()
            .checked_add(byte_offset as u64)
            .ok_or_else(|| CudaError::InvalidArgument("sub_alloc_view effective pointer overflow".into()))?;
        if eff_ptr % (mem::align_of::<T>() as u64) != 0 {
            return Err(CudaError::InvalidArgument(format!(
                "sub_alloc_view unaligned effective ptr 0x{eff_ptr:x} (base=0x{:x}, offset={byte_offset}) for align {}",
                slab.device_ptr(),
                mem::align_of::<T>()
            )));
        }
        Ok(DeviceBuffer {
            api: self.api,
            ptr: eff_ptr,
            len,
            owned: false,
            _marker: PhantomData,
        })
    }

    pub fn alloc_zeroed<T: DevicePod>(&self, len: usize) -> CudaResult<DeviceBuffer<T>> {
        let buf = self.alloc::<T>(len)?;
        let bytes = len * mem::size_of::<T>();
        if bytes > 0 {
            unsafe {
                self.api.check(
                    "cuMemsetD8Async(alloc_zeroed)",
                    (self.api.cuMemsetD8Async)(buf.ptr, 0, bytes, std::ptr::null_mut()),
                )?;
                self.api
                    .check("cuCtxSynchronize(alloc_zeroed)", (self.api.cuCtxSynchronize)())?;
            }
        }
        Ok(buf)
    }

    pub fn alloc_from_slice<T: DevicePod>(&self, data: &[T]) -> CudaResult<DeviceBuffer<T>> {
        let mut buf = self.alloc::<T>(data.len())?;
        buf.copy_from_host(data)?;
        Ok(buf)
    }

    /// Allocate page-locked (pinned) host memory via `cuMemAllocHost_v2` for true zero-staging
    /// asynchronous H2D / D2H DMA on non-blocking CUDA streams.
    pub fn alloc_pinned_host_zeroed<T: DevicePod>(&self, len: usize) -> CudaResult<PinnedHostBuffer<T>> {
        assert!(mem::size_of::<T>() > 0, "PinnedHostBuffer does not allow zero-sized types");
        self.make_current()?;
        let bytes = len
            .checked_mul(mem::size_of::<T>())
            .ok_or_else(|| CudaError::InvalidArgument("pinned allocation byte size overflow".into()))?;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        if bytes > 0 {
            unsafe {
                self.api.check(
                    "cuMemAllocHost_v2",
                    (self.api.cuMemAllocHost_v2)(&mut ptr, bytes),
                )?;
                std::ptr::write_bytes(ptr as *mut u8, 0, bytes);
            }
        }
        Ok(PinnedHostBuffer {
            api: self.api,
            ptr: ptr as *mut T,
            len,
        })
    }

    /// Allocate zero-copy device-mapped page-locked host memory (`CU_MEMHOSTALLOC_DEVICEMAP`)
    /// and populate it from `data`, exposing a valid GPU `CUdeviceptr` over PCIe Gen5!
    pub fn alloc_mapped_host_from_slice<T: DevicePod>(&self, data: &[T]) -> CudaResult<MappedHostBuffer<T>> {
        assert!(mem::size_of::<T>() > 0, "MappedHostBuffer does not allow zero-sized types");
        self.make_current()?;
        let len = data.len();
        let bytes = len
            .checked_mul(mem::size_of::<T>())
            .ok_or_else(|| CudaError::InvalidArgument("mapped host allocation overflow".into()))?;
        let mut hptr: *mut c_void = std::ptr::null_mut();
        let mut dptr: CUdeviceptr = 0;
        if bytes > 0 {
            unsafe {
                self.api.check(
                    "cuMemHostAlloc(DEVICEMAP)",
                    (self.api.cuMemHostAlloc)(&mut hptr, bytes, CU_MEMHOSTALLOC_DEVICEMAP),
                )?;
                if let Err(e) = self.api.check(
                    "cuMemHostGetDevicePointer_v2",
                    (self.api.cuMemHostGetDevicePointer_v2)(&mut dptr, hptr, 0),
                ) {
                    let _ = (self.api.cuMemFreeHost)(hptr);
                    return Err(e);
                }
                std::ptr::copy_nonoverlapping(data.as_ptr(), hptr as *mut T, len);
            }
        }
        Ok(MappedHostBuffer {
            api: self.api,
            host_ptr: hptr as *mut T,
            dev_ptr: dptr,
            len,
        })
    }

    pub fn memcpy_dtod_async(
        &self,
        stream: &CudaStream,
        dst: CUdeviceptr,
        src: CUdeviceptr,
        bytes: usize,
    ) -> CudaResult<()> {
        if bytes == 0 {
            return Ok(());
        }
        unsafe {
            self.api.check(
                "cuMemcpyDtoDAsync_v2",
                (self.api.cuMemcpyDtoDAsync_v2)(dst, src, bytes, stream.raw()),
            )
        }
    }

    /// Asynchronously copy `bytes` from device pointer `src` into raw host pointer `dst` on `stream`.
    ///
    /// # Safety
    /// - `dst` must be valid for writes of `bytes` bytes and remain alive/unaliased until `stream` completes.
    /// - `src` must be a valid device allocation of at least `bytes` bytes.
    pub unsafe fn memcpy_dtoh_async(
        &self,
        stream: &CudaStream,
        dst: *mut u8,
        src: CUdeviceptr,
        bytes: usize,
    ) -> CudaResult<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.api.check(
            "cuMemcpyDtoHAsync_v2",
            (self.api.cuMemcpyDtoHAsync_v2)(dst as *mut c_void, src, bytes, stream.raw()),
        )
    }

    /// Asynchronously copy `bytes` from raw host pointer `src` into device pointer `dst` on `stream`.
    ///
    /// # Safety
    /// - `src` must be valid for reads of `bytes` bytes and remain alive/unmodified until `stream` completes.
    /// - `dst` must be a valid device allocation of at least `bytes` bytes.
    pub unsafe fn memcpy_htod_async(
        &self,
        stream: &CudaStream,
        dst: CUdeviceptr,
        src: *const u8,
        bytes: usize,
    ) -> CudaResult<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.api.check(
            "cuMemcpyHtoDAsync_v2",
            (self.api.cuMemcpyHtoDAsync_v2)(dst, src as *const c_void, bytes, stream.raw()),
        )
    }

    pub fn memset_zero_async(
        &self,
        stream: &CudaStream,
        dst: CUdeviceptr,
        bytes: usize,
    ) -> CudaResult<()> {
        if bytes == 0 {
            return Ok(());
        }
        unsafe {
            self.api.check(
                "cuMemsetD8Async",
                (self.api.cuMemsetD8Async)(dst, 0, bytes, stream.raw()),
            )
        }
    }

    /// Encode a 2D UINT8 TMA TensorMap descriptor for row-major `[height_rows, width_bytes]`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_tma_2d_u8(
        &self,
        base_ptr: CUdeviceptr,
        width_bytes: u64,
        height_rows: u64,
        row_stride_bytes: u64,
        box_width: u32,
        box_height: u32,
        swizzle: c_int,
        l2_promotion: c_int,
    ) -> CudaResult<CUtensorMap> {
        let mut tmap = CUtensorMap::default();
        let global_dim = [width_bytes, height_rows];
        let global_strides = [row_stride_bytes];
        let box_dim = [box_width as c_uint, box_height as c_uint];
        let elem_strides = [1 as c_uint, 1 as c_uint];
        unsafe {
            self.api.check(
                "cuTensorMapEncodeTiled(2D u8)",
                (self.api.cuTensorMapEncodeTiled)(
                    &mut tmap as *mut CUtensorMap,
                    CU_TENSOR_MAP_DATA_TYPE_UINT8,
                    2,
                    base_ptr as *mut c_void,
                    global_dim.as_ptr(),
                    global_strides.as_ptr(),
                    box_dim.as_ptr(),
                    elem_strides.as_ptr(),
                    CU_TENSOR_MAP_INTERLEAVE_NONE,
                    swizzle,
                    l2_promotion,
                    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
                ),
            )?;
        }
        Ok(tmap)
    }

    /// Encode a 3D UINT8 TMA TensorMap descriptor for `[dim2, dim1, dim0_bytes]`,
    /// e.g. expert weights `[E, N, K_bytes]`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_tma_3d_u8(
        &self,
        base_ptr: CUdeviceptr,
        dim0_bytes: u64,
        dim1: u64,
        dim2: u64,
        stride1_bytes: u64,
        stride2_bytes: u64,
        box0: u32,
        box1: u32,
        box2: u32,
        swizzle: c_int,
        l2_promotion: c_int,
    ) -> CudaResult<CUtensorMap> {
        let mut tmap = CUtensorMap::default();
        let global_dim = [dim0_bytes, dim1, dim2];
        let global_strides = [stride1_bytes, stride2_bytes];
        let box_dim = [box0 as c_uint, box1 as c_uint, box2 as c_uint];
        let elem_strides = [1 as c_uint, 1 as c_uint, 1 as c_uint];
        unsafe {
            self.api.check(
                "cuTensorMapEncodeTiled(3D u8)",
                (self.api.cuTensorMapEncodeTiled)(
                    &mut tmap as *mut CUtensorMap,
                    CU_TENSOR_MAP_DATA_TYPE_UINT8,
                    3,
                    base_ptr as *mut c_void,
                    global_dim.as_ptr(),
                    global_strides.as_ptr(),
                    box_dim.as_ptr(),
                    elem_strides.as_ptr(),
                    CU_TENSOR_MAP_INTERLEAVE_NONE,
                    swizzle,
                    l2_promotion,
                    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
                ),
            )?;
        }
        Ok(tmap)
    }

    /// Encode a 4D UINT8 TMA TensorMap descriptor for `[dim3, dim2, dim1, dim0_bytes]`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_tma_4d_u8(
        &self,
        base_ptr: CUdeviceptr,
        dim0_bytes: u64,
        dim1: u64,
        dim2: u64,
        dim3: u64,
        stride1_bytes: u64,
        stride2_bytes: u64,
        stride3_bytes: u64,
        box0: u32,
        box1: u32,
        box2: u32,
        box3: u32,
        swizzle: c_int,
        l2_promotion: c_int,
    ) -> CudaResult<CUtensorMap> {
        let mut tmap = CUtensorMap::default();
        let global_dim = [dim0_bytes, dim1, dim2, dim3];
        let global_strides = [stride1_bytes, stride2_bytes, stride3_bytes];
        let box_dim = [box0 as c_uint, box1 as c_uint, box2 as c_uint, box3 as c_uint];
        let elem_strides = [1 as c_uint, 1 as c_uint, 1 as c_uint, 1 as c_uint];
        unsafe {
            self.api.check(
                "cuTensorMapEncodeTiled(4D u8)",
                (self.api.cuTensorMapEncodeTiled)(
                    &mut tmap as *mut CUtensorMap,
                    CU_TENSOR_MAP_DATA_TYPE_UINT8,
                    4,
                    base_ptr as *mut c_void,
                    global_dim.as_ptr(),
                    global_strides.as_ptr(),
                    box_dim.as_ptr(),
                    elem_strides.as_ptr(),
                    CU_TENSOR_MAP_INTERLEAVE_NONE,
                    swizzle,
                    l2_promotion,
                    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
                ),
            )?;
        }
        Ok(tmap)
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.api.cuDevicePrimaryCtxRelease_v2)(self.device);
        }
    }
}

pub struct CudaStream {
    api: &'static CudaDriverApi,
    handle: CUstream,
}

impl CudaStream {
    pub fn raw(&self) -> CUstream {
        self.handle
    }

    pub fn synchronize(&self) -> CudaResult<()> {
        unsafe {
            self.api.check(
                "cuStreamSynchronize",
                (self.api.cuStreamSynchronize)(self.handle),
            )
        }
    }

    pub fn wait_event(&self, event: &CudaEvent) -> CudaResult<()> {
        unsafe {
            self.api.check(
                "cuStreamWaitEvent",
                (self.api.cuStreamWaitEvent)(self.handle, event.handle, 0),
            )
        }
    }

    pub fn set_access_policy_window(
        &self,
        base_ptr: u64,
        num_bytes: usize,
        hit_ratio: f32,
        hit_prop: c_int,
        miss_prop: c_int,
    ) -> CudaResult<()> {
        if !hit_ratio.is_finite() || !(0.0..=1.0).contains(&hit_ratio) {
            return Err(CudaError::InvalidArgument(format!(
                "set_access_policy_window invalid hit_ratio={hit_ratio} (must be finite in 0.0..=1.0)"
            )));
        }
        if miss_prop == crate::ffi::CU_ACCESS_PROPERTY_PERSISTING {
            return Err(CudaError::InvalidArgument(
                "set_access_policy_window: miss_prop cannot be CU_ACCESS_PROPERTY_PERSISTING".into(),
            ));
        }
        if base_ptr == 0 && num_bytes > 0 {
            return Err(CudaError::InvalidArgument(
                "set_access_policy_window: base_ptr is null with non-zero num_bytes".into(),
            ));
        }
        let attr = CUstreamAttrValue::access_policy_window(CUaccessPolicyWindow {
            base_ptr: base_ptr as *mut c_void,
            num_bytes,
            hitRatio: hit_ratio,
            hitProp: hit_prop,
            missProp: miss_prop,
        });
        unsafe {
            self.api.check(
                "cuStreamSetAttribute(ACCESS_POLICY_WINDOW)",
                (self.api.cuStreamSetAttribute)(
                    self.handle,
                    CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,
                    &attr as *const CUstreamAttrValue,
                ),
            )
        }
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.api.cuStreamDestroy_v2)(self.handle);
        }
    }
}

/// RAII guard for a stream persisting-L2 access policy window + context L2 reservation.
/// On drop, synchronizes `stream`, resets the stream window to `NORMAL` (0 bytes), and
/// clears `CU_LIMIT_PERSISTING_L2_CACHE_SIZE` to `0` so the caller's backing slab can be
/// safely freed with zero dangling CUDA stream policy pointers.
pub struct L2PersistWindowGuard {
    api: &'static CudaDriverApi,
    ctx: CUcontext,
    stream: CUstream,
}

unsafe impl Send for L2PersistWindowGuard {}

impl L2PersistWindowGuard {
    pub fn synchronize_stream(&self) {
        unsafe {
            let _ = (self.api.cuCtxSetCurrent)(self.ctx);
            let _ = (self.api.cuStreamSynchronize)(self.stream);
        }
    }
}

impl Drop for L2PersistWindowGuard {
    fn drop(&mut self) {
        let attr = CUstreamAttrValue::access_policy_window(CUaccessPolicyWindow {
            base_ptr: std::ptr::null_mut(),
            num_bytes: 0,
            hitRatio: 0.0,
            hitProp: crate::ffi::CU_ACCESS_PROPERTY_NORMAL,
            missProp: crate::ffi::CU_ACCESS_PROPERTY_NORMAL,
        });
        unsafe {
            let _ = (self.api.cuCtxSetCurrent)(self.ctx);
            let _ = (self.api.cuStreamSynchronize)(self.stream);
            let _ = (self.api.cuStreamSetAttribute)(
                self.stream,
                CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,
                &attr as *const CUstreamAttrValue,
            );
            let _ = (self.api.cuCtxSetLimit)(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, 0);
        }
    }
}

/// Lightweight GPU synchronization event (`CU_EVENT_DISABLE_TIMING`) for epoch quarantine
/// and non-blocking `cuEventQuery` completion checks.
pub struct CudaEvent {
    api: &'static CudaDriverApi,
    handle: crate::ffi::CUevent,
}

unsafe impl Send for CudaEvent {}

impl CudaEvent {
    pub fn create_fast(ctx: &CudaContext) -> CudaResult<Self> {
        let mut handle: crate::ffi::CUevent = std::ptr::null_mut();
        const CU_EVENT_DISABLE_TIMING: c_uint = 0x2;
        unsafe {
            ctx.api.check(
                "cuEventCreate",
                (ctx.api.cuEventCreate)(&mut handle, CU_EVENT_DISABLE_TIMING),
            )?;
        }
        Ok(Self {
            api: ctx.api,
            handle,
        })
    }

    pub fn create_timing(ctx: &CudaContext) -> CudaResult<Self> {
        let mut handle: crate::ffi::CUevent = std::ptr::null_mut();
        unsafe {
            ctx.api
                .check("cuEventCreate", (ctx.api.cuEventCreate)(&mut handle, 0))?;
        }
        Ok(Self {
            api: ctx.api,
            handle,
        })
    }

    pub fn elapsed_ms(&self, end: &CudaEvent) -> CudaResult<f32> {
        let mut ms: f32 = 0.0;
        unsafe {
            self.api.check(
                "cuEventElapsedTime",
                (self.api.cuEventElapsedTime)(&mut ms, self.handle, end.handle),
            )?;
        }
        Ok(ms)
    }

    pub fn record(&self, stream: &CudaStream) -> CudaResult<()> {
        unsafe {
            self.api
                .check("cuEventRecord", (self.api.cuEventRecord)(self.handle, stream.raw()))
        }
    }

    /// Non-blocking poll: returns `Ok(true)` once all work prior to `record()` has completed on GPU,
    /// `Ok(false)` while still in flight (`CUDA_ERROR_NOT_READY == 600`).
    pub fn is_complete(&self) -> CudaResult<bool> {
        const CUDA_ERROR_NOT_READY: c_int = 600;
        let rc = unsafe { (self.api.cuEventQuery)(self.handle) };
        if rc == 0 {
            Ok(true)
        } else if rc == CUDA_ERROR_NOT_READY {
            Ok(false)
        } else {
            self.api.check("cuEventQuery", rc)?;
            Ok(true)
        }
    }

    pub fn synchronize(&self) -> CudaResult<()> {
        unsafe {
            self.api
                .check("cuEventSynchronize", (self.api.cuEventSynchronize)(self.handle))
        }
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                let _ = (self.api.cuEventDestroy_v2)(self.handle);
            }
        }
    }
}

pub struct CudaModule {
    api: &'static CudaDriverApi,
    handle: CUmodule,
}

impl CudaModule {
    pub fn function(&self, name: &str) -> CudaResult<CudaFunction> {
        let cname = CString::new(name)
            .map_err(|_| CudaError::InvalidArgument(format!("interior NUL in symbol {name}")))?;
        let mut func: CUfunction = std::ptr::null_mut();
        unsafe {
            self.api.check(
                "cuModuleGetFunction",
                (self.api.cuModuleGetFunction)(&mut func, self.handle, cname.as_ptr()),
            )?;
        }
        Ok(CudaFunction {
            api: self.api,
            handle: func,
        })
    }
}

impl Drop for CudaModule {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.api.cuModuleUnload)(self.handle);
        }
    }
}

#[derive(Clone, Copy)]
pub struct CudaFunction {
    api: &'static CudaDriverApi,
    handle: CUfunction,
}

impl CudaFunction {
    /// # Safety
    /// Caller must ensure `params` match the CUDA kernel ABI and all device pointers remain valid
    /// until the stream completes execution.
    pub unsafe fn launch(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem_bytes: u32,
        stream: &CudaStream,
        params: &mut [*mut c_void],
    ) -> CudaResult<()> {
        self.api.check(
            "cuLaunchKernel",
            (self.api.cuLaunchKernel)(
                self.handle,
                grid.0 as c_uint,
                grid.1 as c_uint,
                grid.2 as c_uint,
                block.0 as c_uint,
                block.1 as c_uint,
                block.2 as c_uint,
                shared_mem_bytes as c_uint,
                stream.raw(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ),
        )
    }

    /// Launch with Blackwell Programmatic Dependent Launch (PDL / `griddepcontrol`) enabled!
    /// # Safety
    /// Same safety invariants as `launch`.
    pub unsafe fn launch_pdl(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem_bytes: u32,
        stream: &CudaStream,
        params: &mut [*mut c_void],
    ) -> CudaResult<()> {
        if !pdl_enabled() {
            return self.launch(grid, block, shared_mem_bytes, stream, params);
        }
        let mut attr = CUlaunchAttribute::pdl_serialization_allowed(true);
        let cfg = CUlaunchConfig {
            gridDimX: grid.0 as c_uint,
            gridDimY: grid.1 as c_uint,
            gridDimZ: grid.2 as c_uint,
            blockDimX: block.0 as c_uint,
            blockDimY: block.1 as c_uint,
            blockDimZ: block.2 as c_uint,
            sharedMemBytes: shared_mem_bytes as c_uint,
            hStream: stream.raw(),
            attrs: &mut attr,
            numAttrs: 1,
        };
        self.api.check(
            "cuLaunchKernelEx",
            (self.api.cuLaunchKernelEx)(&cfg, self.handle, params.as_mut_ptr(), std::ptr::null_mut()),
        )
    }

    pub fn set_max_dynamic_shared_memory_bytes(&self, bytes: i32) -> CudaResult<()> {
        unsafe {
            self.api.check(
                "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
                (self.api.cuFuncSetAttribute)(
                    self.handle,
                    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    bytes as c_int,
                ),
            )
        }
    }

    pub fn set_preferred_shared_memory_carveout(&self, percent: i32) -> CudaResult<()> {
        unsafe {
            self.api.check(
                "cuFuncSetAttribute(PREFERRED_SHARED_MEMORY_CARVEOUT)",
                (self.api.cuFuncSetAttribute)(
                    self.handle,
                    CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    percent as c_int,
                ),
            )
        }
    }

    /// Launch as a CUDA Cooperative Kernel (guaranteed simultaneous SM residency for `grid.sync()`).
    /// Works inside CUDA Graphs!
    /// # Safety
    /// Caller must ensure `grid` fits concurrently on device SMs and `params` match kernel ABI.
    pub unsafe fn launch_cooperative_pdl(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem_bytes: u32,
        stream: &CudaStream,
        params: &mut [*mut c_void],
    ) -> CudaResult<()> {
        let mut attrs = [
            CUlaunchAttribute::cooperative(true),
            CUlaunchAttribute::pdl_serialization_allowed(true),
        ];
        let num_attrs = if pdl_enabled() { 2 } else { 1 };
        let cfg = CUlaunchConfig {
            gridDimX: grid.0 as c_uint,
            gridDimY: grid.1 as c_uint,
            gridDimZ: grid.2 as c_uint,
            blockDimX: block.0 as c_uint,
            blockDimY: block.1 as c_uint,
            blockDimZ: block.2 as c_uint,
            sharedMemBytes: shared_mem_bytes as c_uint,
            hStream: stream.raw(),
            attrs: attrs.as_mut_ptr(),
            numAttrs: num_attrs,
        };
        self.api.check(
            "cuLaunchKernelEx(cooperative)",
            (self.api.cuLaunchKernelEx)(&cfg, self.handle, params.as_mut_ptr(), std::ptr::null_mut()),
        )
    }
}

pub struct DeviceBuffer<T: DevicePod> {
    api: &'static CudaDriverApi,
    ptr: CUdeviceptr,
    len: usize,
    owned: bool,
    _marker: PhantomData<T>,
}

impl<T: DevicePod> DeviceBuffer<T> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn byte_len(&self) -> usize {
        self.len * mem::size_of::<T>()
    }

    pub fn device_ptr(&self) -> CUdeviceptr {
        self.ptr
    }

    pub fn copy_from_host(&mut self, src: &[T]) -> CudaResult<()> {
        if src.len() != self.len {
            return Err(CudaError::InvalidArgument(format!(
                "copy_from_host length mismatch: src={} vs dst={}",
                src.len(),
                self.len
            )));
        }
        self.copy_from_host_prefix(src)
    }

    pub fn copy_from_host_prefix(&mut self, src: &[T]) -> CudaResult<()> {
        self.copy_from_host_at(0, src)
    }

    pub fn copy_from_host_at(&mut self, elem_offset: usize, src: &[T]) -> CudaResult<()> {
        if elem_offset.saturating_add(src.len()) > self.len {
            return Err(CudaError::InvalidArgument(format!(
                "copy_from_host_at overflow: offset={} + src={} > dst={}",
                elem_offset,
                src.len(),
                self.len
            )));
        }
        let bytes = src.len() * mem::size_of::<T>();
        if bytes > 0 {
            let byte_off = (elem_offset * mem::size_of::<T>()) as u64;
            unsafe {
                self.api.check(
                    "cuMemcpyHtoD_v2",
                    (self.api.cuMemcpyHtoD_v2)(
                        self.ptr + byte_off,
                        src.as_ptr() as *const c_void,
                        bytes,
                    ),
                )?;
                // `cuMemcpyHtoD_v2` for <=64 KiB pageable transfers stages asynchronously on Stream 0;
                // sync Stream 0 so `CU_STREAM_NON_BLOCKING` streams never race against the DMA!
                self.api.check(
                    "cuStreamSynchronize(copy_from_host)",
                    (self.api.cuStreamSynchronize)(std::ptr::null_mut()),
                )?;
            }
        }
        Ok(())
    }

    /// Stream-ordered host-to-device copy (strictly ordered on `stream` even when `stream` is
    /// `CU_STREAM_NON_BLOCKING`, preventing host overwrites of in-flight device buffers!).
    ///
    /// # Safety
    /// For pinned host memory (or any async DMA not staged synchronously by the CUDA driver),
    /// `src` MUST remain alive and unmodified until `stream` has finished executing this copy.
    pub unsafe fn copy_from_host_prefix_async(&mut self, stream: &CudaStream, src: &[T]) -> CudaResult<()> {
        self.copy_from_host_async(stream, src)
    }

    /// Stream-ordered host-to-device copy (handles any `src.len() <= self.len`).
    ///
    /// # Safety
    /// `src` MUST remain alive and unmodified until `stream` completes this DMA transfer
    /// (for example, by backing `src` with a persistent `PinnedHostBuffer` or synchronizing
    /// `stream` before dropping/mutating `src`).
    pub unsafe fn copy_from_host_async(&self, stream: &CudaStream, src: &[T]) -> CudaResult<()> {
        if src.len() > self.len {
            return Err(CudaError::InvalidArgument(format!(
                "copy_from_host_async overflow: src={} > dst={}",
                src.len(),
                self.len
            )));
        }
        let bytes = src.len() * mem::size_of::<T>();
        if bytes > 0 {
            self.api.check(
                "cuMemcpyHtoDAsync_v2",
                (self.api.cuMemcpyHtoDAsync_v2)(
                    self.ptr,
                    src.as_ptr() as *const c_void,
                    bytes,
                    stream.raw(),
                ),
            )?;
        }
        Ok(())
    }

    pub fn copy_to_host_prefix(&self, dst: &mut [T]) -> CudaResult<()> {
        if dst.len() > self.len {
            return Err(CudaError::InvalidArgument(format!(
                "copy_to_host_prefix overflow: dst={} > src={}",
                dst.len(),
                self.len
            )));
        }
        let bytes = dst.len() * mem::size_of::<T>();
        if bytes > 0 {
            unsafe {
                self.api.check(
                    "cuMemcpyDtoH_v2",
                    (self.api.cuMemcpyDtoH_v2)(dst.as_mut_ptr() as *mut c_void, self.ptr, bytes),
                )?;
            }
        }
        Ok(())
    }

    /// Stream-ordered device-to-host copy (handles any `dst.len() <= self.len`).
    ///
    /// # Safety
    /// `dst` MUST remain alive and not read until `stream` completes this DMA transfer.
    pub unsafe fn copy_to_host_async(&self, stream: &CudaStream, dst: &mut [T]) -> CudaResult<()> {
        if dst.len() > self.len {
            return Err(CudaError::InvalidArgument(format!(
                "copy_to_host_async overflow: dst={} > src={}",
                dst.len(),
                self.len
            )));
        }
        let bytes = dst.len() * mem::size_of::<T>();
        if bytes > 0 {
            self.api.check(
                "cuMemcpyDtoHAsync_v2",
                (self.api.cuMemcpyDtoHAsync_v2)(
                    dst.as_mut_ptr() as *mut c_void,
                    self.ptr,
                    bytes,
                    stream.raw(),
                ),
            )?;
        }
        Ok(())
    }

    pub fn copy_to_host(&self, dst: &mut [T]) -> CudaResult<()> {
        if dst.len() != self.len {
            return Err(CudaError::InvalidArgument(format!(
                "copy_to_host length mismatch: dst={} vs src={}",
                dst.len(),
                self.len
            )));
        }
        let bytes = self.byte_len();
        if bytes > 0 {
            unsafe {
                self.api.check(
                    "cuMemcpyDtoH_v2",
                    (self.api.cuMemcpyDtoH_v2)(dst.as_mut_ptr() as *mut c_void, self.ptr, bytes),
                )?;
            }
        }
        Ok(())
    }

    pub fn to_vec(&self) -> CudaResult<Vec<T>> {
        let mut raw: Vec<mem::MaybeUninit<T>> = Vec::with_capacity(self.len);
        let bytes = self.byte_len();
        if bytes > 0 {
            unsafe {
                self.api.check(
                    "cuMemcpyDtoH_v2",
                    (self.api.cuMemcpyDtoH_v2)(raw.as_mut_ptr() as *mut c_void, self.ptr, bytes),
                )?;
            }
        }
        // SAFETY: `cuMemcpyDtoH_v2` succeeded and initialized all `self.len` elements of `Copy` type `T`
        // before we construct the initialized `Vec<T>` (zero uninit `&mut [T]` reference!).
        let mut raw = mem::ManuallyDrop::new(raw);
        Ok(unsafe { Vec::from_raw_parts(raw.as_mut_ptr() as *mut T, self.len, raw.capacity()) })
    }
}

impl<T: DevicePod> Drop for DeviceBuffer<T> {
    fn drop(&mut self) {
        if self.owned && self.ptr != 0 {
            unsafe {
                let _ = (self.api.cuMemFree_v2)(self.ptr);
            }
        }
    }
}

/// Safe RAII wrapper around CUDA page-locked (pinned) host memory (`cuMemAllocHost_v2` / `cuMemFreeHost`).
pub struct PinnedHostBuffer<T: DevicePod> {
    api: &'static CudaDriverApi,
    ptr: *mut T,
    len: usize,
}

unsafe impl<T: DevicePod + Send> Send for PinnedHostBuffer<T> {}

impl<T: DevicePod> PinnedHostBuffer<T> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }
}

impl<T: DevicePod> Drop for PinnedHostBuffer<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = (self.api.cuMemFreeHost)(self.ptr as *mut c_void);
            }
        }
    }
}

/// Safe RAII wrapper around zero-copy device-mapped pinned host memory (`CU_MEMHOSTALLOC_DEVICEMAP`).
/// Consumes 0 bytes of GDDR7 VRAM while remaining directly readable by SM120a CUDA kernels via `device_ptr()`.
pub struct MappedHostBuffer<T: DevicePod> {
    api: &'static CudaDriverApi,
    host_ptr: *mut T,
    dev_ptr: CUdeviceptr,
    len: usize,
}

unsafe impl<T: DevicePod + Send> Send for MappedHostBuffer<T> {}

impl<T: DevicePod> MappedHostBuffer<T> {
    pub fn device_ptr(&self) -> u64 {
        self.dev_ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn byte_len(&self) -> usize {
        self.len * mem::size_of::<T>()
    }
}

impl<T: DevicePod> Drop for MappedHostBuffer<T> {
    fn drop(&mut self) {
        if !self.host_ptr.is_null() {
            unsafe {
                let _ = (self.api.cuMemFreeHost)(self.host_ptr as *mut c_void);
            }
        }
    }
}
