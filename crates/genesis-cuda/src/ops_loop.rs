use crate::context::{CudaContext, CudaFunction, CudaModule, CudaStream, DeviceBuffer};
use crate::cubins;
use crate::ffi::CudaResult;
use half::bf16;
use std::ffi::c_void;

pub struct SConv4Kernels {
    _module: CudaModule,
    static_fn: CudaFunction,
    static_vec8_fn: CudaFunction,
    static_resid_vec8_fn: CudaFunction,
    dynamic_fn: CudaFunction,
    commit_fn: CudaFunction,
    commit_inplace_fn: CudaFunction,
    tape_commit_all_fn: CudaFunction,
    save_ckpt64_fn: CudaFunction,
    ckpt_save_all_fn: CudaFunction,
    ckpt_restore_all_fn: CudaFunction,
    copy_dflash_tap_fn: CudaFunction,
    copy_bf16_dflash_tap_fn: CudaFunction,
}

impl SConv4Kernels {
    pub fn load(ctx: &CudaContext) -> CudaResult<Self> {
        let module = ctx.load_module(cubins::SCONV4_CUBIN)?;
        let static_fn = module.function("sconv4_static_bf16_kernel")?;
        let static_vec8_fn = module.function("sconv4_static_bf16_vec8_kernel")?;
        let static_resid_vec8_fn = module.function("sconv4_static_resid_f32_vec8_kernel")?;
        let dynamic_fn = module.function("sconv4_dynamic_bf16_kernel")?;
        let commit_fn = module.function("sconv4_commit_history_bf16_kernel")?;
        let commit_inplace_fn = module.function("sconv4_commit_history_inplace_bf16_kernel")?;
        let tape_commit_all_fn = module.function("sconv_tape_commit_all_kernel")?;
        let save_ckpt64_fn = module.function("sconv4_save_ckpt64_kernel")?;
        let ckpt_save_all_fn = module.function("sconv_ckpt_save_all_kernel")?;
        let ckpt_restore_all_fn = module.function("sconv_ckpt_restore_all_kernel")?;
        let copy_dflash_tap_fn = module.function("copy_f32_to_dflash_tap_bf16_kernel")?;
        let copy_bf16_dflash_tap_fn = module.function("copy_bf16_to_dflash_tap_bf16_kernel")?;
        Ok(Self {
            _module: module,
            static_fn,
            static_vec8_fn,
            static_resid_vec8_fn,
            dynamic_fn,
            commit_fn,
            commit_inplace_fn,
            tape_commit_all_fn,
            save_ckpt64_fn,
            ckpt_save_all_fn,
            ckpt_restore_all_fn,
            copy_dflash_tap_fn,
            copy_bf16_dflash_tap_fn,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_static_resid_f32(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        hist_ptr: u64,
        weight_ptr: u64,
        ancestors_ptr: u64,
        resid_f32_ptr: u64, // 0 => boundary replace (no add)
        out_f32_ptr: u64,
        num_tokens: usize,
        channels: usize,
    ) -> CudaResult<()> {
        debug_assert_eq!(channels & 7, 0);
        let mut x = x_ptr;
        let mut h = hist_ptr;
        let mut w = weight_ptr;
        let mut a = ancestors_ptr;
        let mut r = resid_f32_ptr;
        let mut o = out_f32_ptr;
        let mut nt = num_tokens as i32;
        let mut ch = channels as i32;
        let mut params: [*mut c_void; 8] = [
            &mut x as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut a as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut ch as *mut _ as *mut c_void,
        ];
        let grid_x = (channels / 8).div_ceil(128) as u32;
        unsafe {
            self.static_resid_vec8_fn
                .launch((grid_x, num_tokens as u32, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_static(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        hist_ptr: u64,
        weight_ptr: u64,
        ancestors_ptr: u64,
        out_ptr: u64,
        num_tokens: usize,
        channels: usize,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut h = hist_ptr;
        let mut w = weight_ptr;
        let mut a = ancestors_ptr;
        let mut o = out_ptr;
        let mut nt = num_tokens as i32;
        let mut ch = channels as i32;
        let mut params: [*mut c_void; 7] = [
            &mut x as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut a as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut ch as *mut _ as *mut c_void,
        ];
        if (channels & 7) == 0 && num_tokens >= 16 {
            let grid_x = (channels / 8).div_ceil(128) as u32;
            unsafe {
                self.static_vec8_fn
                    .launch((grid_x, num_tokens as u32, 1), (128, 1, 1), 0, stream, &mut params)
            }
        } else {
            let grid_x = channels.div_ceil(256) as u32;
            unsafe {
                self.static_fn
                    .launch((grid_x, num_tokens as u32, 1), (256, 1, 1), 0, stream, &mut params)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dynamic(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        hist_ptr: u64,
        static_w_ptr: u64,
        dyn_w_ptr: u64,
        ancestors_ptr: u64,
        out_ptr: u64,
        num_tokens: usize,
        channels: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut h = hist_ptr;
        let mut sw = static_w_ptr;
        let mut dw = dyn_w_ptr;
        let mut a = ancestors_ptr;
        let mut o = out_ptr;
        let mut nt = num_tokens as i32;
        let mut ch = channels as i32;
        let mut nh = num_heads as i32;
        let mut hd = head_dim as i32;
        let mut params: [*mut c_void; 10] = [
            &mut x as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
            &mut sw as *mut _ as *mut c_void,
            &mut dw as *mut _ as *mut c_void,
            &mut a as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut ch as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        let grid_x = channels.div_ceil(256) as u32;
        unsafe {
            self.dynamic_fn
                .launch((grid_x, num_tokens as u32, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_commit_history(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        hist_in_ptr: u64,
        hist_out_ptr: u64,
        slots: [i32; 3],
        channels: usize,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut hi = hist_in_ptr;
        let mut ho = hist_out_ptr;
        let mut s0 = slots[0];
        let mut s1 = slots[1];
        let mut s2 = slots[2];
        let mut ch = channels as i32;
        let mut params: [*mut c_void; 7] = [
            &mut x as *mut _ as *mut c_void,
            &mut hi as *mut _ as *mut c_void,
            &mut ho as *mut _ as *mut c_void,
            &mut s0 as *mut _ as *mut c_void,
            &mut s1 as *mut _ as *mut c_void,
            &mut s2 as *mut _ as *mut c_void,
            &mut ch as *mut _ as *mut c_void,
        ];
        let grid_x = channels.div_ceil(256) as u32;
        unsafe {
            self.commit_fn
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_commit_history_inplace(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        hist_ptr: u64,
        slots: [i32; 3],
        channels: usize,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut h = hist_ptr;
        let mut s0 = slots[0];
        let mut s1 = slots[1];
        let mut s2 = slots[2];
        let mut ch = channels as i32;
        let mut params: [*mut c_void; 6] = [
            &mut x as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
            &mut s0 as *mut _ as *mut c_void,
            &mut s1 as *mut _ as *mut c_void,
            &mut s2 as *mut _ as *mut c_void,
            &mut ch as *mut _ as *mut c_void,
        ];
        let grid_x = channels.div_ceil(256) as u32;
        unsafe {
            self.commit_inplace_fn
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn tape_commit_all(
        &self,
        stream: &CudaStream,
        hist_ptrs: u64,
        sconv_tape: u64,
        accepted_slots: u64,
        num_accepted: usize,
        prev_seq_len: usize,
    ) -> CudaResult<()> {
        if num_accepted == 0 {
            return Ok(());
        }
        let mut hp = hist_ptrs;
        let mut st = sconv_tape;
        let mut as_ptr = accepted_slots;
        let mut na = num_accepted as i32;
        let mut ps = prev_seq_len as i32;
        let mut params: [*mut c_void; 5] = [
            &mut hp as *mut _ as *mut c_void,
            &mut st as *mut _ as *mut c_void,
            &mut as_ptr as *mut _ as *mut c_void,
            &mut na as *mut _ as *mut c_void,
            &mut ps as *mut _ as *mut c_void,
        ];
        unsafe { self.tape_commit_all_fn.launch((192, 1, 1), (256, 1, 1), 0, stream, &mut params) }
    }

    pub fn save_ckpt64(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        ckpt_dst: u64,
        num_ckpts: usize,
        channels: usize,
    ) -> CudaResult<()> {
        if num_ckpts == 0 {
            return Ok(());
        }
        let mut x = x_ptr;
        let mut dst = ckpt_dst;
        let mut nc = num_ckpts as i32;
        let mut ch = channels as i32;
        let mut params: [*mut c_void; 4] = [
            &mut x as *mut _ as *mut c_void,
            &mut dst as *mut _ as *mut c_void,
            &mut nc as *mut _ as *mut c_void,
            &mut ch as *mut _ as *mut c_void,
        ];
        unsafe {
            self.save_ckpt64_fn.launch(
                (channels.div_ceil(256) as u32, num_ckpts as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn ckpt_save_all(
        &self,
        stream: &CudaStream,
        hist_ptrs: u64,
        ckpt_slab: u64,
        ckpt_idx: usize,
        max_ckpts: usize,
    ) -> CudaResult<()> {
        let mut hp = hist_ptrs;
        let mut cs = ckpt_slab;
        let mut ci = ckpt_idx as i32;
        let mut mc = max_ckpts as i32;
        let mut params: [*mut c_void; 4] = [
            &mut hp as *mut _ as *mut c_void,
            &mut cs as *mut _ as *mut c_void,
            &mut ci as *mut _ as *mut c_void,
            &mut mc as *mut _ as *mut c_void,
        ];
        unsafe { self.ckpt_save_all_fn.launch((192, 1, 1), (256, 1, 1), 0, stream, &mut params) }
    }

    pub fn ckpt_restore_all(
        &self,
        stream: &CudaStream,
        hist_ptrs: u64,
        ckpt_slab: u64,
        ckpt_idx: usize,
        max_ckpts: usize,
    ) -> CudaResult<()> {
        let mut hp = hist_ptrs;
        let mut cs = ckpt_slab;
        let mut ci = ckpt_idx as i32;
        let mut mc = max_ckpts as i32;
        let mut params: [*mut c_void; 4] = [
            &mut hp as *mut _ as *mut c_void,
            &mut cs as *mut _ as *mut c_void,
            &mut ci as *mut _ as *mut c_void,
            &mut mc as *mut _ as *mut c_void,
        ];
        unsafe { self.ckpt_restore_all_fn.launch((192, 1, 1), (256, 1, 1), 0, stream, &mut params) }
    }

    pub fn copy_f32_to_dflash_tap_bf16(
        &self,
        stream: &CudaStream,
        h_f32: u64,
        tap_dst: u64,
        tap_slot: usize,
        t: usize,
        hidden_size: usize,
    ) -> CudaResult<()> {
        if t == 0 {
            return Ok(());
        }
        let mut hf = h_f32;
        let mut td = tap_dst;
        let mut ts = tap_slot as i32;
        let mut ti = t as i32;
        let mut hs = hidden_size as i32;
        let mut params: [*mut c_void; 5] = [
            &mut hf as *mut _ as *mut c_void,
            &mut td as *mut _ as *mut c_void,
            &mut ts as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
        ];
        unsafe {
            self.copy_dflash_tap_fn.launch(
                (hidden_size.div_ceil(256) as u32, t as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn copy_bf16_to_dflash_tap_bf16(
        &self,
        stream: &CudaStream,
        h_bf16: u64,
        tap_dst: u64,
        tap_slot: usize,
        t: usize,
        hidden_size: usize,
    ) -> CudaResult<()> {
        if t == 0 {
            return Ok(());
        }
        let mut hb = h_bf16;
        let mut td = tap_dst;
        let mut ts = tap_slot as i32;
        let mut ti = t as i32;
        let mut hs = hidden_size as i32;
        let mut params: [*mut c_void; 5] = [
            &mut hb as *mut _ as *mut c_void,
            &mut td as *mut _ as *mut c_void,
            &mut ts as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
        ];
        unsafe {
            self.copy_bf16_dflash_tap_fn.launch(
                (hidden_size.div_ceil(256) as u32, t as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }
}

/// Build standard linear-sequence ancestor table `[num_tokens, 3]` for chunked prefill or decode.
/// `hist_valid` is the number of valid past tokens already in `hist[0..3]` (`0..=3`, where `hist[0]` is `t-1`).
pub fn build_linear_ancestors(num_tokens: usize, hist_valid: usize) -> Vec<i32> {
    let hv = hist_valid.min(3);
    let mut anc = Vec::with_capacity(num_tokens * 3);
    for u in 0..num_tokens {
        for lag in 1..=3 {
            if u >= lag {
                anc.push((u - lag) as i32);
            } else {
                let hslot = lag - 1 - u; // 0 => -2, 1 => -3, 2 => -4
                if hslot < hv {
                    anc.push(-(hslot as i32) - 2);
                } else {
                    anc.push(-1);
                }
            }
        }
    }
    anc
}

/// Compute the 3 history slot indices to commit after a linear batch of `num_tokens`.
pub fn linear_commit_slots(num_tokens: usize, hist_valid: usize) -> [i32; 3] {
    let hv = hist_valid.min(3);
    let mut slots = [-1i32; 3];
    for s in 0..3 {
        if num_tokens > s {
            slots[s] = (num_tokens - 1 - s) as i32;
        } else {
            let old = s - num_tokens;
            if old < hv {
                slots[s] = -(old as i32) - 2;
            } else {
                slots[s] = -1;
            }
        }
    }
    slots
}

pub struct LoopOpsKernels {
    _module: CudaModule,
    block_attn_res_fn: CudaFunction,
    block_attn_res_f16_fn: CudaFunction,
    block_attn_res_rmsnorm_bf16_fn: CudaFunction,
    msg_gate_down_fn: CudaFunction,
    msg_gate_apply_fn: CudaFunction,
    rmsnorm_f32_bf16_fn: CudaFunction,
    rmsnorm_f32_bf16_unweighted_fn: CudaFunction,
    rmsnorm_f16_bf16_unweighted_fn: CudaFunction,
    rmsnorm_f32_bf16_presum_fn: CudaFunction,
    rmsnorm_f16_bf16_presum_fn: CudaFunction,
}

impl LoopOpsKernels {
    pub fn load(ctx: &CudaContext) -> CudaResult<Self> {
        let module = ctx.load_module(cubins::LOOP_OPS_CUBIN)?;
        Ok(Self {
            block_attn_res_fn: module.function("block_attn_res_f32_kernel")?,
            block_attn_res_f16_fn: module.function("block_attn_res_f32_to_f16_kernel")?,
            block_attn_res_rmsnorm_bf16_fn: module.function("block_attn_res_rmsnorm_f32_to_bf16_kernel")?,
            msg_gate_down_fn: module.function("message_gate_down_f32_kernel")?,
            msg_gate_apply_fn: module.function("message_gate_apply_f32_kernel")?,
            rmsnorm_f32_bf16_fn: module.function("rmsnorm_f32_to_bf16_kernel")?,
            rmsnorm_f32_bf16_unweighted_fn: module.function("rmsnorm_f32_to_bf16_unweighted_kernel")?,
            rmsnorm_f16_bf16_unweighted_fn: module.function("rmsnorm_f16_to_bf16_unweighted_kernel")?,
            rmsnorm_f32_bf16_presum_fn: module.function("rmsnorm_f32_to_bf16_presum_kernel")?,
            rmsnorm_f16_bf16_presum_fn: module.function("rmsnorm_f16_to_bf16_presum_kernel")?,
            _module: module,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_block_attn_res_f16(
        &self,
        stream: &CudaStream,
        block_states_ptr: u64,
        partial_state_ptr: u64,
        queries_ptr: u64,
        out_f16_ptr: u64,
        num_tokens: usize,
        hidden_size: usize,
        num_blocks: usize,
        num_queries: usize,
        eps: f32,
    ) -> CudaResult<()> {
        let mut bs = block_states_ptr;
        let mut ps = partial_state_ptr;
        let mut q = queries_ptr;
        let mut o = out_f16_ptr;
        let mut nt = num_tokens as i32;
        let mut h = hidden_size as i32;
        let mut nb = num_blocks as i32;
        let mut nq = num_queries as i32;
        let mut e = eps;
        let mut params: [*mut c_void; 9] = [
            &mut bs as *mut _ as *mut c_void,
            &mut ps as *mut _ as *mut c_void,
            &mut q as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
            &mut nb as *mut _ as *mut c_void,
            &mut nq as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        unsafe {
            self.block_attn_res_f16_fn
                .launch((num_tokens as u32, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_block_attn_res_rmsnorm_bf16(
        &self,
        stream: &CudaStream,
        block_states_ptr: u64,
        partial_state_ptr: u64,
        query_ptr: u64,
        norm_w_ptr: u64,
        out_bf16_ptr: u64,
        num_tokens: usize,
        hidden_size: usize,
        num_blocks: usize,
        eps: f32,
    ) -> CudaResult<()> {
        let mut bs = block_states_ptr;
        let mut ps = partial_state_ptr;
        let mut q = query_ptr;
        let mut nw = norm_w_ptr;
        let mut o = out_bf16_ptr;
        let mut nt = num_tokens as i32;
        let mut h = hidden_size as i32;
        let mut nb = num_blocks as i32;
        let mut e = eps;
        let mut params: [*mut c_void; 9] = [
            &mut bs as *mut _ as *mut c_void,
            &mut ps as *mut _ as *mut c_void,
            &mut q as *mut _ as *mut c_void,
            &mut nw as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
            &mut nb as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        unsafe {
            self.block_attn_res_rmsnorm_bf16_fn
                .launch((num_tokens as u32, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_block_attn_res(
        &self,
        stream: &CudaStream,
        block_states_ptr: u64,
        partial_state_ptr: u64,
        queries_ptr: u64,
        out_ptr: u64,
        num_tokens: usize,
        hidden_size: usize,
        num_blocks: usize,
        num_queries: usize,
        eps: f32,
    ) -> CudaResult<()> {
        let mut bs = block_states_ptr;
        let mut ps = partial_state_ptr;
        let mut q = queries_ptr;
        let mut o = out_ptr;
        let mut nt = num_tokens as i32;
        let mut h = hidden_size as i32;
        let mut nb = num_blocks as i32;
        let mut nq = num_queries as i32;
        let mut e = eps;
        let mut params: [*mut c_void; 9] = [
            &mut bs as *mut _ as *mut c_void,
            &mut ps as *mut _ as *mut c_void,
            &mut q as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
            &mut nb as *mut _ as *mut c_void,
            &mut nq as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        unsafe {
            self.block_attn_res_fn
                .launch((num_tokens as u32, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_message_gate(
        &self,
        stream: &CudaStream,
        h_ptr: u64,
        msg_ptr: u64,
        down_w_ptr: u64,
        forget_w_ptr: u64,
        gain_w_ptr: u64,
        z_scratch_ptr: u64,
        out_ptr: u64,
        num_tokens: usize,
        hidden_size: usize,
        rank: usize,
        eps: f32,
    ) -> CudaResult<()> {
        let mut h = h_ptr;
        let mut m = msg_ptr;
        let mut dw = down_w_ptr;
        let mut z = z_scratch_ptr;
        let mut nt = num_tokens as i32;
        let mut hs = hidden_size as i32;
        let mut rk = rank as i32;
        let mut e = eps;
        let mut params1: [*mut c_void; 8] = [
            &mut h as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut dw as *mut _ as *mut c_void,
            &mut z as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
            &mut rk as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        // Shared memory for normalized BF16 [h_norm || m_norm]
        let smem_bytes = (2 * hidden_size * 2) as u32;
        unsafe {
            self.msg_gate_down_fn.launch(
                (num_tokens as u32, 1, 1),
                (256, 1, 1),
                smem_bytes,
                stream,
                &mut params1,
            )?;
        }

        let mut fw = forget_w_ptr;
        let mut gw = gain_w_ptr;
        let mut o = out_ptr;
        let mut params2: [*mut c_void; 9] = [
            &mut h as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut z as *mut _ as *mut c_void,
            &mut fw as *mut _ as *mut c_void,
            &mut gw as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
            &mut rk as *mut _ as *mut c_void,
        ];
        let grid_x = hidden_size.div_ceil(256) as u32;
        unsafe {
            self.msg_gate_apply_fn.launch(
                (grid_x, num_tokens as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params2,
            )
        }
    }

    pub fn launch_rmsnorm_f32_to_bf16(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        weight_ptr: u64,
        out_ptr: u64,
        num_rows: usize,
        hidden_size: usize,
        eps: f32,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut w = weight_ptr;
        let mut o = out_ptr;
        let mut hs = hidden_size as i32;
        let mut e = eps;
        let mut params: [*mut c_void; 5] = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        unsafe {
            self.rmsnorm_f32_bf16_fn
                .launch((num_rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn launch_rmsnorm_f32_to_bf16_unweighted(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        out_ptr: u64,
        num_rows: usize,
        hidden_size: usize,
        eps: f32,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut o = out_ptr;
        let mut hs = hidden_size as i32;
        let mut e = eps;
        let mut params: [*mut c_void; 4] = [
            &mut x as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        unsafe {
            self.rmsnorm_f32_bf16_unweighted_fn
                .launch((num_rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_rmsnorm_f32_to_bf16_presum(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        row_partial_sq_ptr: u64,
        weight_ptr: u64,
        out_ptr: u64,
        num_rows: usize,
        hidden_size: usize,
        num_tiles_n: usize,
        eps: f32,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut ps = row_partial_sq_ptr;
        let mut w = weight_ptr;
        let mut o = out_ptr;
        let mut hs = hidden_size as i32;
        let mut ntn = num_tiles_n as i32;
        let mut e = eps;
        let mut params: [*mut c_void; 7] = [
            &mut x as *mut _ as *mut c_void,
            &mut ps as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
            &mut ntn as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        unsafe {
            self.rmsnorm_f32_bf16_presum_fn
                .launch((num_rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn launch_rmsnorm_f16_to_bf16_unweighted(
        &self,
        stream: &CudaStream,
        x_f16_ptr: u64,
        out_ptr: u64,
        num_rows: usize,
        hidden_size: usize,
        eps: f32,
    ) -> CudaResult<()> {
        let mut x = x_f16_ptr;
        let mut o = out_ptr;
        let mut hs = hidden_size as i32;
        let mut e = eps;
        let mut params: [*mut c_void; 4] = [
            &mut x as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        unsafe {
            self.rmsnorm_f16_bf16_unweighted_fn
                .launch((num_rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_rmsnorm_f16_to_bf16_presum(
        &self,
        stream: &CudaStream,
        x_f16_ptr: u64,
        row_partial_sq_ptr: u64,
        weight_ptr: u64,
        out_ptr: u64,
        num_rows: usize,
        hidden_size: usize,
        num_tiles_n: usize,
        eps: f32,
    ) -> CudaResult<()> {
        let mut x = x_f16_ptr;
        let mut ps = row_partial_sq_ptr;
        let mut w = weight_ptr;
        let mut o = out_ptr;
        let mut hs = hidden_size as i32;
        let mut ntn = num_tiles_n as i32;
        let mut e = eps;
        let mut params: [*mut c_void; 7] = [
            &mut x as *mut _ as *mut c_void,
            &mut ps as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
            &mut ntn as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        unsafe {
            self.rmsnorm_f16_bf16_presum_fn
                .launch((num_rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }
}

// ---------- CPU FP64 Reference Implementations for Unit Verification ----------

pub fn sconv4_static_cpu_ref(
    x: &[u16],
    hist: &[u16],
    weight: &[u16],
    ancestors: &[i32],
    num_tokens: usize,
    channels: usize,
) -> Vec<u16> {
    let mut out = vec![0u16; num_tokens * channels];
    let inv_s5 = 1.0f64 / 5.0f64.sqrt();
    let get = |idx: i32, c: usize| -> f64 {
        if idx >= 0 {
            bf16::from_bits(x[idx as usize * channels + c]).to_f32() as f64
        } else if idx <= -2 {
            let slot = (-(idx + 2)) as usize;
            bf16::from_bits(hist[slot * channels + c]).to_f32() as f64
        } else {
            0.0
        }
    };
    for u in 0..num_tokens {
        let a1 = ancestors[u * 3];
        let a2 = ancestors[u * 3 + 1];
        let a3 = ancestors[u * 3 + 2];
        for c in 0..channels {
            let x0 = bf16::from_bits(x[u * channels + c]).to_f32() as f64;
            let x1 = get(a1, c);
            let x2 = get(a2, c);
            let x3 = get(a3, c);
            let w3 = bf16::from_bits(weight[c * 4]).to_f32() as f64;
            let w2 = bf16::from_bits(weight[c * 4 + 1]).to_f32() as f64;
            let w1 = bf16::from_bits(weight[c * 4 + 2]).to_f32() as f64;
            let w0 = bf16::from_bits(weight[c * 4 + 3]).to_f32() as f64;
            let val = (w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + x0) * inv_s5;
            out[u * channels + c] = bf16::from_f32(val as f32).to_bits();
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn sconv4_dynamic_cpu_ref(
    x: &[u16],
    hist: &[u16],
    static_w: &[u16],
    dyn_w: &[f32],
    ancestors: &[i32],
    num_tokens: usize,
    channels: usize,
    num_heads: usize,
    head_dim: usize,
) -> Vec<u16> {
    let mut out = vec![0u16; num_tokens * channels];
    let get = |idx: i32, c: usize| -> f64 {
        if idx >= 0 {
            bf16::from_bits(x[idx as usize * channels + c]).to_f32() as f64
        } else if idx <= -2 {
            let slot = (-(idx + 2)) as usize;
            bf16::from_bits(hist[slot * channels + c]).to_f32() as f64
        } else {
            0.0
        }
    };
    for u in 0..num_tokens {
        let lags = [u as i32, ancestors[u * 3], ancestors[u * 3 + 1], ancestors[u * 3 + 2]];
        for c in 0..channels {
            let h = c / head_dim;
            let x0 = bf16::from_bits(x[u * channels + c]).to_f32() as f64;
            let mut acc = x0;
            for lag in 0..4 {
                let sw = bf16::from_bits(static_w[lag * channels + c]).to_f32() as f64;
                let dw = dyn_w[(u * num_heads + h) * 4 + lag] as f64;
                acc += (sw + dw) * get(lags[lag], c);
            }
            out[u * channels + c] = bf16::from_f32((acc / 3.0) as f32).to_bits();
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn block_attn_res_cpu_ref(
    block_states: &[f32],
    partial_state: &[f32],
    queries: &[f32],
    num_tokens: usize,
    hidden_size: usize,
    num_blocks: usize,
    num_queries: usize,
    eps: f64,
) -> Vec<f32> {
    let n_states = num_blocks + 1;
    let tok_stride = num_tokens * hidden_size;
    let mut out = vec![0.0f32; num_queries * tok_stride];
    let scale = 1.0f64 / (hidden_size as f64).sqrt();

    for t in 0..num_tokens {
        let mut s_norm = vec![vec![0.0f64; hidden_size]; n_states];
        for j in 0..n_states {
            let src = if j < num_blocks {
                &block_states[j * tok_stride + t * hidden_size..j * tok_stride + (t + 1) * hidden_size]
            } else {
                &partial_state[t * hidden_size..(t + 1) * hidden_size]
            };
            let sq: f64 = src.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let irms = 1.0 / (sq / hidden_size as f64 + eps).sqrt();
            for c in 0..hidden_size {
                s_norm[j][c] = src[c] as f64 * irms;
            }
        }

        for m in 0..num_queries {
            let qm = &queries[m * hidden_size..(m + 1) * hidden_size];
            let mut logits = vec![0.0f64; n_states];
            let mut max_v = f64::NEG_INFINITY;
            for j in 0..n_states {
                let dot: f64 = (0..hidden_size).map(|c| qm[c] as f64 * s_norm[j][c]).sum();
                logits[j] = dot * scale;
                if logits[j] > max_v {
                    max_v = logits[j];
                }
            }
            let exps: Vec<f64> = logits.iter().map(|&l| (l - max_v).exp()).collect();
            let sum_e: f64 = exps.iter().sum();
            for c in 0..hidden_size {
                let mut acc = 0.0f64;
                for j in 0..n_states {
                    acc += (exps[j] / sum_e) * s_norm[j][c];
                }
                out[m * tok_stride + t * hidden_size + c] = acc as f32;
            }
        }
    }
    out
}

pub fn message_gate_cpu_ref(
    h: &[f32],
    msg: &[f32],
    down_w: &[u16],
    forget_w: &[u16],
    gain_w: &[u16],
    num_tokens: usize,
    hidden_size: usize,
    rank: usize,
    eps: f64,
) -> Vec<f32> {
    let mut out = vec![0.0f32; num_tokens * hidden_size];
    for t in 0..num_tokens {
        let ht = &h[t * hidden_size..(t + 1) * hidden_size];
        let mt = &msg[t * hidden_size..(t + 1) * hidden_size];
        let h_irms = 1.0 / (ht.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / hidden_size as f64 + eps).sqrt();
        let m_irms = 1.0 / (mt.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / hidden_size as f64 + eps).sqrt();
        let mut concat = Vec::with_capacity(2 * hidden_size);
        for &v in ht {
            concat.push(bf16::from_f32((v as f64 * h_irms) as f32).to_f32() as f64);
        }
        for &v in mt {
            concat.push(bf16::from_f32((v as f64 * m_irms) as f32).to_f32() as f64);
        }
        let mut z = vec![0.0f64; rank];
        for r in 0..rank {
            let row = &down_w[r * 2 * hidden_size..(r + 1) * 2 * hidden_size];
            z[r] = concat
                .iter()
                .zip(row.iter())
                .map(|(&x, &w)| x * bf16::from_bits(w).to_f32() as f64)
                .sum();
        }
        for c in 0..hidden_size {
            let df: f64 = (0..rank)
                .map(|r| z[r] * bf16::from_bits(forget_w[c * rank + r]).to_f32() as f64)
                .sum();
            let dg: f64 = (0..rank)
                .map(|r| z[r] * bf16::from_bits(gain_w[c * rank + r]).to_f32() as f64)
                .sum();
            let f = df.tanh();
            let g = dg.tanh();
            out[t * hidden_size + c] = ((1.0 - f) * ht[c] as f64 + g * mt[c] as f64) as f32;
        }
    }
    out
}

#[allow(dead_code)]
fn _keep_device_buf_import(_: &DeviceBuffer<u16>) {}
