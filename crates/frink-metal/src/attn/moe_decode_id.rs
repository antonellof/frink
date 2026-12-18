//! Phase 2 of the host-routed MoE decode through the packed id kernels.
//!
//! [`super::launch_moe_decode_pre`] leaves the FFN input in the decode
//! scratch's `x2` and the residual in `h`, and hands the router logits to
//! the host. The host routes, and this runs the routed experts the way
//! the fused decode layer does, with `mul_mv_id` over packed planes,
//! from ids the host supplies instead of the GPU top-k's.
//!
//! What it is for: a streamed layer (`frink_core::expert_store`). Its
//! experts can only be pinned once the host knows which ones were
//! routed, so the GPU top-k of the fused layer cannot serve it; its
//! planes are the store's slot slab, and its ids are the slots the
//! pinned experts sit in. The kernels are the fused layer's own.

use super::*;

/// `h += sum_k weights[k] * expert_{ids[k]}(x2)` over `packed`, on the
/// MoE decode scratch [`super::launch_moe_decode_pre`] filled. `ids`
/// index `packed`'s planes; whatever they read must stay unwritten until
/// this returns (it waits for the command buffer).
pub fn launch_moe_decode_experts_id(
    packed: &MoePackedQ4<'_>,
    ids: &[u32],
    weights: &[f32],
) -> Result<(), MetalError> {
    let top_k = ids.len();
    if top_k == 0 {
        return Ok(());
    }
    if weights.len() != top_k
        || ids.iter().any(|&i| i as usize >= packed.n_experts)
        || !crate::gpu::moe_packed_mul_mv_id_supported(
            packed.gate_kind,
            packed.up_kind,
            packed.down_kind,
        )
    {
        return Err(MetalError::CommandFailed);
    }
    let shared = shared_metal()?;
    let device = &shared.device;
    let queue = &shared.queue;
    MOE_SCRATCH.with(|cell| {
        let mut slot = cell.borrow_mut();
        let scratch = slot.as_mut().ok_or(MetalError::CommandFailed)?;
        if scratch.hidden_dim != packed.hidden_rows {
            return Err(MetalError::CommandFailed);
        }
        moe_scratch_ensure_caps(
            device,
            scratch,
            scratch.q_rows,
            scratch.k_rows,
            packed.ffn_rows,
            top_k,
            scratch.n_router,
        )?;
        scratch.ids.ensure(device, top_k, 1)?;
        let ids_at = scratch.ids.binding(0).offset;
        // SAFETY: both are Shared buffers this thread's scratch owns, sized
        // by the two `ensure` calls above for at least `top_k` entries past
        // `ids_at` and 0; no command buffer is reading them (the previous
        // one on this thread was waited for), so the host writes race
        // nothing.
        unsafe {
            std::ptr::copy_nonoverlapping(
                ids.as_ptr(),
                (scratch.ids.buffer().contents().as_ptr() as *mut u8).add(ids_at) as *mut u32,
                top_k,
            );
            std::ptr::copy_nonoverlapping(
                weights.as_ptr(),
                scratch.route.contents().as_ptr() as *mut f32,
                top_k,
            );
        }
        let cmd_buf = queue.commandBuffer().ok_or(MetalError::CommandFailed)?;
        let mut encoder = cmd_buf
            .computeCommandEncoder()
            .ok_or(MetalError::CommandFailed)?;
        let mut spans = crate::kernel_timing::SpanClock::begin(device, 0);
        let encoded = encode_q4_0_moe_id(
            &mut encoder,
            &mut spans,
            &cmd_buf,
            device,
            &scratch.x2,
            packed,
            scratch.ids.binding(0),
            &scratch.route,
            &scratch.gate,
            &scratch.up,
            &scratch.act,
            &scratch.expert_out,
            &scratch.h,
            top_k as u32,
            1,
            true,
            false,
            None,
        );
        // Ended before `?`: an encoder released without `endEncoding`
        // poisons the queue for every later command buffer.
        encoder.endEncoding();
        encoded?;
        cmd_buf.commit();
        crate::dispatch::wait_counted(&cmd_buf);
        Ok(())
    })
}
