//! The device half of one MoE decode step, owned by that step.
//!
//! A host-routed MoE layer is two launches with host work between them:
//! [`super::launch_moe_decode_pre`] leaves the residual in `h` and the
//! FFN input in `x2`, the host routes, and an experts launch reads both.
//! The buffers used to sit in a thread-local, on the reasoning that a
//! step runs on one thread. It does, but it is not ALONE there: a step
//! is a rayon job (`frink_core::par::on_workers`), and a worker that
//! waits inside one step's parallel region may run another decode's
//! whole step on top of it. Gate-ahead opens such a region between the
//! two launches (the next layer's router, on the host), so the stolen
//! step reseeded `h` and the first one resumed on another sequence's
//! residual (#875).
//!
//! So the buffers are a VALUE the step holds and passes to each launch.
//! No other step can name them, whichever thread runs it and whatever it
//! waits on, and a launch cannot be written that forgets to say whose
//! residual it reads.

use std::sync::Mutex;

use super::*;

/// Retained Metal buffers for MoE decode so residual stays on GPU across
/// layers. With packed-id MoE, host never sees activations mid-layer.
pub(super) struct MoeDecodeScratch {
    pub(super) h: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) x_attn: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) x2: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) q: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) k: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) v: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) attn: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) o: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) router: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// One routed-expert id slot per stack layer, so every layer's
    /// selection survives the single-command-buffer fold instead of being
    /// overwritten by the next layer (see [`crate::moe_ids`]).
    pub(super) ids: MoeIdsLog,
    pub(super) route: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// Pre-SiLU gate projection (unfused MoE matvec_id).
    pub(super) gate: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// Pre-SiLU up projection (unfused MoE matvec_id).
    pub(super) up: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) act: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) expert_out: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) moe_out: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) logits: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
    pub(super) argmax_idx: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) hidden_dim: usize,
    pub(super) q_rows: usize,
    pub(super) k_rows: usize,
    pub(super) ffn_rows: usize,
    pub(super) top_k_cap: usize,
    pub(super) n_router: usize,
    pub(super) logits_cap: usize,
}

// SAFETY: shared-mode MTLBuffers, which Metal allows any thread to use.
// Exactly one owner can reach them at a time: the `MoeDecodeStep` that
// holds the scratch by value, or the pool's mutex between steps. A step
// whose launch failed or unwound never returns its scratch to the pool
// (`MoeDecodeStep::settled`), so no buffer changes owner while a command
// buffer may still be using it.
unsafe impl Send for MoeDecodeScratch {}

impl MoeDecodeScratch {
    fn new(
        device: &Retained<ProtocolObject<dyn MTLDevice>>,
        hidden_dim: usize,
    ) -> Result<Self, MetalError> {
        // Caps match OLMoE-class decode (top-k≤8, ffn≤8×hidden, ≤256 experts).
        // Grown on demand in phase-1/2 if a layer exceeds them.
        let q_rows = hidden_dim * 2;
        let k_rows = hidden_dim;
        let ffn_rows = hidden_dim * 8;
        let top_k_cap = 8;
        let n_router = 256;
        Ok(MoeDecodeScratch {
            h: alloc_f32_buffer(device, hidden_dim)?,
            x_attn: alloc_f32_buffer(device, hidden_dim)?,
            x2: alloc_f32_buffer(device, hidden_dim)?,
            q: alloc_f32_buffer(device, q_rows)?,
            k: alloc_f32_buffer(device, k_rows)?,
            v: alloc_f32_buffer(device, k_rows)?,
            attn: alloc_f32_buffer(device, q_rows)?,
            o: alloc_f32_buffer(device, hidden_dim)?,
            router: alloc_f32_buffer(device, n_router)?,
            ids: MoeIdsLog::new(device, top_k_cap, 1)?,
            route: alloc_f32_buffer(device, top_k_cap)?,
            gate: alloc_f32_buffer(device, top_k_cap * ffn_rows)?,
            up: alloc_f32_buffer(device, top_k_cap * ffn_rows)?,
            act: alloc_f32_buffer(device, top_k_cap * ffn_rows)?,
            expert_out: alloc_f32_buffer(device, top_k_cap * hidden_dim)?,
            moe_out: alloc_f32_buffer(device, hidden_dim)?,
            logits: None,
            argmax_idx: alloc_u32_buffer(device, 1)?,
            hidden_dim,
            q_rows,
            k_rows,
            ffn_rows,
            top_k_cap,
            n_router,
            logits_cap: 0,
        })
    }
}

/// Scratch no step holds, so that a token allocates nothing once as many
/// have been made as decodes ever run at once. Which one a step is given
/// does not matter: every step seeds `h` before it launches.
static IDLE: Mutex<Vec<MoeDecodeScratch>> = Mutex::new(Vec::new());

/// How many idle scratches are kept. A process that decoded more
/// sequences than this at once frees the rest, and a model that was
/// swapped out leaves at most this many behind.
const IDLE_KEPT: usize = 4;

fn idle() -> std::sync::MutexGuard<'static, Vec<MoeDecodeScratch>> {
    // The critical sections below are a push and a swap_remove: a
    // poisoned pool still holds whole scratches.
    IDLE.lock().unwrap_or_else(|p| p.into_inner())
}

/// One decode step's residual on the device, with the buffers its
/// launches share. Dropping it hands the buffers to a later step.
pub struct MoeDecodeStep {
    /// `Some` until drop.
    scratch: Option<MoeDecodeScratch>,
    /// Whether every launch so far returned `Ok`, which means it waited
    /// for its command buffers. False from a launch's start to its
    /// success, so an error or an unwind leaves it false for good.
    settled: bool,
}

impl MoeDecodeStep {
    /// The buffers with no residual in them yet: for the stack that
    /// gathers the embedding row into `h` itself.
    pub fn unseeded(hidden_dim: usize) -> Result<Self, MetalError> {
        let reused = {
            let mut idle = idle();
            idle.iter()
                .position(|s| s.hidden_dim == hidden_dim)
                .map(|i| idle.swap_remove(i))
        };
        let scratch = match reused {
            Some(s) => s,
            None => MoeDecodeScratch::new(&shared_metal()?.device, hidden_dim)?,
        };
        Ok(Self {
            scratch: Some(scratch),
            settled: true,
        })
    }

    /// A step whose residual `h` is the host's `hidden`.
    pub fn seeded(hidden: &[f32]) -> Result<Self, MetalError> {
        let mut step = Self::unseeded(hidden.len())?;
        step.seed(hidden);
        Ok(step)
    }

    /// Overwrites the residual `h` with the host's `hidden`.
    fn seed(&mut self, hidden: &[f32]) {
        let s = self.scratch.as_mut().expect("held until drop");
        assert_eq!(hidden.len(), s.hidden_dim);
        // SAFETY: `h` is a Shared buffer of `hidden_dim` f32s (asserted
        // above) that this step owns, and no command buffer is using it:
        // every launch waits before it returns, and a scratch one did
        // not wait for is never reused (`Self::settled`).
        unsafe {
            std::ptr::copy_nonoverlapping(
                hidden.as_ptr(),
                s.h.contents().as_ptr() as *mut f32,
                s.hidden_dim,
            );
        }
    }

    /// The residual, downloaded.
    pub fn hidden(&self) -> Vec<f32> {
        let s = self.scratch.as_ref().expect("held until drop");
        // SAFETY: `h` holds `hidden_dim` f32s and only this step's
        // launches write it, each waited for before it returned.
        unsafe {
            std::slice::from_raw_parts(s.h.contents().as_ptr() as *const f32, s.hidden_dim).to_vec()
        }
    }

    /// Runs one launch on this step's buffers. The one way a launch
    /// reaches them, so none can skip the bookkeeping that keeps a
    /// buffer still in use from being handed to another step.
    pub(super) fn launch<T>(
        &mut self,
        hidden_dim: usize,
        run: impl FnOnce(&mut MoeDecodeScratch) -> Result<T, MetalError>,
    ) -> Result<T, MetalError> {
        let was_settled = std::mem::replace(&mut self.settled, false);
        let scratch = self.scratch.as_mut().expect("held until drop");
        if scratch.hidden_dim != hidden_dim {
            return Err(MetalError::CommandFailed);
        }
        let out = run(scratch)?;
        self.settled = was_settled;
        Ok(out)
    }
}

impl Drop for MoeDecodeStep {
    fn drop(&mut self) {
        if !self.settled {
            return;
        }
        if let Some(s) = self.scratch.take() {
            let mut idle = idle();
            if idle.len() >= IDLE_KEPT {
                // The oldest: after a model swap, the old width's.
                idle.remove(0);
            }
            idle.push(s);
        }
    }
}

pub(super) fn moe_scratch_ensure_caps(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    scratch: &mut MoeDecodeScratch,
    q_rows: usize,
    k_rows: usize,
    ffn_rows: usize,
    top_k: usize,
    n_router: usize,
) -> Result<(), MetalError> {
    if q_rows > scratch.q_rows {
        scratch.q = alloc_f32_buffer(device, q_rows)?;
        scratch.attn = alloc_f32_buffer(device, q_rows)?;
        scratch.q_rows = q_rows;
    }
    if k_rows > scratch.k_rows {
        scratch.k = alloc_f32_buffer(device, k_rows)?;
        scratch.v = alloc_f32_buffer(device, k_rows)?;
        scratch.k_rows = k_rows;
    }
    if n_router > scratch.n_router {
        scratch.router = alloc_f32_buffer(device, n_router)?;
        scratch.n_router = n_router;
    }
    if ffn_rows > scratch.ffn_rows || top_k > scratch.top_k_cap {
        let fk = ffn_rows.max(scratch.ffn_rows);
        let tk = top_k.max(scratch.top_k_cap);
        scratch.gate = alloc_f32_buffer(device, tk * fk)?;
        scratch.up = alloc_f32_buffer(device, tk * fk)?;
        scratch.act = alloc_f32_buffer(device, tk * fk)?;
        scratch.expert_out = alloc_f32_buffer(device, tk * scratch.hidden_dim)?;
        scratch.route = alloc_f32_buffer(device, tk)?;
        scratch.ffn_rows = fk;
        scratch.top_k_cap = tk;
    }
    Ok(())
}

pub(super) fn moe_scratch_ensure_logits(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    scratch: &mut MoeDecodeScratch,
    vocab: usize,
) -> Result<(), MetalError> {
    if vocab > scratch.logits_cap {
        scratch.logits = Some(alloc_f32_buffer(device, vocab)?);
        scratch.logits_cap = vocab;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two steps alive at once on ONE thread, which is what a worker
    /// that steals a decode step mid-layer makes, each keep their own
    /// residual. In the thread-local the second seed replaced the
    /// first's (#875).
    #[test]
    #[ignore = "needs a real Metal GPU"]
    fn a_step_started_inside_another_on_the_same_thread_leaves_its_residual_alone() {
        let a: Vec<f32> = (0..64).map(|i| i as f32).collect();
        let b: Vec<f32> = a.iter().map(|x| -x - 1.0).collect();
        let outer = MoeDecodeStep::seeded(&a).expect("metal");
        let inner = MoeDecodeStep::seeded(&b).expect("metal");
        assert_eq!(inner.hidden(), b);
        drop(inner);
        let reused = MoeDecodeStep::seeded(&b).expect("metal");
        assert_eq!(reused.hidden(), b);
        assert_eq!(outer.hidden(), a);
    }

    /// A step whose launch failed may have a command buffer in flight on
    /// its buffers, so they are not handed to the next step.
    #[test]
    #[ignore = "needs a real Metal GPU"]
    fn a_failed_launch_keeps_its_buffers_out_of_the_pool() {
        // A width no other test uses, so the pool entry is this test's.
        const N: usize = 72;
        let ptr = |s: &MoeDecodeStep| s.scratch.as_ref().unwrap().h.contents().as_ptr() as usize;
        let pooled = |at: usize| {
            idle()
                .iter()
                .any(|s| s.h.contents().as_ptr() as usize == at)
        };
        let mut failed = MoeDecodeStep::seeded(&[0.0; N]).expect("metal");
        let at = ptr(&failed);
        let _: Result<(), _> = failed.launch(N, |_| Err(MetalError::CommandFailed));
        failed
            .launch(N, |_| Ok(()))
            .expect("a later launch may still succeed");
        drop(failed);
        assert!(!pooled(at), "a failed step's buffers were handed on");
    }
}
