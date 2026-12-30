//! The experts a batched launch chose, for a caller that wants them.
//!
//! Every launch that routes many rows on the device goes through one
//! encoder, `crate::gpu::encode_moe_prefill_ffn`, which writes a layer's
//! choices to a scratch buffer the next layer overwrites. A layer whose
//! [`crate::gpu::PrefillMoeMetal::report`] names a slot of a [`RoutedLog`]
//! writes them to a buffer of its own instead, which the host reads after
//! the wait the launch does anyway: no dispatch, command buffer, wait or
//! barrier is added (as `crate::moe_ids`, for the decode stack, whose
//! layers route one row each). Without a slot nothing changes.
//!
//! A log is for one launch. Its buffers come from the pool and go back when
//! it is read or dropped, both after that launch's wait; a launch nobody
//! waits for yet ([`crate::attn::launch_greedy_step`]) takes them along.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLDevice};
use std::sync::Mutex;

use crate::gpu::MetalError;
use crate::scratch_pool::Scratch;

/// One layer's choices: the caller's tag, and the experts of each row, row
/// after row.
pub type Routed = (usize, Vec<usize>);

/// One layer's buffer of ids.
pub(crate) struct Pending {
    tag: usize,
    n_ids: usize,
    ids: Scratch,
}

// SAFETY: a shared-storage buffer this value alone owns; Metal lets any
// thread bind it, read its contents and release it.
unsafe impl Send for Pending {}

impl Pending {
    /// The ids, once the launch that writes them has been waited for.
    pub(crate) fn read(&self) -> Routed {
        let ids = crate::host_copy::read::<u32>(self.ids.buf(0), self.n_ids);
        (self.tag, ids.into_iter().map(|e| e as usize).collect())
    }
}

/// See the module docs.
#[derive(Default)]
pub struct RoutedLog {
    layers: Mutex<Vec<Pending>>,
}

/// Where one layer of a launch writes its choices.
#[derive(Clone, Copy)]
pub struct RoutedSlot<'a> {
    log: &'a RoutedLog,
    tag: usize,
}

impl RoutedLog {
    pub fn new() -> Self {
        Self::default()
    }

    /// The slot of the layer the caller calls `tag`.
    pub fn slot(&self, tag: usize) -> RoutedSlot<'_> {
        RoutedSlot { log: self, tag }
    }

    /// What the launch chose, a layer at a time, and the log empty. Call
    /// after a launch that returned `Ok`: one that failed left ids that
    /// mean nothing.
    pub fn read(&self) -> Vec<Routed> {
        self.take().iter().map(Pending::read).collect()
    }

    fn take(&self) -> Vec<Pending> {
        std::mem::take(&mut self.layers.lock().unwrap_or_else(|p| p.into_inner()))
    }
}

impl RoutedSlot<'_> {
    /// A buffer for `n_ids` ids, kept by the log.
    pub(crate) fn buffer(
        &self,
        device: &Retained<ProtocolObject<dyn MTLDevice>>,
        n_ids: usize,
    ) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, MetalError> {
        // The pool counts in floats, as wide as an id.
        let ids = Scratch::take(device, &[n_ids]).ok_or(MetalError::BufferAllocFailed)?;
        let buf = ids.retained(0);
        let mut layers = self.log.layers.lock().unwrap_or_else(|p| p.into_inner());
        layers.push(Pending {
            tag: self.tag,
            n_ids,
            ids,
        });
        Ok(buf)
    }

    /// Everything the slot's log holds, for a launch that outlives it.
    pub(crate) fn take_log(&self) -> Vec<Pending> {
        self.log.take()
    }
}
