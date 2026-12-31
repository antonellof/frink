//! What an indexer scored and kept, for a test to read.
//!
//! The layers of a batch share one buffer for their scores and one for the
//! positions they keep, so neither is there when the batch is done. Inside
//! [`traced`] every choice is copied out by the kernels' own command buffer.
//! It is off elsewhere: no flag and no variable reaches it.

use std::sync::{Mutex, MutexGuard, PoisonError};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLBuffer;

use crate::bind::{At, Dev, Enc};
use crate::block_index::encode_take;
use crate::gpu::MetalError;
use crate::host_copy::{read, upload};

type Copied = Retained<ProtocolObject<dyn MTLBuffer>>;

struct Held {
    scores: Copied,
    ids: Copied,
    shape: Shape,
}

/// Of one layer's choice for one batch.
#[derive(Clone, Copy)]
pub(crate) struct Shape {
    /// Floats a row of the scores has room for.
    pub stride: usize,
    pub n: usize,
    pub start: usize,
    /// Positions a block holds.
    pub block: usize,
    pub kept: usize,
}

// SAFETY: shared-storage buffers, which any thread may use, only ever inside
// `HELD`'s mutex or owned by the one call of `traced` that took them out.
unsafe impl Send for Held {}

/// Of the process: an engine encodes on a worker of its pool, not on the
/// thread that asked.
static HELD: Mutex<Option<Vec<Held>>> = Mutex::new(None);

fn held() -> MutexGuard<'static, Option<Vec<Held>>> {
    HELD.lock().unwrap_or_else(PoisonError::into_inner)
}

/// One token's choice in one layer.
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq)]
pub struct Choice {
    pub position: usize,
    /// Of every block finished at the token.
    pub scores: Vec<f32>,
    /// Ascending. Empty where the token keeps every block.
    pub kept: Vec<u32>,
}

/// `run`'s answer, and the choices of the batches it ran: an entry a batch
/// and layer with an indexer, in the order they ran. Nothing else of the
/// process may run a batch meanwhile, or its choices are among them.
#[doc(hidden)]
pub fn traced<T>(run: impl FnOnce() -> T) -> (T, Vec<Vec<Choice>>) {
    *held() = Some(Vec::new());
    let answer = run();
    let made = held().take().unwrap_or_default();
    (answer, made.iter().map(Held::choices).collect())
}

impl Held {
    fn choices(&self) -> Vec<Choice> {
        let s = self.shape;
        let scores: Vec<f32> = read(&self.scores, s.n * s.stride);
        let ids: Vec<u32> = read(&self.ids, s.n * s.kept);
        let of = |t: usize| {
            let finished = (s.start + t + 1) / s.block;
            let kept = if finished > s.kept { s.kept } else { 0 };
            Choice {
                position: s.start + t,
                scores: scores[t * s.stride..][..finished].to_vec(),
                kept: ids[t * s.kept..][..kept].to_vec(),
            }
        };
        (0..s.n).map(of).collect()
    }
}

/// Copies a choice out, inside [`traced`].
pub(crate) fn note(
    enc: &Enc,
    dev: &Dev,
    [scores, ids]: [At<'_>; 2],
    shape: Shape,
) -> Result<(), MetalError> {
    let mut held = held();
    let Some(held) = held.as_mut() else {
        return Ok(());
    };
    let copy = |from: At<'_>, len: usize| {
        let to = upload(dev, &vec![0u32; len])?;
        encode_take(enc, dev, from, At::of(&to), len)?;
        Ok::<_, MetalError>(to)
    };
    held.push(Held {
        scores: copy(scores, shape.n * shape.stride)?,
        ids: copy(ids, shape.n * shape.kept)?,
        shape,
    });
    Ok(())
}
