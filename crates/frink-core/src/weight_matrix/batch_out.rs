//! The `[batch][rows]` output of a batched matmul, shared across the
//! tasks that fill it.

use std::marker::PhantomData;

/// Parallelism is over weight rows, but a row's slots (`b * rows + r` for
/// every position `b`) interleave with every other row's, so they cannot
/// be handed out as `&mut` chunks. Each task writes only the slots it
/// owns, straight into the final layout.
///
/// The index is checked here, in release too, so all a caller has to
/// promise is that no two tasks write one slot.
#[derive(Clone, Copy)]
pub(super) struct BatchOut<'a> {
    ptr: *mut f32,
    len: usize,
    _out: PhantomData<&'a mut [f32]>,
}

// SAFETY: `f32` is `Send`, the borrow in `_out` keeps the slice alive and
// unaliased, and `set`'s contract keeps two tasks off one slot.
unsafe impl Send for BatchOut<'_> {}
// SAFETY: as `Send`; there is no way to read through a `BatchOut`.
unsafe impl Sync for BatchOut<'_> {}

impl<'a> BatchOut<'a> {
    pub(super) fn new(out: &'a mut [f32]) -> Self {
        BatchOut {
            ptr: out.as_mut_ptr(),
            len: out.len(),
            _out: PhantomData,
        }
    }

    /// # Safety
    /// No other thread may write `idx` while this borrow lasts.
    #[inline]
    pub(super) unsafe fn set(self, idx: usize, v: f32) {
        assert!(idx < self.len, "slot {idx} of {}", self.len);
        // SAFETY: in bounds by the check above, and this thread's alone by
        // the caller's contract.
        unsafe { *self.ptr.add(idx) = v };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "slot 4 of 4")]
    fn a_slot_past_the_output_is_refused() {
        let mut out = [0f32; 4];
        // SAFETY: one thread.
        unsafe { BatchOut::new(&mut out).set(4, 1.0) };
    }
}
