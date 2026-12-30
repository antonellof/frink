//! Copies between host slices and Shared buffers.
//!
//! Every launch uploads its inputs and reads its result back. This is
//! the one place that does it through raw pointers, and it checks the
//! buffer's length in release too: a `seq_len` or a row count that came
//! from a caller is all that says how much to read.
//!
//! # Binding arguments
//!
//! An `encode_*` function binds its kernel's arguments in one `unsafe`
//! block whose comment points here. The block may assume, and has to
//! keep true, that
//!
//! * `setBytes` is given a local and that local's own size; Metal copies
//!   the bytes before it returns;
//! * the indices are the ones the kernel's source declares;
//! * the encoder retains the buffers until the command buffer completes.
//!
//! What a kernel then reads of a buffer follows the counts it was given.
//! Those are the caller's: a `launch_*` checks its slices' lengths
//! against them before it encodes.

use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLDevice, MTLResource, MTLResourceOptions, MTLStorageMode};

use crate::gpu::MetalError;

/// A number a kernel and the host lay out alike.
///
/// # Safety
///
/// The type has no padding and every bit pattern is a value of it.
pub(crate) unsafe trait Plain: Copy {}

// SAFETY: plain machine numbers.
unsafe impl Plain for u8 {}
// SAFETY: as above.
unsafe impl Plain for u16 {}
// SAFETY: as above.
unsafe impl Plain for u32 {}
// SAFETY: as above.
unsafe impl Plain for i32 {}
// SAFETY: as above.
unsafe impl Plain for f32 {}
// SAFETY: a transparent `u16`.
unsafe impl Plain for half::f16 {}

/// `data` as the bytes it is made of.
pub(crate) fn bytes_of<T: Plain>(data: &[T]) -> &[u8] {
    // SAFETY: the same live memory, without padding (`Plain`), and a `u8`
    // has no alignment to break.
    unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), std::mem::size_of_val(data)) }
}

/// A new Shared buffer that holds a copy of `data`.
pub(crate) fn upload<T: Plain>(
    device: &ProtocolObject<dyn MTLDevice>,
    data: &[T],
) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, MetalError> {
    // SAFETY: Metal copies these bytes out of the live slice before it
    // returns, and does not write through the pointer.
    unsafe {
        device.newBufferWithBytes_length_options(
            NonNull::from(data).cast(),
            std::mem::size_of_val(data),
            MTLResourceOptions::StorageModeShared,
        )
    }
    .ok_or(MetalError::BufferAllocFailed)
}

/// Panics unless the host can reach `bytes` bytes at `at` in `buf`.
fn assert_holds(buf: &ProtocolObject<dyn MTLBuffer>, at: usize, bytes: usize) {
    let len = buf.length();
    assert!(
        at <= len && bytes <= len - at,
        "{bytes} bytes at {at} of a buffer of {len}"
    );
    debug_assert!(buf.storageMode() == MTLStorageMode::Shared);
}

/// Copies `data` to the start of `buf`, which no kernel may be using.
pub(crate) fn write<T: Plain>(buf: &ProtocolObject<dyn MTLBuffer>, data: &[T]) {
    write_at(buf, 0, data);
}

/// [`write`] from byte `at`.
pub(crate) fn write_at<T: Plain>(buf: &ProtocolObject<dyn MTLBuffer>, at: usize, data: &[T]) {
    let bytes = bytes_of(data);
    assert_holds(buf, at, bytes.len());
    // SAFETY: the buffer holds that many bytes at `at` (checked above), and
    // it is Metal's own memory, so it does not overlap `data`.
    unsafe {
        let to = buf.contents().as_ptr().cast::<u8>().add(at);
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), to, bytes.len());
    }
}

/// `n` elements of `buf` from byte `at`, copied out. Call it after the
/// command buffer that wrote them completed.
pub(crate) fn read_at<T: Plain>(
    buf: &ProtocolObject<dyn MTLBuffer>,
    at: usize,
    n: usize,
) -> Vec<T> {
    let bytes = n
        .checked_mul(std::mem::size_of::<T>())
        .expect("a size in bytes");
    assert_holds(buf, at, bytes);
    let mut out = Vec::<T>::with_capacity(n);
    // SAFETY: the buffer holds `bytes` bytes at `at` (checked above) and
    // `out` has room for them; any bytes are a `T` (`Plain`). Copied as
    // bytes, so `at` need not be aligned.
    unsafe {
        std::ptr::copy_nonoverlapping(
            buf.contents().as_ptr().cast::<u8>().add(at),
            out.as_mut_ptr().cast::<u8>(),
            bytes,
        );
        out.set_len(n);
    }
    out
}

/// The first `n` elements of `buf`: [`read_at`] byte 0.
pub(crate) fn read<T: Plain>(buf: &ProtocolObject<dyn MTLBuffer>, n: usize) -> Vec<T> {
    read_at(buf, 0, n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{catch_unwind, AssertUnwindSafe};

    fn refused(f: impl FnOnce()) -> bool {
        catch_unwind(AssertUnwindSafe(f)).is_err()
    }

    #[test]
    #[ignore = "needs a Metal device"]
    fn a_copy_stays_inside_the_buffer() {
        let shared = crate::gpu::shared_metal().expect("Metal device");
        let buf = upload(&shared.device, &[1.0f32, 2.0, 3.0]).unwrap();
        assert_eq!(read::<f32>(&buf, 3), [1.0, 2.0, 3.0]);
        assert_eq!(read_at::<f32>(&buf, 4, 2), [2.0, 3.0]);
        assert!(refused(|| drop(read::<f32>(&buf, 4))));
        assert!(refused(|| drop(read_at::<f32>(&buf, 8, 2))));
        assert!(refused(|| drop(read_at::<f32>(&buf, 16, 0))));
        assert!(refused(|| write(&buf, &[0.0f32; 4])));
        write(&buf, &[7.0f32]);
        assert_eq!(read::<f32>(&buf, 3), [7.0, 2.0, 3.0]);
    }

    /// `seq_len` is public, so it can say more than the store holds.
    #[test]
    #[ignore = "needs a Metal device"]
    fn a_kv_store_is_not_read_past_its_capacity() {
        use crate::attn::MetalKvBuffers;
        let mut kv = MetalKvBuffers::with_capacity(1, 32, 2).unwrap();
        kv.seq_len = 100_000;
        assert!(refused(|| drop(kv.tokens_host(99_999, 1))));
        assert!(refused(|| {
            kv.tokens_f16(99_999, 1);
        }));
    }
}
