//! The GEMMs with their tiles in f32, for a test to run in place of the
//! half ones.
//!
//! ggml-metal's GEMM stages both operands as half, so a wide batch is off
//! by that rounding, and a model that amplifies it can hide a real fault
//! of the wide path under it. With [`tiles_as_f32`] the same kernels run
//! over the same tiles, the staging type alone changed, and what is left
//! is the wide path's own error. It is a process-wide switch for a test
//! binary of its own: no flag and no variable reaches it.

use std::sync::OnceLock;

static F32: OnceLock<bool> = OnceLock::new();

/// Runs every GEMM of this process over f32 tiles. Call it before the
/// first launch.
#[doc(hidden)]
pub fn tiles_as_f32() {
    let on = *F32.get_or_init(|| true);
    assert!(on, "a GEMM has already run over half tiles");
}

/// Whether [`tiles_as_f32`] was called. Asking settles it.
pub(crate) fn on() -> bool {
    *F32.get_or_init(|| false)
}

/// Threadgroup bytes for tiles that take `half` bytes as half.
pub(crate) fn smem(half: usize) -> usize {
    half * if on() { 2 } else { 1 }
}

/// The tile bodies of the GEMM unit in the type this process runs.
/// Pointers into device memory keep their type: a tile's elements change,
/// not what it is filled from.
pub(super) fn bodies(src: String) -> String {
    match on() {
        true => widened(&src),
        false => src,
    }
}

fn widened(src: &str) -> String {
    // What stays half, out of the way of the replacement.
    const HALF: &str = "\u{1}";
    let kept = |s: &str| s.replace("half", HALF);
    let mut out = src.to_string();
    out = out.replace("device const half", &kept("device const half"));
    out.replace("half", "float")
        .replace("FRINK_BFLOAT", "float")
        .replace("shmem + 4096", "shmem + 8192")
        // `matmul2d`'s relaxed precision, which rounds inside the unit.
        .replace("false, true, true,", "false, true, false,")
        .replace("false, true, RELAXED,", "false, true, false,")
        .replace(HALF, "half")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_tiles_are_widened() {
        let body = "threadgroup half* sb = (threadgroup half*)(shmem + 4096);\n\
                    device const half* y; ENTRY(a, DQ, FRINK_BFLOAT)\n\
                    template<typename DQ, typename S = half, typename T1>";
        assert_eq!(
            widened(body),
            "threadgroup float* sb = (threadgroup float*)(shmem + 8192);\n\
             device const half* y; ENTRY(a, DQ, float)\n\
             template<typename DQ, typename S = float, typename T1>"
        );
    }
    /// The replacement is by text, so the text has to be there.
    #[test]
    fn the_tensor_arm_loses_its_relaxed_precision() {
        let shipped = crate::tensor_mm::TENSOR_IMPL_MSL;
        for relaxed in ["false, true, true,", "false, true, RELAXED,"] {
            assert_eq!(shipped.matches(relaxed).count(), 1);
            assert!(!widened(shipped).contains(relaxed));
        }
    }
}
