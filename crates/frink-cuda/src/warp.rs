//! The warp every `frink-cuda` kernel reduces over, and its reductions.
//!
//! The width is llama.cpp's: `WARP_SIZE` is 32 on every vendor and
//! target (`ggml/src/ggml-cuda/common.cuh:46` at the pin), and every
//! warp reduction passes it to the shuffle as `width`
//! (`warp_reduce_sum<width>` / `warp_reduce_max<width>`, `common.cuh:455-535`).
//! On NVIDIA and on RDNA (wave32) a logical warp is the hardware's.
//! On CDNA (wave64: gfx90a, gfx942, gfx950) two logical warps share one
//! wavefront, and the explicit width is what keeps a shuffle inside its
//! own 32 lanes: HIP's shuffles default to `warpSize`, so
//! `__shfl(v, 0)` with no width reads lane 0 of the WAVEFRONT, which for
//! the upper logical warp is the other warp's lane 0. Lane arithmetic
//! (`tid & 31`, `tid >> 5`, `blockDim.x / 32`), the shared arrays sized
//! by warps and the launch geometry are all in logical warps and need
//! nothing else. That is why one kernel body serves both wave widths
//! (ADR 0004), as one `ggml-cuda` body does upstream.
//!
//! llama.cpp also has a physical width,
//! `ggml_cuda_get_physical_warp_size()` (64 on `__GFX9__`), which only
//! its tuned kernels (`mmvq`, `mmq`, `mmf`, the MMA flash attention)
//! read. frink's counterparts of those are either NVIDIA-only
//! (`capability::NvidiaOnlyBody`, never selected on AMD) or run at the
//! logical width (the dp4a matvecs: correct at wave64, at the
//! logical-warp geometry rather than upstream's 64-lane one). The
//! physical width enters the HIP prelude only, as a check that the
//! target table agrees with the compiler (`crate::rocm::prelude`).
//!
//! The kernel text takes this file's prelude with
//! `concat!(warp_prelude!(), r#"..."#)`; the prelude has an include
//! guard, so a translation unit concatenated from several sources that
//! each carry it compiles it once. No kernel compiled for AMD names a
//! raw `__shfl` (tested in `crate::rocm::census`), so a new one cannot
//! leave the width out.

/// The logical warp's lanes, as the Rust launch code reads it. The
/// kernel text's `FRINK_WARP_SIZE` is the same number (tested).
pub const WARP_SIZE: usize = 32;

/// The warp prelude as a literal, for `concat!` in kernel text.
macro_rules! warp_prelude {
    () => {
        r#"
#ifndef FRINK_WARP_PRELUDE
#define FRINK_WARP_PRELUDE
// frink warp prelude (crates/frink-cuda/src/warp.rs): the logical warp
// is 32 lanes on every target, and every shuffle passes that width, so
// on a wave64 GPU none reads across into the other logical warp.
#define FRINK_WARP_SIZE 32

// Every lane ends with the sum of its warp's `width` lanes. Lane 0's
// value is bit for bit the shuffle-down tree's (partner `l ^ o`
// holds the same partial sum as partner `l + o` for the lane that keeps
// it), and every other lane's equals it.
template <int width = FRINK_WARP_SIZE>
static __device__ __forceinline__ float frink_warp_sum(float x) {
#pragma unroll
    for (int offset = width / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffffu, x, offset, width);
    }
    return x;
}

template <int width = FRINK_WARP_SIZE>
static __device__ __forceinline__ float frink_warp_max(float x) {
#pragma unroll
    for (int offset = width / 2; offset > 0; offset >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, offset, width));
    }
    return x;
}

// Lane `src` of this lane's logical warp.
template <typename T>
static __device__ __forceinline__ T frink_shfl(T v, int src) {
    return __shfl_sync(0xffffffffu, v, src, FRINK_WARP_SIZE);
}

// Lane `lane ^ mask` of this lane's logical warp.
template <typename T>
static __device__ __forceinline__ T frink_shfl_xor(T v, int mask) {
    return __shfl_xor_sync(0xffffffffu, v, mask, FRINK_WARP_SIZE);
}
#endif
"#
    };
}
pub(crate) use warp_prelude;

/// The prelude as a value, for tests and the host checks.
pub const WARP_PRELUDE: &str = warp_prelude!();

/// Whether `src` calls a CUDA shuffle outside the warp prelude, which
/// on a wave64 GPU would take HIP's default width (the wavefront's 64)
/// instead of the logical warp's 32.
pub fn names_a_raw_shuffle(src: &str) -> bool {
    let body = src.replace(WARP_PRELUDE, "");
    [
        "__shfl_sync(",
        "__shfl_xor_sync(",
        "__shfl_down_sync(",
        "__shfl_up_sync(",
        "__shfl(",
    ]
    .iter()
    .any(|s| body.contains(s))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Rust constant the launch code divides by and the macro the
    /// kernels index with are one number.
    #[test]
    fn the_kernel_warp_is_the_launch_codes_warp() {
        assert!(WARP_PRELUDE.contains(&format!("#define FRINK_WARP_SIZE {WARP_SIZE}\n")));
    }

    /// Every shuffle in the prelude carries the logical width: a
    /// four-argument call whose last argument is `width` or the macro.
    #[test]
    fn every_prelude_shuffle_passes_the_logical_width() {
        let calls: Vec<&str> = WARP_PRELUDE
            .match_indices("__shfl")
            .map(|(i, _)| &WARP_PRELUDE[i..i + WARP_PRELUDE[i..].find(')').unwrap()])
            .collect();
        assert_eq!(calls.len(), 4, "{calls:?}");
        for c in calls {
            assert!(
                c.ends_with(", width") || c.ends_with(", FRINK_WARP_SIZE"),
                "{c} leaves the width to HIP's default (the wavefront)"
            );
        }
    }

    #[test]
    fn a_raw_shuffle_is_found_and_the_preludes_own_are_not() {
        assert!(!names_a_raw_shuffle(WARP_PRELUDE));
        let k =
            format!("{WARP_PRELUDE}__global__ void k(float* v) {{ v[0] = frink_warp_sum(v[0]); }}");
        assert!(!names_a_raw_shuffle(&k));
        let raw = format!("{k} float y = __shfl_sync(0xffffffffu, x, 0);");
        assert!(names_a_raw_shuffle(&raw));
        assert!(names_a_raw_shuffle("x = __shfl_down_sync(m, x, 1);"));
    }
}
