//! The CUDA spellings HIP's runtime compiler does not have, and the
//! target's wavefront.
//!
//! `frink-cuda`'s kernels are written against NVRTC. `hiprtc` takes the
//! same C++ and supplies the HIP runtime header implicitly, so almost
//! everything compiles as written: `__syncthreads`, `__int_as_float`,
//! `ldexpf`, `extern "C" __global__`, templates and `#pragma unroll`.
//! What it lacks, measured by compiling the census under ROCm 6.4's
//! `hiprtc` (`error: use of undeclared identifier '__shfl_down_sync';
//! did you mean '__shfl_down'?`), is the `_sync` family of warp
//! shuffles. They are mapped the way llama.cpp maps them
//! (`ggml/src/ggml-cuda/vendors/hip.h:32-34`): the mask is dropped and
//! the width is passed through. Every shuffle a kernel makes goes
//! through `crate::warp`'s prelude, which passes the logical warp's 32
//! as the width, so on a wave64 target (CDNA) a shuffle stays inside
//! its own half of the wavefront.
//!
//! The prelude also states the target's wavefront, from
//! [`crate::rocm::targets`], as `FRINK_WAVE_SIZE`, and fails the
//! compile when the compiler's target disagrees. The compiler's side is
//! llama.cpp's rule (`ggml_cuda_get_physical_warp_size`,
//! `ggml/src/ggml-cuda/common.cuh:391-397`): 64 lanes on `__GFX9__`
//! (CDNA) and `__GFX8__`, 32 otherwise. So the table and the compiler
//! cannot drift apart unnoticed. No kernel reads it (see `crate::warp`
//! for why the logical warp serves both widths).

use super::targets::AmdArch;

/// Prepended to every `frink-cuda` translation unit compiled for AMD,
/// after the target's `#define FRINK_WAVE_SIZE`.
pub const HIP_PRELUDE: &str = r#"
// frink prelude (crates/frink-cuda/src/rocm/prelude.rs).
#if defined(__GFX9__) || defined(__GFX8__)
#define FRINK_TARGET_WAVE 64
#else
#define FRINK_TARGET_WAVE 32
#endif
#if FRINK_TARGET_WAVE != FRINK_WAVE_SIZE
#error "the target table's wavefront (FRINK_WAVE_SIZE) is not the compiler's"
#endif
#if FRINK_WAVE_SIZE % 32 != 0
#error "a logical warp of 32 lanes must tile the wavefront"
#endif
#define __shfl_sync(mask, var, lane, ...) __shfl(var, lane, ##__VA_ARGS__)
#define __shfl_up_sync(mask, var, delta, ...) __shfl_up(var, delta, ##__VA_ARGS__)
#define __shfl_down_sync(mask, var, delta, ...) __shfl_down(var, delta, ##__VA_ARGS__)
#define __shfl_xor_sync(mask, var, lane, ...) __shfl_xor(var, lane, ##__VA_ARGS__)
#ifndef __align__
#define __align__(n) __attribute__((aligned(n)))
#endif
"#;

/// `src`, a `frink-cuda` translation unit, as `hiprtc` should see it
/// when compiling for `arch`.
pub fn hip_translation_unit(src: &str, arch: &AmdArch) -> String {
    format!("#define FRINK_WAVE_SIZE {}\n{HIP_PRELUDE}{src}", arch.wave)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rocm::targets::ARCHS;

    /// Every `_sync` shuffle a kernel in the census spells has its
    /// mapping, so a kernel cannot reach `hiprtc` with an unmapped one.
    #[test]
    fn every_sync_shuffle_the_census_uses_is_mapped() {
        for k in crate::rocm::census::kernels() {
            for name in [
                "__shfl_sync",
                "__shfl_up_sync",
                "__shfl_down_sync",
                "__shfl_xor_sync",
            ] {
                if k.source.contains(&format!("{name}(")) {
                    assert!(
                        HIP_PRELUDE.contains(&format!("#define {name}(")),
                        "{} uses {name}, which the prelude does not map",
                        k.name
                    );
                }
            }
        }
    }

    /// The mapping keeps the width: a mapping that dropped it would
    /// send every shuffle out at the wavefront's width, which on CDNA
    /// reads the other logical warp.
    #[test]
    fn the_shuffle_mappings_pass_the_width_through() {
        for line in HIP_PRELUDE.lines().filter(|l| l.contains("#define __shfl")) {
            assert!(
                line.contains(", ...)") && line.ends_with(", ##__VA_ARGS__)"),
                "{line} drops the width"
            );
        }
    }

    #[test]
    fn the_wave_comes_first_then_the_prelude() {
        for arch in ARCHS {
            let tu = hip_translation_unit("extern \"C\" __global__ void k() {}", arch);
            let head = format!("#define FRINK_WAVE_SIZE {}\n", arch.wave);
            assert!(tu.starts_with(&head), "{}", arch.gfx);
            assert!(tu[head.len()..].starts_with(HIP_PRELUDE));
            assert!(tu.ends_with("void k() {}"));
        }
    }
}
