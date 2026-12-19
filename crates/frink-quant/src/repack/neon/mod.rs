//! aarch64 kernels for the interleaved repack tier, one file per kind
//! family. The dispatchers in `super::*` call these as `neon::<fn>`,
//! which the re-exports below keep true after the split.

use std::arch::aarch64::*;

use crate::repack::common::f16_from_bytes;

mod q4_0x4;
mod q4_kx8;
mod q5_kx8;
mod q6_kx8;
mod q8_0x4;

pub(crate) use q4_0x4::*;
pub(crate) use q4_kx8::*;
pub(crate) use q5_kx8::*;
pub(crate) use q6_kx8::*;
pub(crate) use q8_0x4::*;

#[target_feature(enable = "neon,i8mm")]
unsafe fn vmmla_s32(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    std::arch::asm!(
        "smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b",
        acc = inout(vreg) acc,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack),
    );
    acc
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn sdot_lane(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t, lane: u32) -> int32x4_t {
    // sdot Vd.4S, Vn.16B, Vm.4B[lane]
    match lane {
        0 => std::arch::asm!(
            "sdot {acc:v}.4s, {a:v}.16b, {b:v}.4b[0]",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack),
        ),
        1 => std::arch::asm!(
            "sdot {acc:v}.4s, {a:v}.16b, {b:v}.4b[1]",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack),
        ),
        2 => std::arch::asm!(
            "sdot {acc:v}.4s, {a:v}.16b, {b:v}.4b[2]",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack),
        ),
        3 => std::arch::asm!(
            "sdot {acc:v}.4s, {a:v}.16b, {b:v}.4b[3]",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack),
        ),
        _ => unreachable!(),
    }
    acc
}

/// `sdot Vd.4S, Vn.16B, Vm.16B` -- the plain (non-lane) signed dot.
/// Stable SDOT through inline asm (`vdotq_s32` is nightly-only); the one
/// copy every int8 kernel in the crate calls.
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn sdot(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    std::arch::asm!(
        "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
        acc = inout(vreg) acc,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack),
    );
    acc
}

/// The eight 2x2-tile accumulators of an i8mm GEMM as `[act][row half]`,
/// four rows a vector.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn by_act(mut acc: [int32x4_t; 8]) -> [int32x4_t; 8] {
    for lane in acc.iter_mut() {
        let aux = vzip_s32(vget_low_s32(*lane), vget_high_s32(*lane));
        *lane = vcombine_s32(aux.0, aux.1);
    }
    [
        vcombine_s32(vget_low_s32(acc[0]), vget_low_s32(acc[1])),
        vcombine_s32(vget_low_s32(acc[2]), vget_low_s32(acc[3])),
        vcombine_s32(vget_high_s32(acc[0]), vget_high_s32(acc[1])),
        vcombine_s32(vget_high_s32(acc[2]), vget_high_s32(acc[3])),
        vcombine_s32(vget_low_s32(acc[4]), vget_low_s32(acc[5])),
        vcombine_s32(vget_low_s32(acc[6]), vget_low_s32(acc[7])),
        vcombine_s32(vget_high_s32(acc[4]), vget_high_s32(acc[5])),
        vcombine_s32(vget_high_s32(acc[6]), vget_high_s32(acc[7])),
    ]
}

/// The f16 fields of eight rows at `at`, times each activation's block
/// scale, as `[act][row half]`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn scales_by_act(at: *const u8, q8_d: *const f32) -> [float32x4_t; 8] {
    let d: [f32; 8] =
        std::array::from_fn(|j| f16_from_bytes(std::slice::from_raw_parts(at.add(j * 2), 2)));
    let half = [vld1q_f32(d.as_ptr()), vld1q_f32(d.as_ptr().add(4))];
    let mut out = [vdupq_n_f32(0.0); 8];
    for (idx, o) in out.iter_mut().enumerate() {
        *o = vmulq_n_f32(half[idx % 2], *q8_d.add(idx / 2));
    }
    out
}
