//! **`ggml_vec_dot_{q2,q3,q4,q5,q6}_K_q8_K`**: one K-quant row against
//! Q8_K activations, in the f32 order of ggml's AVX2 body and of its
//! generic C one (#895), and of its NEON one for Q4_K to Q6_K (#899).
//!
//! The integer sums of these dots are exact, so two engines can only
//! disagree in how the f32 scales meet them. ggml has two orders off ARM:
//!
//! - **AVX2** (`arch/x86/quants.c`): a super-block leaves eight `i32`
//!   lanes, lane `l` holding elements `4l..4l+4` of every 32; they are
//!   fused, as f32, into an eight-lane accumulator with `y.d * x.d`, and
//!   the accumulator closes with `hsum_float_8`
//!   ([`crate::ggml_x86_q8_0::hsum8`]). The min term ([`Mins`]) goes
//!   somewhere else for each kind.
//! - **Generic** (`quants.c`), what an x86 build without AVX runs: Q3_K
//!   to Q6_K keep eight lanes by `e % 8`, add `d * lane` unfused, take
//!   the min term off a scalar, and add the lanes to that scalar one by
//!   one. Q2_K sums a super-block to two integers first.
//!
//! On x86 without AVX-512 the pin repacks Q4_K only, and only a weight
//! whose rows eight divides (`ggml_repack_get_optimal_repack_type`), and
//! `tinyBLAS` takes none of these kinds there, so every other product is
//! this dot, for one column and for many. With AVX-512 it repacks such a
//! Q2_K weight too (`q2_K_8x8_q8_K`), in an order frink does not have:
//! frink runs this dot there, a deviation ADR 0009 lists.
//!
//! On ARM the NEON bodies close a super-block once ([`neon_order`],
//! #899): they serve a weight ggml does not repack, one whose rows eight
//! does not divide, for one column and for many.
//!
//! The orders are written once as portable arithmetic, so every host
//! tests them against libggml's own x86 answers
//! ([`crate::ggml_vectors`]). The generic one is also the code an x86
//! host without AVX2 runs; the AVX2 one is the twin of [`x86`].
//!
//! frink's Q8_K block is ggml's with `d`, codes and sums negated together
//! (`quantize_activations_q8_k`), which leaves every product as it is.

// An aarch64 host runs none of the x86 orders outside the tests that pin
// them to libggml.
#![cfg_attr(target_arch = "aarch64", allow(dead_code))]

use half::f16;

use crate::ggml_x86_q8_0::{fuse_block, hsum8};
use crate::{
    q3_k_unpack_scales, q4_k_scale_min, Q8KActivations, Q2_K_BLOCK_BYTES, Q3_K_BLOCK_BYTES,
    Q4_K_BLOCK_BYTES, Q4_K_BLOCK_ELEMS, Q5_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES,
};

/// Elements of a super-block (`QK_K`).
const QK: usize = Q4_K_BLOCK_ELEMS;

/// Where ggml's AVX2 body puts a kind's min term.
#[derive(Clone, Copy, PartialEq)]
enum Mins {
    /// Q3_K has none, and Q6_K's offset of 32 comes off the `i32` lanes:
    /// lane `l` loses `32 * (sc * bsum)` of sub-blocks `2l` and `2l + 1`.
    None,
    /// Q2_K: eight lanes of two `min * bsum` products, fused into the
    /// same accumulator ahead of the block's codes.
    Lanes8,
    /// Q4_K: four lanes, in an accumulator of their own.
    Lanes4,
    /// Q5_K: one integer, fused into a scalar (GCC 13 contracts
    /// `summs += dmin * sum`, read from its disassembly, unlike the
    /// running sums of `frink_core::ggml_f32::running_sum`).
    Scalar,
}

/// One super-block, unpacked to what the dots multiply.
struct Parts {
    /// Codes in element order, before [`KBlock::BIAS`] comes off.
    codes: [i16; QK],
    /// Scale of each 16-element sub-block (a pair shares one in Q4_K and
    /// Q5_K, whose sub-blocks are 32 long).
    scales: [i32; 16],
    /// Min of each 16-element sub-block, zero where the kind has none.
    mins: [i32; 16],
    d: f32,
    dmin: f32,
}

trait KBlock {
    const BYTES: usize;
    const BIAS: i32 = 0;
    const MINS: Mins;
    fn parts(block: &[u8]) -> Parts;
}

fn f16_at(block: &[u8], o: usize) -> f32 {
    f16::from_le_bytes([block[o], block[o + 1]]).to_f32()
}

/// Four 2-bit planes over 32 bytes, twice: Q2_K's and Q3_K's code order.
fn two_bit_codes(qs: &[u8]) -> [i16; QK] {
    std::array::from_fn(|e| {
        let (half, plane, i) = (e / 128, e % 128 / 32, e % 32);
        ((qs[half * 32 + i] >> (2 * plane)) & 3) as i16
    })
}

/// 32 low nibbles, then the 32 high ones of the same bytes, four times.
fn nibble(qs: &[u8], e: usize) -> i16 {
    let byte = qs[e / 64 * 32 + e % 32];
    (if e % 64 < 32 { byte & 0xF } else { byte >> 4 }) as i16
}

/// Q4_K's and Q5_K's packed 6-bit pairs, spread to 16-element sub-blocks.
fn six_bit_pairs(block: &[u8]) -> ([i32; 16], [i32; 16]) {
    let packed = block[4..16].try_into().unwrap();
    let at = |j: usize| q4_k_scale_min(j / 2, packed);
    (
        std::array::from_fn(|j| at(j).0 as i32),
        std::array::from_fn(|j| at(j).1 as i32),
    )
}

struct Q2K;
impl KBlock for Q2K {
    const BYTES: usize = Q2_K_BLOCK_BYTES;
    const MINS: Mins = Mins::Lanes8;
    fn parts(block: &[u8]) -> Parts {
        Parts {
            codes: two_bit_codes(&block[16..80]),
            scales: std::array::from_fn(|j| (block[j] & 0xF) as i32),
            mins: std::array::from_fn(|j| (block[j] >> 4) as i32),
            d: f16_at(block, 80),
            dmin: f16_at(block, 82),
        }
    }
}

struct Q3K;
impl KBlock for Q3K {
    const BYTES: usize = Q3_K_BLOCK_BYTES;
    const MINS: Mins = Mins::None;
    fn parts(block: &[u8]) -> Parts {
        let mut codes = two_bit_codes(&block[32..96]);
        for (e, c) in codes.iter_mut().enumerate() {
            if block[e % 32] & (1 << (e / 32)) == 0 {
                *c -= 4;
            }
        }
        let scales = q3_k_unpack_scales(block[96..108].try_into().unwrap());
        Parts {
            codes,
            scales: scales.map(|s| s as i32 - 32),
            mins: [0; 16],
            d: f16_at(block, 108),
            dmin: 0.0,
        }
    }
}

struct Q4K;
impl KBlock for Q4K {
    const BYTES: usize = Q4_K_BLOCK_BYTES;
    const MINS: Mins = Mins::Lanes4;
    fn parts(block: &[u8]) -> Parts {
        let (scales, mins) = six_bit_pairs(block);
        Parts {
            codes: std::array::from_fn(|e| nibble(&block[16..144], e)),
            scales,
            mins,
            d: f16_at(block, 0),
            dmin: f16_at(block, 2),
        }
    }
}

struct Q5K;
impl KBlock for Q5K {
    const BYTES: usize = Q5_K_BLOCK_BYTES;
    const MINS: Mins = Mins::Scalar;
    fn parts(block: &[u8]) -> Parts {
        let (scales, mins) = six_bit_pairs(block);
        let fifth = |e: usize| (((block[16 + e % 32] >> (e / 32)) & 1) << 4) as i16;
        Parts {
            codes: std::array::from_fn(|e| nibble(&block[48..176], e) | fifth(e)),
            scales,
            mins,
            d: f16_at(block, 0),
            dmin: f16_at(block, 2),
        }
    }
}

struct Q6K;
impl KBlock for Q6K {
    const BYTES: usize = Q6_K_BLOCK_BYTES;
    const BIAS: i32 = 32;
    const MINS: Mins = Mins::None;
    fn parts(block: &[u8]) -> Parts {
        // Two 128-element halves: low nibbles of 64 bytes, then their
        // high nibbles, with four 2-bit planes of 32 bytes on top.
        let code = |e: usize| {
            let (half, i) = (e / 128, e % 128);
            let byte = block[half * 64 + i % 64];
            let low = if i < 64 { byte & 0xF } else { byte >> 4 };
            let top = (block[128 + half * 32 + i % 32] >> (2 * (i / 32))) & 3;
            (low | (top << 4)) as i16
        };
        Parts {
            codes: std::array::from_fn(code),
            scales: std::array::from_fn(|j| block[192 + j] as i8 as i32),
            mins: [0; 16],
            d: f16_at(block, 208),
            dmin: 0.0,
        }
    }
}

/// The row's super-blocks with their activations: codes, sums of 16
/// codes, and `y.d`.
fn blocks<'a, B: KBlock>(
    row: &'a [u8],
    act: &'a Q8KActivations,
) -> impl Iterator<Item = (Parts, &'a [i8], &'a [i16], f32)> {
    assert_eq!(row.len() % B::BYTES, 0, "whole super-blocks");
    assert_eq!(row.len() / B::BYTES, act.n_blocks(), "one Q8_K block each");
    (0..act.n_blocks()).map(|b| {
        (
            B::parts(&row[b * B::BYTES..(b + 1) * B::BYTES]),
            &act.q[b * QK..(b + 1) * QK],
            &act.bsums[b * 16..(b + 1) * 16],
            act.d[b],
        )
    })
}

/// ggml's AVX2 body, as scalar arithmetic: the twin of the AVX2 arms.
#[cfg_attr(not(test), allow(dead_code))]
fn avx2_order<B: KBlock>(row: &[u8], act: &Q8KActivations) -> f32 {
    let mut acc = [0f32; 8];
    let mut acc_m = [0f32; 4];
    let mut summs = 0f32;
    for (p, q, bsums, yd) in blocks::<B>(row, act) {
        let (d, dmin) = (yd * p.d, -yd * p.dmin);
        let min_of = |j: usize| p.mins[j] * bsums[j] as i32;
        match B::MINS {
            Mins::None => {}
            Mins::Lanes8 => {
                let lanes = std::array::from_fn(|l| min_of(2 * l) + min_of(2 * l + 1));
                fuse_block(&mut acc, dmin, lanes);
            }
            Mins::Lanes4 => {
                for (l, a) in acc_m.iter_mut().enumerate() {
                    let s: i32 = (4 * l..4 * l + 4).map(min_of).sum();
                    *a = dmin.mul_add(s as f32, *a);
                }
            }
            Mins::Scalar => {
                let s: i32 = (0..16).map(min_of).sum();
                summs = dmin.mul_add(s as f32, summs);
            }
        }
        let mut lanes = [0i32; 8];
        for e in 0..QK {
            lanes[e % 32 / 4] += p.scales[e / 16] * p.codes[e] as i32 * q[e] as i32;
        }
        for (l, lane) in lanes.iter_mut().enumerate() {
            let bias = |j: usize| p.scales[j] * bsums[j] as i32;
            *lane -= B::BIAS * (bias(2 * l) + bias(2 * l + 1));
        }
        fuse_block(&mut acc, d, lanes);
    }
    match B::MINS {
        Mins::None | Mins::Lanes8 => hsum8(acc),
        Mins::Lanes4 => hsum8(acc) + ((acc_m[0] + acc_m[2]) + (acc_m[1] + acc_m[3])),
        Mins::Scalar => hsum8(acc) + summs,
    }
}

/// ggml's generic C body of Q3_K to Q6_K.
fn generic_order<B: KBlock>(row: &[u8], act: &Q8KActivations) -> f32 {
    let mut sums = [0f32; 8];
    let mut sumf = 0f32;
    for (p, q, bsums, yd) in blocks::<B>(row, act) {
        let mut lanes = [0i32; 8];
        for (j, &scale) in p.scales.iter().enumerate() {
            for e in 16 * j..16 * (j + 1) {
                lanes[e % 8] += scale * (p.codes[e] as i32 - B::BIAS) * q[e] as i32;
            }
        }
        let d = p.d * yd;
        for (s, lane) in sums.iter_mut().zip(lanes) {
            *s += d * lane as f32;
        }
        if B::MINS != Mins::None {
            let s: i32 = (0..16).map(|j| p.mins[j] * bsums[j] as i32).sum();
            sumf -= p.dmin * yd * s as f32;
        }
    }
    sums.iter().fold(sumf, |acc, s| acc + s)
}

/// ggml's generic C body of Q2_K: two integers a super-block, and one
/// `dall * isum - dmin * summs` added to the row.
pub(crate) fn q2_k_generic(row: &[u8], act: &Q8KActivations) -> f32 {
    let mut sumf = 0f32;
    for (p, q, bsums, yd) in blocks::<Q2K>(row, act) {
        let summs: i32 = (0..16).map(|j| p.mins[j] * bsums[j] as i32).sum();
        let isum: i32 = (0..QK)
            .map(|e| p.scales[e / 16] * p.codes[e] as i32 * q[e] as i32)
            .sum();
        sumf += yd * p.d * isum as f32 - yd * p.dmin * summs as f32;
    }
    sumf
}

pub(crate) fn q3_k_generic(row: &[u8], act: &Q8KActivations) -> f32 {
    generic_order::<Q3K>(row, act)
}

/// How a super-block of Q6_K meets the row's running sum on ARM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Q6KClose {
    /// `d * isum` fused in: ggml's `vec_dot`, and its GEMM over a full
    /// quad of activations.
    Fused,
    /// `d * isum` rounded, then added: ggml's GEMV, `8x4` and `8x8`.
    Rounded,
}

/// One super-block closed as ggml's NEON `vec_dot` does, clang fusing
/// `sumf -= dmin * mins` and `sumf += d * isum`.
#[inline(always)]
pub(crate) fn close_q4_k(acc: f32, d: f32, dmin: f32, isum: i32, mins: i32) -> f32 {
    d.mul_add(isum as f32, (-dmin).mul_add(mins as f32, acc))
}

/// [`close_q4_k`] in ggml's two-row i8mm body, which fuses the scaled sum
/// first and the mins after it (`arch/arm/quants.c:3067-3068`).
#[cfg_attr(not(any(test, target_arch = "aarch64")), allow(dead_code))]
#[inline(always)]
fn close_q4_k_pair(acc: f32, d: f32, dmin: f32, isum: i32, mins: i32) -> f32 {
    (-dmin).mul_add(mins as f32, d.mul_add(isum as f32, acc))
}

/// `sumf += d * isum - dmin * mins`, of which clang fuses the first
/// product into the rounded second, and adds the difference unfused.
#[inline(always)]
pub(crate) fn close_q5_k(acc: f32, d: f32, dmin: f32, isum: i32, mins: i32) -> f32 {
    acc + d.mul_add(isum as f32, -(dmin * mins as f32))
}

#[inline(always)]
pub(crate) fn close_q6_k(acc: f32, d: f32, isum: i32, close: Q6KClose) -> f32 {
    match close {
        Q6KClose::Fused => d.mul_add(isum as f32, acc),
        Q6KClose::Rounded => acc + d * isum as f32,
    }
}

/// ggml's NEON `vec_dot` of Q4_K to Q6_K: a super-block is two integers,
/// closed once.
#[cfg_attr(not(any(test, target_arch = "aarch64")), allow(dead_code))]
fn neon_order<B: KBlock>(row: &[u8], act: &Q8KActivations) -> f32 {
    let mut acc = 0f32;
    for (p, q, bsums, yd) in blocks::<B>(row, act) {
        let isum: i32 = (0..QK)
            .map(|e| p.scales[e / 16] * (p.codes[e] as i32 - B::BIAS) * q[e] as i32)
            .sum();
        let mins: i32 = (0..16).map(|j| p.mins[j] * bsums[j] as i32).sum();
        let (d, dmin) = (p.d * yd, p.dmin * yd);
        acc = match B::MINS {
            Mins::None => close_q6_k(acc, d, isum, Q6KClose::Fused),
            Mins::Scalar => close_q5_k(acc, d, dmin, isum, mins),
            _ => close_q4_k(acc, d, dmin, isum, mins),
        };
    }
    acc
}

/// One cell of ggml's two-row Q4_K `vec_dot`. The integer sums are
/// `vec_dot`'s; the cell does not depend on its partner row or activation.
#[cfg_attr(not(any(test, target_arch = "aarch64")), allow(dead_code))]
pub(crate) fn dot_q4_k_q8_pair_form(row: &[u8], act: &Q8KActivations) -> f32 {
    let mut acc = 0f32;
    for (p, q, bsums, yd) in blocks::<Q4K>(row, act) {
        let isum: i32 = (0..QK)
            .map(|e| p.scales[e / 16] * (p.codes[e] as i32 - Q4K::BIAS) * q[e] as i32)
            .sum();
        let mins: i32 = (0..16).map(|j| p.mins[j] * bsums[j] as i32).sum();
        acc = close_q4_k_pair(acc, p.d * yd, p.dmin * yd, isum, mins);
    }
    acc
}

/// The row dot ggml's CPU matmul gives a Q4_K weight it does not repack,
/// of `rows` rows against `batch` activations: two rows at a time on an
/// i8mm build when both are even, as [`crate::q4_1_q8_1_batch_dot`].
pub fn q4_k_q8_batch_dot(rows: usize, batch: usize) -> fn(&[u8], &Q8KActivations) -> f32 {
    #[cfg(target_arch = "aarch64")]
    if crate::q4_1_q8_1::pair_form_runs(rows, batch) {
        return dot_q4_k_q8_pair_form;
    }
    let _ = (rows, batch);
    crate::dot_q4_k_q8
}

/// The scalar dot of a kind on this architecture: the NEON arms' twin on
/// aarch64, ggml's generic order everywhere else.
fn scalar<B: KBlock>(row: &[u8], act: &Q8KActivations) -> f32 {
    if cfg!(target_arch = "aarch64") {
        neon_order::<B>(row, act)
    } else {
        generic_order::<B>(row, act)
    }
}

/// Q4_K row x Q8_K activations without SIMD ([`scalar`]).
pub fn dot_q4_k_q8_scalar(row: &[u8], act: &Q8KActivations) -> f32 {
    scalar::<Q4K>(row, act)
}

/// Q5_K row x Q8_K activations without SIMD ([`scalar`]).
pub fn dot_q5_k_q8_scalar(row: &[u8], act: &Q8KActivations) -> f32 {
    scalar::<Q5K>(row, act)
}

/// Q6_K row x Q8_K activations without SIMD ([`scalar`]).
pub fn dot_q6_k_q8_scalar(row: &[u8], act: &Q8KActivations) -> f32 {
    scalar::<Q6K>(row, act)
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod x86;

#[cfg(test)]
mod tests;
