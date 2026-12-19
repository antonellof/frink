//! The Kx8 NEON kernels against ggml's ARM f32 order, bit for bit (#838).
//!
//! Every integer in these kernels is exact, so two of them can only
//! disagree in how the f32 scales meet the integer sums. The twins below
//! spell out the order of `arch/arm/repack.cpp` at the pin, written from
//! the canonical (unpacked) rows so they check the packing as well, and
//! held to the dispatching kernel bit for bit:
//!
//! - Interleave 8 GEMV, Q4_K: per sub-block `acc = fma(d * y.d, sc *
//!   isum, acc)`, then per super-block `acc -= bias * (dmin * y.d)`,
//!   fused. Q5_K: the same, the bias of each pair of sub-blocks fused in
//!   after the pair.
//! - Interleave 8 GEMM (a full quad, i8mm), Q4_K and Q5_K: per
//!   super-block the bias fused in first, then `fma(isum, d * y.d, acc)`
//!   on the super-block's whole integer sum.
//! - Interleave 4 (DotProd), GEMV and GEMM alike, Q4_K and Q5_K: each
//!   pair of sub-blocks summed in integers and fused in, the bias fused
//!   in at the end of the super-block.
//! - Q6_K, interleave 8: the GEMV rounds `isum * (d * y.d)` before the
//!   add, the GEMM fuses it.
//!
//! clang contracts ggml's `vmlaq_f32` and `vmlsq_f32` (`a + b * c`
//! spelled in C in `arm_neon.h`) into one fused instruction; Rust's are
//! two. Before #838 frink used Rust's, and pure Q4_K, Q5_K and Q6_K
//! Llama-3.2-1B read DRIFT against libllama.

#![cfg(target_arch = "aarch64")]

use super::*;
use crate::{dequant_q4_k, dequant_q5_k, dequant_q6_k, Q5_K_BLOCK_ELEMS, Q6_K_BLOCK_ELEMS};

const NB: usize = 3;
const COLS: usize = NB * Q4_K_BLOCK_ELEMS;
const ROWS: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Q4K,
    Q5K,
    Q6K,
}

fn lcg(seed: u32) -> impl FnMut() -> u32 {
    let mut s = seed;
    move || {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        s >> 8
    }
}

/// Random blocks with sane f16 scales: arbitrary codes, so every
/// sub-block's sum and every rounding is exercised.
fn rows(kind: Kind, seed: u32) -> Vec<u8> {
    let mut next = lcg(seed);
    let (bytes, scale_at): (usize, &[usize]) = match kind {
        Kind::Q4K => (Q4_K_BLOCK_BYTES, &[0, 2]),
        Kind::Q5K => (Q5_K_BLOCK_BYTES, &[0, 2]),
        Kind::Q6K => (Q6_K_BLOCK_BYTES, &[Q6_K_BLOCK_BYTES - 2]),
    };
    let mut out = Vec::with_capacity(ROWS * NB * bytes);
    for _ in 0..ROWS * NB {
        let mut block: Vec<u8> = (0..bytes).map(|_| next() as u8).collect();
        for &o in scale_at {
            let v = 0.002 + (next() % 1000) as f32 * 1e-5;
            block[o..o + 2].copy_from_slice(&f16::from_f32(v).to_le_bytes());
        }
        out.extend_from_slice(&block);
    }
    out
}

fn acts(n: usize, seed: u32) -> Vec<Q8KActivations> {
    let mut next = lcg(seed);
    (0..n)
        .map(|_| {
            let x: Vec<f32> = (0..COLS)
                .map(|_| (next() % 20001) as f32 / 10000.0 - 1.0)
                .collect();
            quantize_activations_q8_k(&x)
        })
        .collect()
}

/// One super-block of one row, as exact integers: per 32-element
/// sub-block `sc * isum` and `m * bsum` (`m` zero for Q6_K, whose
/// `sc * (q - 32)` is folded whole into the first), and the f16 scales.
struct Block {
    scaled: [i32; 8],
    bias: [i32; 8],
    d: f32,
    dmin: f32,
}

/// Reads the integers back through the dequantizer with the f16 scales
/// set to one and zero: `d = 1, dmin = 0` leaves `sc * q`, `d = 0,
/// dmin = 1` leaves `-m`, both exact in f32.
fn block(kind: Kind, raw: &[u8], q: &[i8]) -> Block {
    let with = |d: f32, dmin: f32| {
        let mut b = raw.to_vec();
        match kind {
            Kind::Q4K | Kind::Q5K => {
                b[0..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
                b[2..4].copy_from_slice(&f16::from_f32(dmin).to_le_bytes());
            }
            Kind::Q6K => {
                let o = Q6_K_BLOCK_BYTES - 2;
                b[o..o + 2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
            }
        }
        match kind {
            Kind::Q4K => dequant_q4_k(&b),
            Kind::Q5K => dequant_q5_k(&b),
            Kind::Q6K => dequant_q6_k(&b),
        }
        .unwrap()
    };
    let f16_at = |o: usize| f16::from_le_bytes([raw[o], raw[o + 1]]).to_f32();
    let (d, dmin) = match kind {
        Kind::Q4K | Kind::Q5K => (f16_at(0), f16_at(2)),
        Kind::Q6K => (f16_at(Q6_K_BLOCK_BYTES - 2), 0.0),
    };
    let codes = with(1.0, 0.0);
    let mins = match kind {
        Kind::Q6K => vec![0.0; Q6_K_BLOCK_ELEMS],
        _ => with(0.0, 1.0),
    };
    let mut scaled = [0i32; 8];
    let mut bias = [0i32; 8];
    for j in 0..8 {
        for e in 32 * j..32 * (j + 1) {
            scaled[j] += codes[e] as i32 * q[e] as i32;
            bias[j] -= mins[e] as i32 * q[e] as i32;
        }
    }
    Block {
        scaled,
        bias,
        d,
        dmin,
    }
}

fn row_blocks(kind: Kind, w: &[u8], r: usize, act: &Q8KActivations) -> Vec<Block> {
    let bytes = w.len() / (ROWS * NB);
    (0..NB)
        .map(|b| {
            let raw = &w[(r * NB + b) * bytes..][..bytes];
            block(
                kind,
                raw,
                &act.q[b * Q5_K_BLOCK_ELEMS..][..Q5_K_BLOCK_ELEMS],
            )
        })
        .collect()
}

/// `ggml_gemv_*_8x8_q8_K` on NEON, one output.
fn twin_gemv_8(kind: Kind, blocks: &[Block], act: &Q8KActivations) -> f32 {
    let mut acc = 0f32;
    for (b, k) in blocks.iter().enumerate() {
        let (sbs, sbm) = (k.d * act.d[b], k.dmin * act.d[b]);
        match kind {
            Kind::Q4K => {
                for s in k.scaled {
                    acc = sbs.mul_add(s as f32, acc);
                }
                let bias: i32 = k.bias.iter().sum();
                acc = (-(bias as f32)).mul_add(sbm, acc);
            }
            Kind::Q5K => {
                for pair in 0..4 {
                    acc = sbs.mul_add(k.scaled[2 * pair] as f32, acc);
                    acc = sbs.mul_add(k.scaled[2 * pair + 1] as f32, acc);
                    let bias = k.bias[2 * pair] + k.bias[2 * pair + 1];
                    acc = (-sbm).mul_add(bias as f32, acc);
                }
            }
            Kind::Q6K => {
                let isum: i32 = k.scaled.iter().sum();
                acc += isum as f32 * sbs;
            }
        }
    }
    acc
}

/// `ggml_gemm_*_8x8_q8_K` (i8mm) on NEON, one output of a full quad.
fn twin_gemm_8(blocks: &[Block], act: &Q8KActivations) -> f32 {
    let mut acc = 0f32;
    for (b, k) in blocks.iter().enumerate() {
        let (sbs, sbm) = (k.d * act.d[b], k.dmin * act.d[b]);
        let bias: i32 = k.bias.iter().sum();
        acc = (-(bias as f32)).mul_add(sbm, acc);
        let isum: i32 = k.scaled.iter().sum();
        acc = (isum as f32).mul_add(sbs, acc);
    }
    acc
}

/// `ggml_gemv_q{4,5}_K_8x4_q8_K` and `ggml_gemm_q{4,5}_K_8x4_q8_K`
/// (DotProd) on NEON, one output: the two close a block alike.
fn twin_8x4(blocks: &[Block], act: &Q8KActivations) -> f32 {
    let mut acc = 0f32;
    for (b, k) in blocks.iter().enumerate() {
        let (sbs, sbm) = (k.d * act.d[b], k.dmin * act.d[b]);
        for pair in 0..4 {
            let isum = k.scaled[2 * pair] + k.scaled[2 * pair + 1];
            acc = sbs.mul_add(isum as f32, acc);
        }
        let bias: i32 = k.bias.iter().sum();
        acc = (-(bias as f32)).mul_add(sbm, acc);
    }
    acc
}

fn twin_gemv(kind: Kind, interleave: usize, blocks: &[Block], act: &Q8KActivations) -> f32 {
    if interleave == 8 {
        twin_gemv_8(kind, blocks, act)
    } else {
        twin_8x4(blocks, act)
    }
}

fn twin_gemm(interleave: usize, blocks: &[Block], act: &Q8KActivations) -> f32 {
    if interleave == 8 {
        twin_gemm_8(blocks, act)
    } else {
        twin_8x4(blocks, act)
    }
}

/// Frink's form before #838: the same products, every one rounded
/// before it is added. Here only so the fixture is shown to tell it
/// from the twins.
fn unfused_gemm(blocks: &[Block], act: &Q8KActivations) -> f32 {
    let mut acc = 0f32;
    for (b, k) in blocks.iter().enumerate() {
        let (sbs, sbm) = (k.d * act.d[b], k.dmin * act.d[b]);
        let bias: i32 = k.bias.iter().sum();
        acc -= bias as f32 * sbm;
        let isum: i32 = k.scaled.iter().sum();
        acc += isum as f32 * sbs;
    }
    acc
}

fn pack(kind: Kind, w: &[u8], interleave: usize) -> Vec<u8> {
    match kind {
        Kind::Q4K => pack_q4_k_matrix_x8(w, ROWS, COLS, interleave),
        Kind::Q5K => pack_q5_k_matrix_x8(w, ROWS, COLS, interleave),
        Kind::Q6K => pack_q6_k_matrix_x8(w, ROWS, COLS, interleave),
    }
}

fn gemv(kind: Kind, packed: &[u8], act: &Q8KActivations, interleave: usize) -> Vec<f32> {
    let mut out = vec![0f32; ROWS];
    let groups = ROWS / 8;
    match kind {
        Kind::Q4K => gemv_q4_kx8_q8_k(packed, act, COLS, groups, interleave, &mut out),
        Kind::Q5K => gemv_q5_kx8_q8_k(packed, act, COLS, groups, interleave, &mut out),
        Kind::Q6K => gemv_q6_kx8_q8_k(packed, act, COLS, groups, interleave, &mut out),
    }
    out
}

/// One full quad through the GEMM the batch path takes on this host:
/// the `×4` tile kernel at interleave 8 (i8mm), the per-group GEMM at 4.
fn gemm(kind: Kind, packed: &[u8], quad: &[Q8KActivations], interleave: usize) -> Vec<f32> {
    let mut out = vec![0f32; ROWS * 4];
    let tile = prepare_q8_k_acts_x4(quad, COLS);
    for g in 0..ROWS / 8 {
        let o = &mut out[g * 32..(g + 1) * 32];
        match (kind, interleave) {
            (Kind::Q4K, 8) => gemm_q4_kx8_group_x4(packed, g, &tile, COLS, 8, o),
            (Kind::Q5K, 8) => gemm_q5_kx8_group_x4(packed, g, &tile, COLS, 8, o),
            (Kind::Q6K, 8) => gemm_q6_kx8_group_x4(packed, g, &tile, COLS, 8, o),
            (Kind::Q4K, _) => gemm_q4_kx8_group(packed, g, quad, COLS, interleave, o),
            (Kind::Q5K, _) => gemm_q5_kx8_group(packed, g, quad, COLS, interleave, o),
            (Kind::Q6K, _) => unreachable!("no Q6_K Kx8 GEMM without i8mm"),
        }
    }
    out
}

/// The interleaves whose NEON kernels exist on this host. The GEMVs
/// need DotProd, the interleave-8 GEMM i8mm. Q6_K has no NEON kernel at
/// interleave 4 (frink's Q6_K takes the row path on a DotProd-only
/// host), so the portable body there keeps ggml's generic order.
fn interleaves(kind: Kind, gemm: bool) -> Vec<usize> {
    let dot = std::arch::is_aarch64_feature_detected!("dotprod");
    let i8mm = std::arch::is_aarch64_feature_detected!("i8mm");
    let eight = if gemm { i8mm } else { dot };
    let four = dot && kind != Kind::Q6K;
    [(8, eight), (4, four)]
        .into_iter()
        .filter_map(|(w, on)| on.then_some(w))
        .collect()
}

#[test]
fn every_kx8_gemv_output_closes_its_blocks_in_ggmls_neon_order() {
    for kind in [Kind::Q4K, Kind::Q5K, Kind::Q6K] {
        let w = rows(kind, 0x51 + kind as u32);
        let acts = acts(3, 0x1234 + kind as u32);
        for interleave in interleaves(kind, false) {
            let packed = pack(kind, &w, interleave);
            for (a, act) in acts.iter().enumerate() {
                let got = gemv(kind, &packed, act, interleave);
                for (r, g) in got.iter().enumerate() {
                    let want = twin_gemv(kind, interleave, &row_blocks(kind, &w, r, act), act);
                    assert_eq!(
                        g.to_bits(),
                        want.to_bits(),
                        "{kind:?} interleave {interleave} act {a} row {r}: GEMV {g:e}, \
                         ggml's order {want:e}"
                    );
                }
            }
        }
    }
}

#[test]
fn every_kx8_gemm_output_closes_its_blocks_in_ggmls_neon_order() {
    let mut told_apart = false;
    for kind in [Kind::Q4K, Kind::Q5K, Kind::Q6K] {
        let w = rows(kind, 0x77 + kind as u32);
        let quad = acts(4, 0x4321 + kind as u32);
        for interleave in interleaves(kind, true) {
            let packed = pack(kind, &w, interleave);
            let got = gemm(kind, &packed, &quad, interleave);
            for g in 0..ROWS / 8 {
                for r8 in 0..8 {
                    let r = g * 8 + r8;
                    for (a, act) in quad.iter().enumerate() {
                        let blocks = row_blocks(kind, &w, r, act);
                        let want = twin_gemm(interleave, &blocks, act);
                        let v = got[g * 32 + r8 * 4 + a];
                        assert_eq!(
                            v.to_bits(),
                            want.to_bits(),
                            "{kind:?} interleave {interleave} act {a} row {r}: GEMM {v:e}, \
                             ggml's order {want:e}"
                        );
                        told_apart |= unfused_gemm(&blocks, act).to_bits() != want.to_bits();
                    }
                }
            }
        }
    }
    assert!(
        told_apart || !std::arch::is_aarch64_feature_detected!("dotprod"),
        "the fixture does not tell the fused close from the unfused one"
    );
}

/// A routed expert's quad: the i8mm GEMM's tiles closed in the GEMV's
/// order, which is what `ggml_mul_mat_id` gives every token (#899), full
/// quads and partial ones.
#[test]
fn a_routed_quad_closes_its_blocks_as_the_gemv_does() {
    if !std::arch::is_aarch64_feature_detected!("i8mm") {
        return;
    }
    for kind in [Kind::Q4K, Kind::Q5K, Kind::Q6K] {
        let w = rows(kind, 0x99 + kind as u32);
        let packed = pack(kind, &w, 8);
        let mut told_apart = false;
        for na in 1..=4 {
            let acts = acts(na, 0x2468 + kind as u32);
            let tile = prepare_q8_k_acts_x4(&acts, COLS);
            for g in 0..ROWS / 8 {
                let mut got = vec![0f32; 8 * na];
                let run = match kind {
                    Kind::Q4K => gemv_q4_kx8_group_x4_on,
                    Kind::Q5K => gemv_q5_kx8_group_x4_on,
                    Kind::Q6K => gemv_q6_kx8_group_x4_on,
                };
                run(&packed, g, &tile, COLS, AccelX4::NeonI8mm, &mut got);
                for r8 in 0..8 {
                    for (a, act) in acts.iter().enumerate() {
                        let blocks = row_blocks(kind, &w, g * 8 + r8, act);
                        let want = twin_gemv_8(kind, &blocks, act);
                        let v = got[r8 * na + a];
                        assert_eq!(
                            v.to_bits(),
                            want.to_bits(),
                            "{kind:?} {na} acts, act {a} row {}",
                            g * 8 + r8
                        );
                        told_apart |= want.to_bits() != twin_gemm_8(&blocks, act).to_bits();
                    }
                }
            }
        }
        assert!(told_apart, "{kind:?}: no cell separates GEMV from GEMM");
    }
}

/// The kernels of a DotProd-only host, whatever this one has, against
/// libggml's build for it: ggml's `8x4` GEMV and GEMM.
#[test]
fn the_interleave_4_kernels_are_libggmls_answer_bit_for_bit() {
    use crate::ggml_vectors::{cases, AARCH64};
    if !std::arch::is_aarch64_feature_detected!("dotprod") {
        return;
    }
    let mut seen = 0;
    for c in cases(AARCH64) {
        let q4 = c.kind == "q4_K";
        if !(q4 || c.kind == "q5_K") || !c.rows.is_multiple_of(8) {
            continue;
        }
        let packed = if q4 {
            pack_q4_k_matrix_x8(&c.weight, c.rows, c.cols, 4)
        } else {
            pack_q5_k_matrix_x8(&c.weight, c.rows, c.cols, 4)
        };
        let acts: Vec<_> = (0..c.n)
            .map(|a| quantize_activations_q8_k(c.act(a)))
            .collect();
        for (t, quad) in acts.chunks(4).enumerate() {
            let mut got = vec![0f32; 8 * quad.len()];
            if q4 {
                gemm_q4_kx8_group(&packed, 0, quad, c.cols, 4, &mut got);
            } else {
                gemm_q5_kx8_group(&packed, 0, quad, c.cols, 4, &mut got);
            }
            for r in 0..8 {
                for j in 0..quad.len() {
                    let want = c.out[(t * 4 + j) * 8 + r];
                    assert_eq!(got[r * quad.len() + j].to_bits(), want, "{c}: row {r}");
                    seen += 1;
                }
            }
        }
    }
    assert_eq!(seen, 2 * (8 + 48 + 48));
}
