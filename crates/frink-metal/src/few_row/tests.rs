//! The rule against ggml's table (no device), and every kernel it names
//! against `frink_quant`'s dequant dotted in f64 (`--ignored`).

use super::*;
use crate::gpu::{mul_mm_sg_meta, resident_weight_buffer, shared_metal};
use crate::k_quant_check::pseudo_bytes;
use crate::tensor_mm::has_bfloat;
use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue};

pub(crate) type Dequant = fn(&[u8]) -> Result<Vec<f32>, frink_quant::QuantError>;

fn f32_rows(b: &[u8]) -> Result<Vec<f32>, frink_quant::QuantError> {
    Ok(b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}
fn f16_rows(b: &[u8]) -> Result<Vec<f32>, frink_quant::QuantError> {
    let half = |c: &[u8; 2]| half::f16::from_le_bytes(*c).to_f32();
    Ok(b.as_chunks::<2>().0.iter().map(half).collect())
}
fn tq1_0(b: &[u8]) -> Result<Vec<f32>, frink_quant::QuantError> {
    frink_quant::ternary::dequant_trits(b, frink_quant::ternary::TQ1_0)
}
fn ptq1_0(b: &[u8]) -> Result<Vec<f32>, frink_quant::QuantError> {
    frink_quant::ternary::dequant_trits(b, frink_quant::ternary::PTQ1_0)
}
fn q1_0(b: &[u8]) -> Result<Vec<f32>, frink_quant::QuantError> {
    frink_quant::low_bit::dequant_codes(b, frink_quant::low_bit::LowBit::Q1_0)
}
fn q2_0(b: &[u8]) -> Result<Vec<f32>, frink_quant::QuantError> {
    frink_quant::low_bit::dequant_codes(b, frink_quant::low_bit::LowBit::Q2_0)
}
fn tq2_0(b: &[u8]) -> Result<Vec<f32>, frink_quant::QuantError> {
    frink_quant::low_bit::dequant_codes(b, frink_quant::low_bit::LowBit::Tq2_0)
}

/// ggml-metal's `dequantize_q4_K`, which every batched kernel reads the
/// weights through: the high nibbles' `d / 16` is rounded to half. The
/// CPU's dequant and the decode matvec keep it exact.
fn q4_k_half_quotient(b: &[u8]) -> Result<Vec<f32>, frink_quant::QuantError> {
    let mut w = frink_quant::dequant_q4_k(b)?;
    let blocks = b.as_chunks::<144>().0;
    for (block, w) in blocks.iter().zip(w.as_chunks_mut::<256>().0) {
        let half_at = |at: usize| half::f16::from_le_bytes([block[at], block[at + 1]]);
        let (d, dmin) = (half_at(0).to_f32(), half_at(2).to_f32());
        let d16 = half::f16::from_f32(d / 16.0).to_f32();
        let s = &block[4..16];
        for (i, v) in w.iter_mut().enumerate().filter(|(i, _)| i % 64 >= 32) {
            let j = i / 32;
            let (scale, min) = if j < 4 {
                (s[j] & 63, s[j + 4] & 63)
            } else {
                (
                    (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4),
                    (s[j + 4] >> 4) | ((s[j] >> 6) << 4),
                )
            };
            let q = block[16 + 32 * (i / 64) + i % 32] & 0xF0;
            *v = d16 * f32::from(scale) * f32::from(q) - dmin * f32::from(min);
        }
    }
    Ok(w)
}

/// The same quotient in ggml-metal's `dequantize_q4_1`.
fn q4_1_half_quotient(b: &[u8]) -> Result<Vec<f32>, frink_quant::QuantError> {
    let mut w = frink_quant::dequant_q4_1(b)?;
    let blocks = b.as_chunks::<20>().0;
    for (block, w) in blocks.iter().zip(w.as_chunks_mut::<32>().0) {
        let half_at = |at: usize| half::f16::from_le_bytes([block[at], block[at + 1]]);
        let d16 = half::f16::from_f32(half_at(0).to_f32() / 16.0).to_f32();
        for (v, q) in w[16..].iter_mut().zip(&block[4..]) {
            *v = d16 * f32::from(q & 0xF0) + half_at(2).to_f32();
        }
    }
    Ok(w)
}

/// The weights `name`'s matvec reads, where they are not the batch's.
pub(crate) fn matvec_dequant(name: &str, b: &[u8]) -> Option<Vec<f32>> {
    match name {
        "Q4_K" => frink_quant::dequant_q4_k(b).ok(),
        "Q4_1" => frink_quant::dequant_q4_1(b).ok(),
        _ => None,
    }
}

/// Every kind with a GEMM, F32, F16, and BF16 as the loader widens it.
pub(crate) const ALL: [(&str, Dequant); 29] = [
    ("F32", f32_rows),
    ("F16", f16_rows),
    ("BF16", f32_rows),
    ("Q4_0", frink_quant::dequant_q4_0),
    ("Q4_1", q4_1_half_quotient),
    ("Q5_0", frink_quant::dequant_q5_0),
    ("Q5_1", frink_quant::dequant_q5_1),
    ("Q8_0", frink_quant::dequant_q8_0),
    ("Q2_K", frink_quant::dequant_q2_k),
    ("Q3_K", frink_quant::dequant_q3_k),
    ("Q4_K", q4_k_half_quotient),
    ("Q5_K", frink_quant::dequant_q5_k),
    ("Q6_K", frink_quant::dequant_q6_k),
    ("IQ1_S", frink_quant::dequant_iq1_s),
    ("IQ1_M", frink_quant::dequant_iq1_m),
    ("IQ2_XXS", frink_quant::dequant_iq2_xxs),
    ("IQ2_XS", frink_quant::dequant_iq2_xs),
    ("IQ2_S", frink_quant::dequant_iq2_s),
    ("IQ3_XXS", frink_quant::dequant_iq3_xxs),
    ("IQ3_S", frink_quant::dequant_iq3_s),
    ("IQ4_NL", frink_quant::dequant_iq4_nl),
    ("IQ4_XS", frink_quant::dequant_iq4_xs),
    ("MXFP4", frink_quant::dequant_mxfp4_gguf),
    ("TQ1_0", tq1_0),
    ("PTQ1_0", ptq1_0),
    ("Q1_0", q1_0),
    ("Q2_0", q2_0),
    ("TQ2_0", tq2_0),
    ("NVFP4", frink_quant::nvfp4::dequant_nvfp4),
];

/// [`ALL`] is every kind a text model's matrices have, F16, which only a
/// vision tower's keep, and BF16, whose matvec is F32's, so a new kind meets
/// the rule and the kernels below.
#[test]
fn every_matvec_kind_is_listed() {
    for kind in crate::gpu::MATVEC_KINDS {
        assert!(ALL.iter().any(|(n, _)| n == kind), "{kind}");
    }
    assert_eq!(ALL.len(), crate::gpu::MATVEC_KINDS.len() + 2);
}

pub(crate) fn geometry(name: &str) -> (&'static str, usize, usize) {
    match name {
        "F32" => ("f32_mul_mm_sg", 128, 32),
        "F16" => ("f16_mul_mm_sg", 64, 32),
        "BF16" => ("f32_bf16_mul_mm_sg", 128, 32),
        _ => mul_mm_sg_meta(name).expect("a GEMM row"),
    }
}

/// `n` blocks of random codes under scales a quantizer writes.
pub(crate) fn blocks(name: &str, seed: u32, n: usize) -> Vec<u8> {
    if crate::gen_kinds::by_name(name).is_some() {
        let mut w = crate::gen_kinds::test_blocks(name, seed, n);
        if name == "Q4_1" {
            // Astride 2^-10, as Q4_K's below.
            for (b, block) in w.as_chunks_mut::<20>().0.iter_mut().enumerate() {
                let d = half::f16::from_f32(0.0002 + 0.0003 * (b % 7) as f32);
                block[..2].copy_from_slice(&d.to_le_bytes());
            }
        }
        return w;
    }
    let (_, bb, _) = geometry(name);
    let mut w = pseudo_bytes(seed, n * bb);
    // Byte offsets of the block's half scales.
    let halves: &[usize] = match name {
        "Q4_0" | "Q5_0" | "Q8_0" | "IQ4_NL" | "IQ4_XS" => &[0],
        "Q4_K" | "Q5_K" => &[0, 2],
        "Q2_K" => &[80, 82],
        "Q3_K" => &[108],
        "Q6_K" => &[208],
        "PTQ1_0" => &[26],
        "F32" | "F16" | "BF16" | "MXFP4" => &[],
        other => panic!("{other}"),
    };
    for (b, block) in w.chunks_exact_mut(bb).enumerate() {
        // Q4_K's straddles 2^-10, where its `d / 16` leaves half's normals.
        let d = match name {
            "Q4_K" => 0.0002 + 0.0003 * (b % 7) as f32,
            _ => 0.001 + 0.0003 * (b % 7) as f32,
        };
        for &at in halves {
            block[at..at + 2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
        }
        match name {
            "MXFP4" => block[0] = 118 + (b % 6) as u8,
            "F16" => {
                for v in block.as_chunks_mut::<2>().0 {
                    let x = f32::from(i16::from_le_bytes(*v)) / 65536.0;
                    *v = half::f16::from_f32(x).to_le_bytes();
                }
            }
            "F32" | "BF16" => {
                let kept = if name == "BF16" { !0xffff } else { !0 };
                for v in block.as_chunks_mut::<4>().0 {
                    let x = f32::from(i16::from_le_bytes([v[0], v[1]])) / 65536.0;
                    *v = f32::from_bits(x.to_bits() & kept).to_le_bytes();
                }
            }
            _ => {}
        }
    }
    w
}

/// Runs one batch through `path`, whichever the rule would pick.
fn run(
    l: &MulMmSgLaunch<'_>,
    x: &[f32],
    rows: usize,
    path: MatPath,
) -> Result<Vec<f32>, MetalError> {
    let shared = shared_metal()?;
    let device = &shared.device;
    let w = resident_weight_buffer(device, l.weights)?;
    let x = crate::attn::upload_f32(device, x)?;
    // Poisoned, so a cell no lane stores cannot pass as a zero.
    let out = crate::attn::upload_f32(device, &vec![f32::NAN; rows * l.rows])?;
    let cmd = shared
        .queue
        .commandBuffer()
        .ok_or(MetalError::CommandFailed)?;
    let enc = cmd
        .computeCommandEncoder()
        .ok_or(MetalError::CommandFailed)?;
    match path {
        MatPath::Gemm => crate::gpu::encode_gemm_tiles(&enc, device, l, &w, &x, &out, rows)?,
        MatPath::FewRow { rt } => encode_few_row(&enc, device, l, &w, &x, &out, rows, rt)?,
        MatPath::PerRow => encode_per_row(&enc, device, l, &w, &x, &out, rows)?,
    }
    enc.endEncoding();
    cmd.commit();
    crate::dispatch::wait_counted(&cmd);
    Ok(crate::elem::tests::read_f32(&out, rows * l.rows))
}

pub(crate) fn activations(seed: u32, n: usize) -> Vec<f32> {
    pseudo_bytes(seed, n * 4)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| (i32::from_le_bytes(*c) as f64 / f64::from(1u32 << 30)) as f32)
        .collect()
}

/// The worst cell error as a fraction of its `sum |w x|`, and the L2
/// error relative to the exact product's norm.
pub(crate) fn errors(got: &[f32], w: &[f32], x: &[f32], cols: usize) -> (f64, f64) {
    let (mut worst, mut e2, mut n2) = (0f64, 0f64, 0f64);
    let mut cells = got.iter();
    for x in x.chunks_exact(cols) {
        for row in w.chunks_exact(cols) {
            let (s, m) = row.iter().zip(x).fold((0f64, 0f64), |(s, m), (&a, &b)| {
                let p = f64::from(a) * f64::from(b);
                (s + p, m + p.abs())
            });
            let g = f64::from(*cells.next().unwrap());
            assert!(g.is_finite(), "a cell was not written");
            worst = worst.max((g - s).abs() / m.max(f64::MIN_POSITIVE));
            e2 += (g - s).powi(2);
            n2 += s * s;
        }
    }
    (worst, (e2 / n2).sqrt())
}

/// ggml's `ggml_metal_mul_mv_mma_rows_min` at the pin, and both ends of
/// the range for every kind.
#[test]
fn the_rule_is_ggmls_at_both_edges_for_every_kind() {
    for (name, _) in ALL {
        let min = match name {
            "F32" => 6,
            "BF16" => 4,
            "Q4_K" | "Q5_0" | "Q5_1" | "Q2_K" | "IQ4_NL" | "MXFP4" | "Q2_0" | "NVFP4" | "F16" => 3,
            "TQ2_0" => 5,
            "TQ1_0" | "PTQ1_0" => usize::MAX,
            "Q4_0" | "Q4_1" | "Q8_0" | "Q3_K" | "Q5_K" | "Q6_K" | "IQ1_S" | "IQ1_M" | "IQ2_XXS"
            | "IQ2_XS" | "IQ2_S" | "IQ3_XXS" | "IQ3_S" | "IQ4_XS" | "Q1_0" => 2,
            other => panic!("{other}: read its minimum from ggml's table"),
        };
        for rows in 1..=40 {
            let want = match rows {
                r if r >= min && r <= 8 => MatPath::FewRow { rt: 1 },
                r if r >= min && r <= 16 => MatPath::FewRow { rt: 2 },
                // ggml-metal has no BF16 GEMM on a GPU without bfloat.
                r if r > 8 && (name != "BF16" || has_bfloat()) => MatPath::Gemm,
                _ => MatPath::PerRow,
            };
            assert_eq!(path_for(name, 512, rows, true), want, "{name} at {rows}");
        }
    }
}

/// A row that is not a whole number of K steps falls through to the
/// kernels below and above, and so do weights on an odd byte.
#[test]
fn a_shape_the_few_row_kernels_cannot_walk_falls_through() {
    // 96 = 3 blocks of 32 and 1.5 chunks of 64.
    assert_eq!(path_for("Q4_0", 96, 16, true), MatPath::FewRow { rt: 2 });
    assert_eq!(path_for("Q8_0", 96, 8, true), MatPath::FewRow { rt: 1 });
    assert_eq!(path_for("Q8_0", 96, 9, true), MatPath::Gemm);
    assert_eq!(path_for("Q4_1", 96, 8, true), MatPath::PerRow);
    assert_eq!(path_for("Q4_1", 96, 9, true), MatPath::Gemm);
    assert_eq!(path_for("Q3_K", 512, 8, false), MatPath::PerRow);
    assert_eq!(path_for("Q3_K", 512, 9, false), MatPath::Gemm);
    // `ne00 >= 32`, and no multiple of it (`ggml_metal_op_mul_mat_use_mm`).
    for (cols, rows, want) in [
        (48, 8, MatPath::PerRow),
        (48, 9, MatPath::Gemm),
        (33, 9, MatPath::Gemm),
        (31, 9, MatPath::PerRow),
        (64, 9, MatPath::FewRow { rt: 2 }),
    ] {
        assert_eq!(path_for("F32", cols, rows, true), want, "{cols} by {rows}");
    }
}

/// Half staging starts exactly where the GEMM is the only answer, so a
/// half batch never reaches a kernel that wants f32.
#[test]
fn a_half_batch_only_ever_meets_the_gemm() {
    for rows in 1..=64 {
        let only_gemm = [32, 64, 96, 512].iter().all(|&cols| {
            // A BF16 batch is never staged half (`mul_mm_sg_f16_name`).
            ALL.iter()
                .filter(|(name, _)| *name != "BF16")
                .all(|(name, _)| path_for(name, cols, rows, true) == MatPath::Gemm)
        });
        if stages_half(rows) {
            assert!(only_gemm, "{rows} rows are staged half");
        }
    }
    assert!(!stages_half(ROWS_MAX));
    assert_eq!(stages_half(ROWS_MAX + 1), gemm_rounds_activations());
}

/// Every kind the GEMM table has is in the rule's, with a matvec to fall
/// to: a missing row would keep the GEMM at two rows.
#[test]
fn every_gemm_kind_is_in_the_rule() {
    for (name, _) in ALL {
        let (gemm, _, _) = geometry(name);
        let k = by_gemm(gemm).unwrap_or_else(|| panic!("{name} is not in the rule"));
        assert_eq!(k.name, name);
        assert!(matvec_launch_meta(name).is_some(), "{name} has no matvec");
    }
    for k in &crate::gen_kinds::KINDS {
        assert!(ALL.iter().any(|(n, _)| *n == k.name), "{}", k.name);
    }
}

/// `ggml_metal_op_mul_mat_mma_tiling` on both sides of each threshold.
#[test]
fn the_tiling_is_ggmls() {
    for (rows, steps, rt, want) in [
        (64, 64, 1, (32, 1)),
        (65, 64, 1, (16, 1)),
        (2047, 64, 1, (16, 1)),
        (2048, 64, 1, (16, 2)),
        (4096, 64, 1, (16, 4)),
        (4096, 64, 2, (16, 2)),
        (6145, 64, 1, (8, 4)),
        (6145, 64, 2, (8, 4)),
        (64, 4, 2, (4, 1)),
        (4096, 1, 2, (1, 4)),
    ] {
        assert_eq!(tiling(rows, steps, rt), want, "{rows} {steps} {rt}");
        let (nsg, nt) = want;
        assert!(smem(nsg, nt, rt) <= 16384);
    }
}

/// Every kind at 2 to 17 rows, through the kernel the rule names, within
/// f32 accumulation error of the exact product; from 17 rows the GEMM
/// within its half staging. `-- --nocapture` prints what each kernel
/// loses, forced to run where the rule would not pick it.
#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn every_kind_matches_the_exact_product_at_2_to_17_rows() {
    // Not whole tiles of weight rows, so the clamp and the store's edge run.
    let (n_rows, cols) = (77, 768);
    let mut bad = Vec::new();
    for (i, (name, dequant)) in ALL.into_iter().enumerate() {
        let (fn_name, block_bytes, block_elems) = geometry(name);
        let seed = 11 + i as u32;
        let weights = blocks(name, seed, n_rows * cols / block_elems);
        let w = dequant(&weights).expect("whole blocks");
        let l = MulMmSgLaunch {
            weights: &weights,
            rows: n_rows,
            row_bytes: cols / block_elems * block_bytes,
            fn_name,
            block_bytes,
            block_elems,
            scale: None,
        };
        let mut lines = Vec::new();
        for rows in 2..=17 {
            let x = activations(seed + 100 * rows as u32, rows * cols);
            let path = mat_path(&l, 0, rows);
            let exact = matvec_dequant(name, &weights).filter(|_| path == MatPath::PerRow);
            let w = exact.as_ref().unwrap_or(&w);
            let (worst, l2) = errors(&run(&l, &x, rows, path).unwrap(), w, &x, cols);
            let bound = if path == MatPath::Gemm {
                1.0e-3
            } else {
                1.0e-6
            };
            if worst > bound {
                bad.push(format!("{name} at {rows} rows ({path:?}): {worst:.2e}"));
            }
            // What the batch lost before the rule: the GEMM from 4 rows.
            let before = if rows >= 4 {
                MatPath::Gemm
            } else {
                MatPath::PerRow
            };
            let was = if name == "F32" {
                f64::NAN // it had no batch launch over f32 activations
            } else {
                errors(&run(&l, &x, rows, before).unwrap(), w, &x, cols).1
            };
            lines.push((rows, path, was, l2));
        }
        for (rows, path, was, l2) in lines {
            eprintln!("few-row {name:>8} {rows:>2} {path:<16?} before {was:.1e} now {l2:.1e}");
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// `GGML_FP32_TO_BF16`, read back: to nearest, ties to even.
pub(crate) fn bf16(v: &[f32]) -> Vec<f32> {
    v.iter()
        .map(|x| half::bf16::from_f32(*x).to_f32())
        .collect()
}

/// The activations as `kernel_mul_mm_f32_f32` multiplies them: half in the
/// tile, or as [`read_by_bfloat_gemm`] says with tensor units.
pub(crate) fn read_by_half_gemm(x: &[f32]) -> Vec<f32> {
    match crate::tensor_mm::has_tensor() {
        true => read_by_bfloat_gemm(x),
        false => as_half(x),
    }
}

pub(crate) fn as_half(v: &[f32]) -> Vec<f32> {
    v.iter().map(|x| half::f16::from_f32(*x).to_f32()).collect()
}

/// The activations as `kernel_mul_mm_bf16_f32` multiplies them: rounded to
/// bf16 in the tile, or, with tensor units, read in place by `matmul2d`,
/// whose relaxed precision (ggml-metal asks for it) cuts an f32 to eleven
/// significant bits. That was measured on an M5 Max: against the cut values
/// the product is within 8e-8, against the f32 ones 7e-5.
pub(crate) fn read_by_bfloat_gemm(x: &[f32]) -> Vec<f32> {
    match crate::tensor_mm::has_tensor() {
        true => x
            .iter()
            .map(|v| f32::from_bits(v.to_bits() & !0x1fff))
            .collect(),
        false => bf16(x),
    }
}

/// `kernel_mul_mm_bf16_f32`'s tiles are bfloat and an F32 weight's are
/// half, so a BF16 weight is held exactly. Without bfloat the rule sends it to
/// the f32 matvec, which holds both sides exactly.
#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn a_bf16_matrix_is_staged_as_bfloat() {
    let (n_rows, cols) = (77, 768);
    // Below half's normals, which keep fewer bits than bf16 does.
    let w: Vec<f32> = (f32_rows(&blocks("BF16", 5, n_rows * cols / 32)).unwrap())
        .iter()
        .map(|v| v / 262_144.0)
        .collect();
    let weights = crate::host_copy::bytes_of(&w);
    for rows in [17, 64, 130] {
        let x = activations(rows as u32, rows * cols);
        let (path, read) = match has_bfloat() {
            true => (MatPath::Gemm, read_by_bfloat_gemm(&x)),
            false => (MatPath::PerRow, x.clone()),
        };
        assert_eq!(path_for("BF16", cols, rows, true), path);
        let off = |name, path| {
            let (fn_name, block_bytes, block_elems) = geometry(name);
            let l = MulMmSgLaunch {
                weights,
                rows: n_rows,
                row_bytes: cols * 4,
                fn_name,
                block_bytes,
                block_elems,
                scale: None,
            };
            errors(&run(&l, &x, rows, path).unwrap(), &w, &read, cols).0
        };
        let (now, half) = (off("BF16", path), off("F32", MatPath::Gemm));
        println!("{rows} rows: {path:?} {now:.3e}, half {half:.3e}");
        assert!(now < 1e-6 && half > 1e-3, "{rows}: {now:.3e} {half:.3e}");
    }
}

/// The tilings the shape above does not reach: 1, 2 and 4 weight tiles
/// and each simdgroup count, for the three bodies and both `rt`.
#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn every_tiling_matches_the_exact_product() {
    let mut bad = Vec::new();
    for (name, dequant) in ALL
        .into_iter()
        .filter(|(n, _)| ["Q4_0", "Q8_0", "Q5_K", "Q3_K"].contains(n))
    {
        let (fn_name, block_bytes, block_elems) = geometry(name);
        for n_rows in [1, 64, 2051, 4099, 6151] {
            for cols in [256, 2048] {
                let weights = blocks(name, n_rows as u32, n_rows * cols / block_elems);
                let w = dequant(&weights).unwrap();
                let l = MulMmSgLaunch {
                    weights: &weights,
                    rows: n_rows,
                    row_bytes: cols / block_elems * block_bytes,
                    fn_name,
                    block_bytes,
                    block_elems,
                    scale: None,
                };
                for rows in [3, 13] {
                    let x = activations((n_rows + rows) as u32, rows * cols);
                    let path = mat_path(&l, 0, rows);
                    assert!(matches!(path, MatPath::FewRow { .. }));
                    let (worst, _) = errors(&run(&l, &x, rows, path).unwrap(), &w, &x, cols);
                    if worst > 1.0e-6 {
                        bad.push(format!("{name} {n_rows}x{cols} at {rows}: {worst:.2e}"));
                    }
                }
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// A launch's scale is multiplied into the finished product, once, by
/// every kernel a batch and a single row can take: bit for bit the
/// unscaled answer times the scale.
#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn every_path_multiplies_its_product_by_the_scale_once() {
    let (n_rows, cols, scale) = (77, 768, 0.7f32);
    for name in ["NVFP4", "Q8_0", "Q4_K"] {
        let (fn_name, block_bytes, block_elems) = geometry(name);
        let weights = blocks(name, 5, n_rows * cols / block_elems);
        let plain = MulMmSgLaunch {
            weights: &weights,
            rows: n_rows,
            row_bytes: cols / block_elems * block_bytes,
            fn_name,
            block_bytes,
            block_elems,
            scale: None,
        };
        let scaled = MulMmSgLaunch {
            scale: Some(scale),
            ..plain
        };
        let check = |what: &str, got: Vec<f32>, base: Vec<f32>| {
            assert!(base.iter().any(|v| *v != 0.0), "{name} {what}");
            for (g, b) in got.iter().zip(&base) {
                assert_eq!(g.to_bits(), (b * scale).to_bits(), "{name} {what}");
            }
        };
        for (rows, path) in [
            (2, MatPath::PerRow),
            (5, MatPath::FewRow { rt: 1 }),
            (12, MatPath::FewRow { rt: 2 }),
            (20, MatPath::Gemm),
        ] {
            let x = activations(rows as u32, rows * cols);
            let of = |l| run(l, &x, rows, path).unwrap();
            check(&format!("{path:?}"), of(&scaled), of(&plain));
        }
        let (kernel_src, fn_name, _, _, rows_per_tg) =
            crate::gpu::matvec_launch_meta(name).unwrap();
        let one = crate::gpu::MatvecLaunch {
            kernel_src,
            fn_name,
            block_bytes,
            block_elems,
            weights: &weights,
            rows: n_rows,
            row_bytes: plain.row_bytes,
            rows_per_tg,
            scale: None,
        };
        let two = crate::gpu::MatvecLaunch {
            scale: Some(scale),
            ..one
        };
        let x = activations(3, cols);
        let got = crate::gpu::launch_matvec_fused(&x, &[one, two]).unwrap();
        let [base, got]: [Vec<f32>; 2] = got.try_into().unwrap();
        check("matvec", got, base);
    }
}
