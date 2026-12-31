//! The routed rule against ggml's at each edge (no device), and both of
//! a kind's id kernels against the exact product (`--ignored`).

use super::*;
use crate::few_row::tests::{activations, bf16, blocks, errors, geometry, ALL};
use crate::gpu::{mm_id_tiles, moe_packed_mul_mv_id_supported, moe_packed_resident, shared_metal};
use crate::tensor_mm::has_bfloat;
use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue};

/// Every kind an expert plane is packed in with id kernels.
fn kinds() -> impl Iterator<Item = (&'static str, crate::few_row::tests::Dequant)> {
    ALL.into_iter()
        .filter(|(n, _)| !["F32", "PTQ1_0"].contains(n))
}

/// `ggml_metal_op_mul_mat_id_use_mm` at the pin, one step either side of
/// each of its three limits.
#[test]
fn the_routed_rule_is_ggmls_at_every_edge() {
    let op = |tokens, experts| IdOp { tokens, experts };
    for (cols, o, want) in [
        (64, op(32, 8), IdPath::Gemm),
        (64, op(31, 8), IdPath::PerSlot),
        (63, op(32, 8), IdPath::PerSlot),
        (32, op(512, 8), IdPath::PerSlot),
        (64, op(32, 1024), IdPath::Gemm),
        (64, op(32, 1025), IdPath::PerSlot),
        (4096, op(1, 8), IdPath::PerSlot),
        (4096, op(512, 64), IdPath::Gemm),
    ] {
        assert_eq!(id_path("MXFP4", cols, o), want, "{cols} columns, {o:?}");
    }
    // ggml-metal takes no BF16 operand on a GPU without bfloat.
    let bf16 = match has_bfloat() {
        true => IdPath::Gemm,
        false => IdPath::PerSlot,
    };
    assert_eq!(id_path("BF16", 64, op(32, 8)), bf16);
}

/// Whichever kernel the rule names, a kind that has one has the other:
/// a layer cannot start failing at 32 tokens.
#[test]
fn every_kind_has_the_kernels_on_both_sides_of_the_rule() {
    for (name, _) in kinds() {
        assert!(moe_packed_mul_mv_id_supported(name, name, name), "{name}");
        let (_, bytes, elems) = mul_mm_id_meta(name).unwrap_or_else(|| panic!("{name}"));
        assert_eq!((bytes, elems), (geometry(name).1, geometry(name).2));
        // Half activations only where ggml-metal's tile is half.
        let bfloat = ["BF16", "MXFP4", "NVFP4"].contains(&name);
        assert_eq!(mul_mm_id_f16_meta(name).is_none(), bfloat, "{name}");
    }
}

struct Layer {
    weights: Vec<u8>,
    name: &'static str,
    n_experts: usize,
    rows: usize,
    cols: usize,
    /// One plane's, a value an expert.
    scales: Option<(Plane, Vec<f32>)>,
}

impl Layer {
    /// All three planes are the one matrix, so `rows` is both widths of
    /// the pack the plane under test reads.
    fn packed(&self, plane: Plane) -> MoePackedQ4<'_> {
        let (_, bb, be) = geometry(self.name);
        let row_bytes = self.cols / be * bb;
        let stride = self.rows * row_bytes;
        let (ffn_rows, hidden_rows) = match plane {
            Plane::Down => (self.cols, self.rows),
            _ => (self.rows, self.cols),
        };
        let scales = |of: Plane| match &self.scales {
            Some((p, s)) if *p == of => Some(s.as_slice()),
            _ => None,
        };
        MoePackedQ4 {
            gate: self.weights[..].into(),
            up: self.weights[..].into(),
            down: self.weights[..].into(),
            gate_stride: stride,
            up_stride: stride,
            down_stride: stride,
            n_experts: self.n_experts,
            ffn_rows,
            hidden_rows,
            gate_row_bytes: row_bytes,
            up_row_bytes: row_bytes,
            down_row_bytes: row_bytes,
            gate_kind: self.name,
            up_kind: self.name,
            down_kind: self.name,
            scales: crate::gpu::PlaneScales {
                gate: scales(Plane::Gate),
                up: scales(Plane::Up),
                down: scales(Plane::Down),
            },
        }
    }
}

/// `plane` over `n_tokens` tokens on `path`, read back a row a slot.
fn run(l: &Layer, plane: Plane, path: IdPath, x: &[f32], ids: &[i32], top_k: usize) -> Vec<f32> {
    let shared = shared_metal().unwrap();
    let device = &shared.device;
    let packed = l.packed(plane);
    let bound = moe_packed_resident(device, &packed).unwrap();
    let n_tokens = ids.len() / top_k;
    let per: Vec<Vec<u32>> = (0..l.n_experts)
        .map(|e| {
            (0..ids.len() as u32)
                .filter(|&s| ids[s as usize] as usize == e)
                .collect()
        })
        .collect();
    let counts: Vec<u32> = per.iter().map(|p| p.len() as u32).collect();
    let mut lists = vec![0u32; l.n_experts * n_tokens];
    for (row, list) in lists.chunks_exact_mut(n_tokens).zip(&per) {
        row[..list.len()].copy_from_slice(list);
    }
    let up = |v: &[u32]| crate::moe_slot_map::upload_u32(device, v).unwrap();
    let (tiles, lists) = (up(&mm_id_tiles(&counts)), up(&lists));
    let ids_u: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
    let ids_buf = up(&ids_u);
    let x = crate::attn::upload_f32(device, x).unwrap();
    // Poisoned, so a slot no kernel stores cannot pass as a zero.
    let out = crate::attn::upload_f32(device, &vec![f32::NAN; ids.len() * l.rows]).unwrap();
    let slots = IdSlots {
        n_tokens,
        top_k,
        ids: IdsBinding::whole(&ids_buf),
        tiles: &tiles,
        lists: &lists,
    };
    let feed = match path {
        IdPath::Gemm => Feed::GemmF32(&x),
        IdPath::PerSlot => Feed::PerSlot(&x),
    };
    let cmd = shared.queue.commandBuffer().unwrap();
    let enc = cmd.computeCommandEncoder().unwrap();
    encode_id_plane(&enc, device, &packed, &bound, plane, feed, &out, &slots).unwrap();
    enc.endEncoding();
    cmd.commit();
    crate::dispatch::wait_counted(&cmd);
    crate::elem::tests::read_f32(&out, ids.len() * l.rows)
}

/// Every kind on both sides of 32 tokens and of 64 columns, through the
/// kernel the rule names: the matvec within f32 accumulation error of the
/// exact product, the GEMM within its half staging. Prints what the GEMM,
/// which ran at every shape before #909, loses at the same one.
#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn every_kind_matches_the_exact_product_on_both_sides_of_the_rule() {
    let (n_experts, rows, top_k) = (5, 70, 2);
    let mut bad = Vec::new();
    let mut seen = [0usize; 2];
    let mut keep = Vec::new();
    for (i, (name, dequant)) in kinds().enumerate() {
        let (_, _, be) = geometry(name);
        for cols in [32, 64, 256].into_iter().filter(|c| c % be == 0) {
            let seed = 31 + i as u32;
            let layer = Layer {
                weights: blocks(name, seed, n_experts * rows * cols / be),
                name,
                n_experts,
                rows,
                cols,
                scales: None,
            };
            // The batch's dequant and the matvec's differ for Q4_K and
            // Q4_1 where `d / 16` leaves half's normals.
            let batch_w = dequant(&layer.weights).unwrap();
            let exact_w = crate::few_row::tests::matvec_dequant(name, &layer.weights)
                .unwrap_or_else(|| batch_w.clone());
            for n_tokens in [2, 8, 31, 32, 45] {
                let ids: Vec<i32> = (0..n_tokens * top_k)
                    .map(|s| ((s / top_k + 3 * (s % top_k)) % n_experts) as i32)
                    .collect();
                for plane in [Plane::Gate, Plane::Up, Plane::Down] {
                    let n_x = if plane == Plane::Down {
                        ids.len()
                    } else {
                        n_tokens
                    };
                    let x = activations(seed + n_tokens as u32, n_x * cols);
                    let op = IdOp {
                        tokens: n_tokens,
                        experts: n_experts,
                    };
                    let error = |path: IdPath| -> (f64, f64) {
                        let w = match path {
                            IdPath::Gemm => &batch_w,
                            IdPath::PerSlot => &exact_w,
                        };
                        let got = run(&layer, plane, path, &x, &ids, top_k);
                        let per_expert = rows * cols;
                        let (mut worst, mut e2) = (0f64, 0f64);
                        for (s, got) in got.chunks_exact(rows).enumerate() {
                            let e = ids[s] as usize;
                            let r = if plane == Plane::Down { s } else { s / top_k };
                            let (m, l2) = errors(
                                got,
                                &w[e * per_expert..(e + 1) * per_expert],
                                &x[r * cols..(r + 1) * cols],
                                cols,
                            );
                            worst = worst.max(m);
                            e2 += l2 * l2;
                        }
                        (worst, (e2 / ids.len() as f64).sqrt())
                    };
                    let path = id_path(name, cols, op);
                    seen[usize::from(path == IdPath::Gemm)] += 1;
                    let (worst, now) = error(path);
                    let (_, was) = error(IdPath::Gemm);
                    let bound = match path {
                        IdPath::Gemm => 1.5e-3,
                        IdPath::PerSlot => 1.0e-6,
                    };
                    if worst > bound {
                        bad.push(format!(
                            "{name} {plane:?} {cols} columns {n_tokens} tokens ({path:?}): {worst:.2e}"
                        ));
                    }
                    eprintln!(
                        "routed {name:>8} {plane:?} {cols} {n_tokens} {path:?} before {was:.1e} now {now:.1e}"
                    );
                }
            }
            // The plane cache keys on the address, so no two may share one.
            keep.push(layer);
        }
    }
    assert!(seen[0] > 0 && seen[1] > 0, "one side was never run");
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// A scaled plane's slot is multiplied by its own expert's scale on both
/// sides of the rule, bit for bit the unscaled answer times it.
#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn every_slot_is_multiplied_by_its_experts_scale() {
    let (rows, cols, n_tokens, top_k) = (70, 64, 33, 2);
    let scales = [0.5f32, 1.25, 0.7, 3.0, 0.9];
    let n_experts = scales.len();
    let ids: Vec<i32> = (0..n_tokens * top_k)
        .map(|s| ((s / top_k + 3 * (s % top_k)) % n_experts) as i32)
        .collect();
    let mut keep = Vec::new();
    for plane in [Plane::Gate, Plane::Up, Plane::Down] {
        let mut layer = Layer {
            weights: blocks("NVFP4", 9, n_experts * rows * cols / 64),
            name: "NVFP4",
            n_experts,
            rows,
            cols,
            scales: None,
        };
        let n_x = if plane == Plane::Down {
            ids.len()
        } else {
            n_tokens
        };
        let x = activations(4, n_x * cols);
        for path in [IdPath::Gemm, IdPath::PerSlot] {
            layer.scales = None;
            let base = run(&layer, plane, path, &x, &ids, top_k);
            layer.scales = Some((plane, scales.to_vec()));
            let got = run(&layer, plane, path, &x, &ids, top_k);
            for (at, (g, b)) in got.iter().zip(&base).enumerate() {
                let want = b * scales[ids[at / rows] as usize];
                assert_eq!(g.to_bits(), want.to_bits(), "{plane:?} {path:?} {at}");
            }
        }
        keep.push(layer);
    }
}

/// `kernel_mul_mm_id_mxfp4_f32`, `_nvfp4_f32` and `_bf16_f32`, and their tensor forms,
/// stage both sides as bfloat where the device has it (`mul_mm.metal`,
/// `mul_mm_tensor.metal`): the answer is the f32 sum over operands rounded
/// to bf16, whose products are exact. Half tiles are 1e-3 from it.
///
/// Where it has none, MXFP4 and NVFP4 experts are on half tiles there too, and
/// BF16 ones not on Metal: here they go slot by slot, in f32.
#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn bf16_mxfp4_and_nvfp4_experts_are_staged_as_ggml_metals() {
    let (n_experts, rows, cols, top_k, n_tokens) = (5, 70, 256, 2, 45);
    // Every kind is measured before any is judged.
    let mut far = Vec::new();
    for (name, dequant) in kinds().filter(|(name, _)| mul_mm_id_f16_meta(name).is_none()) {
        let (_, _, be) = geometry(name);
        let layer = Layer {
            weights: blocks(name, 77, n_experts * rows * cols / be),
            name,
            n_experts,
            rows,
            cols,
            scales: None,
        };
        // What each side holds of a value: weights, then activations.
        let half = |v: &[f32]| -> Vec<f32> {
            v.iter().map(|v| half::f16::from_f32(*v).to_f32()).collect()
        };
        let (path, w_held, x_held): (_, &dyn Fn(&[f32]) -> Vec<f32>, &dyn Fn(&[f32]) -> Vec<f32>) =
            match (has_bfloat(), name) {
                (true, _) => (IdPath::Gemm, &bf16, &bf16),
                (false, "BF16") => (IdPath::PerSlot, &<[f32]>::to_vec, &<[f32]>::to_vec),
                (false, _) => (IdPath::Gemm, &half, &half),
            };
        let op = IdOp {
            tokens: n_tokens,
            experts: n_experts,
        };
        assert_eq!(id_path(name, cols, op), path, "{name}");
        let w = w_held(&dequant(&layer.weights).unwrap());
        let ids: Vec<i32> = (0..n_tokens * top_k)
            .map(|s| ((s / top_k + 3 * (s % top_k)) % n_experts) as i32)
            .collect();
        for plane in [Plane::Gate, Plane::Down] {
            let per_slot = plane == Plane::Down;
            let n_x = if per_slot { ids.len() } else { n_tokens };
            let x = activations(78, n_x * cols);
            let got = run(&layer, plane, path, &x, &ids, top_k);
            let x = x_held(&x);
            let mut worst = 0f64;
            for (s, got) in got.chunks_exact(rows).enumerate() {
                let e = ids[s] as usize * rows * cols;
                let r = if per_slot { s } else { s / top_k };
                let (w, x) = (&w[e..e + rows * cols], &x[r * cols..(r + 1) * cols]);
                worst = worst.max(errors(got, w, x, cols).0);
            }
            println!("{name} {plane:?} {path:?}: worst {worst:.3e}");
            far.push((name, plane, worst));
        }
    }
    assert!(far.len() == 6 && far.iter().all(|f| f.2 < 1e-6), "{far:?}");
}
