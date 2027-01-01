//! A GEMM cut along its activation rows gives the bits of the whole one.
//!
//! An attention inside a prompt multiplies `queries` rows by the keys and
//! then by the values, and its scores are `queries x heads x keys`. Cutting
//! the queries bounds that, and only counts as the same product if nothing
//! in it depends on the rows beside it.

use crate::gpu::*;

fn noise(seed: u32, n: usize) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect()
}

/// `x · wᵀ` through the GEMM's own tiles, `cut` rows of `x` at a time.
fn product(w: &[f32], x: &[f32], rows: usize, cols: usize, cut: usize) -> Vec<f32> {
    let shared = shared_metal().unwrap();
    let dev = &shared.device;
    let weights = ResidentWeightBuffer::computed(crate::host_copy::upload(dev, w).unwrap(), 0);
    let l = f32_mul_mm_sg_launch(w, rows, cols, false).unwrap();
    let mut out = Vec::new();
    for part in x.chunks(cut * cols) {
        let n = part.len() / cols;
        let from = crate::host_copy::upload(dev, part).unwrap();
        let to = crate::host_copy::upload(dev, &vec![0f32; n * rows]).unwrap();
        let cmd = shared.queue.commandBuffer().unwrap();
        let enc = cmd.computeCommandEncoder().unwrap();
        encode_gemm_tiles(&enc, dev, &l, &weights, &from, &to, n).unwrap();
        enc.endEncoding();
        cmd.commit();
        crate::dispatch::wait_counted(&cmd);
        out.extend(crate::host_copy::read::<f32>(&to, n * rows));
    }
    out
}

/// `(rows, cols)`: the keys by a head's width, then a head's width by the
/// keys, at key counts that fill no tile and that do.
const SHAPES: [(usize, usize); 6] = [
    (45, 128),
    (256, 128),
    (700, 256),
    (128, 256),
    (128, 768),
    (256, 512),
];

/// The cuts are below the tensor arm's tile of 128 rows as well as at it.
///
/// Sabotage: let a slice pick its kernel by its own rows
/// (`encode_mul_mm_sg`); a last slice of 8 or 4 rows goes to another one
/// and the test is red.
#[test]
#[ignore = "requires Metal GPU"]
fn a_batch_cut_along_its_rows_has_the_bits_of_the_whole_one() {
    let mut other = Vec::new();
    for (rows, cols) in SHAPES {
        let w = noise(7, rows * cols);
        for batch in [40, 100, 129, 200, 300, 512] {
            let x = noise(11 + batch as u32, batch * cols);
            let whole = product(&w, &x, rows, cols, batch);
            for cut in [32, 64, 96, crate::tensor_mm::mm_tile().0] {
                let sliced = product(&w, &x, rows, cols, cut);
                let n = whole
                    .iter()
                    .zip(&sliced)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                if n > 0 {
                    other.push((rows, cols, batch, cut, n));
                }
            }
        }
    }
    assert!(
        other.is_empty(),
        "tile {:?}: {other:?}",
        crate::tensor_mm::mm_tile()
    );
}

/// Keys as a cache holds them, `[position][head][width]` in half, are read
/// where they lie: a head's row is one block of the position's. The bits
/// are those of the head's keys copied out in f32, so nothing is rounded
/// by the copy and nothing is read from the head beside it.
///
/// Sabotage: drop `x`'s offset in `encode_gemm_tiles_at`; red.
#[test]
#[ignore = "requires Metal GPU"]
fn a_heads_keys_are_multiplied_where_the_cache_holds_them() {
    let (heads, width, keys, queries) = (3usize, 128usize, 77usize, 40usize);
    let cache: Vec<half::f16> = noise(3, keys * heads * width)
        .into_iter()
        .map(half::f16::from_f32)
        .collect();
    let x = noise(5, heads * queries * width);
    let shared = shared_metal().unwrap();
    let dev = &shared.device;
    let k = crate::host_copy::upload(dev, &cache).unwrap();
    let from = crate::host_copy::upload(dev, &x).unwrap();
    let to = crate::host_copy::upload(dev, &vec![f32::NAN; heads * queries * keys]).unwrap();
    let cmd = shared.queue.commandBuffer().unwrap();
    let enc = cmd.computeCommandEncoder().unwrap();
    for h in 0..heads {
        let l = MulMmSgLaunch {
            weights: crate::host_copy::bytes_of(&cache),
            rows: keys,
            row_bytes: heads * width * 2,
            fn_name: "f16_mul_mm_sg",
            block_bytes: heads * width * 2,
            block_elems: width,
            scale: None,
        };
        let w = ResidentWeightBuffer::computed(k.clone(), h * width * 2);
        let (q, s) = (
            crate::attn::RowsAt::after_f32(&from, h * queries * width),
            crate::attn::RowsAt::after_f32(&to, h * queries * keys),
        );
        encode_gemm_tiles_at(&enc, dev, &l, &w, q, s, queries).unwrap();
    }
    enc.endEncoding();
    cmd.commit();
    crate::dispatch::wait_counted(&cmd);
    let got = crate::host_copy::read::<f32>(&to, heads * queries * keys);
    for h in 0..heads {
        let own: Vec<f32> = (0..keys)
            .flat_map(|p| &cache[(p * heads + h) * width..][..width])
            .map(|v| v.to_f32())
            .collect();
        let q = &x[h * queries * width..][..queries * width];
        let want = product(&own, q, keys, width, queries);
        let have = &got[h * queries * keys..][..queries * keys];
        assert!(want.iter().any(|v| *v != 0.0));
        for (i, (g, w)) in have.iter().zip(&want).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "head {h}, cell {i}: {g} for {w}");
        }
    }
}
