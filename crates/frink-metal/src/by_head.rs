//! A matrix a head: `attn_k_b` and `attn_v_b` of GLM-5.3-Flash, and the
//! grouped `attn_output_a` of DeepSeek-V4. The products are the routed
//! experts' id kernels, every head an expert every token takes.
//!
//! ggml-metal has these matrices in one tensor of three dimensions and takes
//! its plain `kernel_mul_mm`, so a kind's GEMM here ([`gemm_fn`]) rounds what
//! its plain product rounds and not what its experts' does. With tensor units
//! that is the weights alone, and the product's precision is relaxed.

use std::collections::HashMap;
use std::sync::LazyLock;

use objc2::runtime::ProtocolObject;
use objc2_metal::MTLBuffer;

use crate::gpu::{
    mm_id_tiles, moe_packed_mul_mv_id_supported, moe_x_stride, MetalError,
    K_QUANT_MUL_MM_SG_KERNEL_SRC,
};
use crate::moe_matmul::{encode_id_product, Feed, IdPlane, IdSlots};

type Buffer = ProtocolObject<dyn MTLBuffer>;

/// A matrix a head, side by side: `[heads][rows][cols]`.
pub struct HeadsMetal<'a> {
    pub weights: &'a [u8],
    pub kind: &'static str,
    pub heads: usize,
    /// Rows of one head's.
    pub rows: usize,
    /// What each head's product is multiplied by.
    pub scales: Option<&'a [f32]>,
}

impl HeadsMetal<'_> {
    pub(crate) fn stride(&self) -> usize {
        self.weights.len() / self.heads
    }

    fn row_bytes(&self) -> usize {
        self.stride() / self.rows
    }

    fn cols(&self) -> usize {
        moe_x_stride(self.row_bytes(), self.kind).map_or(0, |c| c as usize)
    }

    /// Whether the plane is `heads` matrices of `rows` by `cols` of a kind
    /// both id kernels have.
    pub(crate) fn fits(&self, heads: usize, rows: usize, cols: usize) -> bool {
        self.heads == heads
            && heads > 0
            && self.rows == rows
            && rows > 0
            && self.weights.len() == heads * rows * self.row_bytes()
            && self.cols() == cols
            && self.scales.is_none_or(|s| s.len() == heads)
            && moe_packed_mul_mv_id_supported(self.kind, self.kind, self.kind)
            && gemm_fn(self.kind).is_some()
    }
}

const PLAIN: &str = "_mul_mm_sg";
const BY_HEAD: &str = "_mul_mm_by_head";

/// The plain product's entries in `src`, each its name before [`PLAIN`]
/// and its body's arguments.
fn plain_entries(src: &str) -> impl Iterator<Item = (&str, &str)> {
    src.lines().filter_map(|line| {
        let entry = line.strip_prefix("MUL_MM_SG_ENTRY(")?.strip_suffix(')')?;
        let (name, body) = entry.split_once(", ")?;
        Some((name.strip_suffix(PLAIN)?, body))
    })
}

/// An entry for each plain product of the GEMM unit `src`, on the tile type
/// of that one, whatever the kind's experts are staged in.
pub(crate) fn gemm_entries(src: &str) -> String {
    let entry = |(name, body): (&str, &str)| {
        let tile = if body.contains(", ") { "" } else { ", half" };
        format!("MUL_MM_ID_ENTRY({name}{BY_HEAD}, {body}{tile}, float, true)\n")
    };
    plain_entries(src).map(entry).collect()
}

/// The entry of a matrix a head whose weights are of `kind`.
pub(crate) fn gemm_fn(kind: &str) -> Option<&'static str> {
    static NAMES: LazyLock<HashMap<&str, &str>> = LazyLock::new(|| {
        let src: &'static str = *K_QUANT_MUL_MM_SG_KERNEL_SRC;
        let named = |line: &'static str| {
            let (name, _) = line.strip_prefix("MUL_MM_ID_ENTRY(")?.split_once(", ")?;
            Some((name.strip_suffix(BY_HEAD)?, name))
        };
        src.lines().filter_map(named).collect()
    });
    let plain = crate::few_row::gemm_of(kind)?;
    NAMES.get(plain.strip_suffix(PLAIN)?).copied()
}

/// Where every token's slot of every head is listed, `u32`s and `i32`s:
/// `ids` and `lists` `[n][heads]`, `tiles` `mm_id_tpe_words(n * heads, heads)`.
#[derive(Clone, Copy)]
pub(crate) struct HeadSlots<'b> {
    pub ids: &'b Buffer,
    pub tiles: &'b Buffer,
    pub lists: &'b Buffer,
}

impl HeadSlots<'_> {
    /// Fills them for `n` tokens, before the command buffer is committed.
    pub(crate) fn write(&self, n: usize, heads: usize) {
        let (ids, tiles, lists) = head_slots(n, heads);
        crate::host_copy::write(self.ids, &ids);
        crate::host_copy::write(self.tiles, &tiles);
        crate::host_copy::write(self.lists, &lists);
    }
}

/// `out[t][h] = w[h] · x[t][h]` for `n` tokens, over the slots
/// [`HeadSlots::write`] wrote.
pub(crate) fn encode_by_head(
    encoder: &crate::bind::Enc,
    dev: &crate::bind::Dev,
    w: &HeadsMetal<'_>,
    bound: &crate::gpu::ResidentWeightBuffer,
    [x, out]: [&Buffer; 2],
    s: HeadSlots<'_>,
    n: usize,
) -> Result<(), MetalError> {
    let plane = IdPlane {
        kind: w.kind,
        w: bound,
        stride: w.stride(),
        row_bytes: w.row_bytes(),
        rows: w.rows,
        n: w.heads,
        scales: w.scales,
        x_per_slot: true,
    };
    let feed = match crate::few_row::plane_takes_gemm(w.kind, w.cols(), n) {
        true => Feed::GemmByHead(x),
        false => Feed::PerSlot(x),
    };
    let slots = IdSlots {
        n_tokens: n,
        top_k: w.heads,
        ids: crate::moe_ids::IdsBinding::whole(s.ids),
        tiles: s.tiles,
        lists: s.lists,
    };
    encode_id_product(encoder, dev, &plane, feed, out, &slots)
}

/// The slots of a product by head: token `t`'s slot `h` is head `h`, and
/// the GEMM lists each head's slots as `moe_mm_id_map0` does an expert's.
/// Each slot's head, the GEMM's tiles, and each head's slots.
pub(crate) fn head_slots(n: usize, heads: usize) -> (Vec<i32>, Vec<u32>, Vec<i32>) {
    let ids = (0..n).flat_map(|_| 0..heads as i32).collect();
    let tiles = mm_id_tiles(&vec![n as u32; heads]);
    let lists = (0..heads)
        .flat_map(|h| (0..n).map(move |t| (t * heads + h) as i32))
        .collect();
    (ids, tiles, lists)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bind::testing::{buf, noise, read, run};
    use crate::gpu::{mm_id_tpe_words, resident_weight_buffer, MulMmSgLaunch};

    /// Every plain product has its twin, on the same tile type: MXFP4's
    /// experts are staged as bfloat, and a matrix a head as half.
    #[test]
    fn each_plain_product_has_an_entry_by_head() {
        let entries = gemm_entries(
            "MUL_MM_SG_ENTRY(a_mul_mm_sg, A)\nMUL_MM_SG_ENTRY(b_mul_mm_sg, B, FRINK_BFLOAT)\n",
        );
        assert_eq!(
            entries,
            "MUL_MM_ID_ENTRY(a_mul_mm_by_head, A, half, float, true)\n\
             MUL_MM_ID_ENTRY(b_mul_mm_by_head, B, FRINK_BFLOAT, float, true)\n"
        );
        for (kind, name) in [
            ("F32", "f32_mul_mm_by_head"),
            ("BF16", "f32_bf16_mul_mm_by_head"),
            ("Q8_0", "q8_0_mul_mm_by_head"),
            ("MXFP4", "mxfp4_mul_mm_by_head"),
            ("NVFP4", "nvfp4_mul_mm_by_head"),
        ] {
            assert_eq!(gemm_fn(kind), Some(name));
        }
        assert_eq!(gemm_fn("F64"), None);
    }

    /// ggml-metal multiplies a matrix a head with its plain kernel, so each
    /// head's product is that of its matrix alone, bit for bit.
    ///
    /// Sabotage: with tensor units, `half` for `float` or `false` for
    /// `true` in `gemm_entries`; red.
    #[test]
    #[ignore = "needs Metal"]
    fn a_head_is_multiplied_as_a_plain_matrix() {
        let (heads, rows, cols) = (3usize, 70usize, 96usize);
        let w = noise(heads * rows * cols, 41, 1.0);
        let mut q8 = Vec::new();
        frink_quant::encode_row_q8_0(&w, &mut q8).unwrap();
        // An exponent and 32 nibbles a block.
        let mxfp4: Vec<u8> = (0..heads * rows * cols / 32 * 17)
            .map(|i| match i % 17 {
                0 => 124 + (i / 17 % 5) as u8,
                _ => (i * 73 % 251) as u8,
            })
            .collect();
        let plain = crate::host_copy::bytes_of(&w);
        for (kind, weights, block_bytes, block_elems) in [
            ("F32", plain, 4, 1),
            ("BF16", plain, 4, 1),
            ("Q8_0", &q8, 34, 32),
            ("MXFP4", &mxfp4, 17, 32),
        ] {
            // Half of a tile of tokens, a whole one, and more.
            for n in [20usize, 32, 45] {
                if !crate::few_row::plane_takes_gemm(kind, cols, n) {
                    continue;
                }
                let plane = HeadsMetal {
                    weights,
                    kind,
                    heads,
                    rows,
                    scales: None,
                };
                assert!(plane.fits(heads, rows, cols), "{kind}");
                let x = noise(n * heads * cols, 42, 1.0);
                let (mut together, mut alone) = (None, Vec::new());
                run(|enc, dev| {
                    let bound = resident_weight_buffer(dev, weights).unwrap();
                    let words = |len: usize| buf(dev, &vec![0.0; len]);
                    let (ids, lists) = (words(n * heads), words(n * heads));
                    let tiles = words(mm_id_tpe_words(n * heads, heads));
                    let slots = HeadSlots {
                        ids: &ids,
                        tiles: &tiles,
                        lists: &lists,
                    };
                    slots.write(n, heads);
                    let (xb, out) = (buf(dev, &x), words(n * heads * rows));
                    encode_by_head(enc, dev, &plane, &bound, [&xb, &out], slots, n).unwrap();
                    together = Some(out);
                    for h in 0..heads {
                        let one = MulMmSgLaunch {
                            weights: &weights[h * plane.stride()..][..plane.stride()],
                            rows,
                            row_bytes: plane.row_bytes(),
                            fn_name: crate::few_row::gemm_of(kind).unwrap(),
                            block_bytes,
                            block_elems,
                            scale: None,
                        };
                        let its: Vec<f32> = (0..n)
                            .flat_map(|t| &x[(t * heads + h) * cols..][..cols])
                            .copied()
                            .collect();
                        let out = words(n * rows);
                        let xb = buf(dev, &its);
                        crate::gdn_prefill::encode_gemm(enc, dev, &one, &xb, &out, n).unwrap();
                        alone.push(out);
                    }
                });
                let got = read(&together.unwrap(), n * heads * rows);
                for (h, alone) in alone.iter().enumerate() {
                    let want = read(alone, n * rows);
                    assert!(want.iter().all(|v| v.is_finite() && *v != 9.0));
                    assert!(want.iter().any(|v| *v != 0.0), "{kind}");
                    for (i, w) in want.iter().enumerate() {
                        let g = got[(i / rows * heads + h) * rows + i % rows];
                        assert_eq!(g.to_bits(), w.to_bits(), "{kind}, {n} tokens, {h}: {g} {w}");
                    }
                }
            }
        }
    }
}
