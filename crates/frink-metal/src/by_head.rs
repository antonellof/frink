//! A matrix a head: `attn_k_b` and `attn_v_b` of GLM-5.3-Flash, and the
//! grouped `attn_output_a` of DeepSeek-V4. The products are the routed
//! experts' id kernels, every head an expert every token takes.

use objc2::runtime::ProtocolObject;
use objc2_metal::MTLBuffer;

use crate::gpu::{
    mm_id_tiles, moe_packed_mul_mv_id_supported, moe_x_stride, mul_mm_id_meta, MetalError,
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
            && mul_mm_id_meta(self.kind).is_some()
    }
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
        true => Feed::GemmF32(x),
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
