//! The q8_0 host K/V store: ggml's `block_q8_0` rows, written behind
//! llama.cpp's attention rotation (#535).
//!
//! # What llama.cpp does with `-ctk q8_0`
//!
//! Three things, all followed here (ADR 0009):
//!
//! - **The rows are `block_q8_0`.** `ggml_set_rows` quantizes each K and
//!   V row with the CPU type's `from_float` (`quantize_row_q8_0`, the
//!   host ISA's form, `ggml-cpu/ops.cpp`), which is
//!   [`frink_quant::quantize_activations_q8`]: 32 elements to one f16
//!   scale and 32 int8.
//! - **K and V are rotated before they are stored.** A quantized cache
//!   turns on llama.cpp's attention rotation (`llama-kv-cache.cpp`, the
//!   `attn_rot_k` / `attn_rot_v` block, default on, off under
//!   `LLAMA_ATTN_ROT_DISABLE`): an orthonormal Walsh-Hadamard transform
//!   over each `n_rot` slice of a head. `build_attn` rotates Q and K by
//!   `n_rot_k` ([`attn_rot_k`]) and V by `n_rot_v` ([`attn_rot_v`])
//!   before the cache write, and rotates the attention output back by
//!   `n_rot_v` after it (`llama-graph.cpp`, `llama_mul_mat_hadamard`).
//!   On the CPU that matmul is `ggml_compute_forward_fwht`
//!   ([`fwht_rows`]). The rotation spreads an outlier channel over the
//!   block so its absmax does not flatten the other 31.
//! - **The attention is the one-chunk flash kernel.** Quantized K never
//!   takes the tiled or the split-KV path (both need an f16 or f32 K),
//!   so every query row, prompt or decode, is
//!   `ggml_compute_forward_flash_attn_ext_f16_one_chunk`: Q rounded to
//!   `q8_0`, the K·Q dot `ggml_vec_dot_q8_0_q8_0`, V widened by
//!   `dequantize_row_q8_0` and accumulated with `ggml_vec_mad_f32`
//!   ([`crate::attention::ggml_fa`]).
//!
//! The rotation belongs to the store: [`Q8Buf`] rotates what it is
//! given before it quantizes, and a reader that widens rows back to f32
//! ([`Q8Rows::copy_to_f32`]) rotates them back, which is what
//! llama.cpp's K shift does with a quantized cache (`llama-kv-cache.cpp`,
//! "rotate back"). The attention kernel instead reads the blocks as they
//! are and rotates Q to meet them.

use frink_quant::{quantize_activations_q8, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS};
use half::f16;
use std::ops::Range;

/// One `block_q8_0`: the f16 scale, little-endian, then 32 int8.
pub type BlockQ8 = [u8; Q8_0_BLOCK_BYTES];

/// Whether llama.cpp's `LLAMA_ATTN_ROT_DISABLE` turns the rotation off
/// for this process (read once, as llama.cpp reads it once per cache).
fn rotation_disabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| {
        std::env::var("LLAMA_ATTN_ROT_DISABLE")
            .ok()
            .and_then(|v| v.trim().parse::<i64>().ok())
            .is_some_and(|v| v != 0)
    })
}

/// llama.cpp's `n_rot_k` for a quantized K cache whose every layer has
/// K heads `head_dim` wide: 0 (no rotation) unless the width is a
/// multiple of 64, else the largest power of two from 64 up that divides
/// it (`llama-kv-cache.cpp`, `while (n_embd_head_k_all % (2*n_rot_k) == 0)`).
/// A model whose layers differ in width is not rotated at all there
/// (`n_embd_head_k_all` is -1); the generic decoder's layers share one
/// head width, and the dedicated engines have no q8_0 store.
pub fn attn_rot_k(head_dim: usize) -> usize {
    if rotation_disabled() {
        return 0;
    }
    rotation_block(head_dim)
}

/// The Hadamard block a cache of `head_dim`-wide heads is rotated by
/// when it is rotated: the loop [`attn_rot_k`] describes, 0 where it
/// finds none. DeepSeek-V4's indexer cache rotates whatever its type.
pub fn rotation_block(head_dim: usize) -> usize {
    if head_dim == 0 || !head_dim.is_multiple_of(64) {
        return 0;
    }
    let mut n = 64;
    while head_dim.is_multiple_of(2 * n) {
        n *= 2;
    }
    n
}

/// llama.cpp's `n_rot_v`: 64 when the V head is a multiple of 64 wide,
/// else no rotation. Upstream keeps it at 64 on purpose ("using smaller
/// rotation matrices for V seems beneficial").
pub fn attn_rot_v(v_head_dim: usize) -> usize {
    if rotation_disabled() || v_head_dim == 0 || !v_head_dim.is_multiple_of(64) {
        return 0;
    }
    64
}

/// `(n_rot_k, n_rot_v)` for a cache of K heads `head_dim` and V heads
/// `v_head_dim` wide, in a model whose every layer has those widths.
pub fn attn_rotations(head_dim: usize, v_head_dim: usize) -> (usize, usize) {
    (attn_rot_k(head_dim), attn_rot_v(v_head_dim))
}

/// `ggml_compute_forward_fwht` on every `n`-wide row of `x`: each element
/// scaled by `1/sqrtf(n)` first, then the butterflies, `len` = 1, 2, 4,
/// ... with `u + v` and `u - v`. ggml's SIMD passes compute `u - v` as
/// `fma(v, -1, u)`, which is the same single rounding, so the scalar form
/// is every ISA's. The transform is its own inverse up to that rounding
/// (`H*H = I`). `n == 0` is the identity.
pub fn fwht_rows(x: &mut [f32], n: usize) {
    if n == 0 {
        return;
    }
    assert!(n.is_power_of_two(), "fwht: n = {n} is not a power of two");
    assert!(
        x.len().is_multiple_of(n),
        "fwht: {} elements are not whole rows of {n}",
        x.len()
    );
    let scale = 1.0 / (n as f32).sqrt();
    for row in x.chunks_exact_mut(n) {
        for v in row.iter_mut() {
            *v *= scale;
        }
        let mut len = 1;
        while len < n {
            for i in (0..n).step_by(2 * len) {
                for j in i..i + len {
                    let (u, v) = (row[j], row[j + len]);
                    row[j] = u + v;
                    row[j + len] = u - v;
                }
            }
            len <<= 1;
        }
    }
}

/// The blocks a whole-block element range covers. Every range a q8_0
/// store is asked for is a run of rows, and a row is whole heads, each a
/// multiple of 32 wide (a narrower head is refused before a cache is
/// built, as llama.cpp refuses it).
#[inline]
fn blocks_of(range: Range<usize>) -> Range<usize> {
    assert!(
        range.start.is_multiple_of(Q8_0_BLOCK_ELEMS) && range.end.is_multiple_of(Q8_0_BLOCK_ELEMS),
        "q8_0 store: element range {range:?} does not fall on 32-element blocks"
    );
    range.start / Q8_0_BLOCK_ELEMS..range.end / Q8_0_BLOCK_ELEMS
}

/// `src` (whole blocks, whole `rot` rows) rotated and quantized, appended
/// to `out`.
fn encode_into(src: &[f32], rot: usize, out: &mut Vec<BlockQ8>) {
    let n_blocks = blocks_of(0..src.len()).end;
    let act = if rot == 0 {
        quantize_activations_q8(src)
    } else {
        let mut x = src.to_vec();
        fwht_rows(&mut x, rot);
        quantize_activations_q8(&x)
    };
    out.reserve(n_blocks);
    for (q, &d) in act.q.as_chunks::<Q8_0_BLOCK_ELEMS>().0.iter().zip(&act.d) {
        let mut block = [0u8; Q8_0_BLOCK_BYTES];
        // `d` is held as f32 but is always an f16 value: exact.
        block[..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
        for (b, &v) in block[2..].iter_mut().zip(q) {
            *b = v as u8;
        }
        out.push(block);
    }
}

/// A growable q8_0 buffer of K (or V) elements, stored rotated by `rot`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Q8Buf {
    blocks: Vec<BlockQ8>,
    rot: usize,
}

impl Q8Buf {
    pub fn with_capacity(elems: usize, rot: usize) -> Self {
        Self {
            blocks: Vec::with_capacity(elems.div_ceil(Q8_0_BLOCK_ELEMS)),
            rot,
        }
    }

    /// The rotation width rows are stored under (0: none).
    pub fn rot(&self) -> usize {
        self.rot
    }

    /// The same buffer storing its rows under `rot`. Only before a row
    /// is written: zero blocks (a paged store's unwritten pages) read as
    /// zero under any rotation, a written row would not.
    pub fn set_rot(&mut self, rot: usize) {
        assert!(
            self.blocks.iter().all(|b| b.iter().all(|&x| x == 0)),
            "set_rot on a q8_0 buffer with rows written"
        );
        self.rot = rot;
    }

    pub fn len(&self) -> usize {
        self.blocks.len() * Q8_0_BLOCK_ELEMS
    }

    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    pub fn capacity(&self) -> usize {
        self.blocks.capacity() * Q8_0_BLOCK_ELEMS
    }

    pub fn allocated_bytes(&self) -> usize {
        self.blocks.capacity() * Q8_0_BLOCK_BYTES
    }

    /// `elems` zeros: zero blocks, which read back as zeros whatever the
    /// rotation.
    pub fn extend_zeros(&mut self, elems: usize) {
        let n = blocks_of(0..elems).end;
        self.blocks
            .resize(self.blocks.len() + n, [0u8; Q8_0_BLOCK_BYTES]);
    }

    pub fn extend_from_f32(&mut self, src: &[f32]) {
        encode_into(src, self.rot, &mut self.blocks);
    }

    /// Appends `rows` bit for bit when they are blocks under the same
    /// rotation, else through f32.
    pub fn extend_from_rows(&mut self, rows: Q8Rows<'_>) {
        if rows.rot == self.rot {
            self.blocks.extend_from_slice(rows.blocks);
        } else {
            self.extend_from_f32(&rows.to_f32_vec());
        }
    }

    pub fn write_f32(&mut self, start: usize, src: &[f32]) {
        let range = blocks_of(start..start + src.len());
        let mut fresh = Vec::with_capacity(range.len());
        encode_into(src, self.rot, &mut fresh);
        self.blocks[range].copy_from_slice(&fresh);
    }

    pub fn write_rows(&mut self, start: usize, rows: Q8Rows<'_>) {
        if rows.rot == self.rot {
            let range = blocks_of(start..start + rows.len());
            self.blocks[range].copy_from_slice(rows.blocks);
        } else {
            self.write_f32(start, &rows.to_f32_vec());
        }
    }

    pub fn truncate(&mut self, elems: usize) {
        self.blocks.truncate(blocks_of(0..elems).end);
    }

    pub fn drain_front(&mut self, elems: usize) {
        self.blocks.drain(..blocks_of(0..elems).end);
    }

    pub fn reserve_exact(&mut self, additional: usize) {
        self.blocks
            .reserve_exact(additional.div_ceil(Q8_0_BLOCK_ELEMS));
    }

    pub fn shrink_to(&mut self, elems: usize) {
        self.blocks.shrink_to(elems.div_ceil(Q8_0_BLOCK_ELEMS));
    }

    pub fn copy_within(&mut self, src: Range<usize>, dst: usize) {
        let src = blocks_of(src);
        let dst = blocks_of(dst..dst).start;
        self.blocks.copy_within(src, dst);
    }

    pub fn view(&self) -> Q8Rows<'_> {
        Q8Rows {
            blocks: &self.blocks,
            rot: self.rot,
        }
    }
}

/// A borrowed run of q8_0 K (or V) elements and the rotation they were
/// stored under.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Q8Rows<'a> {
    blocks: &'a [BlockQ8],
    rot: usize,
}

impl<'a> Q8Rows<'a> {
    /// Rows from raw blocks, as a cold reader (a slot file) restores
    /// them.
    pub fn new(blocks: &'a [BlockQ8], rot: usize) -> Self {
        Self { blocks, rot }
    }

    pub fn len(&self) -> usize {
        self.blocks.len() * Q8_0_BLOCK_ELEMS
    }

    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    pub fn rot(&self) -> usize {
        self.rot
    }

    pub fn blocks(&self) -> &'a [BlockQ8] {
        self.blocks
    }

    /// The blocks as `vec_dot` reads them.
    pub fn bytes(&self) -> &'a [u8] {
        self.blocks.as_flattened()
    }

    pub fn slice(self, range: Range<usize>) -> Q8Rows<'a> {
        Q8Rows {
            blocks: &self.blocks[blocks_of(range)],
            rot: self.rot,
        }
    }

    /// `dequantize_row_q8_0`: each element `q * d`, one f32 product,
    /// still rotated. What the flash kernel accumulates V from.
    pub fn dequantize_into(self, dst: &mut [f32]) {
        assert_eq!(dst.len(), self.len(), "q8_0 dequantize: length mismatch");
        for (block, out) in self
            .blocks
            .iter()
            .zip(dst.as_chunks_mut::<Q8_0_BLOCK_ELEMS>().0.iter_mut())
        {
            let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
            for (o, &q) in out.iter_mut().zip(&block[2..]) {
                *o = (q as i8) as f32 * d;
            }
        }
    }

    /// The rows as the values they stand for: dequantized and rotated
    /// back. For cold readers; the attention kernel reads the blocks.
    pub fn copy_to_f32(self, dst: &mut [f32]) {
        self.dequantize_into(dst);
        fwht_rows(dst, self.rot);
    }

    pub fn to_f32_vec(self) -> Vec<f32> {
        let mut out = vec![0.0; self.len()];
        self.copy_to_f32(&mut out);
        out
    }
}

#[cfg(test)]
mod tests;
