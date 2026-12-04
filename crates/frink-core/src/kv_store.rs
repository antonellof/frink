//! The element type of the host KV store, and the one storage type every
//! host cache keeps its K and V rows in.
//!
//! llama.cpp keeps K and V at **f16** unless told otherwise:
//! `llama_context_default_params` sets `type_k` and `type_v` to
//! `GGML_TYPE_F16` (`llama-context.cpp:3672-3673`), and `-ctk f32` is the
//! opt-out. This store was `Vec<f32>` for every host cache, so a CPU
//! deployment held twice the reference's bytes per token and reached half
//! its context on the same budget (`1ebda4fc:docs/plans/parity-audit-2026-09-19.md`
//! §2.4). [`KvBuf`] is the storage and [`KvRows`] the borrowed view the
//! attention kernels read; both carry their dtype, so a reader cannot
//! take f16 bits for f32 ones.
//!
//! The arithmetic stays f32. A row is converted as it is read
//! ([`KvRows::read`]) and as it is written ([`KvBuf::extend_from_f32`]),
//! which is what llama.cpp's own CPU path does with an f16 cache: the
//! rounding is in the STORE, at write time, and every reader sees the
//! same rounded value. The libllama goldens this repo matches were made
//! under that default (`tools/llama_logits.c` takes
//! `llama_context_default_params`), so an f16 store moves frink toward
//! them rather than away.

use half::f16;
use half::slice::HalfFloatSliceExt;
use std::ops::Range;

use crate::kv_q8::{Q8Buf, Q8Rows};

/// What one element of a host K/V row is stored as.
///
/// No `Default`: the library builds f32 caches (every libllama golden in
/// this repo was made with `type_k = GGML_TYPE_F32`,
/// `scripts/gptoss_reference_logits.cpp`), the binaries choose f16 as
/// llama.cpp's do, and `frink_models::kv_budget::host_kv_dtype` is the
/// one place that decides which. A `Default` would be a second answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KvDtype {
    /// Four bytes. What every host cache was before f16 existed, and
    /// llama.cpp's `-ctk f32`.
    F32,
    /// Two bytes, rounded at write. llama.cpp's default.
    F16,
    /// ggml's `block_q8_0`, 34 bytes per 32 elements, written behind
    /// llama.cpp's attention rotation: `-ctk q8_0` (`crate::kv_q8`).
    Q8_0,
}

impl KvDtype {
    /// Bytes `elems` stored elements take. A block-quantized dtype
    /// prices whole blocks.
    pub const fn bytes_for(self, elems: usize) -> usize {
        match self {
            KvDtype::F32 => elems * 4,
            KvDtype::F16 => elems * 2,
            KvDtype::Q8_0 => {
                elems.div_ceil(frink_quant::Q8_0_BLOCK_ELEMS) * frink_quant::Q8_0_BLOCK_BYTES
            }
        }
    }

    /// The `--ctk` spelling this dtype answers to.
    pub const fn name(self) -> &'static str {
        match self {
            KvDtype::F32 => "f32",
            KvDtype::F16 => "f16",
            KvDtype::Q8_0 => "q8_0",
        }
    }
}

/// What a host cache stores its K and its V rows as: llama.cpp's
/// `type_k` and `type_v`, which `-ctk` and `-ctv` set independently
/// (`common/arg.cpp`), each f16 by default.
///
/// The two halves are separate buffers ([`KvBuf`]), so any pair is a
/// store; the attention kernels read each half at its own type, as
/// ggml's one-chunk flash attention does (`kq_vec_dot` from the K type,
/// `v_to_float` from the V type). A caller that can hold only one type
/// for both asks [`Self::uniform`] and refuses the rest by name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KvTypes {
    pub k: KvDtype,
    pub v: KvDtype,
}

impl KvTypes {
    /// K and V both at `dtype`.
    pub const fn same(dtype: KvDtype) -> Self {
        Self { k: dtype, v: dtype }
    }

    /// The one type of a pair that agrees, `None` for a mixed pair.
    pub fn uniform(self) -> Option<KvDtype> {
        (self.k == self.v).then_some(self.k)
    }

    /// The wider half: what a budget that prices one element width for
    /// both halves charges, an over-charge for a mixed pair, which is
    /// the direction that never approves a context that does not fit.
    pub const fn wider(self) -> KvDtype {
        if self.k.bytes_for(32) >= self.v.bytes_for(32) {
            self.k
        } else {
            self.v
        }
    }

    /// Whether either half is `dtype`.
    pub fn either(self, dtype: KvDtype) -> bool {
        self.k == dtype || self.v == dtype
    }

    /// The types attention READS the halves at. llama.cpp casts an f32
    /// K or V to f16 before flash attention (`build_attn_mha`,
    /// `llama-graph.cpp`), so in a pair whose halves differ an f32 half
    /// is read as f16: `-ctk f32 -ctv f16` attends exactly as f16/f16
    /// does, over the f16 rounding of the f32 rows it stores. A pair
    /// that agrees is read as stored; an f32/f32 store keeps frink's f32
    /// kernel, the deviation ADR 0009 lists.
    pub fn attention(self) -> Self {
        if self.k == self.v {
            return self;
        }
        let read = |d: KvDtype| if d == KvDtype::F32 { KvDtype::F16 } else { d };
        Self {
            k: read(self.k),
            v: read(self.v),
        }
    }
}

impl From<KvDtype> for KvTypes {
    fn from(dtype: KvDtype) -> Self {
        Self::same(dtype)
    }
}

/// One growable buffer of K (or V) elements, f32, f16 or q8_0.
///
/// A q8_0 buffer is addressed in elements like the others, and every
/// range it is given must fall on its 32-element blocks: K and V rows
/// are whole heads, and a head ragged against the block is refused
/// before a q8_0 cache is built (`frink_models` names it, as llama.cpp
/// does).
#[derive(Debug, Clone, PartialEq)]
pub enum KvBuf {
    F32(Vec<f32>),
    F16(Vec<f16>),
    Q8_0(Q8Buf),
}

impl KvBuf {
    pub fn new(dtype: KvDtype) -> Self {
        Self::with_capacity(dtype, 0)
    }

    pub fn with_capacity(dtype: KvDtype, elems: usize) -> Self {
        match dtype {
            KvDtype::F32 => KvBuf::F32(Vec::with_capacity(elems)),
            KvDtype::F16 => KvBuf::F16(Vec::with_capacity(elems)),
            KvDtype::Q8_0 => KvBuf::Q8_0(Q8Buf::with_capacity(elems, 0)),
        }
    }

    /// `elems` zeros.
    pub fn zeroed(dtype: KvDtype, elems: usize) -> Self {
        match dtype {
            KvDtype::F32 => KvBuf::F32(vec![0.0; elems]),
            KvDtype::F16 => KvBuf::F16(vec![f16::ZERO; elems]),
            KvDtype::Q8_0 => {
                let mut b = Q8Buf::with_capacity(elems, 0);
                b.extend_zeros(elems);
                KvBuf::Q8_0(b)
            }
        }
    }

    /// A buffer holding `src`, rounded to `dtype`.
    pub fn from_f32(dtype: KvDtype, src: &[f32]) -> Self {
        let mut buf = Self::with_capacity(dtype, src.len());
        buf.extend_from_f32(src);
        buf
    }

    pub fn dtype(&self) -> KvDtype {
        match self {
            KvBuf::F32(_) => KvDtype::F32,
            KvBuf::F16(_) => KvDtype::F16,
            KvBuf::Q8_0(_) => KvDtype::Q8_0,
        }
    }

    /// The same (empty) buffer, a q8_0 one storing its rows rotated by
    /// `rot` (`crate::kv_q8::attn_rot_k` / `attn_rot_v`); a no-op on f32
    /// and f16, which llama.cpp never rotates.
    pub fn with_rotation(mut self, rot: usize) -> Self {
        if let KvBuf::Q8_0(b) = &mut self {
            b.set_rot(rot);
        }
        self
    }

    /// The rotation a q8_0 buffer stores under; 0 for the others.
    pub fn rotation(&self) -> usize {
        match self {
            KvBuf::Q8_0(b) => b.rot(),
            KvBuf::F32(_) | KvBuf::F16(_) => 0,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            KvBuf::F32(v) => v.len(),
            KvBuf::F16(v) => v.len(),
            KvBuf::Q8_0(b) => b.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Capacity in ELEMENTS; [`Self::allocated_bytes`] is the bytes.
    pub fn capacity(&self) -> usize {
        match self {
            KvBuf::F32(v) => v.capacity(),
            KvBuf::F16(v) => v.capacity(),
            KvBuf::Q8_0(b) => b.capacity(),
        }
    }

    pub fn allocated_bytes(&self) -> usize {
        match self {
            KvBuf::Q8_0(b) => b.allocated_bytes(),
            KvBuf::F32(_) | KvBuf::F16(_) => self.dtype().bytes_for(self.capacity()),
        }
    }

    /// Appends `elems` zeros (zero is exact at every dtype).
    pub fn extend_zeros(&mut self, elems: usize) {
        match self {
            KvBuf::F32(v) => v.resize(v.len() + elems, 0.0),
            KvBuf::F16(v) => v.resize(v.len() + elems, f16::ZERO),
            KvBuf::Q8_0(b) => b.extend_zeros(elems),
        }
    }

    /// Appends `src`, rounding to this buffer's dtype (a q8_0 buffer
    /// rotates, then quantizes).
    pub fn extend_from_f32(&mut self, src: &[f32]) {
        match self {
            KvBuf::F32(v) => v.extend_from_slice(src),
            KvBuf::F16(v) => {
                let start = v.len();
                v.resize(start + src.len(), f16::ZERO);
                v[start..].convert_from_f32_slice(src);
            }
            KvBuf::Q8_0(b) => b.extend_from_f32(src),
        }
    }

    /// Appends `rows`, bit for bit when the dtypes agree and converting
    /// when they do not.
    pub fn extend_from_rows(&mut self, rows: KvRows<'_>) {
        match (self, rows) {
            (KvBuf::F32(v), KvRows::F32(r)) => v.extend_from_slice(r),
            (KvBuf::F16(v), KvRows::F16(r)) => v.extend_from_slice(r),
            (KvBuf::Q8_0(b), KvRows::Q8_0(r)) => b.extend_from_rows(r),
            (buf, rows) => buf.extend_from_f32(&rows.to_f32_vec()),
        }
    }

    /// Overwrites `rows.len()` elements starting at `start`, bit for bit
    /// when the dtypes agree.
    pub fn write_rows(&mut self, start: usize, rows: KvRows<'_>) {
        let end = start + rows.len();
        match (self, rows) {
            (KvBuf::F32(v), KvRows::F32(r)) => v[start..end].copy_from_slice(r),
            (KvBuf::F16(v), KvRows::F16(r)) => v[start..end].copy_from_slice(r),
            (KvBuf::Q8_0(b), KvRows::Q8_0(r)) => b.write_rows(start, r),
            (buf, rows) => buf.write_f32(start, &rows.to_f32_vec()),
        }
    }

    /// Overwrites `src.len()` elements starting at `start`.
    pub fn write_f32(&mut self, start: usize, src: &[f32]) {
        let end = start + src.len();
        match self {
            KvBuf::F32(v) => v[start..end].copy_from_slice(src),
            KvBuf::F16(v) => v[start..end].convert_from_f32_slice(src),
            KvBuf::Q8_0(b) => b.write_f32(start, src),
        }
    }

    pub fn truncate(&mut self, elems: usize) {
        match self {
            KvBuf::F32(v) => v.truncate(elems),
            KvBuf::F16(v) => v.truncate(elems),
            KvBuf::Q8_0(b) => b.truncate(elems),
        }
    }

    pub fn clear(&mut self) {
        self.truncate(0);
    }

    /// Drops the first `elems` elements, moving the rest down.
    pub fn drain_front(&mut self, elems: usize) {
        match self {
            KvBuf::F32(v) => {
                v.drain(..elems);
            }
            KvBuf::F16(v) => {
                v.drain(..elems);
            }
            KvBuf::Q8_0(b) => b.drain_front(elems),
        }
    }

    pub fn reserve_exact(&mut self, additional: usize) {
        match self {
            KvBuf::F32(v) => v.reserve_exact(additional),
            KvBuf::F16(v) => v.reserve_exact(additional),
            KvBuf::Q8_0(b) => b.reserve_exact(additional),
        }
    }

    pub fn shrink_to(&mut self, elems: usize) {
        match self {
            KvBuf::F32(v) => v.shrink_to(elems),
            KvBuf::F16(v) => v.shrink_to(elems),
            KvBuf::Q8_0(b) => b.shrink_to(elems),
        }
    }

    pub fn copy_within(&mut self, src: Range<usize>, dst: usize) {
        match self {
            KvBuf::F32(v) => v.copy_within(src, dst),
            KvBuf::F16(v) => v.copy_within(src, dst),
            KvBuf::Q8_0(b) => b.copy_within(src, dst),
        }
    }

    /// The whole buffer as a view.
    pub fn view(&self) -> KvRows<'_> {
        match self {
            KvBuf::F32(v) => KvRows::F32(v),
            KvBuf::F16(v) => KvRows::F16(v),
            KvBuf::Q8_0(b) => KvRows::Q8_0(b.view()),
        }
    }

    /// The whole buffer widened to f32. For cold consumers (a slot file,
    /// a device upload, a test); the hot readers go through
    /// [`KvRows::read`] a row at a time.
    pub fn to_f32_vec(&self) -> Vec<f32> {
        self.view().to_f32_vec()
    }

    /// The buffer as f32, when that is what it holds.
    pub fn as_f32(&self) -> Option<&[f32]> {
        match self {
            KvBuf::F32(v) => Some(v),
            KvBuf::F16(_) | KvBuf::Q8_0(_) => None,
        }
    }
}

/// A borrowed run of K (or V) elements, f32, f16 or q8_0.
///
/// What every host attention kernel takes for its cache operands.
/// `From<&[f32]>` keeps a caller holding plain f32 rows (a batched
/// prefill's in-flight K, a test) exactly as it was.
#[derive(Debug, Clone, Copy)]
pub enum KvRows<'a> {
    F32(&'a [f32]),
    F16(&'a [f16]),
    Q8_0(Q8Rows<'a>),
}

/// Equal when the dtypes agree and every element does, bit-pattern
/// comparison aside (f32 `==`, so NaN is unequal as everywhere else).
/// Two runs at different dtypes are never equal: an f16 store and an f32
/// one holding "the same" rows are two different stores.
impl PartialEq for KvRows<'_> {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (KvRows::F32(a), KvRows::F32(b)) => a == b,
            (KvRows::F16(a), KvRows::F16(b)) => a == b,
            (KvRows::Q8_0(a), KvRows::Q8_0(b)) => a == b,
            _ => false,
        }
    }
}

impl<'a> From<&'a [f32]> for KvRows<'a> {
    fn from(s: &'a [f32]) -> Self {
        KvRows::F32(s)
    }
}

impl<'a> From<&'a Vec<f32>> for KvRows<'a> {
    fn from(s: &'a Vec<f32>) -> Self {
        KvRows::F32(s)
    }
}

impl<'a, const N: usize> From<&'a [f32; N]> for KvRows<'a> {
    fn from(s: &'a [f32; N]) -> Self {
        KvRows::F32(s)
    }
}

impl<'a> From<&'a [f16]> for KvRows<'a> {
    fn from(s: &'a [f16]) -> Self {
        KvRows::F16(s)
    }
}

impl<'a> From<&'a KvBuf> for KvRows<'a> {
    fn from(b: &'a KvBuf) -> Self {
        b.view()
    }
}

impl<'a> KvRows<'a> {
    pub fn len(&self) -> usize {
        match self {
            KvRows::F32(s) => s.len(),
            KvRows::F16(s) => s.len(),
            KvRows::Q8_0(r) => r.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn dtype(&self) -> KvDtype {
        match self {
            KvRows::F32(_) => KvDtype::F32,
            KvRows::F16(_) => KvDtype::F16,
            KvRows::Q8_0(_) => KvDtype::Q8_0,
        }
    }

    /// The run as f32, when that is what it holds.
    pub fn as_f32(self) -> Option<&'a [f32]> {
        match self {
            KvRows::F32(s) => Some(s),
            KvRows::F16(_) | KvRows::Q8_0(_) => None,
        }
    }

    /// A sub-range, still borrowed from the same store.
    pub fn slice(self, range: Range<usize>) -> KvRows<'a> {
        match self {
            KvRows::F32(s) => KvRows::F32(&s[range]),
            KvRows::F16(s) => KvRows::F16(&s[range]),
            KvRows::Q8_0(r) => KvRows::Q8_0(r.slice(range)),
        }
    }

    /// `range` as f32: borrowed when the store is f32, converted into
    /// `scratch` when it is f16. The hot readers call this once per key
    /// row with a scratch they own for the whole loop, so an f32 store
    /// pays one match and an f16 store one SIMD widen per row. A q8_0
    /// store is dequantized and rotated back; the attention kernels
    /// never come here for one (they read its blocks).
    #[inline]
    pub fn read<'s>(self, range: Range<usize>, scratch: &'s mut Vec<f32>) -> &'s [f32]
    where
        'a: 's,
    {
        match self {
            KvRows::F32(s) => &s[range],
            KvRows::F16(s) => {
                let src = &s[range];
                if scratch.len() < src.len() {
                    scratch.resize(src.len(), 0.0);
                }
                let dst = &mut scratch[..src.len()];
                widen_f16(src, dst);
                dst
            }
            KvRows::Q8_0(r) => {
                let src = r.slice(range);
                if scratch.len() < src.len() {
                    scratch.resize(src.len(), 0.0);
                }
                let dst = &mut scratch[..src.len()];
                src.copy_to_f32(dst);
                dst
            }
        }
    }

    /// Widens into `dst`, which must be exactly as long.
    pub fn copy_to_f32(self, dst: &mut [f32]) {
        match self {
            KvRows::F32(s) => dst.copy_from_slice(s),
            KvRows::F16(s) => widen_f16(s, dst),
            KvRows::Q8_0(r) => r.copy_to_f32(dst),
        }
    }

    /// The whole run as f32: borrowed when it already is, widened once
    /// when it is f16. For a batched prefill, whose blocked kernel reads
    /// every row many times over; one widen per layer per batch costs
    /// less than one per read.
    pub fn to_f32_cow(self) -> std::borrow::Cow<'a, [f32]> {
        match self {
            KvRows::F32(s) => std::borrow::Cow::Borrowed(s),
            KvRows::F16(_) | KvRows::Q8_0(_) => std::borrow::Cow::Owned(self.to_f32_vec()),
        }
    }

    pub fn to_f32_vec(self) -> Vec<f32> {
        let mut out = vec![0.0; self.len()];
        self.copy_to_f32(&mut out);
        out
    }

    /// [`Self::to_f32_cow`] as attention reads it at `read`
    /// ([`KvTypes::attention`]): an f32 run read as f16 is rounded to f16
    /// first, as llama.cpp's cast before flash attention rounds it.
    pub fn to_f32_cow_read_as(self, read: KvDtype) -> std::borrow::Cow<'a, [f32]> {
        match (self, read) {
            (KvRows::F32(s), KvDtype::F16) => {
                std::borrow::Cow::Owned(s.iter().map(|&x| f16::from_f32(x).to_f32()).collect())
            }
            _ => self.to_f32_cow(),
        }
    }
}

/// `src` widened into `dst` (same length). Exact: every f16 is an f32.
///
/// `half`'s `convert_to_f32_slice` reaches the same `fcvtl` on aarch64,
/// but four lanes per call through a function pointer it cannot inline.
/// The attention kernels widen one K and one V row per key per head
/// group, so at long context that call overhead was the largest single
/// host cost of a decode token (more than the dot products and the V
/// sums together, Qwen3-8B at ~8k tokens on an M2 Pro). Here it is
/// eight lanes per step, inline.
#[inline]
pub(crate) fn widen_f16(src: &[f16], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len(), "widen_f16: length mismatch");
    #[cfg(target_arch = "aarch64")]
    {
        let body = src.len() / 8 * 8;
        // SAFETY: `body <= len` for both slices (asserted equal above),
        // so every 16-byte load and 32-byte store below is in bounds.
        // `f16` is `repr(transparent)` over `u16`. `fcvtl`/`fcvtl2`
        // from half precision are base ARMv8 Advanced SIMD, present on
        // every aarch64 core.
        unsafe { widen_f16_neon(src.as_ptr().cast::<u16>(), dst.as_mut_ptr(), body) };
        src[body..].convert_to_f32_slice(&mut dst[body..]);
    }
    #[cfg(not(target_arch = "aarch64"))]
    src.convert_to_f32_slice(dst);
}

/// Widens the first `n` (a multiple of 8) halves at `src` into `dst`.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn widen_f16_neon(src: *const u16, dst: *mut f32, n: usize) {
    let mut i = 0;
    while i < n {
        // SAFETY: the caller guarantees `i + 8 <= n` elements on both
        // sides; the asm reads 16 bytes at `src + i` and writes 32 at
        // `dst + i`, and touches nothing else.
        unsafe {
            std::arch::asm!(
                "ldr {h:q}, [{s}]",
                "fcvtl {a:v}.4s, {h:v}.4h",
                "fcvtl2 {b:v}.4s, {h:v}.8h",
                "stp {a:q}, {b:q}, [{d}]",
                s = in(reg) src.add(i),
                d = in(reg) dst.add(i),
                h = out(vreg) _,
                a = out(vreg) _,
                b = out(vreg) _,
                options(nostack, preserves_flags),
            );
        }
        i += 8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every f16 bit pattern, at every alignment of the 8-lane body and
    /// its tail, widens to exactly what `half` gives (NaN to a NaN).
    #[test]
    fn widen_f16_matches_half_on_every_bit_pattern() {
        let all: Vec<f16> = (0..=u16::MAX).map(f16::from_bits).collect();
        for skip in 0..9 {
            let src = &all[skip..];
            let mut got = vec![0f32; src.len()];
            widen_f16(src, &mut got);
            for (h, g) in src.iter().zip(&got) {
                let want = h.to_f32();
                if want.is_nan() {
                    assert!(g.is_nan(), "{:#06x} widened to {g}", h.to_bits());
                } else {
                    assert_eq!(want.to_bits(), g.to_bits(), "{:#06x}", h.to_bits());
                }
            }
        }
    }

    #[test]
    fn f16_rounds_at_write_and_every_read_sees_the_rounded_value() {
        let src = [1.0f32, 0.1, -3.333_333, 65504.0, 1e-8];
        let buf = KvBuf::from_f32(KvDtype::F16, &src);
        let want: Vec<f32> = src.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
        assert_eq!(buf.to_f32_vec(), want);
        let mut scratch = Vec::new();
        assert_eq!(buf.view().read(1..4, &mut scratch), &want[1..4]);
        // 0.1 is not representable in f16: the store really is two bytes.
        assert_ne!(want[1], 0.1);
        assert_eq!(buf.allocated_bytes(), buf.capacity() * 2);
    }

    #[test]
    fn f32_is_exact_and_borrowed() {
        let src = [1.0f32, 0.1, -3.333_333];
        let buf = KvBuf::from_f32(KvDtype::F32, &src);
        let mut scratch = Vec::new();
        let row = buf.view().read(0..3, &mut scratch);
        assert_eq!(row, &src);
        assert!(scratch.is_empty(), "an f32 read must not copy");
    }

    /// A pair is priced at its wider half, so a budget never approves
    /// a context the store cannot hold.
    #[test]
    fn a_pair_is_uniform_only_when_its_halves_agree_and_prices_its_wider_half() {
        let mixed = KvTypes {
            k: KvDtype::Q8_0,
            v: KvDtype::F16,
        };
        assert_eq!(mixed.uniform(), None);
        assert_eq!(mixed.wider(), KvDtype::F16);
        let mixed = KvTypes {
            k: KvDtype::F32,
            v: KvDtype::Q8_0,
        };
        assert_eq!(mixed.wider(), KvDtype::F32);
        assert!(mixed.either(KvDtype::Q8_0) && !mixed.either(KvDtype::F16));
        assert_eq!(KvTypes::same(KvDtype::F16).uniform(), Some(KvDtype::F16));
        assert_eq!(KvTypes::from(KvDtype::Q8_0).wider(), KvDtype::Q8_0);
    }

    /// llama.cpp casts an f32 half to f16 before flash attention, so a
    /// pair that differs is READ with its f32 half as f16, rounded as the
    /// cast rounds; a pair that agrees is read as stored.
    #[test]
    fn a_mixed_pair_reads_its_f32_half_as_f16() {
        let pair = |k, v| KvTypes { k, v };
        assert_eq!(
            pair(KvDtype::F32, KvDtype::F16).attention(),
            KvTypes::same(KvDtype::F16)
        );
        assert_eq!(
            pair(KvDtype::Q8_0, KvDtype::F32).attention(),
            pair(KvDtype::Q8_0, KvDtype::F16)
        );
        assert_eq!(
            KvTypes::same(KvDtype::F32).attention(),
            KvTypes::same(KvDtype::F32)
        );
        let src = [0.1f32, -3.333_333];
        let rows = KvRows::F32(&src);
        let read = rows.to_f32_cow_read_as(KvDtype::F16);
        assert_eq!(
            &*read,
            &[
                f16::from_f32(0.1).to_f32(),
                f16::from_f32(-3.333_333).to_f32()
            ]
        );
        assert_eq!(&*rows.to_f32_cow_read_as(KvDtype::F32), &src);
    }

    #[test]
    fn edits_agree_across_dtypes() {
        for dtype in [KvDtype::F32, KvDtype::F16] {
            let mut buf = KvBuf::from_f32(dtype, &[1.0, 2.0, 3.0, 4.0]);
            buf.write_f32(1, &[5.0, 6.0]);
            buf.drain_front(1);
            buf.extend_from_f32(&[7.0]);
            buf.copy_within(0..1, 2);
            buf.truncate(3);
            assert_eq!(buf.to_f32_vec(), vec![5.0, 6.0, 5.0], "{dtype:?}");
        }
    }
}
