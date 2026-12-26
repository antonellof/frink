//! The q8_0 store and its kernel against libggml's own answers
//! ([`ggml_vectors`], drawn by `tools/ggml_kv_q8_vectors.c`).

use super::*;
use crate::kv_store::{KvBuf, KvDtype};

// The transforms are every ISA's (`fwht_rows`), so every set must hold
// the same bits for them. The dots and the attention cases are each
// ISA's own: on Apple silicon both engines take the NEON forms (ties to
// even in `quantize_row_q8_0`, the two fused float4 accumulators of
// `ggml_vec_dot_q8_0_q8_0`, a fused `ggml_vec_mad_f32`); on x86 with
// AVX2 the AVX bodies (inverse `127/amax`, fused 8-lane sums); without
// AVX ggml's generic C (`roundf`, unfused sums), which frink's
// `Q8_0Form::Scalar` and scalar dot mirror. Each host checks the set
// [`host_set`] names (#786).
#[path = "ggml_vectors.rs"]
mod ggml_vectors;
use ggml_vectors::*;

/// Every dot width the harness draws, in its order.
const DOT_WIDTHS: [usize; 8] = [32, 64, 96, 128, 160, 192, 224, 256];

/// The host's set, or `None` (said on stderr) where the oracle has none.
fn host_vectors() -> Option<Vectors> {
    let set = host_set();
    if set.is_none() {
        eprintln!("no libggml vector set for this host's ISA; nothing to check");
    }
    set.map(Vectors::load)
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// The harness's draws, in its order: the transforms, then the dots,
/// then the three attention cases.
struct Draws(Lcg);

impl Draws {
    fn new() -> Self {
        Draws(Lcg(SEED))
    }
    fn take(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.0.next()).collect()
    }
    /// Past the transforms and the dots, to the first attention case.
    fn at_attention() -> Self {
        let mut d = Self::new();
        d.take(64 * 2 + 128);
        for n in DOT_WIDTHS {
            d.take(2 * n);
        }
        d
    }
}

/// On every host, against every ISA's set: the transform is the same
/// bits everywhere.
#[test]
fn fwht_is_ggmls_bit_for_bit() {
    let mut d = Draws::new();
    let mut x64 = d.take(64 * 2);
    fwht_rows(&mut x64, 64);
    let mut x128 = d.take(128);
    fwht_rows(&mut x128, 128);
    for (name, _) in SETS {
        let v = Vectors::load(name);
        assert_eq!(bits(&x64), v.fwht_64, "{name}: n = 64");
        assert_eq!(bits(&x128), v.fwht_128, "{name}: n = 128");
    }
}

/// `quantize_row_q8_0` then `ggml_vec_dot_q8_0_q8_0` at every block
/// count from 1 to 8: the odd counts end in ggml's scalar tail block.
#[test]
fn q8_0_dot_is_ggmls_bit_for_bit() {
    let Some(v) = host_vectors() else { return };
    let mut d = Draws::new();
    d.take(64 * 2 + 128);
    let widths: Vec<usize> = v.dots.iter().map(|&(n, _)| n).collect();
    assert_eq!(widths, DOT_WIDTHS);
    for &(n, want) in &v.dots {
        let (a, b) = (d.take(n), d.take(n));
        let row = KvBuf::from_f32(KvDtype::Q8_0, &a);
        let crate::kv_store::KvRows::Q8_0(row) = row.view() else {
            unreachable!()
        };
        let act = frink_quant::quantize_activations_q8(&b);
        let got = crate::attention::ggml_fa::dot_q8(row, &act);
        assert_eq!(got.to_bits(), want, "n = {n}: frink {got}");
    }
}

/// One `ggml_flash_attn_ext` case of the harness through frink's
/// contiguous kernel: K and V quantized from the same draws (so the
/// store's encoder is checked too), no rotation (the flash op has none;
/// llama.cpp's graph rotates around it), every key visible.
fn fa_case(
    d: &mut Draws,
    dim: usize,
    h: usize,
    hkv: usize,
    nkv: usize,
    nq: usize,
    cap: f32,
) -> Vec<u32> {
    fa_case_kv(d, dim, h, hkv, nkv, nq, cap, KvDtype::Q8_0, KvDtype::Q8_0)
}

/// [`fa_case`] with K stored at `tk` and V at `tv`, as the harness's
/// `fa_case_kv` draws them.
#[allow(clippy::too_many_arguments)]
fn fa_case_kv(
    d: &mut Draws,
    dim: usize,
    h: usize,
    hkv: usize,
    nkv: usize,
    nq: usize,
    cap: f32,
    tk: KvDtype,
    tv: KvDtype,
) -> Vec<u32> {
    let q = d.take(dim * nq * h);
    let draw_rows = |d: &mut Draws, dtype: KvDtype| {
        // Drawn `[hkv][nkv][dim]`; the cache is `[nkv][hkv][dim]`.
        let drawn = d.take(hkv * nkv * dim);
        let mut rows = vec![0f32; drawn.len()];
        for kh in 0..hkv {
            for t in 0..nkv {
                let src = &drawn[(kh * nkv + t) * dim..][..dim];
                rows[(t * hkv + kh) * dim..][..dim].copy_from_slice(src);
            }
        }
        KvBuf::from_f32(dtype, &rows)
    };
    let k = draw_rows(d, tk);
    let v = draw_rows(d, tv);
    let mut out = vec![0u32; dim * h * nq];
    for iq in 0..nq {
        // `q` is `[h][nq][dim]` in the harness.
        let qi: Vec<f32> = (0..h)
            .flat_map(|hh| q[(hh * nq + iq) * dim..][..dim].to_vec())
            .collect();
        let o = crate::attention::causal_gqa_attention_row(
            &qi,
            k.view(),
            v.view(),
            h,
            hkv,
            dim,
            dim,
            nkv,
            None,
            None,
            crate::attention::Score::per_head_width((cap > 0.0).then_some(cap)),
            None,
            crate::attention::AttnGraph::Flash,
        );
        out[iq * h * dim..][..h * dim].copy_from_slice(&bits(&o));
    }
    out
}

/// Whether this host's `tanhf` is the one the vectors were drawn with,
/// on every score the harness capped; says so on stderr when not.
///
/// A capped case is also the C library's `tanhf`, which both engines
/// call per score: the vectors hold the harness's libm, and a host of
/// the same ISA on another libm (CI's `build + test` on ubuntu-26.04,
/// whose glibc rounds `tanhf` correctly, against the oracle image's
/// glibc 2.39) has a different oracle answer, one libggml would give
/// there too. The oracle job runs these tests on the vectors' own image
/// (`scripts/oracle.sh`), so the capped cases are always checked there.
fn libm_is_the_vectors(v: &Vectors) -> bool {
    let other = v
        .tanhf
        .iter()
        .filter(|&&(s, t)| f32::from_bits(s).tanh().to_bits() != t)
        .count();
    if other > 0 {
        eprintln!(
            "this host's tanhf differs from the vectors' libm on {other} of {} capped scores; \
             the softcapped cases are not this host's oracle answer",
            v.tanhf.len()
        );
    }
    other == 0
}

#[test]
fn flash_attention_over_a_q8_0_store_is_ggmls_bit_for_bit() {
    let Some(v) = host_vectors() else { return };
    let mut d = Draws::at_attention();
    assert_eq!(fa_case(&mut d, 128, 4, 2, 5, 1, 0.0), v.fa[0], "D=128");
    assert_eq!(fa_case(&mut d, 96, 2, 1, 7, 2, 0.0), v.fa[1], "D=96");
    let capped = fa_case(&mut d, 64, 2, 2, 3, 1, 30.0);
    if libm_is_the_vectors(&v) {
        assert_eq!(capped, v.fa[2], "D=64, softcap");
    }
}

/// K and V of different types (`-ctk` and `-ctv` apart, #788): ggml's
/// one-chunk kernel takes `kq_vec_dot` from the K type and `v_to_float`
/// from the V type, and so does frink's, bit for bit with libggml.
#[test]
fn flash_attention_over_mixed_k_and_v_types_is_ggmls_bit_for_bit() {
    use KvDtype::{F16, F32, Q8_0};
    let Some(v) = host_vectors() else { return };
    let mut d = Draws::at_attention();
    // Past the three q8_0 cases, in the harness's order.
    fa_case(&mut d, 128, 4, 2, 5, 1, 0.0);
    fa_case(&mut d, 96, 2, 1, 7, 2, 0.0);
    fa_case(&mut d, 64, 2, 2, 3, 1, 30.0);
    assert_eq!(
        fa_case_kv(&mut d, 128, 4, 2, 5, 1, 0.0, Q8_0, F16),
        v.fa[3],
        "K q8_0, V f16"
    );
    assert_eq!(
        fa_case_kv(&mut d, 96, 2, 1, 7, 2, 0.0, F16, Q8_0),
        v.fa[4],
        "K f16, V q8_0"
    );
    let capped = fa_case_kv(&mut d, 64, 2, 2, 3, 1, 30.0, F32, F16);
    if libm_is_the_vectors(&v) {
        assert_eq!(capped, v.fa[5], "K f32, V f16, softcap");
    }
    assert_eq!(
        fa_case_kv(&mut d, 64, 4, 2, 4, 1, 0.0, F16, F32),
        v.fa[6],
        "K f16, V f32"
    );
}

/// The seven attention cases' `(D, H, HKV, NKV, NQ)`, in the harness's
/// order; each draws Q, then K, then V.
const FA_SHAPES: [(usize, usize, usize, usize, usize); 7] = [
    (128, 4, 2, 5, 1),
    (96, 2, 1, 7, 2),
    (64, 2, 2, 3, 1),
    (128, 4, 2, 5, 1),
    (96, 2, 1, 7, 2),
    (64, 2, 2, 3, 1),
    (64, 4, 2, 4, 1),
];

/// The harness's `ggml_vec_dot_f32` (the F32 type's
/// `vec_dot`) at widths on both sides of every body's step, against
/// [`crate::ggml_f32::vec_dot`]: NEON, AVX2, and on x86 without AVX the
/// SSE3 body (the qemu Nehalem job, #801).
#[test]
fn f32_dot_is_ggmls_bit_for_bit() {
    let Some(v) = host_vectors() else { return };
    let mut d = Draws::at_attention();
    for &(dim, h, hkv, nkv, nq) in &FA_SHAPES {
        d.take(dim * nq * h + 2 * hkv * nkv * dim);
    }
    for &(n, want) in &v.vdots {
        let (a, b) = (d.take(n), d.take(n));
        let got = crate::ggml_f32::vec_dot(&a, &b);
        assert_eq!(got.to_bits(), want, "n = {n}: frink {got}");
    }
}

/// The harness's last draws: `ggml_ssm_conv` (8 channels, 2 tokens) at
/// every tap count from 1 to 9, and 12 and 13, against
/// [`crate::ggml_f32::scalar_loop_dot`] over each channel's window: the
/// remainder past the last group of four fused where the build has FMA,
/// unfused where it has not (the qemu Nehalem job, #811).
#[test]
fn ssm_conv_is_ggmls_bit_for_bit() {
    let Some(v) = host_vectors() else { return };
    let mut d = Draws::at_attention();
    for &(dim, h, hkv, nkv, nq) in &FA_SHAPES {
        d.take(dim * nq * h + 2 * hkv * nkv * dim);
    }
    for &(n, _) in &v.vdots {
        d.take(2 * n);
    }
    let (d_inner, n_t) = (8, 2);
    for (nc, want) in &v.ssm_conv {
        let nc = *nc;
        let ncs = nc - 1 + n_t;
        let sx = d.take(ncs * d_inner);
        let c = d.take(nc * d_inner);
        let mut got = vec![0u32; d_inner * n_t];
        for t in 0..n_t {
            for ch in 0..d_inner {
                let window = &sx[ch * ncs + t..][..nc];
                let w = &c[ch * nc..][..nc];
                got[t * d_inner + ch] = crate::ggml_f32::scalar_loop_dot(window, w).to_bits();
            }
        }
        assert_eq!(&got, want, "nc = {nc}");
    }
}

/// llama.cpp's widths: `n_rot_k` the largest power of two from 64 that
/// divides the head, `n_rot_v` 64, and nothing below a multiple of 64.
#[test]
fn rotation_widths_are_llama_cpps() {
    assert_eq!(attn_rotations(128, 128), (128, 64));
    assert_eq!(attn_rotations(256, 256), (256, 64));
    assert_eq!(attn_rotations(192, 128), (64, 64));
    assert_eq!(attn_rotations(64, 64), (64, 64));
    assert_eq!(attn_rotations(96, 96), (0, 0));
    assert_eq!(attn_rotations(32, 32), (0, 0));
}

/// The store keeps the rotated blocks and a cold reader gets the values
/// back: rotation changes the bytes, not what they stand for.
#[test]
fn a_rotated_row_reads_back_as_itself() {
    let mut d = Draws::new();
    let row = d.take(256);
    let plain = KvBuf::from_f32(KvDtype::Q8_0, &row);
    let rotated = KvBuf::with_capacity(KvDtype::Q8_0, 0).with_rotation(128);
    let mut rotated = rotated;
    rotated.extend_from_f32(&row);
    assert_ne!(
        plain.view(),
        rotated.view(),
        "the rotation must reach the blocks"
    );
    for buf in [&plain, &rotated] {
        let back = buf.to_f32_vec();
        let worst = back
            .iter()
            .zip(&row)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        // A step of a block whose absmax is under 2 is 2/127; the
        // rotation mixes 128 half-step errors into each element and
        // keeps their norm, so allow two steps.
        assert!(worst < 4.0 / 127.0, "rot {}: {worst}", buf.rotation());
    }
    assert_eq!(plain.allocated_bytes(), plain.capacity() / 32 * 34);
}

#[test]
fn edits_keep_whole_blocks() {
    let mut d = Draws::new();
    let a = d.take(128);
    let mut buf = KvBuf::from_f32(KvDtype::Q8_0, &a);
    let first = buf.view().slice(0..32).to_f32_vec();
    buf.drain_front(32);
    buf.extend_from_f32(&a[..32]);
    assert_eq!(buf.len(), 128);
    assert_eq!(buf.view().slice(96..128).to_f32_vec(), first);
    buf.truncate(64);
    assert_eq!(buf.len(), 64);
}

#[test]
#[should_panic(expected = "32-element blocks")]
fn a_range_off_the_blocks_is_refused() {
    let buf = KvBuf::from_f32(KvDtype::Q8_0, &[0.5; 64]);
    let _ = buf.view().slice(0..40);
}
