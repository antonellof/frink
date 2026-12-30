//! RoPE as ggml's CPU backend computes it: the angle cache
//! (`ggml_rope_cache_init`, and `ggml_mrope_cache_init` for a rotation
//! over several position streams) and the pair rotation
//! (`rotate_pairs`), in NORM and NEOX pairing.

use super::{yarn_correction_range, YarnScaling};

/// ggml's `rope_yarn` as one rotation needs it: the interpolated and the
/// extrapolated angle mixed per band, and cos and sin scaled.
///
/// [`super::yarn_freq_factors`] is the same rotation folded into one
/// divisor per band, equal in exact arithmetic and not in f32. Under an
/// int8 activation that last bit can move a whole quantization step
/// (DeepSeek-V4, ADR 0009).
#[derive(Clone, Debug, PartialEq)]
pub struct Yarn {
    freq_scale: f32,
    /// Per band, the share of the extrapolated angle (`ramp_mix`).
    mix: Vec<f32>,
    mscale: f32,
}

impl Yarn {
    /// `attn_factor` is the one `ggml_rope_ext` is called with; the
    /// magnitude YaRN itself adds is applied on top, as `rope_yarn` does.
    pub fn new(scaling: YarnScaling, n_rot: usize, base: f32, attn_factor: f32) -> Self {
        let freq_scale = 1.0 / scaling.factor;
        let (low, high) = yarn_correction_range(scaling, n_rot, base);
        let (low, high) = (low as f32, high as f32);
        let ramp = |band: usize| {
            let y = (band as f32 - low) / (high - low).max(0.001);
            1.0 - y.clamp(0.0, 1.0)
        };
        let mscale = if scaling.ext_factor == 0.0 {
            attn_factor
        } else {
            attn_factor * crate::ggml_f32::contracted(0.1, (1.0 / freq_scale).ln(), 1.0)
        };
        Self {
            freq_scale,
            mix: (0..n_rot / 2)
                .map(|b| ramp(b) * scaling.ext_factor)
                .collect(),
            mscale,
        }
    }

    /// What multiplies the cosines and sines.
    pub fn mscale(&self) -> f32 {
        self.mscale
    }

    /// The bands' angles as one divisor each, for a kernel that takes those.
    pub fn divisors(&self) -> Vec<f32> {
        let share = |mix: &f32| 1.0 / (self.freq_scale * (1.0 - mix) + mix);
        self.mix.iter().map(share).collect()
    }

    fn angle(&self, band: usize, extrapolated: f32) -> f32 {
        let (interpolated, mix) = (self.freq_scale * extrapolated, self.mix[band]);
        crate::ggml_f32::contracted(interpolated, 1.0 - mix, extrapolated * mix)
    }
}

/// What a band's running angle goes through before its cos and sin.
#[derive(Clone, Copy)]
enum Bands<'a> {
    /// Divided by the band's entry (`freq_factors`), or by nothing.
    Divided(Option<&'a [f32]>),
    Yarn(&'a Yarn),
}

/// RoPE's `(cos, sin)` for each of the `dim / 2` bands at `pos`, the way
/// `ggml_rope_cache_init` builds them (`ggml-cpu/ops.cpp`) with
/// `freq_scale` 1, `ext_factor` 0 and `mscale` 1: the angle starts at
/// `pos` and is multiplied by `theta_scale = powf(base, -2/dim)` once per
/// band, each band's angle divided by its `freq_factors` entry (Llama
/// 3's `rope_freqs`), then `cosf` and `sinf`.
///
/// The running product is the point (#584). frink used to take each
/// band's frequency as `1 / base^(2i/dim)` and multiply it by `pos`,
/// which is the same number in exact arithmetic and a different f32:
/// 2-5e-7 relative on bit-identical Q and K, the first difference on a
/// pure Q2_K Llama-3.2-1B once its projections matched ggml's. With
/// this cache and [`rope_rotate`], llama.cpp's `Qcur-0` and `Kcur-0`
/// after RoPE are reproduced bit for bit.
#[inline]
pub(crate) fn rope_cache(
    pos: usize,
    theta: f32,
    dim: usize,
    freq_factors: Option<&[f32]>,
    band: impl FnMut(usize, f32, f32),
) {
    rope_cache_streams([pos], |_| 0, theta, dim, Bands::Divided(freq_factors), band)
}

/// [`rope_cache`] over `S` position streams, as `ggml_mrope_cache_init`
/// builds it (`ggml-cpu/ops.cpp:6381-6450` at `752103e9`): each stream
/// keeps its own running angle, started at its position and multiplied
/// by `theta_scale` once per band whichever stream the band reads, and
/// band `i` takes the angle of stream `stream_of_band(i)`. With one
/// stream this is `ggml_rope_cache_init`'s loop, the same operations in
/// the same order, so [`rope_cache`] is this at `S = 1`.
#[inline]
fn rope_cache_streams<const S: usize>(
    pos: [usize; S],
    stream_of_band: impl Fn(usize) -> usize,
    theta: f32,
    dim: usize,
    bands: Bands<'_>,
    mut band: impl FnMut(usize, f32, f32),
) {
    let half = dim / 2;
    let per_band = match bands {
        Bands::Divided(None) => half,
        Bands::Divided(Some(ff)) => ff.len(),
        Bands::Yarn(y) => y.mix.len(),
    };
    assert_eq!(
        per_band, half,
        "freq_factors must have one entry per rotation band (dim/2)"
    );
    let theta_scale = theta.powf(-2.0 / dim as f32);
    let mut angles = pos.map(|p| p as f32);
    for i in 0..half {
        let angle = angles[stream_of_band(i)];
        let (a, mscale) = match bands {
            Bands::Divided(None) => (angle, 1.0),
            Bands::Divided(Some(ff)) => (angle / ff[i], 1.0),
            Bands::Yarn(y) => (y.angle(i, angle), y.mscale),
        };
        let (sin, cos) = ggml_sin_cos(a);
        band(i, cos * mscale, sin * mscale);
        for angle in &mut angles {
            *angle *= theta_scale;
        }
    }
}

/// `(sinf(x), cosf(x))` as ggml's compiled `rope_yarn` gets them.
///
/// `rope_yarn` calls `cosf(theta)` and `sinf(theta)` on one angle, and
/// clang folds the pair into one `sincosf` call; on Apple platforms that
/// is `__sincosf_stret`, which differs from `sinf`/`cosf` in the last bit
/// for about one angle in twelve (`libggml-cpu.dylib` imports it). LLVM
/// folds Rust's `sin` and `cos` the same way only when it happens to see
/// both, so this asks for it by name instead of depending on the
/// optimizer. Elsewhere it is the two calls: glibc's `sincosf` shares
/// `sinf`'s and `cosf`'s code.
#[inline]
pub fn ggml_sin_cos(x: f32) -> (f32, f32) {
    #[cfg(target_vendor = "apple")]
    {
        #[repr(C)]
        struct SinCos {
            sin: f32,
            cos: f32,
        }
        unsafe extern "C" {
            fn __sincosf_stret(x: f32) -> SinCos;
        }
        // SAFETY: a pure libSystem function of one float, returning both
        // results by value; its scalar twin (`x.sin()`, `x.cos()`) is
        // held to it in `ggml_sin_cos_is_sin_and_cos`.
        let r = unsafe { __sincosf_stret(x) };
        (r.sin, r.cos)
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        (x.sin(), x.cos())
    }
}

/// One RoPE pair rotated as ggml's `rotate_pairs` computes it, as
/// clang compiles it: `x0*cos - x1*sin` and `x0*sin + x1*cos`, each
/// contracted into a fused multiply-add on its first product. The
/// unfused form differs in the last bit of about one value in ten.
#[inline]
pub fn rope_rotate(x0: f32, x1: f32, cos: f32, sin: f32) -> (f32, f32) {
    (x0.mul_add(cos, -(x1 * sin)), x0.mul_add(sin, x1 * cos))
}

/// Rotates every pair `(first(i), second(i))` of `vec` by band `i` at
/// `pos`; `sin_sign` -1 is ggml's backward rotation.
#[inline]
fn rope_pairs(
    vec: &mut [f32],
    pos: usize,
    theta: f32,
    bands: Bands<'_>,
    neox: bool,
    sin_sign: f32,
) {
    rope_pairs_streams(vec, [pos], |_| 0, theta, bands, neox, sin_sign)
}

/// [`rope_pairs`] with each band at the position of its own stream
/// ([`rope_cache_streams`]).
#[inline]
fn rope_pairs_streams<const S: usize>(
    vec: &mut [f32],
    pos: [usize; S],
    stream_of_band: impl Fn(usize) -> usize,
    theta: f32,
    bands: Bands<'_>,
    neox: bool,
    sin_sign: f32,
) {
    let dim = vec.len();
    let half = dim / 2;
    rope_cache_streams(pos, stream_of_band, theta, dim, bands, |i, cos, sin| {
        let (a, b) = if neox {
            (i, i + half)
        } else {
            (2 * i, 2 * i + 1)
        };
        let (x0, x1) = rope_rotate(vec[a], vec[b], cos, sin * sin_sign);
        vec[a] = x0;
        vec[b] = x1;
    });
}

/// Applies rotary position embedding in place to a single head's vector,
/// split-half (GPT-NeoX / `LLAMA_ROPE_TYPE_NEOX`) style: each pair
/// `(i, i+half)` is rotated together, for position `pos` with base
/// `theta`. This is what llama.cpp calls NEOX-style RoPE (used by e.g.
/// DeepSeek-V3.2's lightning indexer); see [`apply_rope_interleaved`]
/// for the other real convention.
pub fn apply_rope(vec: &mut [f32], pos: usize, theta: f32) {
    rope_pairs(vec, pos, theta, Bands::Divided(None), true, 1.0);
}

/// Inverse of [`apply_rope_interleaved`] (adjacent-pair / Norm RoPE).
pub fn apply_rope_interleaved_back(vec: &mut [f32], pos: usize, theta: f32) {
    rope_pairs(vec, pos, theta, Bands::Divided(None), false, -1.0);
}

/// [`apply_rope_interleaved`] under YaRN (`ggml_rope_ext`), or with
/// `back` its inverse (`ggml_rope_ext_back`), which DeepSeek-V4 turns its
/// attention output by.
pub fn apply_rope_interleaved_yarn(
    vec: &mut [f32],
    pos: usize,
    theta: f32,
    yarn: &Yarn,
    back: bool,
) {
    let sin_sign = if back { -1.0 } else { 1.0 };
    rope_pairs(vec, pos, theta, Bands::Yarn(yarn), false, sin_sign);
}

/// Same split-half rotation as [`apply_rope`], but each frequency band
/// `i` has its angle divided by `freq_factors[i]` before the rotation --
/// Llama 3/3.1/3.2's real per-band RoPE frequency correction (the
/// `rope_freqs.weight` GGUF tensor, `n_rot/2` elements, `TENSOR_NOT_REQUIRED`
/// so most non-Llama-3 checkpoints don't carry it). Confirmed against
/// real llama.cpp source, not guessed: `ggml_rope_cache_init`
/// (`ggml/src/ggml-cpu/ops.cpp`) computes `theta/freq_factors[i0/2]`
/// per band before `rope_yarn`. `freq_factors` all-`1.0` is
/// mathematically identical to plain `apply_rope` (pinned by
/// `rope_with_all_ones_freq_factors_matches_plain_rope`).
///
/// Found via a real end-to-end run: serving a real
/// Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf checkpoint (this tensor
/// present and non-trivial) produced short answers correctly but
/// degenerated into a spurious early EOS a few dozen tokens into a
/// longer generation -- a real, independent llama.cpp oracle run
/// against the exact same file continued correctly with no early stop.
/// Root cause: every RoPE angle was computed without this per-band
/// correction, an error that compounds with position and eventually
/// produces wrong logits.
pub fn apply_rope_with_freq_factors(vec: &mut [f32], pos: usize, theta: f32, freq_factors: &[f32]) {
    rope_pairs(
        vec,
        pos,
        theta,
        Bands::Divided(Some(freq_factors)),
        true,
        1.0,
    );
}

/// Applies rotary position embedding in place, interleaved (GPT-J /
/// llama.cpp's `LLAMA_ROPE_TYPE_NORM`) style: adjacent pairs
/// `(2*i, 2*i+1)` are rotated together, rather than `apply_rope`'s
/// split-half pairing. GLM-5.2 uses this convention for both its main
/// attention (`rope_interleave: true`) and its lightning indexer
/// (`indexer_rope_interleave: true`) per its real `config.json`
/// (`huggingface.co/zai-org/GLM-5.2`) — confirmed against llama.cpp PR
/// #25407, which rotates the indexer with `LLAMA_ROPE_TYPE_NORM` where
/// DeepSeek-V3.2's PR #23346 uses `LLAMA_ROPE_TYPE_NEOX`.
pub fn apply_rope_interleaved(vec: &mut [f32], pos: usize, theta: f32) {
    rope_pairs(vec, pos, theta, Bands::Divided(None), false, 1.0);
}

/// Interleaved (GPT-J / `LLAMA_ROPE_TYPE_NORM`) RoPE with Llama 3/3.1/3.2's
/// per-band frequency correction -- the combination real llama.cpp uses
/// for `general.architecture = "llama"` checkpoints that carry
/// `rope_freqs.weight`. Pairing is adjacent `(2*i, 2*i+1)` as in
/// [`apply_rope_interleaved`]; each band's angle is divided by
/// `freq_factors[i]` as in [`apply_rope_with_freq_factors`].
/// `freq_factors` all-`1.0` is mathematically identical to plain
/// `apply_rope_interleaved` (pinned by
/// `rope_interleaved_with_all_ones_freq_factors_matches_plain_interleaved`).
pub fn apply_rope_interleaved_with_freq_factors(
    vec: &mut [f32],
    pos: usize,
    theta: f32,
    freq_factors: &[f32],
) {
    rope_pairs(
        vec,
        pos,
        theta,
        Bands::Divided(Some(freq_factors)),
        false,
        1.0,
    );
}

/// `ggml_rope_multi` in `GGML_ROPE_TYPE_MROPE` or `GGML_ROPE_TYPE_IMROPE`
/// mode on one head: NEOX pairs (`rotate_pairs(n_dims, n_dims / 2)`),
/// band `i` turned by the angle of position stream `band_stream[i]` of
/// `pos` (`[t, h, w, e]` in ggml's order, the section-major rows of
/// `inp_pos`). Which band reads which stream is the model's sections and
/// mode (`frink_models::mrope::band_stream`); this only rotates.
///
/// A token's streams are `[p, p, p, 0]`, and every band then turns as
/// [`apply_rope_with_freq_factors`] turns it at `p`, except a band on the
/// fourth stream, which is at position 0. An image row's streams differ
/// (`t`, its row, its column): that is what this exists for.
pub fn apply_mrope(
    vec: &mut [f32],
    pos: [usize; 4],
    band_stream: &[u8],
    theta: f32,
    freq_factors: Option<&[f32]>,
) {
    assert_eq!(
        band_stream.len(),
        vec.len() / 2,
        "one stream per rotation band (dim/2)"
    );
    assert!(band_stream.iter().all(|&s| s < 4), "four position streams");
    rope_pairs_streams(
        vec,
        pos,
        |i| usize::from(band_stream[i]),
        theta,
        Bands::Divided(freq_factors),
        true,
        1.0,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn head(dim: usize, seed: u32) -> Vec<f32> {
        (0..dim)
            .map(|i| (((i as u32).wrapping_mul(2654435761) ^ seed) % 1000) as f32 / 250.0 - 2.0)
            .collect()
    }

    /// `rope_yarn` and the per-band divisors are one rotation in exact
    /// arithmetic, times the magnitude the divisors leave to the caller;
    /// the bands must straddle the ramp for either side to be seen.
    #[test]
    fn yarn_is_the_divisor_rotation_times_its_magnitude() {
        let scaling = YarnScaling::new(4.0, 64);
        let ff = super::super::yarn_freq_factors(scaling, 16, 500.0);
        assert!(
            ff.iter().any(|f| *f < 1.01) && ff.iter().any(|f| *f > 3.9),
            "{ff:?}"
        );
        let magnitude = 1.0 + 0.1 * 4f32.ln();
        for (attn_factor, scale) in [(1.0, magnitude), (1.0 / magnitude, 1.0)] {
            let yarn = Yarn::new(scaling, 16, 500.0, attn_factor);
            for p in [0usize, 1, 77, 900] {
                let mut want = head(16, p as u32);
                let mut got = want.clone();
                apply_rope_interleaved_with_freq_factors(&mut want, p, 500.0, &ff);
                apply_rope_interleaved_yarn(&mut got, p, 500.0, &yarn, false);
                for (g, w) in got.iter().zip(&want) {
                    assert!((g - w * scale).abs() < 2e-3, "p {p}: {g} against {w}");
                }
            }
        }
    }

    /// Every band on one stream at `p` is NEOX at `p`, bit for bit, with
    /// and without per-band divisors: the one-stream cache and the
    /// four-stream one are the same arithmetic.
    #[test]
    fn mrope_with_every_stream_at_one_position_is_neox_bit_for_bit() {
        let ff: Vec<f32> = (0..8).map(|i| 1.0 + i as f32 * 0.37).collect();
        for p in [0usize, 1, 7, 300, 40_000] {
            for streams in [[0u8; 8], [0, 1, 2, 3, 0, 1, 2, 3], [3, 3, 1, 0, 2, 1, 0, 2]] {
                let mut want = head(16, p as u32);
                let mut got = want.clone();
                apply_rope_with_freq_factors(&mut want, p, 10_000.0, &ff);
                apply_mrope(&mut got, [p; 4], &streams, 10_000.0, Some(&ff));
                assert_eq!(
                    got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "p {p} streams {streams:?}"
                );
            }
        }
    }

    /// Band `i` at distinct positions is NEOX's band `i` at its own
    /// stream's position, bit for bit: the scalar twin of the four
    /// running angles is one NEOX rotation per stream, band picked out.
    #[test]
    fn each_band_turns_by_the_position_of_its_own_stream() {
        let pos = [5usize, 9, 12, 0];
        let streams = [0u8, 1, 1, 2, 2, 3, 0, 1];
        let x = head(16, 77);
        let mut got = x.clone();
        apply_mrope(&mut got, pos, &streams, 100.0, None);
        for (i, &s) in streams.iter().enumerate() {
            let mut neox = x.clone();
            apply_rope(&mut neox, pos[usize::from(s)], 100.0);
            assert_eq!(
                (got[i].to_bits(), got[i + 8].to_bits()),
                (neox[i].to_bits(), neox[i + 8].to_bits()),
                "band {i} on stream {s}"
            );
        }
        // And the streams are not all one position: some band moved.
        let mut at_t = x.clone();
        apply_rope(&mut at_t, pos[0], 100.0);
        assert_ne!(got, at_t);
    }
}
