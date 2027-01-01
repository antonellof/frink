//! RoPE on Metal: the pairing/width/scale type the kernels take, the
//! per-layer base-and-divisors type, the decode (one position) and
//! prefill (many positions) kernels, their encoders, and the host-upload
//! launchers the parity tests use.
//!
//! Moved out of `attn.rs` along the seam GitHub issue #149's kernel
//! follow-up touches first: the decode kernel dispatched one THREAD per
//! head and looped over every rotary pair inside it, which is why RoPE
//! cost a Gemma-2-2B token more GPU time than its attention did.

use crate::attn::{upload_f32, RowsAt};
use crate::dispatch::dispatch_counted;
use crate::gpu::{ensure_pipeline, shared_metal, MetalError};
pub(crate) use crate::rope_positions::EncodedPositions;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLDevice, MTLSize,
};
use std::ptr::NonNull;
use std::sync::Arc;

/// RoPE pairing convention for Metal kernels. Mirrors
/// `frink_models::config::RopeLayout` / llama.cpp `llama_rope_type`
/// without pulling models into this crate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetalRopeLayout {
    /// Adjacent pairs `(2*i, 2*i+1)` — `LLAMA_ROPE_TYPE_NORM`.
    Norm,
    /// Split-half pairs `(i, i+half)` — `LLAMA_ROPE_TYPE_NEOX`.
    Neox,
}

/// Everything the Metal RoPE kernels need beyond the base frequency:
/// the pairing convention, the rotary width, and ggml `rope_yarn`'s
/// magnitude scale.
///
/// Threaded as one value because all three are properties of the same
/// `ggml_rope_ext` call. `rot_dim` is ggml `n_dims` (`hparams.n_rot`,
/// GGUF `<arch>.rope.dimension_count`): channels `[n_rot, head_dim)` are
/// copied through untouched, exactly as `kernel_rope_norm`'s else-branch
/// does. `attn_factor` is ggml's `mscale`, folded into `cos`/`sin`
/// inside `rope_yarn`, so it *cannot* reach the pass-through channels —
/// scaling the whole head instead is a different graph, and was one on
/// the CPU side until `frink parity` caught it (Phi-4-mini, 96 of 128
/// dims rotated at `attn_factor` 1.1902).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MetalRope {
    pub layout: MetalRopeLayout,
    /// Rotary width when narrower than `head_dim`; `None` = whole head.
    pub rot_dim: Option<usize>,
    /// ggml `rope_yarn` `mscale` / llama.cpp `yarn_attn_factor`.
    /// `1.0` for every architecture that does not set the key.
    pub attn_factor: f32,
    /// YaRN mixed in the kernel. A caller that folds it into the divisors
    /// instead gets angles whose last bits are not ggml-metal's.
    pub yarn: Option<MetalYarn>,
}

/// ggml's `rope_yarn`: how far a pair's angle is scaled by `freq_scale`,
/// ramped over the pairs `low` to `high`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MetalYarn {
    pub freq_scale: f32,
    pub ext_factor: f32,
    pub low: f32,
    pub high: f32,
}

impl MetalYarn {
    /// What leaves an angle as it is.
    const NONE: Self = Self {
        freq_scale: 1.0,
        ext_factor: 0.0,
        low: 0.0,
        high: 0.0,
    };
}

impl MetalRope {
    /// Whole-head rotation with no magnitude scale — what every
    /// architecture except the Phi-3/Phi-4 family wants.
    pub fn new(layout: MetalRopeLayout) -> Self {
        Self {
            layout,
            rot_dim: None,
            attn_factor: 1.0,
            yarn: None,
        }
    }

    /// Same rotation, but `attn_factor` already multiplied into q/k by
    /// the caller. Rotation is linear, so pre-scaling the rotated
    /// channels host-side is identical to folding `mscale` into
    /// `cos`/`sin` here — but doing both would square it.
    pub fn attn_factor_applied_by_caller(self) -> Self {
        Self {
            attn_factor: 1.0,
            ..self
        }
    }

    /// This rotation on one layer: with the layer's own magnitude, if it
    /// has one.
    pub(crate) fn on(self, layer: &LayerRope<'_>) -> Self {
        Self {
            attn_factor: layer.attn_factor.unwrap_or(self.attn_factor),
            ..self
        }
    }

    /// `n_dims` as the kernels want it: `0` means "whole head".
    fn rot_dim_uniform(&self) -> u32 {
        self.rot_dim.unwrap_or(0) as u32
    }
}

/// The half of a RoPE call that varies from LAYER to layer: the
/// frequency base and the per-band divisors. [`MetalRope`] carries the
/// half that does not (pairing, rotary width), so a
/// fused stack takes one `MetalRope` and one of these per layer.
///
/// Both halves live in one struct because they vary TOGETHER and
/// llama.cpp varies them together (`llama-model.cpp:2029-2035`,
/// mirrored by `frink_models::config::ModelConfig::layer_rope`).
/// Splitting them is what this type exists to prevent: the fused stacks
/// used to take a per-layer `rope_theta` beside ONE `freq_factors`
/// slice for the whole run, so a model whose sliding layers scale
/// differently from its full-attention ones (Gemma-3 4B/12B/27B:
/// `rope_scaling {linear, factor 8}` on the full layers, unscaled on
/// the sliding ones) could not ride them at all. Answering the base
/// question without answering the divisor question no longer compiles.
///
/// **An `Option<LayerRope>` of `None` means this layer does not rotate
/// at all** -- llama.cpp's per-layer `use_rope`, which six
/// architectures upstream gate (`frink_models::rope_layers`). It is
/// spelled as the absence of the whole struct rather than as a `bool`
/// beside it, so a fused stack cannot take a base and divisors for a
/// layer it must not rotate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayerRope<'a> {
    /// This layer's RoPE frequency base (`rope_theta`, or
    /// `rope_theta_swa` on a sliding layer).
    pub theta: f32,
    /// This layer's per-band divisors (`rope_freqs.weight`, folded with
    /// any linear `freq_scale`), `n_rot/2` long. `None` = divide by
    /// nothing.
    pub freq_factors: Option<&'a Arc<[f32]>>,
    /// This layer's [`MetalRope::attn_factor`], where it is not the
    /// launch's: Quark's layers that rest have YaRN's magnitude and those
    /// that slide have none.
    pub attn_factor: Option<f32>,
}

/// [`LayerRope`] as the private encoders take it, once the divisors are
/// already a resident device buffer: the rotation on this layer
/// ([`MetalRope::on`]), the frequency base and that buffer, or `None` for a
/// layer that does not rotate.
///
/// One `Option` around the pair rather than an `Option<f32>` beside an
/// `Option<&Buffer>`, because "no base" and "no divisors" are different
/// questions and only the outer one decides whether a dispatch happens.
pub(crate) type EncodedRope<'a> =
    Option<(MetalRope, f32, Option<&'a ProtocolObject<dyn MTLBuffer>>)>;

// Norm (interleaved) and NeoX (split-half) pairing are one templated
// kernel, instantiated twice, so `encode_rope` only swaps the entry
// point. Math mirrors `frink_core::attention::{apply_rope_interleaved,
// apply_rope}` -- no Candle / third-party RoPE dependency.
//
// ONE THREAD PER ROTARY PAIR. The previous kernels dispatched one thread
// per head -- threadgroups of width 1 -- and looped over every pair
// inside it, `pow` + `sin` + `cos` per iteration: 128 serial
// transcendentals per thread on a 256-wide head, on 1/32 of each SIMD
// unit. Measured serialized (`crate::kernel_bench`) that was 61.6 us
// for Gemma-2-2B's 8+4 heads and 21.4 us for Llama-3.2-3B's 24+8,
// against llama.cpp's 2 x 2.8 us for the same rotation. The per-pair
// arithmetic is unchanged, expression for expression, so the result
// is the same; only the thread it runs on differs.
//
// Two destinations (buffers 0 and 9) because every decode call site
// ropes Q and then K with the same theta, position and freq factors,
// and RoPE touches each head independently, so the two are one
// dispatch (GitHub issue #149). A caller with one destination passes
// `n_heads2 = 0`. `n_tokens > 1` is the prefill shape, heads packed
// `[token][head][head_dim]` from `base_pos`; decode is `n_tokens = 1`.
const ROPE_KERNEL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

// `MetalYarn`.
struct Yarn {
    float freq_scale;
    float ext_factor;
    float low;
    float high;
};

// NEOX = false: adjacent pairs `(2i, 2i+1)`, ggml `kernel_rope_norm`.
// NEOX = true: split-half pairs `(i, i + n_dims/2)`, `kernel_rope_neox`.
// ggml `n_dims` (`rot_dim`) scopes both the pairing and the frequency
// exponent: channels `[n_dims, head_dim)` pass through untouched, and
// `mscale` (ggml `rope_yarn`'s attn_factor) is folded into cos/sin so
// it reaches the rotated channels only.
template <bool NEOX>
kernel void rope_pairs(
    device float* vecs [[buffer(0)]],
    constant uint& n_heads [[buffer(1)]],
    constant uint& head_dim [[buffer(2)]],
    constant float& theta [[buffer(3)]],
    constant uint& base_pos [[buffer(4)]],
    device const float* freq_factors [[buffer(5)]],
    constant uint& use_freq_factors [[buffer(6)]],
    constant uint& rot_dim [[buffer(7)]],
    constant float& mscale [[buffer(8)]],
    device float* vecs2 [[buffer(9)]],
    constant uint& n_heads2 [[buffer(10)]],
    constant uint& n_tokens [[buffer(11)]],
    device const uint4* streams [[buffer(12)]],
    device const uint* band_stream [[buffer(13)]],
    constant uint& use_streams [[buffer(14)]],
    constant Yarn& yarn [[buffer(15)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint i = gid.x;
    const uint h = gid.y;
    const uint t = gid.z;
    uint rot = (rot_dim == 0u || rot_dim > head_dim) ? head_dim : rot_dim;
    uint half_dim = rot / 2u;
    if (i >= half_dim || h >= n_heads + n_heads2 || t >= n_tokens) return;
    // Heads [0, n_heads) rotate `vecs`; [n_heads, n_heads + n_heads2)
    // rotate `vecs2`. Distinct buffers, so the two ranges never alias.
    const bool second = h >= n_heads;
    device float* base = second ? vecs2 : vecs;
    const uint head = second ? (h - n_heads) : h;
    const uint heads_here = second ? n_heads2 : n_heads;
    device float* vec = base + (t * heads_here + head) * head_dim;
    // A text row is at `base_pos + t` on every band. An embedding row
    // (`use_streams`, `crate::rope_positions`) has four position streams
    // `[t, h, w, e]`, and band `i` turns by the one `band_stream[i]`
    // names (ggml `rope_multi`'s sector rule, `ggml_mrope_cache_init`).
    const uint pos = use_streams != 0u ? streams[t][band_stream[i]] : base_pos + t;
    // ggml-metal's order (`kernel_rope_norm`): its last bits are the
    // angle's, and `1 / pow(theta, x)` has others.
    const float inv_ndims = -1.0f / float(rot);
    float angle = float(pos) * pow(theta, inv_ndims * float(2u * i));
    if (use_freq_factors != 0u) {
        angle /= freq_factors[i];
    }
    // `rope_yarn`.
    const float extrap = angle;
    angle = yarn.freq_scale * extrap;
    if (yarn.ext_factor != 0.0f) {
        const float y = (float(i) - yarn.low) / max(0.001f, yarn.high - yarn.low);
        const float mix = (1.0f - min(1.0f, max(0.0f, y))) * yarn.ext_factor;
        angle = angle * (1 - mix) + extrap * mix;
    }
    float s = sin(angle) * mscale;
    float c = cos(angle) * mscale;
    const uint ia = NEOX ? i : 2u * i;
    const uint ib = NEOX ? (i + half_dim) : (2u * i + 1u);
    float a = vec[ia];
    float b = vec[ib];
    vec[ia] = a * c - b * s;
    vec[ib] = a * s + b * c;
}

template [[host_name("rope_norm_pairs")]] kernel void rope_pairs<false>(
    device float*, constant uint&, constant uint&, constant float&, constant uint&,
    device const float*, constant uint&, constant uint&, constant float&, device float*,
    constant uint&, constant uint&, device const uint4*, device const uint*,
    constant uint&, constant Yarn&, uint3);
template [[host_name("rope_neox_pairs")]] kernel void rope_pairs<true>(
    device float*, constant uint&, constant uint&, constant float&, constant uint&,
    device const float*, constant uint&, constant uint&, constant float&, device float*,
    constant uint&, constant uint&, device const uint4*, device const uint*,
    constant uint&, constant Yarn&, uint3);
"#;

/// The kernel (source, entry point) for a pairing convention. One
/// table, read by both encoders and by the prefill pipeline warm-up;
/// one kernel serves decode (`n_tokens = 1`) and prefill.
pub(crate) fn rope_kernel(layout: MetalRopeLayout) -> (&'static str, &'static str) {
    match layout {
        MetalRopeLayout::Norm => (ROPE_KERNEL_SRC, "rope_norm_pairs"),
        MetalRopeLayout::Neox => (ROPE_KERNEL_SRC, "rope_neox_pairs"),
    }
}

/// Threads per threadgroup along the rotary-pair axis. Pairs per head
/// are 32 (d=64) to 128 (d=256), so 32 keeps every threadgroup full
/// for every head width the kernels serve and never idles a lane on a
/// partial-rotary width such as Phi-3's 48.
const ROPE_PAIRS_PER_THREADGROUP: usize = 32;

/// ggml sizes `rope_freqs` (`src2` in `kernel_rope_norm`) by the ROTARY
/// width: it is indexed `[i0/2]` for `i0 < n_dims`, so it carries
/// `n_rot/2` entries, which is narrower than `head_dim/2` under partial
/// rotary. Checking it against the head width instead rejects every
/// Phi-3/Phi-4 checkpoint at the door.
pub(crate) fn assert_freq_factors_len(
    freq_factors: Option<&[f32]>,
    rope: MetalRope,
    head_dim: usize,
) {
    if let Some(ff) = freq_factors {
        assert_eq!(ff.len(), rope.rot_dim.unwrap_or(head_dim) / 2);
    }
}

#[allow(clippy::too_many_arguments)]
/// One RoPE destination: `n_heads` contiguous `head_dim` f32 heads.
pub(crate) struct RopeTarget<'a> {
    pub(crate) vecs: &'a ProtocolObject<dyn MTLBuffer>,
    pub(crate) n_heads: u32,
}

/// RoPE one or two destinations in a SINGLE dispatch.
///
/// Every call site rotates Q and then K with the same `theta`, `pos`,
/// `head_dim` and `freq_factors`, into different buffers, and RoPE is
/// independent per head -- so the pair is one dispatch, not two. Taking
/// `second` as a parameter rather than adding a fused twin is what keeps
/// the single- and two-destination paths from drifting: there is one
/// kernel and one encoder, and `None` simply makes the second range
/// empty.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_rope(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    rope: MetalRope,
    first: RopeTarget<'_>,
    second: Option<RopeTarget<'_>>,
    head_dim: u32,
    theta: f32,
    pos: u32,
    freq_factors: Option<&ProtocolObject<dyn MTLBuffer>>,
) -> Result<(), MetalError> {
    encode_rope_grid(
        encoder,
        device,
        rope,
        (first, 0),
        second,
        head_dim,
        theta,
        EncodedPositions::Run(pos),
        1,
        freq_factors,
    )
}

/// RoPE `n_tokens` rows in one dispatch, each at the position
/// `positions` gives it (`crate::rope_positions`): `vecs` is
/// `[n_tokens, n_heads, head_dim]`. The prefill shape of
/// [`encode_rope`], on the same kernel. Bound `head_dim - n_rot` floats
/// in, the channels turned are a head's trailing ones.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_rope_batch<'a>(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    rope: MetalRope,
    vecs: impl Into<RowsAt<'a>>,
    n_heads: u32,
    head_dim: u32,
    theta: f32,
    positions: EncodedPositions<'_>,
    n_tokens: u32,
    freq_factors: Option<&ProtocolObject<dyn MTLBuffer>>,
) -> Result<(), MetalError> {
    if n_tokens == 0 {
        return Ok(());
    }
    let RowsAt { buf: vecs, bytes } = vecs.into();
    encode_rope_grid(
        encoder,
        device,
        rope,
        (RopeTarget { vecs, n_heads }, bytes),
        None,
        head_dim,
        theta,
        positions,
        n_tokens,
        freq_factors,
    )
}

/// The one encoder behind [`encode_rope`] and [`encode_rope_batch`]:
/// a grid of (rotary pair, head across both destinations, token), the
/// first destination from a byte offset.
#[allow(clippy::too_many_arguments)]
fn encode_rope_grid(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    rope: MetalRope,
    (first, first_bytes): (RopeTarget<'_>, usize),
    second: Option<RopeTarget<'_>>,
    head_dim: u32,
    theta: f32,
    positions: EncodedPositions<'_>,
    n_tokens: u32,
    freq_factors: Option<&ProtocolObject<dyn MTLBuffer>>,
) -> Result<(), MetalError> {
    let vecs = first.vecs;
    let n_heads = first.n_heads;
    // With no second destination the kernel's `h < n_heads` branch is the
    // only reachable one, so binding `vecs` again at index 9 is a valid
    // buffer the kernel never reads.
    let (vecs2, n_heads2) = match &second {
        Some(t) => (t.vecs, t.n_heads),
        None => (vecs, 0),
    };
    let (src, name) = rope_kernel(rope.layout);
    let pipe = ensure_pipeline(device, src, name)?;
    encoder.setComputePipelineState(&pipe.0);
    // SAFETY: arguments bound as `crate::host_copy` says.
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(vecs), first_bytes, 0);
        let mut n_heads_u = n_heads;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut n_heads_u as *mut u32 as *mut _).unwrap(),
            4,
            1,
        );
        let mut head_dim_u = head_dim;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut head_dim_u as *mut u32 as *mut _).unwrap(),
            4,
            2,
        );
        let mut theta_f = theta;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut theta_f as *mut f32 as *mut _).unwrap(),
            4,
            3,
        );
        let mut pos_u = match positions {
            EncodedPositions::Run(start) => start,
            EncodedPositions::Streams { .. } => 0,
        };
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut pos_u as *mut u32 as *mut _).unwrap(),
            4,
            4,
        );
        if let Some(ff) = freq_factors {
            encoder.setBuffer_offset_atIndex(Some(ff), 0, 5);
            let mut use_ff = 1u32;
            encoder.setBytes_length_atIndex(
                NonNull::new(&mut use_ff as *mut u32 as *mut _).unwrap(),
                4,
                6,
            );
        } else {
            // Unused device buffer slot — bind a 4-byte scratch so index 5 is valid.
            let mut scratch = [0u8; 4];
            encoder.setBytes_length_atIndex(
                NonNull::new(scratch.as_mut_ptr() as *mut _).unwrap(),
                4,
                5,
            );
            let mut use_ff = 0u32;
            encoder.setBytes_length_atIndex(
                NonNull::new(&mut use_ff as *mut u32 as *mut _).unwrap(),
                4,
                6,
            );
        }
        let mut rot_dim_u = rope.rot_dim_uniform();
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut rot_dim_u as *mut u32 as *mut _).unwrap(),
            4,
            7,
        );
        let mut mscale_f = rope.attn_factor;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut mscale_f as *mut f32 as *mut _).unwrap(),
            4,
            8,
        );
        encoder.setBuffer_offset_atIndex(Some(vecs2), 0, 9);
        let mut n_heads2_u = n_heads2;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut n_heads2_u as *mut u32 as *mut _).unwrap(),
            4,
            10,
        );
        let mut n_tokens_u = n_tokens;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut n_tokens_u as *mut u32 as *mut _).unwrap(),
            4,
            11,
        );
        let mut use_streams = match positions {
            EncodedPositions::Run(_) => {
                // Unread with `use_streams = 0`: two 16-byte scratches so
                // slots 12 and 13 are valid bindings.
                let mut scratch = [0u8; 16];
                for index in [12, 13] {
                    encoder.setBytes_length_atIndex(
                        NonNull::new(scratch.as_mut_ptr() as *mut _).unwrap(),
                        16,
                        index,
                    );
                }
                0u32
            }
            EncodedPositions::Streams { pos, band_stream } => {
                encoder.setBuffer_offset_atIndex(Some(pos), 0, 12);
                encoder.setBuffer_offset_atIndex(Some(band_stream), 0, 13);
                1u32
            }
        };
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut use_streams as *mut u32 as *mut _).unwrap(),
            4,
            14,
        );
        let mut yarn = rope.yarn.unwrap_or(MetalYarn::NONE);
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut yarn as *mut MetalYarn as *mut _).unwrap(),
            std::mem::size_of::<MetalYarn>(),
            15,
        );
    }
    // The pair axis is sized from the HEAD width, an upper bound on the
    // rotary width; the kernel derives the rotary width from `rot_dim`
    // and exits past it, so the rule lives in one place.
    let pairs_upper = (head_dim as usize).div_ceil(2);
    dispatch_counted(
        encoder,
        MTLSize {
            width: pairs_upper.div_ceil(ROPE_PAIRS_PER_THREADGROUP),
            height: (n_heads + n_heads2) as usize,
            depth: n_tokens as usize,
        },
        MTLSize {
            width: ROPE_PAIRS_PER_THREADGROUP,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}

/// Host-upload RoPE only (parity testing). Applies `layout` RoPE in-place
/// across `n_heads` packed heads in `vecs` (`n_heads * head_dim`).
pub fn launch_rope_heads_host(
    vecs: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    layout: MetalRope,
    theta: f32,
    pos: usize,
    freq_factors: Option<&[f32]>,
) -> Result<(), MetalError> {
    assert_eq!(vecs.len(), n_heads * head_dim);
    assert_freq_factors_len(freq_factors, layout, head_dim);
    let shared = shared_metal()?;
    let device = &shared.device;
    let buf = upload_f32(device, vecs)?;
    let ff_buf = match freq_factors {
        Some(ff) => Some(upload_f32(device, ff)?),
        None => None,
    };
    let cmd_buf = shared
        .queue
        .commandBuffer()
        .ok_or(MetalError::CommandFailed)?;
    let encoder = cmd_buf
        .computeCommandEncoder()
        .ok_or(MetalError::CommandFailed)?;
    encode_rope(
        &encoder,
        device,
        layout,
        RopeTarget {
            vecs: &buf,
            n_heads: n_heads as u32,
        },
        None,
        head_dim as u32,
        theta,
        pos as u32,
        ff_buf.as_deref(),
    )?;
    encoder.endEncoding();
    cmd_buf.commit();
    crate::dispatch::wait_counted(&cmd_buf);
    let out = crate::host_copy::read::<f32>(&buf, vecs.len());
    vecs.copy_from_slice(&out);
    Ok(())
}

/// Host-upload multi-pos RoPE (parity testing). Layout `[n_tokens, n_heads, head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn launch_rope_heads_batch_host(
    vecs: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    n_tokens: usize,
    layout: MetalRope,
    theta: f32,
    base_pos: usize,
    freq_factors: Option<&[f32]>,
) -> Result<(), MetalError> {
    assert_eq!(vecs.len(), n_tokens * n_heads * head_dim);
    assert_freq_factors_len(freq_factors, layout, head_dim);
    if n_tokens == 0 {
        return Ok(());
    }
    let shared = shared_metal()?;
    let device = &shared.device;
    let buf = upload_f32(device, vecs)?;
    let ff_buf = match freq_factors {
        Some(ff) => Some(upload_f32(device, ff)?),
        None => None,
    };
    let cmd_buf = shared
        .queue
        .commandBuffer()
        .ok_or(MetalError::CommandFailed)?;
    let encoder = cmd_buf
        .computeCommandEncoder()
        .ok_or(MetalError::CommandFailed)?;
    encode_rope_batch(
        &encoder,
        device,
        layout,
        &buf,
        n_heads as u32,
        head_dim as u32,
        theta,
        EncodedPositions::Run(base_pos as u32),
        n_tokens as u32,
        ff_buf.as_deref(),
    )?;
    encoder.endEncoding();
    cmd_buf.commit();
    crate::dispatch::wait_counted(&cmd_buf);
    let out = crate::host_copy::read::<f32>(&buf, vecs.len());
    vecs.copy_from_slice(&out);
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests;
