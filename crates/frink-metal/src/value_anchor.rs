//! Quark's value residual on the device (`quark.cpp:120-150`): every layer
//! after the first gates its values and adds a mix of layer 0's of the same
//! token. `frink_models::value_anchor` is the host's.
//!
//! ```text
//!   z    = W_z x / sqrt(n_embd)
//!   v[g] = v[g] * 2 sigmoid(z[g]) + sum_h (tanh(z[g, h]) + lambda[g, h]) v0[h]
//! ```
//!
//! Layer 0's values live in a buffer of the launch for as long as it runs and
//! nowhere else, so the layers of a model with one run in one launch or none.

use std::sync::Arc;

use crate::bind::{bind, elementwise, f, u, At, Dev, Enc};
use crate::gpu::{ensure_pipeline, resident_f32_shared, MatvecLaunch, MetalError};
use crate::mem_ranges::MemRanges;
use crate::ssm_decode::SsmProj;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder};

const ANCHOR_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void anchor_keep(
    device const float* v [[buffer(0)]],
    device float* v0 [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) {
        v0[i] = v[i];
    }
}

// Each row of `z` in place, `n_kv * (1 + n_kv_0)` wide: the heads' gates,
// then their weights over layer 0's heads.
kernel void anchor_weights(
    device float* z [[buffer(0)]],
    device const float* lambda [[buffer(1)]],
    constant uint& n_kv [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    constant float& scale [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) {
        return;
    }
    const uint o = i % width;
    const float x = z[i] * scale;
    z[i] = o < n_kv ? (1.0f / (1.0f + exp(-x))) * 2.0f : precise::tanh(x) + lambda[o - n_kv];
}

// One thread per channel of a head of a row, over the weights above.
kernel void anchor_mix(
    device float* v [[buffer(0)]],
    device const float* v0 [[buffer(1)]],
    device const float* w [[buffer(2)]],
    constant uint& n_kv [[buffer(3)]],
    constant uint& n_kv_0 [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    constant uint& n [[buffer(6)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) {
        return;
    }
    const uint head = i / head_dim;
    const uint c = i - head * head_dim;
    const uint row = head / n_kv;
    const uint g = head - row * n_kv;
    w += (size_t)row * n_kv * (1 + n_kv_0);
    v0 += (size_t)row * n_kv_0 * head_dim + c;
    float sum = 0.0f;
    for (uint h = 0; h < n_kv_0; ++h) {
        sum += v0[h * head_dim] * w[n_kv + g * n_kv_0 + h];
    }
    v[i] = v[i] * w[g] + sum;
}
"#;

/// An attention layer's part in the value residual, with a matvec for a
/// decode token or a GEMM for a prompt batch.
pub enum ValueAnchorMetal<'a, P = MatvecLaunch<'a>> {
    /// Layer 0, whose values the others read.
    Source,
    Mix(AnchorMixMetal<'a, P>),
}

/// A later layer's weights.
pub struct AnchorMixMetal<'a, P = MatvecLaunch<'a>> {
    /// `[n_kv * (1 + n_kv_0), n_embd]`.
    pub z: P,
    /// `[n_kv][n_kv_0]`.
    pub lambda: &'a Arc<[f32]>,
    /// Layer 0's K/V head count.
    pub n_kv_0: usize,
}

impl<P: SsmProj> ValueAnchorMetal<'_, P> {
    /// Floats a row of the mix's logits takes.
    pub(crate) fn logits(&self) -> usize {
        match self {
            Self::Source => 0,
            Self::Mix(m) => m.z.out_rows(),
        }
    }

    /// Whether the widths agree for a layer of `n_kv` heads over a stream of
    /// `hidden` channels.
    fn fits(&self, hidden: usize, n_kv: usize) -> bool {
        match self {
            Self::Source => true,
            Self::Mix(m) => {
                m.n_kv_0 > 0
                    && m.z.in_cols() == hidden
                    && m.z.out_rows() == n_kv * (1 + m.n_kv_0)
                    && m.lambda.len() == n_kv * m.n_kv_0
            }
        }
    }
}

/// Whether the layers of one launch hold together, each given as its anchor
/// and its K/V head count: none has one, or the first is the source and every
/// later one mixes that many heads.
pub(crate) fn anchors_fit<'l, 'a: 'l, P: SsmProj + 'l>(
    mut layers: impl Iterator<Item = (Option<&'l ValueAnchorMetal<'a, P>>, usize)>,
    hidden: usize,
) -> bool {
    let source = match layers.next() {
        Some((Some(ValueAnchorMetal::Source), n_kv)) => Some(n_kv),
        Some((Some(ValueAnchorMetal::Mix(_)), _)) => return false,
        _ => None,
    };
    layers.all(|(anchor, n_kv)| match (source, anchor) {
        (None, None) => true,
        (Some(first), Some(a @ ValueAnchorMetal::Mix(m))) => {
            m.n_kv_0 == first && a.fits(hidden, n_kv)
        }
        _ => false,
    })
}

/// Where a layer's step of the residual reads and writes.
pub(crate) struct AnchorBufs<'b> {
    /// The layer's normed input rows.
    pub x: &'b ProtocolObject<dyn MTLBuffer>,
    /// Room for [`ValueAnchorMetal::logits`] floats a row.
    pub z: &'b ProtocolObject<dyn MTLBuffer>,
    /// `wv`'s rows, replaced by the ones the layer attends over.
    pub v: &'b ProtocolObject<dyn MTLBuffer>,
    /// Layer 0's.
    pub v0: &'b ProtocolObject<dyn MTLBuffer>,
}

/// The layer's step over `rows` rows, between `wv` and the K/V append.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_value_anchor<P: SsmProj>(
    enc: &Enc,
    mrs: &mut MemRanges,
    dev: &Dev,
    anchor: &ValueAnchorMetal<'_, P>,
    b: &AnchorBufs<'_>,
    n_kv: usize,
    head_dim: usize,
    rows: usize,
) -> Result<(), MetalError> {
    let n = rows * n_kv * head_dim;
    let m = match anchor {
        ValueAnchorMetal::Source => {
            mrs.begin_op(enc, &[b.v], &[b.v0]);
            let pipe = ensure_pipeline(dev, ANCHOR_SRC, "anchor_keep")?;
            enc.setComputePipelineState(&pipe.0);
            bind(enc, &[At::of(b.v), At::of(b.v0)], &[u(n)]);
            elementwise(enc, n);
            mrs.end_op(&[b.v], &[b.v0]);
            return Ok(());
        }
        ValueAnchorMetal::Mix(m) => m,
    };
    let lambda = resident_f32_shared(dev, m.lambda)?;
    let width = m.z.out_rows();
    mrs.begin_op(enc, &[b.x], &[b.z]);
    m.z.encode(enc, dev, b.x, b.z, rows)?;
    mrs.end_op(&[b.x], &[b.z]);

    mrs.begin_op(enc, &[b.z], &[b.z]);
    let pipe = ensure_pipeline(dev, ANCHOR_SRC, "anchor_weights")?;
    enc.setComputePipelineState(&pipe.0);
    let scale = 1.0 / (m.z.in_cols() as f32).sqrt();
    bind(
        enc,
        &[At::of(b.z), At::of(&lambda.buffer)],
        &[u(n_kv), u(width), u(rows * width), f(scale)],
    );
    elementwise(enc, rows * width);
    mrs.end_op(&[b.z], &[b.z]);

    mrs.begin_op(enc, &[b.v, b.v0, b.z], &[b.v]);
    let pipe = ensure_pipeline(dev, ANCHOR_SRC, "anchor_mix")?;
    enc.setComputePipelineState(&pipe.0);
    bind(
        enc,
        &[At::of(b.v), At::of(b.v0), At::of(b.z)],
        &[u(n_kv), u(m.n_kv_0), u(head_dim), u(n)],
    );
    elementwise(enc, n);
    mrs.end_op(&[b.v, b.v0, b.z], &[b.v]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bind::testing::{buf, noise, read, run, within, EPS};

    /// The bound on what the kernels may be off, from the Metal Shading
    /// Language's own numbers for single precision with fast math: `exp` 3 +
    /// floor(|2x|) ulps, `precise::tanh` 5, a quotient 2.5, and half an ulp
    /// for each sum and product. An ulp is at most `2 EPS` of the value.
    /// `z` carries `off_z` into them.
    fn gate(z: f64, off_z: f64) -> (f64, f64) {
        let s = 1.0 / (1.0 + (-z).exp());
        let exp_ulps = 3.0 + (2.0 * z).abs().floor();
        let of_exp = (1.0 - s) * (2.0 * exp_ulps * EPS + off_z);
        (2.0 * s, 2.0 * s * (of_exp + EPS + 5.0 * EPS + EPS))
    }

    fn weight(z: f64, off_z: f64, lambda: f64) -> (f64, f64) {
        let t = z.tanh();
        let sum = t + lambda;
        let off = 10.0 * EPS * t.abs() + (1.0 - t * t) * off_z;
        (sum, off + EPS * (sum.abs() + off))
    }

    /// Three rows of two heads over layer 0's three, against the formula in
    /// `f64`: each token reads its own row of layer 0's values, each head its
    /// own gate and its own weights.
    #[test]
    #[ignore = "needs a real Metal GPU"]
    fn each_head_gates_its_values_and_mixes_layer_0s_of_its_token() {
        let (n_kv, n_kv_0, hd, rows, hidden) = (2usize, 3usize, 40usize, 3usize, 4usize);
        let width = n_kv * (1 + n_kv_0);
        // A diagonal-like matrix of powers of two makes the product exact, so
        // the bound is the two new kernels' alone.
        let w: Vec<f32> = (0..width * hidden)
            .map(|i| {
                if i % hidden == (i / hidden) % hidden {
                    0.5
                } else {
                    0.0
                }
            })
            .collect();
        let bytes = crate::host_copy::bytes_of(&w);
        let meta = crate::gpu::matvec_launch_meta("F32").expect("F32");
        let z = MatvecLaunch {
            kernel_src: meta.0,
            fn_name: meta.1,
            block_bytes: meta.2,
            block_elems: meta.3,
            weights: bytes,
            rows: width,
            row_bytes: hidden * 4,
            rows_per_tg: meta.4,
            scale: None,
        };
        let lambda: Arc<[f32]> = noise(n_kv * n_kv_0, 3, 1.0).into();
        let x = noise(rows * hidden, 5, 12.0);
        let v = noise(rows * n_kv * hd, 7, 3.0);
        let v0 = noise(rows * n_kv_0 * hd, 9, 3.0);
        let mut got = Vec::new();
        for r in 0..rows {
            // A matvec is one row, so the rows go one by one at their own
            // place; the prefill's GEMM is `quark_metal.rs`'s.
            let of = |p: &[f32], n: usize| p[r * n..(r + 1) * n].to_vec();
            let (x, v, first) = (of(&x, hidden), of(&v, n_kv * hd), of(&v0, n_kv_0 * hd));
            let mut out = None;
            run(|enc, dev| {
                let (xb, vb) = (buf(dev, &x), buf(dev, &v));
                let (kept, zb) = (buf(dev, &[7.0; 120]), buf(dev, &[7.0; 8]));
                let mrs = &mut MemRanges::new();
                let source = buf(dev, &first);
                let b = |v, v0| AnchorBufs {
                    x: &xb,
                    z: &zb,
                    v,
                    v0,
                };
                let source_layer = ValueAnchorMetal::<MatvecLaunch<'_>>::Source;
                let at = b(&*source, &*kept);
                encode_value_anchor(enc, mrs, dev, &source_layer, &at, n_kv_0, hd, 1).unwrap();
                let mix = ValueAnchorMetal::Mix(AnchorMixMetal {
                    z: MatvecLaunch { ..z },
                    lambda: &lambda,
                    n_kv_0,
                });
                encode_value_anchor(enc, mrs, dev, &mix, &b(&*vb, &*kept), n_kv, hd, 1).unwrap();
                out = Some(vb);
            });
            got.extend(read(&out.unwrap(), n_kv * hd));
        }
        let mut want = Vec::new();
        for (i, &v) in v.iter().enumerate() {
            let (head, c) = (i / hd, i % hd);
            let (r, g) = (head / n_kv, head % n_kv);
            // `W_z x / sqrt(4)`, both exact here.
            let z = |o: usize| f64::from(x[r * hidden + o % hidden]) * 0.25;
            let (s, off_s) = gate(z(g), 0.0);
            let v = f64::from(v);
            let (mut sum, mut off, mut size) = (v * s, v.abs() * off_s, (v * s).abs());
            for h in 0..n_kv_0 {
                let k = g * n_kv_0 + h;
                let (m, off_m) = weight(z(n_kv + k), 0.0, f64::from(lambda[k]));
                let a = f64::from(v0[(r * n_kv_0 + h) * hd + c]);
                sum += a * m;
                off += a.abs() * off_m;
                size += (a * m).abs();
            }
            // One product and at most `n_kv_0` sums on every term, in
            // whichever order the compiler puts them.
            want.push((sum, off + (n_kv_0 + 2) as f64 * EPS * (size + off)));
        }
        within(&got, &want, "v");
    }

    /// A launch that starts past layer 0, or a layer without its part, has no
    /// values to mix.
    #[test]
    fn a_launch_has_the_source_first_and_a_mix_everywhere_else() {
        struct Proj(usize, usize);
        impl SsmProj for Proj {
            fn out_rows(&self) -> usize {
                self.0
            }
            fn in_cols(&self) -> usize {
                self.1
            }
            fn encode(
                &self,
                _: &Enc,
                _: &Dev,
                _: &ProtocolObject<dyn MTLBuffer>,
                _: &ProtocolObject<dyn MTLBuffer>,
                _: usize,
            ) -> Result<(), MetalError> {
                unreachable!("only the widths are read")
            }
        }
        let lambda: Arc<[f32]> = vec![0.0; 6].into();
        let mix = |n_kv_0: usize, hidden: usize| {
            ValueAnchorMetal::Mix(AnchorMixMetal {
                z: Proj(3 * (1 + n_kv_0), hidden),
                lambda: &lambda,
                n_kv_0,
            })
        };
        let (source, good) = (ValueAnchorMetal::Source, mix(2, 16));
        let fits =
            |l: &[(Option<&ValueAnchorMetal<'_, Proj>>, usize)]| anchors_fit(l.iter().copied(), 16);
        assert!(fits(&[(Some(&source), 2), (Some(&good), 3)]));
        assert!(fits(&[(None, 2), (None, 3)]));
        assert!(!fits(&[(Some(&good), 3)]), "no source");
        assert!(!fits(&[(Some(&source), 2), (None, 3)]), "a layer without");
        assert!(!fits(&[(None, 2), (Some(&good), 3)]), "a mix of nothing");
        assert!(
            !fits(&[(Some(&source), 4), (Some(&good), 3)]),
            "other heads"
        );
        assert!(!fits(&[(Some(&source), 2), (Some(&good), 2)]), "its heads");
        let narrow = mix(2, 8);
        assert!(!fits(&[(Some(&source), 2), (Some(&narrow), 3)]), "width");
    }
}
