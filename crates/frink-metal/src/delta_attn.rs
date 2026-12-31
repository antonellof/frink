//! Kimi's delta attention, one layer of a batch at a time: the device's
//! side of `frink_models::delta_attn`.
//!
//! - [`KdaMetal`] describes one layer's.
//! - [`KdaStore`] is a layer's history: the delta state and the last inputs
//!   of its three convolutions.
//! - [`KdaPass`] encodes the layers of one batch.
//!
//! The matrix products are the crate's GEMMs, the delta rule is
//! `crate::gdn_chunk`'s with a decay a channel. What only these layers have
//! is here:
//!
//! | kernel        | `glm5-next.cpp`'s `build_kda_layer`, `kimi-linear.cpp` |
//! |---------------|--------------------------------------------------------|
//! | `kda_decay`   | the log decay of each key channel                      |
//! | `kda_sigmoid` | `beta`                                                 |
//! | `kda_write`   | `raon1-mini.cpp`: V by the write gate over `beta`      |

use std::sync::Arc;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder};

use crate::bind::{self, bind, elementwise, f, u, At, Dev};
use crate::gdn::{DeltaShape, GateAct, HeadMapKind};
use crate::gdn_chunk::{encode_delta_chunk, ChunkInputs, Decay};
use crate::gdn_head::{encode_conv_silu_strided, encode_l2_norm_heads_rows, ConvRows, UnitEps};
use crate::gdn_prefill::{cols_of, encode_gemm, raise, Enc};
use crate::gpu::{ensure_pipeline, resident_f32_shared, MetalError, MulMmSgLaunch};
use crate::scratch_pool::Scratch;

type Buf = Retained<ProtocolObject<dyn MTLBuffer>>;
type Buffer = ProtocolObject<dyn MTLBuffer>;

/// Kimi's delta attention. `d_inner` is `n_head * head_dim`.
pub struct KdaMetal<'a> {
    pub n_head: usize,
    pub head_dim: usize,
    pub d_conv: usize,
    pub qkv: [MulMmSgLaunch<'a>; 3],
    /// `ssm_conv1d_{q,k,v}`, `[d_inner][d_conv]` each.
    pub taps: [&'a Arc<[f32]>; 3],
    /// The decay gate, of one matrix or two.
    pub decay: Vec<MulMmSgLaunch<'a>>,
    /// `[d_inner]`.
    pub decay_bias: &'a Arc<[f32]>,
    /// `[n_head]`, negative.
    pub a: &'a Arc<[f32]>,
    /// `kda.gate_lower_bound`.
    pub lower_bound: Option<f32>,
    /// Whether a decay without a bound has its rate inside the softplus.
    pub rate_inside: bool,
    pub beta: MulMmSgLaunch<'a>,
    /// What a head's write gate has beyond `beta`, where it has its own.
    pub write: Option<MulMmSgLaunch<'a>>,
    /// The output gate, of one matrix or two.
    pub gate: Vec<MulMmSgLaunch<'a>>,
    /// `[head_dim]`, and its epsilon.
    pub norm: &'a Arc<[f32]>,
    pub rms_eps: f32,
    /// Of the unit norm of Q and K.
    pub l2_eps: f32,
    /// Whether that is a floor (`gdn_head::UnitEps`).
    pub l2_floor: bool,
    pub wo: MulMmSgLaunch<'a>,
}

impl KdaMetal<'_> {
    fn d_inner(&self) -> usize {
        self.n_head * self.head_dim
    }

    fn shape(&self) -> DeltaShape {
        DeltaShape {
            n_k_heads: self.n_head,
            n_v_heads: self.n_head,
            head_dim: self.head_dim,
            map: HeadMapKind::Tiled,
        }
    }

    fn fits(&self, d: usize) -> bool {
        let inner = self.d_inner();
        let chain = |m: &[MulMmSgLaunch<'_>]| match m {
            [one] => cols_of(one) == d && one.rows == inner,
            [a, b] => cols_of(a) == d && cols_of(b) == a.rows && b.rows == inner,
            _ => false,
        };
        self.qkv.iter().all(|m| m.rows == inner && cols_of(m) == d)
            && self.taps.iter().all(|t| t.len() == inner * self.d_conv)
            && chain(&self.decay)
            && chain(&self.gate)
            && self.decay_bias.len() == inner
            && self.a.len() == self.n_head
            && self.beta.rows == self.n_head
            && cols_of(&self.beta) == d
            && (self.write.as_ref()).is_none_or(|w| w.rows == self.n_head && cols_of(w) == d)
            && self.norm.len() == self.head_dim
            && self.wo.rows == d
            && cols_of(&self.wo) == inner
    }

    /// Whether the layer, in a model `d` wide, is what [`KdaPass`] serves.
    pub(crate) fn check(&self, d: usize) -> Result<(), MetalError> {
        let dims = 4..=crate::gdn_chunk::MAX_HEAD_DIM;
        let why = if !self.head_dim.is_power_of_two() || !dims.contains(&self.head_dim) {
            "kda.head_dim is not a power of two from 4 to 128"
        } else if !(2..=8).contains(&self.d_conv) {
            "ssm.conv_kernel is not 2 to 8 taps"
        } else if !self.fits(d) {
            "the delta attention's shape"
        } else {
            return Ok(());
        };
        Err(MetalError::Unsupported(why))
    }
}

/// One layer's history: the delta state, and the last inputs of Q's, K's
/// and V's convolution.
pub(crate) struct KdaStore {
    ssm: Buf,
    conv: [Buf; 3],
}

impl KdaStore {
    pub(crate) fn new(device: &Dev, k: &KdaMetal<'_>) -> Result<Self, MetalError> {
        let zeros = |n: usize| crate::attn::upload_f32(device, &vec![0.0; n]);
        let history = || zeros((k.d_conv - 1) * k.d_inner());
        Ok(Self {
            ssm: zeros(k.n_head * k.head_dim * k.head_dim)?,
            conv: [history()?, history()?, history()?],
        })
    }
}

/// The scratch of a batch.
mod slot {
    /// Between the two factors of a low-rank product.
    pub const LOW: usize = 0;
    /// A projection, and Q, K and V out of their convolutions.
    pub const PROJ: usize = 1;
    pub const Q: usize = 2;
    pub const K: usize = 3;
    pub const V: usize = 4;
    /// The log decay, `beta`, the output gate, and the output before and
    /// after it.
    pub const DECAY: usize = 5;
    pub const BETA: usize = 6;
    pub const OUT_GATE: usize = 7;
    pub const O: usize = 8;
    pub const Y: usize = 9;
    /// What the write gate has beyond `beta`.
    pub const WRITE: usize = 10;
    pub const COUNT: usize = 11;
}

/// The delta attention layers of one batch of `n` tokens.
pub(crate) struct KdaPass {
    sc: Scratch,
    n: usize,
}

impl KdaPass {
    /// For `layers`, which have passed [`KdaMetal::check`].
    pub(crate) fn begin<'m, 'a: 'm>(
        device: &Dev,
        layers: impl Iterator<Item = &'m KdaMetal<'a>>,
        n: usize,
    ) -> Result<Self, MetalError> {
        use slot::{BETA, DECAY, K, LOW, O, OUT_GATE, PROJ, Q, V, WRITE, Y};
        let mut lens = [1; slot::COUNT];
        for k in layers {
            for chain in [&k.decay, &k.gate] {
                if let [low, _] = &chain[..] {
                    raise(&mut lens, LOW, n * low.rows);
                }
            }
            raise(&mut lens, BETA, n * k.n_head);
            if k.write.is_some() {
                raise(&mut lens, WRITE, n * k.n_head);
            }
            for s in [PROJ, Q, K, V, DECAY, OUT_GATE, O, Y] {
                raise(&mut lens, s, n * k.d_inner());
            }
        }
        let sc = Scratch::take(device, &lens).ok_or(MetalError::BufferAllocFailed)?;
        Ok(Self { sc, n })
    }

    fn buf(&self, i: usize) -> &Buffer {
        self.sc.buf(i)
    }

    /// `x` through `m` into slot `out`.
    fn project(
        &self,
        enc: &mut Enc,
        dev: &Dev,
        m: &MulMmSgLaunch<'_>,
        x: &Buffer,
        out: usize,
    ) -> Result<(), MetalError> {
        encode_gemm(enc.span("kda_project")?, dev, m, x, self.buf(out), self.n)
    }

    /// `m · x`, or `b · (a · x)`, into slot `out`.
    fn chain(
        &self,
        enc: &mut Enc,
        dev: &Dev,
        matrices: &[MulMmSgLaunch<'_>],
        x: &Buffer,
        out: usize,
    ) -> Result<(), MetalError> {
        match matrices {
            [one] => self.project(enc, dev, one, x, out),
            [a, b] => {
                self.project(enc, dev, a, x, slot::LOW)?;
                self.project(enc, dev, b, self.buf(slot::LOW), out)
            }
            _ => Err(MetalError::Unsupported("a gate of more than two matrices")),
        }
    }

    /// One layer: `x`, `[n][n_embd]`, through `k` into `out`, `store`
    /// moved past the batch.
    pub(crate) fn encode(
        &self,
        enc: &mut Enc,
        dev: &Dev,
        k: &KdaMetal<'_>,
        store: &KdaStore,
        x: &Buffer,
        out: &Buffer,
    ) -> Result<(), MetalError> {
        let (n, heads, dim, width) = (self.n, k.n_head, k.head_dim, k.d_inner());
        self.chain(enc, dev, &k.decay, x, slot::DECAY)?;
        self.project(enc, dev, &k.beta, x, slot::BETA)?;
        if let Some(write) = &k.write {
            self.project(enc, dev, write, x, slot::WRITE)?;
        }
        self.chain(enc, dev, &k.gate, x, slot::OUT_GATE)?;
        for (i, to) in [slot::Q, slot::K, slot::V].into_iter().enumerate() {
            self.project(enc, dev, &k.qkv[i], x, slot::PROJ)?;
            let taps = resident_f32_shared(dev, k.taps[i])?;
            let rows = ConvRows {
                width,
                d_conv: k.d_conv,
                dilation: 1,
                state: &store.conv[i],
                taps: &taps.buffer,
                bias: None,
                x: (self.buf(slot::PROJ), 0),
                x_stride: width,
                out: self.buf(to),
                rows: n,
            };
            encode_conv_silu_strided(enc.span("kda_conv")?, dev, rows)?;
        }
        let bias = resident_f32_shared(dev, k.decay_bias)?;
        let a = resident_f32_shared(dev, k.a)?;
        let norm = resident_f32_shared(dev, k.norm)?;
        let encoder = enc.span("kda_rule")?;
        let buf = |i: usize| self.buf(i);
        let unit = match k.l2_floor {
            true => UnitEps::Floor(k.l2_eps),
            false => UnitEps::InRoot(k.l2_eps),
        };
        for x in [slot::Q, slot::K] {
            encode_l2_norm_heads_rows(encoder, dev, buf(x), 0, dim, heads, n, width, unit)?;
        }
        let g = At::of(buf(slot::DECAY));
        let (bias, a) = (At::of(&bias.buffer), At::of(&a.buffer));
        let rule = match k.lower_bound {
            Some(bound) => DecayRule::Bounded(bound),
            None if k.rate_inside => DecayRule::RateInside,
            None => DecayRule::Free,
        };
        encode_decay(encoder, dev, g, bias, a, n, (heads, dim), rule)?;
        if k.write.is_some() {
            let gates = [slot::BETA, slot::WRITE].map(|i| At::of(buf(i)));
            encode_write_share(encoder, dev, At::of(buf(slot::V)), gates, n, (heads, dim))?;
        }
        encode_sigmoid(encoder, dev, At::of(buf(slot::BETA)), n * heads)?;
        encode_delta_chunk(
            encoder,
            dev,
            k.shape(),
            n,
            &store.ssm,
            ChunkInputs {
                q: (buf(slot::Q), 0),
                k: (buf(slot::K), 0),
                v: (buf(slot::V), 0),
                row_stride: 0,
                decay: Decay::PerChannel,
            },
            buf(slot::DECAY),
            buf(slot::BETA),
            buf(slot::O),
        )?;
        crate::gdn::encode_gated_norm(
            encoder,
            dev,
            n * heads,
            dim,
            k.rms_eps,
            GateAct::Sigmoid,
            buf(slot::O),
            buf(slot::OUT_GATE),
            &norm.buffer,
            buf(slot::Y),
        )?;
        encode_gemm(encoder, dev, &k.wo, buf(slot::Y), out, n)
    }
}

const KDA_KERNEL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

static inline float kda_sigmoid_of(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline float kda_softplus(float x) {
    return x > 20.0f ? x : log(1.0f + exp(x));
}

// In place over `[n][heads * dim]`: a channel's gate plus its bias, and
// the log decay of that with its head's `a`: free (0), bounded (1), or with
// `a` inside the softplus (2).
kernel void kda_decay(
    device float* g [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device const float* a [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& width [[buffer(4)]],
    constant uint& dim [[buffer(5)]],
    constant uint& rule [[buffer(6)]],
    constant float& bound [[buffer(7)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n * width) return;
    const uint c = i % width;
    const float v = g[i] + bias[c];
    const float scale = a[c / dim];
    if (rule == 1u) {
        g[i] = kda_sigmoid_of(-(v * scale)) * bound;
    } else if (rule == 2u) {
        g[i] = -kda_softplus(-(v * scale));
    } else {
        g[i] = kda_softplus(v) * scale;
    }
}

// `v`, `[n][heads * dim]`, by the write gate over the erase gate of its
// head: `sigmoid(beta + more) / sigmoid(beta)`, both before the sigmoid.
kernel void kda_write(
    device float* v [[buffer(0)]],
    device const float* beta [[buffer(1)]],
    device const float* more [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    const float b = beta[i / dim];
    v[i] *= exp(kda_softplus(-b) - kda_softplus(-(b + more[i / dim])));
}

kernel void kda_sigmoid(
    device float* x [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) x[i] = kda_sigmoid_of(x[i]);
}
"#;

fn pipe(enc: &bind::Enc, dev: &Dev, name: &'static str) -> Result<(), MetalError> {
    let p = ensure_pipeline(dev, KDA_KERNEL_SRC, name)?;
    enc.setComputePipelineState(&p.0);
    Ok(())
}

/// How a channel's gate becomes its log decay.
#[derive(Clone, Copy, Debug)]
pub(crate) enum DecayRule {
    /// `softplus(gate) * a`.
    Free,
    /// `bound * sigmoid(-(gate * a))`.
    Bounded(f32),
    /// `-softplus(-(gate * a))`.
    RateInside,
}

/// `g` is `[n][heads * dim]`, `bias` `[heads * dim]`, `a` `[heads]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_decay(
    enc: &bind::Enc,
    dev: &Dev,
    g: At<'_>,
    bias: At<'_>,
    a: At<'_>,
    n: usize,
    (heads, dim): (usize, usize),
    rule: DecayRule,
) -> Result<(), MetalError> {
    pipe(enc, dev, "kda_decay")?;
    let (rule, bound) = match rule {
        DecayRule::Free => (0, 0.0),
        DecayRule::Bounded(bound) => (1, bound),
        DecayRule::RateInside => (2, 0.0),
    };
    let consts = [u(n), u(heads * dim), u(dim), u(rule), f(bound)];
    bind(enc, &[g, bias, a], &consts);
    elementwise(enc, n * heads * dim);
    Ok(())
}

/// `v` is `[n][heads * dim]`, `beta` and what the write gate has beyond it
/// `[n][heads]`, neither through its sigmoid yet.
pub(crate) fn encode_write_share(
    enc: &bind::Enc,
    dev: &Dev,
    v: At<'_>,
    [beta, more]: [At<'_>; 2],
    n: usize,
    (heads, dim): (usize, usize),
) -> Result<(), MetalError> {
    pipe(enc, dev, "kda_write")?;
    bind(enc, &[v, beta, more], &[u(n * heads * dim), u(dim)]);
    elementwise(enc, n * heads * dim);
    Ok(())
}

pub(crate) fn encode_sigmoid(
    enc: &bind::Enc,
    dev: &Dev,
    x: At<'_>,
    n: usize,
) -> Result<(), MetalError> {
    pipe(enc, dev, "kda_sigmoid")?;
    bind(enc, &[x], &[u(n)]);
    elementwise(enc, n);
    Ok(())
}

/// The kernels against their scalar twins, `frink_models::delta_attn`
/// restated: `cargo test -p frink-metal --features metal -- --ignored
/// delta_attn`.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::bind::testing::{buf, close, noise, read, run};

    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    /// Each rule, with a gate past the softplus's linear end.
    #[test]
    #[ignore = "needs Metal"]
    fn a_channels_log_decay_is_bounded_or_free() {
        let (n, heads, dim) = (3, 4, 8);
        let width = heads * dim;
        let mut g = noise(n * width, 6, 5.0);
        g[3] = 60.0;
        let (bias, a) = (noise(width, 7, 1.0), noise(heads, 8, 2.0));
        let softplus = |x: f32| if x > 20.0 { x } else { x.exp().ln_1p() };
        for rule in [
            DecayRule::Bounded(-3.0),
            DecayRule::Free,
            DecayRule::RateInside,
        ] {
            let want: Vec<f32> = g
                .iter()
                .enumerate()
                .map(|(i, g)| {
                    let (v, a) = (g + bias[i % width], a[i % width / dim]);
                    match rule {
                        DecayRule::Bounded(b) => sigmoid(-(v * a)) * b,
                        DecayRule::Free => softplus(v) * a,
                        DecayRule::RateInside => -softplus(-(v * a)),
                    }
                })
                .collect();
            let mut got = Vec::new();
            run(|enc, dev| {
                let (gb, b, ab) = (buf(dev, &g), buf(dev, &bias), buf(dev, &a));
                let (ga, b, ab) = (At::of(&gb), At::of(&b), At::of(&ab));
                encode_decay(enc, dev, ga, b, ab, n, (heads, dim), rule).unwrap();
                got = vec![gb];
            });
            close(&read(&got[0], want.len()), &want, 2e-6, "log decay");
        }
    }

    #[test]
    #[ignore = "needs Metal"]
    fn a_heads_values_are_scaled_by_its_own_write_gate() {
        let (n, heads, dim) = (3, 4, 8);
        let v = noise(n * heads * dim, 21, 1.0);
        let (beta, more) = (noise(n * heads, 22, 3.0), noise(n * heads, 23, 3.0));
        let want = v.iter().enumerate().map(|(i, v)| {
            let (b, m) = (beta[i / dim], more[i / dim]);
            v * sigmoid(b + m) / sigmoid(b)
        });
        let want: Vec<f32> = want.collect();
        let mut got = Vec::new();
        run(|enc, dev| {
            let [v, b, m] = [&v, &beta, &more].map(|x| buf(dev, x));
            let gates = [At::of(&b), At::of(&m)];
            encode_write_share(enc, dev, At::of(&v), gates, n, (heads, dim)).unwrap();
            got = vec![v];
        });
        close(&read(&got[0], want.len()), &want, 5e-6, "written values");
    }

    /// The epsilon under the root moves a short head, and as a floor one
    /// shorter than it alone.
    #[test]
    #[ignore = "needs Metal"]
    fn a_unit_norms_epsilon_is_under_the_root_or_a_floor() {
        let (n, heads, dim) = (2, 3, 16);
        let mut x = noise(n * heads * dim, 24, 1.0);
        x[..dim].iter_mut().for_each(|x| *x *= 1e-3);
        for (eps, floor) in [(0.01f32, false), (0.01, true)] {
            let want = x.chunks_exact(dim).flat_map(|h| {
                let sum: f32 = h.iter().map(|x| x * x).sum();
                let norm = match floor {
                    true => sum.sqrt().max(eps),
                    false => (sum + eps).sqrt(),
                };
                h.iter().map(move |x| x / norm)
            });
            let want: Vec<f32> = want.collect();
            let unit = match floor {
                true => UnitEps::Floor(eps),
                false => UnitEps::InRoot(eps),
            };
            let mut got = Vec::new();
            run(|enc, dev| {
                let b = buf(dev, &x);
                let width = heads * dim;
                encode_l2_norm_heads_rows(enc, dev, &b, 0, dim, heads, n, width, unit).unwrap();
                got = vec![b];
            });
            close(&read(&got[0], want.len()), &want, 1e-6, "unit norm");
        }
    }

    /// `gdn_chunk`'s recurrence with a decay a key channel, for a row of one
    /// lane, of several and of several vectors, from a state that is not zero.
    #[test]
    #[ignore = "needs Metal"]
    fn the_delta_rule_forgets_channel_by_channel() {
        let (n, heads) = (6, 3);
        for dim in [4usize, 32, 64] {
            let width = heads * dim;
            let small = 1.0 / (dim as f32).sqrt();
            let [q, k, v] = [9, 10, 11].map(|s| noise(n * width, s, small));
            let decay: Vec<f32> = noise(n * width, 12, 1.0).iter().map(|d| d - 1.0).collect();
            let beta: Vec<f32> = noise(n * heads, 13, 2.0).into_iter().map(sigmoid).collect();
            let start = noise(heads * dim * dim, 14, 1.0);
            let mut state = start.clone();
            let mut want = vec![0f32; n * width];
            for t in 0..n {
                for h in 0..heads {
                    let at = t * width + h * dim;
                    for j in 0..dim {
                        let row = &mut state[(h * dim + j) * dim..][..dim];
                        for (s, g) in row.iter_mut().zip(&decay[at..]) {
                            *s *= g.exp();
                        }
                        let dot = |row: &[f32], x: &[f32]| -> f32 {
                            row.iter().zip(x).map(|(a, b)| a * b).sum()
                        };
                        let d = beta[t * heads + h] * (v[at + j] - dot(row, &k[at..]));
                        for (s, k) in row.iter_mut().zip(&k[at..]) {
                            *s += d * k;
                        }
                        want[at + j] = dot(row, &q[at..]) * small;
                    }
                }
            }
            let mut got = Vec::new();
            run(|enc, dev| {
                let [q, k, v, g, b, s] = [&q, &k, &v, &decay, &beta, &start].map(|x| buf(dev, x));
                let out = buf(dev, &vec![9.0; n * width]);
                let shape = DeltaShape {
                    n_k_heads: heads,
                    n_v_heads: heads,
                    head_dim: dim,
                    map: HeadMapKind::Tiled,
                };
                let inputs = ChunkInputs {
                    q: (&q, 0),
                    k: (&k, 0),
                    v: (&v, 0),
                    row_stride: 0,
                    decay: Decay::PerChannel,
                };
                encode_delta_chunk(enc, dev, shape, n, &s, inputs, &g, &b, &out).unwrap();
                got = vec![out, s];
            });
            close(&read(&got[0], want.len()), &want, 5e-6, "read");
            close(&read(&got[1], state.len()), &state, 5e-6, "state");
        }
    }
}
