//! The device run of latent attention with an indexer, and of attention over
//! chosen blocks: a layer's weights described to `frink_metal::latent_attn`,
//! for whichever engine has one, or to `frink_metal::grouped_attn`,
//! and [`MlaDsaEngine`]'s own run on `frink_metal::mla_dsa`.
//!
//! A sequence whose state is on the device ([`new_device`]) runs every
//! batch as one command buffer with one wait, through the host's
//! [`walk`]. The host dequantizes the tokens' embedding rows and nothing
//! else. What the run cannot take is known before a sequence starts
//! ([`MlaDsaEngine::device_refusal`]), and such a sequence runs on the
//! host, every matrix product choosing its own backend. A batch that
//! cannot be encoded or that the GPU fails ends its sequence with that
//! error ([`crate::Engine::failure`]) rather than continue somewhere else.

use std::sync::Arc;

use frink_core::attention::FlashAttn;
use frink_core::kernel_registry as reg;
use frink_core::kv_store::KvDtype;
use frink_core::weight_matrix::{metal_dense_enabled, WeightMatrix};
use frink_metal::engram::{EngramMetal, EngramRows, EngramSite};
use frink_metal::gpu::MetalError;
use frink_metal::grouped_attn::{BlockIndexerMetal, GroupedMetal};
use frink_metal::latent_attn::{
    GainMetal, IndexerMetal, LatentMetal, MetalRopeLayout, MetalYarn, PoolMetal, ProjectedMetal,
    QueryLatentMetal, RowMakerMetal, TurnMetal,
};
use frink_metal::mla_dsa::{
    ApartMetal, ChartMetal, FfnMetal, LayerMetal, LoopGateMetal, LoopMetal, MixerMetal,
    MlaDsaDevice, MlaDsaMetal, MlaDsaRun, ResidualMetal, SinkhornMetal, Sites, StreamSite,
    StreamsMetal,
};
use frink_metal::routed_log::RoutedLog;

use super::attn::LatentAttn;
use super::engine::{MlaDsaEngine, MlaDsaLayer, MlaDsaWeights};
use super::gain::{log_position, HeadGain};
use super::grouped::GroupedAttn;
use super::index::Indexer;
use super::looped::{Looped, Visit, GATE_EPS};
use super::mixer::Mixer;
use super::residual::Residual;
use super::streams::Streams;
use super::HeadRope;
use crate::config::RopeLayout;
use crate::delta_attn::KdaPlan;
use crate::device_plan::{glu, launch, unsupported, Refused, RoutedPlan};
use crate::engram::{Delta, Engram, Found};
use crate::loader::{pack_heads, HeadPlane};
use crate::metal_launch::gemm;
use crate::mla_yarn::PeScaling;
use crate::models::deepseek4::graph::{walk, BatchExec};
use crate::models::deepseek4::metal::{experts, heads, routed};
use crate::models::deepseek4::moe::Ffn;

/// `attn_k_b` and `attn_v_b`, their heads side by side, and the divisors of its angles,
/// which both rotations of a layer share.
pub(crate) struct LatentPlan {
    k_b: HeadPlane,
    v_b: HeadPlane,
    factors: Option<Arc<[f32]>>,
}

impl LatentPlan {
    pub(crate) fn new(a: &LatentAttn) -> Result<Self, Refused> {
        let what = "attn_k_b or attn_v_b is not one plane of a kind with Metal kernels";
        let pack = |heads: &[WeightMatrix]| pack_heads(heads).ok_or(what);
        Ok(Self {
            k_b: pack(&a.k_b)?,
            v_b: pack(&a.v_b)?,
            factors: scaling(a).map(|s| match &s.mixed {
                Some(m) => m.divisors.as_slice().into(),
                None => s.freq_factors.as_slice().into(),
            }),
        })
    }
}

fn scaling(a: &LatentAttn) -> Option<&PeScaling> {
    a.shape.rope.as_ref()?.scaling.as_deref()
}

/// `factors` are the plan's, made of the layer's own rotation.
fn turn<'a>(rope: &HeadRope, factors: Option<&'a Arc<[f32]>>) -> TurnMetal<'a> {
    let magnitude = rope.scaling.as_ref().map(|s| s.pe_magnitude);
    TurnMetal {
        scaling: factors.zip(magnitude),
        yarn: rope
            .scaling
            .as_ref()
            .and_then(|s| s.mixed.as_ref())
            .map(|m| MetalYarn {
                freq_scale: m.mix.freq_scale,
                ext_factor: m.mix.ext_factor,
                low: m.mix.low,
                high: m.mix.high,
            }),
        n_rot: rope.n_rot,
        freq_base: rope.cfg.theta,
        layout: match rope.cfg.layout {
            RopeLayout::Norm => MetalRopeLayout::Norm,
            RopeLayout::Neox => MetalRopeLayout::Neox,
        },
    }
}

fn gain(g: &HeadGain) -> GainMetal<'_> {
    GainMetal {
        s: &g.s,
        b: &g.b,
        log_position,
    }
}

fn indexer<'a>(
    ix: &'a Indexer,
    factors: Option<&'a Arc<[f32]>>,
) -> Result<IndexerMetal<'a>, Refused> {
    let m = |m| launch(m, "the indexer's weights have no Metal kernel");
    let pool = match &ix.pool {
        None => None,
        Some(p) => Some(PoolMetal {
            block: p.block,
            columns: p.columns(),
            gate: m(&p.gate)?,
            ape: &p.ape,
            projected: match &p.projected {
                None => None,
                Some(of) => Some(ProjectedMetal {
                    value: m(&of.value)?,
                    norm: &of.norm,
                }),
            },
        }),
    };
    Ok(IndexerMetal {
        kept: ix.kept,
        heads: ix.heads,
        q_b: m(&ix.q_b)?,
        q_norm: ix.q_norm.as_ref().map(|(w, b)| (w, b)),
        gain: ix.gain.as_ref().map(gain),
        k: m(&ix.k)?,
        k_norm: &ix.k_norm,
        k_norm_bias: ix.k_norm_bias.as_ref(),
        k_norm_eps: ix.k_norm_eps,
        proj: m(&ix.proj)?,
        turn: ix.rope.as_ref().map(|r| turn(r, factors)),
        turn_from: ix.rope_from,
        rotated: ix.rotation.is_some(),
        pool,
    })
}

/// `a` as the device takes it, `plan` made of it.
pub(crate) fn latent<'a>(
    a: &'a LatentAttn,
    plan: &'a LatentPlan,
) -> Result<LatentMetal<'a>, Refused> {
    let m = |m| launch(m, "the latent attention's weights have no Metal kernel");
    let n_head = a.shape.n_head;
    let k_head_dim = a.q.rows() / n_head;
    let plain = crate::mla_yarn::kq_scale(None, k_head_dim);
    let factors = plan.factors.as_ref();
    Ok(LatentMetal {
        n_head,
        k_head_dim,
        score_gain: match a.shape.kq_scale {
            scale if scale == plain => 1.0,
            scale => scale * (k_head_dim as f32).sqrt(),
        },
        q_a: match &a.q_a {
            None => None,
            Some(q) => Some(QueryLatentMetal {
                a: m(&q.a)?,
                norm: &q.norm,
            }),
        },
        q: m(&a.q)?,
        gain: a.gain.as_ref().map(gain),
        latent: a.row().value,
        rows: match &a.rows {
            None => None,
            Some(r) => Some(RowMakerMetal {
                kv_a: m(&r.kv_a)?,
                kv_a_norm: &r.kv_a_norm,
                rope_norm: r.rope_norm.as_ref(),
            }),
        },
        rows_from: a.shape.rows_from,
        k_b: heads(&plan.k_b, n_head),
        v_b: heads(&plan.v_b, n_head),
        wo: m(&a.wo)?,
        turn: a.shape.rope.as_ref().map(|r| turn(r, factors)),
        unturned: a.shape.unturned,
        gate: a.gate.as_ref().map(m).transpose()?,
        sinks: a.sinks.as_ref(),
        window: a.shape.window,
        indexer: a
            .indexer
            .as_ref()
            .map(|ix| indexer(ix, factors))
            .transpose()?,
    })
}

fn grouped(a: &GroupedAttn) -> Result<GroupedMetal<'_>, Refused> {
    let m = |m| {
        launch(
            m,
            "the grouped-query attention's weights have no Metal kernel",
        )
    };
    let indexer = a.indexer.as_ref().map(|ix| -> Result<_, Refused> {
        Ok(BlockIndexerMetal {
            block: ix.rule.block,
            kept: ix.rule.kept,
            local: ix.rule.local,
            q: m(&ix.q)?,
            k: m(&ix.k)?,
            q_norm: &ix.q_norm,
            k_norm: &ix.k_norm,
        })
    });
    Ok(GroupedMetal {
        n_head: a.shape.n_head,
        n_head_kv: a.shape.n_head_kv,
        head_dim: a.shape.head_dim,
        rms_eps: a.shape.rms_eps,
        turn: turn(&a.shape.rope, None),
        q: m(&a.q)?,
        k: m(&a.k)?,
        v: m(&a.v)?,
        wo: m(&a.wo)?,
        q_norm: &a.q_norm,
        k_norm: &a.k_norm,
        indexer: indexer.transpose()?,
    })
}

fn looped(l: &Looped) -> Result<LoopMetal<'_>, Refused> {
    let gate = |i: usize| {
        let g = &l.gates[i];
        let w = launch(&g.w, "loop_gate has no Metal kernel")?;
        Ok::<_, Refused>(LoopGateMetal { w, bias: g.bias })
    };
    Ok(LoopMetal {
        layers: l.range.layers.clone(),
        window: l.range.window,
        gates: [gate(0)?, gate(1)?],
        ones: &l.ones,
        eps: GATE_EPS,
    })
}

fn residual(r: &Residual) -> ResidualMetal<'_> {
    ResidualMetal {
        block: r.block,
        scores: r.scores.iter().map(|s| s.each_ref()).collect(),
        output: &r.output,
    }
}

/// `fn`, base and scales of one place where streams are read.
fn site<'a, const SCALES: usize>(
    fun: &'a WeightMatrix,
    base: &'a Arc<[f32]>,
    scale: [f32; SCALES],
) -> Result<StreamSite<'a, SCALES>, Refused> {
    let fun = launch(fun, "a hyper-connection's weights have no Metal kernel")?;
    Ok(StreamSite { fun, base, scale })
}

/// The sites of any kind of streams, `parts` its `fn`, base and scales.
fn sites<S, const SCALES: usize>(
    of: &[[S; 2]],
    parts: impl Fn(&S) -> (&WeightMatrix, &Arc<[f32]>, [f32; SCALES]),
) -> Result<Sites<'_, SCALES>, Refused> {
    let site = |s| {
        let (fun, base, scale) = parts(s);
        site(fun, base, scale)
    };
    let layers = of.iter().map(|[attn, ffn]| Ok([site(attn)?, site(ffn)?]));
    layers.collect()
}

/// Engram's weights, in Hy4 Flash's form.
fn engram(e: &Engram) -> Result<EngramMetal<'_>, Refused> {
    let sites = e.sites.iter().map(|site| {
        let Delta::Scaled(s) = &site.delta else {
            return Err("DeepSeek-V4.1's Engram is not in the device run");
        };
        Ok(EngramSite {
            layer: site.layer,
            kv: gemm(&site.kv).ok_or("engram_kv's weights have no Metal kernel")?,
            lookup_norm: &s.lookup_norm,
            bias: &s.bias,
            gate: &site.gate,
            gamma: &s.gamma,
            scale: &s.scale,
        })
    });
    Ok(EngramMetal {
        width: e.table.width,
        eps: e.eps,
        sites: sites.collect::<Result<_, _>>()?,
    })
}

/// `ones`: [`DevicePlan::stream_ones`].
fn streams<'a>(s: &'a Streams, ones: &'a Arc<[f32]>) -> Result<StreamsMetal<'a>, Refused> {
    Ok(match s {
        Streams::Chart(c) => StreamsMetal::Chart(ChartMetal {
            count: c.dims.count,
            eps: c.dims.eps,
            magnitude: c.dims.magnitude,
            sites: sites(&c.sites, |s| (&s.fun, &s.base, s.scale))?,
            helmert: &c.helmert,
        }),
        Streams::Apart(a) => StreamsMetal::Apart(ApartMetal {
            count: a.dims.count,
            fused: a.fused,
            eps: a.dims.eps,
            magnitude: a.dims.magnitude,
            rms_eps: a.rms_eps,
            sites: sites(&a.sites, |s| (&s.fun, &s.base, s.scale))?,
            head: site(&a.head.fun, &a.head.base, [a.head.scale])?,
            ones,
        }),
        Streams::Sinkhorn(k) => StreamsMetal::Sinkhorn(SinkhornMetal {
            iters: k.params.sinkhorn_iters,
            eps: k.params.eps,
            rms_eps: k.params.rms_eps,
            sites: sites(&k.sites, |s| (&s.fun, &s.base, s.scale))?,
            ones,
        }),
    })
}

enum MixerPlan {
    Latent(LatentPlan),
    Delta(KdaPlan),
    /// Its tensors are all it takes.
    Grouped,
}

/// What the run reads beside the engine's own tensors, a layer each: the
/// packed heads or a delta layer's convolutions, and a routed layer's
/// experts.
pub(super) struct DevicePlan {
    layers: Vec<(MixerPlan, Option<RoutedPlan>)>,
    /// A weight for the norm of all streams of a token, which has none.
    /// Empty where the residual is one stream.
    stream_ones: Arc<[f32]>,
}

impl MlaDsaEngine {
    fn plan(&self) -> Result<&DevicePlan, Refused> {
        let built = self.device_plan.get_or_init(|| {
            let layers = self.weights.layers.iter().map(|l| {
                let routed = l.ffn.routed().map(RoutedPlan::new).transpose()?;
                let mixer = match &l.mixer {
                    Mixer::Latent(a) => MixerPlan::Latent(LatentPlan::new(a)?),
                    Mixer::Delta(k) => MixerPlan::Delta(KdaPlan::new(k)),
                    Mixer::Grouped(_) => MixerPlan::Grouped,
                };
                Ok((mixer, routed))
            });
            let streams = self.weights.streams.as_ref().map_or(0, Streams::count);
            let plan = DevicePlan {
                layers: layers.collect::<Result<_, Refused>>()?,
                stream_ones: vec![1.0; streams * self.hp.n_embd].into(),
            };
            self.describe(&plan, None)?.check().map_err(unsupported)?;
            Ok(plan)
        });
        built.as_ref().map_err(|e| *e)
    }

    /// With `chosen`, a watched layer's routing goes there, under the
    /// layer's index.
    fn describe<'a>(
        &'a self,
        plan: &'a DevicePlan,
        chosen: Option<&'a RoutedLog>,
    ) -> Result<MlaDsaMetal<'a>, Refused> {
        let w = &self.weights;
        let layers = w.layers.iter().zip(&plan.layers).enumerate();
        let layers = layers.map(|(il, (l, (mixer, plan)))| {
            Ok(LayerMetal {
                attn_norm: &l.attn_norm,
                mixer: match (&l.mixer, mixer) {
                    (Mixer::Latent(a), MixerPlan::Latent(plan)) => {
                        MixerMetal::Latent(Box::new(latent(a, plan)?))
                    }
                    (Mixer::Delta(k), MixerPlan::Delta(plan)) => {
                        MixerMetal::Delta(Box::new(k.on_metal(plan)?))
                    }
                    (Mixer::Grouped(a), MixerPlan::Grouped) => {
                        MixerMetal::Grouped(Box::new(grouped(a)?))
                    }
                    _ => return Err("a layer with another kind's plan"),
                },
                ffn_norm: &l.ffn_norm,
                ffn: match (&l.ffn, plan) {
                    (Ffn::Dense(w, act), _) => FfnMetal::Block(Box::new(glu(w, *act)?)),
                    (Ffn::Routed(m), Some(plan)) => {
                        let report = chosen.map(|log| log.slot(il));
                        match m.routed.shared_experts[..] {
                            [] => FfnMetal::Experts(Box::new(experts(m, plan, None, report)?)),
                            _ => FfnMetal::Block(Box::new(routed(m, plan, None, report)?)),
                        }
                    }
                    (Ffn::Routed(_), None) => return Err("a routed layer without its experts"),
                },
                post: l.post.as_ref().map(|p| [&p.attn, &p.ffn]),
            })
        });
        Ok(MlaDsaMetal {
            n_embd: self.hp.n_embd,
            rms_eps: self.hp.rms_eps,
            latent_eps: w.latent_eps().unwrap_or(self.hp.rms_eps),
            layers: layers.collect::<Result<_, Refused>>()?,
            output_norm: &w.output_norm,
            output: gemm(&w.output).ok_or("output's weights have no Metal kernel")?,
            logit_cap: self.hp.logit_cap,
            looped: w.looped.as_ref().map(looped).transpose()?,
            residual: w.residual.as_ref().map(residual),
            streams: match &w.streams {
                Some(s) => Some(streams(s, &plan.stream_ones)?),
                None => None,
            },
            engram: w.engram.as_ref().map(engram).transpose()?,
        })
    }

    /// Why the device cannot run this engine whole as it is set up, or
    /// `None` when it runs all of it. Ask after `kv_dtype` and `flash_attn`
    /// are set.
    pub fn device_refusal(&self) -> Option<Refused> {
        if self.kv_dtype != KvDtype::F16 {
            return Some("the K/V store is not f16, which the device's is (-ctk)");
        }
        let grouped = |l: &MlaDsaLayer| matches!(l.mixer, Mixer::Grouped(_));
        if self.flash_attn == FlashAttn::Off && self.weights.layers.iter().any(grouped) {
            return Some("the device run's attention is flash attention, which is off (-fa)");
        }
        self.plan().err()
    }

    /// Records the device run in the kernel registry when Metal is what
    /// this process runs on, as a slow path when the file cannot have it.
    pub(super) fn probe_device_run(&self) {
        if !reg::enabled() || !metal_dense_enabled() {
            return;
        }
        let outcome = match self.device_refusal() {
            None => reg::Outcome::Hit,
            Some(_) => reg::Outcome::slow_path("the host body"),
        };
        let run = reg::Lookup::new(reg::Backend::Metal, "mla_dsa.device_run", None);
        reg::record_build(run.with_role(self.hp.arch), outcome);
    }
}

/// A sequence's device state when Metal is selected and serves the
/// engine, or why it could not be allocated. A refusal is
/// [`MlaDsaEngine::notes`]' to say.
pub(super) fn new_device(engine: &MlaDsaEngine) -> Result<Option<MlaDsaDevice>, String> {
    if !metal_dense_enabled() || engine.device_refusal().is_some() {
        return Ok(None);
    }
    let model = engine.describe(engine.plan()?, None)?;
    let name = engine.hp.name;
    let device = MlaDsaDevice::new(&model);
    let device = device.map_err(|e| format!("{name}'s state was not allocated on Metal: {e}"))?;
    Ok(Some(device))
}

/// One batch on the device, from its tokens' embedding rows and what
/// Engram's table holds for them.
pub(super) fn forward(
    engine: &MlaDsaEngine,
    device: &mut MlaDsaDevice,
    rows: &[f32],
    found: Option<&(&Engram, Found)>,
    want_logits: bool,
) -> Result<Vec<f32>, String> {
    let chosen = RoutedLog::new();
    let model = engine.describe(engine.plan()?, Some(&chosen))?;
    let found = found.map(|(_, found)| EngramRows {
        rows: &found.rows,
        dead: &found.dead,
    });
    let run = MlaDsaRun::begin(device, &model, rows, found, want_logits);
    let run = run.map_err(|e| e.to_string())?;
    let weights = &engine.weights;
    let on_device = OnDevice { weights, run };
    let logits = walk(weights.steps(), on_device).map_err(|e| e.to_string())?;
    for (il, experts) in chosen.read() {
        if let Some(m) = engine.weights.layers[il].ffn.routed() {
            m.activation_counts.observe(experts);
        }
    }
    Ok(logits)
}

/// The batch on the device.
struct OnDevice<'e, 'd, 'a> {
    weights: &'e MlaDsaWeights,
    run: MlaDsaRun<'d, 'a>,
}

impl BatchExec for OnDevice<'_, '_, '_> {
    type Out = Result<Vec<f32>, MetalError>;

    fn mixer(&mut self, step: usize) {
        let Visit {
            il, again, begins, ..
        } = self.weights.visit(step);
        if let Some(pass) = begins {
            self.run.begin_pass(pass);
        }
        self.run.mixer(il, again);
    }

    fn ffn(&mut self, step: usize) {
        let Visit { il, ends, .. } = self.weights.visit(step);
        self.run.ffn(il);
        if let Some(pass) = ends {
            self.run.end_pass(pass);
        }
    }

    fn finish(self) -> Self::Out {
        self.run.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine_factory::ServedEngine;

    /// A softmax routes on the device; experts chosen by group do not, and
    /// the refusal says so.
    #[test]
    fn a_softmax_is_the_devices_and_groups_are_not() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");
        let path = format!("{dir}glm_dsa_softmax_tiny.gguf");
        let served = crate::load_mla_dsa_engine_from_path(path.as_ref());
        let ServedEngine::MlaDsa(mut engine) = served.expect("loads") else {
            panic!("another engine");
        };
        engine.kv_dtype = KvDtype::F16;
        assert_eq!(engine.device_refusal(), None);
        let last = engine.weights.layers.last_mut().expect("layers");
        let Ffn::Routed(moe) = &mut last.ffn else {
            panic!("the last layer is not routed");
        };
        moe.routing.groups = (2, 1);
        engine.device_plan = Default::default();
        assert_eq!(engine.device_refusal(), Some("experts chosen by group"));
    }
}
