//! GLM-5.3-Flash on the device run (#1100): the engine's weights described
//! to `frink_metal::glm5_next`, and the walk's executor that encodes each
//! step there.
//!
//! A sequence whose state is on the device ([`new_device`]) runs every
//! batch as one command buffer with one wait. The walk is
//! [`super::graph::walk`], the host's. The host dequantizes the tokens'
//! embedding rows and nothing else.
//!
//! What the run cannot take is known before a sequence starts
//! ([`Glm5NextEngine::device_refusal`]): a front end refuses `-ngl` with
//! it, and a run that asked for no device goes to the host and says why.
//! There is no third way: a batch that cannot be encoded or that the GPU
//! fails ends its sequence with that error ([`crate::Engine::failure`])
//! rather than continue somewhere else. The engine goes on serving others.

use std::sync::Arc;

use frink_core::kernel_registry as reg;
use frink_core::kv_store::KvDtype;
use frink_core::weight_matrix::{metal_dense_enabled, WeightMatrix};
use frink_metal::gdn_prefill::{PrefillFfnBlock, PrefillRouted};
use frink_metal::glm5_next::{
    Glm5NextDevice, Glm5NextMetal, Glm5NextRun, HeadsMetal, IndexerMetal, KdaMetal, LatentMetal,
    LayerMetal, MixerMetal, SiteMetal,
};
use frink_metal::gpu::{MetalError, PrefillMoeMetal, RouteGate};
use frink_metal::routed_log::{RoutedLog, RoutedSlot};
use frink_moe::{GatingFunction, WeightNorm};

use super::graph::{walk, BatchExec};
use super::{dsa::Dsa, index::Indexer, kda::Kda, Ffn, Glm5NextEngine, Mixer};
use crate::device_plan::{glu, launch, swiglu_clamp, unsupported, Refused, RoutedPlan};
use crate::loader::{pack_heads, HeadPlane};
use crate::metal_launch::gemm;
use crate::models::deepseek4::hc::{HcSite, HC_MULT};
use crate::models::deepseek4::moe::{Moe, Selection};

/// What the run reads beside the engine's own tensors.
pub(crate) struct DevicePlan {
    /// The streams' norm has no weight: ones.
    ones: Arc<[f32]>,
    layers: Vec<LayerPlan>,
}

struct LayerPlan {
    mixer: MixerPlan,
    /// `None` on a dense layer.
    routed: Option<RoutedPlan>,
}

enum MixerPlan {
    /// `ssm_conv1d_{q,k,v}` apart: each projection has its convolution.
    Linear([Arc<[f32]>; 3]),
    /// `attn_k_b` and `attn_v_b`, their heads side by side.
    Latent { k_b: HeadPlane, v_b: HeadPlane },
}

impl MixerPlan {
    fn new(m: &Mixer) -> Result<Self, Refused> {
        Ok(match m {
            Mixer::Linear(k) => {
                let each = k.taps.len() / 3;
                Self::Linear(std::array::from_fn(|i| {
                    k.taps[i * each..(i + 1) * each].into()
                }))
            }
            Mixer::Latent(a) => {
                let what = "attn_k_b or attn_v_b is not one plane of a kind with Metal kernels";
                let pack = |heads: &[WeightMatrix]| pack_heads(heads).ok_or(what);
                Self::Latent {
                    k_b: pack(&a.k_b)?,
                    v_b: pack(&a.v_b)?,
                }
            }
        })
    }
}

fn site<'a>(s: &'a HcSite, norm: &'a Arc<[f32]>) -> Result<SiteMetal<'a>, Refused> {
    Ok(SiteMetal {
        fun: launch(&s.fun, "a hyper-connection's weights have no Metal kernel")?,
        base: &s.base,
        scale: s.scale,
        norm,
    })
}

fn heads(p: &HeadPlane, n: usize) -> HeadsMetal<'_> {
    HeadsMetal {
        weights: p.bytes.as_slice(),
        kind: p.kind,
        heads: n,
        rows: p.rows,
        scales: p.scales.as_deref(),
    }
}

fn routed<'a>(
    m: &'a Moe,
    plan: &'a RoutedPlan,
    report: Option<RoutedSlot<'a>>,
) -> Result<PrefillFfnBlock<'a>, Refused> {
    let [shared] = &m.routed.shared_experts[..] else {
        return Err("a routed layer with other than one shared expert's tensors");
    };
    if !matches!(m.selection, Selection::Scored) || m.routing.gating != GatingFunction::Sigmoid {
        return Err("experts chosen by other than a sigmoid of the router");
    }
    let least_sum = match m.routing.weight_norm {
        WeightNorm::Off => None,
        // ggml's `build_moe_ffn` clamps the sum it divides by.
        WeightNorm::ClampedSum => Some(6.103_515_6e-5),
        WeightNorm::SumPlus(_) => return Err("expert weights divided by a sum plus an epsilon"),
    };
    let moe = PrefillMoeMetal {
        router_w: plan.router(&m.routed)?,
        top_k: m.routing.n_expert_used,
        renormalize: least_sum.is_some(),
        gate: RouteGate::Sigmoid {
            selection_bias: plan.selection_bias.as_ref(),
            least_sum: least_sum.unwrap_or(0.0),
            scale: match m.routing.scale {
                0.0 => 1.0,
                scale => scale,
            },
        },
        clamp: swiglu_clamp(m.expert_act)?,
        packed: plan.experts.view(),
        oai: None,
        expert_slots: None,
        report: report.filter(|_| m.routed.activation_counts.is_watched()),
    };
    if !moe.is_supported() {
        return Err("no Metal routing for this expert count or kind");
    }
    Ok(PrefillFfnBlock {
        routed: Some(PrefillRouted {
            moe,
            shared_gate: None,
        }),
        ..glu(shared, m.shared_act)?
    })
}

impl Glm5NextEngine {
    fn plan(&self) -> Result<&DevicePlan, Refused> {
        let built = self.device_plan.get_or_init(|| {
            let layers = self.weights.layers.iter().map(|l| {
                Ok(LayerPlan {
                    mixer: MixerPlan::new(&l.mixer)?,
                    routed: l.ffn.routed().map(RoutedPlan::new).transpose()?,
                })
            });
            let plan = DevicePlan {
                ones: vec![1.0; HC_MULT * self.hp.n_embd].into(),
                layers: layers.collect::<Result<_, Refused>>()?,
            };
            self.describe(&plan, None)?.check().map_err(unsupported)?;
            Ok(plan)
        });
        built.as_ref().map_err(|e| *e)
    }

    fn delta<'a>(&'a self, k: &'a Kda, taps: &'a [Arc<[f32]>; 3]) -> Result<KdaMetal<'a>, Refused> {
        let m =
            |m: &'a WeightMatrix| launch(m, "the delta attention's weights have no Metal kernel");
        let [q, key, v] = &k.qkv;
        Ok(KdaMetal {
            n_head: self.hp.n_head,
            head_dim: k.dims.head_dim,
            d_conv: k.d_conv,
            qkv: [m(q)?, m(key)?, m(v)?],
            taps: taps.each_ref(),
            decay: [m(&k.decay[0])?, m(&k.decay[1])?],
            decay_bias: &k.decay_bias,
            a: &k.a,
            lower_bound: self.hp.kda.gate_lower_bound,
            beta: m(&k.beta)?,
            gate: [m(&k.gate[0])?, m(&k.gate[1])?],
            norm: &k.norm,
            wo: m(&k.wo)?,
        })
    }

    fn indexer<'a>(&'a self, ix: &'a Indexer) -> Result<IndexerMetal<'a>, Refused> {
        let m = |m: &'a WeightMatrix| launch(m, "the indexer's weights have no Metal kernel");
        let hp = self.hp.index;
        Ok(IndexerMetal {
            block: hp.block,
            kept: hp.kept,
            heads: hp.heads,
            q_b: m(&ix.q_b)?,
            k: m(&ix.k)?,
            k_norm: &ix.k_norm,
            k_norm_bias: &ix.k_norm_bias,
            k_norm_eps: self.hp.norm_eps,
            proj: m(&ix.proj)?,
            gate: m(&ix.gate)?,
            ape: &ix.ape,
        })
    }

    fn latent<'a>(
        &'a self,
        a: &'a Dsa,
        k_b: &'a HeadPlane,
        v_b: &'a HeadPlane,
    ) -> Result<LatentMetal<'a>, Refused> {
        let m =
            |m: &'a WeightMatrix| launch(m, "the latent attention's weights have no Metal kernel");
        let n_head = self.hp.n_head;
        Ok(LatentMetal {
            n_head,
            k_head_dim: self.hp.mla.k_head_dim,
            q_a: m(&a.q_a)?,
            q_a_norm: &a.q_a_norm,
            q_b: m(&a.q_b)?,
            kv_a: m(&a.kv_a)?,
            kv_a_norm: &a.kv_a_norm,
            k_b: heads(k_b, n_head),
            v_b: heads(v_b, n_head),
            wo: m(&a.wo)?,
            indexer: a.indexer.as_ref().map(|ix| self.indexer(ix)).transpose()?,
        })
    }

    /// With `chosen`, a watched layer's routing goes there, under the
    /// layer's index.
    fn describe<'a>(
        &'a self,
        plan: &'a DevicePlan,
        chosen: Option<&'a RoutedLog>,
    ) -> Result<Glm5NextMetal<'a>, Refused> {
        let (hp, w) = (&self.hp, &self.weights);
        let layers = w.layers.iter().zip(&plan.layers).enumerate();
        let layers = layers.map(|(il, (l, plan))| {
            Ok(LayerMetal {
                hc_attn: site(&l.hc_attn, &l.attn_norm)?,
                mixer: match (&l.mixer, &plan.mixer) {
                    (Mixer::Linear(k), MixerPlan::Linear(taps)) => {
                        MixerMetal::Linear(self.delta(k, taps)?)
                    }
                    (Mixer::Latent(a), MixerPlan::Latent { k_b, v_b }) => {
                        MixerMetal::Latent(self.latent(a, k_b, v_b)?)
                    }
                    _ => return Err("a plan made for another model"),
                },
                hc_ffn: site(&l.hc_ffn, &l.ffn_norm)?,
                ffn: match (&l.ffn, &plan.routed) {
                    (Ffn::Dense(w, act), _) => glu(w, *act)?,
                    (Ffn::Routed(m), Some(plan)) => {
                        routed(m, plan, chosen.map(|log| log.slot(il)))?
                    }
                    (Ffn::Routed(_), None) => return Err("a routed layer without its experts"),
                },
            })
        });
        Ok(Glm5NextMetal {
            n_embd: hp.n_embd,
            rms_eps: hp.rms_eps,
            sinkhorn_iters: hp.hc.sinkhorn_iters,
            hc_eps: hp.hc.eps,
            ones: &plan.ones,
            layers: layers.collect::<Result<_, Refused>>()?,
            output_norm: &w.output_norm,
            output: gemm(&w.output).ok_or("output's weights have no Metal kernel")?,
        })
    }

    /// Why the device cannot run this engine as it is set up, or `None`
    /// when it runs all of it. Ask after `kv_dtype` is set.
    pub fn device_refusal(&self) -> Option<Refused> {
        if self.kv_dtype != KvDtype::F16 {
            return Some("the K/V store is not f16, which the device's is (-ctk)");
        }
        self.plan().err()
    }

    /// Records the device run in the kernel registry when Metal is what
    /// this process runs on, as a slow path when the file has to run on
    /// the host.
    pub(super) fn probe_device_run(&self) {
        if !reg::enabled() || !metal_dense_enabled() {
            return;
        }
        let outcome = match self.device_refusal() {
            None => reg::Outcome::Hit,
            Some(_) => reg::Outcome::slow_path("the host body"),
        };
        let run = reg::Lookup::new(reg::Backend::Metal, "glm5_next.device_run", None);
        reg::record_build(run.with_role("glm5-next"), outcome);
    }
}

/// A sequence's device state when Metal is selected and serves the
/// engine, or why it could not be allocated. Refused, it runs on the host,
/// which is said on stderr: a front end that was asked for the device has
/// refused before this.
pub(super) fn new_device(engine: &Glm5NextEngine) -> Result<Option<Glm5NextDevice>, String> {
    if !metal_dense_enabled() {
        return Ok(None);
    }
    if let Some(why) = engine.device_refusal() {
        eprintln!("frink: GLM-5.3-Flash runs on the host, not on Metal: {why}");
        return Ok(None);
    }
    let model = engine.describe(engine.plan()?, None)?;
    let device = Glm5NextDevice::new(&model);
    let device =
        device.map_err(|e| format!("GLM-5.3-Flash's state was not allocated on Metal: {e}"))?;
    Ok(Some(device))
}

/// One batch on the device, from its tokens' embedding rows.
pub(super) fn forward(
    engine: &Glm5NextEngine,
    device: &mut Glm5NextDevice,
    rows: &[f32],
    want_logits: bool,
) -> Result<Vec<f32>, String> {
    let chosen = RoutedLog::new();
    let model = engine.describe(engine.plan()?, Some(&chosen))?;
    let run = Glm5NextRun::begin(device, &model, rows, want_logits);
    let run = run.map_err(|e| e.to_string())?;
    let logits = walk(engine.hp.n_layer, run).map_err(|e| e.to_string())?;
    for (il, experts) in chosen.read() {
        if let Some(m) = engine.weights.layers[il].ffn.routed() {
            m.activation_counts.observe(experts);
        }
    }
    Ok(logits)
}

impl BatchExec for Glm5NextRun<'_, '_> {
    type Out = Result<Vec<f32>, MetalError>;

    fn mixer(&mut self, il: usize) {
        Glm5NextRun::mixer(self, il);
    }

    fn ffn(&mut self, il: usize) {
        Glm5NextRun::ffn(self, il);
    }

    fn finish(self) -> Self::Out {
        Glm5NextRun::finish(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{load_glm5_next_engine_from_path, ServedEngine};

    /// What the run has no kernel for is refused by its name before a
    /// sequence starts, and the fixture as it is has none of it.
    #[test]
    fn what_the_run_cannot_take_is_named() {
        type Edit = fn(&mut Glm5NextEngine);
        fn delta(e: &mut Glm5NextEngine) -> &mut Kda {
            match &mut e.weights.layers[0].mixer {
                Mixer::Linear(k) => k,
                Mixer::Latent(_) => panic!("layer 0 is linear"),
            }
        }
        fn routed(e: &mut Glm5NextEngine) -> &mut Moe {
            let mut ffns = e.weights.layers.iter_mut().map(|l| &mut l.ffn);
            ffns.find_map(|f| match f {
                Ffn::Routed(m) => Some(&mut **m),
                Ffn::Dense(..) => None,
            })
            .expect("a routed layer")
        }
        let edits: [(&str, Edit); 7] = [
            ("", |_| ()),
            ("not f16", |e| e.kv_dtype = KvDtype::Q8_0),
            ("not 2 to 8 taps", |e| delta(e).d_conv = 9),
            ("the delta attention's shape", |e| {
                delta(e).a = vec![1.0; 3].into();
            }),
            ("sum plus an epsilon", |e| {
                routed(e).routing.weight_norm = WeightNorm::SumPlus(1e-6);
            }),
            ("one shared expert", |e| {
                routed(e).routed.shared_experts.clear();
            }),
            ("activation", |e| {
                routed(e).expert_act = frink_moe::GluAct::Geglu;
            }),
        ];
        for (why, edit) in edits {
            let path = concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/fixtures/glm5_next_tiny.gguf"
            );
            let loaded = load_glm5_next_engine_from_path(std::path::Path::new(path), None);
            let Ok(ServedEngine::Glm5Next(mut engine)) = loaded else {
                panic!("the fixture loads");
            };
            engine.device_plan = Default::default();
            edit(&mut engine);
            match engine.device_refusal() {
                None => assert_eq!(why, "", "not refused"),
                Some(got) => assert!(!why.is_empty() && got.contains(why), "{why}: {got}"),
            }
        }
    }
}
