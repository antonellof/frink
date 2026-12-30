//! Qwen4 on the device run (#1086): the engine's weights described to
//! `frink_metal::qwen4exp`, and the walk's executor that encodes each
//! step there.
//!
//! A sequence whose state is on the device ([`new_device`]) runs every
//! batch as one command buffer with one wait. The walk is
//! [`super::graph::walk`], the host's. The host dequantizes the tokens'
//! embedding rows, hashes the last tokens and reads their rows of the
//! n-gram table, which is not loaded (`crate::row_table`).
//!
//! What the run cannot take is known before a sequence starts
//! ([`Qwen4expEngine::device_refusal`]): a front end refuses `-ngl` with
//! it, and a run that asked for no device goes to the host and says why.
//! There is no third way: a batch that cannot be encoded or that the GPU
//! fails stops with that error rather than continue somewhere else.

use frink_core::kernel_registry as reg;
use frink_core::kv_store::KvDtype;
use frink_core::weight_matrix::{metal_dense_enabled, WeightMatrix};
use frink_metal::attn::{AttnExtras, LayerRope, MetalRope, MetalRopeLayout};
use frink_metal::gdn_prefill::{PrefillFfnBlock, PrefillRouted};
use frink_metal::gdn_prefill_attn::PrefillAttnBlock;
use frink_metal::gpu::{MetalError, MulMmSgLaunch, PrefillMoeMetal};
use frink_metal::qwen4exp::{
    IndexerMetal, LayerMetal, MixerMetal, PleMetal, Qwen4expDevice, Qwen4expMetal, Qwen4expRun,
    ReduceMetal, SiteMetal,
};
use frink_moe::ExpertWeights;

use super::graph::{walk, BatchExec};
use super::{attend, ffn::Ffn, hc, Mixer, Qwen4expEngine};
use crate::decoder::{ExpertBacking, MoePackedQ4Planes, MoeWeights};
use crate::loader::pack_experts;
use crate::metal_launch::gemm;
use crate::shared_gate::SharedGateForm;

/// What each routed layer needs beside the engine's own tensors, `None`
/// on a dense one.
pub(crate) struct DevicePlan {
    routed: Vec<Option<RoutedPlan>>,
}

struct RoutedPlan {
    /// The experts as planes the id kernels index.
    experts: MoePackedQ4Planes,
    /// `ffn_gate_inp` widened when the file quantizes it: the routing
    /// kernel reads f32 rows. Quantizers leave it f32.
    router: Option<Vec<f32>>,
}

impl RoutedPlan {
    fn new(m: &MoeWeights) -> Result<Self, Refused> {
        let ExpertBacking::Resident(experts) = &m.experts else {
            return Err("the experts are streamed (FRINK_EXPERT_CACHE_BYTES)");
        };
        let router = &m.router;
        Ok(Self {
            experts: pack_experts(experts)
                .ok_or("the experts are not one plane of a kind with Metal kernels")?,
            router: match router.f32_rows() {
                Some(_) => None,
                None => Some(
                    (0..router.rows())
                        .flat_map(|r| router.dequant_row(r))
                        .collect(),
                ),
            },
        })
    }
}

type Refused = &'static str;

fn launch<'a>(m: &'a WeightMatrix, what: Refused) -> Result<MulMmSgLaunch<'a>, Refused> {
    gemm(m).ok_or(what)
}

fn unsupported(e: MetalError) -> Refused {
    match e {
        MetalError::Unsupported(why) => why,
        _ => "no Metal device",
    }
}

fn reduce<'a>(r: &'a hc::Reduce) -> Result<ReduceMetal<'a>, Refused> {
    let what = "a hyper-connection's weights have no Metal kernel";
    Ok(ReduceMetal {
        norm: &r.norm,
        down: launch(&r.down, what)?,
        up: launch(&r.up, what)?,
    })
}

fn site<'a>(s: &'a hc::Site) -> Result<SiteMetal<'a>, Refused> {
    let what = "hc_inject's weights have no Metal kernel";
    Ok(SiteMetal {
        reduce: reduce(&s.reduce)?,
        inject: match &s.inject {
            hc::Inject::Joined => None,
            hc::Inject::Separate(m) => Some(launch(m, what)?),
        },
    })
}

fn swiglu<'a>(w: &'a ExpertWeights) -> Result<PrefillFfnBlock<'a>, Refused> {
    let what = "the feed-forward's weights have no Metal kernel";
    Ok(PrefillFfnBlock {
        gate: launch(&w.gate, what)?,
        up: launch(&w.up, what)?,
        down: launch(&w.down, what)?,
        fold_x: None,
        fold_act: None,
        routed: None,
    })
}

impl Qwen4expEngine {
    fn plan(&self) -> Result<&DevicePlan, Refused> {
        let built = self.device_plan.get_or_init(|| {
            let layers = self.weights.layers.iter();
            let routed = layers.map(|l| l.ffn.routed().map(RoutedPlan::new).transpose());
            let plan = DevicePlan {
                routed: routed.collect::<Result<_, _>>()?,
            };
            self.describe(&plan)?.check().map_err(unsupported)?;
            Ok(plan)
        });
        built.as_ref().map_err(|e| *e)
    }

    fn attention<'a>(&'a self, a: &'a attend::Attention) -> Result<MixerMetal<'a>, Refused> {
        let hp = &self.hp;
        let what = "the attention's weights have no Metal kernel";
        let indexer = match &a.indexer {
            None => None,
            Some(ix) => Some(IndexerMetal {
                block: ix.block,
                kept: hp.index_blocks,
                wq: launch(&ix.wq, what)?,
                wk: launch(&ix.wk, what)?,
                q_norm: &ix.q_norm,
                k_norm: &ix.k_norm,
            }),
        };
        Ok(MixerMetal::Full {
            attn: PrefillAttnBlock {
                eps: hp.rms_eps,
                fold_x: None,
                q: launch(&a.wq, what)?,
                k: launch(&a.wk, what)?,
                v: launch(&a.wv, what)?,
                n_heads: hp.n_head,
                q_gate: true,
                extras: AttnExtras {
                    q_bias: None,
                    k_bias: None,
                    v_bias: None,
                    q_norm: Some(&a.q_norm),
                    k_norm: Some(&a.k_norm),
                    v_norm: None,
                    attn_logit_softcap: None,
                    sinks: None,
                    o_bias: None,
                },
                rope: MetalRope {
                    layout: MetalRopeLayout::Neox,
                    rot_dim: Some(hp.rope.n_rot),
                    attn_factor: 1.0,
                },
                layer_rope: Some(LayerRope {
                    theta: hp.rope.theta,
                    freq_factors: hp.rope.divisors.as_ref(),
                }),
                q_scale: None,
                o_proj: launch(&a.wo, what)?,
                fold_branch: None,
            },
            n_head_kv: hp.n_head_kv,
            head_dim: hp.head_dim,
            indexer,
        })
    }

    fn feed_forward<'a>(
        &'a self,
        ffn: &'a Ffn,
        plan: Option<&'a RoutedPlan>,
    ) -> Result<PrefillFfnBlock<'a>, Refused> {
        let (m, plan) = match (ffn, plan) {
            (Ffn::Dense(w), _) => return swiglu(w),
            (Ffn::Routed(m), Some(plan)) => (m, plan),
            (Ffn::Routed(_), None) => return Err("a routed layer without its experts"),
        };
        if m.shared_gate.form != SharedGateForm::Sigmoid {
            return Err("the shared expert's gate is not a sigmoid");
        }
        let router = match (&plan.router, m.routed.router.f32_rows()) {
            (Some(widened), _) => widened,
            (None, Some(t)) => &t.data,
            (None, None) => return Err("ffn_gate_inp has no f32 rows"),
        };
        let moe = PrefillMoeMetal {
            router_w: router,
            top_k: self.hp.n_expert_used,
            renormalize: true,
            packed: plan.experts.view(),
            oai: None,
            expert_slots: None,
        };
        if !moe.is_supported() {
            return Err("no Metal routing for this expert count or kind");
        }
        Ok(PrefillFfnBlock {
            routed: Some(PrefillRouted {
                moe,
                shared_gate: Some(&m.shared_gate.row),
            }),
            ..swiglu(&m.shared)?
        })
    }

    fn describe<'a>(&'a self, plan: &'a DevicePlan) -> Result<Qwen4expMetal<'a>, Refused> {
        let (hp, w) = (&self.hp, &self.weights);
        let layers = w.layers.iter().zip(&plan.routed).map(|(l, routed)| {
            Ok(LayerMetal {
                hc_attn: site(&l.hc_attn)?,
                mixer: match &l.mixer {
                    Mixer::Linear(g) => MixerMetal::Linear(
                        g.prefill_block(hp.rms_eps, gemm)
                            .ok_or("the gated delta net's weights have no Metal kernel")?,
                    ),
                    Mixer::Full(a) => self.attention(a)?,
                },
                hc_ffn: site(&l.hc_ffn)?,
                ffn: self.feed_forward(&l.ffn, routed.as_ref())?,
            })
        });
        let table = "the n-gram embedding's weights have no Metal kernel";
        Ok(Qwen4expMetal {
            streams: hp.streams,
            n_embd: hp.n_embd,
            eps: hp.rms_eps,
            layers: layers.collect::<Result<_, Refused>>()?,
            ple: match &w.ple {
                None => None,
                Some(p) => Some(PleMetal {
                    key: launch(&p.key, table)?,
                    value: launch(&p.value, table)?,
                    key_norm: &p.key_norm,
                    query_norm: &p.query_norm,
                    conv_norm: &p.conv_norm,
                    conv: &p.conv,
                    dilation: p.hash.n_gram,
                }),
            },
            head: reduce(&w.head)?,
            output: launch(self.output(), "output's weights have no Metal kernel")?,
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
        let run = reg::Lookup::new(reg::Backend::Metal, "qwen4exp.device_run", None);
        reg::record_build(run.with_role("qwen4exp"), outcome);
    }
}

/// A sequence's device state when Metal is selected and serves the
/// engine. Refused, it runs on the host, which is said on stderr: a front
/// end that was asked for the device has refused before this.
pub(super) fn new_device(engine: &Qwen4expEngine) -> Option<Qwen4expDevice> {
    if !metal_dense_enabled() {
        return None;
    }
    if let Some(why) = engine.device_refusal() {
        eprintln!("frink: Qwen4 runs on the host, not on Metal: {why}");
        return None;
    }
    let device = engine.plan().and_then(|plan| {
        let model = engine.describe(plan)?;
        Qwen4expDevice::new(&model).map_err(unsupported)
    });
    Some(device.unwrap_or_else(|why| panic!("Qwen4's state was not allocated on Metal: {why}")))
}

/// One batch on the device.
pub(super) fn forward(
    engine: &Qwen4expEngine,
    device: &mut Qwen4expDevice,
    embedded: &[f32],
    found: &[f32],
    want_logits: bool,
) -> Vec<f32> {
    let mut run = || -> Result<Vec<f32>, String> {
        let model = engine.describe(engine.plan()?)?;
        let run = Qwen4expRun::begin(device, &model, embedded, found);
        let run = run.map_err(|e| e.to_string())?;
        walk(&engine.weights, run, want_logits).map_err(|e| e.to_string())
    };
    // The trait has no way to return it, and going on elsewhere would be a
    // silent change of backend halfway through an answer.
    run().unwrap_or_else(|why| panic!("a Qwen4 batch failed on Metal: {why}"))
}

impl BatchExec for Qwen4expRun<'_, '_> {
    type Out = Result<Vec<f32>, MetalError>;

    fn n_gram(&mut self) {
        Qwen4expRun::n_gram(self);
    }

    fn read_mixer(&mut self, il: usize) {
        Qwen4expRun::read_mixer(self, il);
    }

    fn mixer(&mut self, il: usize) {
        Qwen4expRun::mixer(self, il);
    }

    fn crop(&mut self) {
        Qwen4expRun::crop(self);
    }

    fn write(&mut self) {
        Qwen4expRun::write(self);
    }

    fn read_ffn(&mut self, il: usize) {
        Qwen4expRun::read_ffn(self, il);
    }

    fn ffn(&mut self, il: usize) {
        Qwen4expRun::ffn(self, il);
    }

    fn finish(self, want_logits: bool) -> Self::Out {
        Qwen4expRun::finish(self, want_logits)
    }
}
