//! Qwen4 on the device run (#1086): the engine's weights described to
//! `frink_metal::qwen4exp`, and the walk's executor that encodes each
//! step there.
//!
//! A sequence whose state is on the device ([`new_device`]) runs every
//! batch as one command buffer with one wait. The walk is
//! [`super::graph::walk`], the host's. The host dequantizes the tokens'
//! embedding rows, hashes the last tokens and reads their rows of the
//! n-gram table, which is not loaded (`crate::row_table`), and norms what an
//! MTP block's input is made of.
//!
//! What the run cannot take is known before a sequence starts
//! ([`Qwen4expEngine::device_refusal`]): a front end refuses `-ngl` with
//! it, and a run that asked for no device goes to the host and says why.
//! There is no third way: a batch that cannot be encoded or that the GPU
//! fails ends its sequence with that error ([`crate::Engine::failure`])
//! rather than continue somewhere else. The engine goes on serving others.

use frink_core::kernel_registry as reg;
use frink_core::kv_store::KvDtype;
use frink_core::weight_matrix::metal_dense_enabled;
use frink_metal::attn::{AttnExtras, LayerRope, MetalRope, MetalRopeLayout};
use frink_metal::gdn_prefill::{PrefillFfnBlock, PrefillRouted};
use frink_metal::gdn_prefill_attn::PrefillAttnBlock;
use frink_metal::gpu::{ExpertsAt, MetalError, PrefillMoeMetal};
use frink_metal::qwen4exp::{
    IndexerMetal, InputRows, LayerMetal, MixerMetal, PleMetal, Positions, Qwen4expDevice,
    Qwen4expMetal, Qwen4expRun, ReduceMetal, SiteMetal, Wanted,
};
use frink_metal::routed_log::{RoutedLog, RoutedSlot};
use frink_moe::GluAct;

use super::graph::{walk, Answer, BatchExec, Rows, Want};
use super::placed::Span;
use super::{attend, ffn::Ffn, hc, Mixer, Qwen4expEngine};
use crate::device_plan::{glu, launch, unsupported, Refused, RoutedPlan};
use crate::metal_launch::gemm;
use crate::shared_gate::SharedGateForm;

/// What each routed layer needs beside the engine's own tensors, `None`
/// on a dense one.
pub(crate) struct DevicePlan {
    routed: Vec<Option<RoutedPlan>>,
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

impl Qwen4expEngine {
    fn plan(&self) -> Result<&DevicePlan, Refused> {
        let built = self.device_plan.get_or_init(|| {
            let layers = self.weights.layers.iter();
            let routed = layers.map(|l| l.ffn.routed().map(RoutedPlan::new).transpose());
            let plan = DevicePlan {
                routed: routed.collect::<Result<_, _>>()?,
            };
            self.describe(&plan, None)?.check().map_err(unsupported)?;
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
                    score: Default::default(),
                    sinks: None,
                    o_bias: None,
                },
                rope: MetalRope {
                    layout: MetalRopeLayout::Neox,
                    rot_dim: Some(hp.rope.n_rot),
                    attn_factor: 1.0,
                    yarn: None,
                },
                layer_rope: Some(LayerRope {
                    theta: hp.rope.theta,
                    freq_factors: None,
                    attn_factor: None,
                }),
                o_proj: launch(&a.wo, what)?,
                fold_branch: None,
                value_anchor: None,
                window: None,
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
        report: Option<RoutedSlot<'a>>,
    ) -> Result<PrefillFfnBlock<'a>, Refused> {
        let (m, plan) = match (ffn, plan) {
            (Ffn::Dense(w), _) => return glu(w, GluAct::Swiglu),
            (Ffn::Routed(m), Some(plan)) => (m, plan),
            (Ffn::Routed(_), None) => return Err("a routed layer without its experts"),
        };
        if m.shared_gate.form != SharedGateForm::Sigmoid {
            return Err("the shared expert's gate is not a sigmoid");
        }
        let moe = PrefillMoeMetal {
            router: plan.router(&m.routed)?,
            top_k: self.hp.n_expert_used,
            renormalize: true,
            gate: Default::default(),
            act: frink_metal::glu::GluMetal::Swiglu,
            packed: plan.planes(&m.routed)?,
            oai: None,
            experts_at: ExpertsAt::Index,
            report: report.filter(|_| m.routed.activation_counts.is_watched()),
        };
        if !moe.is_supported() {
            return Err("no Metal routing for this expert count or kind");
        }
        Ok(PrefillFfnBlock {
            routed: Some(PrefillRouted {
                moe,
                shared_gate: Some(&m.shared_gate.row),
                latent: None,
            }),
            ..glu(&m.shared, GluAct::Swiglu)?
        })
    }

    /// With `chosen`, a watched layer's routing goes there, under the
    /// layer's index.
    fn describe<'a>(
        &'a self,
        plan: &'a DevicePlan,
        chosen: Option<&'a RoutedLog>,
    ) -> Result<Qwen4expMetal<'a>, Refused> {
        let (hp, w) = (&self.hp, &self.weights);
        let layers = w.layers.iter().zip(&plan.routed).enumerate();
        let layers = layers.map(|(il, (l, routed))| {
            let report = chosen.map(|log| log.slot(il));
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
                ffn: self.feed_forward(&l.ffn, routed.as_ref(), report)?,
            })
        });
        let table = "the n-gram embedding's weights have no Metal kernel";
        Ok(Qwen4expMetal {
            streams: hp.streams,
            n_embd: hp.n_embd,
            eps: hp.rms_eps,
            pair: match &w.pair {
                None => None,
                Some(p) => Some(launch(&p.eh_proj, "nextn.eh_proj has no Metal kernel")?),
            },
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
            head: reduce(w.head.weights())?,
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

/// Whether a sequence of `engine` runs on the device.
pub(super) fn runs(engine: &Qwen4expEngine) -> bool {
    metal_dense_enabled() && engine.device_refusal().is_none()
}

/// The logits after one row of streams.
pub(super) fn project(engine: &Qwen4expEngine, streams: &[f32]) -> Result<Vec<f32>, String> {
    let model = engine.describe(engine.plan()?, None)?;
    Qwen4expRun::project(&model, streams).map_err(|e| e.to_string())
}

/// A sequence's device state when Metal is selected and serves the
/// engine, or why it could not be allocated. Refused, it runs on the host, which is said on stderr: a front
/// end that was asked for the device has refused before this.
pub(super) fn new_device(engine: &Qwen4expEngine) -> Result<Option<Qwen4expDevice>, String> {
    if !metal_dense_enabled() {
        return Ok(None);
    }
    if let Some(why) = engine.device_refusal() {
        eprintln!("frink: Qwen4 runs on the host, not on Metal: {why}");
        return Ok(None);
    }
    let model = engine.describe(engine.plan()?, None)?;
    let device = Qwen4expDevice::new(&model);
    let device = device.map_err(|e| format!("Qwen4's state was not allocated on Metal: {e}"))?;
    Ok(Some(device))
}

/// One batch on the device, from its embedding rows or an MTP block's
/// pairs.
pub(super) fn forward(
    engine: &Qwen4expEngine,
    device: &mut Qwen4expDevice,
    rows: &[f32],
    found: &[f32],
    at: &Span,
    want: Want,
) -> Result<Answer, String> {
    let chosen = RoutedLog::new();
    let model = engine.describe(engine.plan()?, Some(&chosen))?;
    let input = match engine.weights.pair {
        None => InputRows::Embedded(rows),
        Some(_) => InputRows::Pairs(rows),
    };
    let positions = Positions {
        rows: &at.rows,
        blocks: &at.blocks,
        band_stream: &engine.hp.rope.band_stream,
    };
    let wanted = Wanted {
        logit_rows: match want.logits {
            Rows::None => 0,
            Rows::Last => 1,
            Rows::Every => at.len(),
        },
        streams: want.streams,
    };
    let run = Qwen4expRun::begin(device, &model, input, found, positions, wanted);
    let run = run.map_err(|e| e.to_string())?;
    let answer = walk(&engine.weights, run, want).map_err(|e| e.to_string())?;
    for (il, experts) in chosen.read() {
        if let Some(m) = engine.weights.layers[il].ffn.routed() {
            m.activation_counts.observe(experts);
        }
    }
    Ok(Answer {
        logits: answer.logits,
        streams: answer.streams,
    })
}

impl BatchExec for Qwen4expRun<'_, '_> {
    type Out = Result<frink_metal::qwen4exp::Answer, MetalError>;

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

    fn tap(&mut self) {
        Qwen4expRun::tap(self);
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

    /// What it hands back was said when it began.
    fn finish(self, _logits: bool) -> Self::Out {
        Qwen4expRun::finish(self)
    }
}
