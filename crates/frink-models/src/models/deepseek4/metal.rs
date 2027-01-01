//! DeepSeek-V4 on the device run (#1110): the engine's weights described to
//! `frink_metal::deepseek4`, and the walk's executor that encodes each step
//! there. The residual streams' and the routed experts' descriptions are
//! GLM-5.3-Flash's too ([`crate::models::glm5_next`]).
//!
//! A sequence whose state is on the device ([`new_device`]) runs every
//! batch there. With the experts in memory that is one command buffer with
//! one wait, and the host only dequantizes the tokens' embedding rows and
//! looks up the experts of the hash-routed layers. Streamed experts are
//! [`super::streamed`]'s. The walk is [`walk`], the host's.
//!
//! What the run cannot take is known before a sequence starts
//! ([`Deepseek4Engine::device_refusal`]): a front end refuses `-ngl` with
//! it, and a run that asked for no device goes to the host and says why.
//! There is no third way: a batch that cannot be encoded or that the GPU
//! fails ends its sequence with that error ([`crate::Engine::failure`])
//! rather than continue somewhere else. The engine goes on serving others.
//!
//! `deepseek41` stays on the host: its lagged gates, its Engram layers, its
//! candidate runs and the cut to the batch's tail are not in the run.

use std::sync::{Arc, Mutex};

use frink_core::kernel_registry as reg;
use frink_core::kv_store::KvDtype;
use frink_core::weight_matrix::{metal_dense_enabled, WeightMatrix};
use frink_metal::deepseek4::{
    AttentionMetal, CompressorMetal, Deepseek4Device, Deepseek4Metal, Deepseek4Run, HeadGates,
    IndexerMetal, LayerMetal, RopeMetal,
};
use frink_metal::gdn_prefill::{ExpertLatent, PrefillFfnBlock, PrefillRouted};
use frink_metal::glm5_next::{HeadsMetal, SiteMetal};
use frink_metal::gpu::{PrefillMoeMetal, RouteGate, ScoreFunc, ScoreSum};
use frink_metal::routed_log::RoutedSlot;
use frink_moe::{GatingFunction, WeightNorm};

use super::attend::{Attention, IndexKeys, Rope};
use super::compress::Compressor;
use super::graph::walk;
use super::hc::{HcSite, HC_MULT};
use super::moe::{Moe, Selection};
use super::streamed::{Batch, DeviceCounts};
use super::{Deepseek4Engine, DEEPSEEK4_ARCH};
use crate::device_plan::{glu, glu_act, launch, unsupported, Refused, RoutedPlan};
use crate::loader::{pack_heads, HeadPlane};
use crate::metal_launch::gemm;
use crate::routed_batch::Latent;

/// What the run reads beside the engine's own tensors.
pub(crate) struct DevicePlan {
    /// The streams' norm and a query head's have no weight: ones.
    stream_ones: Arc<[f32]>,
    head_ones: Arc<[f32]>,
    /// Of the layers without a compressor, and of those with one.
    rope_raw: RopeTables,
    rope_compressed: RopeTables,
    layers: Vec<LayerPlan>,
    counts: Mutex<DeviceCounts>,
}

/// A rotation's divisors by band, and the inverse's.
struct RopeTables {
    divisors: Arc<[f32]>,
    back: Arc<[f32]>,
}

impl RopeTables {
    fn new(rope: &Rope) -> Self {
        let divisors = match &rope.yarn {
            None => vec![1.0; rope.n_rot / 2],
            Some(y) => y.divisors(),
        };
        Self {
            back: divisors.iter().map(|d| -d).collect(),
            divisors: divisors.into(),
        }
    }

    fn describe<'a>(&'a self, rope: &Rope) -> RopeMetal<'a> {
        RopeMetal {
            n_rot: rope.n_rot,
            freq_base: rope.freq_base,
            mscale: rope.yarn.as_ref().map_or(1.0, |y| y.mscale()),
            divisors: &self.divisors,
            back: &self.back,
        }
    }
}

struct LayerPlan {
    /// `attn_output_a`, its groups side by side.
    o_a: HeadPlane,
    /// The divisors that turn block `b` by its first token's position.
    block_divisors: Arc<[f32]>,
    routed: RoutedPlan,
}

/// The experts [`Selection::ByToken`] names for a batch, by layer.
type Hashed = Vec<Option<Vec<i32>>>;

/// One sublayer's hyper-connection and its norm.
pub(in crate::models) fn site<'a>(
    s: &'a HcSite,
    norm: &'a Arc<[f32]>,
) -> Result<SiteMetal<'a>, Refused> {
    Ok(SiteMetal {
        fun: launch(&s.fun, "a hyper-connection's weights have no Metal kernel")?,
        base: &s.base,
        scale: s.scale,
        norm,
    })
}

/// `n` heads' matrices as the run takes them.
pub(crate) fn heads(p: &HeadPlane, n: usize) -> HeadsMetal<'_> {
    HeadsMetal {
        weights: p.bytes.as_slice(),
        kind: p.kind,
        heads: n,
        rows: p.rows,
        scales: p.scales.as_deref(),
    }
}

fn expert_latent(l: &Latent) -> Result<ExpertLatent<'_>, Refused> {
    let what = "the matrices of the experts' latent have no Metal kernel";
    Ok(ExpertLatent {
        down: launch(&l.down, what)?,
        norm: l.norm.as_ref().map(|(w, eps)| (w, *eps)),
        up: launch(&l.up, what)?,
    })
}

/// A routed layer and its shared expert, as [`experts`] takes them.
pub(crate) fn routed<'a>(
    m: &'a Moe,
    plan: &'a RoutedPlan,
    hashed: Option<&'a [i32]>,
    report: Option<RoutedSlot<'a>>,
) -> Result<PrefillFfnBlock<'a>, Refused> {
    let [shared] = &m.routed.shared_experts[..] else {
        return Err("a routed layer with other than one shared expert's tensors");
    };
    Ok(PrefillFfnBlock {
        routed: Some(experts(m, plan, hashed, report)?),
        ..glu(shared, m.shared_act)?
    })
}

/// A layer's routed experts alone, `hashed` the batch's where the token's
/// id names them ([`Selection::ByToken`]). A watched layer's choices go to
/// `report`; DeepSeek-V4 reads them itself and has none.
pub(crate) fn experts<'a>(
    m: &'a Moe,
    plan: &'a RoutedPlan,
    hashed: Option<&'a [i32]>,
    report: Option<RoutedSlot<'a>>,
) -> Result<PrefillRouted<'a>, Refused> {
    let func = match m.routing.gating {
        GatingFunction::Softmax => ScoreFunc::Softmax,
        GatingFunction::Sigmoid => ScoreFunc::Sigmoid,
        GatingFunction::SqrtSoftplus => ScoreFunc::SqrtSoftplus,
    };
    if matches!(m.selection, Selection::ByToken(_)) != hashed.is_some() {
        return Err("a hash-routed layer without its tokens' experts");
    }
    if m.routing.groups.0 > 1 {
        return Err("experts chosen by group");
    }
    let sum = match m.routing.weight_norm {
        WeightNorm::Off => ScoreSum::Off,
        // ggml's `build_moe_ffn` clamps the sum it divides by.
        WeightNorm::ClampedSum => ScoreSum::AtLeast(6.103_515_6e-5),
        WeightNorm::SumPlus(eps) => ScoreSum::Plus(eps),
    };
    let moe = PrefillMoeMetal {
        router: plan.router(&m.routed)?,
        top_k: m.routing.n_expert_used,
        renormalize: sum != ScoreSum::Off,
        gate: RouteGate::Scored {
            func,
            given: hashed,
            selection_bias: plan.selection_bias.as_ref(),
            ties: frink_moe::RankedOn::this_run().router(
                frink_moe::SelectionRule::BiasAfterGating,
                m.routing.gating,
                plan.selection_bias.is_some(),
                m.routed.router.rows(),
            ),
            sum,
            scale: match m.routing.scale {
                0.0 => 1.0,
                scale => scale,
            },
        },
        act: glu_act(m.expert_act)?,
        packed: plan.planes(&m.routed)?,
        oai: None,
        experts_at: plan.experts_at(&m.routed),
        report: report.filter(|_| m.routed.activation_counts.is_watched()),
    };
    if !moe.is_supported() {
        return Err("no Metal routing for this expert count or kind");
    }
    Ok(PrefillRouted {
        moe,
        shared_gate: None,
        latent: m.latent.as_ref().map(expert_latent).transpose()?,
    })
}

impl Deepseek4Engine {
    fn plan(&self) -> Result<&DevicePlan, Refused> {
        let built = self.device_plan.get_or_init(|| {
            let hp = &self.hp;
            if hp.arch != DEEPSEEK4_ARCH || !hp.query_heads_normed {
                return Err("DeepSeek-V4.1's graph is not in the device run");
            }
            let (raw, compressed) = (&hp.rope_raw, &hp.rope_compressed);
            let rope_compressed = RopeTables::new(compressed);
            let layers = self.weights.layers.iter().map(|l| {
                let ratio = l.attn.compressor.as_ref().map_or(1, |c| c.geometry.ratio);
                let by = rope_compressed.divisors.iter();
                Ok(LayerPlan {
                    o_a: pack_heads(&l.attn.o_a)
                        .ok_or("attn_output_a is not one plane of a kind with Metal kernels")?,
                    block_divisors: by.map(|d| d / ratio as f32).collect(),
                    routed: RoutedPlan::streamed_too(&l.moe.routed)?,
                })
            });
            let layers = layers.collect::<Result<_, Refused>>()?;
            let plan = DevicePlan {
                stream_ones: vec![1.0; HC_MULT * hp.n_embd].into(),
                head_ones: vec![1.0; hp.head_dim].into(),
                rope_raw: RopeTables::new(raw),
                rope_compressed,
                layers,
                counts: Mutex::default(),
            };
            let model = self.describe(&plan, &self.hashed(&[]))?.check();
            model.map_err(unsupported)?;
            Ok(plan)
        });
        built.as_ref().map_err(|e| *e)
    }

    /// `ffn_gate_tid2eid`'s rows for `tokens`.
    fn hashed(&self, tokens: &[usize]) -> Hashed {
        let k = self.hp.n_expert_used;
        let layer = |table: &[u32]| {
            let rows = tokens.iter().flat_map(|t| &table[t * k..(t + 1) * k]);
            rows.map(|&e| e as i32).collect()
        };
        let layers = self.weights.layers.iter().map(|l| match &l.moe.selection {
            Selection::Scored => None,
            Selection::ByToken(table) => Some(layer(table)),
        });
        layers.collect()
    }

    fn compressor<'a>(
        &'a self,
        c: &'a Compressor,
        plan: &'a LayerPlan,
    ) -> Result<CompressorMetal<'a>, Refused> {
        let what = "a compressor's weights have no Metal kernel";
        let (Some(gate), Some(ape)) = (&c.gate, &c.ape) else {
            return Err("a compressor without a gate or its places' bias");
        };
        Ok(CompressorMetal {
            ratio: c.geometry.ratio,
            overlap: c.geometry.overlap,
            kv: launch(&c.kv, what)?,
            gate: launch(gate, what)?,
            ape,
            norm: &c.norm,
            divisors: &plan.block_divisors,
        })
    }

    fn attention<'a>(
        &'a self,
        a: &'a Attention,
        il: usize,
        plan: &'a DevicePlan,
    ) -> Result<AttentionMetal<'a>, Refused> {
        let m = |m: &'a WeightMatrix| launch(m, "the attention's weights have no Metal kernel");
        let (hp, layer) = (&self.hp, &plan.layers[il]);
        let rope = match hp.history[il] {
            Some(_) => plan.rope_compressed.describe(&hp.rope_compressed),
            None => plan.rope_raw.describe(&hp.rope_raw),
        };
        let indexer = match (&a.indexer, &a.index_keys) {
            (None, None) => None,
            (Some(ix), Some(IndexKeys::Compressed(keys))) => Some(IndexerMetal {
                keys: self.compressor(keys, layer)?,
                q_b: m(&ix.q_b)?,
                proj: m(&ix.proj)?,
                kept: hp.index_top_k,
                rotation: hp.index_rotation.ok_or("an indexer without its rotation")?,
            }),
            _ => return Err("an indexer whose keys are not compressed on its own layer"),
        };
        let compressor = a.compressor.as_ref();
        Ok(AttentionMetal {
            n_head: hp.n_head,
            window: hp.n_swa,
            q_a: m(&a.q_a)?,
            q_a_norm: &a.q_a_norm,
            q_b: m(&a.q_b)?,
            ones: &plan.head_ones,
            kv: m(&a.kv)?,
            kv_norm: &a.kv_norm,
            sinks: &a.sinks,
            o_a: heads(&layer.o_a, a.o_a.len()),
            o_b: m(&a.o_b)?,
            rope,
            compressor: compressor.map(|c| self.compressor(c, layer)).transpose()?,
            indexer,
        })
    }

    fn describe<'a>(
        &'a self,
        plan: &'a DevicePlan,
        hashed: &'a Hashed,
    ) -> Result<Deepseek4Metal<'a>, Refused> {
        let (hp, w) = (&self.hp, &self.weights);
        let layers = w.layers.iter().zip(&plan.layers).zip(hashed).enumerate();
        let layers = layers.map(|(il, ((l, plan_l), hashed))| {
            Ok(LayerMetal {
                hc_attn: site(&l.hc_attn, &l.attn_norm)?,
                attn: self.attention(&l.attn, il, plan)?,
                hc_ffn: site(&l.hc_ffn, &l.ffn_norm)?,
                ffn: routed(&l.moe, &plan_l.routed, hashed.as_deref(), None)?,
            })
        });
        let head = w.hc_head.as_ref().ok_or("no output_hc_fn")?;
        Ok(Deepseek4Metal {
            n_embd: hp.n_embd,
            rms_eps: hp.rms_eps,
            sinkhorn_iters: hp.hc.sinkhorn_iters,
            hc_eps: hp.hc.eps,
            ones: &plan.stream_ones,
            layers: layers.collect::<Result<_, Refused>>()?,
            hc_head: HeadGates {
                fun: launch(&head.fun, "output_hc_fn's weights have no Metal kernel")?,
                base: &head.base,
                scale: head.scale,
            },
            output_norm: &w.output_norm,
            output: gemm(&w.output).ok_or("output's weights have no Metal kernel")?,
        })
    }

    /// What the batches on the device came to since the load.
    pub fn device_counts(&self) -> DeviceCounts {
        let counts = |p: &DevicePlan| *p.counts.lock().unwrap_or_else(|e| e.into_inner());
        self.plan().map(counts).unwrap_or_default()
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
        let run = reg::Lookup::new(reg::Backend::Metal, "deepseek4.device_run", None);
        reg::record_build(run.with_role(self.hp.arch), outcome);
    }
}

/// A sequence's device state when Metal is selected and serves the
/// engine, or why it could not be allocated. Refused, it runs on the host,
/// which is said on stderr: a front end that was asked for the device has
/// refused before this.
pub(super) fn new_device(engine: &Deepseek4Engine) -> Result<Option<Deepseek4Device>, String> {
    if !metal_dense_enabled() {
        return Ok(None);
    }
    if let Some(why) = engine.device_refusal() {
        eprintln!("frink: DeepSeek-V4 runs on the host, not on Metal: {why}");
        return Ok(None);
    }
    let hashed = engine.hashed(&[]);
    let model = engine.describe(engine.plan()?, &hashed)?;
    let device = Deepseek4Device::new(&model);
    let device =
        device.map_err(|e| format!("DeepSeek-V4's state was not allocated on Metal: {e}"))?;
    Ok(Some(device))
}

/// One batch on the device, from its tokens and their embedding rows, `ahead`
/// what the sequence learned of guessing.
pub(super) fn forward(
    engine: &Deepseek4Engine,
    (device, ahead): (&mut Deepseek4Device, &mut usize),
    tokens: &[usize],
    rows: &[f32],
    want_logits: bool,
) -> Result<Vec<f32>, String> {
    let (plan, hashed) = (engine.plan()?, engine.hashed(tokens));
    let model = engine.describe(plan, &hashed)?;
    let run = Deepseek4Run::begin(device, &model, rows, want_logits);
    let run = run.map_err(|e| e.to_string())?;
    let batch = Batch::new(run, engine, tokens.len(), &hashed, ahead);
    let (logits, counts) = walk(engine.hp.n_layer, batch)?;
    let mut all = plan.counts.lock().unwrap_or_else(|e| e.into_inner());
    all.add(&counts);
    Ok(logits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{load_deepseek4_engine_from_path, ServedEngine};

    fn load(name: &str) -> Deepseek4Engine {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
        let path = format!("{dir}/{name}_tiny.gguf");
        let loaded = load_deepseek4_engine_from_path(std::path::Path::new(&path), None);
        let Ok(ServedEngine::Deepseek4(mut engine)) = loaded else {
            panic!("{name} loads");
        };
        engine.device_plan = Default::default();
        *engine
    }

    /// What the run has no kernel for is refused by its name before a
    /// sequence starts, and the fixtures as they are have none of it.
    #[test]
    fn what_the_run_cannot_take_is_named() {
        type Edit = fn(&mut Deepseek4Engine);
        let edits: [(&str, Edit); 8] = [
            ("", |_| ()),
            ("not f16", |e| e.kv_dtype = KvDtype::Q8_0),
            ("the attention's shape", |e| {
                e.weights.layers[0].attn.sinks = vec![1.0; 3].into();
            }),
            ("without a gate", |e| {
                e.weights.layers[1].attn.compressor.as_mut().unwrap().ape = None;
            }),
            ("without its rotation", |e| e.hp.index_rotation = None),
            ("no output_hc_fn", |e| e.weights.hc_head = None),
            ("one shared expert", |e| {
                e.weights.layers[0].moe.routed.shared_experts.clear();
            }),
            ("activation", |e| {
                e.weights.layers[0].moe.expert_act = frink_moe::GluAct::Geglu;
            }),
        ];
        for (why, edit) in edits {
            let mut engine = load("deepseek4");
            edit(&mut engine);
            match engine.device_refusal() {
                None => assert_eq!(why, "", "not refused"),
                Some(got) => assert!(!why.is_empty() && got.contains(why), "{why}: {got}"),
            }
        }
        for name in ["deepseek4_q8", "deepseek4_mxfp4", "deepseek4_mtp"] {
            assert_eq!(load(name).device_refusal(), None, "{name}");
        }
        let v41 = load("deepseek41").device_refusal().expect("refused");
        assert!(v41.contains("V4.1"), "{v41}");
    }

    /// One divisor a band turns as [`Rope::apply`] does, and the negated
    /// ones as [`Rope::undo`].
    #[test]
    fn a_divisor_a_band_is_the_rotation() {
        let engine = load("deepseek4");
        let rope = &engine.hp.rope_compressed;
        assert!(rope.yarn.is_some(), "the fixture scales its rotation");
        let (tables, d) = (RopeTables::new(rope), engine.hp.head_dim);
        let m = tables.describe(rope);
        let row: Vec<f32> = (0..d).map(|i| (i as f32 * 0.7).sin()).collect();
        for pos in [1usize, 37, 900] {
            for (back, by) in [(false, m.divisors), (true, m.back)] {
                let mut want = row.clone();
                match back {
                    false => rope.apply(&mut want, pos),
                    true => rope.undo(&mut want, pos),
                }
                let mut got = row.clone();
                for (b, by) in by.iter().enumerate() {
                    let at = d - m.n_rot + 2 * b;
                    let freq = m.freq_base.powf(-(2.0 * b as f32) / m.n_rot as f32);
                    let (s, c) = (pos as f32 * freq / by).sin_cos();
                    got[at] = (row[at] * c - row[at + 1] * s) * m.mscale;
                    got[at + 1] = (row[at] * s + row[at + 1] * c) * m.mscale;
                }
                for (g, w) in got.iter().zip(&want) {
                    assert!((g - w).abs() < 2e-3, "{pos}, back {back}: {g} and {w}");
                }
            }
        }
    }
}
