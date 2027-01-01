//! RWKV on the device run (#1242): the engine's weights described to
//! `frink_metal::rwkv`.
//!
//! A sequence whose state is on the device ([`new_device`]) runs every batch
//! as one command buffer with one wait. The host dequantizes the tokens'
//! embedding rows and nothing else.
//!
//! What the run cannot take is known before a sequence starts
//! ([`RwkvEngine::device_refusal`]): a front end refuses `-ngl` with it, and a
//! run that asked for no device goes to the host and says why. There is no
//! third way: a batch that cannot be encoded or that the GPU fails ends its
//! sequence with that error ([`crate::Engine::failure`]) rather than continue
//! somewhere else. The engine goes on serving others.

use std::sync::Arc;

use frink_core::kernel_registry as reg;
use frink_core::weight_matrix::{metal_dense_enabled, WeightMatrix};
use frink_metal::gpu::MulMmSgLaunch;
use frink_metal::rwkv::{
    run_batch, FfnMetal, LayerMetal, LinearMetal, LowRankMetal, NormMetal, Recurrence as Metal6,
    RwkvDevice, RwkvMetal, TimeMetal, TimeMix6Metal, TimeMixMetal,
};

use super::super::rwkv6_base::{self, Linear, Recurrence};
use super::super::rwkv7_base::{LowRank, TimeMix};
use super::{Ffn, RwkvEngine, Time};
use crate::device_plan::{launch, unsupported, Refused};
use crate::norm::NormOp;

/// What the device run reads beside the engine's own tensors: the norms'
/// vectors and RWKV-6's `time_mix_w2`, each shared with the buffer made of it.
pub(super) struct DevicePlan {
    tok_norm: Option<NormPlan>,
    layers: Vec<LayerPlan>,
    output_norm: NormPlan,
}

struct LayerPlan {
    time_norm: NormPlan,
    ffn_norm: NormPlan,
    /// The five matrices that the host multiplies by one at a time.
    mix_up: Option<Arc<[f32]>>,
}

impl LayerPlan {
    fn new(l: &super::Layer) -> Result<Self, Refused> {
        Ok(Self {
            time_norm: NormPlan::new(&l.time_norm)?,
            ffn_norm: NormPlan::new(&l.ffn_norm)?,
            mix_up: match &l.time {
                Time::Rwkv6(t) => Some(joined(&t.mix_up)?),
                Time::Rwkv7(_) => None,
            },
        })
    }
}

fn joined(terms: &[WeightMatrix; 5]) -> Result<Arc<[f32]>, Refused> {
    let one = |m: &_| match m {
        WeightMatrix::F32(t) => Ok(t.data.to_vec()),
        _ => Err("`time_mix_w2` is not in F32"),
    };
    let terms: Result<Vec<_>, Refused> = terms.iter().map(one).collect();
    Ok(terms?.concat().into())
}

struct NormPlan {
    weight: Arc<[f32]>,
    bias: Option<Arc<[f32]>>,
    centred: bool,
}

impl NormPlan {
    fn new(norm: &NormOp) -> Result<Self, Refused> {
        match norm {
            NormOp::Rms(weight) => Ok(Self {
                weight: weight.clone(),
                bias: None,
                centred: false,
            }),
            NormOp::LayerNormBias { weight, bias } | NormOp::RmsBias { weight, bias } => Ok(Self {
                weight: weight[..].into(),
                bias: Some(bias[..].into()),
                centred: matches!(norm, NormOp::LayerNormBias { .. }),
            }),
            _ => Err("a norm of another kind"),
        }
    }

    fn view(&self) -> NormMetal<'_> {
        NormMetal {
            weight: &self.weight,
            bias: self.bias.as_ref(),
            centred: self.centred,
        }
    }
}

fn matrix(m: &WeightMatrix) -> Result<MulMmSgLaunch<'_>, Refused> {
    launch(m, "the weights have no Metal kernel")
}

fn low_rank(l: &LowRank) -> Result<LowRankMetal<'_>, Refused> {
    Ok(LowRankMetal {
        down: matrix(&l.down)?,
        up: matrix(&l.up)?,
        bias: l.bias.as_ref(),
    })
}

fn linear(l: &Linear) -> Result<LinearMetal<'_>, Refused> {
    Ok(LinearMetal {
        weight: matrix(&l.weight)?,
        bias: l.bias.as_ref(),
    })
}

fn time_mix<'a>(t: &'a Time, plan: &'a LayerPlan) -> Result<TimeMetal<'a>, Refused> {
    Ok(match (t, &plan.mix_up) {
        (Time::Rwkv7(t), _) => TimeMetal::Rwkv7(Box::new(time_mix7(t)?)),
        (Time::Rwkv6(t), Some(mix_up)) => TimeMetal::Rwkv6(Box::new(time_mix6(t, mix_up)?)),
        (Time::Rwkv6(_), None) => return Err("a time mix without its `time_mix_w2`"),
    })
}

fn time_mix6<'a>(
    t: &'a rwkv6_base::TimeMix,
    mix_up: &'a Arc<[f32]>,
) -> Result<TimeMix6Metal<'a>, Refused> {
    Ok(TimeMix6Metal {
        lerp_x: &t.lerp_x,
        mix_down: matrix(&t.mix_down)?,
        mix_up,
        lerp: &t.lerp,
        decay: low_rank(&t.decay)?,
        key: linear(&t.key)?,
        value: linear(&t.value)?,
        receptance: linear(&t.receptance)?,
        gate: matrix(&t.gate)?,
        output: matrix(&t.output)?,
        recurrence: match &t.recurrence {
            Recurrence::Wkv6 { first, group_norm } => Metal6::Wkv6 {
                first,
                group_norm: group_norm.each_ref(),
            },
            Recurrence::GatedLinear => Metal6::GatedLinear,
        },
    })
}

fn time_mix7(t: &TimeMix) -> Result<TimeMixMetal<'_>, Refused> {
    Ok(TimeMixMetal {
        lerp: &t.lerp,
        receptance: matrix(&t.receptance)?,
        key: matrix(&t.key)?,
        value: matrix(&t.value)?,
        output: matrix(&t.output)?,
        decay: low_rank(&t.decay)?,
        learning_rate: low_rank(&t.learning_rate)?,
        first_value: t.first_value.as_ref().map(low_rank).transpose()?,
        gate: t.gate.as_ref().map(low_rank).transpose()?,
        k_k: &t.k_k,
        k_a: &t.k_a,
        r_k: &t.r_k,
        group_norm: t.group_norm.as_ref().map(|n| n.each_ref()),
    })
}

fn feed_forward(ffn: &Ffn) -> Result<FfnMetal<'_>, Refused> {
    Ok(match ffn {
        Ffn::ChannelMix {
            lerp,
            key,
            value,
            receptance,
        } => FfnMetal::ChannelMix {
            lerp,
            key: matrix(key)?,
            value: matrix(value)?,
            receptance: match receptance {
                Some((lerp, receptance)) => Some((lerp, matrix(receptance)?)),
                None => None,
            },
        },
        Ffn::Gated { gate, up, down } => FfnMetal::Gated {
            gate: matrix(gate)?,
            up: matrix(up)?,
            down: matrix(down)?,
        },
    })
}

impl RwkvEngine {
    fn plan(&self) -> Result<&DevicePlan, Refused> {
        let built = self.device_plan.get_or_init(|| {
            let plan = DevicePlan {
                tok_norm: self.tok_norm.as_ref().map(NormPlan::new).transpose()?,
                layers: self
                    .layers
                    .iter()
                    .map(LayerPlan::new)
                    .collect::<Result<_, _>>()?,
                output_norm: NormPlan::new(&self.output_norm)?,
            };
            self.describe(&plan)?.check().map_err(unsupported)?;
            Ok(plan)
        });
        built.as_ref().map_err(|e| *e)
    }

    fn describe<'a>(&'a self, plan: &'a DevicePlan) -> Result<RwkvMetal<'a>, Refused> {
        let layers = self.layers.iter().zip(&plan.layers);
        let layers = layers.map(|(l, plan)| {
            Ok(LayerMetal {
                time_norm: plan.time_norm.view(),
                time: time_mix(&l.time, plan)?,
                ffn_norm: plan.ffn_norm.view(),
                ffn: feed_forward(&l.ffn)?,
            })
        });
        Ok(RwkvMetal {
            n_embd: self.hp.n_embd,
            head_size: self.hp.head_size,
            eps: self.hp.eps,
            rescale_every: self.hp.rescale_every,
            tok_norm: plan.tok_norm.as_ref().map(NormPlan::view),
            layers: layers.collect::<Result<_, Refused>>()?,
            output_norm: plan.output_norm.view(),
            output: matrix(&self.output)?,
        })
    }

    /// Why the device cannot run this engine, or `None` when it runs all of it.
    pub fn device_refusal(&self) -> Option<Refused> {
        self.plan().err()
    }

    /// Records the device run in the kernel registry when Metal is what this
    /// process runs on, as a slow path when the file has to run on the host.
    pub(super) fn probe_device_run(&self) {
        if !reg::enabled() || !metal_dense_enabled() {
            return;
        }
        let outcome = match self.device_refusal() {
            None => reg::Outcome::Hit,
            Some(_) => reg::Outcome::slow_path("the host body"),
        };
        let run = reg::Lookup::new(reg::Backend::Metal, "rwkv.device_run", None);
        reg::record_build(run.with_role("rwkv"), outcome);
    }
}

/// A sequence's device state when Metal is selected and serves the engine, or
/// why it could not be allocated. Refused, it runs on the host, which is said
/// on stderr: a front end that was asked for the device has refused before
/// this.
pub(super) fn new_device(engine: &RwkvEngine) -> Result<Option<RwkvDevice>, String> {
    if !metal_dense_enabled() {
        return Ok(None);
    }
    if let Some(why) = engine.device_refusal() {
        eprintln!("frink: RWKV runs on the host, not on Metal: {why}");
        return Ok(None);
    }
    let model = engine.describe(engine.plan()?)?;
    let device = RwkvDevice::new(&model);
    let device = device.map_err(|e| format!("RWKV's state was not allocated on Metal: {e}"))?;
    Ok(Some(device))
}

/// One batch on the device, from its tokens' embedding rows.
pub(super) fn forward(
    engine: &RwkvEngine,
    device: &mut RwkvDevice,
    rows: &[f32],
    want_logits: bool,
) -> Result<Vec<f32>, String> {
    let model = engine.describe(engine.plan()?)?;
    run_batch(device, &model, rows, want_logits).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{load_rwkv_engine_from_path, ServedEngine};

    fn load(file: &str) -> RwkvEngine {
        let path = format!("{}/tests/fixtures/{file}.gguf", env!("CARGO_MANIFEST_DIR"));
        match load_rwkv_engine_from_path(std::path::Path::new(&path)) {
            Ok(ServedEngine::Rwkv(engine)) => *engine,
            _ => panic!("{file} loads"),
        }
    }

    /// What the run has no kernel for is refused by its name before a sequence
    /// starts, in the last layer as in the first, and no file has any of it as
    /// it is.
    #[test]
    fn what_the_run_cannot_take_is_named() {
        type Edit = fn(&mut RwkvEngine);
        fn last(e: &mut RwkvEngine) -> &mut super::super::Layer {
            e.layers.last_mut().expect("a layer")
        }
        fn time7(e: &mut RwkvEngine) -> &mut TimeMix {
            match &mut last(e).time {
                Time::Rwkv7(time) => time,
                Time::Rwkv6(_) => panic!("an RWKV-7 file"),
            }
        }
        fn time6(e: &mut RwkvEngine) -> &mut rwkv6_base::TimeMix {
            match &mut last(e).time {
                Time::Rwkv6(time) => time,
                Time::Rwkv7(_) => panic!("an RWKV-6 file"),
            }
        }
        let every: [(&str, Edit); 4] = [
            ("", |_| ()),
            ("is not 64", |e| e.hp.head_size = 128),
            ("norms' widths", |e| {
                last(e).ffn_norm = NormOp::Rms(vec![1.0; 3].into())
            }),
            ("another kind", |e| last(e).time_norm = NormOp::None),
        ];
        let seven: [(&str, Edit); 2] = [
            ("time mix's shape", |e| time7(e).r_k = vec![1.0; 3].into()),
            ("wrong layer", |e| time7(e).first_value = None),
        ];
        let six: [(&str, Edit); 1] =
            [("time mix's shape", |e| time6(e).lerp = vec![1.0; 3].into())];
        // The gate is in Q8_0 there; an F16 one is held in F32.
        let six_q8: [(&str, Edit); 2] = [
            six[0],
            ("`time_mix_w2` is not in F32", |e| {
                let time = time6(e);
                std::mem::swap(&mut time.mix_up[4], &mut time.gate);
            }),
        ];
        for (file, own) in [
            ("rwkv7_gpu_tiny", &seven[..]),
            ("rwkv7_gpu_q8_tiny", &seven[..]),
            ("arwkv7_gpu_tiny", &seven[..]),
            ("arwkv7_gpu_q8_tiny", &seven[..]),
            ("rwkv6_gpu_tiny", &six[..]),
            ("rwkv6_gpu_q8_tiny", &six_q8[..]),
            ("rwkv6qwen2_gpu_tiny", &six[..]),
            ("rwkv6qwen2_gpu_q8_tiny", &six_q8[..]),
        ] {
            for (why, edit) in every.iter().chain(own) {
                let mut engine = load(file);
                engine.device_plan = Default::default();
                edit(&mut engine);
                match engine.device_refusal() {
                    None => assert_eq!(*why, "", "{file}: not refused"),
                    Some(got) => {
                        assert!(!why.is_empty() && got.contains(why), "{file}: {why}: {got}")
                    }
                }
            }
        }
    }

    /// The head sizes each recurrence is refused over are told apart: one is
    /// ggml-metal's limit and one is Frink's.
    ///
    /// Sabotage: swap the two in `RwkvMetal::check`.
    #[test]
    fn a_head_size_is_refused_over_the_kernel_that_has_it() {
        for (file, whose) in [
            ("rwkv6_gpu_tiny", "ggml-metal's recurrence"),
            ("rwkv6qwen2_gpu_tiny", "Frink's gated linear attention"),
        ] {
            let mut engine = load(file);
            engine.device_plan = Default::default();
            engine.hp.head_size = 128;
            let why = engine.device_refusal().expect("refused");
            assert!(why.contains(whose), "{file}: {why}");
        }
    }
}
