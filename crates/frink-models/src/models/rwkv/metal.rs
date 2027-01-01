//! RWKV-7 on the device run (#1242): the engine's weights described to
//! `frink_metal::rwkv7`.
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
use frink_metal::rwkv7::{
    run_batch, FfnMetal, LayerMetal, LowRankMetal, NormMetal, Rwkv7Device, Rwkv7Metal, TimeMixMetal,
};

use super::super::rwkv7_base::{LowRank, TimeMix};
use super::{Ffn, RwkvEngine, Time};
use crate::device_plan::{launch, unsupported, Refused};
use crate::norm::NormOp;

/// What the device run reads beside the engine's own tensors: the norms'
/// vectors, each shared with the buffer made of it.
pub(super) struct DevicePlan {
    tok_norm: Option<NormPlan>,
    /// A layer's before its time mix and before its feed-forward.
    layers: Vec<[NormPlan; 2]>,
    output_norm: NormPlan,
}

struct NormPlan {
    weight: Arc<[f32]>,
    bias: Option<Arc<[f32]>>,
}

impl NormPlan {
    fn new(norm: &NormOp) -> Result<Self, Refused> {
        match norm {
            NormOp::Rms(weight) => Ok(Self {
                weight: weight.clone(),
                bias: None,
            }),
            NormOp::LayerNormBias { weight, bias } => Ok(Self {
                weight: weight[..].into(),
                bias: Some(bias[..].into()),
            }),
            _ => Err("a norm of another kind"),
        }
    }

    fn view(&self) -> NormMetal<'_> {
        NormMetal {
            weight: &self.weight,
            bias: self.bias.as_ref(),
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

const NO_RWKV6: Refused = "RWKV-6's time mix has no Metal kernel (#1242)";

fn time_mix(t: &Time) -> Result<TimeMixMetal<'_>, Refused> {
    let t: &TimeMix = match t {
        Time::Rwkv7(t) => t,
        Time::Rwkv6(_) => return Err(NO_RWKV6),
    };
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
            receptance: Some(_),
            ..
        } => return Err(NO_RWKV6),
        Ffn::ChannelMix {
            lerp,
            key,
            value,
            receptance: None,
        } => FfnMetal::ChannelMix {
            lerp,
            key: matrix(key)?,
            value: matrix(value)?,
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
            let pair = |l: &super::Layer| -> Result<_, Refused> {
                Ok([NormPlan::new(&l.time_norm)?, NormPlan::new(&l.ffn_norm)?])
            };
            let plan = DevicePlan {
                tok_norm: self.tok_norm.as_ref().map(NormPlan::new).transpose()?,
                layers: self.layers.iter().map(pair).collect::<Result<_, _>>()?,
                output_norm: NormPlan::new(&self.output_norm)?,
            };
            self.describe(&plan)?.check().map_err(unsupported)?;
            Ok(plan)
        });
        built.as_ref().map_err(|e| *e)
    }

    fn describe<'a>(&'a self, plan: &'a DevicePlan) -> Result<Rwkv7Metal<'a>, Refused> {
        let layers = self.layers.iter().zip(&plan.layers);
        let layers = layers.map(|(l, [time_norm, ffn_norm])| {
            Ok(LayerMetal {
                time_norm: time_norm.view(),
                time: time_mix(&l.time)?,
                ffn_norm: ffn_norm.view(),
                ffn: feed_forward(&l.ffn)?,
            })
        });
        Ok(Rwkv7Metal {
            n_embd: self.hp.n_embd,
            head_size: self.hp.head_size,
            eps: self.hp.eps,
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
        let run = reg::Lookup::new(reg::Backend::Metal, "rwkv7.device_run", None);
        reg::record_build(run.with_role("rwkv7"), outcome);
    }
}

/// A sequence's device state when Metal is selected and serves the engine, or
/// why it could not be allocated. Refused, it runs on the host, which is said
/// on stderr: a front end that was asked for the device has refused before
/// this.
pub(super) fn new_device(engine: &RwkvEngine) -> Result<Option<Rwkv7Device>, String> {
    if !metal_dense_enabled() {
        return Ok(None);
    }
    if let Some(why) = engine.device_refusal() {
        eprintln!("frink: RWKV runs on the host, not on Metal: {why}");
        return Ok(None);
    }
    let model = engine.describe(engine.plan()?)?;
    let device = Rwkv7Device::new(&model);
    let device = device.map_err(|e| format!("RWKV's state was not allocated on Metal: {e}"))?;
    Ok(Some(device))
}

/// One batch on the device, from its tokens' embedding rows.
pub(super) fn forward(
    engine: &RwkvEngine,
    device: &mut Rwkv7Device,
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
        fn time(e: &mut RwkvEngine) -> &mut TimeMix {
            match &mut last(e).time {
                Time::Rwkv7(time) => time,
                Time::Rwkv6(_) => panic!("an RWKV-7 file"),
            }
        }
        let edits: [(&str, Edit); 6] = [
            ("", |_| ()),
            ("is not 64", |e| e.hp.head_size = 128),
            ("norms' widths", |e| {
                last(e).ffn_norm = NormOp::Rms(vec![1.0; 3].into())
            }),
            ("another kind", |e| last(e).time_norm = NormOp::None),
            ("time mix's shape", |e| time(e).r_k = vec![1.0; 3].into()),
            ("wrong layer", |e| time(e).first_value = None),
        ];
        for file in [
            "rwkv7_gpu_tiny",
            "rwkv7_gpu_q8_tiny",
            "arwkv7_gpu_tiny",
            "arwkv7_gpu_q8_tiny",
        ] {
            for (why, edit) in edits {
                let mut engine = load(file);
                engine.device_plan = Default::default();
                edit(&mut engine);
                match engine.device_refusal() {
                    None => assert_eq!(why, "", "{file}: not refused"),
                    Some(got) => {
                        assert!(!why.is_empty() && got.contains(why), "{file}: {why}: {got}")
                    }
                }
            }
        }
    }

    /// Sabotage: describe a channel mix without its receptance.
    #[test]
    fn rwkv_6_is_refused_by_name() {
        for file in ["rwkv6_tiny", "rwkv6qwen2_tiny"] {
            assert_eq!(load(file).device_refusal(), Some(NO_RWKV6), "{file}");
        }
        let mix = &load("rwkv6_tiny").layers[0].ffn;
        assert_eq!(feed_forward(mix).err(), Some(NO_RWKV6));
    }
}
