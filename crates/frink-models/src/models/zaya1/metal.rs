//! ZAYA1 on the device run (#1212): the engine's weights described to
//! `frink_metal::zaya1`.
//!
//! A sequence whose state is on the device ([`new_device`]) runs every
//! batch as one command buffer with one wait. The host dequantizes the
//! tokens' embedding rows, scales them, and nothing else.
//!
//! What the run cannot take is known before a sequence starts
//! ([`Zaya1Engine::device_refusal`]): a front end refuses `-ngl` with it,
//! and a run that asked for no device goes to the host and says why. There
//! is no third way: a batch that cannot be encoded or that the GPU fails
//! ends its sequence with that error ([`crate::Engine::failure`]) rather
//! than continue somewhere else. The engine goes on serving others.

use frink_core::kernel_registry as reg;
use frink_core::kv_store::KvDtype;
use frink_core::weight_matrix::metal_dense_enabled;
use frink_metal::attn::{AttnExtras, LayerRope, MetalRope, MetalRopeLayout};
use frink_metal::gdn_prefill_attn::PrefillAttnBlock;
use frink_metal::routed_log::RoutedLog;
use frink_metal::zaya1::{
    run_batch, AffineMetal, CcaMetal, JoinMetal, LayerMetal, RouterMetal, Zaya1Device, Zaya1Metal,
};

use super::cca::Cca;
use super::router::{Affine, RoutedMoe};
use super::{ResidualScale, Zaya1Engine};
use crate::device_plan::{launch, unsupported, Refused, RoutedPlan};

/// What each layer's experts need beside the engine's own tensors.
pub(crate) struct DevicePlan {
    experts: Vec<RoutedPlan>,
}

fn join(r: &ResidualScale) -> JoinMetal<'_> {
    JoinMetal {
        s_hs: &r.hs,
        s_x: &r.res,
        bias: &r.bias,
    }
}

fn affine(a: &Affine) -> Result<AffineMetal<'_>, Refused> {
    Ok(AffineMetal {
        w: launch(&a.w, "the router's weights have no Metal kernel")?,
        b: &a.b,
    })
}

fn router<'a>(m: &'a RoutedMoe, plan: &'a RoutedPlan) -> Result<RouterMetal<'a>, Refused> {
    Ok(RouterMetal {
        down: affine(&m.down)?,
        eda: m.eda.as_ref(),
        norm: &m.norm,
        fc1: affine(&m.fc1)?,
        fc2: affine(&m.fc2)?,
        // In its own kind, not widened: upstream multiplies it as it is.
        out: launch(
            &m.routed.router,
            "ffn_router_out's weights have no Metal kernel",
        )?,
        selection_bias: plan
            .selection_bias
            .as_ref()
            .ok_or("a router without its selection bias")?,
    })
}

impl Zaya1Engine {
    fn plan(&self) -> Result<&DevicePlan, Refused> {
        let built = self.device_plan.get_or_init(|| {
            let layers = self.weights.layers.iter();
            let experts = layers.map(|l| RoutedPlan::new(&l.moe.routed));
            let plan = DevicePlan {
                experts: experts.collect::<Result<_, _>>()?,
            };
            self.describe(&plan, None)?.check().map_err(unsupported)?;
            Ok(plan)
        });
        built.as_ref().map_err(|e| *e)
    }

    fn attention<'a>(&'a self, a: &'a Cca) -> Result<CcaMetal<'a>, Refused> {
        let hp = &self.hp;
        let what = "the attention's weights have no Metal kernel";
        Ok(CcaMetal {
            attn: PrefillAttnBlock {
                eps: hp.rms_eps,
                fold_x: None,
                q: launch(&a.wq, what)?,
                k: launch(&a.wk, what)?,
                v: launch(&a.wv, what)?,
                n_heads: hp.n_head,
                q_gate: false,
                value_anchor: None,
                window: None,
                extras: AttnExtras::default(),
                rope: MetalRope {
                    layout: MetalRopeLayout::Neox,
                    rot_dim: Some(hp.n_rot),
                    attn_factor: 1.0,
                    yarn: None,
                },
                layer_rope: Some(LayerRope {
                    theta: hp.rope_theta,
                    freq_factors: None,
                    attn_factor: None,
                }),
                o_proj: launch(&a.wo, what)?,
                fold_branch: None,
            },
            head_dim: hp.head_dim,
            depthwise: &a.depthwise,
            depthwise_b: &a.depthwise_b,
            grouped: &a.grouped,
            grouped_b: &a.grouped_b,
            temperature: &a.temperature,
        })
    }

    /// With `chosen`, a watched layer's routing goes there, under the
    /// layer's index.
    fn describe<'a>(
        &'a self,
        plan: &'a DevicePlan,
        chosen: Option<&'a RoutedLog>,
    ) -> Result<Zaya1Metal<'a>, Refused> {
        let (hp, w) = (&self.hp, &self.weights);
        let layers = w.layers.iter().zip(&plan.experts).enumerate();
        let layers = layers.map(|(il, (l, plan))| {
            Ok(LayerMetal {
                attn_norm: &l.attn_norm,
                cca: self.attention(&l.attn)?,
                attn_join: join(&l.attn_residual),
                ffn_norm: &l.ffn_norm,
                router: router(&l.moe, plan)?,
                experts: plan.planes(&l.moe.routed)?,
                ffn_join: join(&l.ffn_residual),
                report: chosen
                    .filter(|_| l.moe.routed.activation_counts.is_watched())
                    .map(|log| log.slot(il)),
            })
        });
        Ok(Zaya1Metal {
            n_embd: hp.n_embd,
            rms_eps: hp.rms_eps,
            layers: layers.collect::<Result<_, Refused>>()?,
            output_norm: &w.output_norm,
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
        let run = reg::Lookup::new(reg::Backend::Metal, "zaya1.device_run", None);
        reg::record_build(run.with_role("zaya1"), outcome);
    }
}

/// A sequence's device state when Metal is selected and serves the
/// engine, or why it could not be allocated. Refused, it runs on the host,
/// which is said on stderr: a front end that was asked for the device has
/// refused before this.
pub(super) fn new_device(engine: &Zaya1Engine) -> Result<Option<Zaya1Device>, String> {
    if !metal_dense_enabled() {
        return Ok(None);
    }
    if let Some(why) = engine.device_refusal() {
        eprintln!("frink: ZAYA1 runs on the host, not on Metal: {why}");
        return Ok(None);
    }
    let model = engine.describe(engine.plan()?, None)?;
    let device = Zaya1Device::new(&model);
    let device = device.map_err(|e| format!("ZAYA1's state was not allocated on Metal: {e}"))?;
    Ok(Some(device))
}

/// One batch on the device, from its tokens' scaled embedding rows.
pub(super) fn forward(
    engine: &Zaya1Engine,
    device: &mut Zaya1Device,
    rows: &[f32],
    want_logits: bool,
) -> Result<Vec<f32>, String> {
    let chosen = RoutedLog::new();
    let model = engine.describe(engine.plan()?, Some(&chosen))?;
    let logits = run_batch(device, &model, rows, want_logits).map_err(|e| e.to_string())?;
    for (il, experts) in chosen.read() {
        // A token that skips its expert is there as the number after the
        // last, which no count is kept for.
        let counts = &engine.weights.layers[il].moe.routed.activation_counts;
        counts.observe(experts);
    }
    Ok(logits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{load_zaya1_engine_from_path, ServedEngine};

    /// What the run has no kernel for is refused by its name before a
    /// sequence starts, in the last layer as in the first, and neither file
    /// has any of it as it is.
    #[test]
    fn what_the_run_cannot_take_is_named() {
        type Edit = fn(&mut Zaya1Engine);
        fn last(e: &mut Zaya1Engine) -> &mut super::super::Zaya1Layer {
            e.weights.layers.last_mut().expect("a layer")
        }
        let edits: [(&str, Edit); 7] = [
            ("", |_| ()),
            ("not f16", |e| e.kv_dtype = KvDtype::Q8_0),
            ("selection bias", |e| {
                last(e).moe.routed.exp_probs_bias = None;
            }),
            ("one plane", |e| {
                let routed = &mut last(e).moe.routed;
                let crate::decoder::ExpertBacking::Resident(x) = &mut routed.experts else {
                    panic!("resident experts");
                };
                x.swap(0, 1);
                x.swap(1, 2);
            }),
            ("attention's shape", |e| {
                last(e).attn.temperature = vec![1.0; 3].into()
            }),
            // A router is as wide as its norm.
            ("several shapes", |e| last(e).moe.norm = vec![1.0; 3].into()),
            ("router's shape", |e| {
                last(e).moe.fc1.b = vec![1.0; 3].into()
            }),
        ];
        for file in ["zaya1_gpu_tiny", "zaya1_gpu_q8_tiny"] {
            for (why, edit) in edits {
                // F32 experts are copied into a plane in any order.
                if why == "one plane" && file == "zaya1_gpu_tiny" {
                    continue;
                }
                let path = format!("{}/tests/fixtures/{file}.gguf", env!("CARGO_MANIFEST_DIR"));
                let loaded = load_zaya1_engine_from_path(std::path::Path::new(&path), None);
                let Ok(ServedEngine::Zaya1(mut engine)) = loaded else {
                    panic!("the fixture loads");
                };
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
}
