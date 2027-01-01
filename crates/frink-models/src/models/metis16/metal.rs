//! Metis 1.6 on the device run (#1212): the engine's weights described to
//! `frink_metal::metis16`.
//!
//! A sequence whose state is on the device ([`new_device`]) runs every
//! batch as one command buffer with one wait. The host dequantizes the
//! tokens' embedding rows, and nothing else.
//!
//! What the run cannot take is known before a sequence starts
//! ([`Metis16Engine::device_refusal`]): a front end refuses `-ngl` with it,
//! and a run that asked for no device goes to the host and says why. There
//! is no third way: a batch that cannot be encoded or that the GPU fails
//! ends its sequence with that error ([`crate::Engine::failure`]) rather
//! than continue somewhere else. The engine goes on serving others.

use std::sync::Arc;

use frink_core::kernel_registry as reg;
use frink_core::kv_store::KvDtype;
use frink_core::weight_matrix::metal_dense_enabled;
use frink_metal::attn::{AttnExtras, MetalRope, MetalRopeLayout};
use frink_metal::gdn_prefill_attn::PrefillAttnBlock;
use frink_metal::gpu::MulMmSgLaunch;
use frink_metal::metis16::{
    run_batch, AffineMetal, AttentionMetal, ContinuationMetal, FeatureMoeMetal, JoinedMetal,
    LayerMetal, MemoryMetal, Metis16Device, Metis16Metal, MixerMetal, SiteMetal,
};
use frink_metal::routed_log::RoutedLog;
use frink_metal::ssm_decode::Mamba2Weights;

use super::memory::{Affine, Joined};
use super::mixer::{Attention, Mixer};
use super::moe::FeatureMoe;
use super::{Metis16Engine, Metis16Layer};
use crate::device_plan::{launch, unsupported, Refused, RoutedPlan};
use crate::learned_streams::Site;
use crate::mamba2::Mamba2;

/// What the run reads beside the engine's own tensors.
pub(crate) struct DevicePlan {
    layers: Vec<LayerPlan>,
    /// `1 / n_stream` for each stream.
    even: Arc<[f32]>,
}

struct LayerPlan {
    experts: RoutedPlan,
    /// A table a pass, as [`table`] has them.
    mixer: Vec<Arc<[f32]>>,
    ffn: Vec<Arc<[f32]>>,
}

/// A site's constants as the kernels read them, `[read | write | mix]`, the
/// mix turned over: source by source.
fn table(site: &Site) -> Arc<[f32]> {
    let mix = site.mix.rows();
    let n = site.write.rows().len();
    let turned = (0..n * n).map(|i| mix[(i % n) * n + i / n]);
    let ahead = site.read.weights.rows().iter().chain(site.write.rows());
    ahead.copied().chain(turned).collect()
}

impl LayerPlan {
    fn new(l: &Metis16Layer) -> Result<Self, Refused> {
        let tables = |sites: &[Site]| sites.iter().map(table).collect();
        Ok(Self {
            experts: RoutedPlan::new(&l.moe.routed)?,
            mixer: tables(&l.mixer_sites),
            ffn: tables(&l.ffn_sites),
        })
    }
}

fn site<'a>(sites: &'a [Site], tables: &'a [Arc<[f32]>]) -> Result<SiteMetal<'a>, Refused> {
    let first = sites.first().ok_or("a model without passes")?;
    Ok(SiteMetal {
        // One norm serves every pass.
        norm: &first.read.norm,
        tables,
    })
}

fn affine<'a>(a: &'a Affine, what: Refused) -> Result<AffineMetal<'a>, Refused> {
    Ok(AffineMetal {
        w: launch(&a.w, what)?,
        b: &a.b,
    })
}

fn joined<'a>(j: &'a Joined, what: Refused) -> Result<JoinedMetal<'a>, Refused> {
    let [state, found, diff, last] = &j.parts;
    Ok(JoinedMetal {
        parts: [
            launch(state, what)?,
            launch(found, what)?,
            launch(diff, what)?,
            launch(last, what)?,
        ],
        b: &j.b,
    })
}

/// Rows `from..from + rows` of `m`.
fn rows_of<'a>(m: &MulMmSgLaunch<'a>, from: usize, rows: usize) -> MulMmSgLaunch<'a> {
    MulMmSgLaunch {
        weights: &m.weights[from * m.row_bytes..(from + rows) * m.row_bytes],
        rows,
        ..*m
    }
}

fn mamba2(m: &Mamba2, norm_eps: f32) -> Result<MixerMetal<'_>, Refused> {
    let what = "the Mamba-2 layer's weights have no Metal kernel";
    Ok(MixerMetal::Mamba2(Box::new(Mamba2Weights {
        in_proj: launch(&m.in_proj, what)?,
        conv1d: &m.conv1d,
        conv_bias: &m.conv1d_bias,
        d_conv: m.h.d_conv,
        dt_bias: &m.dt_bias,
        a: &m.a,
        d: &m.d,
        norm: m.norm.as_ref(),
        norm_eps,
        out_proj: launch(&m.out_proj, what)?,
        d_inner: m.h.d_inner,
        d_state: m.h.d_state,
        n_head: m.h.n_head,
        n_group: m.h.n_group,
    })))
}

fn moe<'a>(
    m: &'a FeatureMoe,
    plan: &'a RoutedPlan,
    chosen: Option<(&'a RoutedLog, usize)>,
) -> Result<FeatureMoeMetal<'a>, Refused> {
    let latent = "the latent projections have no Metal kernel";
    let shared = "the shared expert's weights have no Metal kernel";
    let [gate, up, down] = &m.shared;
    Ok(FeatureMoeMetal {
        down: launch(&m.latent.down, latent)?,
        router: AffineMetal {
            // In its own kind, not widened: upstream multiplies it as it is.
            w: launch(
                &m.routed.router,
                "ffn_gate_inp's weights have no Metal kernel",
            )?,
            b: &m.router_b,
        },
        selection_bias: plan
            .selection_bias
            .as_ref()
            .ok_or("a router without its selection bias")?,
        used: m.used,
        experts: plan.planes(&m.routed)?,
        identity: &m.identity,
        shared: [
            launch(gate, shared)?,
            launch(up, shared)?,
            launch(down, shared)?,
        ],
        up: launch(&m.latent.up, latent)?,
        report: chosen
            .filter(|_| m.routed.activation_counts.is_watched())
            .map(|(log, il)| log.slot(il)),
    })
}

impl Metis16Engine {
    fn plan(&self) -> Result<&DevicePlan, Refused> {
        let built = self.device_plan.get_or_init(|| {
            let layers = self.weights.layers.iter().map(LayerPlan::new);
            let n = self.hp.n_stream;
            let plan = DevicePlan {
                layers: layers.collect::<Result<_, _>>()?,
                even: vec![1.0 / n as f32; n].into(),
            };
            self.describe(&plan, None)?.check().map_err(unsupported)?;
            Ok(plan)
        });
        built.as_ref().map_err(|e| *e)
    }

    fn attention<'a>(&'a self, a: &'a Attention) -> Result<MixerMetal<'a>, Refused> {
        let what = "the attention's weights have no Metal kernel";
        let (hd, n_head, n_kv) = (a.heads.head_dim, a.heads.n_head, a.heads.n_kv);
        let qkv = launch(&a.qkv, what)?;
        let (q, k) = (hd * n_head, hd * n_kv);
        Ok(MixerMetal::Attention(Box::new(AttentionMetal {
            attn: PrefillAttnBlock {
                eps: self.hp.rms_eps,
                fold_x: None,
                q: rows_of(&qkv, 0, q),
                k: rows_of(&qkv, q, k),
                v: rows_of(&qkv, q + k, k),
                n_heads: n_head,
                q_gate: false,
                value_anchor: None,
                window: None,
                extras: AttnExtras::default(),
                // Of no effect: the architecture has no positions.
                rope: MetalRope {
                    layout: MetalRopeLayout::Neox,
                    rot_dim: None,
                    attn_factor: 1.0,
                    yarn: None,
                },
                layer_rope: None,
                o_proj: launch(&a.out, what)?,
                fold_branch: None,
            },
            n_kv,
            head_dim: hd,
            lora_down: launch(&a.lora_down, what)?,
            lora_up: launch(&a.lora_up, what)?,
            gates: &a.gates,
            qkv,
        })))
    }

    /// With `chosen`, a watched layer's routing goes there, under the stored
    /// layer's index, once a pass.
    fn describe<'a>(
        &'a self,
        plan: &'a DevicePlan,
        chosen: Option<&'a RoutedLog>,
    ) -> Result<Metis16Metal<'a>, Refused> {
        let (hp, w) = (&self.hp, &self.weights);
        let layers = w.layers.iter().zip(&plan.layers).enumerate();
        let layers = layers.map(|(il, (l, plan))| {
            Ok(LayerMetal {
                mixer: match &l.mixer {
                    Mixer::Attention(a) => self.attention(a)?,
                    Mixer::Mamba2(m, eps) => mamba2(m, *eps)?,
                },
                mixer_site: site(&l.mixer_sites, &plan.mixer)?,
                moe: moe(&l.moe, &plan.experts, chosen.map(|log| (log, il)))?,
                ffn_site: site(&l.ffn_sites, &plan.ffn)?,
            })
        });
        let (m, c) = (&w.memory, &w.continuation);
        let what = "the depth memory's weights have no Metal kernel";
        let head = "the continuation's weights have no Metal kernel";
        Ok(Metis16Metal {
            n_embd: hp.n_embd,
            rms_eps: hp.rms_eps,
            passes: hp.n_pass,
            starts: &w.stream_embd,
            even: &plan.even,
            layers: layers.collect::<Result<_, Refused>>()?,
            memory: MemoryMetal {
                state_write: launch(&m.state_write, what)?,
                meta_write: launch(&m.meta_write, what)?,
                entry_bias: &m.entry_bias,
                query: affine(&m.query, what)?,
                key: affine(&m.key, what)?,
                value: affine(&m.value, what)?,
                out: affine(&m.out, what)?,
                gate: &m.gate,
                gate_b: &m.gate_b,
                route: joined(&m.route, what)?,
            },
            continuation: ContinuationMetal {
                hidden: joined(&c.hidden, head)?,
                output: affine(&c.output, head)?,
                limit: hp.cont_limit,
            },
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
        let run = reg::Lookup::new(reg::Backend::Metal, "metis16.device_run", None);
        reg::record_build(run.with_role("metis16"), outcome);
    }
}

/// A sequence's device state when Metal is selected and serves the
/// engine, or why it could not be allocated. Refused, it runs on the host,
/// which is said on stderr: a front end that was asked for the device has
/// refused before this.
pub(super) fn new_device(engine: &Metis16Engine) -> Result<Option<Metis16Device>, String> {
    if !metal_dense_enabled() {
        return Ok(None);
    }
    if let Some(why) = engine.device_refusal() {
        eprintln!("frink: Metis 1.6 runs on the host, not on Metal: {why}");
        return Ok(None);
    }
    let model = engine.describe(engine.plan()?, None)?;
    let device = Metis16Device::new(&model);
    let device =
        device.map_err(|e| format!("Metis 1.6's state was not allocated on Metal: {e}"))?;
    Ok(Some(device))
}

/// One batch on the device, from its tokens' embedding rows.
pub(super) fn forward(
    engine: &Metis16Engine,
    device: &mut Metis16Device,
    rows: &[f32],
    want_logits: bool,
) -> Result<Vec<f32>, String> {
    let chosen = RoutedLog::new();
    let model = engine.describe(engine.plan()?, Some(&chosen))?;
    let logits = run_batch(device, &model, rows, want_logits).map_err(|e| e.to_string())?;
    for (il, experts) in chosen.read() {
        let counts = &engine.weights.layers[il].moe.routed.activation_counts;
        counts.observe(experts);
    }
    Ok(logits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{load_metis16_engine_from_path, ServedEngine};

    fn load(file: &str) -> Metis16Engine {
        let path = format!("{}/tests/fixtures/{file}.gguf", env!("CARGO_MANIFEST_DIR"));
        let loaded = load_metis16_engine_from_path(std::path::Path::new(&path), None);
        let Ok(ServedEngine::Metis16(mut engine)) = loaded else {
            panic!("the fixture loads");
        };
        engine.device_plan = Default::default();
        *engine
    }

    /// What the run has no kernel for is refused by its name before a
    /// sequence starts, in the last layer as in the first, and neither file
    /// has any of it as it is.
    #[test]
    fn what_the_run_cannot_take_is_named() {
        type Edit = fn(&mut Metis16Engine);
        fn last(e: &mut Metis16Engine) -> &mut Metis16Layer {
            e.weights.layers.last_mut().expect("a layer")
        }
        /// Nine streams of the same width.
        fn nine(e: &mut Metis16Engine) {
            use crate::learned_streams::{Stored, Weights};
            e.hp.n_stream = 9;
            e.weights.stream_embd = vec![0.0; 9 * e.hp.n_embd].into();
            let of = |rows: usize| Weights::new(vec![0.1; rows * 9], 9, Stored::F32);
            for l in &mut e.weights.layers {
                for s in l.mixer_sites.iter_mut().chain(&mut l.ffn_sites) {
                    (s.read.weights, s.write, s.mix) = (of(1), of(1), of(9));
                }
            }
        }
        let edits: [(&str, Edit); 9] = [
            ("", |_| ()),
            ("not f16", |e| e.kv_dtype = KvDtype::Q8_0),
            ("8 residual streams", nine),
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
                let mut layers = e.weights.layers.iter_mut();
                let gates = layers.find_map(|l| match &mut l.mixer {
                    Mixer::Attention(a) => Some(&mut a.gates),
                    Mixer::Mamba2(..) => None,
                });
                gates.expect("an attention layer").pop();
            }),
            ("Mamba-2 layer's shape", |e| {
                let Mixer::Mamba2(m, _) = &mut last(e).mixer else {
                    panic!("the last layer is Mamba-2's");
                };
                m.d = vec![1.0; 3].into();
            }),
            ("the experts' shape", |e| {
                last(e).moe.router_b = vec![1.0; 3].into()
            }),
            ("depth memory's shape", |e| {
                e.weights.memory.gate_b = vec![1.0; 2].into()
            }),
        ];
        for file in ["metis16_gpu_tiny", "metis16_gpu_q8_tiny"] {
            for (why, edit) in edits {
                // F32 experts are copied into a plane in any order.
                if why == "one plane" && file == "metis16_gpu_tiny" {
                    continue;
                }
                let mut engine = load(file);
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

    /// The kernels weigh stream `src` in stream `dst` by what the file has at
    /// `[dst][src]`.
    #[test]
    fn a_sites_table_is_read_by_destination_and_written_by_source() {
        let engine = load("metis16_gpu_tiny");
        let site = &engine.weights.layers[0].mixer_sites[1];
        let n = engine.hp.n_stream;
        let got = table(site);
        assert_eq!(got.len(), n * (2 + n));
        assert_eq!(&got[..n], site.read.weights.rows());
        assert_eq!(&got[n..2 * n], site.write.rows());
        let mix = site.mix.rows();
        for (dst, src) in (0..n).flat_map(|d| (0..n).map(move |s| (d, s))) {
            assert_eq!(got[2 * n + dst + n * src], mix[dst * n + src]);
        }
        assert_ne!(mix[1], mix[n]);
    }
}
