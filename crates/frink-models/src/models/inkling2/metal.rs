//! Inkling 2 on the device run (#746): the engine's weights described to
//! `frink_metal::inkling`, and the walk's executor that encodes each
//! layer there.
//!
//! A request whose state is on the device ([`new_device`]) runs every
//! batch, a decode token or up to `graph::N_UBATCH` of a prompt, as one
//! command buffer with one wait: its K/V and conv state stay resident,
//! nothing is uploaded but the token ids and a few constants. The walk is
//! `super::walk`'s, the same as the host's.
//!
//! When the device run cannot take the file (a head width the FA-vec
//! bias kernel does not cover, an f32 `--ctk`, experts not in one
//! contiguous mapped plane), the request runs on the host body and the
//! registry names why (`attend::probe_kernels`). When a batch cannot be
//! ENCODED (a pipeline that fails to build, an allocation), nothing was
//! committed, so the request's state is copied back to the host slots
//! and that batch and the rest run there ([`forward`]). A batch the device
//! did not finish leaves a state nobody can read: the request ends with
//! `Engine::failure`.

use frink_core::kernel_registry as reg;
use frink_core::kv_store::KvDtype;
use frink_core::weight_matrix::WeightMatrix;
use frink_metal::embd::EmbdKind;
use frink_metal::gpu::MulMmSgLaunch;
use frink_metal::inkling::{
    InklingDevice, InklingExperts, InklingFailed, InklingHeadMetal, InklingInputs,
    InklingLayerMetal, InklingLoopMetal, InklingRun, InklingSpec, Row, RowPool, SlotShape,
};
use frink_metal::routed_log::RoutedLog;

use super::graph::log_scale;
use super::walk::{run_batch, BatchExec};
use super::{AttnInputs, Inkling2Engine, Inkling2State, KvRowsVec};
use crate::loader::{contiguous_plane, ExpertPlane};

/// Each physical layer's experts as two planes: the merged gate/up and
/// the down.
pub(crate) struct DevicePlan {
    experts: Vec<(ExpertPlane, ExpertPlane)>,
}

/// The eps of the weightless norms (`graph::MIX_EPS`).
const MIX_EPS: f32 = 1e-6;

fn launch<'a>(m: &'a WeightMatrix, what: &'static str) -> Result<MulMmSgLaunch<'a>, &'static str> {
    crate::metal_launch::gemm(m).ok_or(what)
}

fn plane_kind(p: &ExpertPlane, what: &'static str) -> Result<&'static str, &'static str> {
    p.kind.metal_kind_name().ok_or(what)
}

impl Inkling2Engine {
    fn plan(&self) -> Result<&DevicePlan, &'static str> {
        self.device_plan
            .get_or_init(|| {
                let experts = self
                    .weights
                    .layers
                    .iter()
                    .map(|l| {
                        let gu = contiguous_plane(l.gate_up.iter())
                            .ok_or("ffn_gate_up_exps is not one mapped quantized plane")?;
                        let down = contiguous_plane(l.down.iter())
                            .ok_or("ffn_down_exps is not one mapped quantized plane")?;
                        Ok((gu, down))
                    })
                    .collect::<Result<Vec<_>, &'static str>>()?;
                Ok(DevicePlan { experts })
            })
            .as_ref()
            .map_err(|e| *e)
    }

    /// The activations the walk keeps at once: the walk itself, over places
    /// of a pool and nothing else.
    fn activations(&self) -> usize {
        struct Places<'a>(&'a Inkling2Engine, RowPool);
        impl BatchExec for Places<'_> {
            type Act = Row;
            type Out = usize;
            fn embed(&mut self, _: &[usize]) -> Row {
                self.1.take()
            }
            fn layer(
                &mut self,
                _: usize,
                ip: usize,
                cur: Row,
                blocks: &mut Vec<Row>,
                _: Option<usize>,
            ) -> Row {
                if self.0.block_start(ip) {
                    blocks.push(cur.clone());
                }
                let [_ffn_inp, out] = self.1.take_layer();
                out
            }
            fn messages(&mut self, _: &[Row], _: &Row, _: usize) {}
            fn output(self, _: Row, _: &[Row]) -> usize {
                self.1.peak()
            }
        }
        run_batch(self, Places(self, RowPool::default()), &[0])
    }

    /// Whether physical layer `ip` starts a residual block.
    fn block_start(&self, ip: usize) -> bool {
        ip.is_multiple_of(self.hp.attn_res_block)
    }

    fn device_spec(&self) -> InklingSpec {
        let hp = &self.hp;
        let slots = (0..self.n_slots())
            .map(|il| {
                let p = self.layer_phys(il);
                SlotShape {
                    n_head: hp.n_head[p],
                    n_head_kv: hp.n_head_kv[p],
                    head_dim: hp.head_dim(p),
                    extent: hp.extent(p),
                    window: hp.is_swa[p].then_some(hp.n_swa),
                }
            })
            .collect();
        let max_dyn = self
            .weights
            .layers
            .iter()
            .map(|l| match &l.inputs {
                AttnInputs::Full { k_conv_proj, .. } => k_conv_proj.rows(),
                AttnInputs::Sliding { .. } => 0,
            })
            .max()
            .unwrap_or(0);
        InklingSpec {
            n_embd: hp.n_embd,
            n_conv: hp.n_conv,
            n_rel: hp.n_rel,
            slots,
            activations: self.activations(),
            n_expert: hp.n_expert,
            max_top_k: hp.n_expert_used.iter().copied().max().unwrap_or(0),
            max_ff: hp.n_ff_exp.iter().copied().max().unwrap_or(0),
            max_dyn,
            gate_rank: self.core.as_ref().map_or(0, |c| c.gate_rank),
            n_vocab_padded: hp.n_vocab_padded,
            n_vocab: hp.n_vocab,
            rms_eps: hp.rms_eps,
            mix_eps: MIX_EPS,
            qk_clip: hp.qk_clip,
            rel_clip: hp.rel_clip,
            situ_beta: hp.situ_beta,
            situ_linear_beta: hp.situ_linear_beta,
            expert_weights_scale: hp.expert_weights_scale,
            final_softcap: hp.final_softcap,
        }
    }

    fn layer_metal<'a>(
        &'a self,
        ip: usize,
        plan: &'a DevicePlan,
    ) -> Result<InklingLayerMetal<'a>, &'static str> {
        let hp = &self.hp;
        let l = &self.weights.layers[ip];
        let inputs = match &l.inputs {
            AttnInputs::Sliding { attn_norm } => InklingInputs::Sliding { attn_norm },
            AttnInputs::Full {
                q_norm,
                k_norm,
                v_norm,
                k_conv_proj,
                v_conv_proj,
            } => InklingInputs::Full {
                q_norm,
                k_norm,
                v_norm,
                k_conv_proj: launch(k_conv_proj, "attn_k_conv_proj storage")?,
                v_conv_proj: launch(v_conv_proj, "attn_v_conv_proj storage")?,
            },
        };
        let (gu, down) = &plan.experts[ip];
        let router = match &l.gate_inp {
            WeightMatrix::F32(_) => launch(&l.gate_inp, "ffn_gate_inp storage")?,
            _ => return Err("ffn_gate_inp is not F32"),
        };
        Ok(InklingLayerMetal {
            is_swa: hp.is_swa[ip],
            block_start: self.block_start(ip),
            inputs,
            wq: launch(&l.wq, "attn_q storage")?,
            wk: launch(&l.wk, "attn_k storage")?,
            wv: launch(&l.wv, "attn_v storage")?,
            wo: launch(&l.wo, "attn_output storage")?,
            w_gate: launch(&l.w_gate, "attn_gate storage")?,
            sink_proj: launch(&l.sink_proj, "attn_sink_proj storage")?,
            rel: launch(&l.rel, "attn_rel storage")?,
            q_clip: &l.q_clip,
            rel_clip: &l.rel_clip,
            rel_bias_rows: &l.rel_bias_rows,
            k_conv: &l.k_conv,
            v_conv: &l.v_conv,
            attn_post_conv: &l.attn_post_conv,
            ffn_post_conv: &l.ffn_post_conv,
            attn_res_query: l.attn_res_query.as_deref(),
            ffn_res_query: &l.ffn_res_query,
            ffn_norm: &l.ffn_norm,
            router,
            exp_probs_b: l.exp_probs_b.as_deref(),
            ties: super::graph::ties(l),
            experts: InklingExperts {
                gate_up: gu.bytes.as_slice(),
                gate_up_kind: plane_kind(gu, "ffn_gate_up_exps kind")?,
                gate_up_row_bytes: gu.stride / gu.rows,
                gate_up_stride: gu.stride,
                down: down.bytes.as_slice(),
                down_kind: plane_kind(down, "ffn_down_exps kind")?,
                down_row_bytes: down.stride / down.rows,
                down_stride: down.stride,
                n_ff: hp.n_ff_exp[ip],
            },
            top_k: hp.n_expert_used[ip],
            report: None,
        })
    }

    fn loops_metal(&self) -> Result<Vec<InklingLoopMetal<'_>>, &'static str> {
        let Some(core) = &self.core else {
            return Ok(Vec::new());
        };
        core.layers
            .iter()
            .map(|lp| {
                fn ctrl(ms: &[WeightMatrix; 4]) -> Result<[MulMmSgLaunch<'_>; 4], &'static str> {
                    let v = ms
                        .iter()
                        .map(|m| launch(m, "loop controller storage"))
                        .collect::<Result<Vec<_>, _>>()?;
                    v.try_into().map_err(|_| "loop controller count")
                }
                Ok(InklingLoopMetal {
                    msg_query: &lp.msg_query,
                    down: ctrl(&lp.down)?,
                    gain: ctrl(&lp.gain)?,
                    forget: ctrl(&lp.forget)?,
                })
            })
            .collect()
    }

    fn head_metal(&self) -> Result<InklingHeadMetal<'_>, &'static str> {
        let w = &self.weights;
        let WeightMatrix::Quantized {
            data, rows, kind, ..
        } = &w.tok_embd
        else {
            return Err("token_embd is not quantized (the device gather reads blocks)");
        };
        let name = kind.metal_kind_name().ok_or("token_embd kind")?;
        let tok_embd_kind = EmbdKind::ALL
            .into_iter()
            .find(|k| k.kind_name() == name)
            .ok_or("token_embd kind has no Metal gather")?;
        Ok(InklingHeadMetal {
            tok_embd: data.as_slice(),
            tok_embd_kind,
            tok_embd_row_bytes: data.as_slice().len() / rows.max(&1),
            tok_norm: &w.tok_norm,
            output: launch(&w.output, "output storage")?,
            output_norm: &w.output_norm,
            output_res_query: &w.output_res_query,
        })
    }

    /// Why the device run cannot serve this engine, or `None` when it
    /// serves every slot, controller and the head.
    pub fn device_refusal(&self) -> Option<&'static str> {
        let check = || -> Result<(), &'static str> {
            if self.kv_dtype != KvDtype::F16 {
                return Err("the K/V store is not f16 (the device mirror is f16)");
            }
            let plan = self.plan()?;
            let spec = self.device_spec();
            for (il, shape) in spec.slots.iter().enumerate() {
                let l = self.layer_metal(self.layer_phys(il), plan)?;
                l.check(&spec, shape).map_err(unsupported)?;
            }
            for lp in self.loops_metal()? {
                lp.check(&spec).map_err(unsupported)?;
            }
            self.head_metal()?.check(&spec).map_err(unsupported)
        };
        check().err()
    }
}

fn unsupported(e: frink_metal::gpu::MetalError) -> &'static str {
    match e {
        frink_metal::gpu::MetalError::Unsupported(why) => why,
        _ => "the device run's shape check failed",
    }
}

/// The request's device state, when Metal is selected and the device
/// run serves this engine.
pub(crate) fn new_device(engine: &Inkling2Engine) -> Option<InklingDevice> {
    if !frink_core::weight_matrix::metal_dense_enabled() || engine.device_refusal().is_some() {
        return None;
    }
    match InklingDevice::new(engine.device_spec()) {
        Ok(dev) => Some(dev),
        Err(e) => {
            eprintln!(
                "frink: Inkling 2 device state not allocated, the request runs on the host: {e}"
            );
            None
        }
    }
}

/// The walk's executor on the device: each layer encoded into the run.
struct DeviceExec<'a, 'd> {
    run: InklingRun<'d>,
    layers: Vec<InklingLayerMetal<'a>>,
    loops: Vec<InklingLoopMetal<'a>>,
    head: InklingHeadMetal<'a>,
}

impl BatchExec for DeviceExec<'_, '_> {
    type Act = Row;
    type Out = Result<Vec<f32>, InklingFailed>;

    fn embed(&mut self, tokens: &[usize]) -> Row {
        self.run.embed(&self.head, tokens)
    }

    fn layer(
        &mut self,
        slot: usize,
        ip: usize,
        cur: Row,
        blocks: &mut Vec<Row>,
        looped: Option<usize>,
    ) -> Row {
        let lp = looped.map(|ci| &self.loops[ci]);
        self.run.layer(&self.layers[ip], slot, cur, blocks, lp)
    }

    fn messages(&mut self, bank: &[Row], bank_out: &Row, core_layer: usize) {
        self.run.messages(bank, bank_out, &self.loops[core_layer]);
    }

    fn output(self, cur: Row, blocks: &[Row]) -> Self::Out {
        self.run.finish(&self.head, cur, blocks)
    }
}

/// The registry op a batch that falls back to the host is recorded on.
const OP_DEVICE_RUN: &str = "inkling2.device_run";

/// The next `tokens` of the request as one batch on the device, when
/// `state` is there: the last one's logits. `None` when it is not, or when
/// the batch could not be encoded: then nothing was committed, the state
/// has been handed back to the host slots, and the caller runs the whole
/// batch on the host.
///
/// `Err` when the device did not finish what was committed.
pub(crate) fn forward(
    engine: &Inkling2Engine,
    state: &mut Inkling2State,
    tokens: &[usize],
) -> Result<Option<Vec<f32>>, String> {
    let hp = &engine.hp;
    let taus = (state.n_past..state.n_past + tokens.len())
        .map(|pos| log_scale(pos, hp.log_scale_floor, hp.log_scale_alpha))
        .collect();
    let Some(dev) = state.device.as_mut() else {
        return Ok(None);
    };
    let chosen = RoutedLog::new();
    let counts = |ip: usize| &engine.weights.layers[ip].routed;
    let encode = || -> Result<DeviceExec<'_, '_>, String> {
        let plan = engine.plan()?;
        let layers = (0..hp.n_layer)
            .map(|ip| {
                let mut layer = engine.layer_metal(ip, plan)?;
                layer.report = counts(ip).is_watched().then(|| chosen.slot(ip));
                Ok(layer)
            })
            .collect::<Result<Vec<_>, &'static str>>()?;
        Ok(DeviceExec {
            run: InklingRun::begin(dev, taus).map_err(|e| e.to_string())?,
            layers,
            loops: engine.loops_metal()?,
            head: engine.head_metal()?,
        })
    };
    let why = match encode().map(|exec| run_batch(engine, exec, tokens)) {
        Ok(Ok(logits)) => {
            for (ip, experts) in chosen.read() {
                counts(ip).observe(experts);
            }
            return Ok(Some(logits));
        }
        Ok(Err(e @ InklingFailed::Device)) => return Err(e.to_string()),
        Ok(Err(InklingFailed::NotEncoded(e))) => e.to_string(),
        Err(why) => why,
    };
    reg::miss(
        reg::Lookup::new(reg::Backend::Metal, OP_DEVICE_RUN, None).with_role("inkling2"),
        "host body (a batch could not be encoded on the device)",
    );
    eprintln!(
        "frink: Inkling 2: a batch of {} not encoded on Metal, the request continues on the \
         host: {why}",
        tokens.len()
    );
    to_host(state);
    Ok(None)
}

/// The device's slots copied into the host's and the device state
/// dropped: the request continues on the host body from the same cache.
fn to_host(state: &mut Inkling2State) {
    let Some(dev) = state.device.take() else {
        return;
    };
    for (i, slot) in state.slots.iter_mut().enumerate() {
        let (k, v, conv) = dev.slot_to_host(i);
        slot.k = KvRowsVec::F16(k);
        slot.v = KvRowsVec::F16(v);
        for (host, device) in slot.conv.iter_mut().zip(conv) {
            let n = host.len();
            host.copy_from_slice(&device[..n]);
        }
    }
}

#[cfg(test)]
mod tests;
