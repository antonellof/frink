//! The Vulkan stack: a run of dense layers in ONE submission, for one
//! decode token or for a prefill batch (#409, steps 5 and 6).
//!
//! The per-op path sends Q/K/V, `wo` and the FFN to the device and runs
//! the norms, RoPE, attention and the residual adds on the host between
//! them: about three queue round trips per layer. Here every op of a
//! run of layers is recorded into one `frink_vulkan` batch (norm, Q/K/V,
//! RoPE, the f16 KV append, attention, `wo`, residual, norm, gate and
//! up, SwiGLU, down, residual) and the token waits once. The hidden
//! state and each layer's rotated K and V rows come back after that wait.
//!
//! The host cache stays the authority, as on CUDA (`cuda_prefill`): each
//! layer's rows are pushed into its `KvCache` after the run, and the
//! device KV is a mirror (`frink_core::vulkan_kv`) that the next token
//! checks against the host rows and rebuilds when they disagree. So the
//! prefill, which runs on the host, and every host fallback see a
//! complete cache.
//!
//! A gated delta-net layer (`crate::gdn`) with a dense FFN, as Qwen3.5's
//! are, runs in the same submission (#720): its four projections, the gates, the
//! conv, the delta rule with its l2 norms, the gated norm and `ssm_out`
//! (`vulkan_stack/gdn.rs`). Its recurrent state is the host's as the KV
//! is: written to the device before the run and read back after it into
//! the layer cache's `recurrent` slot, so the host body and every
//! checkpoint see the state the device left. A hybrid's attention
//! layers take Qwen3.5's output gate in `wq` too, so a Qwen3.5 token is
//! one submission.
//!
//! Which attention layers it may take is `fused_view`'s decision, shared
//! with the Metal and CUDA stacks. The stack declines what its ops do
//! not compute, so a layer it cannot serve runs on the host body
//! unchanged: sinks, a chunked sliding window, an attention
//! softcap, routed experts, and an attention layer whose
//! host cache is not f16 (`--ctk f32`). A model with a layer that is
//! neither attention at the model's head counts nor a gated delta net
//! (a short convolution, Mamba, deci's attention-free layers) runs on
//! the host bodies whole (`Decoder::vulkan_stack_takes_every_mixer`).
//!
//! One submission holds 26 plain layers (`MAX_DISPATCHES`, at 19
//! dispatches each, a few fewer with a bias or a QK-norm), so a deeper
//! model waits once per that many.
//!
//! A prefill batch is the same recording over `batch` positions
//! (`Batch::for_positions`): every buffer holds a row per position, the
//! batch's K and V are stored before its attention, and position `b`
//! attends over the prefix and the batch up to itself. A batch whose
//! score scratch would pass [`MAX_SCORE_BYTES`] is the host's.

use frink_core::cache::KvCache;
use frink_core::kernel_registry as reg;
use frink_core::recurrent_state::RecurrentState;
use frink_core::vulkan_kv::VulkanKvMirror;
use frink_core::WeightMatrix;
use frink_vulkan::runtime::ops::{AttnShape, Batch, DeviceBuf, NormKind};
use frink_vulkan::runtime::{MatvecJob, Runtime, MAX_DISPATCHES};

use super::fused_view::{FusedAttnCaps, FusedAttnExtras};
use super::{Decoder, ExpertBacking, LayerWeights};
use crate::layer_shapes::AttnShape as Mixing;

mod gdn;
use gdn::{GdnBound, GdnMixer};

/// Dispatches a plain layer records in `run_vulkan_stack`: norm, Q, K,
/// V, two RoPEs, two KV appends, attention (two), `wo`, add, norm, gate,
/// up, SwiGLU, down, add. A projection bias, a QK-norm or a post-norm is one
/// more each, the output gate in `wq` two, and a layer with no pre-norm
/// one fewer ([`StackLayer::ops`]).
const OPS_PER_LAYER: usize = 19;

/// The FFN's dispatches after its pre-norm: gate, up, the combine, down,
/// the residual add.
const FFN_OPS: usize = 5;

/// An attention mixer's dispatches after its pre-norm, its residual add
/// included: what [`OPS_PER_LAYER`] leaves after the two pre-norms and
/// the FFN.
const ATTN_OPS: usize = OPS_PER_LAYER - 2 - FFN_OPS;

/// The most score scratch one prefill batch may ask for: `batch *
/// n_heads * (start_pos + batch)` f32. Above it the host body runs the
/// batch, which is a refusal by size and not a different answer.
const MAX_SCORE_BYTES: usize = 256 << 20;

/// One layer as the stack runs it: its token mixer, its norms and its
/// FFN, borrowed.
struct StackLayer<'a> {
    /// The pre-norms; `None` for a layer with no norm before the block
    /// (the post-norm architectures).
    attn_norm: Option<PreNorm<'a>>,
    ffn_norm: Option<PreNorm<'a>>,
    /// RMS weights applied to the block's output before the residual
    /// add, at `post_norm_eps`.
    post_attn_norm: Option<&'a [f32]>,
    post_ffn_norm: Option<&'a [f32]>,
    gate: MatvecJob<'a>,
    up: MatvecJob<'a>,
    down: MatvecJob<'a>,
    /// The FFN's gate activation: GELU (a GeGLU FFN) or SiLU.
    gelu: bool,
    mixer: Mixer<'a>,
}

/// What stands where attention stands.
enum Mixer<'a> {
    Attn(AttnMixer<'a>),
    /// The gated delta net (`vulkan_stack/gdn.rs`).
    Gdn(GdnMixer<'a>),
}

/// An attention block: borrowed weights and its RoPE.
struct AttnMixer<'a> {
    q: MatvecJob<'a>,
    k: MatvecJob<'a>,
    v: MatvecJob<'a>,
    o: MatvecJob<'a>,
    /// `(cos, sin)` pairs for each position of the batch, one table
    /// after another, and the rotated width; `None` for a layer
    /// llama.cpp does not rotate.
    rope: Option<(Vec<f32>, usize)>,
    /// Added to the projection for every position (Qwen2's QKV bias).
    q_bias: Option<&'a [f32]>,
    k_bias: Option<&'a [f32]>,
    v_bias: Option<&'a [f32]>,
    o_bias: Option<&'a [f32]>,
    /// QK-norm weights, applied after the bias and before RoPE: one
    /// `head_dim` weight shared by every head, or one over the whole
    /// projection (`layer_supports_fused_attn` admits only those two).
    q_norm: Option<&'a [f32]>,
    k_norm: Option<&'a [f32]>,
    /// The layer's sliding window, each query's own position included.
    window: Option<usize>,
    /// `wq` is double width with each head's output gate after its
    /// query (`AttnWeights::q_gate_interleaved`, Qwen3.5): split after
    /// the projection, applied as a sigmoid before `wo`.
    q_gate: bool,
}

impl AttnMixer<'_> {
    /// The dispatches it records after its pre-norm.
    fn ops(&self) -> usize {
        ATTN_OPS
            + 2 * self.q_gate as usize
            + [
                self.q_bias,
                self.k_bias,
                self.v_bias,
                self.o_bias,
                self.q_norm,
                self.k_norm,
            ]
            .iter()
            .flatten()
            .count()
    }
}

/// A pre-norm's kind, weight and bias once on the device.
type BoundNorm = (NormKind, Option<DeviceBuf>, Option<DeviceBuf>);

/// The activations every attention layer of a run shares.
struct AttnBufs {
    q: DeviceBuf,
    qr: DeviceBuf,
    attn: DeviceBuf,
    scores: DeviceBuf,
    /// `wq`'s double-width output, the gate split from it, and the
    /// gated attention, when a layer of the run carries the gate.
    q_gate: Option<[DeviceBuf; 3]>,
}

/// One attention layer's buffers on the device.
struct AttnBound {
    tab: Option<(DeviceBuf, usize)>,
    /// K and V each move between two buffers, an op at a time.
    k: [DeviceBuf; 2],
    v: [DeviceBuf; 2],
    /// The QKV biases and QK-norm weights on the device.
    bias: [Option<DeviceBuf>; 3],
    o_bias: Option<DeviceBuf>,
    qk_norm: [Option<DeviceBuf>; 2],
    cache: DeviceBuf,
    cache_words: usize,
    k_word: usize,
    v_word: usize,
    v_off: usize,
    /// Where the recording left K and V as attention read them, which
    /// the host cache takes back after the run.
    finals: std::cell::Cell<Option<(DeviceBuf, DeviceBuf)>>,
}

/// A layer's mixer on the device.
enum BoundMixer {
    Attn(AttnBound),
    Gdn(GdnBound),
}

/// A pre-norm as the device runs it: the norm op, times a weight when
/// there is one, then a bias when there is one (`NormOp::apply`'s order).
#[derive(Clone, Copy)]
struct PreNorm<'a> {
    kind: NormKind,
    weight: Option<&'a [f32]>,
    bias: Option<&'a [f32]>,
}

impl<'a> PreNorm<'a> {
    /// `Some(None)` for [`NormOp::None`]: the block reads the residual
    /// stream. `None` for a norm no device op spells, which keeps the
    /// layer on the host: the grouped RMSNorm (`k2-horizon`), whose
    /// slices each take their own RMS. Exhaustive, so a new norm has to
    /// say how the device runs it.
    fn of(n: &'a crate::norm::NormOp) -> Option<Option<Self>> {
        use crate::norm::NormOp;
        let (kind, weight, bias) = match n {
            NormOp::None => return Some(None),
            NormOp::RmsGrouped { .. } => return None,
            NormOp::Rms(w) => (NormKind::Rms, Some(&w[..]), None),
            NormOp::RmsNoParams => (NormKind::Rms, None, None),
            NormOp::RmsBias { weight, bias } => (NormKind::Rms, Some(&weight[..]), Some(&bias[..])),
            NormOp::LayerNormNoParams => (NormKind::Layer, None, None),
            NormOp::LayerNorm(w) => (NormKind::Layer, Some(&w[..]), None),
            NormOp::LayerNormBias { weight, bias } => {
                (NormKind::Layer, Some(&weight[..]), Some(&bias[..]))
            }
        };
        Some(Some(Self { kind, weight, bias }))
    }

    /// The dispatches it records: the norm, and the bias add.
    fn ops(self) -> usize {
        1 + self.bias.is_some() as usize
    }
}

impl StackLayer<'_> {
    /// The dispatches this layer records.
    fn ops(&self) -> usize {
        let mixer = match &self.mixer {
            Mixer::Attn(a) => a.ops(),
            Mixer::Gdn(_) => gdn::GDN_OPS,
        };
        FFN_OPS
            + mixer
            + [self.attn_norm, self.ffn_norm]
                .iter()
                .flatten()
                .map(|n| n.ops())
                .sum::<usize>()
            + [self.post_attn_norm, self.post_ffn_norm]
                .iter()
                .flatten()
                .count()
    }
}

/// What the first layer of a run starts from.
#[derive(Clone, Copy)]
pub(crate) enum StackInput<'a> {
    /// The hidden rows, a row per position.
    Hidden(&'a [f32]),
    /// One decode token whose embedding row IS the first hidden state:
    /// the run's first op gathers it on the device
    /// ([`Decoder::vulkan_embedding_gather`]).
    Token(usize),
}

/// What one layer of a run hands back to its host cache.
enum LayerOut {
    /// The rotated K rows and the V rows, a row per position.
    Kv(Vec<f32>, Vec<f32>),
    /// A recurrent layer's state after the batch.
    State(RecurrentState),
}

/// The run's new hidden rows, and each layer's [`LayerOut`].
type StackOut = (Vec<f32>, Vec<LayerOut>);

fn job(m: &WeightMatrix) -> Option<MatvecJob<'_>> {
    m.vulkan_stack_job()
}

impl Decoder {
    /// The embedding table as the device gather reads it, or `None` when
    /// the first hidden state is not the bare table row and the host
    /// must embed: an embedding scale, an embedding norm, a learned
    /// position table, the skip stream, the HRM streams, or a table that
    /// is not plain bytes of a kind with a shader. The list
    /// `cuda_embedding_gather` keeps, for the same reason: each is
    /// something `embed_token` does to the row after `dequant_row`.
    pub(crate) fn vulkan_embedding_gather(&self) -> Option<MatvecJob<'_>> {
        if !frink_core::weight_matrix::vulkan_dense_enabled()
            || self.config.embedding_scale.is_some()
            || !matches!(self.embedding_norm, crate::norm::NormOp::None)
            || self.position_embd.is_some()
            || self.config.skip_stream
            || self.hrm_z_l_init.is_some()
            // The device gather would read the activation token's row,
            // not its substitute's (`crate::adapter_switch`).
            || self.config.adapter_switch.is_some()
        {
            return None;
        }
        job(&self.embedding)
    }

    /// Whether every layer's token mixer is one the stack has ops for:
    /// attention at the model's head counts, or the gated delta net. A
    /// model with any other block (LFM2's short convolution, Mamba,
    /// deci's attention-free layers) stays on the host bodies whole, as
    /// it did before the stack took per-layer shapes: serving the layers
    /// around such a block would cut every token into a submission per
    /// run between them. Which layers are then served is still
    /// [`Self::vulkan_stack_layer`]'s question.
    fn vulkan_stack_takes_every_mixer(&self) -> bool {
        let c = &self.config;
        match &c.layer_shapes {
            crate::layer_shapes::LayerShapes::Uniform => true,
            crate::layer_shapes::LayerShapes::PerLayer(v) => {
                v.iter().all(|shape| match shape.attention {
                    Mixing::Gqa {
                        n_heads,
                        n_kv_heads,
                    } => n_heads == c.n_heads && n_kv_heads == c.n_kv_heads,
                    Mixing::Gdn => true,
                    _ => false,
                })
            }
        }
    }

    /// Layer `li` as the stack takes it for `batch` positions from
    /// `pos`, or `None` for a layer or a cache state it does not serve.
    fn vulkan_stack_layer<'a>(
        &'a self,
        li: usize,
        layer: &'a LayerWeights,
        cache: &KvCache,
        pos: usize,
        batch: usize,
    ) -> Option<StackLayer<'a>> {
        let c = &self.config;
        let shape = c.layer_shape(li);
        // The model-wide fence without its clause that every layer has
        // the same shape: each mixer below is sized from its own layer,
        // and an attention layer is taken only at the model's head
        // counts, which the run's buffers and the KV mirrors are sized
        // for. An FFN-free layer keeps or drops its branch by
        // architecture, which no op here decides.
        if !Self::dense_ffn_layer_ok(layer)
            || !Self::metal_can_serve_layers(c, self.lora_attached())
            || self.hrm_z_l_init.is_some()
            || shape.ffn_dim == 0
        {
            return None;
        }
        let mixer = match shape.attention {
            Mixing::Gqa {
                n_heads,
                n_kv_heads,
            } if n_heads == c.n_heads && n_kv_heads == c.n_kv_heads => {
                Mixer::Attn(self.vulkan_attn_mixer(li, layer, cache, pos, batch)?)
            }
            Mixing::Gdn => Mixer::Gdn(GdnMixer::of(layer, cache, pos)?),
            // Every other block, and attention at other head counts, is
            // the host's.
            _ => return None,
        };
        // The gated activations the combine has: SwiGLU, and GeGLU
        // (`Some(true)`, Gemma). Every other one is the host's.
        let gelu = c
            .model_ffn_act()
            .and_then(frink_moe::GluAct::fused_kernel_gelu_flag)?;
        let ExpertBacking::Resident(experts) = &layer.moe.experts else {
            return None;
        };
        let ex = experts.first()?;
        Some(StackLayer {
            attn_norm: PreNorm::of(&layer.attn.norm_weight)?,
            ffn_norm: PreNorm::of(&layer.moe.norm_weight)?,
            post_attn_norm: layer.attn.post_attn_norm.as_deref(),
            post_ffn_norm: layer.attn.post_ffn_norm.as_deref(),
            gate: job(&ex.gate)?,
            up: job(&ex.up)?,
            down: job(&ex.down)?,
            gelu,
            mixer,
        })
    }

    /// Layer `li`'s attention as the stack runs it, or `None`.
    fn vulkan_attn_mixer<'a>(
        &'a self,
        li: usize,
        layer: &'a LayerWeights,
        cache: &KvCache,
        pos: usize,
        batch: usize,
    ) -> Option<AttnMixer<'a>> {
        let c = &self.config;
        if !self.fused_attn_layer_ok(layer, FusedAttnCaps::VULKAN) {
            return None;
        }
        let FusedAttnExtras {
            q_bias,
            k_bias,
            v_bias,
            q_norm,
            k_norm,
            sinks,
            o_bias,
        } = Self::fused_attn_extras(layer, FusedAttnCaps::VULKAN)?;
        if sinks.is_some() {
            return None;
        }
        // A sliding window is the attention op's; a chunked one
        // (`crate::chunked_swa`) gives each query its own width, which
        // the op does not do.
        let spec = c.layer_spec(li);
        let window = spec.sliding_window;
        if window.is_some() && spec.chunked_window {
            return None;
        }
        if c.attn_logit_softcap.is_some() || !c.head_dim.is_multiple_of(2) {
            return None;
        }
        // The device attends over positions, and the host cache holds
        // them all unless the layer's window evicts. Then it holds the
        // newest ones, and the rows the batch's first query needs behind
        // it are among them (`KvWindow::rows_after`).
        let held = match window {
            Some(w) => cache.rows() <= pos && cache.rows() >= pos.min(w - 1),
            None => cache.rows() == pos,
        };
        // The device KV is f16, as llama.cpp's default is. A run that
        // asked for `--ctk f32` keeps f32 rows on the host, and attending
        // over their f16 rounding would not be what it asked for.
        if cache.types() != frink_core::kv_store::KvDtype::F16.into()
            || cache.positions() != pos
            || !held
            || cache.n_kv_heads != c.n_kv_heads
            || cache.head_dim != c.head_dim
            || cache.v_head_dim != c.head_dim
        {
            return None;
        }
        let rope = spec.rope.map(|r| {
            let rot = r.rot_dim.unwrap_or(c.head_dim);
            let mut tables: Vec<f32> = (pos..pos + batch)
                .flat_map(|p| {
                    frink_core::rope_table::rope_cos_sin(
                        p,
                        r.theta,
                        rot,
                        r.freq_factors.map(|v| &**v),
                    )
                })
                .collect();
            // Like ggml's rope_yarn, scale the rotation coefficients.
            // The shader copies the tail of each head without using them.
            if c.rope_attn_factor != 1.0 {
                for coefficient in &mut tables {
                    *coefficient *= c.rope_attn_factor;
                }
            }
            (tables, rot)
        });
        Some(AttnMixer {
            q: job(&layer.attn.q_proj)?,
            k: job(&layer.attn.k_proj)?,
            v: job(&layer.attn.v_proj)?,
            o: job(&layer.attn.o_proj)?,
            rope,
            q_bias: q_bias.map(|v| &**v),
            k_bias: k_bias.map(|v| &**v),
            v_bias: v_bias.map(|v| &**v),
            o_bias: o_bias.map(|v| &**v),
            q_norm: q_norm.map(|v| &**v),
            k_norm: k_norm.map(|v| &**v),
            window,
            q_gate: layer.attn.q_gate_interleaved,
        })
    }

    /// Runs the longest run of layers the stack serves, starting at `l`,
    /// over `hidden_rows` (`batch` rows, positions `pos..pos + batch`).
    /// Pushes each layer's K/V rows into its cache and answers the new
    /// hidden rows with the run length. `None` -- before touching any
    /// cache -- when layer `l` is not one it serves, so the host body
    /// runs it; a device error after admission is reported once and also
    /// answers `None`, with every host cache untouched.
    pub(crate) fn try_vulkan_dense_stack(
        &self,
        l: usize,
        input: StackInput<'_>,
        pos: usize,
        batch: usize,
        kv_caches: &mut [KvCache],
    ) -> Option<(Vec<f32>, usize)> {
        let fits = match input {
            StackInput::Hidden(rows) => rows.len() == batch * self.config.hidden_dim,
            // A gathered row is the first layer's input for one token.
            StackInput::Token(t) => {
                l == 0
                    && batch == 1
                    && self
                        .vulkan_embedding_gather()
                        .is_some_and(|table| t < table.rows)
            }
        };
        if !frink_core::weight_matrix::vulkan_dense_enabled()
            || batch == 0
            || !fits
            // `frink parity --dump-tensors` reads the host body's
            // intermediates.
            || crate::tensor_dump::active().is_some()
            || !self.vulkan_stack_takes_every_mixer()
        {
            return None;
        }
        let scores = batch
            .checked_mul(self.config.n_heads)?
            .checked_mul(pos + batch)?
            .checked_mul(4)?;
        if scores > MAX_SCORE_BYTES {
            return None;
        }
        let mut layers = Vec::new();
        // One dispatch is kept for the gather.
        let mut budget = MAX_DISPATCHES - 1;
        for (li, cache) in kv_caches.iter().enumerate().skip(l) {
            match self.vulkan_stack_layer(li, self.layer_for(li), cache, pos, batch) {
                Some(s) if s.ops() <= budget => {
                    budget -= s.ops();
                    layers.push(s);
                }
                _ => break,
            }
        }
        if layers.is_empty() {
            return None;
        }
        let run = layers.len();
        let rt = frink_core::weight_matrix::gpu_backend::vulkan_runtime()?;
        let mut rt = rt.lock().ok()?;
        let out = match self.run_vulkan_stack(&mut rt, &layers, l, input, pos, batch, kv_caches) {
            Ok(out) => out,
            Err(e) => {
                warn_once(&format!(
                    "frink: Vulkan stack declined, host body runs it: {e}"
                ));
                return None;
            }
        };
        drop(rt);
        let (new_hidden, outs) = out;
        let kv_dim = self.config.n_kv_heads * self.config.head_dim;
        for (i, out) in outs.into_iter().enumerate() {
            let li = l + i;
            let cache = &mut kv_caches[li];
            // The residency counts the host FFN records for a dense
            // layer, a position at a time.
            let moe = &self.layer_for(li).moe;
            match out {
                LayerOut::Kv(k_rows, v_rows) => {
                    for (k_row, v_row) in
                        k_rows.chunks_exact(kv_dim).zip(v_rows.chunks_exact(kv_dim))
                    {
                        moe.record_activations(&[0]);
                        cache
                            .push(k_row, v_row)
                            .expect("unbounded/planned KvCache growth is infallible");
                        if let Some(m) = cache.vulkan_attn.as_mut() {
                            m.record_push(k_row);
                        }
                    }
                }
                // What the host body leaves (`recurrent_block`'s
                // `ssm_block`): the state, and the positions it consumed
                // as empty rows.
                LayerOut::State(state) => {
                    cache.recurrent = Some(state);
                    cache
                        .advance_len(batch)
                        .expect("unbounded/planned KvCache growth is infallible");
                    for _ in 0..batch {
                        moe.record_activations(&[0]);
                    }
                }
            }
            // After the pushes, as the host bodies do: a prefill batch
            // read its whole prefix.
            self.evict_layer_kv(li, cache);
        }
        Some((new_hidden, run))
    }

    /// The device half: sync the mirrors, record, submit, read back.
    #[allow(clippy::too_many_arguments)]
    fn run_vulkan_stack(
        &self,
        rt: &mut Runtime,
        layers: &[StackLayer<'_>],
        l: usize,
        input: StackInput<'_>,
        pos: usize,
        batch: usize,
        kv_caches: &mut [KvCache],
    ) -> Result<StackOut, frink_vulkan::device::VulkanError> {
        let c = &self.config;
        let (n_heads, n_kv, hd) = (c.n_heads, c.n_kv_heads, c.head_dim);
        let (dim, q_dim, kv_dim) = (c.hidden_dim, n_heads * hd, n_kv * hd);
        // Each layer's own FFN width: a hybrid's may differ by layer.
        let ffn_dim = layers.iter().map(|s| s.gate.rows).max().unwrap_or(0);
        // What the batch's first position attends over, and the rows the
        // mirror must hold once the batch is stored.
        let seq = pos + 1;
        let need = pos + batch;

        // Activations, shared by every layer of the run: the residual
        // stream ping-pongs between `h` and `h_mid`.
        let h = rt.scratch("h", 0, batch * dim)?;
        let h_mid = rt.scratch("h_mid", 0, batch * dim)?;
        let normed = rt.scratch("normed", 0, batch * dim)?;
        let normed_biased = rt.scratch("normed_biased", 0, batch * dim)?;
        let proj = rt.scratch("proj", 0, batch * dim)?;
        let post = rt.scratch("post", 0, batch * dim)?;
        let gate = rt.scratch("gate", 0, batch * ffn_dim)?;
        let up = rt.scratch("up", 0, batch * ffn_dim)?;
        let act = rt.scratch("act", 0, batch * ffn_dim)?;
        let attends = layers.iter().any(|s| matches!(s.mixer, Mixer::Attn(_)));
        let gated = layers
            .iter()
            .any(|s| matches!(&s.mixer, Mixer::Attn(a) if a.q_gate));
        let attn_bufs = if attends {
            Some(AttnBufs {
                q: rt.scratch("q", 0, batch * q_dim)?,
                qr: rt.scratch("qr", 0, batch * q_dim)?,
                attn: rt.scratch("attn", 0, batch * q_dim)?,
                scores: rt.scratch("scores", 0, batch * n_heads * (seq + batch - 1))?,
                q_gate: if gated {
                    Some([
                        rt.scratch("q_fused", 0, batch * 2 * q_dim)?,
                        rt.scratch("q_gate", 0, batch * q_dim)?,
                        rt.scratch("attn_gated", 0, batch * q_dim)?,
                    ])
                } else {
                    None
                },
            })
        } else {
            None
        };
        if let StackInput::Hidden(rows) = input {
            rt.write_f32(h, 0, rows)?;
        }

        // Per layer: the norms' weights, and its mixer's buffers.
        struct Bound {
            /// The pre-attention and pre-FFN norms: kind, weight, bias.
            pre: [Option<BoundNorm>; 2],
            /// The post-attention and post-FFN norm weights.
            post: [Option<DeviceBuf>; 2],
            mixer: BoundMixer,
        }
        let mut bound = Vec::with_capacity(layers.len());
        for (i, s) in layers.iter().enumerate() {
            let li = l + i;
            let mut norm = |w: Option<&[f32]>| w.map(|w| rt.constant_f32(w)).transpose();
            let mut pre_of = |n: Option<PreNorm<'_>>| {
                n.map(|n| {
                    Ok::<_, frink_vulkan::device::VulkanError>((
                        n.kind,
                        norm(n.weight)?,
                        norm(n.bias)?,
                    ))
                })
                .transpose()
            };
            let pre = [pre_of(s.attn_norm)?, pre_of(s.ffn_norm)?];
            let post = [norm(s.post_attn_norm)?, norm(s.post_ffn_norm)?];
            let mixer = match &s.mixer {
                Mixer::Attn(a) => BoundMixer::Attn(self.bind_attn(
                    rt,
                    a,
                    i,
                    &mut kv_caches[li],
                    pos,
                    batch,
                    need,
                )?),
                Mixer::Gdn(g) => {
                    BoundMixer::Gdn(g.bind(rt, i, batch, kv_caches[li].recurrent.as_ref())?)
                }
            };
            bound.push(Bound { pre, post, mixer });
        }

        let (eps, post_eps) = (c.rms_norm_eps, c.post_norm_eps());
        let mut ops = Batch::for_positions(batch);
        if let StackInput::Token(t) = input {
            let table = self
                .vulkan_embedding_gather()
                .expect("checked at admission");
            ops.gather(table, t, h);
        }
        for (s, b) in layers.iter().zip(&bound) {
            // --- the token mixer ---
            let ([pre_attn, pre_ffn], [post_attn, post_ffn]) = (b.pre, b.post);
            // The block's input: normed (and biased), or the residual
            // stream itself.
            let pre_norm = |ops: &mut Batch<'_>, n: Option<BoundNorm>, src| match n {
                Some((kind, w, bias)) => {
                    ops.norm(kind, w, src, normed, dim, 1, eps);
                    match bias {
                        Some(bias) => {
                            ops.add_bias(normed, bias, normed_biased, dim);
                            normed_biased
                        }
                        None => normed,
                    }
                }
                None => src,
            };
            let x_attn = pre_norm(&mut ops, pre_attn, h);
            // Each mixer leaves its branch in `proj`.
            let output_bias = match (&s.mixer, &b.mixer) {
                (Mixer::Attn(a), BoundMixer::Attn(ab)) => {
                    self.record_attn(
                        &mut ops,
                        a,
                        ab,
                        attn_bufs
                            .as_ref()
                            .expect("allocated for an attention layer"),
                        x_attn,
                        proj,
                        seq,
                    );
                    ab.o_bias
                }
                (Mixer::Gdn(g), BoundMixer::Gdn(gb)) => {
                    g.record(&mut ops, gb, x_attn, proj, eps);
                    None
                }
                _ => unreachable!("a layer bound as another mixer"),
            };
            let projected = if let Some(bias) = output_bias {
                // The attention input is no longer needed, so the
                // pre-norm bias scratch can hold the biased branch.
                ops.add_bias(proj, bias, normed_biased, dim);
                normed_biased
            } else {
                proj
            };
            // A post-norm is on the block's output, before the add.
            let attn_out = match post_attn {
                Some(w) => {
                    ops.rms_norm(w, projected, post, dim, 1, post_eps);
                    post
                }
                None => projected,
            };
            ops.add(h, attn_out, h_mid, dim);
            // --- FFN ---
            let ffn_dim = s.gate.rows;
            let x_ffn = pre_norm(&mut ops, pre_ffn, h_mid);
            ops.matvec(s.gate, (x_ffn, 0), (gate, 0));
            ops.matvec(s.up, (x_ffn, 0), (up, 0));
            ops.glu(gate, up, act, ffn_dim, s.gelu);
            ops.matvec(s.down, (act, 0), (proj, 0));
            let ffn_out = match post_ffn {
                Some(w) => {
                    ops.rms_norm(w, proj, post, dim, 1, post_eps);
                    post
                }
                None => proj,
            };
            ops.add(h_mid, ffn_out, h, dim);
        }
        assert!(ops.len() <= layers.iter().map(StackLayer::ops).sum::<usize>() + 1);
        rt.submit_batch(&ops)?;

        let new_hidden = rt.read_f32(h, 0, batch * dim)?;
        let mut outs = Vec::with_capacity(layers.len());
        for b in &bound {
            outs.push(match &b.mixer {
                BoundMixer::Attn(ab) => {
                    let (k, v) = ab.finals.get().expect("recorded");
                    LayerOut::Kv(
                        rt.read_f32(k, 0, batch * kv_dim)?,
                        rt.read_f32(v, 0, batch * kv_dim)?,
                    )
                }
                BoundMixer::Gdn(gb) => LayerOut::State(gb.read_state(rt)?),
            });
        }
        Ok((new_hidden, outs))
    }

    /// An attention layer's buffers for the run: its RoPE table, its K
    /// and V pairs, its biases and QK-norm weights, and its KV mirror,
    /// synced to the host cache.
    #[allow(clippy::too_many_arguments)]
    fn bind_attn(
        &self,
        rt: &mut Runtime,
        a: &AttnMixer<'_>,
        i: usize,
        cache: &mut KvCache,
        pos: usize,
        batch: usize,
        need: usize,
    ) -> Result<AttnBound, frink_vulkan::device::VulkanError> {
        let kv_dim = self.config.n_kv_heads * self.config.head_dim;
        let tab = match &a.rope {
            Some((t, rot)) => {
                let b = rt.scratch("rope", i, t.len())?;
                rt.write_f32(b, 0, t)?;
                Some((b, *rot))
            }
            None => None,
        };
        let k = [
            rt.scratch("k", i, batch * kv_dim)?,
            rt.scratch("kr", i, batch * kv_dim)?,
        ];
        let v = [
            rt.scratch("v", i, batch * kv_dim)?,
            rt.scratch("v2", i, batch * kv_dim)?,
        ];
        let mut constant = |w: Option<&[f32]>| w.map(|w| rt.constant_f32(w)).transpose();
        let bias = [
            constant(a.q_bias)?,
            constant(a.k_bias)?,
            constant(a.v_bias)?,
        ];
        let o_bias = constant(a.o_bias)?;
        let qk_norm = [constant(a.q_norm)?, constant(a.k_norm)?];
        let rows = cache.rows();
        let KvCache {
            k: hk,
            v: hv,
            vulkan_attn,
            ..
        } = cache;
        let m = VulkanKvMirror::sync(vulkan_attn, rt, hk, hv, rows, pos, kv_dim, need)?;
        Ok(AttnBound {
            tab,
            k,
            v,
            bias,
            o_bias,
            qk_norm,
            cache: m.buf(),
            cache_words: m.words(),
            k_word: m.k_word(pos),
            v_word: m.v_word(pos),
            v_off: m.v_off(),
            finals: std::cell::Cell::new(None),
        })
    }

    /// An attention layer's ops from its normed input `x` to its branch
    /// in `out`, before any post-norm: Q/K/V, the output gate's split,
    /// the biases and QK-norms, RoPE, the KV append, attention, the
    /// gate, `wo`.
    #[allow(clippy::too_many_arguments)]
    fn record_attn<'w>(
        &self,
        ops: &mut Batch<'w>,
        a: &AttnMixer<'w>,
        b: &AttnBound,
        bufs: &AttnBufs,
        x: DeviceBuf,
        out: DeviceBuf,
        seq: usize,
    ) {
        let c = &self.config;
        let (n_heads, n_kv, hd) = (c.n_heads, c.n_kv_heads, c.head_dim);
        let (q_dim, kv_dim) = (n_heads * hd, n_kv * hd);
        // Q, K and V each start in the first buffer of a pair, and
        // every op that follows writes the other one.
        let (mut qs, mut ks, mut vs) = ([bufs.q, bufs.qr], b.k, b.v);
        // qwen35.cpp:191-199: the gate rides in `wq`; split it off
        // before anything reads a Q width.
        let q_gate = if a.q_gate {
            let [fused, gate, _] = bufs.q_gate.expect("allocated for a gated layer");
            ops.matvec(a.q, (x, 0), (fused, 0));
            ops.q_gate_split(fused, qs[0], gate, n_heads, hd);
            reg::hit(
                reg::Lookup::new(reg::Backend::Vulkan, reg::op::ATTN_Q_GATE, None)
                    .with_role("vulkan_stack"),
            );
            Some(gate)
        } else {
            ops.matvec(a.q, (x, 0), (qs[0], 0));
            None
        };
        ops.matvec(a.k, (x, 0), (ks[0], 0));
        ops.matvec(a.v, (x, 0), (vs[0], 0));
        for (pair, bias, width) in [
            (&mut qs, b.bias[0], q_dim),
            (&mut ks, b.bias[1], kv_dim),
            (&mut vs, b.bias[2], kv_dim),
        ] {
            if let Some(bias) = bias {
                ops.add_bias(pair[0], bias, pair[1], width);
                pair.swap(0, 1);
            }
        }
        for (pair, w, heads, norm) in [
            (&mut qs, b.qk_norm[0], n_heads, a.q_norm),
            (&mut ks, b.qk_norm[1], n_kv, a.k_norm),
        ] {
            if let (Some(w), Some(norm)) = (w, norm) {
                // One `head_dim` weight per head, or one weight over
                // the whole projection.
                let (n, rows) = if norm.len() == hd {
                    (hd, heads)
                } else {
                    (heads * hd, 1)
                };
                ops.rms_norm(w, pair[0], pair[1], n, rows, c.rms_norm_eps);
                pair.swap(0, 1);
            }
        }
        if let Some((tab, rot)) = b.tab {
            ops.rope(tab, qs[0], qs[1], n_heads, hd, rot, self.rope_is_neox());
            ops.rope(tab, ks[0], ks[1], n_kv, hd, rot, self.rope_is_neox());
            qs.swap(0, 1);
            ks.swap(0, 1);
        }
        // What the host cache takes back: K as attention reads it.
        let (q_in, k_in, v_in) = (qs[0], ks[0], vs[0]);
        b.finals.set(Some((k_in, v_in)));
        ops.kv_store(k_in, b.cache, kv_dim, b.k_word, b.cache_words);
        ops.kv_store(v_in, b.cache, kv_dim, b.v_word, b.cache_words);
        ops.attention(
            b.cache,
            b.cache_words,
            q_in,
            bufs.scores,
            bufs.attn,
            AttnShape {
                n_heads,
                n_kv_heads: n_kv,
                head_dim: hd,
                seq_len: seq,
                k_off: 0,
                v_off: b.v_off,
                scale: 1.0 / (hd as f32).sqrt(),
                window: a.window,
            },
        );
        // qwen35.cpp:229-230: `attn * sigmoid(gate)` before `wo`.
        let attn = match q_gate {
            Some(gate) => {
                let [_, _, gated] = bufs.q_gate.expect("allocated for a gated layer");
                ops.q_gate_apply(gate, bufs.attn, gated, q_dim);
                gated
            }
            None => bufs.attn,
        };
        ops.matvec(a.o, (attn, 0), (out, 0));
    }

    fn rope_is_neox(&self) -> bool {
        matches!(self.config.rope_layout, crate::config::RopeLayout::Neox)
    }
}

fn warn_once(msg: &str) {
    use std::sync::Once;
    static ONCE: Once = Once::new();
    ONCE.call_once(|| eprintln!("{msg}"));
}
