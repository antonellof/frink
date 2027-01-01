//! A recurrent model's decode token as ONE Metal submission: LFM2's
//! short-convolution hybrids, the Mamba models, and those with a block
//! beside attention (Falcon-H1, Quark).
//!
//! LFM2 alternates conv layers and GQA layers around one residual
//! topology (`crate::shortconv`, `lfm2.cpp:192-208`); Mamba and
//! FalconMamba are a norm, a Mamba-1 block and a residual add per layer
//! (`mamba.cpp:96-120`). Every fused decode path refused both, because
//! a conv or Mamba layer is not an attention layer, so a token went
//! layer by layer through the host bodies: two to four device round
//! trips per layer and the attention or the scan on the host, fifty to
//! two hundred waits a token. The dense decode stack now takes the conv
//! and the Mamba-1 block as token mixers (`frink_metal::attn::
//! TokenMixer`) and a layer without an FFN, so the token is one wait.
//!
//! # Who holds the state
//!
//! The HOST does, before and after every token, for every kind of layer.
//! The conv history is the layer's `KvCache` (`crate::shortconv`): its
//! last `l_cache - 1` rows are copied into the device windows before the
//! launch and the row the stack appends is pushed back after it. A
//! Mamba layer's `RecurrentState` is page-aligned host memory the
//! kernels advance in place (`frink_metal::ssm_decode`). A convolution
//! beside attention keeps its history in a `RecurrentState` too, and that
//! goes through a device window as a conv layer's does: a token that fails
//! leaves it, and the rows, as they were. The attention
//! layers' K/V rows are downloaded after the launch
//! (`catch_up_host_kv_from_metal`), so the device KV is a mirror the next
//! token can trust when its length agrees with the host's and rebuilds
//! from the host when it does not. Nothing a prefix restore, a rollback
//! or a host fallback does to the caches can leave the device holding
//! the authoritative copy of anything.

use frink_core::cache::KvCache;
use frink_metal::attn::{
    AttnMixer, Beside, DenseFfnMetal, DenseLayerMetal, LayerKv, MetalKvBuffers, ShortConvMixer,
    TokenMixer,
};
use frink_metal::glu::GluMetal;
use frink_metal::shortconv::ConvWindows;
use frink_metal::ssm_decode::{Mamba1Mixer, Mamba1Weights, Mamba2Mixer, Mamba2Weights};

use super::lm_head::FoldedLmHead;
use super::whole_run::run_act;
use super::{Decoder, ExpertBacking, LayerWeights};
use crate::layer_shapes::AttnShape;
use crate::mamba1::DtBcNorm;
use crate::shortconv::window_from_history;
use crate::ssm_block::SsmBlock;

/// The device half: every attention layer's KV mirror, in layer order,
/// and one window per conv layer.
pub(crate) struct HybridDeviceState {
    kvs: Vec<MetalKvBuffers>,
    /// The layer each of `kvs` mirrors.
    kv_layers: Vec<usize>,
    windows: Option<ConvWindows>,
}

/// What one layer is, for the stack.
#[derive(Clone, Copy)]
enum LayerKind {
    /// GQA, with this KV slot.
    Attn(usize),
    /// LFM2's short convolution, with this window.
    Conv(usize),
    /// A Mamba-1 block.
    Mamba1,
    /// A Mamba-2 block where attention would be.
    Mamba2,
    /// GQA with this KV slot and a Mamba-2 block beside it
    /// (`crate::beside_attention`).
    Parallel(usize),
    /// GQA with this KV slot and a short convolution with this window
    /// beside it.
    ParallelConv(usize, usize),
}

impl LayerKind {
    /// The KV slot, on a layer that attends.
    fn slot(self) -> Option<usize> {
        match self {
            LayerKind::Attn(s) | LayerKind::Parallel(s) | LayerKind::ParallelConv(s, _) => Some(s),
            _ => None,
        }
    }

    /// Whether the layer's cache carries a `RecurrentState` the stack
    /// advances in place.
    fn recurrent(self) -> bool {
        matches!(
            self,
            LayerKind::Mamba1 | LayerKind::Mamba2 | LayerKind::Parallel(_)
        )
    }
}

/// Which layer is which, for a model the stack serves whole.
struct HybridPlan {
    kinds: Vec<LayerKind>,
    /// Each KV slot's head count.
    n_kv_heads: Vec<usize>,
    n_conv: usize,
    l_cache: usize,
    act: GluMetal,
}

/// A short convolution as the stack takes it, on window `i`.
fn conv_mixer<'a>(
    c: &'a crate::shortconv::ShortConv,
    windows: &'a ConvWindows,
    i: usize,
) -> Option<ShortConvMixer<'a>> {
    Some(ShortConvMixer {
        in_proj: Decoder::metal_matvec_launch(&c.in_proj)?,
        taps: &c.conv,
        out_proj: Decoder::metal_matvec_launch(&c.out_proj)?,
        windows,
        window: i,
    })
}

/// What the stack handed back.
pub(super) enum HybridOut {
    /// The token's logits (or its argmax id), lm_head having run in the
    /// stack.
    Logits(Vec<f32>),
    /// The last hidden state, normed when the stack ran the final norm.
    Hidden { hidden: Vec<f32>, normed: bool },
}

impl Decoder {
    /// True once a decode token has been served by the hybrid stack: for
    /// tests that switch Metal on and must know the switch reached it,
    /// which logits alone cannot say (the host bodies agree with it).
    pub fn metal_hybrid_allocated(&self) -> bool {
        self.metal_hybrid
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_some()
    }

    /// Shortens the attention mirrors to the host caches' rows, as
    /// `cut_with_device` shortens the plain arena. A mirror longer than
    /// its host cache would be rebuilt whole on the next token anyway
    /// (its length disagrees); this keeps the rows a rollback did not
    /// touch.
    pub(super) fn rewind_metal_hybrid(&self, kv_caches: &[KvCache]) {
        let mut guard = self
            .metal_hybrid
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(state) = guard.as_mut() {
            for (mkv, &l) in state.kvs.iter_mut().zip(&state.kv_layers) {
                if let Some(cache) = kv_caches.get(l) {
                    // ROWS, as `cut_with_device`.
                    mkv.seq_len = mkv.seq_len.min(cache.rows());
                    mkv.host_rows_real = mkv.host_rows_real.min(mkv.seq_len);
                }
            }
        }
    }

    /// The layer's FFN as the stack takes it: `Some(None)` for a layer
    /// with none, `None` when it has one the stack cannot run.
    fn hybrid_ffn<'a>(
        &self,
        l: usize,
        layer: &'a LayerWeights,
    ) -> Option<Option<DenseFfnMetal<'a>>> {
        if self.config.layer_shape(l).ffn_dim == 0 {
            return Some(None);
        }
        if !Self::layer_supports_metal_dense_ffn(layer)
            // The stack applies it; only Quark's was held to libllama's Metal.
            || (layer.attn.post_ffn_norm.is_some() && !self.runs_whole())
        {
            return None;
        }
        let ExpertBacking::Resident(experts) = &layer.moe.experts else {
            return None;
        };
        let ex = experts.first()?;
        Some(Some(DenseFfnMetal {
            norm_w: layer.moe.norm_weight.rms_weights()?,
            gate: Self::metal_matvec_launch(&ex.gate)?,
            up: Self::metal_matvec_launch(&ex.up)?,
            down: Self::metal_matvec_launch(&ex.down)?,
        }))
    }

    /// `mamba-base.cpp:84-88`'s norms on dt, B and C as the device
    /// blocks take them (`frink_metal::ssm_decode::DtBcNormMetal`).
    pub(super) fn metal_dt_bc_norm<'a>(
        &self,
        m: &'a crate::mamba1::Mamba1,
    ) -> Option<frink_metal::ssm_decode::DtBcNormMetal<'a>> {
        let weights = match &m.dt_bc_norm {
            DtBcNorm::None => return None,
            DtBcNorm::Weightless => None,
            DtBcNorm::Weighted { dt, b, c } => Some((dt, b, c)),
        };
        Some(frink_metal::ssm_decode::DtBcNormMetal {
            weights,
            eps: self.config.rms_norm_eps,
        })
    }

    /// The score operands of a launch that makes Q on the device: the
    /// kernel puts the graph's scale where the graph has it, as
    /// [`Decoder::attn_score`] and `apply_attention_scale` do on the host.
    pub(super) fn metal_score(&self) -> frink_metal::attn::Score {
        use frink_metal::attn::Score;
        let softcap = self.config.attn_logit_softcap;
        let score = match (self.config.scales_query, self.config.attention_scale) {
            (true, scale) => Score::on_query(scale, softcap),
            (false, Some(kq_scale)) => Score::scaled(kq_scale, softcap),
            (false, None) => Score::per_head_width(softcap),
        };
        score.with_flash(self.config.attn_graph(1) == frink_core::attention::AttnGraph::Flash)
    }

    /// [`Self::metal_score`] of a launch that takes the host's Q, which
    /// `apply_attention_scale` has scaled where the graph does.
    pub(super) fn metal_score_of(
        &self,
        score: frink_core::attention::Score,
        head_dim: usize,
    ) -> frink_metal::attn::Score {
        frink_metal::attn::Score::scaled(score.kq_scale(head_dim), score.softcap)
            .with_flash(self.config.attn_graph(1) == frink_core::attention::AttnGraph::Flash)
    }

    /// `Some(())` when the layer's Mamba-2 block is one the stack runs:
    /// a Metal matvec for both projections, and no norm on the branch.
    fn hybrid_mamba2_ok(&self, layer: &LayerWeights) -> Option<()> {
        let Some(SsmBlock::Mamba2(m)) = layer.attn.ssm.as_ref() else {
            return None;
        };
        (layer.attn.post_attn_norm.is_none()
            && Self::metal_matvec_launch(&m.in_proj).is_some()
            && Self::metal_matvec_launch(&m.out_proj).is_some())
        .then_some(())
    }

    /// Whether this stack takes the model's decode steps when Metal is on.
    pub(super) fn metal_hybrid_serves(&self) -> bool {
        self.metal_hybrid_plan_when_on().is_some()
    }

    /// The plan, or `None` when any layer is something the stack does
    /// not serve. A model whose every layer attends is the plain dense
    /// stack's.
    fn metal_hybrid_plan(&self) -> Option<HybridPlan> {
        super::metal_eligibility::metal_attn_switched_on()
            .then(|| self.metal_hybrid_plan_when_on())
            .flatten()
    }

    /// [`Self::metal_hybrid_plan`] without the process's Metal switch:
    /// what the model itself decides.
    fn metal_hybrid_plan_when_on(&self) -> Option<HybridPlan> {
        // The factors of the residual adds are the stack's own operands
        // (`DenseLayerMetal::residual`).
        if !Self::metal_can_serve_scaled_layers(&self.config, self.lora_attached())
            || self.gpt_oss.is_some()
        {
            return None;
        }
        let act = self.config.model_ffn_act().and_then(run_act)?;
        let mut kinds = Vec::with_capacity(self.layers.len());
        let mut n_conv = 0usize;
        let mut n_kv_heads = Vec::new();
        let mut l_cache = None;
        // One width for every window of the launch.
        let mut conv_ok = |conv: &crate::shortconv::ShortConv| {
            (*l_cache.get_or_insert(conv.l_cache) == conv.l_cache
                && Self::metal_matvec_launch(&conv.in_proj).is_some()
                && Self::metal_matvec_launch(&conv.out_proj).is_some())
            .then_some(())
        };
        for (l, layer) in self.layers.iter().enumerate() {
            self.hybrid_ffn(l, layer)?;
            layer.attn.norm_weight.rms_weights()?;
            let shape = self.config.layer_shape(l);
            match shape.attention {
                AttnShape::ShortConv => {
                    conv_ok(layer.attn.shortconv.as_ref()?)?;
                    kinds.push(LayerKind::Conv(n_conv));
                    n_conv += 1;
                }
                AttnShape::Mamba1 => {
                    let Some(SsmBlock::Mamba1(m)) = layer.attn.ssm.as_ref() else {
                        return None;
                    };
                    if layer.attn.post_attn_norm.is_some()
                        || [&m.in_proj, &m.x_proj, &m.dt_proj, &m.out_proj]
                            .iter()
                            .any(|w| Self::metal_matvec_launch(w).is_none())
                    {
                        return None;
                    }
                    kinds.push(LayerKind::Mamba1);
                }
                AttnShape::Mamba2 => {
                    self.hybrid_mamba2_ok(layer)?;
                    kinds.push(LayerKind::Mamba2);
                }
                AttnShape::Gqa {
                    n_heads,
                    n_kv_heads: kv_heads,
                } => {
                    // `n_heads` is a launch argument; the K/V heads are
                    // the slot's.
                    if n_heads != self.config.n_heads
                        || !self.fused_attn_layer_ok_beside_ssm(
                            layer,
                            super::fused_view::FusedAttnCaps::METAL_HYBRID_STACK,
                        )
                        || Self::metal_matvec_launch(&layer.attn.q_proj).is_none()
                        || Self::metal_matvec_launch(&layer.attn.k_proj).is_none()
                        || Self::metal_matvec_launch(&layer.attn.v_proj).is_none()
                        || Self::metal_matvec_launch(&layer.attn.o_proj).is_none()
                    {
                        return None;
                    }
                    if let Some(anchor) = &layer.attn.value_anchor {
                        anchor.metal(Self::metal_matvec_launch)?;
                    }
                    let slot = n_kv_heads.len();
                    kinds.push(match (&layer.attn.ssm, &layer.attn.local_mix) {
                        (None, _) => LayerKind::Attn(slot),
                        (Some(SsmBlock::ShortConv(c)), Some(_)) => {
                            conv_ok(c)?;
                            n_conv += 1;
                            LayerKind::ParallelConv(slot, n_conv - 1)
                        }
                        (Some(_), None) => {
                            self.hybrid_mamba2_ok(layer)?;
                            LayerKind::Parallel(slot)
                        }
                        _ => return None,
                    });
                    n_kv_heads.push(kv_heads);
                }
                _ => return None,
            }
        }
        // As the norm after the FFN: layers with K/V head counts of their own.
        if !self.runs_whole() && n_kv_heads.windows(2).any(|w| w[0] != w[1]) {
            return None;
        }
        // Every layer plain attention is the plain dense stack's model.
        if kinds.iter().all(|k| matches!(k, LayerKind::Attn(_))) {
            return None;
        }
        Some(HybridPlan {
            kinds,
            n_kv_heads,
            n_conv,
            l_cache: l_cache.unwrap_or(0),
            act,
        })
    }

    /// The token through every layer in one submission. `hidden` is its
    /// embedding row as the host made it (scale and norm included, so
    /// the stack's input is exactly the host body's). `None` leaves the
    /// token to the host bodies with every cache untouched.
    pub(super) fn try_metal_hybrid_token(
        &self,
        hidden: &[f32],
        pos: usize,
        kv_caches: &mut [KvCache],
    ) -> Option<HybridOut> {
        let plan = self.metal_hybrid_plan()?;
        // Every cache at this position with every row it ever pushed:
        // an evicting window is the host body's to serve.
        if kv_caches.iter().zip(&plan.kinds).any(|(c, k)| {
            c.positions() != pos
                || (!matches!(k, LayerKind::Mamba1 | LayerKind::Mamba2) && c.rows() != pos)
        }) {
            return None;
        }
        let n = self.config.hidden_dim;
        let head_dim = self.config.head_dim;
        let mut guard = self
            .metal_hybrid
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let fits = guard.as_ref().is_some_and(|s| {
            s.kvs.len() == plan.n_kv_heads.len()
                && s.kvs.iter().all(|m| m.capacity() > pos)
                && match &s.windows {
                    None => plan.n_conv == 0,
                    Some(w) => w.fits(plan.n_conv, n, plan.l_cache),
                }
        });
        if !fits {
            let cap = (pos + 1).saturating_add(256).max(512);
            let mut kvs = Vec::with_capacity(plan.n_kv_heads.len());
            for &n_kv in &plan.n_kv_heads {
                kvs.push(MetalKvBuffers::with_capacity(n_kv, head_dim, cap).ok()?);
            }
            let windows = match plan.n_conv {
                0 => None,
                c => Some(ConvWindows::new(c, n, plan.l_cache).ok()?),
            };
            let kv_layers = plan
                .kinds
                .iter()
                .enumerate()
                .filter_map(|(l, k)| k.slot().map(|_| l))
                .collect();
            *guard = Some(HybridDeviceState {
                kvs,
                kv_layers,
                windows,
            });
        }
        let state = guard.as_mut().expect("just ensured");

        // Rebuild any attention mirror whose length is not the host's,
        // copy every conv layer's history in, and give every Mamba layer
        // its state (zeros on a sequence's first token, as `build_rs`).
        let mut mamba_states = Vec::new();
        for (l, kind) in plan.kinds.iter().enumerate() {
            let cache = &mut kv_caches[l];
            if kind.recurrent() {
                let block = self.layers[l].attn.ssm.as_ref()?;
                let rs = cache.recurrent.get_or_insert_with(|| block.zero_state());
                mamba_states.push((
                    (rs.conv.as_ptr(), rs.conv.alloc_bytes()),
                    (rs.ssm.as_ptr(), rs.ssm.alloc_bytes()),
                ));
            }
            if let Some(s) = kind.slot() {
                let m = &mut state.kvs[s];
                if !Self::arena_mirrors(m, cache) || m.seq_len != cache.rows() {
                    Self::upload_arena_layer(m, cache).ok()?;
                }
            }
            if let LayerKind::Conv(i) = *kind {
                let history = cache
                    .k_rows()
                    .as_f32()
                    .expect(super::recurrent_block::SHORT_CONV_HISTORY_IS_F32);
                let rows = cache.rows();
                let window = window_from_history(plan.l_cache - 1, n, rows, |r| {
                    &history[r * n..(r + 1) * n]
                });
                let windows = state.windows.as_mut().expect("a conv layer has windows");
                windows.history_mut(i).copy_from_slice(&window);
            }
            if let LayerKind::ParallelConv(_, i) = *kind {
                let windows = state.windows.as_mut().expect("a conv block has windows");
                match &cache.recurrent {
                    Some(rs) => windows.history_mut(i).copy_from_slice(&rs.conv),
                    None => windows.history_mut(i).fill(0.0),
                }
            }
        }

        let mut layers = Vec::with_capacity(self.layers.len());
        let mut states = mamba_states.into_iter();
        for (l, kind) in plan.kinds.iter().enumerate() {
            let layer = &self.layers[l];
            let attn = |s: usize| -> Option<AttnMixer<'_>> {
                Some(AttnMixer {
                    q: Self::metal_matvec_launch(&layer.attn.q_proj)?,
                    kv: LayerKv::Own {
                        k: Self::metal_matvec_launch(&layer.attn.k_proj)?,
                        v: Self::metal_matvec_launch(&layer.attn.v_proj)?,
                        slot: s,
                    },
                    o: Self::metal_matvec_launch(&layer.attn.o_proj)?,
                    // `beside_ssm`: a parallel layer's block is the
                    // stack's own (`TokenMixer::Parallel`).
                    extras: self.metal_attn_view_from(Self::fused_attn_extras_beside_ssm(
                        layer,
                        super::fused_view::FusedAttnCaps::METAL_HYBRID_STACK,
                    )?),
                    rope: self.metal_layer_rope(l),
                    window: self.config.layer_spec(l).sliding_window,
                    value_anchor: match &layer.attn.value_anchor {
                        None => None,
                        Some(a) => Some(a.metal(Self::metal_matvec_launch)?),
                    },
                })
            };
            let windows = state.windows.as_ref();
            let mixer = match *kind {
                LayerKind::Attn(s) => TokenMixer::Attention(attn(s)?),
                LayerKind::Conv(i) => {
                    TokenMixer::ShortConv(conv_mixer(layer.attn.shortconv.as_ref()?, windows?, i)?)
                }
                LayerKind::ParallelConv(s, i) => {
                    let Some(SsmBlock::ShortConv(c)) = layer.attn.ssm.as_ref() else {
                        return None;
                    };
                    let mix = layer.attn.local_mix.as_ref()?;
                    TokenMixer::Parallel(
                        attn(s)?,
                        Beside::ShortConv(conv_mixer(c, windows?, i)?, mix),
                    )
                }
                LayerKind::Mamba1 => {
                    let Some(SsmBlock::Mamba1(m)) = layer.attn.ssm.as_ref() else {
                        return None;
                    };
                    let (conv_state, ssm_state) = states.next()?;
                    let w = Mamba1Weights {
                        in_proj: Self::metal_matvec_launch(&m.in_proj)?,
                        conv1d: &m.conv1d,
                        conv_bias: &m.conv1d_bias,
                        d_conv: m.h.d_conv,
                        x_proj: Self::metal_matvec_launch(&m.x_proj)?,
                        dt_bc_norm: self.metal_dt_bc_norm(m),
                        dt_proj: Self::metal_matvec_launch(&m.dt_proj)?,
                        dt_bias: &m.dt_bias,
                        a: &m.a,
                        d: &m.d,
                        out_proj: Self::metal_matvec_launch(&m.out_proj)?,
                        d_inner: m.h.d_inner,
                        d_state: m.h.d_state,
                        dt_rank: m.h.dt_rank,
                    };
                    // SAFETY: both are this layer's `RecurrentState`
                    // buffers, page-aligned `AlignedF32`s of whole pages
                    // sized by these weights (`Mamba1::zero_state`). The
                    // caches they live in are borrowed `&mut` by this call
                    // and nothing else reads or writes them until the
                    // launch below, which waits for the GPU, returns.
                    TokenMixer::Mamba1(unsafe { Mamba1Mixer::new(w, conv_state, ssm_state) }?)
                }
                LayerKind::Mamba2 | LayerKind::Parallel(_) => {
                    let Some(SsmBlock::Mamba2(m)) = layer.attn.ssm.as_ref() else {
                        return None;
                    };
                    let (conv_state, ssm_state) = states.next()?;
                    let w = Mamba2Weights {
                        in_proj: Self::metal_matvec_launch(&m.in_proj)?,
                        conv1d: &m.conv1d,
                        conv_bias: &m.conv1d_bias,
                        d_conv: m.h.d_conv,
                        dt_bias: &m.dt_bias,
                        a: &m.a,
                        d: &m.d,
                        norm: m.norm.as_ref(),
                        norm_eps: self.config.rms_norm_eps,
                        out_proj: Self::metal_matvec_launch(&m.out_proj)?,
                        d_inner: m.h.d_inner,
                        d_state: m.h.d_state,
                        n_head: m.h.n_head,
                        n_group: m.h.n_group,
                    };
                    // SAFETY: as the Mamba-1 arm's (`Mamba2::zero_state`).
                    let block = unsafe { Mamba2Mixer::new(w, conv_state, ssm_state) }?;
                    match *kind {
                        LayerKind::Parallel(s) => {
                            TokenMixer::Parallel(attn(s)?, Beside::Mamba2(block))
                        }
                        _ => TokenMixer::Mamba2(block),
                    }
                }
            };
            layers.push(DenseLayerMetal {
                attn_norm_w: layer.attn.norm_weight.rms_weights()?,
                mixer,
                ffn: self.hybrid_ffn(l, layer)?,
                // `lfm3.cpp:178-181` norms the branch on BOTH kinds of
                // layer; `lfm2.cpp` creates no such tensor.
                post_attn_norm: layer.attn.post_attn_norm.as_ref(),
                post_ffn_norm: layer.attn.post_ffn_norm.as_ref(),
                per_layer: None,
                out_scale: None,
                streams: None,
                residual: self.config.metal_residual(l),
            });
        }

        // lm_head in the stack exactly when the dense stack would put it
        // there (`decoder::lm_head`).
        let greedy_gpu = frink_metal::attn::metal_greedy_argmax_active();
        let lm_head_launch = Self::metal_matvec_launch(&self.output_head);
        let folded = FoldedLmHead::permit(
            greedy_gpu,
            &self.final_norm,
            self.output_bias.as_deref(),
            lm_head_launch,
        );
        let final_norm_w = if folded.is_some() || lm_head_launch.is_some() {
            self.final_norm.rms_weights()
        } else {
            None
        };
        let out = frink_metal::attn::launch_decode_dense_stack(
            hidden,
            &layers,
            &mut state.kvs,
            self.config.n_heads,
            self.metal_rope(),
            pos,
            self.config.rms_norm_eps,
            final_norm_w,
            folded.as_ref().map(FoldedLmHead::launch),
            folded.as_ref().is_some_and(FoldedLmHead::argmax_only),
            None,
            plan.act,
            None,
            None,
        );
        drop(layers);
        let out = match out {
            Ok(out) => out,
            Err(e) => {
                eprintln!("frink: Metal hybrid stack failed, host fallback: {e}");
                return None;
            }
        };
        // The host takes back every row this token wrote; a Mamba
        // layer's state was advanced in place, and its cache counts the
        // position as `ssm_block` counts it.
        for (l, kind) in plan.kinds.iter().enumerate() {
            match *kind {
                LayerKind::Attn(s) | LayerKind::Parallel(s) => {
                    Self::catch_up_host_kv_from_metal(&mut state.kvs[s], &mut kv_caches[l])
                }
                LayerKind::ParallelConv(s, i) => {
                    Self::catch_up_host_kv_from_metal(&mut state.kvs[s], &mut kv_caches[l]);
                    let Some(SsmBlock::ShortConv(c)) = self.layers[l].attn.ssm.as_ref() else {
                        unreachable!("the plan's kind is the layer's");
                    };
                    let windows = state.windows.as_ref().expect("a conv block has windows");
                    let rs = &mut kv_caches[l].recurrent;
                    let rs = rs.get_or_insert_with(|| c.zero_state());
                    crate::shortconv::ShortConv::take_rows(rs, windows.newest(i));
                }
                LayerKind::Conv(i) => {
                    let windows = state.windows.as_ref().expect("a conv layer has windows");
                    kv_caches[l]
                        .push(windows.newest(i), &[])
                        .expect("unbounded/planned KvCache growth is infallible");
                }
                LayerKind::Mamba1 | LayerKind::Mamba2 => kv_caches[l]
                    .advance_len(1)
                    .expect("unbounded/planned KvCache growth is infallible"),
            }
        }
        Some(match folded {
            Some(f) => HybridOut::Logits(f.interpret(
                out,
                self.output_head.rows(),
                self.config.final_logit_softcap,
                self.config.logit_multiplier,
                self.output_pad,
            )),
            None => HybridOut::Hidden {
                hidden: out,
                normed: final_norm_w.is_some(),
            },
        })
    }
}
