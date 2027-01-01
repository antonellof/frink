//! Gemma-4 dedicated text engine (E2B / E4B-style GGUF), which Gemma 3n
//! runs on too: its residual streams and what else it has of its own are
//! [`crate::models::gemma3n`].
//!
//! Distinct from generic Gemma-2/3 [`crate::decoder::Decoder`]:
//! - per-layer token embeddings (`per_layer_token_embd` + proj)
//! - shared KV layers (`attention.shared_kv_layers`)
//! - SWA vs full layers with different head dims (`key_length` /
//!   `key_length_swa`) and a bool SWA pattern array
//!
//! Graph mirrors `.scratch/llama.cpp/src/models/gemma4.cpp`.

use frink_core::attention::AttnGraph;
use frink_core::attention::{
    apply_rope, apply_rope_with_freq_factors, causal_gqa_attention_row, FlashAttn, Score,
};
use frink_core::cache::KvCache;
use frink_core::ggml_gelu::vec_gelu;
use frink_core::kv_store::KvRows;
use frink_core::matmul::{geglu, rms_norm, rms_norm_per_head, softcap_inplace};
use frink_core::weight_matrix::WeightMatrix;

use crate::engine::Engine;
use crate::models::gemma3n::{self, LayerStreams, Streams};

/// Architectures served by this engine. `gemma3n` is Gemma 4's layers
/// between four residual streams ([`crate::models::gemma3n`]).
/// `gemma4-assistant` has its layers
/// and no K/V of its own: it drafts for one of these
/// ([`crate::models::gemma4_assistant`]).
pub const GEMMA4_ARCHES: &[&str] = &["gemma4", crate::models::gemma3n::GEMMA3N_ARCH];

/// Hyperparameters from `{arch}.*` GGUF metadata.
#[derive(Debug, Clone)]
pub struct Gemma4Hparams {
    pub arch: String,
    pub n_layer: usize,
    pub hidden_dim: usize,
    /// Per-layer FFN intermediate sizes (`feed_forward_length` array or scalar).
    pub ffn_dims: Vec<usize>,
    pub n_heads: usize,
    /// K/V heads of each layer (`head_count_kv`, one number or one a
    /// layer); length == `n_layer`.
    pub n_kv_heads: Vec<usize>,
    pub head_dim_full: usize,
    pub head_dim_swa: usize,
    /// RoPE width of a full layer (llama.cpp `n_rot_full`, GGUF
    /// `rope.dimension_count`): channels `[rot_dim_full, head_dim_full)`
    /// pass through unrotated.
    pub rot_dim_full: usize,
    /// RoPE width of a sliding layer (`n_rot_swa`,
    /// `rope.dimension_count_swa`, defaulting to `rot_dim_full`).
    pub rot_dim_swa: usize,
    pub sliding_window: usize,
    /// `true` = SWA layer; length == `n_layer`.
    pub is_swa: Vec<bool>,
    /// First this many layers own a KV cache; later layers reuse.
    pub n_layer_kv_from_start: usize,
    pub embd_per_layer: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub rope_theta_swa: f32,
    pub final_logit_softcap: Option<f32>,
    /// Attention score scale passed to the kernel (Gemma-4: 1.0).
    pub attention_scale: f32,
}

impl Gemma4Hparams {
    /// The family of the model, for what a user reads.
    pub fn family(&self) -> &'static str {
        match self.arch.as_str() {
            gemma3n::GEMMA3N_ARCH => "Gemma 3n",
            _ => "Gemma-4",
        }
    }

    pub fn is_swa_layer(&self, il: usize) -> bool {
        self.is_swa.get(il).copied().unwrap_or(false)
    }

    pub fn kv_heads(&self, il: usize) -> usize {
        self.n_kv_heads[il]
    }

    pub fn head_dim(&self, il: usize) -> usize {
        if self.is_swa_layer(il) {
            self.head_dim_swa
        } else {
            self.head_dim_full
        }
    }

    /// llama.cpp `hparams.n_rot(il)`: the leading channels of each
    /// head that `ggml_rope_ext` rotates on layer `il`.
    pub fn rot_dim(&self, il: usize) -> usize {
        if self.is_swa_layer(il) {
            self.rot_dim_swa
        } else {
            self.rot_dim_full
        }
    }

    pub fn has_kv(&self, il: usize) -> bool {
        il < self.n_layer_kv_from_start
    }

    /// Layer whose KV cache is reused when `!has_kv(il)` (llama.cpp GEMMA4 reuse).
    pub fn kv_reuse_layer(&self, il: usize) -> usize {
        debug_assert!(!self.has_kv(il));
        self.n_layer_kv_from_start - if self.is_swa_layer(il) { 2 } else { 1 }
    }

    pub fn rope_theta_for(&self, il: usize) -> f32 {
        if self.is_swa_layer(il) {
            self.rope_theta_swa
        } else {
            self.rope_theta
        }
    }

    pub fn ffn_dim(&self, il: usize) -> usize {
        self.ffn_dims
            .get(il)
            .copied()
            .unwrap_or_else(|| *self.ffn_dims.last().unwrap_or(&self.hidden_dim))
    }

    /// Whose cache layer `il` reads: its own, or the one it shares.
    pub fn kv_slot(&self, il: usize) -> usize {
        if self.has_kv(il) {
            il
        } else {
            self.kv_reuse_layer(il)
        }
    }

    /// `ggml_rope_ext` (NeoX) on each of the `n` heads of every row in `x`,
    /// row `b` at `pos + b`, for layer `il`: the first [`Self::rot_dim`] channels rotate, the rest pass
    /// through (`gemma4.cpp`, `n_rot_l`). Full layers divide by
    /// `rope_freqs`, of which ggml reads the first `n_rot/2` bands.
    fn rope_heads(
        &self,
        rope_freqs: Option<&[f32]>,
        x: &mut [f32],
        n: usize,
        il: usize,
        pos: usize,
    ) {
        let head_dim = self.head_dim(il);
        let rot = self.rot_dim(il);
        let theta = self.rope_theta_for(il);
        let freq = rope_freqs
            .filter(|_| !self.is_swa_layer(il))
            .map(|f| &f[..rot / 2]);
        for (h, head) in x.chunks_exact_mut(head_dim).enumerate() {
            let (slice, pos) = (&mut head[..rot], pos + h / n);
            match freq {
                Some(f) => apply_rope_with_freq_factors(slice, pos, theta, f),
                None => apply_rope(slice, pos, theta),
            }
        }
    }

    /// `build_attn(..., hparams.f_attention_scale, il)` of one query over
    /// `k` and `v`, of which a windowed layer sees the last `window` rows.
    pub(crate) fn attend(
        &self,
        il: usize,
        q: &[f32],
        (k, v): (KvRows<'_>, KvRows<'_>),
        window: Option<usize>,
        graph: AttnGraph,
    ) -> Vec<f32> {
        let head_dim = self.head_dim(il);
        let rows = k.len() / (self.kv_heads(il) * head_dim);
        causal_gqa_attention_row(
            q,
            k,
            v,
            self.n_heads,
            self.kv_heads(il),
            head_dim,
            head_dim,
            rows,
            window,
            None,
            Score::scaled(self.attention_scale, None),
            None,
            graph,
        )
    }
}

pub struct Gemma4AttnWeights {
    pub q_proj: WeightMatrix,
    pub k_proj: Option<WeightMatrix>,
    pub v_proj: Option<WeightMatrix>,
    pub o_proj: WeightMatrix,
    pub q_norm: std::sync::Arc<[f32]>,
    pub k_norm: Option<std::sync::Arc<[f32]>>,
    pub post_attn_norm: std::sync::Arc<[f32]>,
}

pub struct Gemma4LayerWeights {
    pub attn_norm: std::sync::Arc<[f32]>,
    pub attn: Gemma4AttnWeights,
    pub ffn_norm: std::sync::Arc<[f32]>,
    pub ffn_gate: WeightMatrix,
    pub ffn_up: WeightMatrix,
    pub ffn_down: WeightMatrix,
    pub ffn_post_norm: std::sync::Arc<[f32]>,
    pub per_layer_inp_gate: Option<WeightMatrix>,
    pub per_layer_proj: Option<WeightMatrix>,
    pub per_layer_post_norm: Option<std::sync::Arc<[f32]>>,
    pub out_scale: Option<f32>,
    /// What Gemma 3n's layers have beside these.
    pub(crate) streams: Option<LayerStreams>,
}

/// Every `weight.len()` floats of `rows` through [`rms_norm`].
pub(crate) fn norm_rows(rows: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    rms_norm_per_head(rows, weight, weight.len(), eps)
}

pub(crate) fn add_rows(to: &mut [f32], from: &[f32]) {
    for (a, b) in to.iter_mut().zip(from) {
        *a += b;
    }
}

/// The halves of a layer on either side of its attention, which the
/// drafter's layers and the embedding model's have too. Each takes any
/// number of rows, the first at `pos`.
impl Gemma4LayerWeights {
    /// The normed input, and its queries normed and rotated.
    pub(crate) fn queries(
        &self,
        hp: &Gemma4Hparams,
        rope_freqs: Option<&[f32]>,
        hidden: &[f32],
        il: usize,
        pos: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let attn_in = norm_rows(hidden, &self.attn_norm, hp.rms_norm_eps);
        let q = self.attn.q_proj.apply_rows(&attn_in);
        let mut q = rms_norm_per_head(&q, &self.attn.q_norm, hp.head_dim(il), hp.rms_norm_eps);
        hp.rope_heads(rope_freqs, &mut q, hp.n_heads, il, pos);
        (attn_in, q)
    }

    /// The keys and values of the normed input, of a layer that has its own.
    pub(crate) fn keys_values(
        &self,
        hp: &Gemma4Hparams,
        rope_freqs: Option<&[f32]>,
        attn_in: &[f32],
        il: usize,
        pos: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let head_dim = hp.head_dim(il);
        let (Some(k_proj), Some(k_norm)) = (&self.attn.k_proj, &self.attn.k_norm) else {
            panic!("layer {il} owns a cache, so the loader gave it attn_k and its norm");
        };
        let k_raw = k_proj.apply_rows(attn_in);
        let mut k = rms_norm_per_head(&k_raw, k_norm, head_dim, hp.rms_norm_eps);
        hp.rope_heads(rope_freqs, &mut k, hp.kv_heads(il), il, pos);
        // Without `attn_v`, V is K's projection before K's norm
        // and RoPE (`gemma4.cpp`: `Vcur = Kcur` ahead of both).
        let v = match &self.attn.v_proj {
            Some(v_proj) => v_proj.apply_rows(attn_in),
            None => k_raw,
        };
        // ggml_rms_norm without weight on V
        let v = norm_rows(&v, &vec![1.0; head_dim], hp.rms_norm_eps);
        (k, v)
    }

    /// From the attention's answer to the residual after the feed-forward.
    pub(crate) fn after_attention(
        &self,
        hp: &Gemma4Hparams,
        hidden: Vec<f32>,
        attn_out: &[f32],
    ) -> Vec<f32> {
        let cur = self.add_attention(hp, hidden, attn_out);
        self.add_feed_forward(hp, cur, |_| ())
    }

    /// The residual after the attention.
    pub(crate) fn add_attention(
        &self,
        hp: &Gemma4Hparams,
        hidden: Vec<f32>,
        attn_out: &[f32],
    ) -> Vec<f32> {
        let attn_proj = self.attn.o_proj.apply_rows(attn_out);
        let mut cur = hidden;
        add_rows(
            &mut cur,
            &norm_rows(&attn_proj, &self.attn.post_attn_norm, hp.rms_norm_eps),
        );
        cur
    }

    /// The residual after the feed-forward, whose gate products pass
    /// through `sparsify` ahead of their GELU.
    pub(crate) fn add_feed_forward(
        &self,
        hp: &Gemma4Hparams,
        mut cur: Vec<f32>,
        sparsify: impl Fn(&mut [f32]),
    ) -> Vec<f32> {
        let ffn_in = norm_rows(&cur, &self.ffn_norm, hp.rms_norm_eps);
        let mut gate = self.ffn_gate.apply_rows(&ffn_in);
        sparsify(&mut gate);
        let up = self.ffn_up.apply_rows(&ffn_in);
        let ffn_out = self.ffn_down.apply_rows(&geglu(&gate, &up));
        add_rows(
            &mut cur,
            &norm_rows(&ffn_out, &self.ffn_post_norm, hp.rms_norm_eps),
        );
        cur
    }

    /// The per-layer embedding's residual, `input` being this layer's
    /// share of it for each row, where the layer has the three tensors.
    pub(crate) fn add_per_layer(&self, hp: &Gemma4Hparams, cur: &mut [f32], input: &[f32]) {
        if let Some(pe) = self.per_layer(hp, cur, input) {
            add_rows(cur, &pe);
        }
    }

    /// What `cur` opens of `input`, projected and normed.
    pub(crate) fn per_layer(
        &self,
        hp: &Gemma4Hparams,
        cur: &[f32],
        input: &[f32],
    ) -> Option<Vec<f32>> {
        let (gate, proj, norm) = (
            self.per_layer_inp_gate.as_ref()?,
            self.per_layer_proj.as_ref()?,
            self.per_layer_post_norm.as_ref()?,
        );
        let pe = proj.apply_rows(&per_layer_gate(gate.apply_rows(cur), input));
        Some(norm_rows(&pe, norm, hp.rms_norm_eps))
    }

    /// `layer_output_scale`, the last thing a layer does.
    pub(crate) fn scale_output(&self, cur: &mut [f32]) {
        if let Some(s) = self.out_scale {
            for x in cur.iter_mut() {
                *x *= s;
            }
        }
    }
}

pub struct Gemma4Weights {
    pub token_embd: WeightMatrix,
    pub per_layer_token_embd: Option<WeightMatrix>,
    pub per_layer_model_proj: Option<WeightMatrix>,
    pub per_layer_proj_norm: Option<std::sync::Arc<[f32]>>,
    pub layers: Vec<Gemma4LayerWeights>,
    pub output_norm: std::sync::Arc<[f32]>,
    pub output_head: WeightMatrix,
    /// Full-attn RoPE frequency factors (`rope_freqs.weight`), length `head_dim_full/2`.
    pub rope_freqs: Option<Vec<f32>>,
    /// The way in and out of Gemma 3n's residual streams.
    pub(crate) streams: Option<Streams>,
}

/// `gelu(inp_gate(x)) * per_layer_input` (`gemma4.cpp`, `ggml_gelu` then
/// `ggml_mul`), the GELU from ggml's table.
fn per_layer_gate(mut gate: Vec<f32>, input: &[f32]) -> Vec<f32> {
    vec_gelu(&mut gate);
    for (g, x) in gate.iter_mut().zip(input) {
        *g *= x;
    }
    gate
}

pub struct Gemma4Engine {
    pub weights: Gemma4Weights,
    pub hp: Gemma4Hparams,
    /// What the host body's K/V caches store their rows as: a RUN
    /// choice, set by the caller from `--ctk` and the backend through
    /// `kv_budget::host_kv_dtype`, exactly as `ModelConfig::kv_dtype` is
    /// for the generic decoder. The loader starts it at llama.cpp's f16.
    ///
    /// The body used to build f32 caches whatever `--ctk` said, which
    /// ADR 0009 names as a deviation from llama.cpp, while the Metal
    /// stacks it hands rows to and from stored f16 (#634).
    pub kv_dtype: frink_core::kv_store::KvDtype,
    /// `-fa`, `auto` by default (`frink_core::attention::FlashAttn`).
    pub flash_attn: FlashAttn,
    /// What the Metal stacks read that the file does not hold as such:
    /// the Q norm with the attention scale folded in, and V's weightless
    /// norm spelled as ones. Built on first use. See `crate::gemma4_metal`.
    #[cfg(feature = "metal")]
    pub(crate) device_aux: std::sync::OnceLock<crate::gemma4_metal::DeviceAux>,
}

pub struct Gemma4DecodeState {
    /// One cache per layer that `has_kv`; indexed by layer id (holes for shared layers).
    ///
    /// While the Metal stacks serve this state the device holds the KV
    /// and these advance by placeholder rows, so their position counts
    /// stay true; `crate::gemma4_metal` downloads the real rows before
    /// the host body reads them again. Until then `k_rows`, `v_rows` and a
    /// `truncate` among them refuse. To roll back, give the engine the
    /// earlier position.
    pub kv: Vec<Option<KvCache>>,
    #[cfg(feature = "metal")]
    pub(crate) metal: crate::gemma4_metal::Gemma4MetalState,
}

/// The three constants of the per-layer-embedding prologue, from one
/// place for the host body and the Metal one (`gemma4.cpp`
/// `project_per_layer_inputs`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct PleScales {
    /// On the token's `per_layer_token_embd` row: `sqrt(n_embd_per_layer)`.
    pub(crate) tok: f32,
    /// On `per_layer_model_proj · h`: `1 / sqrt(n_embd)`.
    pub(crate) proj: f32,
    /// On the sum of the two: `1 / sqrt(2)`.
    pub(crate) input: f32,
}

impl Gemma4Engine {
    /// See [`crate::decoder::Decoder::probe_kernels`]. Called at the end
    /// of loading, before the registry is sealed.
    ///
    /// On Metal the whole model runs on the fused dense stacks
    /// (`crate::gemma4_metal`): a prompt is one command buffer per chunk
    /// through the batched GEMMs and a token is one command buffer. On
    /// every other backend there is no batched path, so a 512-token
    /// prefill is 512 sequential single-token passes; the registry
    /// records that as a missing engine capability rather than leaving
    /// it to be rediscovered from a benchmark.
    pub fn probe_kernels(&self) {
        use frink_core::kernel_registry as reg;

        if !reg::enabled() {
            return;
        }
        let w = &self.weights;
        w.token_embd.probe_kernels("token_embd");
        w.output_head.probe_kernels("output_head");
        if let Some(m) = &w.per_layer_token_embd {
            m.probe_kernels("per_layer_token_embd");
        }
        if let Some(m) = &w.per_layer_model_proj {
            m.probe_kernels("per_layer_model_proj");
        }
        let streams = w.streams.iter().flat_map(Streams::matrices);
        let of_layers = w.layers.iter().filter_map(|l| l.streams.as_ref());
        for (m, role) in streams.chain(of_layers.flat_map(LayerStreams::matrices)) {
            m.probe_kernels(role);
        }
        for layer in &w.layers {
            layer.attn.q_proj.probe_kernels("attn_q");
            if let Some(m) = &layer.attn.k_proj {
                m.probe_kernels("attn_k");
            }
            if let Some(m) = &layer.attn.v_proj {
                m.probe_kernels("attn_v");
            }
            layer.attn.o_proj.probe_kernels("attn_o");
            layer.ffn_gate.probe_kernels("ffn_gate");
            layer.ffn_up.probe_kernels("ffn_up");
            layer.ffn_down.probe_kernels("ffn_down");
            if let Some(m) = &layer.per_layer_inp_gate {
                m.probe_kernels("per_layer_inp_gate");
            }
            if let Some(m) = &layer.per_layer_proj {
                m.probe_kernels("per_layer_proj");
            }
        }
        reg::record_build(
            reg::Lookup::new(
                frink_core::weight_matrix::active_backend(),
                reg::op::ENGINE_PREFILL_BATCH,
                None,
            )
            .with_role("gemma4_engine"),
            if self.batched_prefill_here() {
                reg::Outcome::Hit
            } else {
                reg::Outcome::slow_path("sequential forward_token (batch=1 matvec per projection)")
            },
        );
    }

    /// Does [`Engine::prefill`] batch on the backend this process runs?
    pub(crate) fn batched_prefill_here(&self) -> bool {
        #[cfg(feature = "metal")]
        if frink_core::weight_matrix::active_backend()
            == frink_core::kernel_registry::Backend::Metal
        {
            return !self.has_streams() && self.metal_stacks_cover();
        }
        false
    }

    /// Whether this is Gemma 3n, whose layers the Metal stacks have not.
    pub(crate) fn has_streams(&self) -> bool {
        self.weights.streams.is_some()
    }

    /// Where a request started now would run.
    fn placement(&self) -> crate::engine::Placement {
        #[cfg(feature = "metal")]
        if self.batched_prefill_here() {
            return crate::engine::Placement::whole();
        }
        crate::engine::Placement::products()
    }

    pub fn new_state(&self) -> Gemma4DecodeState {
        let kv = (0..self.hp.n_layer)
            .map(|il| {
                if self.hp.has_kv(il) {
                    let hd = self.hp.head_dim(il);
                    Some(KvCache::new(self.hp.kv_heads(il), hd).with_dtype(self.kv_dtype))
                } else {
                    None
                }
            })
            .collect();
        Gemma4DecodeState {
            kv,
            #[cfg(feature = "metal")]
            metal: Default::default(),
        }
    }

    /// The token's embedding row, scaled by `sqrt(n_embd)`
    /// (`build_inp_embd(tok_embd, sqrtf(n_embd))`).
    pub(crate) fn embed_scaled(&self, token_id: usize) -> Vec<f32> {
        let mut hidden = self.weights.token_embd.dequant_row(token_id);
        let emb_scale = (self.hp.hidden_dim as f32).sqrt();
        for x in hidden.iter_mut() {
            *x *= emb_scale;
        }
        hidden
    }

    pub(crate) fn ple_scales(&self) -> PleScales {
        PleScales {
            tok: (self.hp.embd_per_layer as f32).sqrt(),
            proj: 1.0 / (self.hp.hidden_dim as f32).sqrt(),
            input: 1.0 / 2f32.sqrt(),
        }
    }

    /// The token's `per_layer_token_embd` row times its scale:
    /// `[n_layer * n]`, layer-major chunks of `n`. `None` without PLE.
    pub(crate) fn per_layer_token_row(&self, token_id: usize) -> Option<Vec<f32>> {
        let pl_embd = self.weights.per_layer_token_embd.as_ref()?;
        let scale_tok = self.ple_scales().tok;
        let mut per_tok = pl_embd.dequant_row(token_id);
        for x in per_tok.iter_mut() {
            *x *= scale_tok;
        }
        Some(per_tok)
    }

    fn project_per_layer_inputs(&self, token_id: usize, hidden: &[f32]) -> Option<Vec<Vec<f32>>> {
        let pl_proj = self.weights.per_layer_model_proj.as_ref()?;
        let pl_norm = self.weights.per_layer_proj_norm.as_ref()?;
        let n = self.hp.embd_per_layer;
        let n_layer = self.hp.n_layer;
        let scales = self.ple_scales();
        let per_tok = self.per_layer_token_row(token_id)?;
        // per_tok: [n_layer * n] contiguous as layer-major chunks of n
        let proj_scale = scales.proj;
        let mut from_model = pl_proj.apply(hidden);
        for x in from_model.iter_mut() {
            *x *= proj_scale;
        }
        // from_model: [n_layer * n]
        let mut out = Vec::with_capacity(n_layer);
        let input_scale = scales.input;
        for il in 0..n_layer {
            let start = il * n;
            let mut chunk: Vec<f32> = from_model[start..start + n].to_vec();
            chunk = rms_norm(&chunk, pl_norm, self.hp.rms_norm_eps);
            for (c, t) in chunk.iter_mut().zip(per_tok[start..start + n].iter()) {
                *c = (*c + *t) * input_scale;
            }
            out.push(chunk);
        }
        Some(out)
    }

    /// The host body: the reference every device path is checked
    /// against, and what serves a token no device path takes.
    pub(crate) fn forward_token_host(
        &self,
        token_id: usize,
        pos: usize,
        state: &mut Gemma4DecodeState,
    ) -> Vec<f32> {
        self.logits_host(&self.final_row_host(token_id, pos, state))
    }

    /// The target's vocabulary after a row of [`Self::final_row_host`].
    pub(crate) fn logits_host(&self, row: &[f32]) -> Vec<f32> {
        let mut logits = self.weights.output_head.apply(row);
        if let Some(sc) = self.hp.final_logit_softcap {
            softcap_inplace(&mut logits, sc);
        }
        logits
    }

    /// One token through every layer and the final norm: what the output
    /// head reads, and a drafter (`t_h_nextn`, `gemma4.cpp:497-501`).
    pub(crate) fn final_row_host(
        &self,
        token_id: usize,
        pos: usize,
        state: &mut Gemma4DecodeState,
    ) -> Vec<f32> {
        let hp = &self.hp;
        let mut hidden = self.embed_scaled(token_id);
        let per_layer_in = self.project_per_layer_inputs(token_id, &hidden);
        let input = |il: usize| per_layer_in.as_ref().map(|each| each[il].as_slice());

        if let Some(streams) = &self.weights.streams {
            let mut rows = streams.open(&hidden);
            for (il, layer) in self.weights.layers.iter().enumerate() {
                let attend = |x: &[f32]| self.attend_host(il, x, pos, state);
                gemma3n::layer_forward(hp, layer, il, &mut rows, input(il), attend);
            }
            hidden = streams.close(&rows);
        } else {
            for (il, layer) in self.weights.layers.iter().enumerate() {
                let (_, attn_out) = self.attend_host(il, &hidden, pos, state);
                let mut cur = layer.after_attention(hp, hidden, &attn_out);
                if let Some(input) = input(il) {
                    layer.add_per_layer(hp, &mut cur, input);
                }
                layer.scale_output(&mut cur);
                hidden = cur;
            }
        }
        rms_norm(&hidden, &self.weights.output_norm, hp.rms_norm_eps)
    }

    /// Layer `il`'s attention of the row `hidden` at `pos`, after its keys
    /// and values joined the cache of a layer that has its own: the normed
    /// input, and the answer ahead of its output projection.
    fn attend_host(
        &self,
        il: usize,
        hidden: &[f32],
        pos: usize,
        state: &mut Gemma4DecodeState,
    ) -> (Vec<f32>, Vec<f32>) {
        let (hp, layer) = (&self.hp, &self.weights.layers[il]);
        let rope_freqs = self.weights.rope_freqs.as_deref();
        let graph = self.flash_attn.graph(false, self.kv_dtype.into(), 1);
        let head_dim = hp.head_dim(il);
        let (attn_in, q) = layer.queries(hp, rope_freqs, hidden, il, pos);

        if hp.has_kv(il) {
            let (k, v) = layer.keys_values(hp, rope_freqs, &attn_in, il, pos);
            let cache = state.kv[il].as_mut().expect("kv slot");
            cache
                .push(&k, &v)
                .expect("unbounded KvCache growth is infallible");
        }
        let slot = hp.kv_slot(il);
        let cache = state.kv[slot]
            .as_ref()
            .expect("reuse kv layer missing cache");
        // Shared-KV layers may have a different head_dim than the
        // reused cache (SWA vs full). Attention only works when dims match.
        assert_eq!(
            cache.head_dim, head_dim,
            "gemma4 shared-KV reuse head_dim mismatch layer {il} -> {slot}"
        );
        let window = hp.is_swa_layer(il).then_some(hp.sliding_window);
        let rows = (cache.k_rows(), cache.v_rows());
        let attn_out = hp.attend(il, &q, rows, window, graph);
        (attn_in, attn_out)
    }
}

impl Engine for Gemma4Engine {
    type State = Gemma4DecodeState;

    fn new_state(&self) -> Gemma4DecodeState {
        Gemma4Engine::new_state(self)
    }

    fn vocab_size(&self) -> usize {
        self.weights.output_head.rows()
    }

    fn expert_map(&self) -> crate::ExpertMap {
        crate::ExpertMap::none(self.placement())
    }

    fn forward_token_on_worker(
        &self,
        token_id: usize,
        pos: usize,
        state: &mut Self::State,
    ) -> Vec<f32> {
        #[cfg(feature = "metal")]
        if !self.has_streams() {
            if let Some(logits) = self.forward_token_metal(token_id, pos, state) {
                return logits;
            }
        }
        self.forward_token_host(token_id, pos, state)
    }

    /// Batched on Metal (`crate::gemma4_metal`), one token at a time
    /// everywhere else.
    fn prefill(&self, tokens: &[usize], start_pos: usize, state: &mut Self::State) -> Vec<f32> {
        #[cfg(feature = "metal")]
        let (done, mut last) = if self.has_streams() {
            (0, Vec::new())
        } else {
            self.prefill_metal(tokens, start_pos, state)
        };
        #[cfg(not(feature = "metal"))]
        let (done, mut last) = (0usize, Vec::new());
        for (i, &tok) in tokens.iter().enumerate().skip(done) {
            last = self.forward_token(tok, start_pos + i, state);
        }
        last
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ggml's table and not the formula, value for value.
    ///
    /// Sabotage: `frink_core::matmul::gelu` in place of `vec_gelu`.
    #[test]
    fn the_per_layer_gate_is_ggmls_table() {
        let table = frink_core::ggml_gelu::GeluTable::host();
        let gate = [1.2345, -0.777, 2.3456, 0.3333, -11.0, 12.5];
        let input = [0.5, -2.0, 3.0, 1.5, 4.0, 0.25];
        let product = |gelu: &dyn Fn(f32) -> f32| -> Vec<f32> {
            gate.iter().zip(input).map(|(&g, x)| gelu(g) * x).collect()
        };
        let want = product(&|g| table.at(g));
        assert_ne!(want, product(&frink_core::matmul::gelu));
        assert_eq!(per_layer_gate(gate.to_vec(), &input), want);
    }

    fn sample_hp() -> Gemma4Hparams {
        // E2B-like: 10 layers, shared_kv=4 → n_kv_from_start=6; SWA pattern 4+1
        let n_layer = 10;
        let mut is_swa = Vec::new();
        for i in 0..n_layer {
            is_swa.push((i + 1) % 5 != 0);
        }
        Gemma4Hparams {
            arch: "gemma4".into(),
            n_layer,
            hidden_dim: 64,
            ffn_dims: vec![128; n_layer],
            n_heads: 4,
            n_kv_heads: vec![1; n_layer],
            head_dim_full: 32,
            head_dim_swa: 16,
            rot_dim_full: 32,
            rot_dim_swa: 16,
            sliding_window: 8,
            is_swa,
            n_layer_kv_from_start: 6,
            embd_per_layer: 8,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            rope_theta_swa: 10_000.0,
            final_logit_softcap: Some(30.0),
            attention_scale: 1.0,
        }
    }

    #[test]
    fn layer_routing_swa_and_shared_kv() {
        let hp = sample_hp();
        assert!(hp.is_swa_layer(0));
        assert!(!hp.is_swa_layer(4));
        assert_eq!(hp.head_dim(0), 16);
        assert_eq!(hp.head_dim(4), 32);
        assert!(hp.has_kv(5));
        assert!(!hp.has_kv(6));
        // layer 6 SWA → reuse 6-2=4; layer 9 full → reuse 6-1=5
        assert_eq!(hp.kv_reuse_layer(6), 4);
        assert_eq!(hp.kv_reuse_layer(9), 5);
        assert_eq!(hp.rope_theta_for(0), 10_000.0);
        assert_eq!(hp.rope_theta_for(4), 1_000_000.0);
    }
}
