//! The engine of a model that is latent attention, with an indexer or
//! without, on some layers delta attention instead, or grouped-query
//! attention throughout: pre-norm residual blocks, dense feed-forwards
//! first and routed ones after. An architecture's own file reads its header
//! into a [`Header`]; [`load`] and everything after are shared.

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;

use frink_core::attention::{AttnGraph, FlashAttn};
use frink_core::kernel_registry as reg;
use frink_core::kv_store::KvDtype;
use frink_core::matmul::{rms_norm, softcap_inplace};
use frink_core::weight_matrix::WeightMatrix;
use frink_gguf::ShardedGguf;
use frink_moe::GluAct;

use super::attn::{Batch, Choice, LayerCache, Reads};
use super::load::{load_attn, load_grouped, AttnDims, GroupedDims, IndexDims};
use super::looped::{visit, Began, LoopRange, Looped, Visit};
use super::mixer::{DeltaLayers, Held, Mixer};
use super::residual::{mix, Residual};
use super::streams::{Back, StreamDims, Streams};
use crate::decoder::{MoeWeights, StepFailed};
use crate::delta_attn::Kda;
use crate::engine::{Engine, ExpertMap, Placement};
use crate::engram::load::{load_engram, EngramHeader};
use crate::engram::{Engram, Found, History};
use crate::loader::routed_experts::{GateAhead, RoutedExperts};
use crate::loader::LoadError;
use crate::models::deepseek4::graph::{mul_mat, walk, BatchExec, N_UBATCH};
use crate::models::deepseek4::load::{load_dense, load_moe, MoeShape, Reader};
use crate::models::deepseek4::moe::{Ffn, Routing, Selection};
use crate::mtp_blocks::{note_mtp_blocks_skipped, TrunkLayers};
use crate::required_tensors::{load_output_head, output_head};

/// The sizes the walk needs.
#[derive(Debug, Clone)]
pub struct MlaDsaHparams {
    /// `general.architecture`.
    pub arch: &'static str,
    /// The family, for a person.
    pub name: &'static str,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub rms_eps: f32,
    pub n_expert: usize,
    /// `final_logit_softcapping`, where the graph has one.
    pub logit_cap: Option<f32>,
}

/// What a file's keys say.
#[derive(Debug, Clone)]
pub struct Header {
    pub hp: MlaDsaHparams,
    pub trunk: TrunkLayers,
    /// Layer by layer. Empty where `grouped` is set.
    pub attn: Vec<AttnDims>,
    /// `None` where no layer has an indexer.
    pub index: Option<IndexDims>,
    /// Whether a layer has an indexer of its own, layer by layer.
    pub own_indexer: Vec<bool>,
    /// `None` where no layer is delta attention.
    pub delta: Option<DeltaLayers>,
    /// Where every layer is grouped-query attention, with an indexer as
    /// `own_indexer` says.
    pub grouped: Option<GroupedDims>,
    /// `leading_dense_block_count`.
    pub n_dense: usize,
    /// The dense layers' width.
    pub n_ff: usize,
    /// The routed experts' width, layer by layer.
    pub n_ff_exp: Vec<u64>,
    /// The shared expert's width, layer by layer.
    pub n_ff_shexp: Vec<usize>,
    pub routing: Routing,
    /// Layer by layer, the routed experts' and that of the shared expert or
    /// the dense layer.
    pub acts: Vec<[GluAct; 2]>,
    /// The routed experts' own width, where they have one.
    pub expert_latent: Option<usize>,
    /// `attn_res.block_size`, where the residual is attended over.
    pub residual_block: Option<usize>,
    /// Where the residual is several streams.
    pub streams: Option<StreamDims>,
    /// Whether a router may have no `exp_probs_b`.
    pub bias_optional: bool,
    /// The layers that run twice, where some do.
    pub looped: Option<LoopRange>,
    /// Whether each block's answers are normed before the residual takes
    /// them ([`PostNorms`]).
    pub post_norms: bool,
    /// The n-gram memory, where there is one. It writes into the streams:
    /// a family that sets it sets `streams` too, and [`load`] panics if not.
    pub(crate) engram: Option<EngramHeader>,
}

/// `post_attention_norm` and `post_ffw_norm`: RMS norms of a block's two
/// answers.
pub struct PostNorms {
    pub attn: Arc<[f32]>,
    pub ffn: Arc<[f32]>,
}

/// One layer's tensors.
pub struct MlaDsaLayer {
    pub attn_norm: Arc<[f32]>,
    pub mixer: Mixer,
    pub ffn_norm: Arc<[f32]>,
    pub ffn: Ffn,
    pub post: Option<PostNorms>,
}

pub struct MlaDsaWeights {
    pub tok_embd: WeightMatrix,
    pub layers: Vec<MlaDsaLayer>,
    pub output_norm: Arc<[f32]>,
    pub output: WeightMatrix,
    pub looped: Option<Looped>,
    pub residual: Option<Residual>,
    pub streams: Option<Streams>,
    pub engram: Option<Engram>,
}

impl MlaDsaWeights {
    pub(super) fn visit(&self, step: usize) -> Visit {
        visit(self.looped.as_ref().map(|l| &l.range), step)
    }

    /// The epsilon of the latents' norms, one for all layers.
    #[cfg(feature = "metal")]
    pub(super) fn latent_eps(&self) -> Option<f32> {
        let latent = self.layers.iter().find_map(|l| l.mixer.latent())?;
        Some(latent.shape.rms_eps)
    }

    /// The layers of the second pass.
    pub(super) fn second_pass(&self) -> std::ops::Range<usize> {
        self.looped
            .as_ref()
            .map_or(0..0, |l| l.range.layers.clone())
    }

    /// The steps of the walk: the layers, those that run twice counted
    /// twice.
    pub(super) fn steps(&self) -> usize {
        self.layers.len() + self.second_pass().len()
    }
}

/// See the module docs.
pub struct MlaDsaEngine {
    pub hp: MlaDsaHparams,
    pub weights: MlaDsaWeights,
    /// The rows' and the index keys' element width (`-ctk`, f16 by default
    /// as upstream).
    pub kv_dtype: KvDtype,
    /// `-fa`, `auto` by default (`frink_core::attention::FlashAttn`).
    pub flash_attn: FlashAttn,
    /// What the device run reads beside the weights, or why it cannot take
    /// this file; built on first use.
    #[cfg(feature = "metal")]
    pub(super) device_plan: std::sync::OnceLock<Result<super::metal::DevicePlan, &'static str>>,
    /// For tests: the batch, counted from 1 over every sequence, that is
    /// reported as failed by the device. 0 is none.
    #[doc(hidden)]
    pub fail_batch: AtomicUsize,
}

/// One sequence's history. With `device` set the layers' is there, and
/// `layers` is empty.
pub struct MlaDsaState {
    n_past: usize,
    /// A layer each, then one for each second pass.
    layers: Vec<Held>,
    /// What Engram's hash of the next token reads.
    recent: History,
    #[cfg(feature = "metal")]
    device: Option<frink_metal::mla_dsa::MlaDsaDevice>,
    /// Set by the batch the device did not finish, and by a device with no
    /// room for the sequence. No batch runs after it, here or on the host.
    failed: Option<StepFailed>,
}

impl MlaDsaState {
    /// Whether the whole sequence runs on the device.
    pub fn on_device(&self) -> bool {
        #[cfg(feature = "metal")]
        return self.device.is_some();
        #[cfg(not(feature = "metal"))]
        false
    }
}

impl MlaDsaEngine {
    /// The attention graph of a ubatch of `n_tokens`.
    fn attn_graph(&self, n_tokens: usize) -> AttnGraph {
        self.flash_attn.graph(false, self.kv_dtype.into(), n_tokens)
    }

    /// Where a sequence started now would run: whole on Metal, or as every
    /// matrix product decides for itself, and then why not whole.
    pub fn placement(&self) -> Placement {
        #[cfg(feature = "metal")]
        if frink_core::weight_matrix::metal_dense_enabled() {
            let Some(why) = self.device_refusal() else {
                return Placement::whole();
            };
            let mut products = Placement::quantized_products();
            products.on_cpu = products
                .on_cpu
                .map(|what| format!("{what}, because the whole model cannot run there: {why}"));
            return products;
        }
        Placement::quantized_products()
    }

    /// What a person should know of this run and could not see: that it
    /// does not run whole on the device, and that a setting has no effect.
    /// A line each, for a front end to print once. Ask after `kv_dtype` is
    /// set.
    pub fn notes(&self) -> Vec<String> {
        let name = self.hp.name;
        let mut notes = Vec::new();
        #[cfg(feature = "metal")]
        if frink_core::weight_matrix::metal_dense_enabled() && self.device_refusal().is_some() {
            notes.push(format!("{name} runs on {}", self.placement()));
        }
        let chooses =
            |l: &MlaDsaLayer| matches!(&l.mixer, Mixer::Grouped(a) if a.indexer.is_some());
        if self.flash_attn == FlashAttn::Off && self.weights.layers.iter().any(chooses) {
            notes.push(format!(
                "flash attention is off, and {name} chooses the blocks it reads only with it, as \
                 in llama.cpp: every layer reads the whole history, which may make the answers \
                 worse"
            ));
        }
        if std::env::var_os("FRINK_EXPERT_CACHE_BYTES").is_some() {
            notes.push(format!(
                "FRINK_EXPERT_CACHE_BYTES has no effect: the {name} engine keeps its experts \
                 resident"
            ));
        }
        notes
    }

    /// Counts a batch towards `fail_batch`, and whether this is the one.
    fn batch_fails(&self) -> bool {
        self.fail_batch.load(Relaxed) > 0 && self.fail_batch.fetch_sub(1, Relaxed) == 1
    }

    /// Resolves the matrices' kernels before the registry is sealed.
    fn probe_kernels(&self) {
        if !reg::enabled() {
            return;
        }
        let w = &self.weights;
        let mut matrices = vec![(&w.tok_embd, "token_embd"), (&w.output, "output")];
        matrices.extend(w.looped.iter().flat_map(Looped::matrices));
        matrices.extend(w.streams.iter().flat_map(Streams::matrices));
        let sites = w.engram.iter().flat_map(|e| &e.sites);
        matrices.extend(sites.map(|s| (&s.kv, "engram_kv")));
        for l in &w.layers {
            matrices.extend(l.mixer.matrices());
            matrices.extend(l.ffn.matrices());
        }
        for (m, role) in matrices {
            m.probe_kernels(role);
        }
    }

    /// Runs `tokens` as one ubatch after what `state` holds, and returns
    /// the last one's logits when `want_logits`. Nothing after a batch that
    /// the device failed.
    fn run(
        &self,
        tokens: &[usize],
        start_pos: usize,
        state: &mut MlaDsaState,
        want_logits: bool,
    ) -> Vec<f32> {
        if state.failed.is_none() && self.batch_fails() {
            state.failed = Some(StepFailed::Device("a test said so".to_string()));
        }
        if state.failed.is_some() {
            return Vec::new();
        }
        let hp = &self.hp;
        assert_eq!(start_pos, state.n_past, "a sequence is fed in order");
        let mut rows = Vec::with_capacity(tokens.len() * hp.n_embd);
        for &t in tokens {
            assert!(
                t < hp.n_vocab,
                "token {t} is outside the {}-token vocabulary",
                hp.n_vocab
            );
            rows.extend_from_slice(&self.weights.tok_embd.dequant_row(t));
        }
        state.n_past += tokens.len();
        // Once a batch, whichever path it takes: the tokens join the history.
        let engram = self.weights.engram.as_ref();
        let engram = engram.map(|e| (e, e.lookup(&mut state.recent, tokens)));
        #[cfg(feature = "metal")]
        if let Some(device) = &mut state.device {
            let logits = super::metal::forward(self, device, &rows, engram.as_ref(), want_logits);
            return logits.unwrap_or_else(|why| {
                state.failed = Some(StepFailed::Device(why));
                Vec::new()
            });
        }
        if let Some(streams) = &self.weights.streams {
            rows = streams.start(&rows, hp.n_embd);
        }
        let host = Host {
            engine: self,
            engram,
            layers: &mut state.layers,
            tokens,
            start: start_pos,
            rows,
            stored: Vec::new(),
            back: Vec::new(),
            kept: Choice::default(),
            first_kept: Vec::new(),
            began: None,
            want_logits,
        };
        walk(self.weights.steps(), host)
    }
}

/// The batch on the host.
struct Host<'a> {
    engine: &'a MlaDsaEngine,
    /// What Engram's table holds for the batch.
    engram: Option<(&'a Engram, Found)>,
    layers: &'a mut [Held],
    tokens: &'a [usize],
    start: usize,
    /// `[n][n_embd]`: the residual, or `[n][count][n_embd]` its streams.
    rows: Vec<f32>,
    /// The residual's earlier states, where it is attended over.
    stored: Vec<Vec<f32>>,
    /// How the next answer goes back to the streams, token by token.
    back: Vec<Back>,
    /// What the last layer with an indexer kept, a list a token.
    kept: Choice,
    /// What each layer that runs twice read the first time.
    first_kept: Vec<Choice>,
    /// The pass in progress.
    began: Option<Began>,
    want_logits: bool,
}

/// Who reads the residual.
#[derive(Clone, Copy)]
enum Place {
    /// Layer `.0`'s attention (0) or feed-forward (1).
    Block(usize, usize),
    /// The output, of the last token alone.
    Output,
}

impl Host<'_> {
    /// What `place` reads of the residual, normed: its rows, the mix that a
    /// score makes of its states, or a sum of its streams.
    fn read(&mut self, place: Place, norm: &[f32]) -> Vec<f32> {
        let (w, eps, d) = (&self.engine.weights, self.engine.hp.rms_eps, norm.len());
        let from = match place {
            Place::Block(..) => 0,
            Place::Output => (self.tokens.len() - 1) * self.rows.len() / self.tokens.len(),
        };
        let rows = &self.rows[from..];
        let made = match (&w.streams, &w.residual, place) {
            (Some(streams), _, Place::Block(il, at)) => {
                let (out, back) = streams.read((il, at), rows, d);
                self.back = back;
                Some(out)
            }
            (Some(streams), _, Place::Output) => Some(streams.end(rows, d)),
            (None, Some(r), _) if !self.stored.is_empty() => {
                let score = match place {
                    Place::Block(il, at) => &r.scores[il][at],
                    Place::Output => &r.output,
                };
                Some(mix(&self.stored, rows, score, eps))
            }
            _ => None,
        };
        let rows = made.as_deref().unwrap_or(rows).chunks_exact(d);
        rows.flat_map(|r| rms_norm(r, norm, eps)).collect()
    }

    /// The residual takes a block's answer, normed where `norm` says.
    fn add(&mut self, out: &[f32], norm: Option<&Arc<[f32]>>) {
        let eps = self.engine.hp.rms_eps;
        let normed = norm.map(|w| -> Vec<f32> {
            let rows = out.chunks_exact(w.len());
            rows.flat_map(|r| rms_norm(r, w, eps)).collect()
        });
        let out = normed.as_deref().unwrap_or(out);
        match self.engine.weights.streams {
            Some(_) => Streams::write(&mut self.rows, out, &self.back),
            None => self.rows.iter_mut().zip(out).for_each(|(r, o)| *r += o),
        }
    }
}

impl BatchExec for Host<'_> {
    type Out = Vec<f32>;

    fn mixer(&mut self, step: usize) {
        let (engine, n) = (self.engine, self.tokens.len());
        let weights = &engine.weights;
        let Visit {
            il, again, begins, ..
        } = weights.visit(step);
        if let (Some(pass), Some(looped)) = (begins, &weights.looped) {
            self.began = Some(Began::new(looped, pass, &self.rows));
        }
        if let Some((engram, found)) = &self.engram {
            engram.add(il, found, &mut self.rows);
        }
        let layer = &engine.weights.layers[il];
        let post = layer.post.as_ref().map(|p| &p.attn);
        let x = self.read(Place::Block(il, 0), &layer.attn_norm);
        if weights.residual.as_ref().is_some_and(|r| r.stores(il)) {
            let fresh = vec![0.0; self.rows.len()];
            self.stored.push(std::mem::replace(&mut self.rows, fresh));
        }
        let slot = again.map_or(il, |i| weights.layers.len() + i);
        let (before, here) = self.layers.split_at_mut(slot);
        let (attn, cache) = match (&layer.mixer, &mut here[0]) {
            (Mixer::Latent(attn), Held::Rows(cache)) => (attn, cache),
            (Mixer::Delta(kda), Held::State(state)) => {
                let out = kda.forward(state, &x, n);
                return self.add(&out, post);
            }
            (Mixer::Grouped(attn), Held::Grouped(cache)) => {
                let graph = engine.attn_graph(n);
                let out = attn.forward(cache, &x, n, self.start, graph);
                return self.add(&out, post);
            }
            _ => unreachable!("a layer with another kind's history"),
        };
        let batch = Batch {
            x: &x,
            n,
            start: self.start,
            graph: engine.attn_graph(n),
        };
        let (reads, kept) = match (again, &weights.looped) {
            (Some(i), Some(looped)) => {
                let (first, window) = (before[il].rows(), looped.range.window);
                (Reads::Again { first, window }, &mut self.first_kept[i])
            }
            _ => match attn.shape.rows_from {
                Some(from) => (Reads::Of(before[from].rows()), &mut self.kept),
                None => (Reads::Own, &mut self.kept),
            },
        };
        let out = attn.forward(cache, reads, kept, batch);
        let looped = weights.looped.as_ref();
        if looped.is_some_and(|l| again.is_none() && l.range.layers.contains(&il)) {
            self.first_kept.push(self.kept.clone());
        }
        self.add(&out, post);
    }

    fn ffn(&mut self, step: usize) {
        let Visit { il, ends, .. } = self.engine.weights.visit(step);
        let layer = &self.engine.weights.layers[il];
        let x = self.read(Place::Block(il, 1), &layer.ffn_norm);
        let post = layer.post.as_ref().map(|p| &p.ffn);
        self.add(&layer.ffn.forward(self.tokens, &x), post);
        if let Some(began) = ends.and_then(|_| self.began.take()) {
            began.end(&mut self.rows);
        }
    }

    fn finish(mut self) -> Vec<f32> {
        if !self.want_logits {
            return Vec::new();
        }
        let (hp, w) = (&self.engine.hp, &self.engine.weights);
        let last = self.read(Place::Output, &w.output_norm);
        let mut logits = mul_mat(&w.output, &last, 1);
        if let Some(cap) = hp.logit_cap {
            softcap_inplace(&mut logits, cap);
        }
        logits
    }
}

impl Engine for MlaDsaEngine {
    type State = MlaDsaState;

    fn new_state(&self) -> MlaDsaState {
        #[cfg(feature = "metal")]
        let (device, failed) = match super::metal::new_device(self) {
            Ok(device) => (device, None),
            Err(why) => (None, Some(StepFailed::Device(why))),
        };
        #[cfg(not(feature = "metal"))]
        let failed = None;
        let mut state = MlaDsaState {
            n_past: 0,
            layers: Vec::new(),
            recent: History::default(),
            #[cfg(feature = "metal")]
            device,
            failed,
        };
        if !state.on_device() {
            let (w, dtype) = (&self.weights, self.kv_dtype);
            let first = w.layers.iter().map(|l| l.mixer.new_history(dtype));
            let again = w
                .second_pass()
                .map(|_| Held::Rows(LayerCache::rows_only(dtype)));
            state.layers = first.chain(again).collect();
        }
        state
    }

    fn vocab_size(&self) -> usize {
        self.hp.n_vocab
    }

    fn expert_map(&self) -> ExpertMap {
        let blocks = self.weights.layers.iter().map(|l| l.ffn.routed());
        ExpertMap::of(blocks, self.placement())
    }

    fn failure<'s>(&self, state: &'s MlaDsaState) -> Option<&'s StepFailed> {
        state.failed.as_ref()
    }

    fn widest_layer_macs(&self) -> Option<usize> {
        self.weights
            .layers
            .iter()
            .flat_map(|l| l.mixer.matrices())
            .map(|(m, _)| m.rows() * m.cols())
            .max()
    }

    fn forward_token_on_worker(
        &self,
        token_id: usize,
        pos: usize,
        state: &mut MlaDsaState,
    ) -> Vec<f32> {
        self.run(&[token_id], pos, state, true)
    }

    /// The prompt in llama.cpp's ubatches.
    fn prefill(&self, tokens: &[usize], start_pos: usize, state: &mut MlaDsaState) -> Vec<f32> {
        let n_chunks = tokens.len().div_ceil(N_UBATCH);
        let mut last = Vec::new();
        for (i, chunk) in tokens.chunks(N_UBATCH).enumerate() {
            let pos = start_pos + i * N_UBATCH;
            last = frink_core::par::decode_step(self.widest_layer_macs(), || {
                self.run(chunk, pos, state, i + 1 == n_chunks)
            });
            if state.failed.is_some() {
                return Vec::new();
            }
        }
        last
    }
}

/// Reads the tensors `header` describes, the experts resident.
pub fn load(file: &ShardedGguf, header: Header) -> Result<MlaDsaEngine, LoadError> {
    let hp = &header.hp;
    note_mtp_blocks_skipped(file, &header.trunk);
    let d = hp.n_embd;
    let mut routed = RoutedExperts::new(None);
    let mut layers = Vec::with_capacity(hp.n_layer);
    for il in 0..hp.n_layer {
        let r = Reader::block(file, il);
        let delta = header.delta.as_ref().filter(|delta| delta.at[il]);
        let mixer = match (&header.grouped, delta) {
            (Some(dims), _) => {
                let attn = load_grouped(&r, d, dims, header.own_indexer[il])?;
                Mixer::Grouped(Box::new(attn))
            }
            (None, Some(DeltaLayers { hp, a_dims, .. })) => {
                let heads = header.attn[il].shape.n_head;
                let kda = Kda::load(&r, (d, heads), a_dims, *hp)?;
                Mixer::Delta(Box::new(kda))
            }
            (None, None) => {
                let attn = &header.attn[il];
                // An indexer rotates where its layer does.
                let turns = attn.shape.rope.is_some();
                let index = header.index.as_ref().filter(|_| header.own_indexer[il]);
                let index = index.map(|index| IndexDims {
                    rope: index.rope.clone().filter(|_| turns),
                    ..index.clone()
                });
                Mixer::Latent(Box::new(load_attn(file, il, attn, index.as_ref())?))
            }
        };
        let ffn = if il < header.n_dense {
            load_dense(&r, d, header.n_ff, header.acts[il][1])?
        } else {
            let shape = MoeShape {
                n_embd: d,
                n_expert: hp.n_expert,
                n_ff_exp: header.n_ff_exp[il] as usize,
                n_ff_shexp: header.n_ff_shexp[il],
                bias_optional: header.bias_optional,
                latent: header.expert_latent.map(|width| (width, hp.rms_eps)),
            };
            let (routing, acts) = (header.routing, header.acts[il].into());
            let scored = Selection::Scored;
            let moe = load_moe(&r, il, &shape, scored, routing, acts, &mut routed)?;
            Ffn::Routed(Box::new(moe))
        };
        let post = || -> Result<_, LoadError> {
            Ok(PostNorms {
                attn: r.vec("post_attention_norm", &[d])?.into(),
                ffn: r.vec("post_ffw_norm", &[d])?.into(),
            })
        };
        layers.push(MlaDsaLayer {
            attn_norm: r.vec("attn_norm", &[d])?.into(),
            mixer,
            ffn_norm: r.vec("ffn_norm", &[d])?.into(),
            ffn,
            post: header.post_norms.then(post).transpose()?,
        });
    }
    let mut moes: Vec<Option<&mut MoeWeights>> =
        layers.iter_mut().map(|l| l.ffn.routed_mut()).collect();
    routed.attach(file, &mut moes, GateAhead::Never("a resident engine"))?;
    let top = Reader::top(file);
    let streams = match header.streams {
        None => None,
        Some(dims) => Some(Streams::load(file, dims, hp.rms_eps, hp.n_layer, d)?),
    };
    let weights = MlaDsaWeights {
        tok_embd: top.mat("token_embd", &[d, hp.n_vocab])?,
        layers,
        output_norm: top.vec("output_norm", &[d])?.into(),
        output: load_output_head(file, hp.arch, output_head(hp.arch))?,
        looped: match header.looped.clone() {
            None => None,
            Some(range) => Some(Looped::load(file, range, d)?),
        },
        residual: match header.residual_block {
            None => None,
            Some(block) => Some(Residual::load(file, block, hp.n_layer, d)?),
        },
        engram: match header.engram {
            None => None,
            Some(of) => {
                let s = streams.as_ref();
                let s = s.expect("`Header::engram` is only set beside `Header::streams`");
                // `HY_V4_FLASH_ENGRAM_EPS`, whatever the file's own epsilon is.
                Some(load_engram(file, of, (s.count(), d), f32::EPSILON)?)
            }
        },
        streams,
    };
    crate::loader::assert_every_tensor_consumed(file)?;
    let engine = MlaDsaEngine {
        hp: header.hp,
        weights,
        kv_dtype: KvDtype::F16,
        flash_attn: Default::default(),
        #[cfg(feature = "metal")]
        device_plan: Default::default(),
        fail_batch: Default::default(),
    };
    engine.probe_kernels();
    #[cfg(feature = "metal")]
    engine.probe_device_run();
    reg::seal_or_error().map_err(|e| LoadError::StrictKernels(e.to_string()))?;
    Ok(engine)
}
