//! The engine of a model that is latent attention, with an indexer or
//! without, and on some layers delta attention instead: pre-norm residual
//! blocks, dense feed-forwards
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
use super::load::{load_attn, AttnDims, IndexDims};
use super::looped::{visit, Began, LoopRange, Looped, Visit};
use super::mixer::{DeltaLayers, Held, Mixer};
use super::residual::{mix, Residual};
use crate::decoder::{MoeWeights, StepFailed};
use crate::delta_attn::Kda;
use crate::engine::{Engine, ExpertMap, Placement};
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
    /// Layer by layer.
    pub attn: Vec<AttnDims>,
    /// `None` where no layer has an indexer.
    pub index: Option<IndexDims>,
    /// Whether a layer has an indexer of its own, layer by layer.
    pub own_indexer: Vec<bool>,
    /// `None` where every layer is latent attention.
    pub delta: Option<DeltaLayers>,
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
    /// Whether a router may have no `exp_probs_b`.
    pub bias_optional: bool,
    /// The layers that run twice, where some do.
    pub looped: Option<LoopRange>,
}

/// One layer's tensors.
pub struct MlaDsaLayer {
    pub attn_norm: Arc<[f32]>,
    pub mixer: Mixer,
    pub ffn_norm: Arc<[f32]>,
    pub ffn: Ffn,
}

pub struct MlaDsaWeights {
    pub tok_embd: WeightMatrix,
    pub layers: Vec<MlaDsaLayer>,
    pub output_norm: Arc<[f32]>,
    pub output: WeightMatrix,
    pub looped: Option<Looped>,
    pub residual: Option<Residual>,
}

impl MlaDsaWeights {
    pub(super) fn visit(&self, step: usize) -> Visit {
        visit(self.looped.as_ref().map(|l| &l.range), step)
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
            let mut products = Placement::products();
            products.on_cpu = products
                .on_cpu
                .map(|what| format!("{what}, because the whole model cannot run there: {why}"));
            return products;
        }
        Placement::products()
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
        #[cfg(feature = "metal")]
        if let Some(device) = &mut state.device {
            let logits = super::metal::forward(self, device, &rows, want_logits);
            return logits.unwrap_or_else(|why| {
                state.failed = Some(StepFailed::Device(why));
                Vec::new()
            });
        }
        let host = Host {
            engine: self,
            layers: &mut state.layers,
            tokens,
            start: start_pos,
            rows,
            stored: Vec::new(),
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
    layers: &'a mut [Held],
    tokens: &'a [usize],
    start: usize,
    /// `[n][n_embd]`: the residual.
    rows: Vec<f32>,
    /// The residual's earlier states, where it is attended over.
    stored: Vec<Vec<f32>>,
    /// What the last layer with an indexer kept, a list a token.
    kept: Choice,
    /// What each layer that runs twice read the first time.
    first_kept: Vec<Choice>,
    /// The pass in progress.
    began: Option<Began>,
    want_logits: bool,
}

impl Host<'_> {
    /// What a block reads of the tokens from `from` on, whose rows of the
    /// residual these are: them, or the mix that `score` makes of the
    /// states.
    fn read(&self, from: usize, score: Option<&Arc<[f32]>>, norm: &[f32]) -> Vec<f32> {
        let (rows, eps) = (&self.rows[from * norm.len()..], self.engine.hp.rms_eps);
        let mixed = score.filter(|_| !self.stored.is_empty());
        let mixed = mixed.map(|score| mix(&self.stored, rows, score, eps));
        let rows = mixed.as_deref().unwrap_or(rows).chunks_exact(norm.len());
        rows.flat_map(|r| rms_norm(r, norm, eps)).collect()
    }

    fn add(&mut self, out: &[f32]) {
        self.rows.iter_mut().zip(out).for_each(|(r, o)| *r += o);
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
        let layer = &engine.weights.layers[il];
        let residual = weights.residual.as_ref();
        let x = self.read(0, residual.map(|r| &r.scores[il][0]), &layer.attn_norm);
        if residual.is_some_and(|r| r.stores(il)) {
            let fresh = vec![0.0; self.rows.len()];
            self.stored.push(std::mem::replace(&mut self.rows, fresh));
        }
        let slot = again.map_or(il, |i| weights.layers.len() + i);
        let (before, here) = self.layers.split_at_mut(slot);
        let (attn, cache) = match (&layer.mixer, &mut here[0]) {
            (Mixer::Latent(attn), Held::Rows(cache)) => (attn, cache),
            (Mixer::Delta(kda), Held::State(state)) => {
                let out = kda.forward(state, &x, n);
                return self.add(&out);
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
        self.add(&out);
    }

    fn ffn(&mut self, step: usize) {
        let Visit { il, ends, .. } = self.engine.weights.visit(step);
        let weights = &self.engine.weights;
        let (layer, residual) = (&weights.layers[il], weights.residual.as_ref());
        let x = self.read(0, residual.map(|r| &r.scores[il][1]), &layer.ffn_norm);
        self.add(&layer.ffn.forward(self.tokens, &x));
        if let Some(began) = ends.and_then(|_| self.began.take()) {
            began.end(&mut self.rows);
        }
    }

    fn finish(self) -> Vec<f32> {
        if !self.want_logits {
            return Vec::new();
        }
        let (hp, w) = (&self.engine.hp, &self.engine.weights);
        let score = w.residual.as_ref().map(|r| &r.output);
        let last = self.read(self.tokens.len() - 1, score, &w.output_norm);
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
        let attn = &header.attn[il];
        let mixer = match header.delta.as_ref().filter(|delta| delta.at[il]) {
            Some(DeltaLayers { hp, a_dims, .. }) => {
                let kda = Kda::load(&r, (d, attn.shape.n_head), a_dims, *hp)?;
                Mixer::Delta(Box::new(kda))
            }
            None => {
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
        layers.push(MlaDsaLayer {
            attn_norm: r.vec("attn_norm", &[d])?.into(),
            mixer,
            ffn_norm: r.vec("ffn_norm", &[d])?.into(),
            ffn,
        });
    }
    let mut moes: Vec<Option<&mut MoeWeights>> =
        layers.iter_mut().map(|l| l.ffn.routed_mut()).collect();
    routed.attach(file, &mut moes, GateAhead::Never("a resident engine"))?;
    let top = Reader::top(file);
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
