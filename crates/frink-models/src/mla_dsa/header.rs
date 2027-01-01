//! The keys of a model on [`super::engine`], which its graphs read alike.
//! What one of them reads another way is in its [`Family`].

use frink_gguf::{GgufValue, TensorSource};
use frink_moe::{GatingFunction, GluAct};

use super::attn::LatentShape;
use super::engine::{Header, MlaDsaHparams};
use super::load::{AttnDims, IndexDims, INDEXER_TENSORS};
use super::mixer::DeltaLayers;
use super::{HeadRope, Pairing};
use crate::layer_shapes::{read_u64_per_layer, read_u64_trunk_layers};
use crate::loader::required::{check_shape, refuse, req_f32, req_u64};
use crate::loader::{load_f32_vec, LoadError};
use crate::mla_yarn::{kq_scale, resolve_mla_yarn, PeScaling, YarnLogMul};
use crate::models::deepseek4::moe::Routing;
use crate::mtp_blocks::{trunk_layers, TrunkLayers};
use crate::swa_layers::get_arr_layer_flags;

/// Where `hparams.f_norm_eps` comes from, of the indexer's LayerNorms.
#[derive(Debug, Clone, Copy)]
pub enum KeyEps {
    /// The graph's own number.
    Fixed(f32),
    /// `attention.layer_norm_epsilon`, required where there is no default.
    Read { default: Option<f32> },
    /// `attention.layer_norm_rms_epsilon`.
    Rms,
}

/// Which channels of an indexer head are rotated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Turned {
    First,
    /// With at least one before them, as in an attention head.
    Last,
}

/// How an architecture's indexers differ from another's.
#[derive(Debug, Clone, Copy)]
pub struct IndexKind {
    /// How an indexer head pairs the channels it rotates
    /// (`get_rope_params_indexer`). An attention head turns neighbours.
    pub pairs: Pairing,
    pub turned: Turned,
    pub eps: KeyEps,
    /// Whether keys are cached under a Hadamard rotation (`lid_k_hdmd`).
    pub hadamard: bool,
    /// Whether a file whose `top_k` is absent or 0 has no indexer.
    pub optional: bool,
}

/// What an architecture's header says that another's does not.
#[derive(Debug, Clone, Copy)]
pub struct Family {
    /// `general.architecture`.
    pub arch: &'static str,
    /// The family, for a person.
    pub name: &'static str,
    /// The file in llama.cpp's `src/models`.
    pub source: &'static str,
    /// Its indexers, whose keys are then required unless they are
    /// `optional`. `None` where no layer has one.
    pub index: Option<IndexKind>,
    /// Whether the last channels of a head and of a row are rotated. Where
    /// not, they meet as they are.
    pub rotates: bool,
    /// Whether the queries are made of a latent (`attn_q_a`).
    pub query_latent: bool,
    /// Whether `rope_freqs` has a learned divisor for each rotated pair.
    pub learned_freqs: bool,
    /// How YaRN's keys are read, or why a file with them is refused.
    pub yarn: Result<YarnLogMul, &'static str>,
    /// Whether the graph normalises the experts' weights whatever
    /// `expert_weights_norm` says.
    pub weights_normed: bool,
    /// What a file without `expert_gating_func` has, or with 0. `None`
    /// refuses it.
    pub gating_default: Option<GatingFunction>,
    /// Whether a router may have no `exp_probs_b`.
    pub bias_optional: bool,
    /// Whether `expert_shared_count` may be 0.
    pub shared_optional: bool,
}

/// What a file says of its layers before what sets them apart is known.
pub struct Trunk {
    pub n_layer: usize,
    pub n_ctx_train: u64,
    /// `attention.head_count`, layer by layer.
    pub heads: Vec<usize>,
    /// The attention of a layer that reads the whole history, with the
    /// first layer's heads.
    pub attn: AttnDims,
}

/// What sets the layers apart, one entry a layer.
pub struct Layers {
    pub attn: Vec<AttnDims>,
    pub own_indexer: Vec<bool>,
    pub delta: Option<DeltaLayers>,
}

impl Layers {
    /// One attention, and an indexer where `own_indexer` says.
    pub fn alike(of: Family, trunk: &Trunk, own_indexer: Vec<bool>) -> Result<Self, LoadError> {
        if trunk.heads.iter().any(|&h| h != trunk.heads[0]) {
            let name = of.key("attention.head_count");
            return Err(of.no(format!(
                "`{name}` differs between layers, and {} gives every layer the first one's",
                of.source
            )));
        }
        Ok(Self {
            attn: vec![trunk.attn.clone(); trunk.n_layer],
            own_indexer,
            delta: None,
        })
    }

    /// Of a graph whose layers have either a window, where `slides` says,
    /// or an indexer of their own. The first reads as `windowed`, the
    /// second as `full`, each with its own number of heads.
    pub fn windowed_or_indexed(
        of: Family,
        trunk: &Trunk,
        [full, windowed]: [AttnDims; 2],
        slides: &[bool],
        own_indexer: Vec<bool>,
    ) -> Result<Self, LoadError> {
        if let Some(il) = (0..trunk.n_layer).find(|&il| slides[il] == own_indexer[il]) {
            return Err(of.no(format!(
                "layer {il} {}: the graph gives an indexer to the layers without a window and \
                 to no other ({})",
                match slides[il] {
                    true => "has a window and an indexer",
                    false => "has neither a window nor an indexer",
                },
                of.source
            )));
        }
        let attn = slides.iter().zip(&trunk.heads).map(|(&slides, &n_head)| {
            let mut attn = if slides { &windowed } else { &full }.clone();
            attn.shape.n_head = n_head;
            attn
        });
        Ok(Self {
            attn: attn.collect(),
            own_indexer,
            delta: None,
        })
    }
}

impl Family {
    pub fn no(&self, why: impl Into<String>) -> LoadError {
        refuse(self.arch, why)
    }

    pub fn key(&self, name: &str) -> String {
        format!("{}.{name}", self.arch)
    }

    /// A required count that must not be 0.
    pub fn count(&self, file: &impl TensorSource, name: &str) -> Result<usize, LoadError> {
        match req_u64(file, &self.key(name))? {
            0 => Err(self.no(format!("`{name}` is 0"))),
            v => Ok(v as usize),
        }
    }

    /// `expert_gating_func` (`llama-hparams.h:17-21`).
    fn gating(&self, file: &impl TensorSource) -> Result<GatingFunction, LoadError> {
        let name = self.key("expert_gating_func");
        match (file.metadata_u64(&name), self.gating_default) {
            (None | Some(0), Some(default)) => Ok(default),
            (None, None) => Err(LoadError::MissingHparam(name)),
            (Some(0), None) => Err(self.no(format!(
                "`{name}` = 0 names no gating function, and {} has no default for it",
                self.source
            ))),
            (Some(2), _) => Ok(GatingFunction::Sigmoid),
            (Some(1), _) => Ok(GatingFunction::Softmax),
            (Some(4), _) => Ok(GatingFunction::SqrtSoftplus),
            (Some(other), _) => Err(self.no(format!(
                "`{name}` = {other}: softmax (1), sigmoid (2) and sqrt-softplus (4) are served; \
                 3 is SOFTMAX_WEIGHT (llama-hparams.h:20), which this router does not implement"
            ))),
        }
    }

    /// `attention.head_count` of the trunk's layers, none of them 0.
    fn heads(
        &self,
        file: &impl TensorSource,
        trunk: &TrunkLayers,
    ) -> Result<Vec<usize>, LoadError> {
        let name = self.key("attention.head_count");
        let heads = read_u64_trunk_layers(file, &name, trunk)?;
        let heads = heads.ok_or_else(|| LoadError::MissingHparam(name.clone()))?;
        match heads.is_empty() || heads.contains(&0) {
            true => Err(self.no(format!("`{name}` is 0"))),
            false => Ok(heads.into_iter().map(|h| h as usize).collect()),
        }
    }

    /// That a head `k_head` wide, as `name` says, has channels beside the
    /// `n_rot` rotated ones.
    pub fn check_head(&self, name: &str, k_head: usize, n_rot: usize) -> Result<(), LoadError> {
        if n_rot < k_head {
            return Ok(());
        }
        Err(self.no(format!(
            "`{name}` ({k_head}) must exceed the rope width ({n_rot}): the rest of a head is \
             what `attn_k_b` reads ({})",
            self.source
        )))
    }

    /// `yarn`'s divisors times `rope_freqs`', which ggml divides the angles
    /// by before it scales them (`ggml_rope_cache_init`, `rope_yarn`).
    fn with_learned_freqs(
        &self,
        file: &impl TensorSource,
        n_rot: usize,
        k_head: usize,
        yarn: Option<PeScaling>,
    ) -> Result<PeScaling, LoadError> {
        const NAME: &str = "rope_freqs.weight";
        check_shape(file, NAME, &[n_rot / 2])?;
        let learned = load_f32_vec(file, NAME)?;
        let mut scaling = yarn.unwrap_or_else(|| PeScaling {
            freq_factors: vec![1.0; learned.len()],
            mixed: None,
            pe_magnitude: 1.0,
            kq_scale: kq_scale(None, k_head),
        });
        for (factor, learned) in scaling.freq_factors.iter_mut().zip(&learned) {
            *factor *= learned;
        }
        if let Some(mixed) = &mut scaling.mixed {
            mixed.divisors = learned;
        }
        Ok(scaling)
    }

    /// A flag a layer: one for all, or an array as long as the trunk.
    pub fn layer_flags(
        &self,
        file: &impl TensorSource,
        name: &str,
        n_layer: usize,
    ) -> Result<Option<Vec<bool>>, LoadError> {
        let name = self.key(name);
        let bool_of = |v: &GgufValue| {
            v.as_bool()
                .ok_or_else(|| self.no(format!("`{name}` holds {v:?}, not a bool")))
        };
        Ok(Some(match file.metadata(&name) {
            None => return Ok(None),
            Some(GgufValue::Array(items)) if items.len() != n_layer => {
                return Err(self.no(format!(
                    "`{name}` holds {} entries for {n_layer} trunk layers: llama.cpp throws \
                     \"wrong array length\" (llama-model-loader.cpp:480-482)",
                    items.len()
                )))
            }
            Some(GgufValue::Array(items)) => items.iter().map(bool_of).collect::<Result<_, _>>()?,
            Some(v) => vec![bool_of(v)?; n_layer],
        }))
    }

    /// An array of a flag a layer, which has to be there. A layer past its
    /// end is false, and what it says past the trunk is not read.
    pub fn flag_array(
        &self,
        file: &impl TensorSource,
        name: &str,
        n_layer: usize,
    ) -> Result<Vec<bool>, LoadError> {
        let name = self.key(name);
        match file.metadata(&name) {
            None => Err(LoadError::MissingHparam(name)),
            Some(GgufValue::Array(items)) => {
                Ok(get_arr_layer_flags(self.arch, &name, items, n_layer, false)?.to_vec())
            }
            Some(other) => Err(self.no(format!(
                "`{name}` is {other:?}: llama.cpp reads an array, a flag a layer"
            ))),
        }
    }

    /// The attention of a layer with a window, whose widths are `of`'s: its
    /// own rotation and how far it reads. Its cache's row is as wide as two
    /// more keys say (`llama-hparams.cpp:144`), which have to agree.
    pub fn windowed(&self, file: &impl TensorSource, of: AttnDims) -> Result<AttnDims, LoadError> {
        let n_rot = of.shape.rope.as_ref().map_or(0, |r| r.n_rot);
        for (name, width) in [
            ("rope.dimension_count_swa", n_rot),
            ("attention.key_length_swa", of.kv_lora + n_rot),
        ] {
            let name = self.key(name);
            if let Some(said) = file.metadata_u64(&name).filter(|&s| s != width as u64) {
                return Err(self.no(format!(
                    "`{name}` = {said}, where the tensors of a layer with a window have {width}"
                )));
            }
        }
        let theta = req_f32(file, &self.key("rope.freq_base_swa"))?;
        let mut of = of;
        of.shape.kq_scale = 1.0 / (of.k_head as f32).sqrt();
        of.shape.rope = Some(HeadRope::new(n_rot, theta, Pairing::Norm, None));
        of.shape.window = Some(self.count(file, "attention.sliding_window")?);
        Ok(of)
    }

    /// That no layer carries the tensors of an indexer that `own` does not
    /// give it: llama.cpp creates none for it, and refuses a file with
    /// tensors it did not create. `by` names what decides.
    pub fn no_stray_indexer(
        &self,
        file: &impl TensorSource,
        own: &[bool],
        by: &str,
    ) -> Result<(), LoadError> {
        for il in (0..own.len()).filter(|&il| !own[il]) {
            let names = INDEXER_TENSORS.map(|t| format!("blk.{il}.{t}"));
            if let Some(name) = names.iter().find(|n| file.find_tensor(n).is_some()) {
                return Err(self.no(format!(
                    "`{name}`: layer {il} has no indexer of its own by {by}"
                )));
            }
        }
        Ok(())
    }

    /// The attention's widths and its rotation.
    fn attention(
        &self,
        file: &impl TensorSource,
        n_embd: usize,
        n_head: usize,
        rms_eps: f32,
    ) -> Result<AttnDims, LoadError> {
        // `is_mla()` is both keys, not 0. The plain `key_length` and
        // `value_length` are the cached row's widths, never a head's.
        let mla = |name: &str| file.metadata_u64(&self.key(name)).unwrap_or(0) as usize;
        let k_head = mla("attention.key_length_mla");
        let v_head = mla("attention.value_length_mla");
        if k_head == 0 || v_head == 0 {
            return Err(self.no(format!(
                "`attention.key_length_mla` = {k_head} and `attention.value_length_mla` = \
                 {v_head}: llama.cpp throws \"{} architecture requires MLA\" unless both are set \
                 ({})",
                self.arch.to_uppercase().replace('-', "_"),
                self.source
            )));
        }
        let n_rot = file
            .metadata_u64(&self.key("rope.dimension_count"))
            .or_else(|| file.metadata_u64(&self.key("attention.key_length")))
            .unwrap_or((n_embd / n_head) as u64) as usize;
        self.check_head("attention.key_length_mla", k_head, n_rot)?;
        if n_rot == 0 || (self.rotates && !n_rot.is_multiple_of(2)) {
            return Err(self.no(format!(
                "`rope.dimension_count` = {n_rot}: a rotation turns pairs of channels"
            )));
        }
        let q_lora = || self.count(file, "attention.q_lora_rank");
        let dims = |yarn: Option<&PeScaling>, rope: Option<HeadRope>| -> Result<_, LoadError> {
            Ok(AttnDims {
                n_embd,
                q_lora: self.query_latent.then(q_lora).transpose()?,
                kv_lora: self.count(file, "attention.kv_lora_rank")?,
                k_head,
                v_head,
                tail_normed: false,
                gate: None,
                ssmax: false,
                sinks: false,
                shape: LatentShape {
                    n_head,
                    kq_scale: kq_scale(yarn, k_head),
                    rms_eps,
                    unturned: if rope.is_some() { 0 } else { n_rot },
                    rope,
                    window: None,
                    blank: 0,
                    rows_from: None,
                },
            })
        };
        if !self.rotates {
            return dims(None, None);
        }
        let theta = file
            .metadata_f32(&self.key("rope.freq_base"))
            .unwrap_or(10_000.0);
        let log_mul = self.yarn.unwrap_or(YarnLogMul::NotRead);
        let yarn = resolve_mla_yarn(file, self.arch, Some(log_mul), n_rot, k_head, theta)?;
        if let (Some(_), Err(why)) = (&yarn, self.yarn) {
            let name = self.key("rope.scaling.type");
            return Err(self.no(format!("`{name}` = yarn: {why}")));
        }
        let yarn = match self.learned_freqs {
            true => Some(self.with_learned_freqs(file, n_rot, k_head, yarn)?),
            false => yarn,
        };
        let rope = HeadRope::new(n_rot, theta, Pairing::Norm, yarn.clone());
        dims(yarn.as_ref(), Some(rope))
    }

    /// How `file`'s indexers are, where its layers have any.
    pub fn indexers(&self, file: &impl TensorSource) -> Option<IndexKind> {
        let kept = file.metadata_u64(&self.key("attention.indexer.top_k"));
        let none = kept.unwrap_or(0) == 0;
        self.index.filter(|kind| !(kind.optional && none))
    }

    /// `attention.indexer.*`, on layers whose heads turn by `rope`.
    fn index_dims(
        &self,
        file: &impl TensorSource,
        kind: IndexKind,
        rope: Option<&HeadRope>,
        rms_eps: f32,
    ) -> Result<IndexDims, LoadError> {
        let eps = self.key("attention.layer_norm_epsilon");
        let head_dim = self.count(file, "attention.indexer.key_length")?;
        let n_rot = rope.map_or(0, |r| r.n_rot);
        let (fits, rule) = match kind.turned {
            Turned::First => (n_rot <= head_dim, "n_rot <= the indexer head"),
            Turned::Last => (n_rot < head_dim, "n_rot < the indexer head"),
        };
        if !fits {
            return Err(self.no(format!(
                "the rope width is {n_rot} and `attention.indexer.key_length` {head_dim}; \
                 llama.cpp asserts {rule} ({})",
                self.source
            )));
        }
        let index = IndexDims {
            heads: self.count(file, "attention.indexer.head_count")?,
            head_dim,
            kept: self.count(file, "attention.indexer.top_k")?,
            k_norm_eps: match kind.eps {
                KeyEps::Fixed(eps) => eps,
                KeyEps::Read { default: None } => req_f32(file, &eps)?,
                KeyEps::Read { default: Some(d) } => file.metadata_f32(&eps).unwrap_or(d),
                KeyEps::Rms => rms_eps,
            },
            rope: rope.map(|r| r.paired(kind.pairs)),
            rope_from: match kind.turned {
                Turned::First => 0,
                Turned::Last => head_dim - n_rot,
            },
            rotated: kind.hadamard,
            k_norm_bias: true,
            pool: None,
        };
        match index.unrotatable() {
            Some(why) => Err(self.no(why)),
            None => Ok(index),
        }
    }

    /// Of a graph that gives every layer the first one's experts
    /// (`n_ff_exp()`).
    pub fn one_expert_width(&self, header: &Header) -> Result<(), LoadError> {
        match header.n_ff_exp.iter().any(|&w| w != header.n_ff_exp[0]) {
            true => Err(self.no(format!(
                "`expert_feed_forward_length` differs between layers, and {} gives every layer \
                 the first one's",
                self.source
            ))),
            false => Ok(()),
        }
    }

    /// `load_arch_hparams` after the common loader's reads of the keys
    /// these graphs use. `layers` says what sets the layers apart.
    pub fn read(
        &self,
        file: &impl TensorSource,
        layers: impl FnOnce(&Trunk) -> Result<Layers, LoadError>,
    ) -> Result<Header, LoadError> {
        let (mut header, heads, n_ctx_train) = self.without_attention(file)?;
        let (n_embd, rms_eps) = (header.hp.n_embd, header.hp.rms_eps);
        let attn = self.attention(file, n_embd, heads[0], rms_eps)?;
        header.index = match self.indexers(file) {
            Some(kind) => Some(self.index_dims(file, kind, attn.shape.rope.as_ref(), rms_eps)?),
            None => None,
        };
        Layers {
            attn: header.attn,
            own_indexer: header.own_indexer,
            delta: header.delta,
        } = layers(&Trunk {
            n_layer: header.hp.n_layer,
            n_ctx_train,
            heads,
            attn,
        })?;
        Ok(header)
    }

    /// The header with nothing of the attention in it, `attention.head_count`
    /// layer by layer, and `context_length`.
    pub fn without_attention(
        &self,
        file: &impl TensorSource,
    ) -> Result<(Header, Vec<usize>, u64), LoadError> {
        let (arch, key) = (self.arch, |name: &str| self.key(name));
        let n_all = req_u64(file, &key("block_count"))? as usize;
        let trunk = trunk_layers(file, arch, n_all)?;
        let n_layer = trunk.n_layers;
        let experts = crate::expert_counts::read_expert_counts(file, arch, n_all)?;
        let n_ctx_train = req_u64(file, &key("context_length"))?;
        let n_embd = self.count(file, "embedding_length")?;
        let rms_eps = req_f32(file, &key("attention.layer_norm_rms_epsilon"))?;
        let name = key("expert_feed_forward_length");
        let n_ff_exp =
            read_u64_per_layer(file, &name, n_all)?.ok_or(LoadError::MissingHparam(name))?;
        let n_expert_shared = match self.shared_optional {
            true => req_u64(file, &key("expert_shared_count"))? as usize,
            false => self.count(file, "expert_shared_count")?,
        };
        let n_ff_shexp = n_ff_exp.iter().map(|&w| w as usize * n_expert_shared);
        let n_ff_shexp = n_ff_shexp.collect();
        let opt = |name: &str| file.metadata_u64(&key(name)).unwrap_or(0) as usize;
        let n_dense = opt("leading_dense_block_count").min(n_layer);
        if n_dense < n_layer && experts.n_expert == 0 {
            return Err(self.no(format!(
                "layers {n_dense}..{n_layer} are routed (`leading_dense_block_count` = \
                 {n_dense}) but `expert_count` is 0: llama.cpp throws \"n_expert must be > 0\" \
                 ({})",
                self.source
            )));
        }
        let routing = Routing {
            n_expert_used: experts.uniform_used(arch)? as usize,
            gating: self.gating(file)?,
            weight_norm: (self.weights_normed
                || file
                    .metadata_bool(&key("expert_weights_norm"))
                    .unwrap_or(false))
            .into(),
            // 0 and 1 both leave the weights as they are.
            scale: file
                .metadata_f32(&key("expert_weights_scale"))
                .unwrap_or(0.0),
            groups: (
                experts.n_expert_groups as usize,
                experts.n_group_used as usize,
            ),
        };
        let heads = self.heads(file, &trunk)?;
        let header = Header {
            hp: MlaDsaHparams {
                arch,
                name: self.name,
                n_layer,
                n_embd,
                n_vocab: file
                    .find_tensor("token_embd.weight")
                    .and_then(|t| t.shape.get(1).copied())
                    .unwrap_or(0) as usize,
                rms_eps,
                n_expert: experts.n_expert as usize,
                logit_cap: None,
            },
            own_indexer: Vec::new(),
            delta: None,
            grouped: None,
            trunk,
            attn: Vec::new(),
            index: None,
            n_dense,
            n_ff: opt("feed_forward_length"),
            n_ff_exp,
            n_ff_shexp,
            routing,
            acts: vec![[GluAct::Swiglu; 2]; n_layer],
            expert_latent: None,
            residual_block: None,
            streams: None,
            bias_optional: self.bias_optional,
            looped: None,
            post_norms: false,
            engram: None,
        };
        Ok((header, heads, n_ctx_train))
    }
}
