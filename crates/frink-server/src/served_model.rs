//! The loaded checkpoint behind every route: one enum over the engines
//! that can serve, and what each can say about itself.

use super::*;

/// The loaded model: immutable once built, so it needs no lock at all --
/// just cheap `Arc` sharing across concurrent request tasks. Two real
/// checkpoint shapes exist (see `model::LoadedModel`'s doc comment for
/// why `FRINK_MODEL_PATH` picks between them); everything that isn't
/// engine-specific (chat template, tokenizer kind reporting, whether
/// this is the synthetic demo) goes through the small inherent methods
/// below rather than being matched on ad hoc at every call site.
#[allow(clippy::large_enum_variant)] // KimiEngine/MlaEngine dwarf Arc<Decoder>; boxing would churn call sites
pub(crate) enum Model {
    Gguf(GgufModel),
    Kimi(KimiModel),
    Mla(EngineModel<MlaEngine>),
    Gemma4(EngineModel<Gemma4Engine>),
    MlaDsa(EngineModel<frink_models::MlaDsaEngine>),
    Inkling2(EngineModel<Inkling2Engine>),
    Deepseek4(EngineModel<Deepseek4Engine>),
    Nemochonk(EngineModel<NemochonkEngine>),
    Zaya1(EngineModel<Zaya1Engine>),
    Metis16(EngineModel<Metis16Engine>),
    Rwkv(EngineModel<RwkvEngine>),
    Qwen4exp(Qwen4expModel),
    Glm5Next(EngineModel<Glm5NextEngine>),
}

pub(crate) struct GgufModel {
    pub(crate) decoder: Arc<Decoder>,
    pub(crate) tokenizer: Arc<ServerTokenizer>,
    pub(crate) stop_tokens: StopTokens,
    pub(crate) bos_id: Option<usize>,
    pub(crate) facts: model::GgufFacts,
    pub(crate) is_synthetic: bool,
    pub(crate) chat_template: chat_template::PromptTemplate,
    /// `--model-draft`, checked against this model when it was
    /// activated (`server_draft::ServerDraft::check`).
    pub(crate) draft: Option<server_draft::ServerDraft>,
    /// The projector it was loaded with, by `--mmproj` at startup
    /// (`media::projector_for`) or by `/admin/models/load`
    /// (`media::projector_for_load`). `None` refuses an image.
    pub(crate) mmproj: Option<Arc<media::ImageEncoder>>,
}

pub(crate) struct KimiModel {
    pub(crate) engine: KimiEngine,
    pub(crate) tokenizer: KimiTokenizer,
    pub(crate) stop_tokens: StopTokens,
    pub(crate) chat_template: chat_template::PromptTemplate,
}

/// A GGUF on one of the dedicated engines (MLA, Gemma-4, GLM-5.2,
/// Inkling 2). The loaded shape is served as it is: one struct for every
/// such engine, so what a route reads from one cannot differ from what
/// it reads from another.
pub(crate) type EngineModel<E> = model::EngineLoaded<E>;

/// Qwen4, the dedicated engine that is drafted for.
pub(crate) struct Qwen4expModel {
    pub(crate) loaded: EngineModel<Qwen4expEngine>,
    /// Checked against this model when it was activated, as
    /// [`GgufModel::draft`].
    pub(crate) draft: Option<server_draft::ServerDraft>,
    /// As [`GgufModel::mmproj`].
    pub(crate) mmproj: Option<Arc<media::ImageEncoder>>,
}

/// Everything a route reads from a dedicated engine's model except the
/// engine itself, borrowed. [`Model::view`] produces it, so each
/// accessor below has three arms whatever the number of engines, and a
/// new engine is one arm in `view` and one in `run_generation_emit`.
pub(crate) struct EngineView<'a> {
    pub(crate) tokenizer: &'a ServerTokenizer,
    pub(crate) bos_id: Option<usize>,
    pub(crate) name: &'a str,
    pub(crate) chat_template: &'a chat_template::PromptTemplate,
    pub(crate) vocab_size: usize,
    pub(crate) stop_tokens: &'a StopTokens,
    pub(crate) suppressed: &'a SuppressedTokens,
    pub(crate) experts: &'a dyn Experts,
}

/// [`frink_models::Engine::expert_map`] without the engine's own types.
pub(crate) trait Experts {
    fn map(&self) -> frink_models::ExpertMap;
}

impl<E: frink_models::Engine> Experts for E {
    fn map(&self) -> frink_models::ExpertMap {
        self.expert_map()
    }
}

impl<E: frink_models::Engine> model::EngineLoaded<E> {
    pub(crate) fn view(&self) -> EngineView<'_> {
        EngineView {
            tokenizer: &self.tokenizer,
            bos_id: self.bos_id,
            name: self.name.as_str(),
            chat_template: &self.chat_template,
            vocab_size: frink_models::Engine::vocab_size(&self.engine),
            stop_tokens: &self.stop_tokens,
            suppressed: &self.suppressed,
            experts: &self.engine,
        }
    }
}

/// [`Model`] by what its routes read: the generic decoder, Kimi (its
/// own tokenizer and a checkpoint directory), or a dedicated GGUF engine.
pub(crate) enum ModelView<'a> {
    Gguf(&'a GgufModel),
    Kimi(&'a KimiModel),
    Engine(EngineView<'a>),
}

impl Model {
    pub(crate) fn view(&self) -> ModelView<'_> {
        match self {
            Model::Gguf(m) => ModelView::Gguf(m),
            Model::Kimi(m) => ModelView::Kimi(m),
            Model::Mla(m) => ModelView::Engine(m.view()),
            Model::Gemma4(m) => ModelView::Engine(m.view()),
            Model::MlaDsa(m) => ModelView::Engine(m.view()),
            Model::Inkling2(m) => ModelView::Engine(m.view()),
            Model::Deepseek4(m) => ModelView::Engine(m.view()),
            Model::Nemochonk(m) => ModelView::Engine(m.view()),
            Model::Zaya1(m) => ModelView::Engine(m.view()),
            Model::Metis16(m) => ModelView::Engine(m.view()),
            Model::Rwkv(m) => ModelView::Engine(m.view()),
            Model::Qwen4exp(m) => ModelView::Engine(m.loaded.view()),
            Model::Glm5Next(m) => ModelView::Engine(m.view()),
        }
    }

    /// Whether an image reaches this model: a projector was
    /// loaded with it (`/props`' `modalities.vision`).
    pub(crate) fn has_vision(&self) -> bool {
        self.mmproj().is_some()
    }

    /// The projector this model was loaded with.
    pub(crate) fn mmproj(&self) -> Option<&media::ImageEncoder> {
        match self {
            Model::Gguf(m) => m.mmproj.as_deref(),
            Model::Qwen4exp(m) => m.mmproj.as_deref(),
            _ => None,
        }
    }

    /// The file of [`Self::mmproj`].
    pub(crate) fn mmproj_path(&self) -> Option<&std::path::Path> {
        self.mmproj().map(|encoder| encoder.path.as_path())
    }

    pub(crate) fn chat_template(&self) -> chat_template::PromptTemplate {
        match self.view() {
            ModelView::Gguf(m) => m.chat_template.clone(),
            ModelView::Kimi(m) => m.chat_template.clone(),
            ModelView::Engine(m) => m.chat_template.clone(),
        }
    }

    /// The model's end-of-generation tokens, ascending: the set a stop
    /// is decided on, and the set `ignore_eos` bans
    /// (`crate::logit_bias::LogitBias::ban_end_of_generation`).
    pub(crate) fn end_of_generation(&self) -> Vec<usize> {
        match self.view() {
            ModelView::Gguf(m) => m.stop_tokens.sorted_ids(),
            ModelView::Kimi(m) => m.stop_tokens.sorted_ids(),
            ModelView::Engine(m) => m.stop_tokens.sorted_ids(),
        }
    }

    /// The tokens llama-server writes only under `--special`.
    pub(crate) fn control_tokens(&self) -> frink_models::tokenizer::HiddenTokens {
        match self.view() {
            ModelView::Gguf(m) => m.tokenizer.control_tokens(),
            ModelView::Kimi(m) => m.tokenizer.control_tokens(),
            ModelView::Engine(m) => m.tokenizer.control_tokens(),
        }
    }

    /// The tokens the checkpoint is never to sample. `None` for a Kimi
    /// directory, which has no GGUF header to list them.
    pub(crate) fn suppressed_tokens(&self) -> Option<&SuppressedTokens> {
        match self.view() {
            ModelView::Gguf(m) => Some(&m.facts.suppressed),
            ModelView::Kimi(_) => None,
            ModelView::Engine(m) => Some(m.suppressed),
        }
    }

    /// Kimi K3 and the dedicated GGUF engines have no synthetic-weight
    /// demo path through this server (unlike GGUF, which falls back to
    /// one when `FRINK_MODEL_PATH` is unset) -- a loaded one is always a
    /// real checkpoint.
    pub(crate) fn is_synthetic(&self) -> bool {
        match self.view() {
            ModelView::Gguf(m) => m.is_synthetic,
            ModelView::Kimi(_) | ModelView::Engine(_) => false,
        }
    }

    pub(crate) fn tokenizer_kind(&self) -> &'static str {
        match self.view() {
            ModelView::Gguf(m) => m.tokenizer.kind(),
            ModelView::Kimi(_) => "kimi-tiktoken-bpe",
            ModelView::Engine(m) => m.tokenizer.kind(),
        }
    }

    /// The routed experts and where the model computes, as its engine says.
    pub(crate) fn expert_map(&self) -> frink_models::ExpertMap {
        match self.view() {
            ModelView::Gguf(m) => m.decoder.map(),
            ModelView::Kimi(m) => m.engine.map(),
            ModelView::Engine(m) => m.experts.map(),
        }
    }

    pub(crate) fn name(&self) -> &str {
        match self.view() {
            ModelView::Gguf(m) => &m.decoder.config.name,
            ModelView::Kimi(_) => "kimi-k3",
            ModelView::Engine(m) => m.name,
        }
    }

    /// `specials` is llama.cpp's `parse_special`, and each caller is
    /// matched to the llama.cpp server site it mirrors
    /// (`tools/server/server-context.cpp` unless said otherwise):
    ///
    /// * a prompt, rendered from a chat template or given raw --
    ///   `/v1/chat/completions`, `/v1/completions`, `/v1/messages`,
    ///   `count_tokens`, slot save: `Parse`, as
    ///   `tokenize_input_prompts(..., true, true)` does for both
    ///   completion routes. llama.cpp's server does NOT tokenize a
    ///   message's content separately from the template around it, so
    ///   neither does this one; a document that mentions `<|im_end|>`
    ///   inside a chat message is parsed on both engines. Doing better
    ///   would need the template renderer to hand back which spans are
    ///   content, and is deliberately not done here so the two engines
    ///   agree about the prompt.
    /// * pooled decoder embeddings: `Parse` (`handle_embeddings_impl`).
    /// * `/v1/tokenize`: the request's own `parse_special`, default
    ///   `true` (`json_value(body, "parse_special", true)`).
    /// * DRY sequence breakers: `AsText`
    ///   (`llama-sampler.cpp`: `vocab.tokenize(str, false, false)`).
    /// * a text `logit_bias` key: `AsText` (`server-schema.cpp`:
    ///   `common_tokenize(ctx.vocab, key, false)`, `parse_special`
    ///   defaulting to false).
    /// * a stop string that is one token: `Parse`. This is frink's own
    ///   mechanism (llama.cpp matches stop strings on decoded text and
    ///   tokenizes them only to trim `n_probs`), and a caller who names
    ///   `<|eot_id|>` as a stop means the token.
    /// * a tool-call opener that anchors the paged KV window: `Parse`,
    ///   because the opener is a special token where the family has one.
    pub(crate) fn encode(&self, text: &str, specials: SpecialTokens) -> Vec<usize> {
        match self.view() {
            ModelView::Gguf(m) => m.tokenizer.encode(text, specials),
            ModelView::Kimi(m) => m
                .tokenizer
                .encode(text, specials)
                .into_iter()
                .map(|id| id as usize)
                .collect(),
            ModelView::Engine(m) => m.tokenizer.encode(text, specials),
        }
    }

    /// The BOS id the generation path would prepend, or `None` when
    /// this checkpoint's own metadata says not to prepend one.
    ///
    /// Read by `/tokenize`'s `add_special`, so that endpoint reports
    /// the prompt the model would actually be given rather than a
    /// second opinion about it. Kimi has no BOS id plumbed through the
    /// server -- `run_generation` passes `None` for it -- and this
    /// agrees with that rather than inventing one.
    pub(crate) fn bos_id(&self) -> Option<usize> {
        match self.view() {
            ModelView::Gguf(m) => m.bos_id,
            ModelView::Kimi(_) => None,
            ModelView::Engine(m) => m.bos_id,
        }
    }

    /// The prompt as llama-server echoes it: `ids` detokenized with
    /// the specials written out (`server_tokens::detokenize(ctx, true)`).
    /// See [`model::ServerTokenizer::render`].
    pub(crate) fn render(&self, ids: &[usize]) -> String {
        match self.view() {
            ModelView::Gguf(m) => m.tokenizer.render(ids),
            ModelView::Kimi(m) => {
                let ids32: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
                m.tokenizer.render(&ids32)
            }
            ModelView::Engine(m) => m.tokenizer.render(ids),
        }
    }

    pub(crate) fn decode(&self, ids: &[usize]) -> String {
        match self.view() {
            ModelView::Gguf(m) => m.tokenizer.decode(ids),
            ModelView::Kimi(m) => {
                let ids32: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
                m.tokenizer.decode(&ids32)
            }
            ModelView::Engine(m) => m.tokenizer.decode(ids),
        }
    }

    /// Final-normed last-layer hidden states for GGUF Decoder only.
    /// Returns `None` for engines without a hidden-state hook (e.g. Kimi/MLA/GLM).
    pub(crate) fn embed_tokens(&self, tokens: &[usize]) -> Option<Vec<Vec<f32>>> {
        match self.view() {
            ModelView::Gguf(m) => {
                let mut caches: Vec<_> = m.decoder.config.new_kv_caches();
                Some(m.decoder.forward_hidden_batch(tokens, 0, &mut caches))
            }
            ModelView::Kimi(_) | ModelView::Engine(_) => None,
        }
    }

    /// What the generic GGUF's header said beside the weights
    /// ([`model::GgufFacts`]): its FIM tokens and file type. `None` for
    /// the dedicated engines, whose loaders do not read them.
    pub(crate) fn gguf_facts(&self) -> Option<&model::GgufFacts> {
        match self.view() {
            ModelView::Gguf(m) => Some(&m.facts),
            ModelView::Kimi(_) | ModelView::Engine(_) => None,
        }
    }

    /// The generic GGUF decoder, when that is what is loaded.
    ///
    /// `None` for the dedicated engines (Kimi, MLA, Gemma-4, GLM-5.2,
    /// Inkling 2): they hold their own KV in their own shape, and
    /// [`crate::slots`]'s file format describes the generic one.
    pub(crate) fn gguf_decoder(&self) -> Option<&Arc<Decoder>> {
        match self.view() {
            ModelView::Gguf(m) => Some(&m.decoder),
            ModelView::Kimi(_) | ModelView::Engine(_) => None,
        }
    }

    pub(crate) fn vocab_size(&self) -> Option<usize> {
        match self.view() {
            ModelView::Gguf(m) => Some(m.decoder.config.vocab_size),
            ModelView::Kimi(m) => Some(m.tokenizer.vocab_size()),
            ModelView::Engine(m) => Some(m.vocab_size),
        }
    }

    /// True when this checkpoint carries a real vocabulary rather than
    /// the byte-level fallback the synthetic-weight demo model uses.
    ///
    /// Read by the DRY sampler, whose sequence breakers are strings that
    /// only mean something against a real tokenizer; see
    /// [`frink_models::dry::DryVocabMissing`].
    pub(crate) fn has_real_vocabulary(&self) -> bool {
        match self.view() {
            ModelView::Gguf(m) => !matches!(*m.tokenizer, model::ServerTokenizer::Byte),
            ModelView::Kimi(_) => true,
            ModelView::Engine(m) => !matches!(m.tokenizer, model::ServerTokenizer::Byte),
        }
    }
}

/// What the DRY sampler needs to tokenise its sequence breakers.
///
/// One trait, two implementations (the CLI's `GgufTokenizer` has the
/// other), so `--dry-sequence-breaker` and the `dry_sequence_breakers`
/// request field cannot come to mean different things.
/// So a route can tokenize a prompt through [`prompt_input::Prompt`]
/// exactly as the decode will, rather than restating its BOS rule.
impl frink_models::TextTokenizer for Model {
    fn encode(&self, text: &str, specials: SpecialTokens) -> Vec<usize> {
        Model::encode(self, text, specials)
    }

    fn decode(&self, ids: &[usize]) -> String {
        Model::decode(self, ids)
    }
}

impl frink_models::dry::DryVocab for Model {
    fn n_tokens(&self) -> usize {
        self.vocab_size().unwrap_or(0)
    }

    fn detokenize(&self, token: usize) -> String {
        self.decode(&[token])
    }

    fn tokenize(&self, text: &str) -> Vec<usize> {
        self.encode(text, SpecialTokens::AsText)
    }
}
