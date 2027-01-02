//! frink-models: GGUF decoder, architecture registry, and structural
//! presets for frontier stacks (GLM / DeepSeek V4 / Kimi).
//!
//! Unconfirmed preset fields go in `best_effort_fields` and must be
//! overwritten from real `config.json` / GGUF metadata. Status of what
//! actually runs: `docs/MODELS.md`. Presets `glm_5_2` / `deepseek_v4_pro`
//! / `kimi_k3` are sketches for synthetic tests — not real-checkpoint
//! support. Dedicated engines live in `mla_dsa`, `kimi_*` and
//! `models::{deepseek4, glm5_next, inkling2, metis16, nemochonk, qwen4exp, rwkv, zaya1}`.

#![warn(clippy::undocumented_unsafe_blocks)]

pub mod act_layers;
pub mod adapter_switch;
pub mod alibi;
pub mod amd_npu;
pub mod arch;
pub mod attn_gate;
pub mod attn_temperature;
pub mod attn_value_scale;
pub mod bert_encoder;
mod bert_ffn;
pub mod bert_gguf_loader;
pub mod beside_attention;
pub mod block_residual;
mod c_number;
pub mod capability;
pub mod chat_prompt;
pub mod chat_template;
pub mod chunk_experts;
pub mod chunked_swa;
pub mod clamp_kqv;
pub mod config;
pub mod decoder;
mod decoder_encoder;
pub mod delta_attn;
pub mod device_budget;
pub mod dflash;
pub mod diffusion;
pub mod draft_model;
pub mod draft_shape;
pub mod dry;
pub mod eagle3;
pub mod embedding_model;
pub mod encoder;
pub mod engine;
pub mod engine_factory;
pub mod engram;
pub mod expert_counts;
pub mod expert_fit;
pub mod expert_norms;
pub mod expert_profile;
pub mod expert_widths;
pub mod fixed_rope;
pub mod gdn;
pub mod gdn_fused;
pub mod gdn_l2_eps;
pub mod gdn_out_gate;
/// A gated delta-net layer as the Metal prefill run takes it.
#[cfg(feature = "metal")]
mod gdn_prefill;

/// When a whole decoder layer can run in ONE Metal submission, and the
/// weights it takes. The refusals are exhaustive by construction.
#[cfg(feature = "metal")]
pub mod fused_layer;

/// The `-ctk` and `-ctv` value vocabulary, which is llama.cpp's.
pub mod cross_attention;
pub mod ctk;
/// What `--list-devices` prints, shared by both front ends.
pub mod devices;
pub mod gemma4_engine;
pub mod gemma4_gguf_loader;
#[cfg(feature = "metal")]
pub(crate) mod gemma4_metal;
pub mod gemma4_sequence;
pub mod gguf_tokenizer;
pub mod gpu_layers;
pub mod grammar;
pub mod grammar_sampler;
pub mod hadamard_fold;
pub mod hf_pull;
mod host_attention;
pub mod hrm;
#[cfg(feature = "hub")]
pub mod hub;
pub mod kda;
pub mod kimi_decoder;
pub mod kimi_generate;
pub mod kimi_loader;
pub mod kimi_tokenizer;
pub mod kimi_validate;
pub mod kv_budget;
pub mod kv_head_dims;
pub mod latent_moe;
pub mod layer_loops;
pub mod layer_shapes;
pub mod layer_spec;
/// MiniMax-01's lightning attention block.
pub mod learned_streams;
pub mod lightning;
pub mod loader;
pub mod logit_cap;
pub mod lora;
pub mod lora_attach;
pub mod mamba1;
pub mod mamba2;
/// Metal launch descriptions built from a `WeightMatrix`, in one place
/// because the decoder and the recurrent branch both read them.
#[cfg(feature = "metal")]
pub(crate) mod metal_launch;

/// The parts of a dedicated engine's device run that are not its graph's
/// own.
#[cfg(feature = "metal")]
pub(crate) mod device_plan;
pub mod mla;
pub mod mla_arch;
pub mod mla_dsa;
pub mod mla_gguf_loader;
pub mod mla_longrope;
pub mod mla_q_proj;
pub mod mla_yarn;
pub mod mmproj;
pub mod models;
pub mod moe_interleave;
pub mod moe_latent;
pub mod mrope;
pub mod mtp;
pub mod mtp_blocks;
pub mod mudd;
pub mod ngram_draft;
pub mod norm;
pub mod norm_sites;
pub mod normed_residual;
pub mod offload;
pub mod parallel_dense_ffn;
pub mod parallel_residual;
pub mod penalty_window;
pub mod plamo2_ssm;
mod pooled_index;
pub mod pooling;
pub mod position_embd;
pub mod post_norm;
pub mod prefix_cache;
pub mod proj_bias;
pub mod qk_layer_norm;
pub mod qkv_fused;
pub mod rank_head;
pub mod required_tensors;
pub mod rerank_pooler;
pub mod residency_report;
pub mod residual_form;
pub mod rope_factors;
pub mod rope_finetuned;
pub mod rope_layers;
pub mod rope_ntk_alpha;
pub mod rope_overrides;
mod routed_batch;
pub mod routed_weight_site;
pub mod router_input;
pub mod routing_counts;
pub mod routing_watch;
mod row_table;
pub mod safetensors_f32;
pub(crate) mod sampler_chain;
pub mod sampler_order;
pub mod sampling;
pub mod scalar_multipliers;
pub mod shared_gate;
pub mod shortconv;
pub mod skip_stream;
pub mod slot_bank;
mod sparse_index;
pub mod speculative;
pub mod ssm_block;
pub mod stop_strings;
pub mod stream_head;
pub mod sub_norms;
pub mod swa_geometry;
pub mod swa_head_dims;
pub mod swa_layers;
pub mod tapped_drafter;
pub mod template_flags;
pub mod tensor_dump;
pub mod tensor_role;
#[cfg(test)]
pub(crate) mod test_source;
pub mod text_loop;
pub mod text_specials;
pub mod tokenizer;
pub mod unread_tensors;
pub mod utf8_stream;
pub mod value_anchor;
pub mod value_embd;
pub mod value_experts;
pub mod value_residual;
pub mod vision;
pub mod vl_engine;
pub mod weight_scales;
pub mod weightless_qk_norm;
pub mod xsa;
pub mod yarn_magnitude;

pub use bert_encoder::{BertEncoder, BertHparams, BertLayer};
pub use bert_gguf_loader::{load_bert_encoder_from_path, read_bert_hparams, BERT_ARCH};
pub use capability::{
    architecture_catalog, coverage_report_markdown, resolve_architecture, resolve_profile,
    ArchPath, ArchProfile, ArchScope, DecoderFamily, MemoryKind, QkNormStyle,
};
pub use config::{deepseek_v4_pro, glm_5_2, kimi_k3, FfnActivation, ModelConfig, RopeLayout};
pub use decoder::{Decoder, GreedyRun, LaneRows, MultiSeqKv, StepFailed};
pub use device_budget::{BudgetBackend, DeviceBudget};
pub use draft_model::{DraftModelSpeculator, DraftWeights, VocabMismatch};
pub use embedding_model::{is_embedding_arch, EmbedError, EmbeddingModel};
pub use encoder::{EncodeError, PairSequence, TextEncoder};
pub use engine::{
    Engine, ExpertMap, KimiEngine, MlaDenseFfn, MlaEngine, MlaLayerFfn, MlaLayerWeights, MlaMoeFfn,
    MlaMoeRuntime, TextTokenizer,
};
pub use engine_factory::{
    ensure_generic_decoder, is_host_only_arch, load_deepseek4_engine_from_path,
    load_gemma4_engine_from_path, load_glm5_next_engine_from_path, load_inkling2_engine_from_path,
    load_metis16_engine_from_path, load_mla_dsa_engine_from_path, load_mla_engine_from_path,
    load_nemochonk_engine_from_path, load_qwen4exp_engine_from_path, load_rwkv_engine_from_path,
    load_t5_engine_from_path, load_zaya1_engine_from_path, metal_only_engine_issue,
    select_engine_kind, EngineSelectError, SelectedEngineKind, ServedEngine,
};
pub use gemma4_engine::{Gemma4Engine, Gemma4Hparams, GEMMA4_ARCHES};
pub use gemma4_sequence::Gemma4Sequence;
pub use gguf_tokenizer::GgufTokenizer;
pub use kv_budget::{
    engine_kv_dtype, host_flash_attn, host_flash_attn_from_env, host_kv_dtype, host_kv_types,
    host_kv_types_from_env, kv_types_from_env, refuse_flash_attn_off, Ceiling, ContextCap,
    ContextFit, KvBudget, KvBudgetError, KvElem, KvLayout, KvResidency, KvShape,
    CTX_AUTO_GRANULARITY, FLASH_ATTN_ENV,
};
pub use loader::LoadError;
pub use mla_dsa::engine::MlaDsaEngine;
pub use models::deepseek4::{
    is_deepseek4_arch, Deepseek4Engine, Deepseek4Hparams, DEEPSEEK41_ARCH, DEEPSEEK4_ARCH,
};
pub use models::gemma4_assistant::{
    Gemma4Assistant, Gemma4AssistantDrafter, GEMMA4_ASSISTANT_ARCH,
};
pub use models::glm5_next::{Glm5NextEngine, Glm5NextHparams, GLM5_NEXT_ARCH};
pub use models::glm_dsa::GLM_DSA_ARCH;
pub use models::inkling2::{Inkling2Engine, Inkling2Hparams, INKLING2_ARCHES};
pub use models::metis16::{Metis16Engine, Metis16Hparams, METIS16_ARCH};
pub use models::nemochonk::{NemochonkEngine, NemochonkHparams, NEMOCHONK_ARCH};
pub use models::qwen4exp::{
    Qwen4expDrafter, Qwen4expEngine, Qwen4expHead, Qwen4expHparams, Qwen4expSequence, QWEN4EXP_ARCH,
};
pub use models::rwkv::{RwkvEngine, RwkvHparams, RWKV_ARCHES};
pub use models::t5::T5Engine;
pub use models::zaya1::{Zaya1Engine, Zaya1Hparams, ZAYA1_ARCH};
pub use norm::NormOp;
pub use penalty_window::PenaltyWindow;
pub use pooling::{l2_normalize, pool, PoolingError, PoolingType};
pub use prefix_cache::{
    HeldPrefix, ImageId, ImageKey, PrefixCache, PrefixCacheStats, PrefixMatch, PromptKey, Scope,
};
pub use rank_head::{load_rank_head, RankHead};
pub use rerank_pooler::{splice_pooler, SpliceError, SplicedPooler};
pub use sampler_order::{ChainStep, SamplerName, SamplerOrder, SamplerOrderError};
pub use sampling::{sampling_distribution, Sampler, SamplingParams};
pub use speculative::{
    speculative_decode, speculative_decode_with, Drafter, PromptLookupSpeculator,
    SpeculativeDecodeResult, SpeculativeOptions,
};
pub use tensor_role::TensorRole;
pub use tokenizer::{
    ByteTokenizer, GgufBpeTokenizer, GgufPlamo2Tokenizer, GgufRwkvTokenizer, GgufSpmTokenizer,
    GgufUnigramTokenizer, GgufWordPieceTokenizer, NormalizerOptions, TokenizerLoadError,
};

#[cfg(feature = "metal")]
pub use frink_metal::attn::{metal_greedy_argmax_active, set_metal_greedy_argmax};
