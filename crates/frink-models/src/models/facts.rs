//! [`ArchFacts`]: everything `ModelConfig::from_gguf` knows about an
//! architecture before it reads the file, in one value.
//!
//! Part of ADR 0003 (#403). The facts
//! are built by [`ArchFacts::from_tables`] from the same name-keyed
//! tables the loader used to call one at a time, so nothing about an
//! answer changes; what changes is that the loader reads one value, and
//! a later `models/<arch>.rs` can supply that value without editing a
//! dozen tables.
//!
//! Field groups follow the table families. Every row type is today's.
//! [`ArchFacts::DEFAULT`] is what a name absent from every table gets,
//! and a test holds it to that.
//!
//! Two names reach the loaders (plan risk 1). `ModelConfig::from_gguf`
//! and `Decoder::from_gguf`'s `family` / `memory` build the facts from
//! the RAW `general.architecture`; the decoder's tensor rows
//! ([`TensorFacts`]) come from the CANONICAL one
//! (`capability::canonical_architecture`), so an alias reads the tables
//! of the graph llama.cpp computes for it.
//!
//! What is NOT here yet (still keyed on the name at the call site):
//! every resolver that reads the file or takes a hyperparameter beside
//! the name (`mtp_blocks::trunk_layers`, `kv_head_dims`, `clamp_kqv`,
//! `swa_geometry::rotary_widths`, the decoder's `load_*` helpers, ...).

use frink_gguf::{GgufValue, TensorSource};
use frink_moe::{GatingFunction, SelectionRule};

use crate::capability::{ArchProfile, DecoderFamily, SwaPattern, SwaWindowOverride};
use crate::layer_shapes::ZeroKvLayer;
use crate::norm_sites::NormSites;
use crate::proj_bias::Presence;
use crate::rope_layers::RopeLayers;
use crate::router_input::RouterInput;
use crate::scalar_multipliers::MultiplierSupport;

/// The per-architecture facts the loaders read.
#[derive(Debug, Clone, Copy)]
pub struct ArchFacts {
    /// The catalog row (`capability::resolve_profile`). `None` is an
    /// unknown name, which the loader refuses first.
    pub profile: Option<&'static ArchProfile>,
    /// `capability::is_audited_generic`: the registry definition has
    /// evidence.
    pub audited: bool,
    pub moe: MoeFacts,
    pub swa: SwaFacts,
    pub ffn: FfnFacts,
    pub norm: NormFacts,
    pub scaling: ScalingFacts,
    pub topology: TopologyFacts,
    pub tensors: TensorFacts,
    pub rules: HparamRules,
}

/// MoE routing rows (`loader/arch_tables.rs`, `routed_weight_site`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeFacts {
    /// `SIGMOID_GATING_ARCHITECTURES`: sigmoid when the file has no key.
    pub sigmoid_by_default: bool,
    /// The gating LITERAL the graph passes into `build_moe_ffn`, which
    /// wins over the file's `expert_gating_func`. Measured over every
    /// `build_moe_ffn(` call site: four SIGMOID literals at `604cc430`,
    /// three of them on this loader (`mimo2`, `llama4`, `nemotron_h_moe`);
    /// the SOFTMAX literals are not stated, because every converter for
    /// them writes no key or SOFTMAX, so key and literal agree, except
    /// `maion-coder`'s (`maion-coder.cpp:128`), whose fixture writes a
    /// SIGMOID key to show the graph never reads it.
    pub gating_literal: Option<GatingFunction>,
    /// `load_arch_hparams` reads `{arch}.expert_weights_norm`
    /// (`LLM_KV_EXPERT_WEIGHTS_NORM`); elsewhere `norm_w` is the graph's
    /// literal ([`Self::no_topk_renormalize`]) whatever the file says.
    pub reads_expert_weights_norm: bool,
    /// `load_arch_hparams` reads `{arch}.expert_weights_scale`
    /// (`LLM_KV_EXPERT_WEIGHTS_SCALE`); elsewhere the key is dead upstream,
    /// the field stays 0 and the multiply is skipped. Found by `mimo2`'s
    /// fixture: `mimo2.cpp` reads the key nowhere.
    pub reads_expert_weights_scale: bool,
    /// The graph passes `norm_w = false` into `build_moe_ffn`, so the
    /// selected experts' weights are NOT renormalised when the file has
    /// no `expert_weights_norm` key (GGUF carries no other key for it:
    /// it is hardcoded per graph upstream and in HF). Getting it wrong
    /// silently changes every MoE layer of a file that loads fine:
    /// OLMoE and Qwen1.5-MoE emitted garbage, and `deepseek` (V1,
    /// `deepseek.cpp:145-155`, whose converter never writes the key)
    /// renormalised where llama.cpp does not. `qwen2moe`, `olmoe`,
    /// `deepseek`, `jamba` and `llama4` state it.
    pub no_topk_renormalize: bool,
    /// The graph ignores `leading_dense_block_count` (`bailingmoe`,
    /// `bienenelfe1`, stated in `crate::models`).
    pub leading_dense_key_is_inert: bool,
    /// `routed_weight_site::weight_before_ffn`.
    pub routed_weight_before_ffn: bool,
    /// `router_input::router_input`.
    pub router_input: RouterInput,
    /// Where `exp_probs_b` enters the top-k ([`SelectionRule`]). No
    /// legacy table names the other rule: every tabled row is
    /// `BiasAfterGating`, `build_moe_ffn`'s own.
    pub selection: SelectionRule,
    /// `moe_interleave`: the llama.cpp lines when the loader honours
    /// `interleave_moe_layer_step` (`llama4`).
    pub interleave_step_honoured: Option<&'static str>,
    /// `moe_interleave`: `ernie4-5.cpp:11` reads `interleave_moe_layer_step`
    /// as a REQUIRED key even though its loader does not branch on it
    /// (`ernie4_5-moe`).
    pub interleave_step_required: bool,
    /// `moe_latent`: the llama.cpp lines where the graph runs its routed
    /// experts in `moe_latent_size` between `ffn_latent_down` and
    /// `ffn_latent_up` (`maion-coder`). `None` refuses the key by name.
    pub latent: Option<&'static str>,
    /// `moe_latent`: the lines where a latent layer norms the experts'
    /// operand (`ffn_pre_exp_norm`) and each expert's output before its
    /// router weight (`ffn_post_exp_norm`), both REQUIRED (`muse-spark`).
    /// `None`: a latent layer has neither.
    pub latent_norms: Option<&'static str>,
    /// `value_experts`: the lines where the graph reads
    /// `attention.value_expert_count` / `value_expert_used_count` and
    /// routes each routed layer's V through that bank (`k2-horizon`).
    /// `None`: the keys are dead, as upstream.
    pub value_experts: Option<&'static str>,
    /// The lines where BOTH the tensor loader and the graph read the
    /// expert width per layer (`hparams.n_ff_exp(il)`, `clover-moe.cpp:
    /// 70`, `ergo.cpp:61`), so an `expert_feed_forward_length` ARRAY
    /// whose entries differ sizes each layer's experts by its own entry
    /// (`ModelConfig::expert_ffn_per_layer`). `None`: the graph reads
    /// layer 0's (`n_ff_exp()`), and a varying array is refused.
    pub per_layer_expert_width: Option<&'static str>,
    /// The lines where the graph norms each routed expert's output with
    /// a weight row PER EXPERT, and the shared expert's output with its
    /// own weight (`crate::expert_norms`, `ergo.cpp:68,72,161,170`):
    /// both tensors are then REQUIRED on a routed layer. `None`: neither
    /// is created.
    pub expert_norms: Option<&'static str>,
    /// `chunk_experts`: the lines where the graph runs a second bank of
    /// experts, one a group, on the first one's routing (`grovemoe`).
    /// `None`: one bank.
    pub chunk_experts: Option<&'static str>,
    /// The shared-expert count the graph creates on every routed layer
    /// without reading `expert_shared_count` (`ergo.cpp:70-72` creates
    /// one, and nothing reads the key, so it is dead here too). `None`:
    /// the key, else the tensor probe.
    pub shared_expert_count_literal: Option<(usize, &'static str)>,
    /// `moe_interleave`: the lines where the graph runs a layer dense
    /// because the FILE has no `ffn_gate_inp` for it, with no key involved
    /// (`jamba`, `hy_v3`). `None`: every layer past the dense lead routes.
    pub dense_by_router_absence: Option<&'static str>,
    /// The selection bias's name after `blk.N.`. `exp_probs_b.bias`
    /// everywhere but `hy_v3`, which creates it with no suffix
    /// (`hy-v3.cpp:59`).
    pub selection_bias_tensor: &'static str,
}

/// [`MoeFacts::selection_bias_tensor`] of every graph but `hy_v3`.
pub const SELECTION_BIAS: &str = "exp_probs_b.bias";

/// Sliding-window rows (`capability`, `swa_geometry`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwaFacts {
    /// `capability::default_swa_layout`: the seeded period and phase.
    pub default_layout: Option<SwaPattern>,
    /// `swa_geometry::window_required`: the llama.cpp line, if the
    /// window key is REQUIRED.
    pub window_required: Option<&'static str>,
    /// `swa_geometry::swa_rope_base_required`.
    pub rope_base_required: Option<&'static str>,
    /// `swa_geometry::swa_layers_unscaled_rope`.
    pub layers_unscaled_rope: Option<&'static str>,
    /// `swa_geometry::full_layers_rotate_half`.
    pub full_layers_rotate_half: Option<&'static str>,
    /// `swa_geometry::swa_layers_drop_rope_factors`.
    pub layers_drop_rope_factors: Option<&'static str>,
    /// `capability::swa_rope_base_follows_model`.
    pub rope_base_follows_model: bool,
    /// `capability::swa_rope_scale_follows_model`.
    pub rope_scale_follows_model: bool,
    /// The llama.cpp line where `arch` seeds the sliding layers' RoPE
    /// base from the model's and never reads `rope.freq_base_swa`, so a
    /// file's key is dead. `None` where the key is read (the base loader
    /// does not read it; each graph's `load_arch_hparams` does or not).
    pub rope_base_key_unread: Option<&'static str>,
    /// `chunked_swa`: the literal chunk and the lines, for a CHUNKED
    /// window (`llama4`).
    pub chunked: Option<(usize, &'static str)>,
    /// `swa_layers::pattern_key_read`: how the graph reads
    /// `attention.sliding_window_pattern`.
    pub pattern_key_read: crate::swa_layers::PatternKeyRead,
    /// The lines where the graph sizes and views each layer's heads by
    /// `n_embd_head_k(il)` / `n_embd_head_v(il)`, so a sliding layer
    /// runs at `attention.key_length_swa` / `value_length_swa`
    /// (`crate::swa_head_dims`, `domyn-edge.cpp:42,87`). `None`: the
    /// graph reads layer 0's width, and a file whose `_swa` widths
    /// differ is refused (`swa_geometry::swa_geometry_refusal`).
    pub second_head_width: Option<&'static str>,
}

/// FFN rows, in the order the loader tests them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FfnFacts {
    /// `feed_forward_length` counts gate and up together, so each FFN
    /// matrix is half as wide (`crate::models::qwen`).
    pub length_counts_gate_and_up: bool,
    /// `capability::uses_geglu`.
    pub geglu: bool,
    /// The gated GELU is the erf form, `LLM_FFN_GELU_ERF`
    /// (`capability::uses_geglu_erf`).
    pub geglu_erf: bool,
    /// `capability::uses_relu_sqr`.
    pub relu_sqr: bool,
    /// `capability::uses_gelu_ungated`.
    pub gelu_ungated: bool,
    /// Which ungated GELU [`Self::gelu_ungated`] is depends on the file:
    /// `models::gptneox::ffn_activation` reads it.
    pub gelu_ungated_by_file: bool,
    /// `capability::uses_reglu`.
    pub reglu: bool,
    /// `act_layers::uses_xielu`.
    pub xielu: bool,
    /// `act_layers::reads_swiglu_clamps`.
    pub reads_swiglu_clamps: bool,
    /// `act_layers::CLAMP_BEFORE_SILU`: the clamped SwiGLU clamps the gate
    /// BEFORE the SiLU (`ggml_swiglu_clamp`).
    pub clamp_before_silu: bool,
    /// The lines where the graph reads `{arch}.swiglu_clamp`
    /// (`LLM_KV_SWIGLU_CLAMP`) for its DENSE FFN, clamping where the
    /// entry is above zero (`ricursive.cpp:7-12,207-209`,
    /// `act_layers::read_dense_swiglu_clamp`). `None`: the key is dead.
    pub dense_swiglu_clamp: Option<&'static str>,
}

/// Norm rows (`norm`, `sub_norms`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormFacts {
    /// `norm::NORM_BY_RMS_EPS_KEY`: a zero RMS epsilon means "absent".
    pub norm_by_rms_eps_key: bool,
    /// `sub_norms::block_sub_norms`.
    pub block_sub_norms: bool,
    /// `norm::post_norm_eps`: a LITERAL epsilon at the post-norm sites
    /// (`muse-glimmer.cpp:63`), else the model's.
    pub post_norm_eps_literal: Option<f32>,
    /// The line where the graph reads the post-norm epsilon from
    /// `{arch}.post_norm_epsilon`, REQUIRED (`muse-spark.cpp:5`). Never
    /// beside [`Self::post_norm_eps_literal`].
    pub post_norm_eps_key: Option<&'static str>,
    /// `post_norm`: the form of the two post-norm sites and the norm over
    /// the attention heads before `wo`.
    pub block_norms: crate::post_norm::BlockNorms,
    /// The line where the graph reads `{arch}.attention.group_norm_groups`
    /// and norms every site in that many slices
    /// (`crate::norm::NormFunction::RmsGrouped`, `k2-horizon.cpp:5`).
    pub rms_groups_key: Option<&'static str>,
}

/// Metadata-multiplier rows (`scalar_multipliers`, `capability`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScalingFacts {
    /// `scalar_multipliers::multiplier_support`.
    pub multipliers: MultiplierSupport,
    /// Both logit softcaps outside the Gemma family (`grok`,
    /// `muse-glimmer`).
    pub logit_softcap: bool,
    /// llama.cpp turns flash attention off for this architecture
    /// (`llama_init_from_model`: "flash_attn is not compatible with
    /// Grok").
    pub no_flash_attn: bool,
    /// The line where the graph multiplies Q by the attention score scale
    /// and then passes `kq_scale = 1` (`Decoder::attn_score`). `None`: the
    /// scale is `build_attn`'s operand.
    pub scales_query: Option<&'static str>,
    /// The lines where the graph reads `{arch}.final_logit_sigmoid_capping`
    /// and caps the logits as `a * sigmoid((x + b) / c)` in place of the
    /// tanh softcap (`crate::logit_cap`, `limite.cpp:11,255-261`). `None`:
    /// the key is dead.
    pub logit_sigmoid_cap: Option<&'static str>,
    /// `capability::embeddings_scaled_by_sqrt_n_embd` for the row's own
    /// family.
    pub embeddings_scaled_by_sqrt_n_embd: bool,
    /// `clamp_kqv`: `None` where the graph reads no clamp, else whether
    /// the key is REQUIRED.
    pub clamp_kqv: Option<bool>,
    /// `attn_temperature`: a LITERAL attention temperature, read from no
    /// key (`llama4`).
    pub attn_temperature_literal: Option<crate::attn_temperature::AttnTemperature>,
    /// `attn_temperature`: the temperature keys read as optional over the
    /// graph's own defaults, a zero value a throw (`beam`).
    pub attn_temperature_keyed: Option<crate::attn_temperature::KeyedTemperature>,
    /// `attn_value_scale`: reads `{arch}.attention.value_scale` and scales
    /// the attention branch after `wo` (`mimo2.cpp:14-17,180-183`).
    pub reads_attn_value_scale: bool,
    /// `rope_ntk_alpha`: the trained RoPE base is rescaled by
    /// `{arch}.rope.scaling.alpha` (`hunyuan-vl.cpp:8-12`, inherited by
    /// `hunyuan-dense`).
    pub rope_ntk_alpha: bool,
    /// `rope_factors`: whether the graph creates `rope_freqs.weight` and
    /// the LongRoPE pair, and whether `ggml_rope_ext` receives them.
    pub rope_factors: crate::rope_factors::RopeFactors,
}

/// Layer-topology rows read at config time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TopologyFacts {
    /// `layer_shapes::pure_recurrent_block`.
    pub pure_recurrent_block: Option<ZeroKvLayer>,
    /// `rope_layers::rope_pattern_read`.
    pub rope_pattern_read: crate::rope_layers::RopePatternRead,
    /// `skip_stream::has_skip_stream`: the normed embedding is added
    /// into every layer's output (`talkie.cpp:50-52,123-126`).
    pub skip_stream: bool,
    /// `mamba2::parallel_with_attention`.
    pub parallel_ssm: bool,
    /// `alibi`: how the graph arrives at its ALiBi bias, which positions
    /// the tokens in place of RoPE.
    pub alibi: Option<crate::alibi::MaxAlibiBias>,
    /// `parallel_residual`: attention and FFN read the same layer input
    /// and are summed into one residual add.
    pub parallel_residual: Option<&'static crate::parallel_residual::ParallelResidual>,
    /// `layer_shapes::PER_LAYER_SHAPE_ARCHS`: llama.cpp reads the head and
    /// FFN counts per layer; the note says where.
    pub per_layer_shapes: Option<&'static str>,
    /// `rope_finetuned::unrotated`: a file declaring
    /// `rope.scaling.finetuned = false` rotates nothing.
    pub rope_gated_on_finetuned: bool,
    /// `mtp_blocks::NEXTN_READERS`: `nextn_predict_layers` blocks are
    /// subtracted from the layer count.
    pub reads_nextn: bool,
    /// `kv_head_dims`: `attention.value_length` may differ from
    /// `attention.key_length` (`mimo2.cpp:47-48,52`).
    pub split_kv_head_dims: bool,
    /// `shortconv`: layers with `head_count_kv == 0` run a short
    /// convolution block (`lfm2`, `lfm2moe`, `lfm3`).
    pub shortconv: bool,
    /// `residual_form`: how each branch rejoins the stream (`beam.cpp:109-113`
    /// scales the stream too).
    pub residual_form: crate::residual_form::ResidualForm,
    /// `adapter_switch`: the lines where the graph reads `adapters.*`,
    /// substitutes activation tokens, runs a router attention layer past
    /// the last block and adds each token's adapter slot's LoRA delta to
    /// every projection (`graniteswitch`). `None`: the keys are dead.
    pub adapter_switch: Option<&'static str>,
    /// `mudd`: the lines where the graph reads `{arch}.mudd.*` and mixes
    /// earlier layers' inputs into each tapped layer's attention input and
    /// residual (`limite.cpp:18-29,69-74,117-157`). `None`: the keys and
    /// the tensors are dead, and a file carrying the tensors is refused as
    /// unread.
    pub mudd: Option<&'static str>,
    /// `embd_rows`: the lines where the graph takes an embedding row as
    /// its layer-0 input at a text position (an image's, through
    /// `mtmd_helper_eval_chunks` under `MTMD_POS_TYPE_NORMAL`), and what
    /// it does to a row that it does not do to a token. `None`: frink
    /// decodes no embedding rows through this graph, unless its M-RoPE
    /// row admits them (`crate::mrope::EmbeddingRowsRule`).
    pub text_position_embedding_rows: Option<&'static str>,
}

/// Decoder tensor-table rows (`Decoder::from_gguf`, canonical name).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TensorFacts {
    /// gpt-oss's four extra per-layer tensors (`decoder::GptOssWeights`).
    /// A name test, not a table: no other graph has them.
    pub gpt_oss_layers: bool,
    /// `norm_sites::NormSites::for_arch`: where each norm site is
    /// stored. The loader replaces `function` with the one the file
    /// decided (`ModelConfig::norm_function`).
    pub norm_sites: NormSites,
    /// `qk_layer_norm::per_head_layer_norm_lines`.
    pub per_head_layer_norm_qk: Option<&'static str>,
    /// `capability::uses_per_head_scalar_qk_gain`: one learned scalar
    /// per head on Q and a weightless K norm (`talkie.cpp:26,82-91`).
    pub per_head_scalar_qk_gain: bool,
    /// `capability::uses_per_head_distinct_qk_norm`.
    pub per_head_distinct_qk_norm: bool,
    /// `attn_gate::q_gate_interleaved`.
    pub q_gate_interleaved: bool,
    /// `norm_sites::post_norms_both_or_neither`.
    pub post_norms_both_or_neither: Option<&'static str>,
    /// `parallel_dense_ffn::shared_expert_sum_scale_row`.
    pub shared_expert_sum_scale: Option<f32>,
    /// `norm_sites::weightless_embedding_norm`.
    pub weightless_embedding_norm: bool,
    /// The per-head Q/K norm runs AFTER RoPE (`maincoder.cpp:78-95`,
    /// `hunyuan-moe.cpp:93-118`). No GGUF key states the order.
    pub qk_norm_after_rope: bool,
    /// `proj_bias::attn_out_presence`: `blk.N.attn_output.bias`.
    pub attn_out_bias: Option<Presence>,
    /// `proj_bias::ffn_presence`: the dense FFN biases, and
    /// whether `ffn_gate.bias` is among them.
    pub ffn_bias: Option<(Presence, bool)>,
    /// `proj_bias::output_presence`: `output.bias` on the LM head.
    pub output_bias: Option<Presence>,
    /// `position_embd`: a learned position table added to the
    /// embeddings, whether it is REQUIRED, and the llama.cpp lines.
    pub position_embd: Option<(Presence, &'static str)>,
    /// `attn_gate::attn_gate_spec`: the gate on the attention output.
    pub attn_gate: Option<crate::attn_gate::AttnGateSpec>,
    /// `qkv_fused::qkv_tensors`: which Q/K/V biases the graph
    /// creates, and how.
    pub qkv_tensors: crate::qkv_fused::QkvTensors,
    /// A present `blk.N.attn_norm_2` feeds attention and `attn_norm`
    /// moves to the FFN (`falcon.cpp:35-36,79-85,124`).
    pub attn_norm_2_feeds_attention: bool,
    /// `parallel_dense_ffn`: a dense FFN summed with the routed experts.
    pub parallel_dense: Option<&'static crate::parallel_dense_ffn::ParallelDenseFfn>,
    /// `shortconv`: the short-conv block's output is post-normed with
    /// `attn_post_norm` before the residual add (`lfm3.cpp:178-181`).
    pub conv_output_post_normed: bool,
    /// `unread_tensors`: per-layer tensor suffixes llama.cpp creates
    /// and never reads in its graph (`apertus`, `ernie4_5`, `ernie4_5-moe`,
    /// `falcon-h1`).
    pub unread_layer_tensors: &'static [&'static str],
    /// `required_tensors::OUTPUT_HEADS`: how the graph creates
    /// `output.weight` (tied fallback, REQUIRED, reverse tied as
    /// `codeshell.cpp:15-25`, or never), read by every loader through
    /// `required_tensors::load_output_head` (#670).
    pub output_head: crate::required_tensors::OutputHead,
    /// The graph sizes `output.weight` by `{arch}.vocab_size_out` and
    /// pads the logits to the vocabulary with `-FLT_MAX`, with its
    /// lines (`apertus` alone; `required_tensors::vocab_pad`). `None`:
    /// the key is dead, as `llama-model.cpp:1609` reads it for every
    /// architecture and only `apertus.cpp` uses it.
    pub vocab_size_out: Option<&'static str>,
    /// `value_residual`: the lines where the graph creates
    /// `attn_vres_lambda` and projects V from a mix of the normed input
    /// and the token embeddings (`ricursive.cpp:87,148-155`). `None`: the
    /// tensor is not read, and a file carrying it is refused as unread.
    pub value_residual: Option<&'static str>,
    /// `value_embd`: the lines where the graph creates `value_embd`
    /// (REQUIRED) and the optional per-layer `attn_ve_gate`, adding the
    /// token's row, gated per KV head, into V (`limite.cpp:41,59,104-106,
    /// 166-172`). `None`: neither tensor is read.
    pub value_embd: Option<&'static str>,
    /// `xsa`: the lines where the graph reads `attention.xsa_epsilon` and
    /// the optional per-layer `attn_xsa_alpha`, removing from each head's
    /// output its projection on the token's own normalised V
    /// (`limite.cpp:10,60,190-204`). `None`: neither is read.
    pub xsa: Option<&'static str>,
}

/// The decisions that are code rather than rows: each takes a
/// hyperparameter beside the architecture. `from_tables` points every
/// one at today's name-keyed function; a `models/<arch>.rs` will point
/// it at its own.
#[derive(Debug, Clone, Copy)]
pub struct HparamRules {
    /// `capability::swa_window_override(arch, n_layers)`, on the trunk:
    /// `exaone4.cpp:4`'s layer-count gate.
    pub swa_window_override: fn(&str, usize) -> SwaWindowOverride,
    /// `capability::attention_scale_override(arch, n_layers, n_embd,
    /// n_heads, head_dim)`: Gemma-2/3 27B and `jais`.
    pub attention_scale_override: fn(&str, usize, usize, usize, usize) -> Option<f32>,
    /// `rope_layers::rope_layers(arch, n_layers, has_window, n_dense_lead)`.
    pub rope_layers: fn(&str, usize, bool, usize) -> RopeLayers,
    /// The refusals in the architecture's own `load_arch_hparams` and
    /// `load_arch_tensors` that no table states: a REQUIRED key, a
    /// value the graph throws on, a REQUIRED tensor the generic loader
    /// treats as optional. `(file, arch, n_layers)`; `None` loads.
    pub load_checks: fn(&dyn TensorSource, &str, usize) -> Option<String>,
    /// The keys `load_arch_hparams` reads with `get_key` and no `false`,
    /// which no table states: `(key after "{arch}.", llama.cpp line)`.
    /// A file without one does not load upstream, so it is refused here
    /// ([`Self::refusal`]) rather than defaulted.
    pub required_keys: &'static [(&'static str, &'static str)],
    /// `weightless_qk_norm(arch, n_experts)`: Q and K normed with no
    /// weight (`llama4.cpp:43`).
    pub weightless_qk_norm: fn(&str, usize) -> crate::weightless_qk_norm::WeightlessQkNorm,
    /// The throws upstream that need the RESOLVED configuration, not the
    /// raw file: a key the graph holds to the sliding-layer pattern it
    /// resolved (`ricursive.cpp:30-47`). Run last in
    /// `ModelConfig::from_gguf`, on the config it built; `None` loads.
    pub config_checks: fn(&dyn TensorSource, &crate::ModelConfig) -> Option<String>,
}

/// [`HparamRules::config_checks`] for an architecture with none.
pub fn no_config_checks(_: &dyn TensorSource, _: &crate::ModelConfig) -> Option<String> {
    None
}

/// [`HparamRules::load_checks`] for an architecture with none.
pub fn no_load_checks(_: &dyn TensorSource, _: &str, _: usize) -> Option<String> {
    None
}

/// The `n_expert == 0` / `n_expert_used == 0` throw a MoE graph's
/// `load_arch_tensors` makes (`line`), for [`HparamRules::load_checks`].
///
/// Both counts as `LLAMA_LOAD_LOCALS` sees them: the common loader reads
/// `expert_count` and `expert_used_count` OPTIONAL into zero-filled slots
/// (`llama-model.cpp:1413-1415`), so an absent key is 0, and an array
/// `expert_used_count` is read at layer 0 (`hparams.n_expert_used()`,
/// `llama-hparams.cpp:82`). With `n_expert > 0` the common loader's own
/// `GGML_ASSERT(n_expert_used_max > 0)` (`llama-model.cpp:1446`) aborts
/// first (measured on the `*_noused` fixtures), so the message names both.
/// Through `ModelConfig::from_gguf` that assert is
/// `crate::expert_counts` and refuses first there too (#655); this throw
/// is what is left for a file with no experts at all.
pub fn zero_expert_refusal(file: &dyn TensorSource, arch: &str, line: &str) -> Option<String> {
    let count = |suffix: &str| match file.metadata(&format!("{arch}.{suffix}")) {
        Some(frink_gguf::GgufValue::Array(items)) => items.first().and_then(|v| v.as_u64()),
        Some(v) => v.as_u64(),
        None => None,
    };
    let n_expert = count("expert_count").unwrap_or(0);
    let n_expert_used = count("expert_used_count").unwrap_or(0);
    (n_expert == 0 || n_expert_used == 0).then(|| {
        format!(
            "`{arch}.expert_count` is {n_expert} and `{arch}.expert_used_count` is \
             {n_expert_used} (an absent key is 0); {line} throws unless both are > 0, and \
             llama-model.cpp:1446 asserts the used count positive wherever there are experts"
        )
    })
}

/// The two softcap files a graph that reads only the FINAL softcap
/// answers differently from the generic loader, for
/// [`HparamRules::load_checks`]: an attention softcap, which the loader
/// would apply (`ScalingFacts::logit_softcap`) and `graph` never reads,
/// and a negative final cap, which `final_lines` apply (`!= 0.0f`) and
/// the loader drops (it keeps a positive one only). `beam`, `muse-spark`.
pub fn softcap_refusal(
    file: &dyn TensorSource,
    arch: &str,
    graph: &str,
    final_lines: &str,
) -> Option<String> {
    let key = |s: &str| format!("{arch}.{s}");
    for k in ["attention.logit_softcapping", "attn_logit_softcapping"] {
        if file.metadata(&key(k)).is_some() {
            return Some(format!(
                "`{arch}.{k}` is declared; {graph} never reads an attention softcap and frink \
                 would apply it"
            ));
        }
    }
    file.metadata_f32(&key("final_logit_softcapping"))
        .filter(|&c| c < 0.0)
        .map(|cap| {
            format!(
                "final_logit_softcapping is {cap}; {final_lines} applies a negative cap and \
                 frink applies only a positive one"
            )
        })
}

/// The graph's `GGML_ASSERT(n_embd_head == n_embd_head_v())` and
/// `GGML_ASSERT(n_embd_head == n_rot)` (`line`: `flint.cpp:91-92`,
/// `maion-coder.cpp:74-75`), all three at layer 0
/// (`llama-graph.cpp:1770`, `llama-hparams.h:503-512`), with the
/// defaults `llama-model.cpp:1741-1778` gives each key. A sliding
/// layer 0 takes the `_swa` widths.
pub fn head_width_refusal(file: &dyn TensorSource, arch: &str, line: &str) -> Option<String> {
    let key = |s: &str| format!("{arch}.{s}");
    let u = |s: &str| file.metadata_u64(&key(s));
    let n_embd = u("embedding_length")?;
    let n_head = match file.metadata(&key("attention.head_count"))? {
        GgufValue::Array(items) => items.first()?.as_u64()?,
        v => v.as_u64()?,
    };
    if n_head == 0 {
        return None;
    }
    let first_slides = match file.metadata(&key("attention.sliding_window_pattern")) {
        Some(GgufValue::Array(items)) => items.first().is_some_and(|v| {
            matches!(v, GgufValue::Bool(true)) || v.as_u64().is_some_and(|x| x != 0)
        }),
        _ => false,
    };
    let k_full = u("attention.key_length").unwrap_or(n_embd / n_head);
    let v_full = u("attention.value_length").unwrap_or(n_embd / n_head);
    let rot_full = u("rope.dimension_count").unwrap_or(k_full);
    let (k, v, rot) = if first_slides {
        (
            u("attention.key_length_swa").unwrap_or(k_full),
            u("attention.value_length_swa").unwrap_or(v_full),
            u("rope.dimension_count_swa").unwrap_or(rot_full),
        )
    } else {
        (k_full, v_full, rot_full)
    };
    (k != v || v != rot).then(|| {
        format!(
            "layer 0's key width {k}, value width {v} and rotary width {rot} differ: \
             {line} asserts all three equal"
        )
    })
}

impl HparamRules {
    /// Today's name-keyed functions.
    pub const LEGACY: Self = Self {
        swa_window_override: crate::capability::swa_window_override_from_table,
        attention_scale_override: crate::capability::attention_scale_override_from_table,
        rope_layers: crate::rope_layers::rope_layers_from_table,
        load_checks: no_load_checks,
        weightless_qk_norm: crate::weightless_qk_norm::no_weightless_qk_norm,
        required_keys: &[],
        config_checks: no_config_checks,
    };

    /// Why the architecture's own `load_arch_hparams` /
    /// `load_arch_tensors` would throw on `file`: the first absent
    /// [`Self::required_keys`] entry, then [`Self::load_checks`]. `None`
    /// loads.
    pub fn refusal(&self, file: &dyn TensorSource, arch: &str, n_layers: usize) -> Option<String> {
        self.required_keys
            .iter()
            .find(|(k, _)| file.metadata(&format!("{arch}.{k}")).is_none())
            .map(|(k, line)| format!("`{arch}.{k}` is absent; {line} reads it as a REQUIRED key"))
            .or_else(|| (self.load_checks)(file, arch, n_layers))
    }
}

impl ArchFacts {
    /// A name absent from every table.
    pub const DEFAULT: Self = Self {
        profile: None,
        audited: false,
        moe: MoeFacts {
            sigmoid_by_default: false,
            gating_literal: None,
            reads_expert_weights_norm: false,
            reads_expert_weights_scale: false,
            no_topk_renormalize: false,
            leading_dense_key_is_inert: false,
            routed_weight_before_ffn: false,
            router_input: RouterInput::NormedFfnInput,
            selection: SelectionRule::BiasAfterGating,
            interleave_step_honoured: None,
            interleave_step_required: false,
            latent: None,
            latent_norms: None,
            value_experts: None,
            per_layer_expert_width: None,
            expert_norms: None,
            chunk_experts: None,
            shared_expert_count_literal: None,
            dense_by_router_absence: None,
            selection_bias_tensor: SELECTION_BIAS,
        },
        swa: SwaFacts {
            default_layout: None,
            window_required: None,
            rope_base_required: None,
            layers_unscaled_rope: None,
            full_layers_rotate_half: None,
            layers_drop_rope_factors: None,
            rope_base_follows_model: false,
            rope_scale_follows_model: false,
            rope_base_key_unread: None,
            chunked: None,
            pattern_key_read: crate::swa_layers::PatternKeyRead::Unread,
            second_head_width: None,
        },
        ffn: FfnFacts {
            length_counts_gate_and_up: false,
            geglu: false,
            geglu_erf: false,
            relu_sqr: false,
            gelu_ungated: false,
            gelu_ungated_by_file: false,
            reglu: false,
            xielu: false,
            reads_swiglu_clamps: false,
            clamp_before_silu: false,
            dense_swiglu_clamp: None,
        },
        norm: NormFacts {
            norm_by_rms_eps_key: false,
            block_sub_norms: false,
            post_norm_eps_literal: None,
            post_norm_eps_key: None,
            block_norms: crate::post_norm::BlockNorms::SANDWICH,
            rms_groups_key: None,
        },
        scaling: ScalingFacts {
            multipliers: MultiplierSupport::NONE,
            logit_softcap: false,
            no_flash_attn: false,
            scales_query: None,
            logit_sigmoid_cap: None,
            embeddings_scaled_by_sqrt_n_embd: false,
            clamp_kqv: None,
            attn_temperature_literal: None,
            attn_temperature_keyed: None,
            reads_attn_value_scale: false,
            rope_ntk_alpha: false,
            rope_factors: crate::rope_factors::RopeFactors::NotCreated,
        },
        topology: TopologyFacts {
            pure_recurrent_block: None,
            rope_pattern_read: crate::rope_layers::RopePatternRead::Unread,
            skip_stream: false,
            parallel_ssm: false,
            alibi: None,
            parallel_residual: None,
            per_layer_shapes: None,
            rope_gated_on_finetuned: false,
            reads_nextn: false,
            split_kv_head_dims: false,
            shortconv: false,
            residual_form: crate::residual_form::ResidualForm::Sum,
            adapter_switch: None,
            mudd: None,
            text_position_embedding_rows: None,
        },
        tensors: TensorFacts {
            gpt_oss_layers: false,
            norm_sites: NormSites::GENERIC,
            per_head_layer_norm_qk: None,
            per_head_scalar_qk_gain: false,
            per_head_distinct_qk_norm: false,
            q_gate_interleaved: false,
            post_norms_both_or_neither: None,
            shared_expert_sum_scale: None,
            weightless_embedding_norm: false,
            qk_norm_after_rope: false,
            attn_out_bias: None,
            ffn_bias: None,
            output_bias: None,
            position_embd: None,
            attn_gate: None,
            qkv_tensors: crate::qkv_fused::QkvTensors::Helper,
            attn_norm_2_feeds_attention: false,
            parallel_dense: None,
            conv_output_post_normed: false,
            unread_layer_tensors: &[],
            output_head: crate::required_tensors::OutputHead::TiedFallback,
            vocab_size_out: None,
            value_residual: None,
            value_embd: None,
            xsa: None,
        },
        rules: HparamRules::LEGACY,
    };

    /// The facts for `arch` as the legacy tables state them.
    ///
    /// Keyed on the name exactly as given; the callers decide raw or
    /// canonical (module doc).
    pub fn from_tables(arch: &str) -> Self {
        // Only the legacy tables: a public lookup that consults the
        // registry (`multiplier_support`, `attn_out_presence`, ...) would
        // recurse through `of`.
        use crate::loader::arch_tables as t;
        let profile = crate::capability::resolve_profile(arch);
        Self {
            profile,
            // No table: only a registry definition's evidence audits a
            // name (`crate::models::AUDITED`, #403 step 10).
            audited: false,
            moe: MoeFacts {
                sigmoid_by_default: t::SIGMOID_GATING_ARCHITECTURES.contains(&arch),
                // No table: `mimo2`, `llama4` and `nemotron_h_moe` are in
                // `crate::models`.
                gating_literal: None,
                // No table: every reader is in `crate::models`.
                reads_expert_weights_norm: false,
                reads_expert_weights_scale: false,
                // No table: every row is in `crate::models` (#403 step 10).
                no_topk_renormalize: false,
                // No table: `bailingmoe` and `bienenelfe1` are in `crate::models`.
                leading_dense_key_is_inert: false,
                // No table: `llama4` was the only row.
                routed_weight_before_ffn: false,
                // No table: `smallthinker` and `arctic` are in `crate::models`.
                router_input: RouterInput::NormedFfnInput,
                selection: SelectionRule::BiasAfterGating,
                // No table: `llama4` was the only row.
                interleave_step_honoured: None,
                // No table: `ernie4_5-moe` was the only row.
                interleave_step_required: false,
                // No table: `maion-coder` is in `crate::models`.
                latent: None,
                // No table: `muse-spark` is in `crate::models`.
                latent_norms: None,
                // No table: `k2-horizon` is in `crate::models`.
                value_experts: None,
                // No table: `clover_moe` and `ergo` are in `crate::models`.
                per_layer_expert_width: None,
                expert_norms: None,
                // No table: `grovemoe` is in `crate::models`.
                chunk_experts: None,
                shared_expert_count_literal: None,
                // No table: `jamba` and `hy_v3` are in `crate::models`.
                dense_by_router_absence: None,
                selection_bias_tensor: SELECTION_BIAS,
            },
            swa: SwaFacts {
                default_layout: crate::capability::default_swa_layout_from_table(arch),
                // No table: every window-requiring graph is in `crate::models`.
                window_required: None,
                // No table: `lfm3` was the only row.
                rope_base_required: None,
                // No table: `olmo2` and `laguna` are in `crate::models`.
                layers_unscaled_rope: None,
                // No table: `step35` was the only row.
                full_layers_rotate_half: None,
                // No table: `step35` and `lfm3` are in `crate::models`.
                layers_drop_rope_factors: None,
                rope_base_follows_model: crate::capability::swa_rope_base_follows_model_from_table(
                    arch,
                ),
                rope_scale_follows_model:
                    crate::capability::swa_rope_scale_follows_model_from_table(arch),
                rope_base_key_unread: None,
                // No table: `llama4` was the only row.
                chunked: None,
                pattern_key_read: crate::swa_layers::pattern_key_read_from_table(arch),
                // No table: `domynedge` is in `crate::models`.
                second_head_width: None,
            },
            ffn: FfnFacts {
                // No table: `qwen` was the only row (`crate::models::qwen`).
                length_counts_gate_and_up: false,
                geglu: crate::capability::uses_geglu_from_table(arch),
                // No table: `spark2_5` is the only row.
                geglu_erf: false,
                relu_sqr: crate::capability::uses_relu_sqr_from_table(arch),
                // No table: every ungated GELU graph is in `crate::models`.
                gelu_ungated: false,
                gelu_ungated_by_file: false,
                // No table: `smallthinker` was the only row.
                reglu: false,
                // No table: `apertus` was the only row.
                xielu: false,
                // No table: `maple` and `step35` are in `crate::models`.
                reads_swiglu_clamps: false,
                clamp_before_silu: crate::act_layers::clamp_before_silu_from_table(arch),
                // No table: `ricursive` is in `crate::models`.
                dense_swiglu_clamp: None,
            },
            norm: NormFacts {
                // No table: `cohere2moe` was the only row.
                norm_by_rms_eps_key: false,
                // No table: `bitnet` was the only row.
                block_sub_norms: false,
                // No table: `muse-glimmer` was the only row.
                post_norm_eps_literal: None,
                // No table: `muse-spark` is in `crate::models`.
                post_norm_eps_key: None,
                block_norms: crate::post_norm::BlockNorms::SANDWICH,
                // No table: `k2-horizon` is in `crate::models`.
                rms_groups_key: None,
            },
            scaling: ScalingFacts {
                // No table: `minimax-01` was the last row.
                multipliers: crate::scalar_multipliers::MultiplierSupport::NONE,
                // No table: `grok` and `muse-glimmer` are in `crate::models`.
                logit_softcap: false,
                // No table: `grok` is in `crate::models`.
                no_flash_attn: false,
                // No table: every row is in `crate::models`.
                scales_query: None,
                // No table: `limite` is in `crate::models`.
                logit_sigmoid_cap: None,
                // Only read once the profile resolved; an unknown name
                // has no family and is refused before this is read.
                embeddings_scaled_by_sqrt_n_embd: profile.is_some_and(|p| {
                    crate::capability::embeddings_scaled_by_sqrt_n_embd(arch, p.family)
                }),
                clamp_kqv: crate::clamp_kqv::clamp_row_from_table(arch),
                // No table: `llama4` was the only row.
                attn_temperature_literal: None,
                // No table: `beam` is in `crate::models`.
                attn_temperature_keyed: None,
                // No table: `mimo2` was the only row.
                reads_attn_value_scale: false,
                rope_ntk_alpha: crate::rope_ntk_alpha::rescales_rope_base_from_table(arch),
                rope_factors: crate::rope_factors::rope_factors_from_table(arch),
            },
            topology: TopologyFacts {
                // No table: `mamba` and `mamba2` were the only rows.
                pure_recurrent_block: None,
                // No table: only a definition states it.
                rope_pattern_read: crate::rope_layers::RopePatternRead::Unread,
                // No table: `talkie` was the only row.
                skip_stream: false,
                // No table: `falcon-h1` was the only row.
                parallel_ssm: false,
                // No table: the five ALiBi graphs are in `crate::models`.
                alibi: None,
                // No table: all eight graphs are in `crate::models`.
                parallel_residual: None,
                per_layer_shapes: crate::layer_shapes::per_layer_shapes_from_table(arch),
                // No table: `granite`, `granitehybrid` and `granite-hybrid`
                // are in `crate::models`.
                rope_gated_on_finetuned: false,
                reads_nextn: crate::mtp_blocks::reads_nextn_from_table(arch),
                // No table: `mimo2` was the only row.
                split_kv_head_dims: false,
                // No table: `lfm2`, `lfm2moe` and `lfm3` are in `crate::models`.
                shortconv: false,
                // No table: `beam` is in `crate::models`.
                residual_form: crate::residual_form::ResidualForm::Sum,
                // No table: `graniteswitch` is in `crate::models`.
                adapter_switch: None,
                // No table: `limite` is in `crate::models`.
                mudd: None,
                // No table: `gemma3` is in `crate::models`.
                text_position_embedding_rows: None,
            },
            tensors: TensorFacts {
                // No table: `gpt-oss` states it in `crate::models::gpt_oss`.
                gpt_oss_layers: false,
                // No table: every graph whose norm sites are not the
                // generic ones is in `crate::models`.
                norm_sites: NormSites::GENERIC,
                per_head_layer_norm_qk: crate::qk_layer_norm::per_head_layer_norm_lines_from_table(
                    arch,
                ),
                // No table: `talkie` was the only row.
                per_head_scalar_qk_gain: false,
                // No table: `plamo2` was the only row.
                per_head_distinct_qk_norm: false,
                // No table: `qwen35`, `qwen35moe` and `qwen3next` were the rows.
                q_gate_interleaved: false,
                // No table: `lfm3` was the only row.
                post_norms_both_or_neither: None,
                // No table: `cohere2moe` was the only row.
                shared_expert_sum_scale: None,
                // No table: `muse-glimmer` was the only row.
                weightless_embedding_norm: false,
                // No table: `hunyuan-dense`, `hunyuan-moe`, `maincoder` and
                // `talkie` are in `crate::models`.
                qk_norm_after_rope: false,
                // No table: every bias creator is in `crate::models`.
                attn_out_bias: None,
                ffn_bias: None,
                // No table: `qwen2`, `phimoe`, `phi2` and `gpt2` are in
                // `crate::models`.
                output_bias: None,
                // No table: `gpt2`, `starcoder` and `mpt` are in `crate::models`.
                position_embd: None,
                // No table: every softmax gate is in `crate::models`.
                attn_gate: None,
                // No table: `plamo2` was the last row.
                qkv_tensors: crate::qkv_fused::QkvTensors::Helper,
                // No table: `falcon` was the only row.
                attn_norm_2_feeds_attention: false,
                // No table: `grok` and `arctic` are in `crate::models`.
                parallel_dense: None,
                // No table: `lfm3` was the only row.
                conv_output_post_normed: false,
                // No table: `falcon-h1` was the last row.
                unread_layer_tensors: &[],
                output_head: crate::required_tensors::output_head_from_table(arch),
                // No table: `apertus` is in `crate::models`.
                vocab_size_out: None,
                // No table: `ricursive` is in `crate::models`.
                value_residual: None,
                // No table: `limite` is in `crate::models`.
                value_embd: None,
                xsa: None,
            },
            rules: HparamRules::LEGACY,
        }
    }

    /// The facts every loader reads: the `crate::models` registry
    /// entry naming `arch`, else the legacy tables.
    ///
    /// The catalog row is `arch`'s own (the definition's
    /// [`super::ModelDef::profile`] under that spelling, which the catalog
    /// is built from); the audited flag is the definition's evidence.
    pub fn of(arch: &str) -> Self {
        match super::find(arch) {
            Some(def) => Self {
                profile: crate::capability::resolve_profile(arch),
                audited: def.evidence.is_some(),
                ..def.facts
            },
            None => Self::from_tables(arch),
        }
    }

    /// The catalog row's family, if the name resolved.
    pub fn family(&self) -> Option<DecoderFamily> {
        self.profile.map(|p| p.family)
    }

    /// The load-time throws a file meets: [`HparamRules::refusal`], then
    /// the LM head's (`TensorFacts::output_head`).
    pub fn refusal(&self, file: &dyn TensorSource, arch: &str, n_layers: usize) -> Option<String> {
        self.rules
            .refusal(file, arch, n_layers)
            .or_else(|| self.tensors.output_head.refusal(file, arch))
    }
}

#[cfg(test)]
#[path = "facts_tests.rs"]
pub(crate) mod tests;
