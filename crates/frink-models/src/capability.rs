//! Architecture capability lookups for the generic GGUF path: the
//! audited list (derived from `crate::models`), the name-keyed feature
//! questions the loaders ask, and the SWA rules.
//!
//! The catalog itself (every architecture string, its family, memory
//! kind, RoPE layout, path and triage) lives in [`crate::arch`] since
//! #403 step 11; this module re-exports it, so `capability::ArchProfile`,
//! `capability::resolve_profile` and the rest keep their paths.
//!
//! Architecture names are registry keys only. Hot-path kernels never
//! branch on them; load-time resolution produces an [`ArchProfile`]
//! whose fields the decoder reads as plain data.

pub use crate::arch::{
    architecture_catalog, canonical_architecture, resolve_architecture, resolve_profile,
    unaudited_refusal_detail, unaudited_triage, ArchPath, ArchProfile, ArchScope, DecoderFamily,
    MemoryKind, QkNormStyle, TriageClass, UnauditedTriage, TRIAGE_PENDING,
};

/// Is this architecture's Q/K norm the per-head RMSNorm with one weight
/// row per head ([`QkNormStyle::PerHeadDistinct`])? Measured over the
/// 155 graphs: `attn_q_norm` created `{n_embd_head_k, n_head}` in five
/// (`chameleon`, `command-r`, `stablelm`, which norm with LLM_NORM and
/// are `crate::qk_layer_norm`'s; `talkie`, whose weight is `{1,
/// n_head}`; and `plamo2`, the one RMS row, stated in
/// `crate::models::plamo2`).
pub fn uses_per_head_distinct_qk_norm(arch: &str) -> bool {
    crate::models::ArchFacts::of(arch)
        .tensors
        .per_head_distinct_qk_norm
}

/// Does this architecture's Q norm weight hold one scalar per head, with
/// no weight on the K norm ([`QkNormStyle::PerHeadScalar`])? Measured:
/// `attn_q_norm` created `{1, n_head}` in one of 155 graphs,
/// `talkie.cpp:26`, which states the row in `crate::models::talkie`
/// (#403 step 9d).
pub fn uses_per_head_scalar_qk_gain(arch: &str) -> bool {
    crate::models::ArchFacts::of(arch)
        .tensors
        .per_head_scalar_qk_gain
}

/// Architectures on the shared generic-GQA path that somebody has
/// actually PROVEN, and the evidence for each.
///
/// The generic path is a guess: it assumes an architecture is plain GQA
/// because nothing said otherwise. That guess has already been wrong
/// five times. `gpt2`, `mpt`, `refact`, `bloom` and `jais` all sat here
/// computing ALiBi or learned absolute position embeddings as though
/// they were NEOX RoPE, and every downstream guard missed them: two
/// hardcode their ALiBi slope with no GGUF key, one leaves no unread
/// tensor, and the RoPE pin excluded their group by construction.
///
/// So membership here is not "we think this works", it is "there is a
/// benchmark row, a pinned logit comparison against llama.cpp, or a
/// fixture". Everything else on the generic path is UNAUDITED and says
/// so at load time rather than running and hoping.
///
/// Membership is a `crate::models` definition's `evidence` (#403 step
/// 10): [`crate::models::AUDITED`] derives this list from the registry
/// at compile time. Adding a definition without evidence leaves it out.
pub const AUDITED_GENERIC_GQA: &[&str] = crate::models::AUDITED;

// The evidence notes, per architecture, from when this list was written
// by hand. Each `=> name` closes the notes above it. Plan step 12 moves
// each into its `crate::models` file header; until then they stay here,
// beside the list they describe.
//
// Bench rows in benchmarks/suite.json, measured against llama.cpp
// on the same host and file.
// => `llama` (TinyLlama, Mistral, Mixtral, SmolLM2, Llama-3.x all tag llama)
// => `qwen2` (Qwen2.5-0.5B)
// => `qwen2moe` (Qwen1.5-MoE-A2.7B)
// => `qwen3` (Qwen3-0.6B)
// => `olmoe` (OLMoE-1B-7B)
// => `gemma2` (Gemma-2-2B)
// => `gemma3` (Gemma-3-1B)
// => `phi3` (Phi-4-mini tags phi3)
// Pinned against real libllama logits in tests/.
// => `gpt-oss`
// => `dots1`
// tests/qwen3moe_graph.rs: a synthetic 2-layer fixture
// (scripts/make_qwen3moe_fixture.py) compared against llama.cpp's
// own qwen3moe graph via libllama, on all three forward paths.
// Carries per-head QK norm before RoPE, head_dim * n_head != n_embd,
// GQA, NEOX RoPE, softmax gating with renormalised top-k, and
// n_ff != n_ff_exp.
// => `qwen3moe`
// tests/one_match_arm_graphs.rs: five architectures that were
// triaged ONE MATCH ARM, each admitted with the same evidence
// qwen3moe has -- a synthetic fixture whose golden logits come from
// llama.cpp's own graph via libllama, checked on all three forward
// paths. The arm each one needed is named beside it; every fixture
// is built so that getting that arm wrong moves the logits by orders
// of magnitude more than the comparison tolerance.
//
// `deepseek` (V1, not the MLA deepseek2): top-k weights are NOT
// renormalised (deepseek.cpp:145-155 passes norm_w=false and no
// converter writes expert_weights_norm), so the fixture carries no
// such key and the answer has to come from
// `MoeFacts::no_topk_renormalize`.
// => `deepseek`
// `bailingmoe`: llama.cpp reads leading_dense_block_count and never
// branches on it (bailingmoe.cpp:5 vs :39-54). The fixture sets the
// key to 1 and ships NO dense FFN on layer 0.
// => `bailingmoe`
// `seed_oss`: the pre-FFN norm is stored as post_attention_norm and
// there is no ffn_norm (seed-oss.cpp:36-37,113-115) -- gpt-oss's
// slot, now a named list rather than an `arch == "gpt-oss"` flag.
// => `seed_oss`
// `maincoder` and `hunyuan-moe`: per-head QK norm applied AFTER RoPE
// (maincoder.cpp:78-95, hunyuan-moe.cpp:93-118). Both fixtures use
// QK-norm weights centred near 1.5 so the ordering is visible.
// => `maincoder`
// => `hunyuan-moe`
// `hunyuan-dense`: the same post-RoPE QK-norm order (it has no graph
// of its own -- models.h:1830-1834 derives it from
// llama_model_hunyuan_vl) PLUS the NTK-alpha RoPE base rescale at
// hunyuan-vl.cpp:8-12, which is now `rope_ntk_alpha`. Its fixture
// carries `hunyuan-dense.rope.scaling.alpha` explicitly, because the
// HUNYUAN_DENSE converter does that arithmetic in Python and writes
// the already-scaled base (conversion/hunyuan.py:254-281) -- the
// `add_rope_scaling_alpha` at :356 is HunyuanVLTextModel, i.e. the
// separate `hunyuan-vl` row. The triage verdict cited that line for
// this architecture and was wrong about it.
// => `hunyuan-dense`
// `ernie4_5-moe`: the MoE sibling of the audited `ernie4_5`. Its
// interleave step is a REFUSAL rather than an implementation, and
// that is the finding, not a shortcut: llama.cpp's tensor loader
// (ernie4-5.cpp:49) creates expert tensors for every layer past the
// leading-dense prefix with NO step in the condition, while its
// graph (ernie4-5-moe.cpp:64) takes the dense branch when
// `(il + 1) % step != 0`, so a checkpoint whose interleave really
// interleaves cannot be loaded by llama.cpp at all -- measured, on a
// two-step fixture, as `check_tensor_dims: tensor
// 'blk.2.ffn_gate_inp.weight' not found`. Both published ERNIE-4.5
// MoE checkpoints carry a step of 1, which is what the golden
// fixture pins; `moe_interleave` refuses anything else by name.
// => `ernie4_5-moe`
// tests/fixture_away_graphs.rs: architectures that were triaged
// FIXTURE-AWAY -- frink already built their graph, and only the
// evidence was missing. Same standard as the rows above: a synthetic
// fixture from `scripts/make_<arch>_fixture.py` whose golden values
// come from llama.cpp's own graph via libllama, compared on prefill,
// decode and continuous batching, with a sabotage test per row
// proving the fixture can SEE the fact its architecture turns on.
//
// Each was checked, against the C, on the six things this repo has
// lost at least once: RoPE variant, SWA pattern and phase,
// `attention_scale`, the two post-norm slots, and QK-norm ordering.
//
// `internlm2` (internlm2.cpp:3-11,25-33,59-122): plain llama, NORM
// RoPE, `1/sqrt(head_dim)` scale, no post-norms, no QK-norm, no SWA.
// Its fixture carries the OPTIONAL q/k/v projection biases real
// InternLM2 exports ship.
// => `internlm2`
// `xverse` (xverse.cpp:3-12,14-35,59-121): the same, with no biases.
// => `xverse`
// `gemma` (gemma.cpp:3-11,13-34,41-138): Gemma-1, the oldest row of
// the family and the last one that was not evidenced. Its three
// Gemma-specific pieces were already implemented for `GemmaFamily`
// and the fixture is what proves each of them: the sqrt(n_embd)
// embedding scale (:49), GeGLU rather than SwiGLU (:112,
// LLM_FFN_GELU) and a `1/sqrt(head_dim)` attention scale that
// llama.cpp reaches by scaling Q at :86 and passing kq_scale = 1.0f
// at :91, which is what leaving `attention_scale` as None already
// produces. Its lm_head is TIED with no fallback (:20), so the
// fixture ships no `output.weight` and the embedding scale is not
// cancelled downstream. Gemma-1 declares no softcap and no sliding
// window, so the Gemma-2/3 machinery must resolve to inert, and
// `tests/fixture_away_graphs.rs` asserts that rather than assuming
// it.
// => `gemma`
// `ernie4_5` DENSE (ernie4-5.cpp:36-69,95-149): NORM RoPE, head_dim
// decoupled from n_embd/n_head. `ernie4_5-moe` is a different row
// with its own fixture, above.
// => `ernie4_5`
// `baichuan` (baichuan.cpp:5-14,17-40,64-137): the 7B ONLY. The 13B
// is a different model under the same string and is refused by name
// on `block_count == 40` in loader.rs before this list is consulted,
// because llama.cpp picks ALiBi-and-no-RoPE off the layer count with
// no GGUF key to declare it. The fixture therefore has 32 layers: a
// 2-layer one would be LLM_TYPE_UNKNOWN and get no RoPE at all.
// => `baichuan`
// `exaone` (exaone.cpp:3-10,12-40,65-121): EXAONE 3.x, NEOX RoPE,
// tied lm_head. NOT `exaone4` (no pre-norms) and NOT `exaone-moe`
// (no RoPE on the full-attention layers); both stay refusing.
// => `exaone`
// `plamo3` (plamo3.cpp:3-60,91-193): the sandwich-norm row, and the
// only one here with a sliding window. Its verdict was FIXTURE-AWAY
// and was WRONG by one tensor name: plamo3 is the sole architecture
// upstream that creates ATTN_POST_NORM / FFN_POST_NORM through the
// two-argument `tn` overload (:52,55), so it asks for
// `blk.N.post_attention_norm` and `blk.N.post_ffw_norm` with NO
// `.weight`, and gguf-py emits exactly those names for it. frink
// read only the suffixed spelling; `load_norm_vec_either_spelling`
// in loader.rs now reads both, and says why.
//
// Its SWA is a real pattern with a real phase -- period from
// `attention.sliding_window_pattern`, `dense_first = false` from
// `set_swa_pattern`'s default -- and the fixture sets a window
// narrower than the prompt so the mask actually bites.
// => `plamo3`
// tests/granite_family_graphs.rs: the Granite family, which was
// triaged NEW CODE on four SCALAR MULTIPLIERS the generic decoder
// did not apply -- `logit_scale`, `residual_scale`,
// `embedding_scale` and `attention.scale`. They are hparams rather
// than tensors, so `assert_every_tensor_consumed` cannot see them
// and a Granite checkpoint would otherwise have loaded and answered
// at the wrong scale. `crate::scalar_multipliers` implements all
// four ONCE, parameterised by architecture, and
// `capability::unsupported_scaling_keys` is now DERIVED from that
// same table rather than restated beside it.
//
// `granite` (granite.cpp:5-10,180,225,235-238,288-292) is the dense
// row. `granitemoe` has no graph of its own -- `models.h:1583-1591`
// is `using graph = llama_model_granite::graph` -- so the two differ
// in the FFN and in nothing else, and its fixture carries the MoE
// branch, an UNGATED shared expert, and expert tensors sized from
// `n_ff` rather than `n_ff_exp`.
//
// `granite-moe` is a frink-only alias: `llama-arch.cpp:101` spells
// the architecture `granitemoe` and no GGUF anywhere says
// `granite-moe`, so there is no libllama golden for it and there
// never can be. Its evidence is a SECOND fixture, byte-identical
// except for the architecture string and key prefixes, asserted
// against `granitemoe`'s libllama golden -- which is the only thing
// that can keep an alias nothing outside frink would ever exercise
// from drifting away from the row it aliases.
//
// The `rope_finetuned` half of the verdict landed as a REFUSAL
// (`crate::rope_finetuned`) and was SERVED on 2026-09-14 as
// `RopeLayers::Never` when Granite-4.0 needed it: granite.cpp:33-35
// reads `{arch}.rope.scaling.finetuned` as a switch for RoPE itself,
// and a file declaring it false runs UNROTATED, which the fixture
// that had evidenced the refusal now matches.
// => `granite`
// => `granitemoe`
// => `granite-moe`
// `bailingmoe2` (bailingmoe2.cpp:23-87,111-198): Ling-2.0. The one
// MoE row in this batch, so the two MoE facts do arise and both are
// asserted: SIGMOID gating, read from the file's REQUIRED
// `expert_gating_func` (:11) against frink's softmax default, and
// `expert_weights_norm` (:10), also read from the file. Its shared
// expert is `n_ff_shexp * n_expert_shared` wide (:58), not
// `n_ff_shexp`. Per-head QK norm BEFORE RoPE (:123-135), fused
// attn_qkv, leading dense layers that llama.cpp really does branch
// on (:57) -- unlike `bailingmoe`, which reads the same key and
// ignores it.
// => `bailingmoe2`
// tests/post_norm_only_graphs.rs: the POST-NORM-ONLY family, two
// architectures and ONE implementation (`crate::norm::NormOp`).
// Neither has an `attn_norm` or an `ffn_norm` tensor; both read the
// raw residual at both sublayers and norm each branch's output
// before its residual add. Same evidence standard as the rows
// above: a synthetic fixture per row whose golden logits come from
// llama.cpp's own graph via libllama, on all three forward paths.
//
// `olmo2` (olmo2.cpp:45-52,92,160-165,169,177-182): WHOLE-VECTOR
// QK-norm -- :45-46 sizes the norms `{n_embd}` and
// `{n_head_kv * n_embd_head}` and :106-112 applies them to the 2-D
// projections before `ggml_reshape_3d`. An `olmo2` file carrying
// BOTH a sliding window and a rope scaling is Olmo-3, ropes its two
// kinds of layer differently (:120-146), and is refused by name in
// loader.rs.
// => `olmo2`
// `exaone4` (exaone4.cpp:60-67,118,152-169): the same graph with
// PER-HEAD QK-norm instead -- :61-62 sizes them `{n_embd_head_k}`
// and :127-128 applies them to what `build_qkv` already reshaped.
// NOT the audited `exaone` row, which is EXAONE 3.x and a plain
// pre-norm llama.
//
// BOTH SIZES run. EXAONE-4 32B (`block_count == 64`) used to be
// refused by name: llama.cpp turns SWA on off the layer count
// (:4-9) and then ropes only the sliding layers (:116), so its
// full-attention layers get no rotation. `crate::rope_layers`
// implements that rule and `capability::swa_disabled_by_arch`
// carries the layer-count gate it depends on, with a 64-layer
// libllama-golden fixture in `tests/no_rope_layer_graphs.rs`.
// => `exaone4`
// tests/no_rope_layer_graphs.rs: the PER-LAYER-RoPE group, three
// rows on one rule (`crate::rope_layers`). llama.cpp gates rotation
// per layer in six architectures and frink had no way to say so,
// which cost `smollm3` and `exaone-moe` an outright refusal and
// EXAONE-4 32B a refusal by name.
//
// `exaone-moe` (exaone-moe.cpp:136,155-161): `is_swa(il)` around
// both `ggml_rope_ext` calls, with `swa_type` pinned to STANDARD at
// :4 -- which is `exaone4.cpp:116` with the second disjunct nailed
// false, i.e. the same rule and not a similar one. Its MoE half
// (:72-93) is machinery frink already had and the fixture carries
// all of it: leading dense, `exp_probs_b`, a shared expert sized by
// `expert_shared_feed_forward_length`, sigmoid gating from
// metadata, `expert_weights_scale`/`_norm`.
// => `exaone-moe`
// `smollm3` (smollm3.cpp:5,69): `(il + 1) % 4 != 0`, nine layers of
// a 36-layer SmolLM3-3B unrotated, from a literal with no GGUF key.
// The graph is otherwise the plain pre-norm llama one, so this is
// the row where the rule is the ONLY thing -- which is why it was
// in the "No RoPE at all" refusal group beside the ALiBi
// architectures until the rule existed.
// => `smollm3`
// tests/one_match_arm_graphs.rs: the FUSED-`attn_qkv.bias` pair.
// `create_tensor_qkv` (llama-model.cpp:2886-2900) creates the bias
// beside a fused `wqkv`, and `build_qkv` (llama-graph.cpp:1605-1609)
// adds it to the fused projection before splitting. frink split the
// fused WEIGHT and then looked for the bias only under the split
// `attn_q.bias` names, so it was dropped and all three projections
// ran unbiased. Both halves now come out of one decision in
// `qkv_fused`, sliced by the same spans.
//
// `chatglm` (chatglm.cpp:25-52,58-161) was the LAST ONE MATCH ARM
// row anywhere in this file. It also pins the two things that made
// it look fixture-away and are not: PARTIAL RoPE
// (conversion/chatglm.py:151 writes `rope_dimension_count` as
// `head_dim * 0.5`) and the fused gate+up SwiGLU
// (chatglm.cpp:48,128-133), which is phi3's call shape.
// => `chatglm`
// `qwen` is Qwen-1 (`QWenLMHeadModel`), not qwen2/qwen3. Its
// `attn_qkv.bias` is REQUIRED (qwen.cpp:28, flag `0`), which is
// stronger than chatglm's optional one, and it needed a SECOND arm
// the chatglm verdict did not name: qwen.cpp:33-35 sizes every FFN
// matrix at `n_ff / 2`, because Qwen-1's `intermediate_size` counts
// gate and up together. See `FFN_LENGTH_COUNTS_GATE_AND_UP` in
// loader.rs.
// => `qwen`
// tests/minicpm_graphs.rs: MiniCPM, which was never an unaudited
// row -- it was refused BY NAME, because the thing it does is
// invisible in the file. `models.h:1594-1601` is
// `using graph = llama_model_granite::graph`, so it is the Granite
// graph object verbatim; what `minicpm.cpp:5-7` adds is DEFAULTS,
// assigning an embedding multiplier of 12.0, a residual multiplier
// of `1.4/sqrt(n_layer)` and a logit multiplier of `256/n_embd`
// before `:12-14` lets the file override them. A MiniCPM export
// carrying none of the three keys is still scaled by all three, so
// `unsupported_scaling_keys` -- a key-PRESENCE gate -- can see
// nothing to refuse. `scalar_multipliers::MultiplierDefaults` is
// that hook, and the fixture that evidences it declares NO key at
// all, which is the only fixture shape that can tell the hook from
// its absence. A second fixture declares all three and pins that
// the file still wins.
//
// It is Granite's arithmetic minus one column: `minicpm.cpp:3-24`
// never reads `{arch}.attention.scale`, so that key stays refused
// for this row by the derived list.
// => `minicpm`
// tests/olmo_graphs.rs: OLMo-1, the THIRD norm shape and the reason
// `crate::norm::NormOp` has three variants rather than two. It is
// pre-norm like `llama` -- `olmo.cpp:65-67` before attention,
// :104-106 before the FFN -- so it is NOT the post-norm-only
// topology `olmo2` and `exaone4` share. What differs is the norm
// FUNCTION: all three sites are
// `build_norm(x, NULL, NULL, LLM_NORM, il)`, a non-parametric
// LayerNorm, and `olmo.cpp:15-36` creates no norm tensor at all --
// no `attn_norm`, no `ffn_norm`, no `output_norm`.
//
// Its lm_head is TIED with a fallback (:21-25) and its RoPE is NORM
// (llama-model.cpp:2585). Its CLAMP -- `olmo.cpp:5` reads
// `{arch}.attention.clamp_kqv`, `llama-graph.cpp:1611-1652` applies
// it to Q, K and V inside `build_qkv`, and `conversion/olmo.py:23-25`
// really writes it for OLMo-7B-Twin-2T and OLMo-1.7-7B -- was a
// refusal by name and is implemented now (`crate::clamp_kqv`), with
// the clamped fixture matched against libllama rather than refused:
// `dbrx` below needed the same clamp as a REQUIRED key.
// => `olmo`
// tests/dbrx_graphs.rs: DBRX, NEW CODE on three blockers that each
// extended a seam landed the day before. `dbrx.cpp:69-71`, `:110-112`
// and `:140-142` norm with `LLM_NORM` and a weight but no bias, which
// is `crate::norm::NormOp::LayerNorm` -- the variant the OLMo-1 work
// deliberately left unwritten until a row called it; `dbrx.cpp:5`
// reads `attention.clamp_kqv` as REQUIRED, which `crate::clamp_kqv`
// applies after the bias through the ONE helper every host body
// shares (`decoder/qkv_bias.rs`); and `dbrx.cpp:34,110-113` keep the
// pre-FFN norm under `blk.N.attn_output_norm`, which
// `crate::norm_sites` reads into the same slot `gpt-oss` keeps under
// `post_attention_norm`. Fused `attn_qkv` (:31), NEOX RoPE
// (llama-model.cpp:2617), SiLU MoE with softmax gating and top-k
// renormalisation (:115-125), untied lm_head (:24).
// => `dbrx`
// tests/grok_graphs.rs: Grok-1, NEW CODE on the MiniCPM shape --
// `grok.cpp:5-12` seeds SEVEN hyper-parameters before `:14-27` let
// the file override them, so a file declaring none is still scaled
// by all of them and a key-presence gate sees nothing.
// `scalar_multipliers::MultiplierDefaults::Grok` is that hook:
// `embedding_scale` (78.38), `logit_scale` as a MULTIPLY (:211, the
// `LogitScaleUse::AsIs` variant the module had named as absent),
// `attention.output_scale` (0.0884, a fifth key that resolves into
// the `attention_scale` slot) and the attention softcap default of
// 30. The attention itself is `kq_scale = 1.0f` (:137) with the
// real scale inside the tanh (llama-graph.cpp:2572-2582), which is
// exactly "pre-scale Q, then softcap"; `router_logit_softcapping`
// and `attention.temperature_length` are read at :20,:23 and applied
// NOWHERE in the graph (measured: no other reference in `src/`), so
// frink ignores them the same way. `blk.N.attn_output_norm` is the
// POST-attention norm here (:143-146, before the residual add at
// :148) and `layer_output_norm` / `post_ffw_norm` the post-FFN one
// (:75-78, :185-188): a `crate::norm_sites` row. GELU MoE with
// softmax gating (:158-168), NEOX RoPE (llama-model.cpp:2616),
// tied-with-fallback lm_head (:46-51). Grok-2's parallel dense FFN
// (`:171-184`, `sqrt(2)/2` on the sum) is refused BY NAME in
// `loader.rs`, so this row is admitted for Grok-1.
// => `grok`
// tests/ungated_ffn_graphs.rs: Arcee AFM, NEW CODE on ONE fact --
// the FFN has no gate. `arcee.cpp:39-40` creates `ffn_up` and
// `ffn_down` only, and `:123-128` is `build_ffn` with a NULL gate,
// `LLM_FFN_RELU_SQR` and `LLM_FFN_SEQ`: `down(relu(up(x))^2)`.
// frink spells that as `FfnActivation::ReluSqr`, which the loader
// serves by ALIASING the expert's gate to its up matrix and
// `frink_moe::GluAct::ReluSqr` (reads `up` alone), so the gated
// struct and every gated path are untouched and `relu(up)^2` is
// what they compute; the dense hot paths skip the aliased matmul.
// (`GluAct::Reglu`, `relu(gate) * up`, served it until
// `smallthinker` needed that op on a REAL gate; see `uses_reglu`.)
// No fused device kernel spells it, so `fused_kernel_gelu_flag`
// returns `None` and `metal_can_serve_model` keeps the model off
// the stacks -- which replaced six `gelu = !is_swiglu()` sites
// that would have run a third activation as GELU. Everything else
// is `llama` (:6 says so): NORM RoPE (llama-model.cpp:2600),
// optional `output.weight` with a tied fallback (:20-25),
// `n_embd_head == n_rot` asserted (:51-52). The same FFN is in
// `plm`, `nemotron`, `jais2` and `nemotron-h`, each of which refuses
// for something else; see `uses_relu_sqr`.
// => `arcee`
// tests/per_layer_shape_graphs.rs: the PER-LAYER-SHAPE pair, two
// rows on one seam (`crate::layer_shapes`). llama.cpp reads
// `head_count`, `head_count_kv` and `feed_forward_length` as
// scalar-or-array for every architecture and hands most graphs
// layer 0; these two index the arrays in both their tensor loader
// and their graph, and frink carried all three as scalars. The
// scan that sized the seam is recorded in
// `layer_shapes::PER_LAYER_SHAPE_ARCHS`.
//
// `deci` (deci.cpp:30-34 loader, :103-105 graph): all three per
// layer AND a three-way branch on them -- `n_head == 0` passes the
// residual through with no norm (:107-109), `n_head_kv == 0` runs
// `attn_norm` then `wo` alone (:115-118), `n_ff == 0` skips the FFN
// (:147-149). `AttnShape::{Gqa, Linear, Absent}` and
// `LayerShape::ffn_dim` are those, and the fixture has one layer of
// each kind. A second fixture is the DeciLM-7B shape
// (conversion/deci.py:114-118: `head_count_kv` alone as an array).
// The FFN-free layer WITH attention is refused: `:147-149`
// `continue`s before the residual add, and scaling that layer's
// attention weights by 3 leaves libllama's logits byte-identical
// (measured), so the branch is dead in the reference graph and
// frink will not pin it. NORM RoPE (llama-model.cpp:2576).
// => `deci`
// `openelm` (openelm.cpp:26-28 loader, :67-69 graph): all three per
// layer, one fused `wqkv` per layer sized `(2*n_head_kv(i) +
// n_head(i)) * n_embd_head_k` (:34) -- `qkv_fused::FusedQkvRows::of`
// takes the layer now -- per-head QK-norm before RoPE (:82-102),
// NEOX RoPE (llama-model.cpp:2650), a tied lm_head with no fallback
// (:22). The fixture's three layers share no KV width and no FFN
// width. Its converter writes the arrays (conversion/openelm.py:
// 57-59), which `layer_shapes::read_u64_per_layer` reads where
// `GgufValue::as_u64` used to die on them.
// => `openelm`
// tests/gated_attention_graphs.rs: the GATED-ATTENTION pair, two
// rows on one seam (`crate::attn_gate`). `afmoe.cpp:73,154,183-185`,
// `laguna.cpp:110-124,211,246-257` and `step35.cpp:96,268-284` each
// project a gate from the SAME normed input Q/K/V read and multiply
// the attention output by it BEFORE `wo`; they differ in the
// activation (sigmoid / softplus), in the width (per element / per
// head / decided by the tensor's shape) and in whether the tensor
// may be absent. Read side by side before being called one cause:
// the three graphs, six create sites measured over all 155.
//
// `afmoe` (afmoe.cpp:73,120,154,183-185): sigmoid, per element,
// REQUIRED. The other afmoe-only fact is `:120`, `sqrt(n_embd)` on
// the embeddings from arithmetic -- the only non-Gemma graph that
// does it (`embeddings_scaled_by_sqrt_n_embd`). Everything else it
// needs it already had, and the fixture carries all of it: dual
// norms on both blocks, per-head QK norm before RoPE, leading
// dense, `exp_probs_b`, one shared expert, sigmoid gating with NO
// key (`:29-30`), the NoPE layer from `crate::rope_layers`, and a
// window with its own `rope.freq_base_swa`. NEOX RoPE
// (llama-model.cpp:2676-2677).
// => `afmoe`
// `laguna` (laguna.cpp:110-124,211,246-257): SOFTPLUS, per head OR
// per element -- `:112-123` reads the width off the stored tensor
// and aborts on any other -- REQUIRED. Two fixtures, one per width:
// the M.1 shape (no window, per element, uniform heads) and the
// XS.2 shape (window, period 4 dense-first, per head, and
// `head_count` as a per-layer ARRAY, which `crate::layer_shapes`
// carries). One thing stays refused by name in `loader.rs`, from a
// fixture that has it: a window together with a RoPE scaling
// (`:48,184-192` run the sliding layers with YaRN off, the Olmo-3
// rule). `rope.dimension_count_swa` (`:50`) differing from
// `rope.dimension_count` -- a second rotary width -- was the other
// and is SERVED since `step35` closed on the same two-valued width
// (`ModelConfig::rope_dim_swa`, `crate::swa_geometry`); the
// XS.2-shaped fixture that carries it matches libllama. NEOX RoPE
// (llama-model.cpp:2676-2677).
// => `laguna`
// `mellum` (mellum.cpp:12-17,45-68,108-197): the per-layer
// sliding-window ARRAY, honoured -- the scalar overload of
// `get_key_or_arr` first, the array overload on its `false`, and
// `conversion/mellum.py:28` always writes the array. The one
// generic-path graph that honours it, so the fixture's array
// [T, T, F, T] deliberately disagrees with the seeded period-4
// [T, T, T, F] on two layers and the golden is the file's layout,
// not the seed's. Everything else is machinery it already had: NEOX
// RoPE (llama-model.cpp:2682), per-head QK norm before RoPE
// (`:50-51,120-124`), softmax top-k renormalised (`:186`), the
// expert width from its own key (`:5`). A window together with a
// RoPE scaling -- `:128-142`, the Olmo-3 rule, and what every real
// Mellum2 export declares -- stays refused by name
// (`crate::swa_geometry`).
// => `mellum`
// tests/per_layer_activation_graphs.rs: `apertus` (apertus.cpp:6-9,
// 45-46, 93-96, 129-142), the first architecture whose FFN
// activation takes PARAMETERS THAT VARY BY LAYER -- xIELU with four
// `n_layer`-long arrays (`xielu.alpha_n`, `.alpha_p`, `.beta`,
// `.eps`, no architecture prefix) that `ggml_xielu` folds through
// a softplus at graph build. `crate::act_layers` reads them exactly
// as `get_key_or_arr` does (an array at `n_layer` length or a
// scalar broadcast; a second fixture carries the scalar form and
// libllama honours the broadcast), `frink_moe::GluAct::Xielu`
// carries one layer's four, and `ModelConfig::layer_ffn_act(il)`
// replaced the model-wide `GluAct::from(ffn_activation)` at every
// FFN body, so no site can take the activation without saying
// which layer's. The FFN is UNGATED like `arcee`'s and takes the
// same gate-to-up alias; per-head RMS QK-norm before RoPE; NEOX.
// Its optional `attn_q_norm.bias` / `attn_k_norm.bias` are created
// and never read upstream (`crate::unread_tensors`, measured). No
// fused Metal kernel spells xIELU, so every Metal launch refuses
// it through `ModelConfig::model_ffn_act`.
// => `apertus`
// => `step35`
// tests/gated_attention_graphs.rs: `spark2_5` (Spark-2.5 1.7B),
// the first architecture closed against the pin moved on
// 2026-09-19. Its one blocker was the per-head sigmoid attention
// gate, which is `crate::attn_gate`'s existing pair with the
// tensor REQUIRED (`src/models/spark2-5.cpp:41,97-105`); the
// fixture carries the window ARRAY with its own RoPE base, the
// per-layer head counts that size the gate, and a full-attention
// layer in the middle of sliding ones.
// => `spark2_5`
// tests/no_rope_layer_graphs.rs: `maple` (Maple-20B), the second
// row closed against the pin moved on 2026-09-19. Its one blocker
// was the per-layer RoPE gate -- `maple.cpp:88` rotates the
// sliding layers and not the full ones, `RopeLayers::SlidingOnly`
// -- and the fixture carries the window array, the per-layer
// expert widths, the per-head QK norm and the clamp arrays beside
// it, with layer 2 the unrotated one.
// => `maple`
// tests/granite_swa_graphs.rs: `granite_swa` (Granite 4.1), the
// third row closed against the moved pin. Its blockers were two
// per-layer tables: the `expert_used_count` ARRAY, which the
// loader reads scalar-or-array since the pin moved, and
// `attention.rope_pattern`, the FIRST upstream graph that lets the
// file say which layers rotate (`RopeLayers::FileMask`). The
// fixture's rope pattern and window array disagree about which
// layer is special, so a loader that read one into the other is
// caught.
// => `granite_swa`
// tests/muse_glimmer_graphs.rs: `muse-glimmer`, the fourth row
// closed against the moved pin. Two norm facts no other
// architecture has -- a weightless RMS on the EMBEDDINGS and a
// post-norm epsilon that is a literal in the graph rather than the
// model's key -- on top of four tables that each gained one name.
// => `muse-glimmer`
// tests/hrm_text_graphs.rs: `hrm_text` (DFM Mimir 1B), the fifth
// row closed against the moved pin and the first decoder here with
// TWO residual streams. `crate::hrm` holds them and
// `crate::layer_loops::LayerLoops::Hrm` is the schedule that says
// which stack a logical layer runs and which stream it writes.
// => `hrm_text`
// tests/attn_temperature_graphs.rs: `mistral3` (mistral3.cpp:5,
// 14-17, 153-156), every Ministral-3 export. Its one blocker was
// the PER-POSITION ATTENTION TEMPERATURE, `attention.temperature_scale`,
// which llama-graph.cpp:163-167 turns into `log(floor(pos /
// floor_scale) + 1) * scale + 1` per token and the graph multiplies
// into Q after RoPE; `crate::attn_temperature` is the seam, with
// the census (three graphs of 155 build the input, this the only
// generic-path one) and the floor resolved as `llama-model.cpp:
// 1164-1165` resolves it -- `context_length` first, the YaRN key
// over it -- which the second fixture measures. Two corrections
// to its verdict: the graph is either dense or MoE on every layer
// with NO leading-dense split and NO shared expert (`:64-84` create
// `_shexp` only under an `n_ff_shexp` its hparams never set, and
// no graph line reads them); and `rope.scaling.yarn_log_multiplier`
// (`:9`) adjusts a YaRN MAGNITUDE term frink turned out not to
// apply at all -- `crate::yarn_magnitude`, evidenced on two more
// fixtures with the factor at 4. NORM RoPE, `1/sqrt(head_dim)`.
// => `mistral3`
// tests/router_input_graphs.rs: `smallthinker`, NEW CODE on the
// ROUTER OPERAND -- `smallthinker.cpp:111` computes the router
// logits from `inpL`, the raw layer input before `attn_norm` and
// before attention, and `:151-161` passes them into `build_moe_ffn`
// as a precomputed `probs` with a NULL `ffn_gate_inp`. Four graphs
// of 155 pass `probs_in` (measured, `crate::router_input`); this is
// the only one on the generic path whose operand is not the normed
// FFN input the experts read. `RouterInput::RawLayerInput`, captured
// in ONE function (`Decoder::router_operand`) where each host body
// applies `attn_norm`; the GPU router paths refuse it through
// `gpu_router_matches_host_routing`. Its experts are `LLM_FFN_RELU`
// (`:158`) with a REAL gate -- `ggml_reglu_split`, `relu(gate) *
// up`, `FfnActivation::Reglu` -- which is NOT `arcee`'s ungated
// `relu(up)^2`; the one graph that passes it (`uses_reglu`). `:8`
// pins `n_swa = 4096` over whatever window the file declares
// (`swa_window_override`; libllama's logits are byte-identical for
// a declared 3 and a declared 4096, measured). NoPE on `il % 4 ==
// 0` from the `n_no_rope_layer_step` default (`crate::rope_layers`),
// everything rotated without a window (`:18`). Sigmoid or softmax
// gating from `expert_gating_func` (`conversion/smallthinker.py:
// 27-30`), `norm_w = true` literal, no shared expert, NEOX RoPE.
// Three fixtures: the window-declared shape, the no-window shape,
// and a hand-written `sliding_window_pattern = 2` with
// `rope.freq_base_swa` that pins the SWA period reading the key
// while the NoPE step stays the literal 4.
// => `smallthinker`
// tests/sub_norm_graphs.rs: `bitnet`, NEW CODE on the two norms
// INSIDE the blocks. `bitnet.cpp:24,36` require `attn_sub_norm`
// `{n_embd}` and `ffn_sub_norm` `{n_ff}`; `:101-106` RMS-norm the
// attention output BEFORE `wo` (the other side of that matmul from
// Gemma's `post_attention_norm`), and `:127-141` call `build_ffn`
// with a NULL down projection, norm the `silu(gate) * up` product,
// and apply `ffn_down` by hand. One graph of 155 has either tensor
// (measured, `crate::sub_norms`). `ModelConfig::block_sub_norms` is
// the one fact: the loader REQUIRES the pair on it, every fused
// Metal launch refuses on it, and the arithmetic sits in the one
// attention tail (`attn_out_to_residual_rows`) and the one dense
// FFN row body (`frink_moe::run_expert_sub_normed`, which shares
// its gate/up half with `run_expert` and cannot reach the fused
// on-device SwiGLU). No `output` tensor (`:14-17,164`: the LM head
// is `tok_embd`), `rope.scaling.type = linear` at factor 1
// (`conversion/bitnet.py:19-20`), NEOX RoPE (llama-model.cpp:2625),
// plain SwiGLU, `1/sqrt(head_dim)`. Its optional per-projection
// `.scale` tensors (`:27-43`), which llama.cpp multiplies in and the
// current converter no longer writes, are REFUSED by name
// (`crate::weight_scales`) from a fixture that carries them and
// whose libllama logits differ from the unscaled file's (measured).
// => `bitnet`
// tests/split_kv_head_dim_graphs.rs: `mimo2` (MiMo-V2-Flash), NEW
// CODE on a V HEAD WIDTH THAT DIFFERS FROM THE K HEAD WIDTH --
// `head_dim: 192, v_head_dim: 128` in every real export
// (`conversion/mimo.py:154`), `mimo2.cpp:47-48,132-140,152-154`
// sizing and viewing K and V separately and `wo` at `n_embd_head_v
// * n_head` (`:52`). `crate::kv_head_dims` is the seam: fourteen
// converters write `value_length`, three write it apart from
// `key_length`, one on this engine (measured). `ModelConfig::
// v_head_dim` is the one value; `KvCache` / `PagedKvStore` size V by
// it, `causal_gqa_attention_row` -- ONE kernel now for the plain,
// windowed, softcapped and sink-bearing arms, which were three
// copies -- and the batched prefill kernel accumulate over it, the
// projection check and the fused-QKV cut read it, and every fused
// Metal launch, the CUDA resident hook, the slot file and the KV
// block file refuse a model whose two widths differ. Its second
// half, `attention.value_scale` (`:14-17,180-183`, 0.707 on every
// export), is `crate::attn_value_scale`: one reader of 155,
// applied after `wo` in the one attention tail. Everything else the
// row needs had landed: the per-layer `head_count_kv` array, the
// per-layer window array with `rope.freq_base_swa`, sinks by
// tensor, NextN blocks inside `block_count`, sigmoid gating with
// `exp_probs_b` and `expert_weights_scale`, dense-or-MoE per layer
// by tensor presence, partial NEOX RoPE. `mimo2.cpp:227` passes the
// SIGMOID literal into `build_moe_ffn`, so the key is never read
// (`MoeFacts::gating_literal`, measured over every call). Three
// fixtures: the converter's fused `attn_qkv` (K rows at 12, V rows
// at 8), the split spelling, and the same file without the value
// scale.
// => `mimo2`
// tests/llama4_graphs.rs: `llama4` (Llama 4 Scout 17B-16E, Maverick
// 17B-128E), NEW CODE on the CHUNKED window: `llama4.cpp:13-14`
// set `LLAMA_SWA_TYPE_CHUNKED` at a literal 8192 on the branch
// every export takes, and `llama-hparams.h:419-425` mask every key
// before the query's own chunk, so a query at `p` sees `p % 8192 +
// 1` positions where a sliding layer sees a constant. One graph of
// 140 sets the type (`crate::chunked_swa`); the row's other three
// facts each landed on a seam that existed with a per-layer gate:
// the literal temperature 0.1 / 8192 / 1.0 on the layers that do
// NOT rotate (`:15-17,175-176`, `attn_temperature::
// LITERAL_ATTN_TEMPERATURE`), a weightless per-head RMS on Q and K
// AFTER RoPE on the layers that do, for every expert count but 128
// (`:43,182-188`, `crate::weightless_qk_norm`), and the interleave
// step the TENSOR LOADER honours (`:64`, unlike ERNIE's,
// `moe_interleave::INTERLEAVE_STEP_HONOURED_BY_LOADER`) with a
// shared expert at `n_ff_exp` on the MoE layers, SIGMOID from a
// literal with `norm_w = false` (`:228-230`). A declared window of
// ZERO (`:8-11`, the converter's spelling for an all-full-attention
// MobileLLM) is refused by name because libllama aborts on it
// (llama-graph.cpp:159), and zero experts because `:49-51` throw.
// Two fixtures: 16 experts at step 2 and 128 experts at step 1
// with a separate `output.weight` (no QK norm).
// => `llama4`
// tests/cohere2moe_graphs.rs: `cohere2moe` (Cohere2 MoE, the 49-layer
// 30B-A3B), the `cohere2` graph -- the shared-norm parallel
// residual, a REQUIRED window and `logit_scale`, NORM RoPE -- with
// routed experts on three rows: a layer rotates when it slides OR
// sits in the dense prefix (`cohere2moe.cpp:177-179,192`,
// `RopeLayers::SlidingOrLeadingDense`); `(moe_out + shexp) * 0.5`
// on a layer with a shared expert (`:248-260`,
// `parallel_dense_ffn::SHARED_EXPERT_SUM_SCALE`); the norm FUNCTION
// from which epsilon key the file carries (`:4-11,166`,
// `norm::NORM_BY_RMS_EPS_KEY`: LayerNorm for every real export, RMS
// under a nonzero `layer_norm_rms_epsilon`). Sigmoid when the gating
// key is absent, `expert_weights_norm` / `_scale` read, the
// per-layer window array, an MTP block skipped. Four fixtures:
// LayerNorm, RMS, the MTP block (libllama byte-identical to the
// trunk's golden), softmax with `norm_w = true`.
// => `cohere2moe`
// tests/layer_loop_graphs.rs: `nanbeige`, NEW CODE on RUNNING THE
// SAME PHYSICAL LAYERS MORE THAN ONCE. `nanbeige.cpp:6-12` read
// `num_loops` / `skip_loop_final_norm`, `:19-31` set `n_layer_all =
// n_phys * n_loops` and replicate the per-layer arrays, `:69-73`
// alias `layers[i + j * n_phys] = layers[i]`, and `:167-175` norm
// the residual with `output_norm` after every pass but the last
// unless the flag skips it. One graph of 155 reads either key
// (measured, `crate::layer_loops`). The weights are shared and the
// KV is not, and the seam says that rather than copying weights:
// `Decoder::layers` stays physical, `ModelConfig::n_layers` is the
// logical count every KV cache and per-layer table is sized by,
// `Decoder::layer_for(l)` / `physical_index(l)` are the ONE mapping
// the three host bodies, the gpt-oss side table and the residency
// plan go through, and the loop norm sits at the end of BOTH FFN
// bodies so every caller gets it. The fused Metal launches refuse a
// looped model (one `l` for weights and KV). Everything inside a
// pass is plain Llama (NORM RoPE, `LlamaModel` converter). Three
// fixtures: two passes over two layers with the loop norm, the same
// with `skip_loop_final_norm`, and `num_loops = 1`, which is the
// plain path every real export without looping takes.
// => `nanbeige`
// tests/skip_stream_graphs.rs: `talkie`, NEW CODE on FOUR things,
// each one graph of 155 (measured). No norm weights: every
// `build_norm` is `(x, nullptr, nullptr, LLM_NORM_RMS)` (`talkie.cpp:
// 50,68,90,110,137`) -- `NormOp::RmsNoParams`, the RMS twin of
// OLMo-1's `LayerNormNoParams`, through the same `NormFunction`
// table, so no site loads a tensor the file does not have. A
// per-head SCALAR Q gain (`attn_q_norm` is `{1, n_head}`, `:26`)
// applied AFTER RoPE with a weightless per-head K norm beside it
// (`:82-91`) -- `QkNormStyle::PerHeadScalar`, decided by
// architecture because the weight's length is ambiguous with
// `head_dim`. The embedding skip stream: the embeddings normed
// before layer 0 (`:50`) and added into every layer's output times
// `layer_output_scale` (`:123-126`) -- `crate::skip_stream`, one
// `bool` for both halves, the norm at the ONE embedding site and the
// add at the end of BOTH FFN bodies. And the two `{1}` companions
// its converter writes (`conversion/talkie.py:26-31`),
// `attn_output.scale` / `ffn_down.scale`, multiplied onto `wo` and
// `down` as `build_lora_mm` multiplies them -- `AttnWeights::o_scale`
// / `MoeWeights::down_scale`, the two `crate::weight_scales` serves
// for any architecture, the rest still refused. `logit_scale`
// REQUIRED and multiplied (`:5,141`; `MultiplierSupport::TALKIE`, the
// `grok` use). Every fused Metal launch refuses the model. Two
// fixtures: the converter's shape with the gains, and the same file
// without them, whose golden differs.
// => `talkie`
// tests/parallel_dense_ffn_graphs.rs: a dense SiLU FFN sized
// `{n_embd, n_embd}` on EVERY layer (`arctic.cpp:38-42`) summed with
// the routed experts (`:154`), and the routed branch -- router and
// experts -- reading `ffn_norm_exps(inpSA)`, the layer INPUT under
// a second norm (`:45,135-152`), while the dense half reads
// `ffn_norm(ffn_inp)` (`:118-132`). `crate::parallel_dense_ffn`
// (two rows, `grok` the other) and `RouterInput::NormedLayerInput`
// (one row). `norm_w = true` literal, softmax,
// `expert_weights_scale` read by nothing (`:3-14`; a second fixture
// declares it and libllama's logits are byte-identical). NORM RoPE
// (llama-model.cpp:2588). Every fused Metal MoE launch refuses the
// model (shared experts on every layer, a non-default router
// operand).
// => `arctic`
// tests/glm4moe_graphs.rs: GLM-4.5 / GLM-4.5-Air / GLM-4.6. Plain
// GQA with Q/K/V biases (`glm4-moe.cpp:62`), an OPTIONAL per-head
// Q/K RMSNorm before RoPE (`:68-71,175-182`, the 355B variant),
// NEOX RoPE (llama-model.cpp:2700), and its pre-FFN norm stored as
// `blk.N.post_attention_norm` with no `ffn_norm` (`:75,215`;
// `crate::models::glm4moe`). The FFN is
// DeepSeek-V3's: a leading dense block, sigmoid routing with
// `exp_probs_b`, `expert_weights_norm` and `expert_weights_scale`
// read from the file (`:13-17`), a shared expert `n_ff_exp *
// n_expert_shared` wide (`:96-104`), summed with the routed output
// (`:252`). NextN blocks inside `block_count` are skipped
// (`crate::mtp_blocks`). Two fixtures: the 355B shape with the Q/K
// norms and the Air shape without. A file whose
// `rope.dimension_sections` declare M-RoPE (a GLM-4.5V text tower)
// rotates NEOX here, which is what M-RoPE computes on text
// positions (measured byte-identical; `crate::mrope`).
// => `glm4moe`
// tests/glm4_graphs.rs: GLM-4-0414 (9B, 32B), GLM-Z1, GLM-OCR.
// Plain GQA with Q/K/V biases (`glm4.cpp:42`), NORM RoPE over the
// first half of each head (`partial_rotary_factor = 0.5`,
// llama-model.cpp:2699), Gemma-2's `post_attention_norm` and
// `post_ffw_norm` in Gemma-2's slots (`:144-148,166-169`) beside the
// ordinary `attn_norm` / `ffn_norm` (`:41,48`), a FUSED SwiGLU `ffn_up`
// of `{n_embd, 2 * n_ff}` with no gate (`:50,158-163`, the Phi-3
// split), NextN blocks inside `block_count` for GLM-OCR (`:8,54-64`,
// `crate::mtp_blocks`), a tied lm_head when `output` is absent. A
// GLM-4.1V text tower's `rope.dimension_sections` is REFUSED
// (`crate::mrope`): llama.cpp rotates that file M-RoPE over weights
// the converter permuted to NEOX, and its logits differ from the
// plain file's by 0.72 (measured).
// => `glm4`
// tests/biased_layer_norm_graphs.rs: the two rows of the old
// "LayerNorm-with-bias group" that needed only the norm
// (`uses_biased_layer_norm`, `NormOp::LayerNormBias`). `orion`
// (Orion-14B): a Llama whose every norm is `build_norm(x, w, b,
// LLM_NORM)` (`orion.cpp:63-66,104-107,127-130`), NEOX RoPE with no
// `rope.dimension_count` and no `rope.freq_base` in the file. `nemotron`
// (Nemotron-4, Minitron): the same norm (`nemotron.cpp:71-74,111-114,
// 136-139`), the ungated ReLU-squared FFN (`:118-123`), partial NEOX
// RoPE, `rope.scaling.type` `none` or `linear`; its OPTIONAL
// `attn_output.bias` / `ffn_up.bias` / `ffn_down.bias` (`:31,40-41`)
// are refused as unread when a file carries them.
// => `orion`
// => `nemotron`
// tests/proj_bias_graphs.rs: the three rows of the old
// "LayerNorm-with-bias group" whose other blocker was the projection
// biases (`crate::proj_bias`: `attn_output.bias`, `ffn_up.bias`,
// `ffn_down.bias`, all REQUIRED). `starcoder2` (StarCoder2-3B/7B/15B):
// the biased LayerNorm, Q/K/V biases, an ungated GELU FFN
// (`FfnActivation::GeluUngated`, `starcoder2.cpp:125-131`), NEOX RoPE.
// `codeshell` (CodeShell-7B): the same shape with a partial rotary
// (`codeshell.cpp:26,81-95`). `jais2` (Jais-2): the biased LayerNorm,
// Q/K/V biases, the ungated ReLU-squared FFN (`jais2.cpp:130-136`),
// NEOX RoPE, a tied lm_head when `output` is absent (`:16-19`).
// => `starcoder2`
// => `codeshell`
// => `jais2`
// tests/stablelm_graphs.rs: `stablelm` (StableLM-2-1.6B, StableLM-3B-
// 4E1T), the sixth row of the old group, on the same
// `NormOp::LayerNormBias` with the OPTIONAL `ffn_norm.bias`
// (`stablelm.cpp:39`) required beside its weight, Q/K/V biases
// through `create_tensor_qkv`, partial NEOX RoPE, SwiGLU. Two shapes
// behind the same string are refused by name: a layer with no
// `ffn_norm` is the PARALLEL residual (`:129-138`,
// `crate::parallel_residual`) and a layer with `attn_q_norm` applies
// a per-head LAYERNORM (`:34-35,84-97`, `crate::qk_layer_norm`);
// StableLM-2-12B has both. `use_parallel_residual` is read by
// nothing in the graph and ignored here as there (measured).
// => `stablelm`
// tests/parallel_residual_graphs.rs: the PARALLEL residual
// (`crate::parallel_residual`). `gptneox` (Pythia, GPT-NeoX-20B):
// `x + attn(ln1(x)) + ffn(ln2(x))` under `use_parallel_residual`
// (`gptneox.cpp:5,143-166`) and the sequential form under `false`
// (`:167-195`), both matched; the biased LayerNorm, a fused
// `attn_qkv` with its bias, REQUIRED `attn_output.bias` and FFN
// biases (`crate::proj_bias`), the ungated GELU FFN, a partial NEOX
// rotary, no `head_count_kv` in the file. `plamo` (PLaMo-13B): a
// Llama whose FFN reads the vector attention read (`plamo.cpp:
// 64,97-98,111-112`), one RMSNorm per layer, GQA 8:1, NEOX.
// => `gptneox`
// => `plamo`
// tests/command_r_graphs.rs: `command-r` (Command-R 35B, Aya-23).
// `command-r.cpp:68` is `build_norm(inpL, attn_norm, NULL, LLM_NORM)`,
// the weighted LayerNorm without a bias `dbrx` gave its caller
// (`WEIGHTED_LAYER_NORM`); `:106-119` the shared-norm parallel
// residual (`crate::parallel_residual`); `:137-138` a `logit_scale`
// MULTIPLY on the logits (`crate::scalar_multipliers`, the `grok`
// use, optional); a tied lm_head (`:21`, `TENSOR_DUPLICATED`), NORM
// RoPE, `rope.scaling.type = none` written by its converter.
// Command-R+ (64 layers) carries the per-head LayerNorm QK norm
// `:28-31` REQUIRE at that depth and is refused by name from a
// 64-layer fixture libllama runs (`crate::qk_layer_norm`).
// => `command-r`
// tests/falcon_graphs.rs: `falcon` (Falcon-7B / 40B / 180B).
// `falcon.cpp:71-74,124-135` the shared-norm parallel residual over
// the biased LayerNorm; `:35-36,79-85` the OPTIONAL `attn_norm_2`
// that Falcon-40B carries, which norms the layer input FOR
// ATTENTION while `attn_norm` keeps feeding the FFN -- the two-norm
// arm with the names crossed (`norm_sites::
// ATTN_NORM_2_FEEDS_ATTENTION`, per layer); `:38` a fused
// `attn_qkv` with no bias, multi-query at 7B; `:127-131` the
// ungated GELU with no biases; NEOX over the whole head; `output`
// optional. Both shapes matched.
// => `falcon`
// tests/phi2_graphs.rs: `phi2` (Phi-2, Phi-1.5). `phi2.cpp:67,108,
// 116-117` the shared-norm parallel residual over the biased
// LayerNorm; `:30` Q/K/V biases through `create_tensor_qkv` (split
// or fused, both matched); `:33,36,39` REQUIRED `attn_output.bias`,
// `ffn_down.bias`, `ffn_up.bias` (`crate::proj_bias`); `:108-114`
// the ungated GELU; `:22,136` an `output.bias` on the LM head,
// REQUIRED, added right after the head (`Decoder::output_bias`);
// `rope.dimension_count = partial_rotary_factor * head_dim`, NEOX.
// => `phi2`
// tests/cohere2_graphs.rs: `cohere2` (Command-R7B, Command-A).
// `command-r.cpp` with a window: `cohere2.cpp:78` the weighted
// LayerNorm without a bias, `:120-134` the shared-norm parallel
// residual, `:14,153-154` `logit_scale` REQUIRED and multiplied,
// `:4-7,13` `swa_type = STANDARD`, period 4 seeded and overridable by
// the scalar key, the window REQUIRED (refused when absent,
// `swa_geometry::window_required`), `:9-12` the sliding layers' base
// following the model's, `:72,91` ONLY the sliding layers rotated
// (`rope_layers::SlidingOnly`, the `exaone-moe` rule the first
// census missed), a tied lm_head, NORM RoPE, no biases.
// => `cohere2`
// tests/phimoe_graphs.rs: `phimoe` (Phi-3.5-MoE-instruct). `phi3`'s
// graph (`models.h:632`) on `phimoe.cpp`'s tensors: the RMSNorm with
// a bias at every site (`:20-21,28-29,35-36`, `NormOp::RmsBias`),
// Q/K/V biases through `create_tensor_qkv`, `attn_output.bias` and
// `output.bias` REQUIRED (`crate::proj_bias`), softmax top-2
// routing renormalised (`phi3.cpp:153-163`), LongRoPE's
// `rope_factors_long` / `_short` pair with `rope.scaling.attn_factor`,
// NEOX. `phimoe.cpp:3-10` read no window key, so the
// `attention.sliding_window` every export writes is dead metadata
// (`swa_window_override`, the `phi3` answer; libllama `n_swa = 0`,
// measured).
// => `phimoe`
// tests/position_embd_graphs.rs: `gpt2` (GPT-2) and `starcoder`
// (StarCoder, SantaCoder), ONE graph (`gpt2.cpp` and `starcoder.cpp`
// differ in `head_count_kv 1` and a size table): the biased
// LayerNorm, a fused `attn_qkv` with its bias, REQUIRED
// `attn_output.bias` and FFN biases, the ungated GELU, a sequential
// residual, `output` tied when absent, and `position_embd.weight`
// `{n_embd, n_ctx_train}` ADDED to the token embedding before layer 0
// (`:19,74-77`) with no `ggml_rope` anywhere (`crate::position_embd`,
// `rope_layers::RopeLayers::Never`).
// => `gpt2`
// => `starcoder`
// tests/alibi_graphs.rs: the four ALiBi rows (`crate::alibi`), no
// rotation (`rope_layers::RopeLayers::Never`), the bias `slope_h *
// (p_key - p_query)` on every score. `refact.cpp:12` (the literal 8;
// RMSNorm, split Q/K/V, SwiGLU, multi-query), `bloom.cpp:18` (the
// literal; the biased LayerNorm on the embeddings and every site, a
// fused `attn_qkv` with bias, the required projection biases, the
// ungated GELU), `mpt.cpp:6` (`attention.max_alibi_bias`; the
// weighted LayerNorm, its biases and `position_embd` optional, the
// ungated GELU, `clamp_kqv`), `jais.cpp:5` (the key; the biased
// LayerNorm, the required projection biases with `ffn_gate.bias`,
// SwiGLU). Baichuan-13B is the same seam on a row that was audited
// for the 7B: `baichuan.cpp:11-14` at 40 layers.
// => `refact`
// => `bloom`
// => `mpt`
// => `jais`
// tests/minimax_m2_graphs.rs: `minimax-m2` (MiniMax-M2, 230B MoE).
// `minimax-m2.cpp:26,30-31,96-106,131-141`: plain GQA, ONE RMSNorm
// over the whole Q projection and one over K (`attn_q_norm` is
// `n_embd_head_k * n_head` wide), partial NEOX RoPE (`n_rot 64` of
// `head_dim 128`), one SiLU MoE on every layer with `exp_probs_b`,
// `norm_w = true` and the gating function from the key (SIGMOID on
// every real export; the default aborts upstream). No dense layer,
// no shared expert, no biases; `expert_weights_scale` is never read
// by its hparams. Its refusal had said "a fixture away" for a week
// while the fixture sat in `tests/fixtures/`.
// => `minimax-m2`
// tests/minimax_01_graphs.rs: `minimax-01` (MiniMax-Text-01). The
// lightning-attention block (`crate::lightning`) on the layers
// `attention.recurrent_layers` / `full_attention_interval` name
// (`minimax-01.cpp:11-17`), plain GQA with partial NEOX RoPE
// elsewhere, a softmax MoE on every layer, and the pre-norm
// residual topology (`crate::normed_residual`) its REQUIRED
// `residual_scale` multiplies.
// => `minimax-01`
// tests/lfm2_graphs.rs: `lfm2` (LFM2-350M / 700M / 1.2B / 2.6B), the
// first HYBRID row on the generic path. `lfm2.cpp:9-11` marks a
// layer recurrent when `n_head_kv(il) == 0`, and `:192-208` is ONE
// residual topology for both kinds: `attn_norm`, the short
// convolution (`crate::shortconv`, `AttnShape::ShortConv`) or GQA,
// the residual add, `ffn_norm`, SwiGLU. The attention layers have a
// PER-HEAD RMS QK norm (`{n_embd_head_k}`, :74-75), NEOX RoPE
// (llama-model.cpp:2666), a fused or split QKV; the final norm is
// stored as `token_embd_norm` (`crate::models::lfm2`); `output`
// tied when absent.
// Four fixtures: split, the converter's fused `attn_qkv`, a separate
// `output.weight`; the fourth declares a window and is REFUSED by
// name (lfm2.cpp:24-29 windows the attention layers alone).
// => `lfm2`
// tests/lfm2_graphs.rs: `lfm2moe` (LFM2-8B-A1B, LFM2-24B-A2B) is
// `lfm2`'s graph (`models.h:1899`) with `leading_dense_block_count`
// dense layers and a sigmoid MoE on the rest, `exp_probs_b` REQUIRED
// (`lfm2moe.cpp:8,38-47`), `norm_w = true` (lfm2.cpp:118); the
// gating function comes from the key, which the converter writes
// as SIGMOID (`conversion/lfm2.py:109`). `expert_weights_scale` is
// read by nothing in its hparams (the fixture declares 2.5 and the
// golden is unscaled).
// => `lfm2moe`
// tests/lfm3_graphs.rs: `lfm3` (LFM3-1.7B, the text tower of LFM3-VL
// and LFM3-Omni). LFM2's layers (`llm_build_lfm_base`) on four seams
// frink already served for other rows: the window ARRAY read with
// `get_arr` (`lfm3.cpp:13`, `crate::swa_layers`) with a REQUIRED
// `rope.freq_base_swa` (`:20`); a per-HEAD sigmoid attention gate
// (`:77,132-139`, `crate::attn_gate`); `rope_freqs` on the FULL
// layers only (`:79-82,113`, `swa_geometry::swa_layers_drop_rope_
// factors`), which the converter writes as a partial-RoPE mask; and
// optional sandwich post norms, both or neither (`:50-55`), that norm
// the CONV block's output too (`:178-181`). The final norm is plain
// `output_norm`. Two fixtures (with and without the post norms) and
// a 32-step greedy decode (tests/decode_step_graphs.rs). The
// non-causal d1 decision graph (`attention.causal = false`, `:22-25,
// 92-96`) is refused by name.
// => `lfm3`
// tests/kolibri1_graphs.rs: `kolibri1` (Aleph-Alpha Kolibri-1,
// 78B-A3.5B), the first row in `crate::models` that was never in the
// legacy tables. Its router ranks `logits + exp_probs_b` BEFORE the
// sigmoid (`kolibri1.cpp:138`), `frink_moe::SelectionRule::
// BiasBeforeGating`; the rest is rows the file states.
// => `kolibri1`
// tests/flint_graphs.rs: `flint`, GQA with per-head QK RMS and
// REQUIRED sinks over an iSWA cache whose per-layer RoPE mask is the
// file's (`flint.cpp:14`, `RopeLayers::FileMask`), then leading dense
// layers and routed experts plus a shared expert. Five rows on served
// seams (`crate::models::flint`); first token and a 32-step decode.
// => `flint`
// tests/beam_graphs.rs: `beam`, GQA with per-head QK RMS over an
// iSWA cache, NoPE full layers under a power-form attention
// temperature (`crate::attn_temperature::BEAM`), a per-element gate
// with a per-head bias (`crate::attn_gate::BEAM`), sandwich norms,
// leading dense layers and sigmoid experts, joined by a residual that
// scales the stream as well as the branch (`crate::residual_form`,
// `beam.cpp:109-113`). Two fixtures and a 32-step decode.
// => `beam`
// tests/pangu_embedded_graphs.rs: `pangu-embedded` (openPangu-
// Embedded-1B / 7B), a decoder LLM that had been filed as an
// embedding model from its name. `pangu-embed.cpp` is `llama.cpp`'s
// graph with a REQUIRED `attn_output.bias` (`:37`), NEOX RoPE,
// `n_rot == n_embd_head` (`:59`), fused or split QKV, `output` tied
// when absent. Three fixtures: split, fused, separate `output`.
// => `pangu-embedded`
// tests/granite_hybrid_graphs.rs: `granitehybrid` (Granite-4.0-H
// Micro / Tiny / Small) and its frink alias. `granite.cpp`'s four
// multipliers and optional biases with a MAMBA-2 block on the
// zero-KV layers (`granite-hybrid.cpp:17-19,163`; `crate::mamba2`,
// `AttnShape::Mamba2`, the state as `RecurrentState` beside the
// layer's cache), dense or MoE with the shared expert, and
// `rope.scaling.finetuned = false` (every real export) rotating
// nothing. Three fixtures: NoPE dense, rotated dense (Bamba's
// shape), NoPE MoE with the shared expert.
// => `granitehybrid`
// => `granite-hybrid`
// tests/nemotron_h_graphs.rs: `nemotron_h` (Nemotron-H 8B / 47B /
// 56B, Nemotron-3 Nano dense). Every layer ONE block -- Mamba-2
// (`n_head_kv == 0 && n_ff == 0`), attention (`n_ff == 0`, no RoPE,
// optional `attn_output.bias`) or the ungated ReLU-squared FFN
// (optional biases) -- under `attn_norm` with one residual add
// (`nemotron-h.cpp:9-11,143-158`). Three fixtures: plain, the three
// optional biases, a separate `output.weight`.
// => `nemotron_h`
// tests/nemotron_h_graphs.rs: `nemotron_h_moe` (Nemotron-3 Nano
// 30B-A3B). The same layers with the FFN layer a sigmoid MoE
// (`nemotron-h.cpp:206-231`: the gating function a LITERAL, the
// router bias REQUIRED, `expert_weights_norm` / `_scale` from the
// file) of UNGATED ReLU-squared experts, plus an ungated
// ReLU-squared shared expert; the gate is aliased to `up` on both
// as the dense ungated FFN's is. `moe_latent_size` (Nemotron-3
// Super) is refused by name.
// => `nemotron_h_moe`
// tests/falcon_h1_graphs.rs: `falcon-h1` (Falcon-H1 0.5B to 34B).
// Attention and the Mamba-2 block IN PARALLEL on every layer, both
// reading `attn_norm(x)`, summed before the one residual add
// (`falcon-h1.cpp:137-161`); NEOX RoPE; `ssm_norm` optional (`:70`);
// `attn_output.bias` created and never read (`:76,154`,
// `crate::unread_tensors`); `ffn_norm` under the two-argument
// `LLM_TN` spelling (`:80`, no `.weight`). Every multiplier is folded
// into the weights by the converter. Three fixtures: plain, without
// `ssm_norm`, a separate `output.weight`.
// => `falcon-h1`
// tests/mamba_graphs.rs: `jamba` (AI21 Jamba-v0.1 / 1.5): the
// Mamba-1 block (`crate::mamba1`, `mamba-base.cpp:4-148`, with the
// REQUIRED dt / B / C norms, `jamba.cpp:49,52-53`) where
// `head_count_kv` is 0, attention with no RoPE elsewhere (`:98`),
// dense or MoE per layer by the router's presence (`:89-101,152`;
// softmax, `norm_w = false`, `:164`). `mamba` (Mamba-130M to 2.8B,
// FalconMamba-7B: `ssm.dt_b_c_rms`, the weightless dt / B / C
// norms) and `mamba2` (Mamba-Codestral-7B): every layer the block,
// no attention, no FFN, head_dim 0 (`layer_shapes::pure_recurrent_block`).
// => `jamba`
// => `mamba`
// => `mamba2`
// tests/plamo2_graphs.rs: `plamo2` (PLaMo-2 1B / 2B / 8B). PLaMo-2's
// own SSM block (`crate::plamo2_ssm`: Mamba-1's dt / B / C path,
// B-C-dt order, REQUIRED norms, feeding Mamba-2's per-head scan;
// z / x interleaved per head) where the KV count is zero, attention
// with the per-head QK RMSNorm with a distinct row per head
// (`QkNormStyle::PerHeadDistinct`) elsewhere.
// => `plamo2`
// tests/qwen35_graphs.rs: `qwen35` (Qwen3.5 0.8B to 27B). The gated
// delta net (`crate::gdn`: `qwen35.cpp:236-317` over
// `delta-net-base.cpp:289-365`, V heads TILED over K heads) on the
// layers `attention.recurrent_layers` / `full_attention_interval`
// name (`:17-24`), gated full attention elsewhere (`:186-234`: the
// gate interleaved in `wq`, per-head QK norm, partial IMROPE over
// `rope.dimension_sections`, NEOX on text positions), the pre-FFN
// norm stored as `post_attention_norm` (`:65,146-148`), SwiGLU,
// `nextn_predict_layers` skipped as an MTP block. Three fixtures:
// the interval, the array, a separate `output.weight`.
// => `qwen35`
// tests/qwen35_graphs.rs: `qwen35moe` (Qwen3.5-35B-A3B and up), the
// same layers with `qwen2moe`'s FFN on every one
// (`qwen35moe.cpp:98-107,496-538`: softmax, `norm_w = true`, a
// shared expert scaled by `sigmoid(ffn_gate_inp_shexp . x)`).
// => `qwen35moe`
// tests/qwen35_graphs.rs: `qwen3next` (Qwen3-Next-80B-A3B), the
// same layers with the V heads GROUPED over the K heads
// (`qwen3next.cpp:521-539`, `HeadMap::Grouped`), beta and alpha in
// one `ssm_ba` projection (`:96,422-436`, split by row into
// `gdn::BetaAlpha` at load) and
// plain NEOX RoPE (`:282-291`). The legacy fused `ssm_in` is refused
// by name.
// => `qwen3next`

/// Is this architecture's use of the shared generic path backed by
/// evidence?
pub fn is_audited_generic(arch: &str) -> bool {
    AUDITED_GENERIC_GQA.contains(&arch)
}

/// Does this architecture read the raw residual at both sublayers (no
/// pre-attention and no pre-FFN norm)? Derived from its norm-site row:
/// `olmo2` and `exaone4` state it in `crate::models` (#403 step 3).
pub fn is_post_norm_only(arch: &str) -> bool {
    let sites = crate::models::ArchFacts::of(arch).tensors.norm_sites;
    sites.attn.is_none() && sites.ffn.is_none()
}

/// Does this architecture normalise with a non-parametric LayerNorm
/// at every site? Derived from its norm-site row: `olmo` states it in
/// `crate::models::olmo` (#403 step 3).
pub fn uses_non_parametric_layer_norm(arch: &str) -> bool {
    crate::models::ArchFacts::of(arch)
        .tensors
        .norm_sites
        .function
        == crate::norm::NormFunction::LayerNormNoParams
}

/// Does this architecture normalise with a **non-parametric RMSNorm**
/// -- `build_norm(x, nullptr, nullptr, LLM_NORM_RMS, il)` -- at every
/// norm site, with no `attn_norm`, `ffn_norm` or `output_norm` tensor in
/// the file? Derived from its norm-site row: `talkie` (#403 step 9d) and
/// `hrm_text` (step 9h) state it in `crate::models`.
///
/// The RMS twin of `olmo`'s non-parametric LayerNorm
/// (`crate::models::olmo`). Measured over every `build_norm` call with a
/// null weight: `olmo.cpp` (three, `LLM_NORM`), `talkie.cpp` (five),
/// `hrm-text.cpp` (`:107,144,162`) and `muse-glimmer.cpp` (`:69`, the
/// embeddings only, which is `crate::models::muse_glimmer`'s
/// weightless embedding norm, not this row).
pub fn uses_non_parametric_rms_norm(arch: &str) -> bool {
    crate::models::ArchFacts::of(arch)
        .tensors
        .norm_sites
        .function
        == crate::norm::NormFunction::RmsNoParams
}

/// Does this architecture normalise with a weighted LayerNorm? Its
/// norm-site row's function: `dbrx`, `command-r`, `cohere2`,
/// `cohere2moe` and `mpt` state it in `crate::models`.
pub fn uses_weighted_layer_norm(arch: &str) -> bool {
    crate::models::ArchFacts::of(arch)
        .tensors
        .norm_sites
        .function
        == crate::norm::NormFunction::LayerNorm
}

/// Architectures that normalise with a **LayerNorm with a learned
/// weight AND bias** -- `build_norm(x, w, b, LLM_NORM, il)` -- at every
/// norm site, the weights and the biases all REQUIRED.
///
/// The `(w, b)` variant [`WEIGHTED_LAYER_NORM`] had named as having no
/// caller. It has two now, and they are the two rows of the old
/// "LayerNorm-with-bias group" that need NOTHING ELSE of the generic
/// decoder (`NormOp::LayerNormBias`, `tests/biased_layer_norm_graphs.rs`):
///
/// - `orion` (Orion-14B): `orion.cpp:17-18,24-25,30-31` create the six
///   tensors and `:63-66,104-107,127-130` pass each pair to `LLM_NORM`;
///   the rest is a Llama with NEOX RoPE (llama-model.cpp's NEOX group),
///   no `rope.dimension_count` and no `rope.freq_base` in the file
///   (`conversion/orion.py:13-37` writes neither).
/// - `nemotron` (Nemotron-4, Minitron): `nemotron.cpp:18-19,25-26,33-34`
///   the same six, plus the ungated ReLU-squared FFN `arcee` already
///   serves (`uses_relu_sqr`), partial NEOX RoPE, and OPTIONAL
///   `attn_output.bias` / `ffn_up.bias` / `ffn_down.bias` (`:31,40-41`,
///   `TENSOR_NOT_REQUIRED`) that a file carrying them leaves UNREAD
///   here, which `assert_every_tensor_consumed` refuses.
///
/// Three more closed the same day once `crate::proj_bias` served the
/// REQUIRED `attn_output.bias` / `ffn_up.bias` / `ffn_down.bias` that
/// had been their other blocker: `starcoder2` (`starcoder2.cpp:23,35,44`,
/// an ungated GELU FFN), `codeshell` (`codeshell.cpp:24,31,39`, the
/// same with a partial rotary) and `jais2` (`jais2.cpp:20,30,44`, the
/// ReLU-squared FFN); `tests/proj_bias_graphs.rs`.
///
/// `stablelm` followed (`stablelm.cpp:20-21,27-28,38-39`; the pre-FFN
/// pair is `TENSOR_NOT_REQUIRED`, and its absence is the shared-norm
/// parallel residual `crate::parallel_residual` serves), with its
/// per-head LayerNorm QK norm refused by name
/// (`crate::qk_layer_norm`); `tests/stablelm_graphs.rs`. `gptneox`
/// (`gptneox.cpp:57-58,63-64,72-73`, all six REQUIRED) followed on the
/// parallel residual's other arm; `tests/parallel_residual_graphs.rs`.
/// `falcon` (`falcon.cpp:20-21,32-33`, plus the OPTIONAL `attn_norm_2`
/// pair at `:35-36`) followed it; `tests/falcon_graphs.rs`. `phi2`
/// (`phi2.cpp:19-20,27-28`) followed on `output.bias`;
/// `tests/phi2_graphs.rs`.
///
/// The two the group still holds, each for something ELSE on top of
/// this norm (the norm is done for both): `starcoder` a learned
/// `position_embd` with no RoPE; `phimoe` an `output.bias` on the LM
/// head and LongRoPE. `tests/attn_bias.rs` pins both as refused with
/// the bias named.
///
/// Every row (`orion`, `nemotron`, `starcoder2`, `codeshell`, `jais2`,
/// `stablelm`, `gptneox`, `falcon`, `phi2`, `gpt2`, `starcoder`,
/// `bloom`, `jais`) now states `NormFunction::LayerNormBias` in
/// `crate::models`.
pub fn uses_biased_layer_norm(arch: &str) -> bool {
    crate::models::ArchFacts::of(arch)
        .tensors
        .norm_sites
        .function
        == crate::norm::NormFunction::LayerNormBias
}

/// Does this architecture normalise with an RMSNorm with a learned
/// weight AND bias? Derived from its norm-site row: `phimoe`, the one
/// such graph, states it in `crate::models::phimoe` (#403 step 6).
pub fn uses_biased_rms_norm(arch: &str) -> bool {
    crate::models::ArchFacts::of(arch)
        .tensors
        .norm_sites
        .function
        == crate::norm::NormFunction::RmsBias
}

/// llama.cpp's hardcoded alternating sliding-window layout for one
/// architecture: the period, *and* which end of each period is the
/// full-attention layer.
///
/// `llama_hparams::set_swa_pattern` (`src/llama-hparams.cpp:8-22`) has
/// two phases, and they are not interchangeable:
///
/// - `dense_first = false`: `is_swa[il] = il % p < (p - 1)` -- the
///   **last** layer of every period is full attention.
/// - `dense_first = true`:  `is_swa[il] = il % p != 0` -- the **first**
///   layer of every period is full attention.
///
/// For a 32-layer period-4 model the two disagree on 16 of the 32
/// layers. Storing only the period would therefore not be a partial
/// transcription, it would be a wrong one for the four architectures
/// llama.cpp passes `dense_first = true`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwaPattern {
    /// llama.cpp's `swa_period` seed literal.
    pub period: usize,
    /// llama.cpp's `dense_first` argument to `set_swa_pattern`.
    pub dense_first: bool,
}

/// Every architecture for which llama.cpp seeds a sliding-window period
/// *before* letting `{arch}.attention.sliding_window_pattern` override
/// it, transcribed from `src/models/*.cpp`.
///
/// The period is not in the file for these families -- llama.cpp
/// hardcodes it per architecture and only lets the metadata key override
/// it (`ml.get_key_or_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN,
/// swa_period, false)` after seeding `swa_period` with the literal
/// below). A missing key therefore does **not** mean "every layer is
/// windowed", which is what frink assumed: `layer_sliding_window`
/// returns the window for all layers when `swa_pattern` is `None`, so a
/// gpt-oss or cohere2 checkpoint ran its full-attention layers through a
/// 128-token window and answered from a truncated history.
///
/// Two llama.cpp spellings are deliberately absent, because neither is
/// a per-arch *period*:
///
/// - `set_swa_pattern(0)` (`deepseek4.cpp:68`, `dflash.cpp:54`) makes
///   **every** layer sliding, which is what frink already does for a
///   declared window with no pattern.
/// - `set_swa_pattern(1)` (`phi3.cpp:23`) makes **no** layer sliding,
///   and phi3 zeroes `n_swa` and sets `swa_type = NONE` on the same
///   branch, so there is no window left to place.
///
/// Architectures that only ever read a per-layer *array*
/// (`get_key_or_arr(..., hparams.is_swa_impl, n_layer)`: `gemma4`,
/// `gemma4-assistant`, `step35`, `mimo2`, `dflash`) seed no scalar and
/// so have no default to pin.
///
/// Pinned by `tests/swa_pattern.rs`.
/// Architectures where llama.cpp DISABLES sliding-window attention even
/// though the checkpoint declares a window.
///
/// `src/models/phi3.cpp:12-24`: if `attention.sliding_window` is present
/// and non-zero, llama.cpp warns, then sets `n_swa = 0`,
/// `swa_type = LLAMA_SWA_TYPE_NONE` and `set_swa_pattern(1)` -- i.e. NO
/// layer slides. Its own comment says the conversion scripts populate
/// the key wrongly and links the PR that turned it off.
///
/// frink read the key and, having no per-architecture period for
/// `phi3`, windowed EVERY layer. So a Phi-3 or Phi-4 model attended over
/// a truncated history on every layer where llama.cpp attends over the
/// whole context. `phi3` is in [`AUDITED_GENERIC_GQA`], and
/// `models/Phi-4-mini-instruct-Q4_K_M.gguf` really does declare
/// `phi3.attention.sliding_window = 262144` -- so this was live on a
/// model in the benchmark suite, not hypothetical.
///
/// This is deliberately a REFUSAL TO HONOUR the key rather than a
/// transcribed period: llama.cpp is not choosing a different window
/// here, it is declining to use the one in the file.
///
/// # The second cause, and why it shares this predicate
///
/// `src/models/exaone4.cpp:4-14` wraps the ENTIRE SWA setup --
/// `swa_type`, `n_swa`, `set_swa_pattern`, both SWA RoPE fields -- in
/// `if (hparams.n_layer() == 64)` (the TRUNK: the common loader has
/// already subtracted `nextn_predict_layers`, `llama-model.cpp:1411`),
/// and only then reads `LLM_KV_ATTENTION_SLIDING_WINDOW` at :14 into an
/// `hparams.n_swa` no layer consults. So EXAONE-4 1.2B (30 layers)
/// attends over the whole context on every layer no matter what its
/// file declares, and EXAONE-4 32B (64) slides, at 4096 when the file
/// declares no window (`:6`, [`SwaWindowOverride::Seed`]).
///
/// It is the same QUESTION as `phi3`'s -- "does this file get a window
/// at all" -- so it is the same predicate rather than a second one
/// beside it. `crate::rope_layers::rope_layers` takes this function's
/// answer, not the raw presence of the key, and getting that wrong
/// would rope the 1.2B as if it were the 32B: `exaone4.cpp:111` gates
/// rotation on `is_swa(il)`, so a spurious window would silently stop
/// three layers in four from rotating.
pub fn swa_disabled_by_arch(arch: &str, n_layers: usize) -> bool {
    matches!(swa_window_override(arch, n_layers), SwaWindowOverride::Drop)
}

/// What llama.cpp does with a nonzero `attention.sliding_window` the
/// file declares, for the architectures whose `load_arch_hparams` does
/// not simply honour it.
///
/// Four answers, one table: HONOUR (every architecture not named),
/// DROP (the two [`swa_disabled_by_arch`] rows -- no layer slides),
/// PIN (the window is replaced by a literal, and the layers still
/// slide), and SEED (a literal when the file declares none). [`swa_disabled_by_arch`] is DERIVED from this so the two
/// cannot disagree about which rows decline the file's value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SwaWindowOverride {
    /// The file's value is the window.
    Honour,
    /// No window at all, whatever the file says.
    Drop,
    /// This window, whatever the file says.
    Pin(usize),
    /// This window when the file declares none, else the file's: the
    /// graph seeds `n_swa` and then reads the key as OPTIONAL
    /// (`exaone4.cpp:6,14`). A declared ZERO overwrites the seed with a
    /// window that masks every key, which the loader refuses.
    Seed(usize),
}

/// The third case's one row: `src/models/smallthinker.cpp:4-8` reads
/// `attention.sliding_window` into `n_swa`, tests it for `> 0`, and
/// on that branch assigns `hparams.n_swa = 4096` -- the value it just
/// read is used as a flag and then overwritten. So a SmallThinker file
/// declaring 3 slides at 4096, and libllama's logits for a fixture
/// declaring 3 and the same fixture declaring 4096 are BYTE-IDENTICAL
/// (measured, `tests/router_input_graphs.rs`). A file declaring 0 or
/// nothing takes the other branch (`:16-18`): no window, every layer
/// rotated.
///
/// This is a PIN rather than a DROP because the layers still slide
/// (`:11` calls `set_swa_pattern`) and the SWA RoPE base still applies
/// (`:13-15`); only the width is upstream's literal. Honouring the
/// file's value here would mask three layers in four over a window
/// the graph never uses. `conversion/smallthinker.py:32-38` writes the
/// real `sliding_window_size` (4096 on every published SmallThinker),
/// so on a real export the pin and the file agree and a reader cannot
/// tell them apart; the fixture declares 3 so that they cannot.
pub const SMALLTHINKER_PINNED_WINDOW: usize = 4096;

/// See [`SwaWindowOverride`].
pub fn swa_window_override(arch: &str, n_layers: usize) -> SwaWindowOverride {
    (crate::models::ArchFacts::of(arch).rules.swa_window_override)(arch, n_layers)
}

/// [`swa_window_override`] for `HparamRules::LEGACY`: the file's
/// window. Every override is a `crate::models` rule now (`exaone4`'s
/// layer-count gate, `phi3`'s drop, the seeds and the pin).
pub fn swa_window_override_from_table(_arch: &str, _n_layers: usize) -> SwaWindowOverride {
    SwaWindowOverride::Honour
}

/// Architectures whose FFN gate uses GELU rather than SiLU, i.e. GeGLU
/// rather than SwiGLU.
///
/// llama.cpp picks this PER ARCHITECTURE -- it is the `LLM_FFN_GELU` vs
/// `LLM_FFN_SILU` argument each `src/models/*.cpp` passes to `build_ffn`
/// / `build_moe_ffn` -- and frink picked it per FAMILY, which is not
/// the same partition. `grok` is the case that proves it:
/// `src/models/grok.cpp:165` passes `LLM_FFN_GELU` to `build_moe_ffn`,
/// but `grok` is `DecoderFamily::StandardGqa`, so frink handed it
/// SwiGLU and would have computed a different FFN on every layer.
///
/// It was latent while `grok` refused as unaudited, and it is LIVE
/// now: `tests/grok_graphs.rs` compares the GELU experts against
/// libllama, at the GeGLU tolerance that llama.cpp's f16 GELU table
/// forces on every GeGLU row.
///
/// The other `LLM_FFN_GELU` users upstream -- `bert`, `bloom`,
/// `codeshell`, `falcon`, `gpt2`, `gptneox`, `mpt`, `phi2`, `starcoder`,
/// `starcoder2`, `t5`, `wavtokenizer-dec` -- are all `Deferred` or
/// `DedicatedOnly` here, so none reaches the generic path and none is
/// listed. The Gemma lineage is GELU too and stays on the family rule,
/// because every Gemma row IS `GemmaFamily`.
pub fn uses_geglu(arch: &str) -> bool {
    crate::models::ArchFacts::of(arch).ffn.geglu
}

/// [`uses_geglu`] from the legacy tables: none left (`grok` and
/// `spark2_5` are in `crate::models`).
pub(crate) fn uses_geglu_from_table(_arch: &str) -> bool {
    false
}

/// Architectures whose FFN is the UNGATED ReLU-squared MLP:
/// `build_ffn(up, NULL gate, down, LLM_FFN_RELU_SQR, LLM_FFN_SEQ)`,
/// i.e. `down(relu(up(x))^2)` (`arcee.cpp:123-128`).
///
/// Five graphs pass `LLM_FFN_RELU_SQR` upstream -- measured, by
/// grepping `src/models/*.cpp`: `arcee`, `plm`, `nemotron`, `jais2`,
/// `nemotron-h` (the GGUF string is `nemotron_h`; the MoE sibling's
/// dense shared expert and its experts pass it too, `:190,227`). All
/// five serve it: `plm` on the MLA engine (`crate::mla_arch` reads the
/// same fact from its own table, and
/// `mla_arch_and_this_table_agree_about_plm` pins that they agree), the
/// rest on the generic path.
pub fn uses_relu_sqr(arch: &str) -> bool {
    crate::models::ArchFacts::of(arch).ffn.relu_sqr
}

/// [`uses_relu_sqr`] from this list alone (`arcee`, `nemotron` and
/// `jais2` are in `crate::models`, #403 step 9f).
pub(crate) fn uses_relu_sqr_from_table(arch: &str) -> bool {
    // `nemotron_h` and `nemotron_h_moe` are in `crate::models` (#403
    // step 9j).
    matches!(arch, "plm")
}

/// Architectures whose FFN is the UNGATED GELU MLP:
/// `build_ffn(up, up_b, NULL gate, down, down_b, LLM_FFN_GELU,
/// LLM_FFN_SEQ)`, i.e. `down(gelu(up(x) + up_b)) + down_b`
/// (`starcoder2.cpp:125-131`, `codeshell.cpp:120-126`).
///
/// Eleven graphs pass `LLM_FFN_GELU` under `LLM_FFN_SEQ` upstream --
/// measured, `grep -l 'LLM_FFN_GELU, *LLM_FFN_SEQ' src/models/*.cpp`:
/// `bert`, `bloom`, `codeshell`, `falcon`, `gptneox`, `gpt2`, `mpt`,
/// `phi2`, `starcoder`, `starcoder2`, `wavtokenizer-dec`. The two
/// listed reach the generic path with nothing else in the way once the
/// projection biases are served (`crate::proj_bias`); `bert` and
/// `wavtokenizer-dec` are not decoders, `bloom` / `gpt2` / `mpt` /
/// `starcoder` has no RoPE; `gptneox`, `falcon` and `phi2` joined once
/// the parallel residual was served (`crate::parallel_residual`). The
/// five here map to `FfnActivation::GeluUngated`.
pub fn uses_gelu_ungated(arch: &str) -> bool {
    crate::models::ArchFacts::of(arch).ffn.gelu_ungated
}

#[cfg(test)]
mod relu_sqr_tests {
    use super::*;

    /// Two tables say what `plm`'s dense FFN is -- this one, read by
    /// the generic loader, and `crate::mla_arch`'s row, read by the MLA
    /// loader. They must agree, and the MLA table must say ReluSqr for
    /// exactly the rows this one names.
    #[test]
    fn mla_arch_and_this_table_agree_about_plm() {
        for row in crate::mla_arch::MLA_ENGINE_ARCHS {
            let ungated = row.dense_act.ungated().is_some();
            assert_eq!(
                ungated,
                uses_relu_sqr(row.name),
                "`{}`: mla_arch says ungated={ungated}, uses_relu_sqr disagrees",
                row.name
            );
        }
        assert!(matches!(
            crate::mla_arch::mla_arch("plm").unwrap().dense_act,
            frink_moe::GluAct::ReluSqr
        ));
    }
}

/// Architectures whose experts are the GATED ReLU MLP:
/// `build_moe_ffn(..., LLM_FFN_RELU, ...)` with `gate_exps` present,
/// which `llama-graph.cpp:2195-2197` runs as `ggml_reglu_split(gate,
/// up)`, i.e. `down(relu(gate(x)) * up(x))` (`smallthinker.cpp:62,158`).
///
/// ONE graph passes `LLM_FFN_RELU` to `build_moe_ffn` upstream --
/// measured, `grep -n 'LLM_FFN_RELU[^_]' src/models/*.cpp` over all
/// 140: `smallthinker.cpp:158`. The only other two hits, `t5.cpp:243,
/// 345`, are `build_ffn` with a NULL gate (ungated `relu(up)`, a
/// different op again) on an encoder-decoder engine, so they are not
/// listed. Distinct from [`uses_relu_sqr`] on purpose: that is
/// `LLM_FFN_RELU_SQR` with NO gate, served by aliasing gate to up, and
/// a loader that aliased this one would compute `relu(up) * up` on a
/// file whose gate tensor it had silently dropped.
pub fn uses_reglu(arch: &str) -> bool {
    crate::models::ArchFacts::of(arch).ffn.reglu
}

pub fn default_swa_layout(arch: &str) -> Option<SwaPattern> {
    crate::models::ArchFacts::of(arch).swa.default_layout
}

/// [`default_swa_layout`] from this table alone, for
/// `ArchFacts::from_tables`.
pub(crate) fn default_swa_layout_from_table(arch: &str) -> Option<SwaPattern> {
    let last_dense = |period| {
        Some(SwaPattern {
            period,
            dense_first: false,
        })
    };
    let dense_first = |period| {
        Some(SwaPattern {
            period,
            dense_first: true,
        })
    };
    match arch {
        // src/models/gemma3n.cpp:4 says 5, NOT 6. This was transcribed
        // as 6 alongside gemma3 and is simply wrong. Inert only because
        // `gemma3n` refuses for other reasons today.
        "gemma3n" => last_dense(5),
        // src/models/gemma-embedding.cpp:5. Deferred (embedding scope),
        // so latent rather than live.
        "gemma-embedding" => last_dense(6),
        // src/models/gemma-embedding2.cpp:5 and muse-glimmer.cpp:13,
        // the two `load_swa_pattern` callers this table missed (#420).
        "gemma-embedding2" => last_dense(6),
        // Added after an audit found this table covered 6 architectures
        // where llama.cpp hardcodes a period for 17. A MISSING entry is
        // not neutral: with no period, every layer gets windowed, so a
        // model whose full-attention layers should see the whole context
        // sees only a window instead. That is a different model, and it
        // fails silently.
        //
        // src/models/exaone-moe.cpp:6. SWA is unconditional there
        // with n_swa = 128, so without this every layer ran with a
        // 128-token history.
        // src/models/afmoe.cpp:17. LIVE: `afmoe` is audited, and its
        // fixture's window is narrower than the prompt
        // (`tests/gated_attention_graphs.rs`).
        // --- dense_first = true -----------------------------------
        //
        // These four put the full-attention layer at `il % p == 0`, not
        // at `il % p == p - 1`. `ModelConfig::layer_sliding_window`
        // implements BOTH phases and carries this flag as
        // `swa_dense_first`; it used to implement only the first, which
        // is why `smallthinker` and `laguna` windowed every layer.
        //
        // src/models/smallthinker.cpp:9-11. Latent: `smallthinker` is
        // triaged NEW CODE on its raw-input router and ReLU experts, so
        // it refuses before this row is consulted. This used to say
        // LIVE, and was wrong: the triage row predates the comment.
        // src/models/laguna.cpp:39-41 (its own comment: "XS.2: FULL at
        // il%4==0"). LIVE: `laguna` is on the generic GQA path.
        // src/models/modern-bert.cpp:8-10. Deferred (encoder scope), so
        // latent.
        "modern-bert" => dense_first(3),
        _ => None,
    }
}

/// True when this architecture's SWA layers use the model's own RoPE
/// base rather than llama.cpp's `rope_freq_base_train_swa` default of
/// `10000`.
///
/// `llama_hparams` defaults that field to `10000.0f`
/// (`src/llama-hparams.h:127`) and the Gemma-3 lineage relies on the
/// default; the architectures listed here instead open with
/// `hparams.rope_freq_base_train_swa = hparams.rope_freq_base_train;`
/// before letting `rope.freq_base_swa` override it. frink applied the
/// Gemma default to everything, which rotates a gpt-oss SWA layer at
/// theta 10000 instead of its real 150000. Answers through the registry.
pub fn swa_rope_base_follows_model(arch: &str) -> bool {
    crate::models::ArchFacts::of(arch)
        .swa
        .rope_base_follows_model
}

/// [`swa_rope_base_follows_model`] from this list alone (`exaone4` and
/// `olmo2` are in `crate::models`).
pub(crate) fn swa_rope_base_follows_model_from_table(arch: &str) -> bool {
    matches!(arch, "dflash")
}

/// True when this architecture's SWA layers inherit the model's TRAINED
/// RoPE position scale rather than llama.cpp's
/// `rope_freq_scale_train_swa` default of `1.0`.
///
/// The sibling of [`swa_rope_base_follows_model`], and deliberately NOT
/// derived from it: llama.cpp defaults both fields
/// (`src/llama-hparams.h:127,129`) and each architecture assigns them
/// independently, so the two lists differ. `olmo2.cpp:13-14` and
/// `laguna.cpp:47-48` seed the BASE from the model and then pin the
/// SCALE to `1.0` -- laguna's own comment is "SWA uses plain RoPE (no
/// YaRN scaling); do NOT inherit full layers 1/factor". Collapsing the
/// two tables into one would rope those two architectures wrong in
/// exactly the way this function exists to stop.
///
/// The default matters more than the list. `gemma3.cpp:11` reads only
/// `LLM_KV_ROPE_FREQ_BASE_SWA` and never touches
/// `rope_freq_scale_train_swa`, so Gemma-3's sliding layers rope at
/// scale `1.0` while its full-attention layers use the trained scale --
/// and the converter agrees, writing `rope.scaling.factor` from
/// `rope_parameters["full_attention"]` alone (`conversion/base.py:1222`,
/// whose own comment is "TODO: Handle sliding_attention similarly when
/// models start implementing it").
///
/// Every name here is a `hparams.rope_freq_scale_train_swa =
/// hparams.rope_freq_scale_train;` in `src/models/`, at the line given.
/// Answers through the registry.
pub fn swa_rope_scale_follows_model(arch: &str) -> bool {
    crate::models::ArchFacts::of(arch)
        .swa
        .rope_scale_follows_model
}

/// [`swa_rope_scale_follows_model`] from this list alone (`exaone4` is
/// in `crate::models`).
pub(crate) fn swa_rope_scale_follows_model_from_table(arch: &str) -> bool {
    matches!(
        arch,
        "dflash" // dflash.cpp:59, :71
    )
}

/// True when this architecture's graph multiplies every token
/// embedding by `sqrt(n_embd)` as ARITHMETIC, reading no key for it.
///
/// Measured over all 155 `src/models/*.cpp` for
/// `ggml_scale(ctx0, inpL, sqrtf(...n_embd...))`: every Gemma graph
/// (`gemma.cpp:49`, `gemma2.cpp:70`, `gemma3.cpp:93`, `gemma3n.cpp:104`,
/// `gemma4.cpp:155`, `gemma-embedding.cpp:85`) and exactly ONE other,
/// `afmoe.cpp:120` ("MuP scaling"). The Gemma side was a `family`
/// match in `loader.rs`; `afmoe` is not a Gemma and does the same
/// thing, so the fact is a table here rather than a second `if`
/// beside the first.
///
/// This is about the ARITHMETIC, not the key. A file for one of these
/// declaring `{arch}.embedding_scale` describes something its graph
/// does not do, and `scalar_multipliers::multiplier_support` --
/// which lists none of them -- refuses the key before this is asked.
pub fn embeddings_scaled_by_sqrt_n_embd(arch: &str, family: DecoderFamily) -> bool {
    // `afmoe` (`afmoe.cpp:120`, "MuP scaling") states it in
    // `crate::models::afmoe`; this is the family's half.
    let _ = arch;
    matches!(family, DecoderFamily::GemmaFamily)
}

/// llama.cpp's `hparams.f_attention_scale`, but only when it DIFFERS
/// from the `1/sqrt(head_dim)` every frink attention kernel already
/// applies. `None` means "the kernels' own scale is already right", so
/// a caller stores it straight into `ModelConfig::attention_scale`.
///
/// Only the Gemma-2 and Gemma-3 27B checkpoints answer `Some`:
///
/// ```cpp
/// // src/models/gemma3.cpp:30-33 (src/models/gemma2.cpp:26-29 identical in shape)
/// hparams.f_attention_scale = type == LLM_TYPE_27B
///     ? 1.0f / std::sqrt(float(hparams.n_embd / hparams.n_head(0)))
///     : 1.0f / std::sqrt(float(hparams.n_embd_head_k()));
/// ```
///
/// and llama.cpp applies it as an explicit `ggml_scale` on Q followed by
/// `build_attn(..., 1.0f)` (`gemma3.cpp:154`, `gemma2.cpp:110`), which is
/// what [`crate::config::ModelConfig::attention_scale`] means here.
///
/// **The selector is the LAYER COUNT, not a comparison of the two
/// widths.** `LLM_TYPE_27B` comes from `switch (hparams.n_layer())`
/// (`gemma3.cpp:20-28` `case 62`, `gemma2.cpp:19-23` `case 46`), and
/// deriving it instead from `n_embd / n_head != head_dim` would be
/// wrong for EVERY other Gemma size -- all of them have
/// `n_embd / n_head != head_dim` too, and all of them take llama.cpp's
/// `1/sqrt(n_embd_head_k)` branch. See
/// `gemma_27b_is_the_only_size_that_overrides_the_kernel_scale`.
///
/// `hidden_dim / n_heads` is integer division on purpose: llama.cpp
/// divides two `uint32_t` and only then converts to float.
///
/// `jais` is the one other graph with a literal: `jais.cpp:81-83`
/// passes `kq_scale = 1.0f / float(n_embd_head)` -- `1/d`, not
/// `1/sqrt(d)` (Jais's muP attention) -- to `build_attn` on every layer.
/// Measured: `grep -n "1.0f/float(n_embd_head)" src/models/*.cpp` over
/// all 155 graphs is that one file.
pub fn attention_scale_override(
    arch: &str,
    n_layers: usize,
    hidden_dim: usize,
    n_heads: usize,
    head_dim: usize,
) -> Option<f32> {
    (crate::models::ArchFacts::of(arch)
        .rules
        .attention_scale_override)(arch, n_layers, hidden_dim, n_heads, head_dim)
}

/// [`attention_scale_override`] from this function's arms alone, for
/// `HparamRules::LEGACY` (`jais`'s `1 / head_dim` is
/// `crate::models::jais`'s rule).
pub fn attention_scale_override_from_table(
    _arch: &str,
    _n_layers: usize,
    _hidden_dim: usize,
    _n_heads: usize,
    _head_dim: usize,
) -> Option<f32> {
    // `case 62` / `case 46` in the `switch (hparams.n_layer())` that
    // picks `LLM_TYPE_27B`. Every other Gemma architecture
    // (`gemma-embedding`, `gemma3n`, `gemma4`) sets `f_attention_scale`
    // unconditionally and has no 27B branch at all.
    // Every row is in `crate::models` now (`gemma2`, `gemma3`, `jais`).
    None
}

/// Gemma-2 / Gemma-3 at 27B: `1 / sqrt(n_embd / n_head)` where it
/// differs from the kernels' `1 / sqrt(head_dim)`. `layers_27b` is the
/// `case` that picks `LLM_TYPE_27B` in the graph's `load_arch_hparams`
/// (`gemma2.cpp` 46, `gemma3.cpp` 62); every other size takes none.
pub fn gemma_27b_attention_scale(
    layers_27b: usize,
    n_layers: usize,
    hidden_dim: usize,
    n_heads: usize,
    head_dim: usize,
) -> Option<f32> {
    if head_dim == 0 || n_layers != layers_27b || n_heads == 0 {
        return None;
    }
    let scale = 1.0 / ((hidden_dim / n_heads) as f32).sqrt();
    let kernel_scale = 1.0 / (head_dim as f32).sqrt();
    (scale != kernel_scale).then_some(scale)
}

/// Metadata keys that, when present with a nonzero value, require math
/// frink's generic decoder does not implement *unless* the architecture
/// profile opts into those features (Gemma family), or the architecture
/// states `ScalingFacts::logit_softcap` for the softcaps. Derived
/// from the facts: [`crate::models::ArchFacts::unsupported_feature_keys`].
pub fn unsupported_feature_keys(arch: &str) -> Vec<(String, &'static str)> {
    crate::models::ArchFacts::of(arch).unsupported_feature_keys(arch)
}

/// Scalar multipliers a checkpoint can declare in metadata that the
/// generic decoder does not apply, with the value that means "no-op".
/// Derived from [`crate::scalar_multipliers::multiplier_support`]: see
/// [`crate::models::ArchFacts::unsupported_scaling_keys`].
pub fn unsupported_scaling_keys(arch: &str) -> Vec<(String, &'static str, f32)> {
    crate::models::ArchFacts::of(arch).unsupported_scaling_keys(arch)
}

/// Markdown coverage table for docs / CI drift checks.
pub fn coverage_report_markdown() -> String {
    let mut lines = vec![
        "# Architecture coverage manifest".to_string(),
        String::new(),
        "Generated from `frink_models::capability::architecture_catalog`.".to_string(),
        "Source of truth for names: pinned llama.cpp `LLM_ARCH_NAMES`.".to_string(),
        String::new(),
        // The coverage claim, emitted by the GENERATOR rather than
        // written into the file: a hand-edited paragraph in a
        // generated document survives exactly until the next
        // `frink archs --write`.
        //
        // No count is restated here. `tests/arch_coverage.rs` measures
        // it and owns it; a number in two places is a number that
        // disagrees with itself eventually, which is this repo's
        // dominant bug shape pointed at its own documentation.
        "**Every architecture name llama.cpp can write has a row here**, \
         and `resolve_architecture` answers for all of them. That is not \
         a claim that all of them run: most of this table is refusals \
         and deferrals, which is coverage here and not a gap. It is the \
         claim that no name falls through -- a file this engine cannot \
         serve is refused by name with a reason, never answered with \
         `None`."
            .to_string(),
        String::new(),
        "`crates/frink-models/tests/arch_coverage.rs` holds that, against \
         a copy of `LLM_ARCH_NAMES` committed beside it with the pin it \
         came from. CI has no llama.cpp checkout, and a coverage test \
         that skips itself when the source is absent checks nothing on \
         the one machine that matters; an `#[ignore]`d test re-derives \
         the names from a checkout and prints the diff when the pin \
         moves."
            .to_string(),
        String::new(),
        "Measured against a serving engine that loads HuggingFace \
         checkpoints directly instead of GGUF, six text-generation \
         architectures it names have no GGUF converter at all, in \
         llama.cpp or in `gguf-py`: `granitemoeshared`, `longcat-flash`, \
         `opt`, `solar`, `telechat2`, `zamba2`. No GGUF file can declare \
         them, so they are not reachable work for this engine until a \
         converter exists upstream. One more, `step3`, is superseded by \
         `step35`, which runs. Everything else with a GGUF form is in \
         the table below, so the gap between the two inventories is in \
         the CONVERTER and not in this decoder."
            .to_string(),
        String::new(),
        "| GGUF arch | Scope | Family | Memory | Path |".to_string(),
        "|---|---|---|---|---|".to_string(),
    ];
    for p in architecture_catalog() {
        let path = match p.path {
            ArchPath::GenericGqa { .. } => "generic-gqa",
            ArchPath::TestFixture { .. } => "test-fixture",
            ArchPath::DedicatedOnly { .. } => "dedicated",
            ArchPath::Deferred { .. } => "deferred",
        };
        lines.push(format!(
            "| `{}` | {:?} | {:?} | {:?} | {} |",
            p.gguf_name, p.scope, p.family, p.memory, path
        ));
    }
    lines.push(String::new());
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::RopeLayout;

    #[test]
    fn known_mainstream_families_resolve() {
        assert_eq!(
            resolve_architecture("llama"),
            Some(ArchPath::GenericGqa {
                rope: RopeLayout::Norm
            })
        );
        assert_eq!(
            resolve_architecture("qwen2moe"),
            Some(ArchPath::GenericGqa {
                rope: RopeLayout::Neox
            })
        );
        // `mistral`, `mixtral` and `yi` are NOT here any more. They are
        // resolved, but refused: no converter writes those strings and
        // libllama refuses them outright, so they are alias rows that
        // exist to say "your file is spelled `llama`", not families
        // that load. Pinned by
        // `the_alias_rows_are_refused_as_strings_no_converter_writes`.
        for alias in ["mistral", "mixtral", "yi"] {
            assert!(
                matches!(
                    resolve_architecture(alias),
                    Some(ArchPath::DedicatedOnly { .. })
                ),
                "`{alias}` must be refused, not routed to the generic decoder"
            );
        }
        assert_eq!(
            resolve_architecture("phi3"),
            Some(ArchPath::GenericGqa {
                rope: RopeLayout::Neox
            })
        );
        assert_eq!(
            resolve_architecture("phi4"),
            Some(ArchPath::GenericGqa {
                rope: RopeLayout::Neox
            })
        );
        assert_eq!(
            resolve_profile("phi4").map(|p| p.family),
            Some(DecoderFamily::PhiFamily)
        );
        assert_eq!(
            resolve_architecture("gemma3"),
            Some(ArchPath::GenericGqa {
                rope: RopeLayout::Neox
            })
        );
        for arch in ["gemma4", "gemma4-assistant"] {
            assert!(
                matches!(
                    resolve_architecture(arch),
                    Some(ArchPath::DedicatedOnly { .. })
                ),
                "{arch} uses dedicated Gemma4 engine"
            );
            assert_eq!(
                resolve_profile(arch).map(|p| p.family),
                Some(DecoderFamily::GemmaFamily)
            );
        }
        assert!(matches!(
            resolve_architecture("gemma3n"),
            Some(ArchPath::DedicatedOnly { .. })
        ));
        assert_eq!(
            resolve_architecture("deepseek"),
            Some(ArchPath::GenericGqa {
                rope: RopeLayout::Norm
            })
        );
        assert_eq!(
            resolve_profile("qwen3").map(|p| p.qk_norm),
            Some(QkNormStyle::PerHead)
        );
    }

    #[test]
    fn deepseek2_is_dedicated_mla_not_generic() {
        assert!(matches!(
            resolve_architecture("deepseek2"),
            Some(ArchPath::DedicatedOnly { .. })
        ));
    }

    #[test]
    fn unknown_architecture_is_none() {
        assert_eq!(resolve_architecture("totally-unknown-arch"), None);
        // t5 is registered as dedicated encoder-decoder stub
        assert!(matches!(
            resolve_architecture("t5"),
            Some(ArchPath::DedicatedOnly { .. })
        ));
    }

    #[test]
    fn dedicated_paths_are_not_generic() {
        assert!(matches!(
            resolve_architecture("glm-dsa"),
            Some(ArchPath::DedicatedOnly { .. })
        ));
        assert!(matches!(
            resolve_architecture("deepseek4"),
            Some(ArchPath::DedicatedOnly { .. })
        ));
        assert!(
            matches!(
                resolve_architecture("minimax-m3"),
                Some(ArchPath::DedicatedOnly { .. })
            ),
            "minimax-m3 must fail closed, not silent generic GQA"
        );
        // `llama4` was a `DedicatedOnly` refusal here and is an audited
        // generic row now (tests/llama4_graphs.rs).
        assert!(is_audited_generic("llama4"));
        // `glm4` and `glm4moe` were DedicatedOnly refusals here and are
        // audited generic rows now (tests/glm4_graphs.rs,
        // tests/glm4moe_graphs.rs); `glm-dsa` stays on its engine.
        assert!(matches!(
            resolve_architecture("glm-dsa"),
            Some(ArchPath::DedicatedOnly { .. })
        ));
        assert!(matches!(
            resolve_architecture("glm4"),
            Some(ArchPath::GenericGqa {
                rope: RopeLayout::Norm
            })
        ));
        assert!(is_audited_generic("glm4"));
        assert!(matches!(
            resolve_architecture("glm4moe"),
            Some(ArchPath::GenericGqa {
                rope: RopeLayout::Neox
            })
        ));
        assert!(is_audited_generic("glm4moe"));
    }

    #[test]
    fn test_fixtures_remain_loadable() {
        for arch in ["ferroxtest", "ferroxtestmoe", "ferroxtestmixed"] {
            assert!(matches!(
                resolve_architecture(arch),
                Some(ArchPath::TestFixture { .. })
            ));
        }
    }

    #[test]
    fn catalog_has_unique_names() {
        let mut seen = std::collections::HashSet::new();
        for p in architecture_catalog() {
            assert!(
                seen.insert(p.gguf_name),
                "duplicate arch name {}",
                p.gguf_name
            );
        }
    }

    #[test]
    fn gemma_family_does_not_fail_closed_on_softcap_keys() {
        assert!(unsupported_feature_keys("gemma3").is_empty());
        assert!(!unsupported_feature_keys("llama").is_empty());
    }

    /// `grok` applies both softcaps, so neither key refuses it -- while
    /// every OTHER gate in that list still does, and every name on the
    /// softcap list is an audited row.
    ///
    /// The first half is what lets a real Grok file load at all:
    /// `conversion/grok.py:34` writes `attn_logit_softcapping` for every
    /// export. The second half is what keeps the exemption from
    /// widening into "softcaps are fine everywhere": `llama` must still
    /// refuse them, and the NextN gate must still reach `grok`.
    #[test]
    fn grok_is_exempt_from_the_softcap_keys_and_nothing_else() {
        let keys: Vec<String> = unsupported_feature_keys("grok")
            .into_iter()
            .map(|(k, _)| k)
            .collect();
        for softcap in [
            "grok.attention.logit_softcapping",
            "grok.attn_logit_softcapping",
            "grok.final_logit_softcapping",
        ] {
            assert!(
                !keys.iter().any(|k| k == softcap),
                "{softcap} must not refuse grok"
            );
        }
        // `nextn_predict_layers` used to be the "non-softcap gate still
        // applies" witness here. It is `crate::mtp_blocks` now, keyed by
        // which graphs read it, and `grok` is not one: its refusal
        // there is `a_non_reader_with_a_nonzero_count_is_refused_and_zero_is_not`.
        assert!(
            !keys.iter().any(|k| k.ends_with("nextn_predict_layers")),
            "nextn_predict_layers is decided by mtp_blocks::trunk_layers, not here: {keys:?}"
        );
        let llama: Vec<String> = unsupported_feature_keys("llama")
            .into_iter()
            .map(|(k, _)| k)
            .collect();
        assert!(llama.iter().any(|k| k == "llama.attn_logit_softcapping"));
        // Every graph outside the Gemma family that applies both
        // softcaps is in `crate::models`, and each must be audited.
        for def in crate::models::REGISTRY {
            if def.facts.scaling.logit_softcap {
                for arch in def.names {
                    assert!(
                        is_audited_generic(arch),
                        "`{arch}` applies the softcaps without a fixture proving both"
                    );
                }
            }
        }
    }

    /// The derived scaling refusals for `grok`: the two keys its graph
    /// does not read stay refused, the three it reads do not, and the
    /// OTHER attention spelling is refused for Granite.
    ///
    /// This is the half of `AttentionScaleKey` that a hand-written list
    /// could have got wrong silently: `attention.output_scale` had no
    /// refusal at all before `grok`, so a Granite file declaring it
    /// would have loaded and been ignored.
    #[test]
    fn the_scaling_refusals_for_grok_are_derived_from_its_attention_key() {
        let refused = |arch: &str| -> Vec<String> {
            unsupported_scaling_keys(arch)
                .into_iter()
                .map(|(k, _, _)| k)
                .collect()
        };
        let grok = refused("grok");
        assert_eq!(
            grok,
            vec![
                "grok.residual_scale".to_string(),
                "grok.attention.scale".to_string()
            ],
            "{grok:?}"
        );
        let granite = refused("granite");
        assert_eq!(granite, vec!["granite.attention.output_scale".to_string()]);
        let llama = refused("llama");
        assert!(llama.contains(&"llama.attention.output_scale".to_string()));
        assert!(llama.contains(&"llama.attention.scale".to_string()));
        assert_eq!(llama.len(), 5, "{llama:?}");
    }

    /// The parallel residual is served now (`crate::parallel_residual`),
    /// and every row that was refused for it is audited: what this test
    /// pins is that no row is refused for the residual any more.
    /// `cohere2moe` was the last to leave (2026-09-14) and is checked
    /// with the rest.
    ///
    /// `minicpm` used to be on this list and is NOT a residual-topology
    /// row -- it runs Granite's graph verbatim
    /// (`models.h:1594-1601`). It was here because its three hardcoded
    /// multipliers are invisible to a key-presence gate the same way a
    /// parallel residual is, which made the list's name wrong about one
    /// of its own members. `scalar_multipliers::MultiplierDefaults`
    /// applies them now and `tests/minicpm_graphs.rs` is the evidence.
    #[test]
    fn architectures_with_a_different_residual_topology_are_refused() {
        // The sequential-residual siblings stay on the generic path --
        // this is a named list, not a family-wide ban.
        //
        // `phimoe`, `starcoder2` and `nemotron` used to be checked here
        // too. They left the generic path for an unrelated reason (the
        // required bias tensors pinned by `tests/attn_bias.rs`); what
        // still has to hold is that neither they nor the archs below
        // are refused for a *residual* reason they do not have.
        // `nemotron` and `starcoder2` are generic again
        // (`uses_biased_layer_norm`, `crate::proj_bias`); `phimoe` is not.
        for arch in [
            "phi3",
            "plamo3",
            "qwen2",
            "llama",
            "nemotron",
            "orion",
            "starcoder2",
            "codeshell",
            "jais2",
            "stablelm",
            "gptneox",
            "plamo",
            "command-r",
            "falcon",
            "phi2",
            "cohere2",
            "cohere2moe",
            "phimoe",
            "gpt2",
            "starcoder",
        ] {
            assert!(
                matches!(
                    resolve_architecture(arch),
                    Some(ArchPath::GenericGqa { .. })
                ),
                "{arch} must stay generic"
            );
        }
    }

    /// Every architecture appears exactly once, so a refusal added next
    /// to an existing entry cannot be shadowed by whichever the lookup
    /// happens to find first.
    #[test]
    fn no_architecture_is_listed_twice() {
        let mut seen = std::collections::HashSet::new();
        for p in architecture_catalog() {
            assert!(seen.insert(p.gguf_name), "{} listed twice", p.gguf_name);
        }
    }

    /// Every key this gate refuses must be a key a converter actually
    /// writes, or the gate cannot fire.
    ///
    /// `unsupported_feature_keys` listed `{arch}.attention.logit_softcapping`.
    /// llama.cpp writes `{arch}.attn_logit_softcapping`
    /// (`llama-arch.cpp:213`), and no converter emits the first
    /// spelling -- so that arm never matched anything, for any non-Gemma
    /// architecture, ever. Meanwhile `loader.rs` reads BOTH spellings,
    /// so the value was read and applied with the generic formula
    /// instead of being refused. For `grok` that is a wrong answer:
    /// `grok.cpp` folds the real attention scale into the softcap and
    /// passes `kq_scale = 1.0f`.
    ///
    /// A gate that cannot fire is worse than a missing gate, because it
    /// reads as coverage.
    #[test]
    fn every_refused_key_is_one_a_converter_actually_writes() {
        let keys: Vec<String> = unsupported_feature_keys("llama")
            .into_iter()
            .map(|(k, _)| k)
            .collect();

        // Transcribed from `llama-arch.cpp`'s LLM_KV_NAMES.
        // `llama.attention.sliding_window_pattern` was on this list and
        // is deliberately off it: the alternating pattern IS
        // implemented (`ModelConfig::layer_sliding_window`, both
        // phases), so refusing it was a gate with a false reason that
        // also made the loader's own read of the key unreachable. See
        // the comment where it used to be. The array-valued case is
        // `crate::swa_layers` (`tests/window_array_graphs.rs`).
        for real in [
            "llama.attn_logit_softcapping",
            "llama.final_logit_softcapping",
        ] {
            assert!(
                keys.iter().any(|k| k == real),
                "{real} is a key llama.cpp writes and this gate must refuse it; \
                 gate currently holds {keys:?}"
            );
        }

        // Gemma implements all three, so it must still be exempt --
        // otherwise "fix the spelling" would have turned into "refuse
        // every Gemma checkpoint".
        assert!(
            unsupported_feature_keys("gemma2").is_empty(),
            "the Gemma family implements softcap and the SWA pattern"
        );
        // And the pattern key must not come back: a file carrying it
        // gets its period READ, which is what llama.cpp does.
        assert!(
            !keys.iter().any(|k| k.ends_with("sliding_window_pattern")),
            "the SWA pattern is implemented; refusing it makes the loader's read of the \
             key dead code: {keys:?}"
        );
    }

    /// An LFM2 decision export (`conversion/lfm2.py:258`,
    /// `add_decision_block_count`, spelled `{arch}.decision.block_count`
    /// in gguf-py's `Keys.Decision.BLOCK_COUNT`) must stop at the key:
    /// its trailing blocks are a non-causal scorer, not decoder layers.
    #[test]
    fn an_lfm2_decision_head_is_refused_by_its_key() {
        let keys: Vec<String> = unsupported_feature_keys("lfm2")
            .into_iter()
            .map(|(k, _)| k)
            .collect();
        assert!(
            keys.iter().any(|k| k == "lfm2.decision.block_count"),
            "{keys:?}"
        );
        // `decision.type` alone is an ordinary causal LM read for its
        // label logits, so it must not be on the list.
        assert!(!keys.iter().any(|k| k.ends_with("decision.type")));
    }

    /// llama.cpp picks Gemma's `f_attention_scale` on the LAYER COUNT
    /// (`gemma3.cpp:20-33`, `gemma2.cpp:19-29`), and every published
    /// Gemma size -- not just 27B -- has `n_embd / n_head != head_dim`.
    /// An override derived from "the two widths disagree" would fire on
    /// all eight rows below and mis-scale six of them, which is why this
    /// walks the real sizes rather than asserting the 27B number alone.
    ///
    /// Shipped broken: `loader.rs` hardcoded `attention_scale = None`
    /// beside a comment naming the 27B exception, so Gemma-2-27B scored
    /// `sqrt(144/128)` and Gemma-3-27B `sqrt(168/128)` too large on
    /// every layer -- a sharper softmax than the trained one, with no
    /// error.
    #[test]
    fn gemma_27b_is_the_only_size_that_overrides_the_kernel_scale() {
        /// One published Gemma size, as its GGUF header declares it.
        struct Size {
            arch: &'static str,
            n_layers: usize,
            n_embd: usize,
            n_head: usize,
            /// `attention.key_length`, llama.cpp's `n_embd_head_k()`.
            head_dim: usize,
            /// The denominator llama.cpp's 27B branch produces, or
            /// `None` where it takes the `1/sqrt(n_embd_head_k)` branch.
            want_denom: Option<f32>,
        }
        let size = |arch, n_layers, n_embd, n_head, head_dim, want_denom| Size {
            arch,
            n_layers,
            n_embd,
            n_head,
            head_dim,
            want_denom,
        };
        let sizes = [
            size("gemma2", 26, 2304, 8, 256, None),         // Gemma-2-2B
            size("gemma2", 42, 3584, 16, 256, None),        // Gemma-2-9B
            size("gemma2", 46, 4608, 32, 128, Some(144.0)), // Gemma-2-27B
            size("gemma3", 18, 640, 4, 256, None),          // Gemma-3-270M
            size("gemma3", 26, 1152, 4, 256, None),         // Gemma-3-1B
            size("gemma3", 34, 2560, 8, 256, None),         // Gemma-3-4B
            size("gemma3", 48, 3840, 16, 256, None),        // Gemma-3-12B
            size("gemma3", 62, 5376, 32, 128, Some(168.0)), // Gemma-3-27B
        ];
        for &Size {
            arch,
            n_layers,
            n_embd,
            n_head,
            head_dim,
            want_denom,
        } in &sizes
        {
            // The premise of the whole test: no Gemma size has
            // `n_embd / n_head == head_dim`, so "the widths disagree"
            // cannot be the selector.
            assert_ne!(
                n_embd / n_head,
                head_dim,
                "{arch}/{n_layers}L: if this ever holds, re-read the derivation"
            );
            let got = attention_scale_override(arch, n_layers, n_embd, n_head, head_dim);
            match want_denom {
                None => assert_eq!(
                    got, None,
                    "{arch}/{n_layers}L takes llama.cpp's 1/sqrt(n_embd_head_k) branch, \
                     which the attention kernels already apply"
                ),
                Some(denom) => {
                    let want = 1.0 / denom.sqrt();
                    let got = got.unwrap_or_else(|| {
                        panic!("{arch}/{n_layers}L is llama.cpp's LLM_TYPE_27B; scale must be set")
                    });
                    assert!(
                        (got - want).abs() < 1e-7,
                        "{arch}/{n_layers}L: want 1/sqrt({denom}) = {want}, got {got}"
                    );
                    // The direction of the correction: the kernels' own
                    // scale is the LARGER one, so the override shrinks
                    // the scores rather than growing them.
                    let kernel = 1.0f32 / (head_dim as f32).sqrt();
                    assert!(
                        kernel > got,
                        "{arch}/{n_layers}L: kernel scale {kernel} must exceed {got}"
                    );
                }
            }
        }
        // `gemma-embedding`, `gemma3n` and `gemma4` set
        // `f_attention_scale` unconditionally in llama.cpp and have no
        // `LLM_TYPE_27B` branch; nothing outside gemma2/gemma3 reaches
        // this at all.
        for arch in ["gemma-embedding", "gemma3n", "gemma4", "llama", "qwen3"] {
            assert_eq!(
                attention_scale_override(arch, 62, 5376, 32, 128),
                None,
                "{arch} has no LLM_TYPE_27B branch in llama.cpp"
            );
        }
    }
}
