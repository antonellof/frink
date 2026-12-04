//! Triage of the unaudited generic-path architectures (`crate::arch`):
//! the class of work each needs and the llama.cpp line that decides it.

use super::resolve_profile;

/// How much work admitting one UNAUDITED architecture to the generic
/// path would actually be.
///
/// Every architecture on the generic path that is not in
/// [`AUDITED_GENERIC_GQA`] refuses with
/// `LoadError::UnauditedArchitecture`, and that message used to say the
/// same thing for all 47 of them. It hid a real difference:
/// `bailingmoe2` needs a test fixture and nothing else, `deepseek` needs
/// one name added to one list, and `olmo2` needs a decoder that can skip
/// the two pre-norms it does not have. A user reading "nobody has
/// checked this" cannot tell a one-line fix from a new attention
/// implementation.
///
/// **A verdict here is a reading of BOTH trees, never a guess.** Every
/// non-[`TriageClass::Unknown`] verdict names the `src/models/*.cpp`
/// line that decides it and the frink file that would change.
/// `Unknown` is a legitimate answer and says what would settle it. The
/// precedent this rule exists for: four architectures in this very file
/// once refused while naming a blocker that was not the real one --
/// `glm4moe` was told it lacked an MLA hyper-parameter it must not have,
/// and `minimax-m2` was blamed on MTP weights no converter can emit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TriageClass {
    /// Frink already implements everything this architecture needs.
    /// What is missing is EVIDENCE: a fixture, or a parity run against
    /// llama.cpp on a real checkpoint.
    FixtureAway,
    /// One small, nameable piece is missing: an activation, a norm slot,
    /// a routing flag, an ordering. Nameable is the bar -- if the blocker
    /// cannot be written as a sentence naming the thing, it is not this
    /// class.
    OneMatchArm,
    /// A different attention or residual structure: a norm the decoder
    /// unconditionally applies and this model does not have, a scaled
    /// residual, ALiBi, MLA, block-sparse, recurrent, hybrid.
    NewCode,
    /// Not decidable from reading the two trees. The blocker says what
    /// would settle it.
    Unknown,
}

impl TriageClass {
    /// Short slug used in the refusal message.
    pub fn label(self) -> &'static str {
        match self {
            TriageClass::FixtureAway => "FIXTURE-AWAY",
            TriageClass::OneMatchArm => "ONE MATCH ARM",
            TriageClass::NewCode => "NEW CODE",
            TriageClass::Unknown => "UNKNOWN",
        }
    }

    /// One sentence saying what the class means, so the message stands
    /// alone without this doc comment.
    pub fn headline(self) -> &'static str {
        match self {
            TriageClass::FixtureAway => {
                "frink already implements everything this architecture needs; what is \
                 missing is EVIDENCE, not capability"
            }
            TriageClass::OneMatchArm => {
                "one small, named piece is missing -- an activation, a norm slot, a \
                 routing flag or an ordering"
            }
            TriageClass::NewCode => {
                "a different attention or residual structure than the generic decoder \
                 computes; this is not a fixture away"
            }
            TriageClass::Unknown => {
                "reading both trees did not settle this one; the note below says what \
                 would"
            }
        }
    }
}

/// One architecture's triage verdict, carried on its own catalog row.
///
/// Deliberately NOT a second table keyed by architecture name. This repo
/// has fixed three separate bugs caused by two structures disagreeing
/// about the same architecture, so the verdict lives on the
/// [`ArchProfile`] the loader already resolves, and
/// `every_unaudited_generic_architecture_is_triaged_or_listed_as_pending`
/// pins that no generic row can exist without one or the other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnauditedTriage {
    pub class: TriageClass,
    /// What is missing, with the llama.cpp `src/models/*.cpp` line that
    /// decides it and the frink file that would change.
    pub blocker: &'static str,
}

/// Unaudited generic-path architectures nobody has read against
/// llama.cpp's graph yet.
///
/// This is a TO-DO, not cover. A name here means the refusal honestly
/// says "not triaged" rather than inventing a class; a name leaves this
/// list only by gaining an [`UnauditedTriage`] on its catalog row, and
/// the two tests below make it impossible for a name to be on both or on
/// neither.
pub const TRIAGE_PENDING: &[&str] = &[
    // Norm-RoPE group.
    // NEOX-RoPE group.
];

/// This architecture's triage verdict, or `None` when it has not been
/// triaged (see [`TRIAGE_PENDING`]) or does not need one.
pub fn unaudited_triage(arch: &str) -> Option<UnauditedTriage> {
    resolve_profile(arch).and_then(|p| p.triage)
}

/// The triage half of the `UnauditedArchitecture` refusal, rendered for
/// the user.
///
/// Appended to the generic "nobody has verified this" sentence so the
/// message says which of the three classes the architecture is in and
/// what specifically is missing, rather than the same paragraph for all
/// 47.
pub fn unaudited_refusal_detail(arch: &str) -> String {
    match unaudited_triage(arch) {
        Some(t) => format!(
            "TRIAGE ({}): {}. {}.",
            t.class.label(),
            t.class.headline(),
            t.blocker
        ),
        None => format!(
            "TRIAGE: not done for `{arch}` yet -- nobody has read llama.cpp's \
             src/models/*.cpp for it against the generic decoder, so this refusal names \
             no blocker and you should not read it as one. The unaudited architectures \
             are tracked in issue #538."
        ),
    }
}

/// Triaged rows of the generic **Norm**-RoPE group, with the llama.cpp
/// line that decides each verdict. Consumed by
/// [`architecture_catalog`]; a name here must not also appear in the
/// untriaged list above it or in [`TRIAGE_PENDING`], which
/// `catalog_has_unique_names` and
/// `every_unaudited_generic_architecture_is_triaged_or_listed_as_pending`
/// between them enforce.
pub(super) const NORM_ROPE_TRIAGED: &[(&str, TriageClass, &str)] = &[
    // --- Landed upstream AFTER the 2026-08-04 pin, read on 2026-09-19
    // when the pin moved to `5b59b83` (792 commits, 15 new graphs).
    // None of the four below has a fixture yet; each says what it
    // needs, measured against the graph, not guessed from the name.
    // `granite_swa` (Granite 4.1) was HERE for one PR, NEW CODE on two
    // small per-layer tables, and is audited now: the
    // `expert_used_count` ARRAY is read scalar-or-array by the loader
    // (a fix that came out of the same pin move), and
    // `attention.rope_pattern` is `RopeLayers::FileMask` -- the first
    // upstream graph that lets the FILE say which layers rotate, one
    // line of 155 (`rope_layers::ROPE_PATTERN_READERS`). Everything
    // else it needed was served and each table gained one name: the
    // four Granite multipliers, the window ARRAY, the REQUIRED
    // per-layer sinks, the optional projection biases and the
    // `attention.scale` override. `tests/granite_swa_graphs.rs`.
    (
        "graniteswitch",
        TriageClass::NewCode,
        "a per-token ADAPTER selection. `src/models/granite-switch.cpp` threads an `adapter_ids` \
         tensor through the layer body so each token's FFN reads a different expert \
         adapter, which is a second indexing dimension the MoE layer here does not have \
         (frink routes tokens to experts; this routes them to adapters OF an expert). \
         Its other half is small and named: `:9-12` read `rope.scaling.finetuned` and fill \
         `rope_pattern` with it, which is `rope_finetuned::unrotated` plus the per-layer \
         array `granite_swa` needs",
    ),
    // `muse-glimmer` was HERE for one PR, NEW CODE on two norm facts,
    // and is audited now: the WEIGHTLESS embedding norm is
    // `TensorFacts::weightless_embedding_norm` with `NormOp::
    // RmsNoParams` at the site `bloom`'s weighted one already had, and
    // the post-norm epsilon literal is `NormFacts::post_norm_eps_literal`
    // read through `ModelConfig::post_norm_eps()` at the three host
    // post-norm sites, with the fused Metal launches and the CUDA
    // prefill refusing a model whose two epsilons differ. The rest was
    // served and each table gained one name: the per-element sigmoid
    // gate, `RopeLayers::SlidingOnly`, the `logit_scale` multiply with
    // the final tanh softcap, and the window pattern read scalar-then-
    // array. `tests/muse_glimmer_graphs.rs`.
    // `ernie4_5-moe` was HERE, ONE MATCH ARM on
    // `{arch}.interleave_moe_layer_step`. Building its fixture found the
    // arm is not implementable against a reference: llama.cpp's tensor
    // loader (ernie4-5.cpp:49) and its graph (ernie4-5-moe.cpp:64)
    // disagree about which layers are MoE, and only the graph has the
    // step, so a checkpoint whose interleave interleaves cannot be
    // loaded by llama.cpp at all. The arm landed as a REFUSAL
    // (`crate::moe_interleave`) and the step every real checkpoint
    // carries is audited (`tests/one_match_arm_graphs.rs`), so the row
    // is in AUDITED_GENERIC_GQA and carries no verdict.
    //
    // `granite`, `granitemoe` and the `granite-moe` alias were HERE,
    // NEW CODE on the four scalar multipliers. All three are audited
    // now: `crate::scalar_multipliers` implements the multipliers ONCE,
    // parameterised by architecture, and `tests/granite_family_graphs.rs`
    // is the libllama-golden evidence. The `rope_finetuned` half of that
    // verdict landed as a REFUSAL rather than an implementation
    // (`crate::rope_finetuned`), because llama.cpp runs such a file with
    // no rotation at all and frink cannot express that.
    //
    // `chatglm` was HERE, ONE MATCH ARM on the fused `attn_qkv.bias`.
    // The arm landed (`crate::qkv_fused`, which now resolves the
    // projections and their biases from ONE decision about which
    // spelling the file uses) and is evidenced against libllama in
    // `tests/one_match_arm_graphs.rs`, so the row is in
    // AUDITED_GENERIC_GQA and carries no verdict.
    //
    // Its verdict said implementing the arm "closes chatglm and qwen
    // together". It did not, and that is the finding: `qwen` needs the
    // same bias AND a second, unrelated arm the verdict did not name --
    // `qwen.cpp:33-35` sizes every FFN matrix `n_ff/2`, because
    // Qwen-1's `intermediate_size` counts gate and up together. `qwen`
    // stays refused, with that added to its reason.
    // `deci` was HERE, NEW CODE on PER-LAYER SHAPES, and is audited
    // now with `openelm` on one seam (`crate::layer_shapes`,
    // `tests/per_layer_shape_graphs.rs`). Its three layer kinds are
    // `AttnShape::{Gqa, Linear, Absent}` plus `ffn_dim == 0`; the one
    // combination llama.cpp's graph handles by discarding a computed
    // branch (`deci.cpp:147-149` before `:150-153`) is refused by name
    // from a fixture that has it, with the drop MEASURED rather than
    // read.
    // `olmo` was HERE, NEW CODE on the non-parametric LayerNorm, and is
    // audited now: `crate::norm::NormOp::LayerNormNoParams` implements
    // the function and `tests/olmo_graphs.rs` carries the fixture. Its
    // verdict called the clamp "an optional key nothing here applies";
    // that half stayed a REFUSAL rather than an implementation, because
    // `llama-graph.cpp:1611-1652` really does clamp Q, K and V and
    // `conversion/olmo.py:23-25` really does write the key. See
    // `crate::clamp_kqv`.
    // `arctic` was HERE, NEW CODE on a PARALLEL dense + MoE layer whose
    // MoE branch reads the pre-attention residual, and is audited now
    // on two seams (`tests/parallel_dense_ffn_graphs.rs`): the dense FFN
    // summed with the experts is `crate::parallel_dense_ffn` -- the
    // shared-expert slot under the dense names plus the row's scale on
    // the sum, whose second row is Grok-2, refused by name until then --
    // and the branch operand `ffn_norm_exps(inpSA)` is
    // `RouterInput::NormedLayerInput`, one graph of 155. The verdict had
    // said `router_input` "does not reach it" because the operand feeds
    // a whole expert bank; it reaches it as a third variant carrying
    // that fact (`experts_read_router_operand`).
    // `mistral3` was HERE, NEW CODE on the PER-POSITION ATTENTION
    // TEMPERATURE, and is audited now: `crate::attn_temperature` is the
    // seam and `tests/attn_temperature_graphs.rs` carries five
    // fixtures. Its verdict's "leading-dense + MoE + shared expert" was
    // wrong on two counts (see the AUDITED entry), and its
    // `yarn_log_multiplier` half found that YaRN's magnitude term was
    // missing for every architecture (`crate::yarn_magnitude`). The
    // reach was measured before a line was written: `llama4` seeds the
    // same three constants from literals and gates the multiply on
    // its no-RoPE layers (`llama4.cpp:15-17,175-176`), and `deepseek2`
    // / `mistral4` read the same key with `attention.temperature_length`
    // as the floor (`deepseek2.cpp:46-49`) -- the MLA loader REFUSES
    // that by name now, where it used to drop it, because that engine
    // has no golden to check an implementation against.
    // `nanbeige` was HERE, NEW CODE on running the same physical layers
    // more than once, and is audited now: `crate::layer_loops` is the
    // seam and `tests/layer_loop_graphs.rs` carries three fixtures.
    // The verdict's last sentence was the design: "the copy has no
    // home" -- it has one now, and it is a mapping, not a copy. See
    // `AUDITED_GENERIC_GQA`.
    // `arcee` was HERE, NEW CODE on `UNGATED_RELU_SQR`, and is audited
    // now: the FFN is `FfnActivation::ReluSqr` and
    // `tests/ungated_ffn_graphs.rs` carries the fixture.
    // `plm` was HERE, NEW CODE on `UNGATED_RELU_SQR`'s second half,
    // DeepSeek-2 MLA attention on a dense model, and it is on the MLA
    // engine now (`DecoderFamily::Mla`, below): the engine gained the
    // direct-Q form (`crate::mla_q_proj`), the per-architecture table
    // (`crate::mla_arch`) and its FIRST libllama-golden fixture
    // (tests/plm_graphs.rs) with it. That row is not in
    // AUDITED_GENERIC_GQA because it never ran on the generic path.
    //
    // --- Landed upstream AFTER the 2026-09-19 pin, read on 2026-10-28
    // when the pin moved from `5b59b83` to `604cc430` (913 commits, 14
    // new graph files, 13 new names). See
    // that pin's audit, docs/plans/parity-audit-2026-10-28.md at a1579e53.
    (
        "muse-spark",
        TriageClass::NewCode,
        "a NORM-PRESERVING residual and a latent MoE. `src/models/muse-spark.cpp:53-59` \
         create per-channel `attn_resid_alpha` / `attn_resid_beta` (and the FFN pair) that \
         scale the stream and the branch separately at every residual add, which no decoder \
         body here has; `:66-74` run the routed experts in a `moe_latent_size` width between \
         `ffn_latent_down` / `ffn_latent_up` (`crate::moe_latent` serves that much for \
         `maion-coder`), with a weighted RMS norm on the latent input (`ffn_pre_exp_norm`) and \
         the NEW `post_exp_norm` argument of `build_moe_ffn` (`llama-graph.cpp:2556-2560`, \
         one caller of 169) on each expert's output before its router weight. The rest is \
         served: a weightless embedding RMS (`:87`), the per-element sigmoid attention \
         gate, RoPE on the sliding layers only, `logit_scale` with a final softcap, and the \
         post-norm epsilon, which is now a KEY (`post_norm_epsilon`, `:5`) rather than \
         `muse-glimmer`'s literal",
    ),
    // --- Landed upstream AFTER the 2026-10-28 pin, read on 2026-12-02
    // when the pin moved from `604cc430` to `ee467158` (985 commits, 23
    // new graph files, 20 new names). See
    // docs/plans/parity-audit-2026-12-02.md section 1. Line numbers are
    // at `ee467158`.
    (
        "ergo",
        TriageClass::NewCode,
        "a SCALED residual, ungated ReLU-squared experts and a per-expert post norm. \
         `src/models/ergo.cpp:133,180` multiply the residual by learned per-channel \
         `attn_resid_scale` / `ffn_resid_scale` (`:45,55`), which no decoder body here has; \
         the dense lead layers, the routed experts and the shared expert are all ReLU-squared \
         with no gate (`:140-145,155,164-169`); `:68,161` pass a `{n_embd, n_expert}` \
         `ffn_post_exp_norm` into `build_moe_ffn`, a norm on each expert's output before its \
         router weight (`muse-spark`'s `post_exp_norm`). The rest is table rows: a window \
         period of 4 with NoPE full layers (`:20-25`), QK norm, sandwich norms, sigmoid \
         routing with `exp_probs_b`",
    ),
    (
        "limite",
        TriageClass::NewCode,
        "a cross-layer residual and three attention ops the decoder does not have. \
         `src/models/limite.cpp:18-29,117-154` mix the history of earlier layer inputs \
         through a GELU MLP (MUDD dense connections, `ggml_dsv4_hc_pre` for four taps); \
         `:41,104-106,166-172` add a sigmoid-gated VALUE embedding into V; `:190-204` \
         subtract each head output's projection on its own normalised V (exclusive \
         self-attention); `:255-261` cap the logits as `scale * sigmoid((x + shift) / temp)`. \
         Every norm is weightless RMS (`:108,159,174-175,229,248`) and the residual carries \
         scalar learned scales (`:62-63,224,240`)",
    ),
];

/// Shared by the three frink-only alias rows `mistral`, `mixtral` and
/// `yi`: the reason none of them is an architecture at all.
///
/// These were UNKNOWN, and the open question was "what would settle
/// it?" -- a real GGUF whose `general.architecture` is literally one of
/// the three. **The investigation that settled it (2026-09-10) did not
/// find one, and found the reason no such file exists.** Three
/// measurements, not readings:
///
///   1. `grep '"mistral' src/llama-arch.cpp` returns `mistral3` and
///      `mistral4` and nothing else; `mixtral` and `yi` return nothing.
///      Neither is in gguf-py's `MODEL_ARCH_NAMES` either.
///   2. A GGUF written with `general.architecture = "mistral"` (and
///      `mixtral`, and `yi`) is REFUSED by libllama with
///      `llama_model_load: error loading model: unknown model
///      architecture: 'mistral'`. So no golden reference for these rows
///      can ever exist, at the evidence standard every audited row in
///      this file meets.
///   3. The two real checkpoints in `models/` --
///      `Mistral-7B-Instruct-v0.2-Q4_K_M.gguf` and
///      `Yi-1.5-6B-Chat-Q4_K_M.gguf` -- both declare
///      `general.architecture = llama`, which is audited and runs.
///
/// So the rows are refused as strings rather than triaged as
/// architectures, and the refusal says the actionable thing: your file
/// is spelled `llama`. Leaving them on the generic path would have kept
/// a live hazard: the catalog gave all three NEOX RoPE while `llama`,
/// the graph they really are, is in `llama_model_rope_type`'s NORM
/// group (llama-model.cpp, the `case LLM_ARCH_LLAMA:` arm), so a file
/// spelling `mistral` would have been rotated on the wrong pairs of
/// every Q/K head -- the exact defect behind the Llama-3.1-8B
/// wrong-logits bug -- and `rope_layout_matches_llama_cpp` cannot see
/// it, because its lookup miss on a frink-only name is a `continue`.
///
/// `phi4` is the same shape and is deliberately NOT changed here: it is
/// still `GenericGqa` + UNKNOWN, because unlike these three it names a
/// concrete, checkable hypothesis (phi3's fused-QKV graph) that a real
/// file would confirm or refute. These three name none.
pub(super) const NO_UPSTREAM_ARCH: &str =
    "this is not a GGUF architecture. `mistral`, `mixtral` and `yi` appear in neither      LLM_ARCH_NAMES (src/llama-arch.cpp lists `mistral3` and `mistral4` and nothing else      under that prefix) nor gguf-py's MODEL_ARCH_NAMES, and libllama REFUSES a file      declaring one of them: `unknown model architecture: 'mistral'` -- measured, on a      synthetic llama-shaped file written under each of the three strings. Every real      Mistral, Mixtral and Yi checkpoint converts to `llama` instead, which frink audits      and runs: the two in this repo's own models/ directory      (Mistral-7B-Instruct-v0.2-Q4_K_M.gguf, Yi-1.5-6B-Chat-Q4_K_M.gguf) both declare      `general.architecture = llama`. IF YOUR FILE REALLY SPELLS THIS, it came from a      converter neither engine has read, so its RoPE variant, its norm placement and its      FFN shape are all undetermined and frink will not guess -- re-convert it with      llama.cpp's convert_hf_to_gguf.py and it will load as `llama`. These rows used to sit      on the generic path with NEOX RoPE, while `llama` is in llama_model_rope_type's NORM      group, so such a file would have been rotated on the wrong pairs of every Q/K head";

// `UNGATED_RELU_SQR` was here: the verdict `arcee` and `plm` shared,
// and after `arcee` closed (2026-09-11) the one that said why `plm` had
// not -- DeepSeek-2 MLA attention on a dense model, `plm.cpp:16-19,
// 32-36,84-166`, which frink had only inside the dedicated `MlaEngine`,
// arch-gated to `deepseek2` / `mistral4`, with no dense ReLU-squared FFN
// and no libllama-golden evidence of its own. `plm` closed on that
// engine on 2026-09-12 (`crate::mla_arch`, `crate::mla_q_proj`,
// tests/plm_graphs.rs), and the same fixture is the engine's first
// golden. The FFN half is `uses_relu_sqr` below.

/// Triaged rows of the generic **NEOX**-RoPE group. Same rules as
/// [`NORM_ROPE_TRIAGED`].
pub(super) const NEOX_ROPE_TRIAGED: &[(&str, TriageClass, &str)] = &[
    // --- Landed upstream AFTER the 2026-09-19 pin (`5b59b83`), read on
    // 2026-10-28 against `604cc430` (see the NORM group). Each row is
    // a reading of the graph file AND of the generic builder it calls
    // (`maple`'s lesson); none has a fixture yet.
    // `lfm3` was ONE MATCH ARM here and closed on 2026-10-28
    // (`AUDITED_GENERIC_GQA`, tests/lfm3_graphs.rs).
    //
    // `kolibri1` was ONE MATCH ARM until the same day, then NEW CODE on
    // its router, which ranks `logits + exp_probs_b` BEFORE the sigmoid
    // (`kolibri1.cpp:138`). It closed on 2026-10-29 on
    // `frink_moe::SelectionRule` (`crate::models::kolibri1`).
    //
    // `flint` was NEW CODE here on five table rows over served seams
    // (the RoPE mask, the window array, REQUIRED sinks, leading dense
    // layers, a shared expert) and closed on 2026-12-04
    // (`crate::models::flint`, tests/flint_graphs.rs).
    //
    // `beam` was NEW CODE here on a scaled residual, a power-form
    // attention temperature and a per-head attention-gate bias, and
    // closed on 2026-12-04 (`crate::models::beam`, tests/beam_graphs.rs).
    //
    // `maion-coder` was NEW CODE here on a latent MoE and closed on
    // 2026-12-04 (`crate::models::maion_coder`, `crate::moe_latent`,
    // tests/maion_coder_graphs.rs).
    (
        "k2-horizon",
        TriageClass::NewCode,
        "a GROUPED RMS norm on every layer and value experts (K2 Horizon dense and MoVA). \
         `src/models/k2-horizon.cpp:7-10,241` norm the layer input in \
         `attention.layernorm_groups` groups, which `crate::norm` has no variant for; \
         `:283-291` gate the attention output by a BASE-2 softplus (`softplus(x ln 2) / \
         ln 2`), a third `GateAct`; and `:26-34,137-190` route each token's V projection to \
         `value_expert_used_count` of `value_expert_count` experts (MoVA), an attention \
         block frink does not have.",
    ),
    // --- Landed upstream AFTER the 2026-08-04 pin (see the NORM group).
    // `maple` was HERE for one PR, ONE MATCH ARM on the per-layer RoPE
    // gate, and is audited now: `src/models/maple.cpp:88` rotates only
    // the sliding layers, which is `RopeLayers::SlidingOnly` --
    // `cohere2`'s rule, one row of `crate::rope_layers`. The other
    // things its verdict listed were already served and each table
    // gained one name: the window ARRAY (`crate::swa_layers`), the
    // per-layer `expert_feed_forward_length` array
    // (`crate::layer_shapes`) and the SwiGLU clamp arrays
    // (`crate::act_layers`). `tests/no_rope_layer_graphs.rs`.
    // `spark2_5` was HERE for one PR, ONE MATCH ARM on the attention
    // gate, and is audited now: `src/models/spark2-5.cpp:41,97-105`
    // is `step35`'s corner of `crate::attn_gate` with the tensor
    // REQUIRED instead of optional, which is one row of
    // `AttnGateSpec`, and the rest of its graph (the window ARRAY
    // with `rope.freq_base_swa`, per-layer head counts, a gated GELU
    // FFN, NEOX RoPE) was already served. The libllama golden is
    // `tests/gated_attention_graphs.rs`; it is the first row closed
    // against the MOVED pin, and it took a fixture and an hour, which
    // is what a ONE MATCH ARM verdict is supposed to mean.
    // `hrm_text` (DFM Mimir 1B) was HERE for one PR, NEW CODE on its
    // two-stack cycle schedule, and is audited now. The schedule is a
    // second variant of `crate::layer_loops` -- two stacks of `lps`
    // blocks replayed over `h * (l + 1)` passes, each pass aliasing
    // one of the two -- and the TWO residual streams it recombines at
    // every stack boundary are `crate::hrm`, one type the four host
    // bodies call rather than four copies of "hold two vectors". Its
    // other facts were served or one table row each: weightless RMS
    // norms (`NormOp::RmsNoParams`), a per-element sigmoid gate,
    // an `embedding_scale`, and NO `output_norm` tensor at all
    // (`crate::models::hrm_text`, because the last stack's own norm
    // is the final one). `tests/hrm_text_graphs.rs`.
    (
        "qwen4exp",
        TriageClass::NewCode,
        "the largest graph upstream has (`src/models/qwen4exp.cpp`, 1297 lines). A gated delta-net (`:1`, \
         `build_layer_attn_linear`, the fourth caller of the helper `crate::gdn` serves \
         for the other three) over a hybrid memory INDEX (`llama-memory-hybrid-idx.h`, a \
         new memory class), with an attention gate, MoE, and an IMROPE rotation. The \
         delta-net half is the seam frink has; the memory index is not, and it decides \
         which state a layer reads",
    ),
    // `mellum` was HERE, NEW CODE on two things. The first -- its
    // sliding layers roped with the model's YaRN switched OFF
    // (`mellum.cpp:128-142`), the Olmo-3 rule -- is a REFUSAL BY NAME
    // in `crate::swa_geometry` for a file declaring both a window and
    // a RoPE scaling, which every real Mellum2 export does. The second
    // -- the per-layer sliding-window ARRAY that `:12-17` honour and
    // `conversion/mellum.py:28` always writes -- is `crate::swa_layers`
    // now, and `mellum` is the ONE generic-path architecture whose
    // graph honours the array, so it is the row that evidences that
    // branch against libllama (`tests/window_array_graphs.rs`). A
    // Mellum without a scaling runs; a Mellum2 stops on the first
    // thing, by name.
    // `talkie` was HERE, NEW CODE on four things, and is audited now:
    // the weightless norms are `NormOp::RmsNoParams`, the per-head
    // scalar Q gain and weightless K norm are `QkNormStyle::
    // PerHeadScalar`, the embedding skip stream is `crate::skip_stream`,
    // and the two projection gains its converter writes are the two
    // `crate::weight_scales` serves. `tests/skip_stream_graphs.rs`
    // carries two fixtures. See `AUDITED_GENERIC_GQA`.
    // `mimo2` was HERE, NEW CODE on the split K/V head width, and is
    // audited now: `crate::kv_head_dims` is the seam,
    // `crate::attn_value_scale` its small second half, and
    // `tests/split_kv_head_dim_graphs.rs` carries three fixtures. Its
    // verdict had already said the NextN blocks, the window array, the
    // sinks and the per-layer shapes were no longer blockers; they were
    // not, and the fixture carries all four. See `AUDITED_GENERIC_GQA`.
    // `afmoe` was HERE, NEW CODE on the gated attention (`afmoe.cpp:73`)
    // and the `sqrt(n_embd)` embedding scale (`:120`). Both are
    // implemented -- `crate::attn_gate` and
    // `embeddings_scaled_by_sqrt_n_embd` -- and the row is audited on a
    // libllama-golden fixture (`tests/gated_attention_graphs.rs`). Its
    // sigmoid default for `expert_gating_func` (`:29-30`) had been in
    // `SIGMOID_GATING_ARCHITECTURES` since 2026-09-01; the fixture
    // declares no gating key so that default is what it measures.
    // `apertus` was HERE, NEW CODE on xIELU with four PER-LAYER
    // parameter arrays (`apertus.cpp:6-9,132-138`). The arrays are
    // `crate::act_layers` (read as `get_key_or_arr` reads them, an
    // array at `n_layer` length or a scalar broadcast), the activation
    // is `frink_moe::GluAct::Xielu` carrying that layer's four, and
    // `ModelConfig::layer_ffn_act(il)` is the one accessor every FFN
    // body asks -- the row is audited on a libllama-golden fixture
    // (`tests/per_layer_activation_graphs.rs`). The verdict's third
    // sentence was wrong: `:50,52` CREATE `attn_q_norm.bias` /
    // `attn_k_norm.bias` and `:93,96` pass `NULL` as the bias, so they
    // are never read; measured (libllama's logits byte-identical with
    // and without them) and recorded in `crate::unread_tensors`.
    (
        "grovemoe",
        TriageClass::NewCode,
        "a SECOND bank of experts, not just a scale. src/models/grovemoe.cpp:57-59 creates \
         `ffn_gate_chexps` / `ffn_down_chexps` / `ffn_up_chexps` -- `n_expert / \
         n_group_experts` \"chunk\" experts with their own width n_ff_chexp -- and the graph \
         runs build_moe_ffn TWICE (:137 over the ordinary experts, :153 over the chunk \
         experts) before :167 adds `scale(moe_out, expert_group_scale)` to the residual. The \
         inventory recorded only the post-sum group scale and called this small; the second \
         expert bank with its own routing is the larger half and frink's MoE layer holds \
         one bank. Both n_group_experts and expert_group_scale are REQUIRED keys (:6-7). \
         QK-norm is before RoPE (:100-109), which is the one thing that would otherwise have \
         been a blocker. READ ON 2026-09-12 AGAINST THE REFERENCE MODEL, and not closed \
         for a reason the count cannot show: llama.cpp's graph disagrees with \
         `modeling_grove_moe.py` in two places. (1) grovemoe.cpp:148-149 sets `cur = \
         moe_out` and :152 feeds THAT -- the routed experts' OUTPUT -- into the chunk \
         experts, where the reference (`GroveMoeSparseMoeBlock.forward`:369) feeds them \
         the same `hidden_states` the routed experts read; upstream PR #15510's own debug \
         dump shows `MUL_MAT_ID(ffn_gate_chexps, ffn_moe_out)`. (2) llama-graph.cpp: \
         2035-2039 divides the selected expert ids by `n_group_experts` and then gathers \
         the weights from the softmax probs AT THE CHUNK INDEX, where the reference (:324, \
         :370) gathers them at the ORIGINAL expert index; the two agree only when the \
         selected expert's index equals its chunk's. Both are shipped upstream (master \
         2026-09) and neither was discussed in the PR. So there is no single graph to \
         match: reproducing llama.cpp reproduces a divergence from the model, and matching \
         the model has no libllama golden. Refused by name until upstream settles it; the \
         reach of the mechanism (a precomputed `probs`) is `crate::router_input`'s census",
    ),
    // `hunyuan-dense` was HERE, ONE MATCH ARM on the NTK-alpha RoPE
    // base rescale. The arm landed (`crate::rope_ntk_alpha`), the
    // post-RoPE QK-norm half was already implemented, and both are
    // evidenced against libllama in `tests/one_match_arm_graphs.rs`, so
    // the row is audited and carries no verdict. Its verdict cited
    // `conversion/hunyuan.py:356` as the line that writes
    // `{arch}.rope.scaling.alpha` for this architecture; that line is in
    // HunyuanVLTextModel, whose model_arch is HUNYUAN_VL. The
    // HUNYUAN_DENSE converter (:254-281) does the same arithmetic in
    // Python and writes the already-scaled base instead.
    // `laguna` was HERE, NEW CODE on the gated attention (`laguna.cpp:124`,
    // softplus, per head or per element) and a second rotary width
    // (`:50`). The gate is `crate::attn_gate` and the row is audited on
    // two libllama-golden fixtures, one per width
    // (`tests/gated_attention_graphs.rs`). The second rotary width is a
    // REFUSAL by name in `loader.rs` for one day -- a file whose
    // `rope.dimension_count_swa` differs from `rope.dimension_count` --
    // and is served now (`ModelConfig::rope_dim_swa`, with `step35`);
    // a window with a RoPE scaling (`:48,184-192`, the Olmo-3 rule,
    // `swa_layers_unscaled_rope`) stays refused, from a fixture that
    // has it. Real Laguna-M.1 has neither; real Laguna-XS.2 has both
    // and stops at the scaling.
    // `step35` was HERE, NEW CODE on its per-layer SwiGLU clamp arrays
    // (`step35.cpp:28-29`, applied by llama.cpp's generic
    // `build_moe_ffn` / `build_ffn` at `llama-graph.cpp:2146-2164` /
    // `:1751-1768`) and its half-width rotary on the full layers
    // (`:9`). The clamp is the second body on the per-layer activation
    // seam `apertus` opened -- `crate::act_layers::SwigluClamps`, read
    // by SITE, `frink_moe::GluAct::SwigluClamped` -- and the width is
    // `ModelConfig::rope_dim_swa` (`crate::swa_geometry`, the same
    // two-valued `n_rot(il)` that lifted Laguna-XS.2's refusal). Three
    // libllama-golden fixtures (`tests/clamped_swiglu_graphs.rs`):
    // clamped, unclamped, and with a NextN block. Everything else the
    // verdict had crossed off is carried by them rather than assumed.
    // `mistral`, `mixtral` and `yi` were HERE, UNKNOWN on
    // NO_UPSTREAM_ARCH. The question that verdict asked -- "is there a
    // real GGUF spelling one of these?" -- was answered NO, with a
    // measurement: libllama refuses all three strings outright. They
    // are refused as strings now, not triaged as architectures. See
    // NO_UPSTREAM_ARCH.
    // `grok` and `dbrx` were HERE, both NEW CODE, and both closed on
    // seams that had landed the day before. `grok`'s verdict named
    // five hardcoded defaults (`grok.cpp:5-12` -- there are seven at
    // this checkout), a `kq_scale = 1.0f` attention with the real
    // scale folded into a tanh softcap, and `blk.N.attn_output_norm`
    // as an unread tensor name: the defaults are a
    // `scalar_multipliers::MultiplierDefaults` variant like MiniCPM's,
    // the attention is `attention_scale` plus the existing softcap, and
    // the tensor name is a `crate::norm_sites` row. Its Grok-2 shape --
    // a dense GELU FFN summed with the MoE at sqrt(2)/2 (`:171-184`)
    // -- is refused BY NAME in `loader.rs`, so the row is admitted for
    // Grok-1. `dbrx`'s verdict named the weighted LayerNorm, the
    // REQUIRED `attention.clamp_kqv`, and `attn_output_norm` as its
    // pre-FFN norm: `crate::norm::NormOp::LayerNorm`, `crate::clamp_kqv`
    // (which closed `olmo`'s clip_qkv sub-refusal with it) and the
    // same `norm_sites` table. See `AUDITED_GENERIC_GQA`.
    // `smallthinker` was HERE, NEW CODE on the ROUTER OPERAND, and is
    // audited now (`crate::router_input`, `tests/router_input_graphs.rs`).
    // Its verdict named three things and all three landed: the router
    // reading `inpL` (`RouterInput::RawLayerInput`), the gated
    // `LLM_FFN_RELU` experts (`FfnActivation::Reglu`, which the verdict
    // called "one match arm" and which needed a variant because
    // `ffn_is_ungated` and `layer_ffn_acts` must agree about whether
    // the gate is real), and the `n_swa = 4096` pin
    // (`swa_window_override`). The reach was measured before a line
    // was written and came back with ONE: `grovemoe` also passes a
    // precomputed `probs` but routes on the normed FFN input, and the
    // two graphs whose operand really differs (`gemma4`, `nemotron-h`)
    // are on other engines. See `AUDITED_GENERIC_GQA`.
    // `bitnet` was HERE, NEW CODE on the two norms INSIDE the blocks
    // (`bitnet.cpp:24,36`), and is audited now: `crate::sub_norms` is
    // the seam and `tests/sub_norm_graphs.rs` carries the fixture. Its
    // verdict's third sentence, the per-projection `.scale` tensors, is
    // a refusal by name now (`crate::weight_scales`) rather than an
    // unread-tensor error, and its fourth (no `output` tensor) was
    // already served by the tied lm_head. See `AUDITED_GENERIC_GQA`.
    // `openelm` was HERE, NEW CODE on PER-LAYER SHAPES, and is audited
    // now with `deci` (`crate::layer_shapes`,
    // `tests/per_layer_shape_graphs.rs`). The misleading missing-hparam
    // message its verdict named is gone with it:
    // `layer_shapes::read_u64_per_layer` reads the arrays
    // `conversion/openelm.py:57-59` writes.
    // --- Landed upstream AFTER the 2026-10-28 pin, read on 2026-12-02
    // against `ee467158` (see the NORM group); line numbers at that pin.
    (
        "minicpm5_moe",
        TriageClass::OneMatchArm,
        "no new op, only table rows (MiniCPM5 MoE). `src/models/minicpm5-moe.cpp:50,119,\
         133-140` gate the attention output per ELEMENT by `sigmoid(attn_gate(x))` before \
         `wo`, from a separate `attn_gate` tensor on the layer input (`crate::attn_gate`'s \
         per-element width, one row); `:8-18` read leading dense layers, a shared expert, \
         `expert_weights_scale` / `_norm` and the gating function with SIGMOID as the seed, \
         and `:58` makes `exp_probs_b` REQUIRED (the DeepSeek-V3 selection bias). \
         `expert_feed_forward_length` may be a per-layer ARRAY (`:10`, `get_key_or_arr`), \
         which stays refused until a file needs it. Its `minicpm5` pre-tokenizer is served",
    ),
    (
        "domynedge",
        TriageClass::NewCode,
        "PER-LAYER head geometry. `src/models/domyn-edge.cpp:42,87-89` read `n_head(il)` and \
         `n_embd_head_k(il)` per layer, and `:7-11` a REQUIRED separate rotary width for the \
         sliding layers (`n_rot_swa`), neither of which the decoder's one head shape has. \
         RoPE runs on the sliding layers only with the GLOBAL base (`:16,65-73`); the Q norm \
         has no weight while the K norm has one (`:101,105`); sandwich norms (`:121,145`). \
         Its `domyn-edge` pre-tokenizer is QWEN2's arm and is served",
    ),
    (
        "ricursive",
        TriageClass::NewCode,
        "a VALUE residual. `src/models/ricursive.cpp:87,148-155` feed V from \
         `lerp(x0, attn_norm(x), sigmoid(lambda))` where `x0` is the scaled token embeddings \
         (`:121`), the same tensor mixed into every layer's value, which no attention block \
         here has. The rest is table rows: RoPE on \
         the sliding layers only with its own base (`:39-52`), QK norm, an optional \
         per-element sigmoid gate (`:176-182`), sandwich norms, and a per-layer SwiGLU \
         clamp array that clamps the gate before the SiLU (`:7-12,204-206`)",
    ),
    (
        "clover_moe",
        TriageClass::NewCode,
        "`qwen35moe`'s gated-delta-net hybrid (`src/models/clover-moe.cpp`, a line-for-line \
         relative of `qwen35moe.cpp`) with three differences: the expert width is PER LAYER \
         (`:9,70`), the recurrent layers come from `recurrent_layers` or \
         `full_attention_interval` (`:22-47`), and there is no M-RoPE and no MTP. The \
         per-layer expert width is what frink's MoE, one `expert_feed_forward_length` for \
         every layer, does not have; the rest is the served Qwen3.5 seam",
    ),
];
