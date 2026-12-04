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
    (
        "graniteswitch",
        TriageClass::NewCode,
        "a per-token ADAPTER selection: `src/models/granite-switch.cpp` threads \
         `adapter_ids` through the layer so each token's FFN reads a different adapter \
         of an expert, an indexing dimension frink's MoE does not have",
    ),
    (
        "muse-spark",
        TriageClass::NewCode,
        "a NORM-PRESERVING residual (`src/models/muse-spark.cpp:53-59`, per-channel \
         `attn_resid_alpha` / `_beta` at every residual add) and a latent MoE with a \
         post-expert norm (`:66-74`, `llama-graph.cpp:2556-2560`), neither of which any \
         decoder body here has",
    ),
    (
        "ergo",
        TriageClass::NewCode,
        "a SCALED residual (`src/models/ergo.cpp:133,180`, learned per-channel \
         `attn_resid_scale` / `ffn_resid_scale`), ungated ReLU-squared experts \
         (`:140-169`) and a per-expert post norm (`:68,161`), none of which the decoder \
         has",
    ),
    (
        "limite",
        TriageClass::NewCode,
        "a cross-layer MUDD residual (`src/models/limite.cpp:18-29,117-154`), a \
         sigmoid-gated value embedding (`:41,104-106,166-172`), exclusive \
         self-attention (`:190-204`) and a sigmoid logit cap (`:255-261`), none of \
         which the decoder has",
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

/// Triaged rows of the generic **NEOX**-RoPE group. Same rules as
/// [`NORM_ROPE_TRIAGED`].
pub(super) const NEOX_ROPE_TRIAGED: &[(&str, TriageClass, &str)] = &[
    (
        "k2-horizon",
        TriageClass::NewCode,
        "a GROUPED RMS norm (`src/models/k2-horizon.cpp:7-10,241`), a base-2 softplus \
         attention gate (`:283-291`) and value experts that route each token's V \
         projection (`:26-34,137-190`), none of which the decoder has",
    ),
    (
        "qwen4exp",
        TriageClass::NewCode,
        "a gated delta-net over a hybrid memory INDEX (`src/models/qwen4exp.cpp`, \
         `llama-memory-hybrid-idx.h`): a memory class frink does not have, and it \
         decides which state each layer reads",
    ),
    (
        "grovemoe",
        TriageClass::NewCode,
        "a SECOND bank of experts (`src/models/grovemoe.cpp:57-59,137,153`), and \
         llama.cpp's graph for it diverges from the reference model in two places \
         (`:148-152`, `llama-graph.cpp:2035-2039`), so there is no single graph to \
         match; refused until upstream settles it",
    ),
    (
        "minicpm5_moe",
        TriageClass::OneMatchArm,
        "no new op, only table rows: a per-element sigmoid attention gate \
         (`src/models/minicpm5-moe.cpp:50,119,133-140`), leading dense layers, a shared \
         expert, SIGMOID routing (`:8-18`) and a REQUIRED `exp_probs_b` (`:58`)",
    ),
    (
        "domynedge",
        TriageClass::NewCode,
        "PER-LAYER head geometry: `src/models/domyn-edge.cpp:42,87-89` read \
         `n_head(il)` and `n_embd_head_k(il)` per layer and `:7-11` a REQUIRED \
         sliding-layer rotary width, which the decoder's one head shape does not have",
    ),
    (
        "ricursive",
        TriageClass::NewCode,
        "a VALUE residual: `src/models/ricursive.cpp:87,148-155` mix the scaled token \
         embeddings into every layer's V through `lerp(x0, attn_norm(x), \
         sigmoid(lambda))`, which no attention block here has",
    ),
    (
        "clover_moe",
        TriageClass::NewCode,
        "`qwen35moe`'s gated-delta-net hybrid (`src/models/clover-moe.cpp`, a relative \
         of `qwen35moe.cpp`) with a PER-LAYER expert width (`:9,70`), which frink's \
         MoE, one `expert_feed_forward_length` for every layer, does not have",
    ),
];
