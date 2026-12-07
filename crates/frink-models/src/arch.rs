//! The architecture registry's catalog (ADR 0003, `llama-arch.cpp`'s
//! counterpart): every GGUF `general.architecture` string frink knows,
//! its decoder family, memory kind, RoPE layout and path, and the
//! triage of the unaudited ones (#403 step 11).
//!
//! Mirrors the pinned llama.cpp `llm_arch` / `LLM_ARCH_NAMES` inventory
//! with frink-side classification. Unknown strings and
//! detected-but-unimplemented features fail closed (`LoadError`)
//! instead of silently defaulting into fluent-but-wrong logits.
//! Architecture names are registry keys only: hot-path kernels never
//! branch on them; load-time resolution produces an [`ArchProfile`]
//! whose fields the decoder reads as plain data.
//!
//! The catalog is a `static` built at compile time (`arch/catalog.rs`):
//! the [`ArchProfile`] each `crate::models` definition states, then the
//! triaged generic rows (`arch/triage.rs`), then the rows no definition
//! holds yet (`arch/catalog_rows.rs`).
//!
//! `crate::capability` re-exports every item here.

use crate::config::RopeLayout;

mod catalog;
mod catalog_rows;
mod triage;

pub use catalog::architecture_catalog;
pub use triage::{
    unaudited_refusal_detail, unaudited_triage, TriageClass, UnauditedTriage, TRIAGE_PENDING,
};

/// How far this architecture is in Frink's delivery scope (plan:
/// text-generation parity; encoder/multimodal/diffusion/audio deferred).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchScope {
    /// Autoregressive / encoder-decoder text generation -- in scope.
    TextGeneration,
    /// Encoder / embedding / pooling models -- deferred.
    DeferredEncoderEmbedding,
    /// Vision / multimodal projector paths -- deferred.
    DeferredMultimodal,
    /// Diffusion / masked-LM samplers -- deferred.
    DeferredDiffusion,
    /// Audio tokenizers / codecs -- deferred.
    DeferredAudio,
    /// Enum present in llama.cpp but not a real serve target here.
    EnumOnly,
}

/// Shared execution family (maps many GGUF strings onto one engine path).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecoderFamily {
    /// Standard GQA (+ optional MoE) with whole-vector optional QK-norm.
    StandardGqa,
    /// Qwen3-style: explicit head_dim + per-head Q/K RMSNorm before RoPE.
    Qwen3Family,
    /// Gemma-family: embedding scale, post-norms, softcap, SWA pattern, GeGLU.
    GemmaFamily,
    /// Phi-family: fused QKV and/or fused gate+up SwiGLU.
    PhiFamily,
    /// DeepSeek-2 / Mistral4 MLA (not generic GQA).
    Mla,
    /// Attn + SSM / delta-net hybrids.
    Hybrid,
    /// Pure recurrent (Mamba / RWKV) -- no KV cache.
    Recurrent,
    /// T5-style encoder-decoder.
    EncoderDecoder,
    /// Dedicated Frink stacks (GLM DSA, DeepSeek V4, Kimi).
    Dedicated,
    /// In-repo synthetic fixtures.
    TestFixture,
}

/// Memory / KV backend selected once at load (llama.cpp `create_memory`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryKind {
    KvGqa,
    KvIswa,
    KvMla,
    KvDsa,
    KvDsv4,
    Recurrent,
    Hybrid,
    None,
}

/// How `attn_q_norm` / `attn_k_norm` weights are applied (when present).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QkNormStyle {
    /// OLMoE: one RMSNorm over the full Q/K projection width.
    #[default]
    WholeVector,
    /// Qwen3 / Gemma3: RMSNorm per head with weight length `head_dim`.
    PerHead,
    /// Talkie (`talkie.cpp:26,82-91`): RMSNorm per head, then ONE
    /// learned scalar per head for Q (`attn_q_norm` is `{1, n_head}`),
    /// and the same per-head RMSNorm with NO weight for K (`:90`,
    /// `build_norm(Kcur, nullptr, ...)`); there is no `attn_k_norm`
    /// tensor. Decided by architecture (`TensorFacts::per_head_scalar_qk_gain`,
    /// stated in `crate::models::talkie`), not
    /// by the weight's length: a file whose `n_head == head_dim` would
    /// make the length ambiguous. Applied after RoPE, as the graph does.
    PerHeadScalar,
    /// PLaMo-2 (`plamo2.cpp:92-93,163,166`): RMSNorm per head with a
    /// DISTINCT weight per head -- `attn_q_norm` is `{head_dim, n_head}`
    /// and `attn_k_norm` `{head_dim, n_head_kv}`, and `build_norm` over
    /// the 3-d `{head_dim, n_head, n_tokens}` view norms each head and
    /// multiplies by that head's row. The weight is `n_heads * head_dim`
    /// long, the same length as [`QkNormStyle::WholeVector`]'s, which is
    /// why it is decided by architecture ([`uses_per_head_distinct_qk_norm`])
    /// and not by the length rule.
    PerHeadDistinct,
}

/// How the generic `Decoder` / `ModelConfig::from_gguf` path treats a
/// GGUF architecture string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchPath {
    /// Standard GQA (+ optional MoE) decoder; RoPE layout is known.
    GenericGqa { rope: RopeLayout },
    /// In-repo test fixtures (`ferroxtest*`) -- not a real model
    /// family.
    ///
    /// The `ferrox` spelling is DELIBERATE and is the one thing the
    /// 2026-09-19 rename to Frink did not touch: these are
    /// `general.architecture` VALUES written inside committed binary
    /// GGUF fixtures (`tests/fixtures/frink_real_*.gguf`), and a GGUF
    /// string is length-prefixed, so renaming them means regenerating
    /// the fixtures and the goldens that go with them. A wire value is
    /// not branding; it is data that has to match what the file says.
    TestFixture { rope: RopeLayout },
    /// Real architecture, but must not be loaded through the generic
    /// GQA decoder (wrong attention / residual math).
    DedicatedOnly { reason: &'static str },
    /// In the llama.cpp inventory but out of Frink scope for now.
    Deferred { reason: &'static str },
}

/// Load-time resolved profile for one GGUF `general.architecture` string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArchProfile {
    pub gguf_name: &'static str,
    pub scope: ArchScope,
    pub family: DecoderFamily,
    pub memory: MemoryKind,
    pub rope: RopeLayout,
    pub path: ArchPath,
    /// Default QK-norm style when norm tensors are present; loader may
    /// refine from tensor length.
    pub qk_norm: QkNormStyle,
    /// For an UNAUDITED [`ArchPath::GenericGqa`] row: how far it is from
    /// running, read against llama.cpp's own graph. `None` on audited
    /// rows (which run) and on rows still in [`TRIAGE_PENDING`].
    pub triage: Option<UnauditedTriage>,
}

/// The constructors are `const` so a row can be stated where its
/// architecture is: in each `crate::models` definition
/// (`ModelDef::profile`), or in the catalog's own rows for the names no
/// definition holds yet. [`architecture_catalog`] is built from both at
/// compile time.
impl ArchProfile {
    /// Every field stated.
    pub const fn new(
        gguf_name: &'static str,
        scope: ArchScope,
        family: DecoderFamily,
        memory: MemoryKind,
        rope: RopeLayout,
        path: ArchPath,
        qk_norm: QkNormStyle,
    ) -> Self {
        Self {
            gguf_name,
            scope,
            family,
            memory,
            rope,
            path,
            qk_norm,
            triage: None,
        }
    }

    /// Text generation on the generic GQA path with `rope` as both the
    /// layout and the path's: `StandardGqa`, plain KV, whole-vector QK
    /// norm.
    const fn generic(gguf_name: &'static str, rope: RopeLayout) -> Self {
        Self::new(
            gguf_name,
            ArchScope::TextGeneration,
            DecoderFamily::StandardGqa,
            MemoryKind::KvGqa,
            rope,
            ArchPath::GenericGqa { rope },
            QkNormStyle::WholeVector,
        )
    }

    /// [`Self::generic`] with NORM RoPE.
    pub const fn gqa_norm(gguf_name: &'static str) -> Self {
        Self::generic(gguf_name, RopeLayout::Norm)
    }

    /// [`Self::generic`] with NEOX RoPE.
    pub const fn gqa_neox(gguf_name: &'static str) -> Self {
        Self::generic(gguf_name, RopeLayout::Neox)
    }

    /// A text-generation row only a dedicated engine serves.
    pub const fn dedicated(gguf_name: &'static str, reason: &'static str) -> Self {
        Self::new(
            gguf_name,
            ArchScope::TextGeneration,
            DecoderFamily::Dedicated,
            MemoryKind::KvGqa,
            RopeLayout::Norm,
            ArchPath::DedicatedOnly { reason },
            QkNormStyle::WholeVector,
        )
    }

    /// A row out of scope for now.
    pub const fn deferred(gguf_name: &'static str, scope: ArchScope, reason: &'static str) -> Self {
        Self::new(
            gguf_name,
            scope,
            DecoderFamily::StandardGqa,
            MemoryKind::None,
            RopeLayout::Neox,
            ArchPath::Deferred { reason },
            QkNormStyle::WholeVector,
        )
    }

    /// The same row with another decoder family.
    pub const fn with_family(mut self, family: DecoderFamily) -> Self {
        self.family = family;
        self
    }

    /// The same row with another memory kind.
    pub const fn with_memory(mut self, memory: MemoryKind) -> Self {
        self.memory = memory;
        self
    }

    /// The same row with another QK-norm style.
    pub const fn with_qk_norm(mut self, qk_norm: QkNormStyle) -> Self {
        self.qk_norm = qk_norm;
        self
    }

    /// The same row under another name: a definition's alias
    /// (`ModelDef::names` past the first).
    pub(crate) const fn named(mut self, gguf_name: &'static str) -> Self {
        self.gguf_name = gguf_name;
        self
    }

    /// Attach a triage verdict to a catalog row. Crate-private on
    /// purpose: verdicts are data of the catalog, not something a caller
    /// supplies.
    pub(crate) const fn triaged(mut self, class: TriageClass, blocker: &'static str) -> Self {
        self.triage = Some(UnauditedTriage { class, blocker });
        self
    }
}

/// Resolve a GGUF `general.architecture` value to its profile.
pub fn resolve_profile(arch: &str) -> Option<&'static ArchProfile> {
    architecture_catalog().iter().find(|p| p.gguf_name == arch)
}

/// The architecture whose TABLES an alias should be read from.
///
/// One architecture in llama.cpp is another one's graph by
/// inheritance, and the tables in this crate are keyed by the
/// architecture STRING -- the bias presences, the norm slots, the
/// activation lists, a dozen more. Adding a row to each for an alias
/// is a dozen places that have to agree about one fact, which is this
/// repo's dominant bug shape; the unread-tensor gate catches the first
/// one you forget and nothing catches the rest.
///
/// So an alias is resolved ONCE, here, where the loader reads
/// `general.architecture`, and every table downstream sees the row it
/// aliases.
///
/// `llama-embed` is the only entry: `models.h:175-182` makes
/// `llama_model_llama_embed` inherit `llama_model_llama`'s hparam
/// loader, its tensor loader and its graph, with only the `embed`
/// template argument differing -- and that skips the output head
/// rather than changing the decoder body.
///
/// NOT a general aliasing mechanism. A name belongs here only when
/// llama.cpp itself computes the other one's graph for it, which is a
/// fact about `models.h` rather than a judgement about similarity.
pub fn canonical_architecture(arch: &str) -> &str {
    match arch {
        "llama-embed" => "llama",
        other => other,
    }
}

/// Resolve a GGUF `general.architecture` value. `None` means the string
/// is not in the registry -- callers must fail closed rather than guess.
pub fn resolve_architecture(arch: &str) -> Option<ArchPath> {
    resolve_profile(arch).map(|p| p.path)
}

#[cfg(test)]
mod tests;
