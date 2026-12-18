//! `limite`: `src/models/limite.cpp` at the pinned commit.
//!
//! A pre-norm GQA transformer over an iSWA cache with no stored norm at
//! all, NORM RoPE on the sliding layers only, and five pieces, each a
//! parameter of a seam every host body already takes rather than a body
//! of its own (ADR 0004):
//!
//! - **Dense cross-layer connections** (`:18-29,69-74,117-157`,
//!   [`crate::mudd`]): on a tapped layer, the attention input and the
//!   residual are each a per-token mix of earlier layers' inputs, the
//!   weights a small gelu MLP of the layer's own input. In
//!   `Decoder::attn_pre_norm`, the one attention pre-norm.
//! - **A value embedding** (`:41,59,104-106,166-172`,
//!   [`crate::value_embd`]): a second token table whose row, gated per KV
//!   head by `sigmoid(attn_ve_gate · attn_in)`, is added to V. In
//!   `Decoder::apply_qkv_bias_and_clamp`, where every body passes V.
//! - **Exclusive self-attention** (`:10,60,190-204`, [`crate::xsa`]):
//!   each head's output loses `alpha_h` times its projection on the
//!   token's own normalised V. In `Decoder::attn_branch_rows`.
//! - **A sigmoid logit cap** (`:11,255-261`, [`crate::logit_cap`]):
//!   `a * sigmoid((x + b) / c)` for `final_logit_sigmoid_capping =
//!   {a, b, c}`, applied when `a` and `c` are nonzero. In `Logits`.
//! - **A scalar stream scale** (`:62-63,224,240`,
//!   [`crate::residual_form::ScaleWidth::Scalar`]): `x * s + branch` at
//!   both adds, `s` a REQUIRED `{1}` tensor per site.
//!
//! The rest is rows:
//!
//! - **Norms** (`:108,130,159,229,248`): every norm is `ggml_rms_norm` with
//!   no weight (the embedding's too, before layer 0, so `hist[0]` is the
//!   normed embedding), and so is the per-head norm of Q and K BEFORE
//!   RoPE (`:174-175`, [`crate::weightless_qk_norm::WeightlessQkNorm::
//!   BeforeRope`]).
//! - **The window** (`:13-16`): standard, the width REQUIRED,
//!   `load_swa_pattern(ml, 4)` (an array, else a scalar period, else
//!   period 4 with the last of each four full), and RoPE on the sliding
//!   layers only (`rope_pattern = is_swa_impl`, [`rope_layers`]). Every
//!   layer's RoPE base and scale are the model's (`:78-86`), so
//!   `rope.freq_base_swa` is dead.
//! - **Attention** (`:9,96,185-187`): `kq_scale` is
//!   `attention.scale`, REQUIRED and passed raw (zero is not a sentinel,
//!   so it is refused here); key and value widths equal (a
//!   `GGML_ASSERT`). The per-head sigmoid gate is optional
//!   ([`crate::attn_gate::LIMITE`]).
//! - **Tensors** (`:40-67`): `output.weight` optional, the embedding
//!   standing in for it; the QKV through `create_tensor_qkv`; the SwiGLU
//!   FFN unbiased.
//!
//! The model stays on the host: the scalar stream scale, the taps, the
//! sigmoid cap and the weightless pre-RoPE QK norm each fence every
//! fused stack by name (`Decoder::fused_can_serve_scaled_layers`), and the
//! fused view refuses a layer with a value-embedding gate, an alpha or
//! MUDD weights.
//!
//! Evidence: `tests/limite_graphs.rs`, against libllama.
//!
//! # Evidence notes: `limite`
//!
//! tests/limite_graphs.rs: five layers whose taps repeat and skip, with
//! four taps (the `ggml_dsv4_hc_pre` mix) and with three (`ggml_mul` and
//! `ggml_sum_rows`), value-embedding gates on three layers, an alpha on
//! three, a per-head gate on three, a partial NORM rotary on a sliding
//! pattern array, scalar stream scales that differ by layer, and a
//! sigmoid cap that binds; a plain fixture with none of the optional
//! pieces (the default period, the tied head); refusal fixtures for a
//! tapped layer missing `mudd_down` and for a tap past its layer; and a
//! 32-step decode.

use frink_gguf::{GgufValue, TensorSource};

use super::facts::{ArchFacts, HparamRules, ScalingFacts, SwaFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::{ArchProfile, MemoryKind};
use crate::capability::SwaPattern;
use crate::norm::NormFunction;
use crate::norm_sites::NormSites;
use crate::rope_layers::RopeLayers;
use crate::swa_layers::PatternKeyRead;
use crate::weightless_qk_norm::WeightlessQkNorm;

/// `:16`: `rope_pattern = is_swa_impl`, so the full layers are NoPE.
/// The window is REQUIRED (`:14`), so the rule does not depend on it.
fn rope_layers(_: &str, _: usize, _: bool, _: usize) -> RopeLayers {
    RopeLayers::SlidingOnly
}

/// `:174-175`: Q and K normed per head with no weight, before RoPE, on
/// every layer.
fn weightless_qk_norm(_: &str, _: usize) -> WeightlessQkNorm {
    WeightlessQkNorm::BeforeRope
}

pub const FACTS: ArchFacts = ArchFacts {
    swa: SwaFacts {
        // `:15`: `load_swa_pattern(ml, 4)`, full iff `il % 4 == 3`.
        default_layout: Some(SwaPattern {
            period: 4,
            dense_first: false,
        }),
        window_required: Some("limite.cpp:14"),
        rope_base_follows_model: true,
        rope_scale_follows_model: true,
        rope_base_key_unread: Some("limite.cpp:78-86"),
        pattern_key_read: PatternKeyRead::ArrayThenScalar,
        ..ArchFacts::DEFAULT.swa
    },
    scaling: ScalingFacts {
        multipliers: crate::scalar_multipliers::MultiplierSupport::LIMITE,
        logit_sigmoid_cap: Some("limite.cpp:11,255-261"),
        ..ArchFacts::DEFAULT.scaling
    },
    topology: TopologyFacts {
        residual_form: crate::residual_form::ResidualForm::StreamScaled(
            crate::residual_form::ScaleWidth::Scalar,
        ),
        mudd: Some("limite.cpp:18-29,69-74,117-157"),
        ..ArchFacts::DEFAULT.topology
    },
    tensors: TensorFacts {
        // Every norm is `build_norm(.., nullptr, nullptr, LLM_NORM_RMS)`
        // (`:108,130,159,229,248`): no tensor at any site, no post-norms.
        norm_sites: NormSites {
            function: NormFunction::RmsNoParams,
            post_attn: None,
            post_ffn: None,
            ..NormSites::GENERIC
        },
        // `:108`: the embedding normed before layer 0.
        weightless_embedding_norm: true,
        attn_gate: Some(crate::attn_gate::LIMITE),
        value_embd: Some("limite.cpp:41,59,104-106,166-172"),
        xsa: Some("limite.cpp:10,60,190-204"),
        ..ArchFacts::DEFAULT.tensors
    },
    rules: HparamRules {
        rope_layers,
        weightless_qk_norm,
        load_checks,
        required_keys: &[
            ("attention.layer_norm_rms_epsilon", "limite.cpp:8"),
            ("attention.scale", "limite.cpp:9"),
            ("attention.sliding_window", "limite.cpp:14"),
        ],
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["limite"],
    source: "src/models/limite.cpp",
    // `limite` was NEW CODE in `NORM_ROPE_TRIAGED` on its dense
    // cross-layer connections, value embedding, exclusive self-attention
    // and sigmoid logit cap, and is audited now (`crate::models::limite`).
    // NORM RoPE: `llama_model_rope_type` puts LLM_ARCH_LIMITE in the NORM
    // group. `iswa` KV (`:113`).
    profile: ArchProfile::gqa_norm("limite").with_memory(MemoryKind::KvIswa),
    facts: FACTS,
    evidence: Some(
        "tests/limite_graphs.rs: fixtures whose tapped layers mix earlier layers' inputs into \
         the attention input and the residual, with gated value-embedding rows added to V, \
         exclusive self-attention, per-head gates, scalar stream scales and a binding sigmoid \
         logit cap, against libllama's logits and a 32-step greedy decode",
    ),
};

/// The throws (and asserts) upstream that need the file alone, beyond
/// the REQUIRED keys and what the loaders refuse on their own
/// (`crate::mudd::read_taps`, `crate::logit_cap::read_sigmoid_cap`, the
/// tensor loaders).
fn load_checks(file: &dyn TensorSource, arch: &str, _n_layers: usize) -> Option<String> {
    let key = |s: &str| format!("{arch}.{s}");
    let u = |s: &str| file.metadata_u64(&key(s));
    let f = |s: &str| file.metadata(&key(s)).and_then(GgufValue::as_f32);
    // `:96`: `GGML_ASSERT(n_embd_head_k == n_embd_head_v)`, each
    // defaulting to `n_embd / n_head`.
    let n_head = match file.metadata(&key("attention.head_count")) {
        Some(GgufValue::Array(items)) => items.first().and_then(GgufValue::as_u64),
        Some(v) => v.as_u64(),
        None => None,
    }
    .filter(|&h| h > 0);
    let default_width = u("embedding_length").zip(n_head).map(|(e, h)| e / h);
    let k = u("attention.key_length").or(default_width);
    let v = u("attention.value_length").or(default_width);
    if let (Some(k), Some(v)) = (k, v) {
        if k != v {
            return Some(format!(
                "attention.key_length {k} and attention.value_length {v} differ; \
                 limite.cpp:96 asserts them equal and aborts"
            ));
        }
    }
    // `:9,185-187`: the scale goes to `build_attn` as it is, so zero
    // would be a uniform attention, where frink's key reads zero as "no
    // override" (`crate::scalar_multipliers`).
    if f("attention.scale") == Some(0.0) {
        return Some(
            "attention.scale is 0; limite.cpp:185-187 attends with kq_scale 0 (every key \
             weighed alike), which frink does not serve"
                .into(),
        );
    }
    // `:10,195`: `ggml_l2_norm` asserts its epsilon is not negative
    // (`ops.cpp:4699`) and aborts.
    if let Some(eps) = f("attention.xsa_epsilon") {
        if eps < 0.0 || eps.is_nan() {
            return Some(format!(
                "attention.xsa_epsilon is {eps}; ggml_l2_norm (limite.cpp:195) asserts it is \
                 not negative and aborts"
            ));
        }
    }
    // `:14`: no check upstream, and a zero window masks every key, the
    // token's own included (`llama-hparams.h:580-585`).
    if u("attention.sliding_window") == Some(0) {
        return Some(
            "attention.sliding_window is 0; llama-hparams.h:580-585 then masks every key on a \
             sliding layer, the token's own included"
                .into(),
        );
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_source::StubSource;

    /// Keys to replace, add, or (`None`) drop.
    type Set<'a> = &'a [(&'a str, Option<GgufValue>)];

    fn file(set: Set) -> StubSource {
        let mut keys = vec![
            (
                "attention.layer_norm_rms_epsilon",
                Some(GgufValue::F32(1e-6)),
            ),
            ("attention.scale", Some(GgufValue::F32(0.3))),
            ("embedding_length", Some(GgufValue::U32(32))),
            ("attention.head_count", Some(GgufValue::U32(4))),
            ("attention.sliding_window", Some(GgufValue::U32(3))),
        ];
        for (k, v) in set {
            match keys.iter_mut().find(|(have, _)| have == k) {
                Some(slot) => slot.1 = v.clone(),
                None => keys.push((k, v.clone())),
            }
        }
        let mut src = StubSource::with_tensors(&[]);
        for (k, v) in keys {
            if let Some(v) = v {
                src = src.with_key(&format!("limite.{k}"), v);
            }
        }
        src
    }

    fn refusal(src: &StubSource) -> Option<String> {
        FACTS.rules.refusal(src, "limite", 2)
    }

    #[test]
    fn a_complete_file_passes() {
        assert_eq!(refusal(&file(&[])), None);
        let eps0 = file(&[("attention.xsa_epsilon", Some(GgufValue::F32(0.0)))]);
        assert_eq!(refusal(&eps0), None, "a zero epsilon is the default");
    }

    #[test]
    fn each_file_throw_upstream_is_a_refusal_here() {
        let cases: Vec<(StubSource, &str)> = vec![
            (
                file(&[("attention.layer_norm_rms_epsilon", None)]),
                "limite.cpp:8",
            ),
            (file(&[("attention.scale", None)]), "limite.cpp:9"),
            (file(&[("attention.sliding_window", None)]), "limite.cpp:14"),
            (
                file(&[("attention.value_length", Some(GgufValue::U32(4)))]),
                "limite.cpp:96",
            ),
            (
                file(&[("attention.scale", Some(GgufValue::F32(0.0)))]),
                "kq_scale 0",
            ),
            (
                file(&[("attention.xsa_epsilon", Some(GgufValue::F32(-1e-6)))]),
                "not negative",
            ),
            (
                file(&[("attention.sliding_window", Some(GgufValue::U32(0)))]),
                "masks every key",
            ),
        ];
        for (i, (src, want)) in cases.into_iter().enumerate() {
            let got = refusal(&src);
            assert!(
                got.as_deref().is_some_and(|r| r.contains(want)),
                "case {i}: {got:?} should name {want:?}"
            );
        }
    }
}
