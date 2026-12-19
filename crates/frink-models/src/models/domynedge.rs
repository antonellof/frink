//! `domynedge`: `src/models/domyn-edge.cpp` at the pinned commit
//! (Domyn Edge 4B).
//!
//! A sandwich-normed GQA transformer over an iSWA cache whose sliding
//! layers carry a SECOND HEAD WIDTH. Every piece is a seam frink
//! already serves or a parameter of one:
//!
//! - **The second head width** (`:42-44,49-54,87-90`,
//!   [`crate::swa_head_dims`]): every per-layer width is
//!   `n_embd_head_k(il)`, `attention.key_length_swa` on a sliding layer
//!   and `attention.key_length` on a full one -- the Q/K/V and `wo`
//!   shapes, the K norm, RoPE's head, `kq_scale = 1/sqrt(n_embd_head)`
//!   and the cache rows. `SwaFacts::second_head_width` is the row; the
//!   host bodies read [`crate::ModelConfig::layer_head_dims`]. V is
//!   viewed at the K width (`build_qkv`, `llama-graph.cpp:2093-2095`),
//!   so a file whose K and V widths differ is refused below.
//! - **Per-layer KV head counts** (`:43-44,89`): `n_head_kv(il)` sizes
//!   `wk` / `wv` and the graph's view, so the `head_count_kv` array is
//!   honoured ([`crate::layer_shapes`]). `n_head` is NOT: `wq` and `wo`
//!   are sized by layer 0's (`LLAMA_LOAD_LOCALS`, `:49,51`) while the
//!   graph views Q at `n_head(il)` (`:88`), so a `head_count` array
//!   whose entries differ is refused, as is a varying
//!   `feed_forward_length` (the FFN tensors take layer 0's `n_ff`,
//!   `:59-61`).
//! - **Norms** (`:95-106,121,133,145,153`): RMS throughout, with the
//!   attention output and the FFN output each normed before its
//!   residual add (`post_attention_norm`, `post_ffw_norm`, REQUIRED,
//!   `:47,57`). Q is normed per head with NO weight and K per head with
//!   its `attn_k_norm` (REQUIRED, `{n_embd_head_i}`), both before RoPE
//!   ([`crate::weightless_qk_norm::WeightlessQkNorm::QBeforeRope`]);
//!   there is no `attn_q_norm` (`:53`).
//! - **The window** (`:5,13,15`): standard, the width and the per-layer
//!   bool ARRAY both REQUIRED (`get_key`, `get_arr`).
//! - **RoPE** (`:7-11,16,65-73,108-113`): NEOX (`llama_model_rope_type`),
//!   on the layers `attention.rope_pattern` marks (REQUIRED, `get_arr`,
//!   [`crate::rope_layers::RopeLayers::FileMask`]); `n_rot(il)` is
//!   `rope.dimension_count_swa` (REQUIRED) on a sliding layer and
//!   `rope.dimension_count` on a full one ([`crate::swa_geometry`]);
//!   every layer at the model's base and scale, so
//!   `rope.freq_base_swa` is dead.
//! - **Tensors** (`:31-61`): `output.weight` optional, the embedding
//!   standing in for it; the QKV through `create_tensor_qkv`; the SwiGLU
//!   FFN unbiased.
//!
//! The model stays on the host: its widths vary by layer, which fences
//! every fused stack (`Decoder::fused_can_serve_scaled_layers`), the
//! CUDA resident KV and the slot file
//! ([`crate::ModelConfig::cache_geometry_uniform`]), and so does the
//! weightless Q norm.
//!
//! Evidence: `tests/domynedge_graphs.rs`, against libllama.
//!
//! # Evidence notes: `domynedge`
//!
//! tests/domynedge_graphs.rs: four layers whose sliding heads are
//! narrower than the full ones (8 against 16), whose KV head counts
//! differ by layer, a window shorter than the prompt and decode, a
//! partial rotary on the sliding layers, NoPE full layers on the file's
//! rope pattern and sandwich norms, against libllama's first-token
//! logits and a 32-step greedy decode; refusal fixtures for a missing
//! `rope.dimension_count_swa` and for a sliding rotary wider than the
//! sliding head.

use frink_gguf::{GgufValue, TensorSource};

use super::facts::{ArchFacts, HparamRules, SwaFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::{ArchProfile, MemoryKind, QkNormStyle};
use crate::norm_sites::{NormSites, StoredNorm};
use crate::swa_layers::PatternKeyRead;
use crate::weightless_qk_norm::WeightlessQkNorm;

/// `:100-101`: Q normed per head with no weight, before RoPE, on every
/// layer; K takes its weighted norm (`:104-105`).
fn weightless_qk_norm(_: &str, _: usize) -> WeightlessQkNorm {
    WeightlessQkNorm::QBeforeRope
}

/// The reach note for [`crate::layer_shapes`]: only `head_count_kv`
/// may differ by layer, the loader refusing the other two arrays.
const SHAPES: &str = "generic. domyn-edge.cpp:43-44 (loader) and :89 (graph) read n_head_kv(il); \
     n_head and n_ff are layer 0's (:49,51,59-61), so crate::models::domynedge refuses arrays \
     of them that differ";

pub const FACTS: ArchFacts = ArchFacts {
    swa: SwaFacts {
        pattern_key_read: PatternKeyRead::PerLayerBool,
        window_required: Some("domyn-edge.cpp:5"),
        rope_base_follows_model: true,
        rope_scale_follows_model: true,
        rope_base_key_unread: Some("domyn-edge.cpp:18-20,65-73"),
        second_head_width: Some("domyn-edge.cpp:42-44,87-90"),
        ..ArchFacts::DEFAULT.swa
    },
    topology: TopologyFacts {
        rope_pattern_read: crate::rope_layers::RopePatternRead::Array,
        per_layer_shapes: Some(SHAPES),
        ..ArchFacts::DEFAULT.topology
    },
    tensors: TensorFacts {
        // `:47,57`: both post-norms created with flag 0.
        norm_sites: NormSites {
            post_attn: Some(StoredNorm::required(&["post_attention_norm"])),
            post_ffn: Some(StoredNorm::required(&["post_ffw_norm"])),
            ..NormSites::GENERIC
        },
        ..ArchFacts::DEFAULT.tensors
    },
    rules: HparamRules {
        weightless_qk_norm,
        load_checks,
        required_keys: &[
            ("attention.layer_norm_rms_epsilon", "domyn-edge.cpp:4"),
            ("attention.sliding_window", "domyn-edge.cpp:5"),
            ("rope.dimension_count_swa", "domyn-edge.cpp:6-7"),
            ("attention.sliding_window_pattern", "domyn-edge.cpp:15"),
            ("attention.rope_pattern", "domyn-edge.cpp:16"),
        ],
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["domynedge"],
    source: "src/models/domyn-edge.cpp",
    // `domynedge` was NEW CODE in `NEOX_ROPE_TRIAGED` on its second head
    // width and is audited now (`crate::models::domynedge`). Per-head K
    // norm at `{n_embd_head_i}` (`:54,105`), `iswa` KV (`:81`), NEOX
    // (`llama_model_rope_type`'s DOMYN_EDGE row).
    profile: ArchProfile::gqa_neox("domynedge")
        .with_memory(MemoryKind::KvIswa)
        .with_qk_norm(QkNormStyle::PerHead),
    facts: FACTS,
    evidence: Some(
        "tests/domynedge_graphs.rs: a fixture whose sliding layers run narrower heads than its \
         full ones, with per-layer KV head counts, a partial sliding rotary, NoPE full layers \
         and sandwich norms, against libllama's logits and a 32-step greedy decode",
    ),
};

/// A `get_arr`-read flag array as bools, `n_layers` long, the entries
/// past its end keeping `seed` (`llama-model-loader.cpp`'s `get_arr`
/// into a `std::array` filled before the read). `None` for a scalar or
/// an absent key, which the REQUIRED-key and array checks refuse.
fn flag_array(
    file: &dyn TensorSource,
    key: &str,
    n_layers: usize,
    seed: bool,
) -> Option<Vec<bool>> {
    let Some(GgufValue::Array(items)) = file.metadata(key) else {
        return None;
    };
    Some(
        (0..n_layers)
            .map(|il| {
                items.get(il).map_or(seed, |v| {
                    matches!(v, GgufValue::Bool(true)) || v.as_u64().is_some_and(|x| x != 0)
                })
            })
            .collect(),
    )
}

/// The entries of a per-layer count, a scalar meaning every layer.
fn counts(file: &dyn TensorSource, key: &str) -> Vec<u64> {
    match file.metadata(key) {
        Some(GgufValue::Array(items)) => items.iter().filter_map(GgufValue::as_u64).collect(),
        Some(v) => v.as_u64().into_iter().collect(),
        None => Vec::new(),
    }
}

/// The throws (and aborts) upstream that need the file alone, beyond
/// the REQUIRED keys and what the loaders refuse on their own.
fn load_checks(file: &dyn TensorSource, arch: &str, n_layers: usize) -> Option<String> {
    let key = |s: &str| format!("{arch}.{s}");
    let u = |s: &str| file.metadata_u64(&key(s));
    // `get_arr` with `required` defaulted: a scalar is `array key not
    // found in model` (`llama-model-loader.cpp:357-360`).
    for (k, line) in [
        ("attention.sliding_window_pattern", ":15"),
        ("attention.rope_pattern", ":16"),
    ] {
        if let Some(v) = file.metadata(&key(k)) {
            if !matches!(v, GgufValue::Array(_)) {
                return Some(format!(
                    "{k} is a scalar ({v:?}); domyn-edge.cpp{line} reads it only as an array \
                     (`get_arr`, required), so the file does not load upstream"
                ));
            }
        }
    }
    // `:49,51,59-61`: `wq`, `wo` and the FFN take layer 0's `n_head` and
    // `n_ff`, while `:88` views Q at `n_head(il)`.
    for (k, what) in [
        (
            "attention.head_count",
            "wq and wo are sized by layer 0's n_head (:49,51) while :88 \
          views Q at n_head(il)",
        ),
        (
            "feed_forward_length",
            "the FFN tensors are sized by layer 0's n_ff (:59-61)",
        ),
    ] {
        let c = counts(file, &key(k));
        if c.windows(2).any(|w| w[0] != w[1]) {
            return Some(format!(
                "{k} differs by layer ({c:?}); {what}, so the file does not load upstream"
            ));
        }
    }
    if let Some(il) = counts(file, &key("attention.head_count_kv"))
        .iter()
        .position(|&h| h == 0)
    {
        return Some(format!(
            "attention.head_count_kv is 0 on layer {il}; domyn-edge.cpp:43-44,98 builds every \
             layer's K and V from it, and frink serves no attention-free layer here"
        ));
    }
    // `llama-model.cpp:1780-1811`: each width defaults to `n_embd /
    // n_head`, the `_swa` ones to the full ones, `n_rot_full` to the
    // full K width.
    let n_head = counts(file, &key("attention.head_count"))
        .first()
        .copied()
        .filter(|&h| h > 0);
    let default_width = u("embedding_length").zip(n_head).map(|(e, h)| e / h);
    let k_full = u("attention.key_length").or(default_width);
    let v_full = u("attention.value_length").or(default_width);
    let k_swa = u("attention.key_length_swa").or(k_full);
    let v_swa = u("attention.value_length_swa").or(v_full);
    // `:98` views V at the K width (`llama-graph.cpp:2093-2095`) while
    // `:44` sizes `wv` by the V width: unequal, the view and the
    // tensor disagree and the graph aborts.
    for (kind, k, v) in [("full", k_full, v_full), ("sliding", k_swa, v_swa)] {
        if let (Some(k), Some(v)) = (k, v) {
            if k != v {
                return Some(format!(
                    "the {kind} layers' key width {k} and value width {v} differ; \
                     domyn-edge.cpp:98 views V at the key width (llama-graph.cpp:2093-2095), \
                     so the graph does not build upstream"
                ));
            }
        }
    }
    // `:9-11`: thrown in `load_arch_hparams`.
    if let (Some(rot), Some(head)) = (u("rope.dimension_count_swa"), k_swa) {
        if rot > head {
            return Some(format!(
                "invalid n_rot_swa: {rot}, max {head} (domyn-edge.cpp:9-11 throws)"
            ));
        }
    }
    // The same overrun on a full layer the file rotates: nothing throws
    // upstream, and `ggml_rope` on a head narrower than `n_rot` aborts
    // on the CPU and reads past the row elsewhere (the comment at `:8`).
    let rot_full = u("rope.dimension_count").or(k_full);
    if let (Some(rot), Some(head)) = (rot_full, k_full) {
        let swa = flag_array(
            file,
            &key("attention.sliding_window_pattern"),
            n_layers,
            false,
        );
        let rope = flag_array(file, &key("attention.rope_pattern"), n_layers, true);
        if let (Some(swa), Some(rope)) = (swa, rope) {
            if rot > head && (0..n_layers).any(|il| !swa[il] && rope[il]) {
                return Some(format!(
                    "rope.dimension_count {rot} is wider than the full layers' head ({head}) and \
                     a full layer rotates (attention.rope_pattern); ggml_rope aborts on it \
                     (domyn-edge.cpp:8)"
                ));
            }
        }
    }
    // `:5`: no check upstream, and a zero window masks every key, the
    // token's own included (`llama-hparams.h:580-585`).
    if u("attention.sliding_window") == Some(0) {
        return Some(
            "attention.sliding_window is 0; llama-hparams.h:580-585 then masks every key on a \
             sliding layer, the token's own included"
                .into(),
        );
    }
    // `:53-54`: K's norm is created with flag 0 and Q's not at all; the
    // generic loader treats the first as optional and would apply the
    // second.
    for l in 0..n_layers {
        let name = format!("blk.{l}.attn_k_norm.weight");
        if file.find_tensor(&name).is_none() {
            return Some(format!(
                "`{name}` is absent; domyn-edge.cpp:54 creates it as REQUIRED"
            ));
        }
        let q = format!("blk.{l}.attn_q_norm.weight");
        if file.find_tensor(&q).is_some() {
            return Some(format!(
                "`{q}` is present; domyn-edge.cpp:53,101 norms Q with no weight and never \
                 creates it, so llama.cpp refuses the file's extra tensor"
            ));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_source::StubSource;

    /// Keys to replace, add, or (`None`) drop.
    type Set<'a> = &'a [(&'a str, Option<GgufValue>)];

    fn flags(v: &[bool]) -> GgufValue {
        GgufValue::Array(v.iter().map(|&b| GgufValue::Bool(b)).collect())
    }

    /// A two-layer file that passes: layer 0 sliding at 8-wide heads
    /// rotating 4, layer 1 full at 16 with no RoPE.
    fn file(set: Set) -> StubSource {
        with_tensors(
            set,
            &["blk.0.attn_k_norm.weight", "blk.1.attn_k_norm.weight"],
        )
    }

    fn with_tensors(set: Set, tensors: &[&str]) -> StubSource {
        let mut keys = vec![
            (
                "attention.layer_norm_rms_epsilon",
                Some(GgufValue::F32(1e-6)),
            ),
            ("embedding_length", Some(GgufValue::U32(32))),
            ("attention.head_count", Some(GgufValue::U32(2))),
            ("attention.key_length", Some(GgufValue::U32(16))),
            ("attention.value_length", Some(GgufValue::U32(16))),
            ("attention.key_length_swa", Some(GgufValue::U32(8))),
            ("attention.value_length_swa", Some(GgufValue::U32(8))),
            ("rope.dimension_count", Some(GgufValue::U32(16))),
            ("rope.dimension_count_swa", Some(GgufValue::U32(4))),
            ("attention.sliding_window", Some(GgufValue::U32(3))),
            (
                "attention.sliding_window_pattern",
                Some(flags(&[true, false])),
            ),
            ("attention.rope_pattern", Some(flags(&[true, false]))),
        ];
        for (k, v) in set {
            match keys.iter_mut().find(|(have, _)| have == k) {
                Some(slot) => slot.1 = v.clone(),
                None => keys.push((k, v.clone())),
            }
        }
        let mut src = StubSource::with_tensors(tensors);
        for (k, v) in keys {
            if let Some(v) = v {
                src = src.with_key(&format!("domynedge.{k}"), v);
            }
        }
        src
    }

    fn refusal(src: &StubSource) -> Option<String> {
        FACTS.rules.refusal(src, "domynedge", 2)
    }

    #[test]
    fn a_complete_file_passes() {
        assert_eq!(refusal(&file(&[])), None);
        // The sliding rotary may fill the sliding head exactly.
        let whole = file(&[("rope.dimension_count_swa", Some(GgufValue::U32(8)))]);
        assert_eq!(refusal(&whole), None);
        // A full layer may be wider than its rotary if it does not rotate.
        let wide = file(&[("rope.dimension_count", Some(GgufValue::U32(32)))]);
        assert_eq!(refusal(&wide), None, "the full layer is NoPE");
    }

    #[test]
    fn each_file_throw_upstream_is_a_refusal_here() {
        let u = |v| Some(GgufValue::U32(v));
        let mut cases: Vec<(StubSource, &str)> = vec![
            (
                file(&[("attention.layer_norm_rms_epsilon", None)]),
                "domyn-edge.cpp:4",
            ),
            (
                file(&[("attention.sliding_window", None)]),
                "domyn-edge.cpp:5",
            ),
            (
                file(&[("rope.dimension_count_swa", None)]),
                "domyn-edge.cpp:6-7",
            ),
            (
                file(&[("attention.sliding_window_pattern", None)]),
                "domyn-edge.cpp:15",
            ),
            (
                file(&[("attention.rope_pattern", None)]),
                "domyn-edge.cpp:16",
            ),
            (
                file(&[("attention.rope_pattern", Some(GgufValue::Bool(true)))]),
                "`get_arr`, required",
            ),
            (
                file(&[("rope.dimension_count_swa", u(9))]),
                "invalid n_rot_swa: 9, max 8",
            ),
            (
                file(&[("attention.value_length_swa", u(16))]),
                "sliding layers' key width 8 and value width 16",
            ),
            (
                file(&[("attention.value_length", u(8))]),
                "full layers' key width 16 and value width 8",
            ),
            (
                file(&[(
                    "attention.head_count",
                    Some(GgufValue::Array(vec![GgufValue::U32(2), GgufValue::U32(4)])),
                )]),
                "attention.head_count differs by layer",
            ),
            (
                file(&[(
                    "attention.head_count_kv",
                    Some(GgufValue::Array(vec![GgufValue::U32(1), GgufValue::U32(0)])),
                )]),
                "head_count_kv is 0 on layer 1",
            ),
            (
                file(&[
                    ("rope.dimension_count", u(32)),
                    ("attention.rope_pattern", Some(flags(&[true, true]))),
                ]),
                "rope.dimension_count 32 is wider",
            ),
            (
                file(&[("attention.sliding_window", u(0))]),
                "masks every key",
            ),
        ];
        cases.push((
            with_tensors(&[], &["blk.0.attn_k_norm.weight"]),
            "blk.1.attn_k_norm.weight` is absent",
        ));
        cases.push((
            with_tensors(
                &[],
                &[
                    "blk.0.attn_k_norm.weight",
                    "blk.1.attn_k_norm.weight",
                    "blk.0.attn_q_norm.weight",
                ],
            ),
            "blk.0.attn_q_norm.weight` is present",
        ));
        for (i, (src, want)) in cases.into_iter().enumerate() {
            let got = refusal(&src);
            assert!(
                got.as_deref().is_some_and(|r| r.contains(want)),
                "case {i}: {got:?} should name {want:?}"
            );
        }
    }
}
