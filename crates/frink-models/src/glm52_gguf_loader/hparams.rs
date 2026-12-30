//! The `glm-dsa` keys, read as llama.cpp reads them at the pin: the
//! common loader (`llama-model.cpp:1397-1545`), then
//! `llama_model_glm_dsa::load_arch_hparams` (`src/models/glm-dsa.cpp:
//! 31-70`), then the head dims the graph derives (`:186-190`).
//!
//! Every key here is one `conversion/glm.py::GlmMoeDsaModel` (:362-379)
//! or the `DeepseekV2Model` / `TextModel` it extends writes. Until #660
//! this loader asked for `attention.qk_nope_head_dim` and
//! `attention.qk_rope_head_dim`, which are HF `config.json` names no
//! converter writes, so no converter-written GLM-5.2 file loaded; it
//! spelled the indexer keys `attention.indexer_n_heads` /
//! `indexer_head_dim` / `indexer_top_k` and defaulted them; it read the
//! routing norm and scale from `expert_norm_topk_prob` /
//! `expert_routing_scale` (absent: false / 2.5); it hardcoded sigmoid
//! gating; and it decided full / shared indexer layers and dense / MoE
//! layers by which tensors were present rather than by the keys.

use frink_gguf::{GgufValue, TensorSource};
use frink_moe::GatingFunction;

use crate::loader::LoadError;

/// Real per-layer/global hyperparameters needed to load a GLM-5.2 GGUF
/// file.
pub struct Glm52GgufHparams {
    pub hidden_dim: usize,
    pub num_heads: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub rope_theta: f32,
    pub indexer_n_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_rope_dim: usize,
    pub indexer_top_k: usize,
    pub dense_ffn_dim: usize,
    pub moe_ffn_dim: usize,
    pub n_experts: usize,
    pub n_shared_experts: usize,
}

/// GGUF-side metadata needed alongside [`Glm52GgufHparams`] to build
/// [`crate::engine::Glm52Engine`].
pub struct Glm52FileMeta {
    pub arch: String,
    pub n_layer: usize,
    /// `leading_dense_block_count`, 0 when absent (`glm-dsa.cpp:36`):
    /// layers below it are dense, every other layer is MoE (`:139`).
    pub leading_dense: usize,
    pub rms_norm_eps: f32,
    pub n_experts_active: usize,
    /// `expert_gating_func`, sigmoid when absent or 0 (`glm-dsa.cpp:54-57`).
    pub gating: GatingFunction,
    /// `expert_weights_norm`, false when absent (`glm-dsa.cpp:38`).
    pub expert_weights_norm: bool,
    /// `expert_weights_scale`, 0 when absent (`glm-dsa.cpp:37`); 0 and 1
    /// both leave the weights unscaled (`llama-graph.cpp:2367`).
    pub expert_weights_scale: f32,
    /// `expert_group_count` / `expert_group_used_count`, 0 when absent.
    pub n_expert_groups: usize,
    pub n_group_used: usize,
    /// Per trunk layer: does it run its own indexer ("full") or reuse
    /// the previous full layer's top-k ("shared")? `glm-dsa.cpp:59-66`.
    pub indexer_full: Vec<bool>,
}

fn meta_u64(file: &impl TensorSource, key: &str) -> Result<u64, LoadError> {
    file.metadata_u64(key)
        .ok_or_else(|| LoadError::MissingHparam(key.to_string()))
}

fn unsupported(arch: &str, why: String) -> LoadError {
    LoadError::UnsupportedFeature(arch.to_string(), why)
}

/// `GLM_5_2_DEFAULT_INDEXER_TYPES` (`glm-dsa.cpp:6-27`): layers 0 and 1
/// full, then one full layer in every four from layer 2, through layer
/// 77; the array's remaining slots are zero, so every layer past 77 is
/// shared.
fn glm52_default_indexer_full(il: usize) -> bool {
    il < 2 || (il < 78 && (il - 2).is_multiple_of(4))
}

/// `attention.indexer.types`, or its default, per trunk layer.
///
/// `glm-dsa.cpp:59-66`: a file whose `context_length` is below 2^20 is
/// GLM-5 / 5.1 (every layer full); otherwise GLM-5.2's pattern. The key,
/// when present, replaces the default through `get_key_or_arr`
/// (`llama-model-loader.cpp:462-499`): a scalar applies to every layer,
/// an array must hold exactly `n_layer` entries.
fn read_indexer_types(
    file: &impl TensorSource,
    arch: &str,
    n_layer: usize,
    n_ctx_train: u64,
) -> Result<Vec<bool>, LoadError> {
    let key = format!("{arch}.attention.indexer.types");
    let types = match file.metadata(&key) {
        None if n_ctx_train < 1_048_576 => vec![true; n_layer],
        None => (0..n_layer).map(glm52_default_indexer_full).collect(),
        Some(GgufValue::Array(items)) => {
            if items.len() != n_layer {
                return Err(unsupported(
                    arch,
                    format!(
                        "`{key}` holds {} entries for {n_layer} trunk layers: llama.cpp \
                         throws \"wrong array length\" (llama-model-loader.cpp:480-482)",
                        items.len()
                    ),
                ));
            }
            items
                .iter()
                .map(|v| {
                    v.as_bool().ok_or_else(|| {
                        unsupported(arch, format!("`{key}` entry {v:?} is not a bool"))
                    })
                })
                .collect::<Result<_, _>>()?
        }
        Some(v) => {
            let full = v
                .as_bool()
                .ok_or_else(|| unsupported(arch, format!("`{key}` = {v:?} is not a bool")))?;
            vec![full; n_layer]
        }
    };
    // `glm-dsa.cpp:336`: a shared layer reuses the previous full
    // layer's top-k and GGML_ASSERTs that one exists, so a file whose
    // first layer is shared aborts in llama.cpp's graph build.
    if types.first() == Some(&false) {
        return Err(unsupported(
            arch,
            format!(
                "layer 0 is a shared indexer layer (`{key}`): there is no earlier full layer \
                 whose top-k it could reuse, and llama.cpp aborts on it (glm-dsa.cpp:336)"
            ),
        ));
    }
    Ok(types)
}

/// `expert_gating_func` (`glm-dsa.cpp:54-57`, `llama-hparams.h:17-21`).
fn read_gating(file: &impl TensorSource, arch: &str) -> Result<GatingFunction, LoadError> {
    let key = format!("{arch}.expert_gating_func");
    match file.metadata_u64(&key) {
        None | Some(0) | Some(2) => Ok(GatingFunction::Sigmoid),
        Some(1) => Ok(GatingFunction::Softmax),
        Some(4) => Ok(GatingFunction::SqrtSoftplus),
        Some(other) => Err(unsupported(
            arch,
            format!(
                "`{key}` = {other}: the GLM-5.2 engine serves softmax (1), sigmoid (0, 2) and \
                 sqrt-softplus (4); 3 is SOFTMAX_WEIGHT (llama-hparams.h:20), which this \
                 router does not implement"
            ),
        )),
    }
}

/// Read GLM-5.2 hparams from an opened GGUF (`glm-dsa`).
pub fn read_glm52_hparams(
    file: &impl TensorSource,
) -> Result<(Glm52GgufHparams, Glm52FileMeta), LoadError> {
    let arch = file
        .metadata_str("general.architecture")
        .ok_or_else(|| LoadError::MissingHparam("general.architecture".into()))?
        .to_string();
    // `glm4moe` and `glm4` are deliberately not accepted: both are plain
    // GQA on the generic path (tests/glm4moe_graphs.rs,
    // tests/glm4_graphs.rs), and this loader's MLA keys are ones neither
    // carries.
    if arch != "glm-dsa" {
        return Err(LoadError::UnsupportedArchitecture(arch));
    }
    let p = |suffix: &str| format!("{arch}.{suffix}");
    // The trunk: `block_count` minus the NextN/MTP blocks llama.cpp
    // never runs, decided once for every loader in `crate::mtp_blocks`.
    let block_count = meta_u64(file, &p("block_count"))? as usize;
    let n_layer = crate::mtp_blocks::trunk_layers(file, &arch, block_count)?.n_layers;
    // The common loader's expert keys and asserts (`crate::expert_counts`,
    // #655): no used count is refused there, never defaulted.
    let experts = crate::expert_counts::read_expert_counts(file, &arch, block_count)?;

    // The common loader (`llama-model.cpp:1397-1477`): `context_length`,
    // `embedding_length` and `attention.head_count` are required,
    // `feed_forward_length` optional (0).
    let n_ctx_train = meta_u64(file, &p("context_length"))?;
    let hidden_dim = meta_u64(file, &p("embedding_length"))? as usize;
    let n_heads = meta_u64(file, &p("attention.head_count"))? as usize;
    if n_heads == 0 {
        return Err(LoadError::ImplausibleHparam(
            p("attention.head_count"),
            0,
            "an attention model has at least one head".into(),
        ));
    }
    let dense_ffn_dim = file.metadata_u64(&p("feed_forward_length")).unwrap_or(0) as usize;

    // `glm-dsa.cpp:32-51`: required unless marked `false`.
    let moe_ffn_dim = meta_u64(file, &p("expert_feed_forward_length"))? as usize;
    let rms_norm_eps = file
        .metadata_f32(&p("attention.layer_norm_rms_epsilon"))
        .ok_or_else(|| LoadError::MissingHparam(p("attention.layer_norm_rms_epsilon")))?;
    let n_shared_experts = meta_u64(file, &p("expert_shared_count"))? as usize;
    let leading_dense = file
        .metadata_u64(&p("leading_dense_block_count"))
        .unwrap_or(0) as usize;
    let expert_weights_scale = file.metadata_f32(&p("expert_weights_scale")).unwrap_or(0.0);
    let expert_weights_norm = file
        .metadata_bool(&p("expert_weights_norm"))
        .unwrap_or(false);
    let q_lora_rank = meta_u64(file, &p("attention.q_lora_rank"))? as usize;
    let kv_lora_rank = meta_u64(file, &p("attention.kv_lora_rank"))? as usize;
    let indexer_n_heads = meta_u64(file, &p("attention.indexer.head_count"))? as usize;
    let indexer_head_dim = meta_u64(file, &p("attention.indexer.key_length"))? as usize;
    let indexer_top_k = meta_u64(file, &p("attention.indexer.top_k"))? as usize;
    let gating = read_gating(file, &arch)?;

    // The per-head widths. `glm-dsa.cpp:89-91` throws unless `is_mla()`,
    // which is both `_mla` keys nonzero (`llama-hparams.cpp:298-303`):
    // there is no fallback to `attention.key_length` / `value_length`,
    // which a converter writes as the COMPRESSED widths
    // (`kv_lora_rank + qk_rope` and `kv_lora_rank`, deepseek.py:349-350).
    let k_mla = file
        .metadata_u64(&p("attention.key_length_mla"))
        .unwrap_or(0) as usize;
    let v_head_dim = file
        .metadata_u64(&p("attention.value_length_mla"))
        .unwrap_or(0) as usize;
    if k_mla == 0 || v_head_dim == 0 {
        return Err(unsupported(
            &arch,
            format!(
                "`{arch}.attention.key_length_mla` = {k_mla} and `attention.value_length_mla` = \
                 {v_head_dim}: llama.cpp throws \"GLM_DSA architecture requires MLA\" unless both \
                 are set (glm-dsa.cpp:89-91; the converter writes both, deepseek.py:351-352)"
            ),
        ));
    }
    // `n_rot`: `rope.dimension_count`, defaulting to `attention.key_length`,
    // defaulting to `n_embd / n_head` (`llama-model.cpp:1528-1537`);
    // `qk_nope = key_length_mla - n_rot` (`glm-dsa.cpp:186-187`).
    let qk_rope_head_dim = file
        .metadata_u64(&p("rope.dimension_count"))
        .or_else(|| file.metadata_u64(&p("attention.key_length")))
        .unwrap_or((hidden_dim / n_heads) as u64) as usize;
    let qk_nope_head_dim = k_mla
        .checked_sub(qk_rope_head_dim)
        .filter(|&nope| nope >= 1)
        .ok_or_else(|| {
            unsupported(
                &arch,
                format!(
                    "`{arch}.attention.key_length_mla` ({k_mla}) must exceed the rope width \
                     ({qk_rope_head_dim}): the nope half of each head is their difference \
                     (glm-dsa.cpp:186-187)"
                ),
            )
        })?;
    // `glm-dsa.cpp:197`: the indexer head is `[rope | nope]` with the rope
    // part `n_rot` wide.
    if qk_rope_head_dim > indexer_head_dim {
        return Err(unsupported(
            &arch,
            format!(
                "the rope width ({qk_rope_head_dim}) exceeds `attention.indexer.key_length` \
                 ({indexer_head_dim}); llama.cpp asserts n_rot <= the indexer head \
                 (glm-dsa.cpp:197)"
            ),
        ));
    }

    // `rope.freq_base` defaults to 10000 (`llama-model.cpp:1496-1497`).
    let rope_theta = file.metadata_f32(&p("rope.freq_base")).unwrap_or(10_000.0);
    // RoPE scaling: the graph applies YaRN through `ggml_rope_ext` and
    // `kq_scale` (`glm-dsa.cpp:202-207`); this engine applies none, so a
    // file declaring any is refused rather than run unscaled.
    if let Some(_yarn) = crate::mla_yarn::resolve_mla_yarn(
        file,
        &arch,
        Some(crate::mla_yarn::YarnLogMul::NotRead),
        qk_rope_head_dim,
        k_mla,
        rope_theta,
    )? {
        return Err(unsupported(
            &arch,
            format!(
                "`{arch}.rope.scaling.type = yarn`: llama.cpp's glm-dsa graph applies YaRN to the \
                 rope and to kq_scale (glm-dsa.cpp:202-207) and the GLM-5.2 engine has no RoPE \
                 scaling"
            ),
        ));
    }

    let n_experts = experts.n_expert as usize;
    let n_experts_active = experts.uniform_used(&arch)? as usize;
    // `glm-dsa.cpp:143-145`: every MoE layer needs experts.
    if leading_dense < n_layer && n_experts == 0 {
        return Err(unsupported(
            &arch,
            format!(
                "layers {leading_dense}..{n_layer} are MoE (`leading_dense_block_count` = \
                 {leading_dense}) but `{arch}.expert_count` is 0: llama.cpp throws \
                 \"n_expert must be > 0\" (glm-dsa.cpp:143-145)"
            ),
        ));
    }
    let indexer_full = read_indexer_types(file, &arch, n_layer, n_ctx_train)?;

    let hp = Glm52GgufHparams {
        hidden_dim,
        num_heads: n_heads,
        q_lora_rank,
        kv_lora_rank,
        qk_nope_head_dim,
        qk_rope_head_dim,
        v_head_dim,
        rope_theta,
        indexer_n_heads,
        indexer_head_dim,
        indexer_rope_dim: qk_rope_head_dim,
        indexer_top_k,
        dense_ffn_dim,
        moe_ffn_dim,
        n_experts,
        n_shared_experts,
    };
    let meta = Glm52FileMeta {
        arch: arch.clone(),
        n_layer,
        leading_dense: leading_dense.min(n_layer),
        rms_norm_eps,
        n_experts_active,
        gating,
        expert_weights_norm,
        expert_weights_scale,
        n_expert_groups: experts.n_expert_groups as usize,
        n_group_used: experts.n_group_used as usize,
        indexer_full,
    };
    Ok((hp, meta))
}

/// The keys `conversion/glm.py::GlmMoeDsaModel` writes for a small
/// GLM-5.2, with `overrides` replacing (`Some`) or removing (`None`)
/// entries by suffix. Shared by this module's tests and
/// `glm52_decoder`'s.
#[cfg(test)]
pub(crate) fn converter_keys(
    overrides: &[(&str, Option<GgufValue>)],
) -> crate::test_source::StubSource {
    use GgufValue::{Bool, String as S, F32, U32};
    let mut keys: Vec<(String, GgufValue)> = vec![
        ("block_count", U32(3)),
        ("context_length", U32(64)),
        ("embedding_length", U32(32)),
        ("feed_forward_length", U32(40)),
        ("attention.head_count", U32(4)),
        ("attention.head_count_kv", U32(1)),
        ("attention.layer_norm_rms_epsilon", F32(1e-5)),
        ("rope.freq_base", F32(10_000.0)),
        ("expert_used_count", U32(2)),
        ("expert_count", U32(6)),
        ("expert_gating_func", U32(2)),
        ("leading_dense_block_count", U32(1)),
        ("attention.q_lora_rank", U32(16)),
        ("attention.kv_lora_rank", U32(12)),
        ("attention.key_length", U32(16)),
        ("attention.value_length", U32(12)),
        ("attention.key_length_mla", U32(12)),
        ("attention.value_length_mla", U32(8)),
        ("expert_feed_forward_length", U32(16)),
        ("expert_shared_count", U32(1)),
        ("expert_weights_scale", F32(2.5)),
        ("expert_weights_norm", Bool(true)),
        ("rope.dimension_count", U32(4)),
        ("attention.indexer.head_count", U32(2)),
        ("attention.indexer.key_length", U32(64)),
        ("attention.indexer.top_k", U32(64)),
        (
            "attention.indexer.types",
            GgufValue::Array(vec![Bool(true), Bool(false), Bool(true)]),
        ),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    for (suffix, value) in overrides {
        keys.retain(|(k, _)| k != suffix);
        if let Some(v) = value {
            keys.push((suffix.to_string(), v.clone()));
        }
    }
    let mut file = crate::test_source::StubSource::with_tensors(&[])
        .with_key("general.architecture", S("glm-dsa".into()));
    for (k, v) in keys {
        file = file.with_key(&format!("glm-dsa.{k}"), v);
    }
    file
}

#[cfg(test)]
mod tests {
    use super::*;
    use GgufValue::{Bool, String as S, F32, U32};

    type Read = Result<(Glm52GgufHparams, Glm52FileMeta), LoadError>;

    fn read(overrides: &[(&str, Option<GgufValue>)]) -> Read {
        read_glm52_hparams(&converter_keys(overrides))
    }

    fn refusal(overrides: &[(&str, Option<GgufValue>)]) -> String {
        read(overrides).err().expect("refused").to_string()
    }

    /// #660: the loader required `attention.qk_nope_head_dim` and
    /// `attention.qk_rope_head_dim`, HF `config.json` names no converter
    /// writes, so no converter-written GLM-5.2 file loaded. The dims
    /// come from `key_length_mla`, `value_length_mla` and
    /// `rope.dimension_count` (`glm-dsa.cpp:186-190`); the plain
    /// `key_length` / `value_length` (the compressed 16 and 12 here)
    /// are not per-head widths.
    #[test]
    fn a_converter_written_file_loads_with_head_dims_derived_from_the_mla_keys() {
        let (hp, meta) = read(&[]).expect("a converter-written file loads");
        assert_eq!(
            (hp.qk_nope_head_dim, hp.qk_rope_head_dim, hp.v_head_dim),
            (8, 4, 8)
        );
        assert_eq!(hp.indexer_rope_dim, 4);
        assert_eq!(
            (hp.indexer_n_heads, hp.indexer_head_dim, hp.indexer_top_k),
            (2, 64, 64)
        );
        assert_eq!(meta.indexer_full, vec![true, false, true]);
        assert_eq!(meta.leading_dense, 1);
    }

    /// The HF names alone, as the old loader wanted them, are what
    /// llama.cpp throws on: "GLM_DSA architecture requires MLA".
    #[test]
    fn the_hf_config_names_alone_are_refused_as_llama_cpp_refuses_them() {
        let err = refusal(&[
            ("attention.key_length_mla", None),
            ("attention.value_length_mla", None),
            ("attention.qk_nope_head_dim", Some(U32(8))),
            ("attention.qk_rope_head_dim", Some(U32(4))),
        ]);
        assert!(
            err.contains("requires MLA") && err.contains("glm-dsa.cpp:89-91"),
            "{err}"
        );
    }

    /// #660: the router read `expert_norm_topk_prob` (absent: false) and
    /// `expert_routing_scale` (absent: 2.5) and hardcoded sigmoid.
    /// `glm-dsa.cpp:37-38, 54-57` read `expert_weights_norm` (false),
    /// `expert_weights_scale` (0) and `expert_gating_func` (sigmoid), and
    /// the old spellings are dead.
    #[test]
    fn routing_reads_llama_cpps_keys_with_llama_cpps_defaults() {
        let (_, meta) = read(&[
            ("expert_gating_func", None),
            ("expert_weights_norm", None),
            ("expert_weights_scale", None),
            ("expert_norm_topk_prob", Some(U32(1))),
            ("expert_routing_scale", Some(F32(7.0))),
        ])
        .expect("loads");
        assert_eq!(meta.gating, GatingFunction::Sigmoid);
        assert!(!meta.expert_weights_norm);
        assert_eq!(meta.expert_weights_scale, 0.0);

        let (_, meta) = read(&[("expert_gating_func", Some(U32(1)))]).expect("loads");
        assert_eq!(meta.gating, GatingFunction::Softmax);
        assert!(meta.expert_weights_norm);
        assert_eq!(meta.expert_weights_scale, 2.5);

        let (_, meta) = read(&[("expert_gating_func", Some(U32(4)))]).expect("loads");
        assert_eq!(meta.gating, GatingFunction::SqrtSoftplus);

        let err = refusal(&[("expert_gating_func", Some(U32(3)))]);
        assert!(err.contains("SOFTMAX_WEIGHT"), "{err}");
    }

    /// The indexer keys are `attention.indexer.*` and required
    /// (`glm-dsa.cpp:49-51`); the loader spelled them
    /// `attention.indexer_n_heads` etc. and defaulted them to 4 / 128 /
    /// 2048, so every real file ran at the defaults.
    #[test]
    fn the_indexer_keys_are_required_under_their_gguf_names() {
        for key in [
            "attention.indexer.head_count",
            "attention.indexer.key_length",
            "attention.indexer.top_k",
            "expert_shared_count",
            "expert_feed_forward_length",
            "attention.layer_norm_rms_epsilon",
        ] {
            let err = refusal(&[(key, None)]);
            assert!(err.contains(&format!("glm-dsa.{key}")), "{key}: {err}");
        }
        let (hp, _) = read(&[
            ("attention.indexer_n_heads", Some(U32(9))),
            ("attention.indexer.head_count", Some(U32(3))),
        ])
        .expect("loads");
        assert_eq!(hp.indexer_n_heads, 3);
    }

    /// `glm-dsa.cpp:59-66`: no `indexer.types` key means every layer
    /// full below a 2^20 context (GLM-5 / 5.1) and GLM-5.2's table at or
    /// above it. The loader used to decide by which tensors existed.
    #[test]
    fn indexer_types_default_by_context_length_and_are_checked() {
        let (_, meta) = read(&[("attention.indexer.types", None)]).expect("loads");
        assert_eq!(meta.indexer_full, vec![true, true, true]);
        let (_, meta) = read(&[
            ("attention.indexer.types", None),
            ("context_length", Some(U32(1_048_576))),
            ("block_count", Some(U32(5))),
        ])
        .expect("loads");
        assert_eq!(meta.indexer_full, vec![true, true, true, false, false]);

        let err = refusal(&[(
            "attention.indexer.types",
            Some(GgufValue::Array(vec![Bool(true), Bool(false)])),
        )]);
        assert!(err.contains("wrong array length"), "{err}");
        let err = refusal(&[(
            "attention.indexer.types",
            Some(GgufValue::Array(vec![Bool(false), Bool(true), Bool(true)])),
        )]);
        assert!(err.contains("glm-dsa.cpp:336"), "{err}");
    }

    /// The engine applies no RoPE scaling, so a YaRN file stops.
    #[test]
    fn a_yarn_file_is_refused() {
        let err = refusal(&[
            ("rope.scaling.type", Some(S("yarn".into()))),
            ("rope.scaling.factor", Some(F32(4.0))),
            ("rope.scaling.original_context_length", Some(U32(16))),
        ]);
        assert!(err.contains("glm-dsa.cpp:202-207"), "{err}");
    }

    /// Transcribed from `GLM_5_2_DEFAULT_INDEXER_TYPES` (`glm-dsa.cpp:6-27`).
    #[test]
    fn the_default_indexer_pattern_is_glm_5_2s_table() {
        let mut want = vec![true, true];
        for _ in 0..19 {
            want.extend([true, false, false, false]);
        }
        want.extend([false; 4]);
        let got: Vec<bool> = (0..want.len()).map(glm52_default_indexer_full).collect();
        assert_eq!(got, want);
    }
}
