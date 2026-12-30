//! `glm-dsa` (GLM-5, 5.1 and 5.2): `src/models/glm-dsa.cpp` at the pin
//! (`447c7e64`), on the shared engine of latent attention with an indexer
//! ([`crate::mla_dsa`]).
//!
//! What is this architecture's own is here: its keys. Attention heads and
//! indexer heads rotate adjacent pairs (`get_rope_params_indexer` says so
//! over the type the other graphs have), the index key's LayerNorm runs
//! with an epsilon no key sets, and `attention.indexer.types` says which
//! layers choose for the ones after them.

use frink_gguf::{GgufValue, ShardedGguf, TensorSource};
use frink_moe::GatingFunction;

use crate::config::{MlaRopeConfig, RopeLayout};
use crate::layer_shapes::read_u64_per_layer;
use crate::loader::required::{refuse, req_f32, req_u64};
use crate::loader::LoadError;
use crate::mla_dsa::attn::LatentShape;
use crate::mla_dsa::engine::{Header, MlaDsaEngine, MlaDsaHparams};
use crate::mla_dsa::load::{AttnDims, IndexDims};
use crate::mla_dsa::HeadRope;
use crate::models::deepseek4::moe::Routing;
use crate::mtp_blocks::trunk_layers;

/// The architecture this file reads.
pub const GLM_DSA_ARCH: &str = "glm-dsa";

fn no(why: impl Into<String>) -> LoadError {
    refuse(GLM_DSA_ARCH, why)
}

fn key(name: &str) -> String {
    format!("{GLM_DSA_ARCH}.{name}")
}

/// A required count that must not be 0.
fn count(file: &impl TensorSource, name: &str) -> Result<usize, LoadError> {
    match req_u64(file, &key(name))? {
        0 => Err(no(format!("`{name}` is 0"))),
        v => Ok(v as usize),
    }
}

/// `GLM_5_2_DEFAULT_INDEXER_TYPES` (`:10-30`): layers 0 and 1, then one in
/// every four from layer 2 to layer 74. The array's other slots are zero.
fn default_own_indexer(il: usize) -> bool {
    il < 2 || (il < 78 && (il - 2).is_multiple_of(4))
}

/// `attention.indexer.types`, or its default, per trunk layer (`:59-66`):
/// without the key a file whose context is below 2^20 is GLM-5 or 5.1,
/// every layer with an indexer, and any other GLM-5.2's pattern. A scalar
/// is every layer's; an array holds one entry a layer.
fn own_indexers(
    file: &impl TensorSource,
    n_layer: usize,
    n_ctx_train: u64,
) -> Result<Vec<bool>, LoadError> {
    let name = key("attention.indexer.types");
    let bool_of = |v: &GgufValue| {
        v.as_bool()
            .ok_or_else(|| no(format!("`{name}` holds {v:?}, not a bool")))
    };
    let own = match file.metadata(&name) {
        None if n_ctx_train < 1 << 20 => vec![true; n_layer],
        None => (0..n_layer).map(default_own_indexer).collect(),
        Some(GgufValue::Array(items)) if items.len() != n_layer => {
            return Err(no(format!(
                "`{name}` holds {} entries for {n_layer} trunk layers: llama.cpp throws \
                 \"wrong array length\" (llama-model-loader.cpp:480-482)",
                items.len()
            )))
        }
        Some(GgufValue::Array(items)) => items.iter().map(bool_of).collect::<Result<_, _>>()?,
        Some(v) => vec![bool_of(v)?; n_layer],
    };
    if own.first() == Some(&false) {
        return Err(no(format!(
            "layer 0 is a shared indexer layer (`{name}`): there is no earlier one whose choice \
             it could read, and llama.cpp aborts on it (glm-dsa.cpp:336)"
        )));
    }
    Ok(own)
}

/// `expert_gating_func` (`:54-57`, `llama-hparams.h:17-21`).
fn gating(file: &impl TensorSource) -> Result<GatingFunction, LoadError> {
    let name = key("expert_gating_func");
    match file.metadata_u64(&name) {
        None | Some(0) | Some(2) => Ok(GatingFunction::Sigmoid),
        Some(1) => Ok(GatingFunction::Softmax),
        Some(4) => Ok(GatingFunction::SqrtSoftplus),
        Some(other) => Err(no(format!(
            "`{name}` = {other}: softmax (1), sigmoid (0, 2) and sqrt-softplus (4) are served; \
             3 is SOFTMAX_WEIGHT (llama-hparams.h:20), which this router does not implement"
        ))),
    }
}

/// The attention's widths and its rotation (`:89-91`, `:186-207`).
fn attention(file: &impl TensorSource, n_embd: usize, rms_eps: f32) -> Result<AttnDims, LoadError> {
    let n_head = count(file, "attention.head_count")?;
    // `is_mla()` is both keys, not 0. The plain `key_length` and
    // `value_length` are the cached row's widths, never a head's.
    let mla = |name: &str| file.metadata_u64(&key(name)).unwrap_or(0) as usize;
    let k_head = mla("attention.key_length_mla");
    let v_head = mla("attention.value_length_mla");
    if k_head == 0 || v_head == 0 {
        return Err(no(format!(
            "`attention.key_length_mla` = {k_head} and `attention.value_length_mla` = {v_head}: \
             llama.cpp throws \"GLM_DSA architecture requires MLA\" unless both are set \
             (glm-dsa.cpp:89-91)"
        )));
    }
    let n_rot = file
        .metadata_u64(&key("rope.dimension_count"))
        .or_else(|| file.metadata_u64(&key("attention.key_length")))
        .unwrap_or((n_embd / n_head) as u64) as usize;
    if n_rot >= k_head {
        return Err(no(format!(
            "`attention.key_length_mla` ({k_head}) must exceed the rope width ({n_rot}): the \
             rest of a head is what `attn_k_b` reads (glm-dsa.cpp:186-187)"
        )));
    }
    if n_rot == 0 || !n_rot.is_multiple_of(2) {
        return Err(no(format!(
            "`rope.dimension_count` = {n_rot}: a rotation turns pairs of channels"
        )));
    }
    let theta = file
        .metadata_f32(&key("rope.freq_base"))
        .unwrap_or(10_000.0);
    let yarn = crate::mla_yarn::resolve_mla_yarn(
        file,
        GLM_DSA_ARCH,
        Some(crate::mla_yarn::YarnLogMul::NotRead),
        n_rot,
        k_head,
        theta,
    )?;
    if yarn.is_some() {
        return Err(no(format!(
            "`{}` = yarn: llama.cpp applies it to both rotations and to the attention's scale \
             (glm-dsa.cpp:202-207), and this engine has no RoPE scaling",
            key("rope.scaling.type")
        )));
    }
    Ok(AttnDims {
        n_embd,
        q_lora: count(file, "attention.q_lora_rank")?,
        kv_lora: count(file, "attention.kv_lora_rank")?,
        k_head,
        v_head,
        shape: LatentShape {
            n_head,
            kq_scale: 1.0 / (k_head as f32).sqrt(),
            rms_eps,
            rope: Some(HeadRope {
                n_rot,
                cfg: MlaRopeConfig {
                    theta,
                    layout: RopeLayout::Norm,
                },
            }),
        },
    })
}

/// `load_arch_hparams` (`:32-91`) after the common loader's reads of the
/// keys this graph uses.
pub fn read_hparams(file: &impl TensorSource) -> Result<Header, LoadError> {
    let n_all = req_u64(file, &key("block_count"))? as usize;
    let trunk = trunk_layers(file, GLM_DSA_ARCH, n_all)?;
    let n_layer = trunk.n_layers;
    let experts = crate::expert_counts::read_expert_counts(file, GLM_DSA_ARCH, n_all)?;
    let n_ctx_train = req_u64(file, &key("context_length"))?;
    let n_embd = count(file, "embedding_length")?;
    let rms_eps = req_f32(file, &key("attention.layer_norm_rms_epsilon"))?;
    let name = "expert_feed_forward_length";
    let n_ff_exp = read_u64_per_layer(file, &key(name), n_all)?
        .ok_or_else(|| LoadError::MissingHparam(key(name)))?;
    let n_expert_shared = count(file, "expert_shared_count")?;
    let opt = |name: &str| file.metadata_u64(&key(name)).unwrap_or(0) as usize;
    let n_dense = opt("leading_dense_block_count").min(n_layer);
    if n_dense < n_layer && experts.n_expert == 0 {
        return Err(no(format!(
            "layers {n_dense}..{n_layer} are routed (`leading_dense_block_count` = {n_dense}) \
             but `expert_count` is 0: llama.cpp throws \"n_expert must be > 0\" \
             (glm-dsa.cpp:143-145)"
        )));
    }
    let routing = Routing {
        n_expert_used: experts.uniform_used(GLM_DSA_ARCH)? as usize,
        gating: gating(file)?,
        weight_norm: file
            .metadata_bool(&key("expert_weights_norm"))
            .unwrap_or(false)
            .into(),
        // 0 and 1 both leave the weights as they are.
        scale: file
            .metadata_f32(&key("expert_weights_scale"))
            .unwrap_or(0.0),
        groups: (
            experts.n_expert_groups as usize,
            experts.n_group_used as usize,
        ),
    };
    let attn = attention(file, n_embd, rms_eps)?;
    let index = IndexDims {
        heads: count(file, "attention.indexer.head_count")?,
        head_dim: count(file, "attention.indexer.key_length")?,
        kept: count(file, "attention.indexer.top_k")?,
        // `hparams.f_norm_eps`, which no key of this architecture sets.
        k_norm_eps: 0.0,
        rope: attn.shape.rope,
        rotated: true,
        block: None,
    };
    if let Some(rope) = attn.shape.rope.filter(|r| r.n_rot > index.head_dim) {
        return Err(no(format!(
            "the rope width ({}) exceeds `attention.indexer.key_length` ({}); llama.cpp asserts \
             n_rot <= the indexer head (glm-dsa.cpp:197)",
            rope.n_rot, index.head_dim
        )));
    }
    if let Some(why) = index.unrotatable() {
        return Err(no(why));
    }
    Ok(Header {
        hp: MlaDsaHparams {
            arch: GLM_DSA_ARCH,
            name: "GLM-5.2",
            n_layer,
            n_embd,
            n_vocab: file
                .find_tensor("token_embd.weight")
                .and_then(|t| t.shape.get(1).copied())
                .unwrap_or(0) as usize,
            rms_eps,
            n_expert: experts.n_expert as usize,
        },
        own_indexer: own_indexers(file, n_layer, n_ctx_train)?,
        trunk,
        attn,
        index,
        n_dense,
        n_ff: opt("feed_forward_length"),
        n_ff_exp,
        n_expert_shared,
        routing,
    })
}

/// Reads a `glm-dsa` file into its engine.
pub fn load_glm_dsa_engine(file: &ShardedGguf) -> Result<MlaDsaEngine, LoadError> {
    crate::mla_dsa::engine::load(file, read_hparams(file)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loader::required::testing::Edited;
    use GgufValue::{Array, Bool, String as S, F32, U32};

    fn read_from(name: &str, edits: &[(&str, Option<GgufValue>)]) -> Result<Header, LoadError> {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
        let file = ShardedGguf::open(format!("{dir}/{name}.gguf")).unwrap();
        let edits = edits.iter().map(|(k, v)| (key(k), v.clone())).collect();
        read_hparams(&Edited { file: &file, edits })
    }

    /// The header the converter writes, with `edits`.
    fn read(edits: &[(&str, Option<GgufValue>)]) -> Result<Header, LoadError> {
        read_from("glm_dsa_tiny", edits)
    }

    fn refusal(edits: &[(&str, Option<GgufValue>)]) -> String {
        read(edits).expect_err("refused").to_string()
    }

    /// #660: the loader required `attention.qk_nope_head_dim` and
    /// `attention.qk_rope_head_dim`, names no converter writes. A head's
    /// widths come from the `_mla` keys and `rope.dimension_count`; the
    /// plain `key_length` and `value_length` are a cached row's.
    #[test]
    fn the_head_widths_come_from_the_mla_keys() {
        let h = read(&[]).expect("a converter-written file loads");
        let n_rot = h.attn.shape.rope.unwrap().n_rot;
        assert_eq!((h.attn.k_head - n_rot, n_rot, h.attn.v_head), (8, 4, 8));
        assert_eq!((h.index.head_dim, h.index.kept), (64, 64));
        assert_eq!(h.own_indexer, [true, false, true]);
        assert_eq!(h.n_dense, 1);
    }

    /// The HF names alone are what llama.cpp throws on.
    #[test]
    fn a_header_without_the_mla_keys_is_refused_as_llama_cpp_refuses_it() {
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

    /// `:37-38`, `:54-57`: `expert_weights_norm` (false),
    /// `expert_weights_scale` (0) and `expert_gating_func` (sigmoid). The
    /// names this loader once read are dead.
    #[test]
    fn routing_reads_llama_cpps_keys_with_llama_cpps_defaults() {
        let routing = |edits: &[(&str, Option<GgufValue>)]| read(edits).expect("loads").routing;
        let r = routing(&[
            ("expert_gating_func", None),
            ("expert_weights_norm", None),
            ("expert_weights_scale", None),
            ("expert_norm_topk_prob", Some(U32(1))),
            ("expert_routing_scale", Some(F32(7.0))),
        ]);
        assert_eq!(r.gating, GatingFunction::Sigmoid);
        assert_eq!((r.weight_norm, r.scale), (false.into(), 0.0));
        let r = routing(&[("expert_gating_func", Some(U32(1)))]);
        assert_eq!(r.gating, GatingFunction::Softmax);
        assert_eq!((r.weight_norm, r.scale), (true.into(), 2.5));
        let r = routing(&[("expert_gating_func", Some(U32(4)))]);
        assert_eq!(r.gating, GatingFunction::SqrtSoftplus);
        let err = refusal(&[("expert_gating_func", Some(U32(3)))]);
        assert!(err.contains("SOFTMAX_WEIGHT"), "{err}");
    }

    /// #658: the group filter's keys reach the router.
    #[test]
    fn the_expert_groups_reach_the_router() {
        let h = read(&[
            ("expert_group_count", Some(U32(2))),
            ("expert_group_used_count", Some(U32(1))),
        ]);
        assert_eq!(h.expect("loads").routing.groups, (2, 1));
    }

    #[test]
    fn the_required_keys_are_asked_for_by_name() {
        for name in [
            "attention.indexer.head_count",
            "attention.indexer.key_length",
            "attention.indexer.top_k",
            "expert_shared_count",
            "expert_feed_forward_length",
            "attention.layer_norm_rms_epsilon",
        ] {
            let err = refusal(&[(name, None)]);
            assert!(err.contains(&key(name)), "{name}: {err}");
        }
        // The spelling the loader once had is dead.
        let h = read(&[
            ("attention.indexer_n_heads", Some(U32(9))),
            ("attention.indexer.head_count", Some(U32(3))),
        ]);
        assert_eq!(h.expect("loads").index.heads, 3);
    }

    /// It defaulted an absent used count to 8, and routed a file top-8 that
    /// libllama aborts on (`llama-model.cpp:1446`).
    #[test]
    fn a_routed_file_without_a_used_count_is_refused() {
        let err = refusal(&[("expert_used_count", None)]);
        assert!(
            err.contains("'glm-dsa.expert_used_count' = 0") && err.contains("llama-model.cpp:1446"),
            "{err}"
        );
    }

    /// `:59-66`: which layers choose is the key's or the context's to say,
    /// never the tensors'.
    #[test]
    fn indexer_types_default_by_context_length_and_are_checked() {
        let types = "attention.indexer.types";
        let h = read(&[(types, None)]).expect("loads");
        assert_eq!(h.own_indexer, [true; 3]);
        let h = read(&[
            (types, None),
            ("context_length", Some(U32(1 << 20))),
            ("block_count", Some(U32(5))),
        ])
        .expect("loads");
        assert_eq!(h.own_indexer, [true, true, true, false, false]);
        let array = |v: &[bool]| Some(Array(v.iter().map(|&b| Bool(b)).collect()));
        let err = refusal(&[(types, array(&[true, false]))]);
        assert!(err.contains("wrong array length"), "{err}");
        let err = refusal(&[(types, array(&[false, true, true]))]);
        assert!(err.contains("glm-dsa.cpp:336"), "{err}");
    }

    /// Transcribed from the table.
    #[test]
    fn the_default_indexer_pattern_is_glm_5_2s_table() {
        let mut want = vec![true, true];
        for _ in 0..19 {
            want.extend([true, false, false, false]);
        }
        want.extend([false; 4]);
        let got: Vec<bool> = (0..want.len()).map(default_own_indexer).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn what_the_engine_does_not_have_is_refused_by_name() {
        let err = refusal(&[
            ("rope.scaling.type", Some(S("yarn".into()))),
            ("rope.scaling.factor", Some(F32(4.0))),
            ("rope.scaling.original_context_length", Some(U32(16))),
        ]);
        assert!(err.contains("glm-dsa.cpp:202-207"), "{err}");
        for (name, value, says) in [
            ("attention.indexer.key_length", 96, "power of two"),
            ("attention.indexer.key_length", 32, "power of two"),
            ("rope.dimension_count", 12, "must exceed the rope width"),
            ("rope.dimension_count", 3, "pairs of channels"),
            ("expert_count", 0, "n_expert must be > 0"),
        ] {
            let mut edits = vec![(name, Some(U32(value)))];
            if name == "expert_count" {
                edits.push(("expert_used_count", None));
            }
            let err = refusal(&edits);
            assert!(err.contains(says), "{name} = {value}: {err}");
        }
    }
}
