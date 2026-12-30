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

use crate::loader::LoadError;
use crate::mla_dsa::engine::{Header, MlaDsaEngine};
use crate::mla_dsa::header::{Family, Layers, Trunk};
use crate::mla_dsa::Pairing;

/// The architecture this file reads.
pub const GLM_DSA_ARCH: &str = "glm-dsa";

pub const GLM_DSA: Family = Family {
    arch: GLM_DSA_ARCH,
    name: "GLM-5.2",
    source: "glm-dsa.cpp",
    index_pairs: Pairing::Norm,
    k_norm_eps: 0.0,
    yarn: Err(
        "llama.cpp applies it to both rotations and to the attention's scale \
         (glm-dsa.cpp:202-207), and no golden holds that for this architecture yet",
    ),
    gating_optional: true,
    bias_optional: true,
};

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
    &Trunk {
        n_layer,
        n_ctx_train,
        ..
    }: &Trunk,
) -> Result<Vec<bool>, LoadError> {
    let no = |why: String| GLM_DSA.no(why);
    let name = GLM_DSA.key("attention.indexer.types");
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

/// `load_arch_hparams` (`:32-91`).
pub fn read_hparams(file: &impl TensorSource) -> Result<Header, LoadError> {
    GLM_DSA.read(file, |trunk| {
        Layers::alike(GLM_DSA, trunk, own_indexers(file, trunk)?)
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
    use frink_moe::GatingFunction;
    use GgufValue::{Array, Bool, String as S, F32, U32};

    fn read_from(name: &str, edits: &[(&str, Option<GgufValue>)]) -> Result<Header, LoadError> {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
        let file = ShardedGguf::open(format!("{dir}/{name}.gguf")).unwrap();
        let edits = edits
            .iter()
            .map(|(k, v)| (GLM_DSA.key(k), v.clone()))
            .collect();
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
        let n_rot = h.attn[0].shape.rope.as_ref().unwrap().n_rot;
        assert_eq!(
            (h.attn[0].k_head - n_rot, n_rot, h.attn[0].v_head),
            (8, 4, 8)
        );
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
            err.contains("GLM_DSA architecture requires MLA") && err.contains("glm-dsa.cpp"),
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
            assert!(err.contains(&GLM_DSA.key(name)), "{name}: {err}");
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
