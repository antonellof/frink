//! `deepseek32` (DeepSeek-V3.2): `src/models/deepseek32.cpp` at the pin
//! (`447c7e64`), on the shared engine of latent attention with an indexer
//! ([`crate::mla_dsa`]).
//!
//! What is its own beside `glm-dsa`: every layer has an indexer; an
//! indexer head rotates its channels in split halves where an attention
//! head turns neighbours (the default of `get_rope_params_indexer`,
//! `llama-model.cpp:3047`); the index key's LayerNorm has an epsilon of
//! 1e-6 (`:9`); `expert_gating_func` is required (`:32`); and YaRN, on both
//! rotations and squared into the attention's scale (`:231-241`), with
//! `yarn_log_multiplier` divided by 0.1 (`:34-38`).

use frink_gguf::{ShardedGguf, TensorSource};

use crate::loader::LoadError;
use crate::mla_dsa::engine::{Header, MlaDsaEngine};
use crate::mla_dsa::header::{Family, IndexKind, KeyEps, Layers, Turned};
use crate::mla_dsa::Pairing;
use crate::mla_yarn::YarnLogMul;

/// The architecture this file reads.
pub const DEEPSEEK32_ARCH: &str = "deepseek32";

pub const DEEPSEEK32: Family = Family {
    arch: DEEPSEEK32_ARCH,
    name: "DeepSeek-V3.2",
    source: "deepseek32.cpp",
    index: Some(IndexKind {
        pairs: Pairing::Neox,
        turned: Turned::First,
        eps: KeyEps::Fixed(1e-6),
        hadamard: true,
        optional: false,
    }),
    rotates: true,
    weights_normed: false,
    query_latent: true,
    learned_freqs: false,
    yarn: Ok(YarnLogMul::Read {
        deepseek2_mscale_rule: false,
    }),
    gating_default: None,
    bias_optional: true,
    shared_optional: false,
};

pub fn read_hparams(file: &impl TensorSource) -> Result<Header, LoadError> {
    DEEPSEEK32.read(file, |trunk| {
        Layers::alike(DEEPSEEK32, trunk, vec![true; trunk.n_layer])
    })
}

/// Reads a `deepseek32` file into its engine.
pub fn load_deepseek32_engine(file: &ShardedGguf) -> Result<MlaDsaEngine, LoadError> {
    crate::mla_dsa::engine::load(file, read_hparams(file)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loader::required::testing::Edited;
    use frink_gguf::GgufValue::{self, F32, U32};

    fn read(edits: &[(&str, Option<GgufValue>)]) -> Result<Header, LoadError> {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
        let file = ShardedGguf::open(format!("{dir}/deepseek32_tiny.gguf")).unwrap();
        let edits = edits.iter().map(|(k, v)| (DEEPSEEK32.key(k), v.clone()));
        let edits = edits.collect();
        read_hparams(&Edited { file: &file, edits })
    }

    /// The mark the shared reader leaves on this architecture's numbers.
    #[test]
    fn the_header_is_deepseek32_cpps() {
        let h = read(&[]).expect("a converter-written file loads");
        assert_eq!(h.own_indexer, vec![true; h.hp.n_layer]);
        let index = h.index.unwrap();
        assert_eq!(index.k_norm_eps, 1e-6);
        let (attn, index) = (h.attn[0].shape.rope.clone().unwrap(), index.rope.unwrap());
        assert_eq!(
            (attn.pairs(), index.pairs()),
            (Pairing::Norm, Pairing::Neox)
        );
        assert_eq!(attn.scaling, index.scaling);
        // 0.1 * 0.8 as the converter writes it: `rope_yarn_log_mul` is 0.8.
        let ln = 4f32.ln();
        let yarn = attn.scaling.expect("the file scales");
        let org = (1.0 + 0.1 * ln) / (1.0 + 0.08 * ln);
        assert!((yarn.pe_magnitude - org).abs() < 1e-6, "{yarn:?}");
        let want = (org * (1.0 + 0.08 * ln)).powi(2) / (h.attn[0].k_head as f32).sqrt();
        assert!((h.attn[0].shape.kq_scale - want).abs() < 1e-6);
    }

    #[test]
    fn what_deepseek32_cpp_requires_is_asked_for_by_name() {
        for name in [
            "expert_gating_func",
            "expert_shared_count",
            "expert_feed_forward_length",
            "attention.q_lora_rank",
            "attention.kv_lora_rank",
            "attention.indexer.head_count",
            "attention.indexer.key_length",
            "attention.indexer.top_k",
        ] {
            let err = read(&[(name, None)]).expect_err(name).to_string();
            assert!(err.contains(&DEEPSEEK32.key(name)), "{name}: {err}");
        }
        let refusal = |name, value| read(&[(name, Some(value))]).expect_err(name).to_string();
        let err = refusal("expert_gating_func", U32(0));
        assert!(err.contains("names no gating function"), "{err}");
        let err = refusal("attention.key_length_mla", U32(0));
        assert!(
            err.contains("DEEPSEEK32 architecture requires MLA"),
            "{err}"
        );
        let err = refusal("rope.scaling.yarn_ext_factor", F32(0.0));
        assert!(err.contains("yarn_ext_factor"), "{err}");
    }
}
