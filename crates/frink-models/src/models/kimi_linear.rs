//! `kimi-linear` (Kimi Linear 48B A3B): `src/models/kimi-linear.cpp` at the
//! pin (`447c7e64`), on the shared engine of latent attention
//! ([`crate::mla_dsa`]).
//!
//! What is its own there: most layers are Kimi's delta attention
//! ([`crate::delta_attn`]), those whose `attention.head_count_kv` is 0
//! (`:16-19`), with a decay that has no lower bound and `Q` and `K` normed
//! with the header's epsilon. The others are latent attention without an
//! indexer, whose queries come straight from the layer's input, and nothing
//! has a rotation: the last `rope.dimension_count` channels of a head and of
//! a row meet as they are. The experts' weights are normed whatever
//! `expert_weights_norm` says, and no key of `rope.scaling` is read.

use frink_gguf::{ShardedGguf, TensorSource};

use crate::delta_attn::KdaHparams;
use crate::layer_shapes::read_u64_trunk_layers;
use crate::loader::LoadError;
use crate::mla_dsa::engine::{Header, MlaDsaEngine};
use crate::mla_dsa::header::{Family, Layers, Trunk};
use crate::mla_dsa::mixer::DeltaLayers;
use crate::mla_dsa::Pairing;
use crate::mtp_blocks::trunk_layers;

/// The architecture this file reads.
pub const KIMI_LINEAR_ARCH: &str = "kimi-linear";

pub const KIMI_LINEAR: Family = Family {
    arch: KIMI_LINEAR_ARCH,
    name: "Kimi Linear",
    source: "kimi-linear.cpp",
    index_pairs: Pairing::Norm,
    k_norm_eps: None,
    indexed: false,
    rotates: false,
    query_latent: false,
    learned_freqs: false,
    yarn: Err("nothing is rotated"),
    weights_normed: true,
    gating_optional: false,
    bias_optional: false,
};

/// Which layers are delta attention (`:16-19`).
fn delta_layers(file: &impl TensorSource, n_layer: usize) -> Result<Vec<bool>, LoadError> {
    let f = KIMI_LINEAR;
    let name = f.key("attention.head_count_kv");
    let kv = read_u64_trunk_layers(file, &name, &trunk_layers(file, f.arch, n_layer)?)?
        .ok_or_else(|| LoadError::MissingHparam(name.clone()))?;
    if let Some(n) = kv.iter().find(|&&n| n > 1) {
        return Err(f.no(format!(
            "`{name}` holds {n}: a layer is delta attention (0) or caches one row a position (1)"
        )));
    }
    if !(kv.contains(&0) && kv.contains(&1)) {
        return Err(f.no(format!(
            "`{name}` gives every layer the same kind: llama.cpp aborts on it, building the \
             inputs of a history that no layer has"
        )));
    }
    Ok(kv.iter().map(|&n| n == 0).collect())
}

/// Tensors llama.cpp's loader takes and this engine does not.
fn refuse_other_layouts(file: &impl TensorSource, n_layer: usize) -> Result<(), LoadError> {
    let others = [
        (
            "attn_qkv",
            "a delta attention layer's Q, K and V in one tensor; only separate `attn_q`, \
             `attn_k` and `attn_v` are served",
        ),
        (
            "attn_kv_b",
            "the layout of files older than the cache of latents, in which `attn_k_b` and \
             `attn_v_b` are one tensor",
        ),
        (
            "attn_q_a_norm",
            "a query latent, which the loader takes and the graph never reads \
             (kimi-linear.cpp:120-124, :403)",
        ),
    ];
    for (il, (name, why)) in (0..n_layer).flat_map(|il| others.map(|o| (il, o))) {
        let name = format!("blk.{il}.{name}.weight");
        if file.find_tensor(&name).is_some() {
            return Err(KIMI_LINEAR.no(format!("`{name}`: {why}")));
        }
    }
    Ok(())
}

fn layers(file: &impl TensorSource, trunk: &Trunk) -> Result<Layers, LoadError> {
    let f = KIMI_LINEAR;
    refuse_other_layouts(file, trunk.n_layer)?;
    let shape = &trunk.attn.shape;
    let row = trunk.attn.kv_lora + shape.tail();
    let cached = f.count(file, "attention.key_length")?;
    if cached != row {
        return Err(f.no(format!(
            "`attention.key_length` = {cached} is not {row}, `attention.kv_lora_rank` and \
             `rope.dimension_count` together, the width of a cached row"
        )));
    }
    let hp = KdaHparams {
        d_conv: f.count(file, "ssm.conv_kernel")?,
        head_dim: f.count(file, "kda.head_dim")?,
        gate_lower_bound: None,
        rms_eps: shape.rms_eps,
        // Of `f_norm_rms_eps` too (`:345`).
        l2_eps: shape.rms_eps,
    };
    if hp.d_conv < 2 {
        return Err(f.no("`ssm.conv_kernel` = 1 leaves the convolution no history"));
    }
    Ok(Layers {
        delta: Some(DeltaLayers {
            hp,
            a_dims: vec![1, shape.n_head],
            at: delta_layers(file, trunk.n_layer)?,
        }),
        ..Layers::alike(f, trunk, vec![false; trunk.n_layer])?
    })
}

pub fn read_hparams(file: &impl TensorSource) -> Result<Header, LoadError> {
    KIMI_LINEAR.read(file, |trunk| layers(file, trunk))
}

/// Reads a `kimi-linear` file into its engine.
pub fn load_kimi_linear_engine(file: &ShardedGguf) -> Result<MlaDsaEngine, LoadError> {
    crate::mla_dsa::engine::load(file, read_hparams(file)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loader::required::testing::Edited;
    use frink_gguf::GgufValue::{self, Array, Bool, String as Str, F32, U32};
    use frink_gguf::{GgufError, MmapHandle, TensorInfo};

    fn fixture() -> ShardedGguf {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
        ShardedGguf::open(format!("{dir}/kimi_linear_tiny.gguf")).unwrap()
    }

    fn read(edits: &[(&str, Option<GgufValue>)]) -> Result<Header, LoadError> {
        let edits = edits.iter().map(|(k, v)| (KIMI_LINEAR.key(k), v.clone()));
        let edits = edits.collect();
        let file = &fixture();
        read_hparams(&Edited { file, edits })
    }

    #[test]
    fn the_header_is_kimi_linear_cpps() {
        let h = read(&[]).expect("a converter-written file loads");
        let delta = h.delta.expect("a hybrid");
        assert_eq!(delta.at, [true, true, false, true, false]);
        assert_eq!((delta.hp.rms_eps, delta.hp.l2_eps), (1e-3, 1e-3));
        assert_eq!(delta.hp.gate_lower_bound, None);
        let shape = &h.attn[2].shape;
        assert!(shape.rope.is_none() && h.index.is_none());
        assert_eq!((h.attn[2].k_head, shape.unturned), (48, 32));
        assert_eq!(shape.kq_scale, 1.0 / 48f32.sqrt());
        assert_eq!(h.attn[2].q_lora, None);
    }

    /// Keys the graph never reads change nothing, whatever they say.
    #[test]
    fn dead_keys_are_dead() {
        let dead = [
            ("expert_weights_norm", Bool(false)),
            ("rope.scaling.type", Str("yarn".into())),
            ("rope.scaling.factor", F32(4.0)),
            ("kda.gate_lower_bound", F32(-1.0)),
        ]
        .map(|(k, v)| (k, Some(v)));
        let (plain, edited) = (read(&[]).unwrap(), read(&dead).expect("loads"));
        assert_eq!(plain.delta, edited.delta);
        assert_eq!(
            format!("{:?}", plain.routing),
            format!("{:?}", edited.routing)
        );
        assert_eq!(format!("{:?}", plain.attn), format!("{:?}", edited.attn));
    }

    #[test]
    fn what_kimi_linear_cpp_requires_is_asked_for_by_name() {
        for name in [
            "attention.layer_norm_rms_epsilon",
            "attention.key_length_mla",
            "attention.value_length_mla",
            "attention.kv_lora_rank",
            "attention.head_count_kv",
            "attention.key_length",
            "ssm.conv_kernel",
            "kda.head_dim",
            "expert_feed_forward_length",
            "expert_shared_count",
            "expert_gating_func",
        ] {
            let err = read(&[(name, None)]).expect_err(name).to_string();
            assert!(err.contains(name), "{name}: {err}");
        }
        let refusal = |name, value| read(&[(name, Some(value))]).expect_err(name).to_string();
        let err = refusal("ssm.conv_kernel", U32(1));
        assert!(err.contains("no history"), "{err}");
        let err = refusal("attention.key_length", U32(64));
        assert!(err.contains("is not 96"), "{err}");
        let four = Array([0, 0, 4, 0, 4].map(U32).to_vec());
        let err = refusal("attention.head_count_kv", four);
        assert!(err.contains("holds 4"), "{err}");
        for all in [0, 1] {
            let err = refusal("attention.head_count_kv", U32(all));
            assert!(err.contains("the same kind"), "{err}");
        }
    }

    /// The file, with one tensor more.
    struct With<'a>(&'a ShardedGguf, &'a str);

    impl TensorSource for With<'_> {
        fn metadata(&self, key: &str) -> Option<&GgufValue> {
            TensorSource::metadata(self.0, key)
        }
        fn find_tensor(&self, name: &str) -> Option<&TensorInfo> {
            let name = if name == self.1 {
                "output.weight"
            } else {
                name
            };
            TensorSource::find_tensor(self.0, name)
        }
        fn tensor_bytes(&self, name: &str) -> Result<&[u8], GgufError> {
            TensorSource::tensor_bytes(self.0, name)
        }
        fn tensor_mapped_range(
            &self,
            name: &str,
        ) -> Result<(std::sync::Arc<MmapHandle>, std::ops::Range<usize>), GgufError> {
            TensorSource::tensor_mapped_range(self.0, name)
        }
    }

    #[test]
    fn a_layout_that_is_not_served_is_refused_by_its_tensor() {
        for (name, why) in [
            ("blk.1.attn_qkv.weight", "Q, K and V in one tensor"),
            ("blk.2.attn_kv_b.weight", "older than the cache of latents"),
            ("blk.4.attn_q_a_norm.weight", "the graph never reads"),
        ] {
            let err = read_hparams(&With(&fixture(), name)).expect_err(name);
            let err = err.to_string();
            assert!(err.contains(name) && err.contains(why), "{err}");
        }
    }
}
