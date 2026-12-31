//! `kimi-k31` (Kimi K3.1): `src/models/kimi-k31.cpp` at the pin
//! (`447c7e64`), on the shared engine of latent attention
//! ([`crate::mla_dsa`]).
//!
//! It is Kimi K3 ([`crate::models::kimi_k3`]) with an indexer on the latent
//! attention: a token reads the `attention.indexer.top_k` positions that
//! score highest. The index queries are made of the query latent, which is
//! therefore required, and neither they nor the index keys are rotated. A
//! layer that `attention.indexer.types` gives no indexer reads what the
//! latent layer before it kept.

use frink_gguf::{ShardedGguf, TensorSource};

use super::kimi_k3::{self, KIMI_K3};
use crate::loader::LoadError;
use crate::mla_dsa::engine::{Header, MlaDsaEngine};
use crate::mla_dsa::header::{Family, IndexKind, KeyEps, Layers, Trunk, Turned};
use crate::mla_dsa::Pairing;

/// The architecture this file reads.
pub const KIMI_K31_ARCH: &str = "kimi-k31";

pub const KIMI_K31: Family = Family {
    arch: KIMI_K31_ARCH,
    name: "Kimi K3.1",
    source: "kimi-k31.cpp",
    index: Some(IndexKind {
        pairs: Pairing::Norm,
        turned: Turned::First,
        // `:47-48`.
        eps: KeyEps::Read {
            default: Some(1e-5),
        },
        hadamard: false,
        optional: false,
    }),
    ..KIMI_K3
};

fn layers(file: &impl TensorSource, trunk: &Trunk) -> Result<Layers, LoadError> {
    const TYPES: &str = "attention.indexer.types";
    let f = KIMI_K31;
    let mut layers = kimi_k3::layers(f, file, trunk)?;
    let own = f.layer_flags(file, TYPES, trunk.n_layer)?;
    let own = own.unwrap_or(vec![true; trunk.n_layer]);
    let delta = layers.delta.iter().flat_map(|d| &d.at);
    // What the flag says of a delta layer is not read (`:200`).
    layers.own_indexer = own.iter().zip(delta).map(|(&own, &d)| own && !d).collect();
    let is_latent = |il: &usize| layers.delta.as_ref().is_some_and(|d| !d.at[*il]);
    let latent: Vec<usize> = (0..trunk.n_layer).filter(is_latent).collect();
    if let Some(il) = latent.iter().find(|&&il| layers.attn[il].q_lora.is_none()) {
        return Err(f.no(format!(
            "layer {il} has no `attn_q_a_norm`, the latent its index queries are made of: \
             llama.cpp aborts on it (kimi-k31.cpp:535)"
        )));
    }
    if let Some(il) = latent.first().filter(|&&il| !layers.own_indexer[il]) {
        return Err(f.no(format!(
            "`{}` gives layer {il} no indexer, and no latent layer before it has kept anything: \
             llama.cpp aborts on it (kimi-k31.cpp:616)",
            f.key(TYPES)
        )));
    }
    Ok(layers)
}

/// `load_arch_hparams` (`:15-65`).
pub fn read_hparams(file: &impl TensorSource) -> Result<Header, LoadError> {
    kimi_k3::read_with(KIMI_K31, file, |trunk| layers(file, trunk))
}

/// Reads a `kimi-k31` file into its engine.
pub fn load_kimi_k31_engine(file: &ShardedGguf) -> Result<MlaDsaEngine, LoadError> {
    crate::mla_dsa::engine::load(file, read_hparams(file)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loader::required::testing::Edited;
    use frink_gguf::GgufValue::{self, Array, Bool, U32};

    fn read_of(name: &str, edits: &[(&str, Option<GgufValue>)]) -> Result<Header, LoadError> {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
        let file = &ShardedGguf::open(format!("{dir}/{name}_tiny.gguf")).unwrap();
        let edits = edits.iter().map(|(k, v)| (KIMI_K31.key(k), v.clone()));
        let edits = edits.collect();
        read_hparams(&Edited { file, edits })
    }

    fn read(edits: &[(&str, Option<GgufValue>)]) -> Result<Header, LoadError> {
        read_of("kimi_k31", edits)
    }

    #[test]
    fn the_header_is_kimi_k3s_and_an_index() {
        let h = read(&[]).expect("a converter-written file loads");
        assert_eq!(h.own_indexer, [false, false, true, false, true]);
        let index = h.index.expect("an index");
        assert_eq!((index.heads, index.head_dim, index.kept), (12, 128, 3));
        assert_eq!(index.k_norm_eps, 1e-3);
        assert!(index.rope.is_none() && !index.rotated);
        assert_eq!((h.expert_latent, h.residual_block), (Some(16), Some(2)));
    }

    /// The flag says true of the delta layers in this file, and the
    /// epsilon is not in it.
    #[test]
    fn a_layer_without_an_index_reads_the_one_before() {
        let h = read_of("kimi_k31_shared", &[]).expect("loads");
        assert_eq!(h.own_indexer, [false, true, false, false, true]);
        assert_eq!(h.index.unwrap().k_norm_eps, 1e-5);
        let h = read_of("kimi_k31_shared", &[("attention.indexer.types", None)]);
        let own = h.expect("loads").own_indexer;
        assert_eq!(own, [false, true, false, true, true]);
    }

    #[test]
    fn what_kimi_k31_cpp_aborts_on_is_refused_by_name() {
        let first = [true, true, false, true, true].map(Bool).to_vec();
        for (name, value) in [
            ("attention.indexer.types", Some(Array(first))),
            ("attention.indexer.types", Some(Bool(false))),
            ("attention.indexer.top_k", Some(U32(0))),
            ("attention.indexer.top_k", None),
            ("attention.indexer.head_count", None),
            ("attention.indexer.key_length", None),
        ] {
            let err = read(&[(name, value)]).expect_err(name).to_string();
            assert!(err.contains(name), "{name}: {err}");
        }
        // Kimi K3's file without a query latent, read as this one's.
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
        let file = &ShardedGguf::open(format!("{dir}/kimi_k3_open_tiny.gguf")).unwrap();
        let keys = file.metadata_keys().filter_map(|key| {
            let name = key.strip_prefix("kimi-k3.")?;
            Some((KIMI_K31.key(name), file.metadata(key).cloned()))
        });
        let mut edits: Vec<_> = keys.collect();
        for key in ["head_count", "key_length", "top_k"] {
            edits.push((
                KIMI_K31.key(&format!("attention.indexer.{key}")),
                Some(U32(3)),
            ));
        }
        let err = read_hparams(&Edited { file, edits }).expect_err("no query latent");
        assert!(err.to_string().contains("attn_q_a_norm"), "{err}");
    }
}
