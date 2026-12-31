//! `mistral-large4` (Mistral Large 4): `src/models/mistral-large4.cpp` at
//! the pin (`447c7e64`), on the shared engine of latent attention with an
//! indexer ([`crate::mla_dsa`]).
//!
//! What is its own:
//!
//! - the queries are made of the layer's input by `attn_q`, without a query
//!   latent, and each head's is multiplied by a gain that grows with the
//!   logarithm of the position (`:236-245,345`). The indexer's queries have
//!   a norm of their own and such a gain too (`:280-290`);
//! - some layers rotate nothing. There the whole head goes through
//!   `attn_k_b`, and a row keeps the width of the others' (`:247-252`);
//! - a layer may read the rows of an earlier one (`:36-42,349-352`);
//! - the rotated pairs have learned divisors, the same for every layer and
//!   the indexers (`:90,173-180`), and YaRN no magnitude (`:223-224`);
//! - the logits are capped by a `tanh` (`:472-476`), and a router has no
//!   `exp_probs_b` (`:444`).

use frink_gguf::{ShardedGguf, TensorSource};

use crate::layer_shapes::read_u64_per_layer;
use crate::loader::LoadError;
use crate::mla_dsa::engine::{Header, MlaDsaEngine};
use crate::mla_dsa::header::{Family, IndexKind, KeyEps, Layers, Trunk, Turned};
use crate::mla_dsa::Pairing;
use crate::mla_yarn::YarnLogMul;

/// The architecture this file reads.
pub const MISTRAL_LARGE4_ARCH: &str = "mistral-large4";

pub const MISTRAL_LARGE4: Family = Family {
    arch: MISTRAL_LARGE4_ARCH,
    name: "Mistral Large 4",
    source: "mistral-large4.cpp",
    index: Some(IndexKind {
        pairs: Pairing::Norm,
        turned: Turned::First,
        eps: KeyEps::Read { default: None },
        hadamard: true,
        optional: false,
    }),
    rotates: true,
    weights_normed: false,
    query_latent: false,
    learned_freqs: true,
    yarn: Ok(YarnLogMul::Unscaled),
    gating_default: None,
    bias_optional: true,
    shared_optional: false,
};

/// The layer whose rows each layer reads, its own by default (`:36-42`).
fn row_sources(
    file: &impl TensorSource,
    n_layer: usize,
    turns: &[bool],
) -> Result<Vec<Option<usize>>, LoadError> {
    let f = MISTRAL_LARGE4;
    let name = f.key("attention.kv_source_map");
    let Some(from) = read_u64_per_layer(file, &name, n_layer)? else {
        return Ok(vec![None; n_layer]);
    };
    let one = |il: usize| {
        let source = from[il] as usize;
        if source == il {
            return Ok(None);
        }
        let why = match () {
            _ if source > il => "which comes after it",
            _ if from[source] as usize != source => "which has no rows of its own",
            _ if turns[source] != turns[il] => "and only one of the two rotates",
            _ => return Ok(Some(source)),
        };
        Err(f.no(format!(
            "`{name}`: layer {il} reads the rows of layer {source}, {why}; llama.cpp throws \
             \"invalid KV source layer\" (mistral-large4.cpp:38-42)"
        )))
    };
    (0..n_layer).map(one).collect()
}

/// What sets the layers apart (`:28-42`).
fn layers(file: &impl TensorSource, trunk: &Trunk) -> Result<Layers, LoadError> {
    let f = MISTRAL_LARGE4;
    let flags = |name: &str| {
        let flags = f.layer_flags(file, name, trunk.n_layer)?;
        Ok::<_, LoadError>(flags.unwrap_or(vec![true; trunk.n_layer]))
    };
    let own_indexer = flags("attention.indexer.types")?;
    if own_indexer.first() == Some(&false) {
        return Err(f.no(format!(
            "`{}` gives layer 0 no indexer: llama.cpp throws \"the first layer must have a full \
             indexer\" (mistral-large4.cpp:32-34)",
            f.key("attention.indexer.types")
        )));
    }
    let turns = flags("attention.rope_pattern")?;
    let rows_from = row_sources(file, trunk.n_layer, &turns)?;
    let mut layers = Layers::alike(f, trunk, own_indexer)?;
    for ((of, turns), rows_from) in layers.attn.iter_mut().zip(turns).zip(rows_from) {
        of.ssmax = true;
        of.shape.rows_from = rows_from;
        if !turns {
            of.shape.blank = of.shape.rope.take().map_or(0, |r| r.n_rot);
        }
    }
    Ok(layers)
}

/// The first `exp_probs_b` of a file, which this graph has no use for.
fn router_bias(file: &impl TensorSource, n_layer: usize) -> Option<String> {
    let mut names = (0..n_layer).map(|il| format!("blk.{il}.exp_probs_b.bias"));
    names.find(|name| file.find_tensor(name).is_some())
}

/// `load_arch_hparams` (`:6-61`).
pub fn read_hparams(file: &impl TensorSource) -> Result<Header, LoadError> {
    let f = MISTRAL_LARGE4;
    let mut header = f.read(file, |trunk| layers(file, trunk))?;
    if let Some(name) = router_bias(file, header.hp.n_layer) {
        return Err(f.no(format!(
            "`{name}`: the graph reads no such tensor (mistral-large4.cpp:444), and llama.cpp \
             refuses a file with one it does not read"
        )));
    }
    let cap = file.metadata_f32(&f.key("final_logit_softcapping"));
    // An odd function of an odd function: the sign makes no difference.
    header.hp.logit_cap = cap.map(f32::abs).filter(|&cap| cap != 0.0);
    Ok(header)
}

/// Reads a `mistral-large4` file into its engine.
pub fn load_mistral_large4_engine(file: &ShardedGguf) -> Result<MlaDsaEngine, LoadError> {
    crate::mla_dsa::engine::load(file, read_hparams(file)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loader::required::testing::Edited;
    use crate::mla_dsa::load::AttnDims;
    use frink_gguf::GgufValue::{self, Array, Bool, F32, U32};

    fn read(edits: &[(&str, Option<GgufValue>)]) -> Result<Header, LoadError> {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
        let file = ShardedGguf::open(format!("{dir}/mistral_large4_tiny.gguf")).unwrap();
        let edits = edits
            .iter()
            .map(|(k, v)| (MISTRAL_LARGE4.key(k), v.clone()));
        let edits = edits.collect();
        read_hparams(&Edited { file: &file, edits })
    }

    fn refusal(name: &str, value: GgufValue) -> String {
        read(&[(name, Some(value))]).expect_err(name).to_string()
    }

    /// A layer that rotates nothing keeps the row's width, with the
    /// channels the others rotate blank.
    #[test]
    fn a_layer_is_what_its_place_in_the_three_lists_says() {
        let h = read(&[]).expect("a converter-written file loads");
        let row =
            |a: &AttnDims| a.kv_lora + a.shape.blank + a.shape.rope.as_ref().map_or(0, |r| r.n_rot);
        assert!(h.attn.iter().all(|a| row(a) == row(&h.attn[0])));
        let still: Vec<_> = h.attn.iter().map(|a| a.shape.rope.is_none()).collect();
        assert!(still.contains(&true) && still.contains(&false));
        assert!(h.own_indexer[0] && h.own_indexer.contains(&false));
        let sources: Vec<_> = h.attn.iter().filter_map(|a| a.shape.rows_from).collect();
        assert!(!sources.is_empty());
        for a in &h.attn {
            assert!(a.ssmax && a.q_lora.is_none());
            // No magnitude of YaRN's in the scores (`:223-224`).
            assert_eq!(a.shape.kq_scale, 1.0 / (a.k_head as f32).sqrt());
        }
        assert_eq!(h.hp.logit_cap, Some(1.5));
    }

    /// llama.cpp reads the three lists and the cap where they are there
    /// (`:27-42,56`).
    #[test]
    fn what_a_file_leaves_out_has_llama_cpps_default() {
        let h = read(&[
            ("attention.indexer.types", None),
            ("attention.rope_pattern", None),
            ("attention.kv_source_map", None),
            ("final_logit_softcapping", None),
        ])
        .expect("loads");
        assert!(h.own_indexer.iter().all(|&own| own));
        for a in &h.attn {
            assert!(a.shape.rope.is_some() && a.shape.rows_from.is_none());
            assert_eq!(a.shape.blank, 0);
        }
        assert_eq!(h.hp.logit_cap, None);
        let zero = read(&[("final_logit_softcapping", Some(F32(0.0)))]);
        assert_eq!(zero.expect("loads").hp.logit_cap, None);
    }

    #[test]
    fn a_row_source_llama_cpp_throws_on_is_refused_with_its_reason() {
        let n = read(&[]).expect("loads").hp.n_layer as u32;
        let map = |il: usize, source: u32| {
            let mut from: Vec<u32> = (0..n).collect();
            from[il] = source;
            from
        };
        let all_turn = ("attention.rope_pattern", None);
        let err = |from: Vec<u32>| {
            let from = Array(from.into_iter().map(U32).collect());
            let edits = [("attention.kv_source_map", Some(from)), all_turn.clone()];
            read(&edits).expect_err("refused").to_string()
        };
        assert!(err(map(1, 2)).contains("comes after it"));
        let mut chain = map(1, 0);
        chain[2] = 1;
        assert!(err(chain).contains("no rows of its own"));
        let turns = |il: u32| Bool(il != 1);
        let edits = [
            (
                "attention.kv_source_map",
                Some(Array(map(1, 0).into_iter().map(U32).collect())),
            ),
            (
                "attention.rope_pattern",
                Some(Array((0..n).map(turns).collect())),
            ),
        ];
        let err = read(&edits).expect_err("refused").to_string();
        assert!(err.contains("only one of the two rotates"), "{err}");
    }

    #[test]
    fn what_the_graph_has_no_place_for_is_refused_by_name() {
        let n = read(&[]).expect("loads").hp.n_layer as u32;
        let types = Array((0..n).map(|il| Bool(il != 0)).collect());
        let err = refusal("attention.indexer.types", types);
        assert!(err.contains("gives layer 0 no indexer"), "{err}");
        for name in ["attention.indexer.top_k", "attention.kv_lora_rank"] {
            let err = read(&[(name, None)]).expect_err(name).to_string();
            assert!(err.contains(&MISTRAL_LARGE4.key(name)), "{name}: {err}");
        }
    }

    /// The graph hands the router no bias (`:444`), so a file with one
    /// would be answered as if it had none.
    #[test]
    fn a_router_bias_is_refused() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
        let file = ShardedGguf::open(format!("{dir}/deepseek32_tiny.gguf")).unwrap();
        assert!(router_bias(&file, 9).is_some());
        let own = ShardedGguf::open(format!("{dir}/mistral_large4_tiny.gguf")).unwrap();
        assert!(router_bias(&own, 9).is_none());
    }
}
