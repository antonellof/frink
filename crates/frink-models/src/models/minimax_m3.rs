//! `minimax-m3` (MiniMax-M3): `src/models/minimax-m3.cpp` at the pin
//! (`447c7e64`), on the shared engine of [`crate::mla_dsa`].
//!
//! Pre-norm blocks of grouped-query attention whose K/V heads each choose
//! the blocks of the history they read ([`crate::mla_dsa::grouped`]), then a
//! feed-forward, dense on the first layers and routed with a shared expert
//! on the rest. Every feed-forward has gpt-oss's activation
//! ([`GluAct::SwigluOai`]).
//!
//! `attention.indexer.types` says which layers choose. Without it they are
//! the routed ones, and of the dense ones those with an `indexer.k_norm`
//! (`:28-35`).
//!
//! The released files have no MTP tensors (`:9`). Images
//! (`minimax_m3_merger`) and the DSpark draft are not served.

use frink_gguf::{ShardedGguf, TensorSource};
use frink_moe::GluAct;

use crate::layer_shapes::read_u64_trunk_layers;
use crate::loader::rope_scaling::unscaled_engine_refusal;
use crate::loader::LoadError;
use crate::mla_dsa::engine::{Header, MlaDsaEngine};
use crate::mla_dsa::grouped::{BlockRule, GroupedShape};
use crate::mla_dsa::header::Family;
use crate::mla_dsa::load::GroupedDims;
use crate::mla_dsa::{HeadRope, Pairing};

/// The architecture this file reads.
pub const MINIMAX_M3_ARCH: &str = "minimax-m3";

pub const MINIMAX_M3: Family = Family {
    arch: MINIMAX_M3_ARCH,
    name: "MiniMax-M3",
    source: "minimax-m3.cpp",
    index: None,
    rotates: true,
    query_latent: false,
    learned_freqs: false,
    yarn: Err("no converter writes a rope scaling for it"),
    weights_normed: false,
    gating_default: None,
    bias_optional: false,
    shared_optional: false,
};

/// The one value of a count a layer, which the graph takes for all of them.
fn uniform(name: &str, of: &[usize]) -> Result<usize, LoadError> {
    match of.iter().find(|&&n| n != of[0]) {
        Some(_) => Err(MINIMAX_M3.no(format!("`{name}` differs between layers"))),
        None => Ok(of[0]),
    }
}

/// The rotation of the first `rope.dimension_count` channels of a head
/// `head_dim` wide, and of an index key `index_dim` wide.
fn rope(
    file: &impl TensorSource,
    head_dim: usize,
    index_dim: usize,
) -> Result<HeadRope, LoadError> {
    let f = MINIMAX_M3;
    let name = f.key("rope.scaling.type");
    if let Some(kind) = file.metadata_str(&name).filter(|k| *k != "none") {
        return Err(f.no(format!(
            "`{name}` = {kind}: no converter writes a rope scaling for it"
        )));
    }
    if let Some(why) = unscaled_engine_refusal(file, f.arch, "the MiniMax-M3 engine") {
        return Err(f.no(why));
    }
    let name = f.key("rope.dimension_count");
    let n_rot = file.metadata_u64(&name).map_or(head_dim, |n| n as usize);
    if n_rot == 0 || !n_rot.is_multiple_of(2) || n_rot > head_dim.min(index_dim) {
        return Err(f.no(format!(
            "`{name}` = {n_rot}: the graph turns pairs of the first channels of a head \
             ({head_dim} wide) and of an index key ({index_dim} wide)"
        )));
    }
    let theta = file.metadata_f32(&f.key("rope.freq_base"));
    Ok(HeadRope::new(
        n_rot,
        theta.unwrap_or(10_000.0),
        Pairing::Neox,
        None,
    ))
}

/// The attention of every layer.
fn grouped(
    file: &impl TensorSource,
    header: &Header,
    heads: &[usize],
) -> Result<GroupedDims, LoadError> {
    let f = MINIMAX_M3;
    let count = |name: &str| f.count(file, name);
    let n_head = uniform("attention.head_count", heads)?;
    let name = f.key("attention.head_count_kv");
    let kv = read_u64_trunk_layers(file, &name, &header.trunk)?;
    let kv = kv.map_or_else(
        || heads.to_vec(),
        |kv| kv.iter().map(|&n| n as usize).collect(),
    );
    let n_head_kv = uniform("attention.head_count_kv", &kv)?;
    if n_head_kv == 0 || !n_head.is_multiple_of(n_head_kv) {
        return Err(f.no(format!(
            "`attention.head_count` = {n_head} is not a multiple of `{name}` = {n_head_kv}"
        )));
    }
    let width = |name: &str| {
        let said = file.metadata_u64(&f.key(name));
        said.map_or(header.hp.n_embd / n_head, |n| n as usize)
    };
    let head_dim = width("attention.key_length");
    let value = width("attention.value_length");
    if head_dim == 0 || head_dim != value {
        return Err(f.no(format!(
            "`attention.key_length` = {head_dim} and `attention.value_length` = {value}: \
             llama.cpp asserts that they are the same (minimax-m3.cpp:275)"
        )));
    }
    let index_heads = count("attention.indexer.head_count")?;
    if index_heads != n_head_kv {
        return Err(f.no(format!(
            "`attention.indexer.head_count` = {index_heads}, and there are {n_head_kv} K/V \
             heads: llama.cpp asserts one each (minimax-m3.cpp)"
        )));
    }
    let index_dim = count("attention.indexer.key_length")?;
    let rule = BlockRule {
        block: count("attention.indexer.block_size")?,
        kept: count("attention.indexer.top_k")?,
        local: count("attention.indexer.local_blocks")?,
    };
    if rule.kept < rule.local {
        return Err(f.no(format!(
            "`attention.indexer.top_k` = {} is less than `attention.indexer.local_blocks` = {}: \
             the last blocks all score the same, and which of them llama.cpp keeps is up to its \
             C++ library",
            rule.kept, rule.local
        )));
    }
    Ok(GroupedDims {
        shape: GroupedShape {
            n_head,
            n_head_kv,
            head_dim,
            rms_eps: header.hp.rms_eps,
            rope: rope(file, head_dim, index_dim)?,
        },
        rule,
        index_dim,
    })
}

/// `load_arch_hparams` (`:13-52`).
pub fn read_hparams(file: &impl TensorSource) -> Result<Header, LoadError> {
    let f = MINIMAX_M3;
    let (mut header, heads, _) = f.without_attention(file)?;
    f.one_expert_width(&header)?;
    let n_layer = header.hp.n_layer;
    let types = f.layer_flags(file, "attention.indexer.types", n_layer)?;
    header.own_indexer = types.unwrap_or_else(|| {
        let has = |il| file.find_tensor(&format!("blk.{il}.indexer.k_norm.weight"));
        let chooses = |il| il >= header.n_dense || has(il).is_some();
        (0..n_layer).map(chooses).collect()
    });
    header.grouped = Some(grouped(file, &header, &heads)?);
    header.acts = vec![[GluAct::SwigluOai; 2]; n_layer];
    Ok(header)
}

/// Reads a `minimax-m3` file into its engine.
pub fn load_minimax_m3_engine(file: &ShardedGguf) -> Result<MlaDsaEngine, LoadError> {
    crate::mla_dsa::engine::load(file, read_hparams(file)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loader::required::testing::Edited;
    use frink_gguf::GgufValue::{self, Array, Bool, String as Str, F32, U32};
    use frink_moe::GatingFunction;

    fn read_of(edits: &[(&str, Option<GgufValue>)]) -> Result<Header, LoadError> {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
        let file = &ShardedGguf::open(format!("{dir}/minimax_m3_tiny.gguf")).unwrap();
        let edits = edits.iter().map(|(k, v)| (MINIMAX_M3.key(k), v.clone()));
        let edits = edits.collect();
        read_hparams(&Edited { file, edits })
    }

    #[test]
    fn the_header_is_minimax_m3_cpps() {
        let h = read_of(&[]).expect("loads");
        let g = h.grouped.as_ref().expect("grouped");
        let (shape, rope) = (&g.shape, &g.shape.rope);
        assert!(shape.n_head_kv < shape.n_head);
        assert!(rope.n_rot < shape.head_dim && rope.n_rot < g.index_dim);
        assert_eq!((rope.pairs(), rope.cfg.theta), (Pairing::Neox, 5000.0));
        assert!(1 < g.rule.local && g.rule.local < g.rule.kept);
        assert_eq!(h.routing.gating, GatingFunction::Sigmoid);
        assert_eq!(h.routing.scale, 1.3);
        assert!(h.acts.iter().flatten().all(|a| *a == GluAct::SwigluOai));
        assert!(h.own_indexer.contains(&true) && h.own_indexer.contains(&false));
    }

    /// Of the file without the key, the routed layers and the dense ones that
    /// have the tensors.
    #[test]
    fn the_layers_that_choose_without_the_key() {
        let of = |types| read_of(&[("attention.indexer.types", types)]);
        let said = read_of(&[]).expect("loads").own_indexer;
        let h = of(None).expect("loads");
        for (il, own) in h.own_indexer.iter().enumerate() {
            assert_eq!(*own, il >= h.n_dense || said[il], "layer {il}");
        }
        let none = vec![Bool(false); said.len()];
        let none = of(Some(Array(none))).expect("loads").own_indexer;
        assert!(!none.contains(&true));
    }

    #[test]
    fn what_is_not_served_is_refused_by_name() {
        const BLOCKS: &str = "attention.indexer.block_size";
        const TOP_K: &str = "attention.indexer.top_k";
        const LOCAL: &str = "attention.indexer.local_blocks";
        for (name, value, why) in [
            (TOP_K, None, ""),
            (TOP_K, Some(U32(0)), "is 0"),
            (TOP_K, Some(U32(1)), "is less than"),
            (BLOCKS, None, ""),
            (BLOCKS, Some(U32(0)), "is 0"),
            (LOCAL, None, ""),
            (LOCAL, Some(U32(0)), "is 0"),
            (LOCAL, Some(U32(99)), "is less than"),
            ("attention.indexer.head_count", None, ""),
            ("attention.indexer.head_count", Some(U32(99)), "one each"),
            ("attention.indexer.key_length", None, ""),
            ("attention.indexer.key_length", Some(U32(2)), "index key"),
            ("attention.indexer.types", Some(Array(vec![])), "0 entries"),
            ("attention.value_length", Some(U32(2)), "the same"),
            ("attention.head_count_kv", Some(U32(0)), "multiple"),
            ("rope.dimension_count", Some(U32(3)), "pairs"),
            ("rope.scaling.type", Some(Str("yarn".into())), "yarn"),
            ("rope.scaling.factor", Some(F32(2.0)), "factor 2"),
            ("expert_gating_func", None, ""),
            ("expert_shared_count", None, ""),
            ("expert_shared_count", Some(U32(0)), "is 0"),
            ("context_length", None, ""),
        ] {
            let err = read_of(&[(name, value)]).expect_err(name).to_string();
            let named = err.contains(name) || ["factor 2", "index key"].contains(&why);
            assert!(named && err.contains(why), "{name}: {err}");
        }
    }
}
