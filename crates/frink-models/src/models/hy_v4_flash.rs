//! `hy_v4_flash` (Hy4 Flash): `src/models/hy-v4-flash.cpp` at the pin
//! (`447c7e64`), on the shared engine of latent attention
//! ([`crate::mla_dsa`]).
//!
//! It is Hy4 ([`crate::models::hy_v4`]) with two kinds of layer over one
//! latent geometry. One reads a sliding window, with heads and a rope base
//! of its own; the other always has an indexer, whose keys stand for blocks
//! of `attention.indexer.kpool` positions
//! ([`crate::mla_dsa::index::Projected`]). Beside that a norm follows every
//! attention and feed-forward, and the routed experts may work at a width of
//! their own (`expert_latent_length`).
//!
//! `attention.indexer.top_k` counts positions, those of a token's own block
//! among them: `top_k / kpool - 1` finished blocks are kept.
//!
//! `rope.dimension_sections` splits the rotation between the axes of an
//! image. A text token stands at the same place on each, which leaves the
//! rotation of a file without the key. The MTP block a converter writes after
//! the trunk is skipped, as in llama.cpp (`:235-238`).
//!
//! A file may have the Engram n-gram memory ([`crate::engram`]), which writes
//! into the streams before a layer's attention reads them.

use frink_gguf::{ShardedGguf, TensorSource};

use super::hy_v4::{clamp_experts, streams, HY_V4};
use crate::engram::load::{engram_header, Kind};
use crate::engram::Dead;
use crate::layer_shapes::read_u64_per_layer;
use crate::loader::LoadError;
use crate::mla_dsa::engine::{Header, MlaDsaEngine};
use crate::mla_dsa::header::{Family, IndexKind, KeyEps, Layers, Trunk, Turned};
use crate::mla_dsa::load::{GateWidth, IndexDims, PoolDims};
use crate::mla_dsa::Pairing;
use crate::mrope::{declares_mrope, read_sections};

/// The architecture this file reads.
pub const HY_V4_FLASH_ARCH: &str = "hy_v4_flash";

pub const HY_V4_FLASH: Family = Family {
    arch: HY_V4_FLASH_ARCH,
    name: "Hy4 Flash",
    source: "hy-v4-flash.cpp",
    index: Some(IndexKind {
        pairs: Pairing::Norm,
        turned: Turned::Last,
        eps: KeyEps::Rms,
        hadamard: false,
        optional: false,
    }),
    ..HY_V4
};

/// Its Engram (`:155-199,348-391,508-563`).
const ENGRAM: Kind = Kind {
    arch: HY_V4_FLASH_ARCH,
    dead: Dead::Alone,
    max_multipliers: None,
    scaled: true,
};

/// The two kinds of layer (`:69-160`).
fn layers(file: &impl TensorSource, trunk: &Trunk) -> Result<Layers, LoadError> {
    const TYPES: &str = "attention.indexer.types";
    let f = HY_V4_FLASH;
    let slides = f.flag_array(file, "attention.sliding_window_pattern", trunk.n_layer)?;
    if !slides.contains(&true) {
        return Err(f.no(format!(
            "`{}` gives no layer a window: llama.cpp throws (hy-v4-flash.cpp:130-132)",
            f.key("attention.sliding_window_pattern")
        )));
    }
    let own_indexer = f.layer_flags(file, TYPES, trunk.n_layer)?;
    let own_indexer = own_indexer.unwrap_or_else(|| vec![false; trunk.n_layer]);
    if !own_indexer.contains(&true) {
        return Err(f.no(format!(
            "`{}` gives no layer an indexer: llama.cpp throws (hy-v4-flash.cpp:98-99)",
            f.key(TYPES)
        )));
    }
    let mut full = trunk.attn.clone();
    full.gate = Some(GateWidth::Channel);
    full.sinks = true;
    for (name, width) in [
        ("attention.key_length_mla_swa", full.k_head),
        ("attention.value_length_mla_swa", full.v_head),
    ] {
        let name = f.key(name);
        let said = file.metadata_u64(&name).unwrap_or(0);
        if said != 0 && said != width as u64 {
            return Err(f.no(format!(
                "`{name}` = {said}: the layers with a window have the others' heads, {width} \
                 wide (hy-v4-flash.cpp:136-150)"
            )));
        }
    }
    let windowed = f.windowed(file, full.clone())?;
    let layers = Layers::windowed_or_indexed(f, trunk, [full, windowed], &slides, own_indexer)?;
    f.no_stray_indexer(file, &layers.own_indexer, &format!("`{}`", f.key(TYPES)))?;
    Ok(layers)
}

/// `index`, whose `kept` is `attention.indexer.top_k`, over blocks
/// (`:103-112`).
fn pooled(file: &impl TensorSource, index: IndexDims) -> Result<IndexDims, LoadError> {
    let f = HY_V4_FLASH;
    let (top_k, block) = (index.kept, f.count(file, "attention.indexer.kpool")?);
    let tail = f.key("attention.indexer.kpool_select_tail");
    if !file.metadata_bool(&tail).unwrap_or(false) {
        return Err(f.no(format!(
            "`{tail}` is not true: a token would not read the block it is in, itself included. \
             The converter always writes true (hy_v4_flash.py:316)"
        )));
    }
    if block < 2 || !top_k.is_multiple_of(block) || top_k / block < 2 {
        return Err(f.no(format!(
            "`{}` = {top_k} and `{}` = {block}: llama.cpp takes blocks of at least 2 and room \
             for at least two of them (hy-v4-flash.cpp:101-109)",
            f.key("attention.indexer.top_k"),
            f.key("attention.indexer.kpool")
        )));
    }
    Ok(IndexDims {
        kept: top_k / block - 1,
        k_norm_bias: false,
        pool: Some(PoolDims {
            block,
            projected: true,
        }),
        ..index
    })
}

/// `rope.dimension_sections` (`:75-81`): what llama.cpp throws on. A text
/// token stands at one position on all four streams (`:28-31`), so its
/// rotation is that of a file without them.
fn check_sections(file: &impl TensorSource, n_rot: usize) -> Result<(), LoadError> {
    let f = HY_V4_FLASH;
    let sections = read_sections(file, f.arch).map_err(|why| f.no(why))?;
    let sum: u64 = sections.iter().flatten().map(|&s| u64::from(s)).sum();
    if declares_mrope(file, f.arch) && 2 * sum != n_rot as u64 {
        return Err(f.no(format!(
            "`{}` = {sections:?} must sum to half the rope width ({n_rot})",
            f.key("rope.dimension_sections")
        )));
    }
    Ok(())
}

/// `load_arch_hparams` (`:46-219`).
pub fn read_hparams(file: &impl TensorSource) -> Result<Header, LoadError> {
    let f = HY_V4_FLASH;
    let mut header = f.read(file, |trunk| layers(file, trunk))?;
    f.one_expert_width(&header)?;
    let name = f.key("attention.head_count_kv");
    let kv = read_u64_per_layer(file, &name, header.trunk.block_count)?;
    if kv.is_none_or(|kv| kv[..header.hp.n_layer].iter().any(|&n| n != 1)) {
        return Err(f.no(format!(
            "`{name}` must be 1 for every layer, a latent a position (hy-v4-flash.cpp:153-159)"
        )));
    }
    let index = header.index.take().map(|index| pooled(file, index));
    header.index = index.transpose()?;
    let rope = header.attn[0].shape.rope.as_ref();
    check_sections(file, rope.map_or(0, |r| r.n_rot))?;
    clamp_experts(f, file, &mut header)?;
    header.streams = Some(streams(f, file, true)?);
    let latent = file.metadata_u64(&f.key("expert_latent_length"));
    header.expert_latent = latent.filter(|&n| n > 0).map(|n| n as usize);
    header.post_norms = true;
    header.engram = engram_header(file, ENGRAM, header.hp.n_layer)?;
    Ok(header)
}

/// Reads an `hy_v4_flash` file into its engine.
pub fn load_hy_v4_flash_engine(file: &ShardedGguf) -> Result<MlaDsaEngine, LoadError> {
    crate::mla_dsa::engine::load(file, read_hparams(file)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loader::required::testing::Edited;
    use frink_gguf::GgufValue::{self, Array, Bool, F32, I32, U32};
    use frink_moe::{ClampForm, GluAct};

    type Edit<'a> = (&'a str, Option<GgufValue>);

    fn read_of(name: &str, edits: &[Edit]) -> Result<Header, LoadError> {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
        let file = &ShardedGguf::open(format!("{dir}/{name}_tiny.gguf")).unwrap();
        let edits = edits.iter().map(|(k, v)| (HY_V4_FLASH.key(k), v.clone()));
        let edits = edits.collect();
        read_hparams(&Edited { file, edits })
    }

    #[test]
    fn the_header_is_hy_v4_flash_cpps() {
        // With the MTP block and the sections the trunk is the same.
        for name in ["hy_v4_flash", "hy_v4_flash_vl"] {
            let h = read_of(name, &[]).expect("a converter-written file loads");
            assert_eq!(h.hp.n_layer, 3, "{name}");
            assert_eq!(h.own_indexer, [false, true, true]);
            for (a, own) in h.attn.iter().zip(&h.own_indexer) {
                let rope = a.shape.rope.as_ref().expect("rotated");
                let got = (a.shape.n_head, a.shape.window, rope.cfg.theta);
                let want = match own {
                    true => (4, None, 10_000.0),
                    false => (6, Some(7), 500.0),
                };
                assert_eq!(got, want);
                assert_eq!((a.sinks, a.gate), (true, Some(GateWidth::Channel)));
            }
            let index = h.index.expect("an indexer");
            let pool = PoolDims {
                block: 3,
                projected: true,
            };
            // 9 positions are 3 blocks, one of them a token's own.
            assert_eq!((index.kept, index.pool), (2, Some(pool)));
            assert_eq!((index.k_norm_eps, index.k_norm_bias), (1e-3, false));
            assert_eq!((index.rope_from, index.head_dim), (96, 128));
            assert_eq!((h.expert_latent, h.post_norms), (Some(24), true));
            let clamped = GluAct::SwigluClamped {
                limit: 0.5,
                form: ClampForm::BeforeSilu,
            };
            assert_eq!(h.acts[1], [clamped, GluAct::Swiglu]);
        }
        let plain = read_of("hy_v4_flash_plain", &[]).expect("loads");
        assert_eq!((plain.expert_latent, plain.n_dense), (None, 0));
    }

    #[test]
    fn what_is_not_served_is_refused_by_name() {
        let flags = |of: [bool; 3]| Some(Array(of.map(Bool).to_vec()));
        let ints = |of: &[i32]| Some(Array(of.iter().map(|&n| I32(n)).collect()));
        const TYPES: &str = "attention.indexer.types";
        const SLIDES: &str = "attention.sliding_window_pattern";
        const SECTIONS: &str = "rope.dimension_sections";
        const TOP_K: &str = "attention.indexer.top_k";
        const KPOOL: &str = "attention.indexer.kpool";
        const TAIL: &str = "attention.indexer.kpool_select_tail";
        for (name, value, why) in [
            // One that says it has Engram, and nothing of it.
            ("ple.layers", ints(&[1]), "ple.ngram_size"),
            ("attention.sliding_window", None, ""),
            ("rope.freq_base_swa", None, ""),
            (SLIDES, None, ""),
            (SLIDES, flags([false; 3]), "no layer a window"),
            (TYPES, None, "no layer an indexer"),
            (TYPES, flags([false; 3]), "no layer an indexer"),
            (
                TYPES,
                flags([true, true, true]),
                "layer 0 has a window and an indexer",
            ),
            (TYPES, flags([false, true, false]), "layer 2 has neither"),
            (TOP_K, None, ""),
            (TOP_K, Some(U32(10)), "blocks of at least 2"),
            // Room for a token's own block alone.
            (TOP_K, Some(U32(3)), "at least two of them"),
            (KPOOL, None, ""),
            (KPOOL, Some(U32(1)), "blocks of at least 2"),
            (TAIL, None, "is not true"),
            (TAIL, Some(Bool(false)), "is not true"),
            ("attention.indexer.key_length", Some(U32(32)), "n_rot <"),
            ("attention.key_length_mla_swa", Some(U32(40)), "48 wide"),
            ("attention.value_length_mla_swa", Some(U32(8)), "12 wide"),
            ("attention.key_length_swa", Some(U32(80)), "have 96"),
            ("attention.head_count_kv", Some(U32(4)), "must be 1"),
            ("attention.head_count_kv", None, "must be 1"),
            ("hyper_connection.count", None, ""),
            ("expert_gating_func", None, ""),
            (SECTIONS, ints(&[4, 6, 5, 0]), "half the rope width"),
            (SECTIONS, ints(&[8, 8]), "expected 4"),
        ] {
            let err = read_of("hy_v4_flash", &[(name, value)]);
            let err = err.expect_err(name).to_string();
            let named = [TYPES, "ple.layers"].contains(&name) || err.contains(name);
            assert!(named && err.contains(why), "{name}: {err}");
        }
    }

    /// Nine multipliers, which DeepSeek-V4.1 has no room for, and as many
    /// columns as upstream has room for, but not one head more.
    #[test]
    fn engrams_limits_are_hy_v4_flash_cpps() {
        let u64s = |of: Vec<u64>| Some(Array(of.into_iter().map(GgufValue::U64).collect()));
        let header = |heads: u32| {
            // Three layers, two orders each.
            let columns = 6 * u64::from(heads);
            read_of(
                "hy_v4_flash_engram",
                &[
                    ("ple.layers", Some(Array([0, 1, 2].map(U32).to_vec()))),
                    ("ple.heads_per_ngram", Some(U32(heads))),
                    ("ple.layer_multipliers", u64s((1..=9).collect())),
                    (
                        "ple.head_offsets",
                        u64s((0..columns).map(|i| 2 * i).collect()),
                    ),
                    ("ple.head_vocab_sizes", u64s(vec![2; columns as usize])),
                ],
            )
        };
        let engram = header(10).expect("loads").engram.expect("Engram");
        assert_eq!(engram.layers, [0, 1, 2]);
        let err = header(11).expect_err("66 columns").to_string();
        assert!(err.contains("room for 64"), "{err}");
    }

    /// What says nothing is no reason to refuse.
    #[test]
    fn keys_that_change_nothing_are_taken() {
        let ints = |of: &[i32]| Some(Array(of.iter().map(|&n| I32(n)).collect()));
        for (name, value) in [
            ("ple.layers", ints(&[])),
            // `use_mrope()` is false: the sum is not looked at.
            ("rope.dimension_sections", ints(&[0, 3, 0, 0])),
            ("attention.key_length_mla_swa", Some(U32(48))),
            ("expert_latent_length", Some(U32(0))),
            ("rope.freq_base_swa", Some(F32(10_000.0))),
        ] {
            read_of("hy_v4_flash", &[(name, value)]).expect(name);
        }
    }
}
