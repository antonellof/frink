//! `hy_v4` (Hy4): `src/models/hy-v4.cpp` at the pin (`447c7e64`), on the
//! shared engine of latent attention ([`crate::mla_dsa`]).
//!
//! What is its own there: residual streams that never mix
//! ([`crate::mla_dsa::streams::Apart`]) and end in a sum by learned weights,
//! a sink for every attention head, and a sigmoid for every channel of the
//! heads' answers. A file may have no indexer at all: then every layer reads
//! the whole history. With one, an indexer head is laid out as an attention
//! head is, its last channels rotated, and the graph skips the Hadamard
//! rotation of the keys (`:411-412`).
//!
//! `swiglu_clamp_exp` bounds the routed experts alone, before the SiLU;
//! `swiglu_clamp_shexp` is never read (`:35-37`).

use frink_gguf::{ShardedGguf, TensorSource};
use frink_moe::GluAct;

use crate::act_layers::read_swiglu_clamps;
use crate::loader::required::req_f32;
use crate::loader::LoadError;
use crate::mla_dsa::engine::{Header, MlaDsaEngine};
use crate::mla_dsa::header::{Family, IndexKind, KeyEps, Layers, Trunk, Turned};
use crate::mla_dsa::load::GateWidth;
use crate::mla_dsa::streams::{GateDims, StreamDims};
use crate::mla_dsa::Pairing;

/// The architecture this file reads.
pub const HY_V4_ARCH: &str = "hy_v4";

pub const HY_V4: Family = Family {
    arch: HY_V4_ARCH,
    name: "Hy4",
    source: "hy-v4.cpp",
    index: Some(IndexKind {
        pairs: Pairing::Norm,
        turned: Turned::Last,
        eps: KeyEps::Rms,
        hadamard: false,
        optional: true,
    }),
    rotates: true,
    query_latent: true,
    learned_freqs: false,
    yarn: Err("no answer of llama.cpp holds a scaled rotation here yet"),
    weights_normed: false,
    gating_default: None,
    bias_optional: true,
    shared_optional: false,
};

/// `attention.indexer.types` (`:51-61`), whose slots are 0 without the key.
/// No layer has an indexer where the file has none.
fn own_indexers(file: &impl TensorSource, n_layer: usize) -> Result<Vec<bool>, LoadError> {
    const TYPES: &str = "attention.indexer.types";
    let f = HY_V4;
    let own = match f.indexers(file) {
        None => vec![false; n_layer],
        Some(_) => {
            let own = f.layer_flags(file, TYPES, n_layer)?;
            let own = own.unwrap_or_else(|| vec![false; n_layer]);
            if own.first() == Some(&false) {
                return Err(f.no(format!(
                    "layer 0 has no indexer of its own (`{}`): there is no earlier one whose \
                     choice it could read, and llama.cpp throws (hy-v4.cpp:58-60)",
                    f.key(TYPES)
                )));
            }
            own
        }
    };
    let by = format!("`{}` and `attention.indexer.top_k`", f.key(TYPES));
    f.no_stray_indexer(file, &own, &by)?;
    Ok(own)
}

fn layers(file: &impl TensorSource, trunk: &Trunk) -> Result<Layers, LoadError> {
    let mut layers = Layers::alike(HY_V4, trunk, own_indexers(file, trunk.n_layer)?)?;
    for attn in &mut layers.attn {
        attn.gate = Some(GateWidth::Channel);
        attn.sinks = true;
    }
    Ok(layers)
}

/// `hyper_connection.*`, all three required. `fused`: [`StreamDims::Apart`].
pub(super) fn streams(
    f: Family,
    file: &impl TensorSource,
    fused: bool,
) -> Result<StreamDims, LoadError> {
    let gates = GateDims {
        count: f.count(file, "hyper_connection.count")?,
        eps: req_f32(file, &f.key("hyper_connection.epsilon"))?,
        magnitude: req_f32(file, &f.key("hyper_connection.magnitude"))?,
    };
    Ok(StreamDims::Apart { gates, fused })
}

/// The routed experts' clamp, where `swiglu_clamp_exp` has one.
pub(super) fn clamp_experts(
    f: Family,
    file: &impl TensorSource,
    header: &mut Header,
) -> Result<(), LoadError> {
    if let Some(clamps) = read_swiglu_clamps(file, f.arch, &header.trunk)? {
        for (il, acts) in header.acts.iter_mut().enumerate() {
            *acts = [clamps.routed(il), GluAct::Swiglu];
        }
    }
    Ok(())
}

/// `load_arch_hparams` (`:23-68`).
pub fn read_hparams(file: &impl TensorSource) -> Result<Header, LoadError> {
    let f = HY_V4;
    let mut header = f.read(file, |trunk| layers(file, trunk))?;
    f.one_expert_width(&header)?;
    clamp_experts(f, file, &mut header)?;
    header.streams = Some(streams(f, file, false)?);
    Ok(header)
}

/// Reads an `hy_v4` file into its engine.
pub fn load_hy_v4_engine(file: &ShardedGguf) -> Result<MlaDsaEngine, LoadError> {
    crate::mla_dsa::engine::load(file, read_hparams(file)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loader::required::testing::Edited;
    use frink_gguf::GgufValue::{self, Array, Bool, String as Text, F32, U32};
    use frink_moe::{ClampForm, GatingFunction};

    fn read_of(name: &str, edits: &[(&str, Option<GgufValue>)]) -> Result<Header, LoadError> {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
        let file = &ShardedGguf::open(format!("{dir}/{name}_tiny.gguf")).unwrap();
        let edits = edits.iter().map(|(k, v)| (HY_V4.key(k), v.clone()));
        let edits = edits.collect();
        read_hparams(&Edited { file, edits })
    }

    #[test]
    fn the_header_is_hy_v4_cpps() {
        let h = read_of("hy_v4", &[]).expect("a converter-written file loads");
        let streams = GateDims {
            count: 3,
            eps: 0.05,
            magnitude: 1.7,
        };
        let (gates, fused) = (streams, false);
        assert_eq!(h.streams, Some(StreamDims::Apart { gates, fused }));
        assert_eq!(h.own_indexer, [true, false, true, false, false]);
        let index = h.index.expect("an indexer");
        let rope = index.rope.expect("rotated");
        assert_eq!((rope.n_rot, index.rope_from, index.head_dim), (32, 96, 128));
        assert_eq!(rope.pairs(), Pairing::Norm);
        // The model's RMS epsilon, not a key of its own.
        assert_eq!((index.k_norm_eps, index.rotated), (1e-3, false));
        for a in &h.attn {
            assert_eq!((a.sinks, a.gate), (true, Some(GateWidth::Channel)));
            assert_eq!(a.q_lora, Some(32));
        }
        let clamped = |limit| GluAct::SwigluClamped {
            limit,
            form: ClampForm::BeforeSilu,
        };
        // `swiglu_clamp_shexp` is in the file and is never read.
        let want = [
            clamped(0.3),
            clamped(0.3),
            GluAct::Swiglu,
            clamped(0.5),
            clamped(0.2),
        ];
        assert_eq!(h.acts, want.map(|routed| [routed, GluAct::Swiglu]));
        assert_eq!((h.n_ff_exp[1], h.n_ff_shexp[1]), (32, 64));
        assert_eq!(h.routing.gating, GatingFunction::Sigmoid);
    }

    /// `top_k` alone says whether there are indexers: the other keys are
    /// then not read.
    #[test]
    fn a_file_may_have_no_indexer() {
        let zero = [
            ("attention.indexer.top_k", Some(U32(0))),
            ("attention.indexer.types", Some(U32(7))),
        ];
        for (name, edits) in [("hy_v4_full", &[][..]), ("hy_v4_full", &zero)] {
            let h = read_of(name, edits).expect("loads");
            assert!(h.index.is_none());
            assert!(h.own_indexer.iter().all(|own| !own));
        }
    }

    #[test]
    fn what_is_not_served_is_refused_by_name() {
        let widths = Array([32, 32, 16, 32, 32].map(U32).to_vec());
        let types = |own: [bool; 5]| Some(Array(own.map(Bool).to_vec()));
        const TYPES: &str = "attention.indexer.types";
        for (name, value, why) in [
            ("hyper_connection.count", None, ""),
            ("hyper_connection.count", Some(U32(0)), "is 0"),
            ("hyper_connection.epsilon", None, ""),
            ("hyper_connection.magnitude", None, ""),
            (
                "expert_feed_forward_length",
                Some(widths),
                "the first one's",
            ),
            ("expert_gating_func", None, ""),
            ("expert_gating_func", Some(U32(0)), "no gating function"),
            ("attention.key_length_mla", None, "requires MLA"),
            // Exactly as wide as the rotation, which leaves none before it.
            (
                "attention.indexer.key_length",
                Some(U32(32)),
                "n_rot < the indexer head",
            ),
            ("attention.indexer.head_count", None, ""),
            (TYPES, None, "no earlier one"),
            (
                TYPES,
                types([false, true, true, false, false]),
                "no earlier one",
            ),
            (
                TYPES,
                types([true, false, false, false, false]),
                "blk.2.indexer",
            ),
            // The tensors are there and the key says no layer reads them.
            ("attention.indexer.top_k", Some(U32(0)), "blk.0.indexer"),
            (
                "rope.scaling.type",
                Some(Text("yarn".into())),
                "a scaled rotation",
            ),
        ] {
            let mut edits = vec![(name, value)];
            if why == "a scaled rotation" {
                edits.push(("rope.scaling.factor", Some(F32(4.0))));
                edits.push(("rope.scaling.original_context_length", Some(U32(128))));
            }
            let err = read_of("hy_v4", &edits).expect_err(name).to_string();
            assert!(err.contains(name) && err.contains(why), "{name}: {err}");
        }
    }
}
