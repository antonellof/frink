//! `bailingmoe3` (Ling 3.0): `src/models/bailingmoe3.cpp` at the pin
//! (`447c7e64`), on the shared engine of latent attention
//! ([`crate::mla_dsa`]).
//!
//! What is its own there: Kimi's delta attention ([`crate::delta_attn`]) on
//! the layers whose `attention.head_count_kv` is 0, both of whose gates are
//! one matrix (`ssm_f_a`, `ssm_g_a`), with `ssm_a` stored positive and a decay
//! that always has a lower bound. The other layers are latent attention that
//! rotates neighbours, with a sigmoid for each head of its answer
//! (`attn_gate`). `swiglu_clamp_exp` and `swiglu_clamp_shexp` bound the
//! activations layer by layer, the second the dense layers' too, and the
//! shared expert's width may be a key.
//!
//! Refused by name: the vision variant, whose positions have sections, and
//! drafting with the MTP blocks, which a plain decode leaves alone.

use frink_gguf::{ShardedGguf, TensorSource};

use crate::act_layers::read_swiglu_clamps;
use crate::delta_attn::KdaGates;
use crate::loader::required::req_f32;
use crate::loader::LoadError;
use crate::mla_dsa::engine::{Header, MlaDsaEngine};
use crate::mla_dsa::header::{Family, Layers, Trunk};
use crate::mla_dsa::hybrid;
use crate::mla_dsa::load::GateWidth;

/// The architecture this file reads.
pub const BAILINGMOE3_ARCH: &str = "bailingmoe3";

pub const BAILINGMOE3: Family = Family {
    arch: BAILINGMOE3_ARCH,
    name: "Ling 3.0",
    source: "bailingmoe3.cpp",
    index: None,
    rotates: true,
    query_latent: false,
    learned_freqs: false,
    yarn: Err("no answer of llama.cpp holds a scaled rotation here yet"),
    weights_normed: false,
    gating_optional: false,
    bias_optional: false,
    shared_optional: false,
};

fn layers(file: &impl TensorSource, trunk: &Trunk) -> Result<Layers, LoadError> {
    let f = BAILINGMOE3;
    hybrid::refuse_tensors(&f, file, trunk.n_layer, &[hybrid::JOINT_QKV])?;
    // `GGML_ASSERT` on both (`:32-33`).
    if file.metadata_bool(&f.key("kda.safe_gate")) == Some(false) {
        return Err(f.no("`kda.safe_gate` = false: llama.cpp aborts on it"));
    }
    let bound = req_f32(file, &f.key("kda.gate_lower_bound"))?;
    if bound.is_nan() || bound >= 0.0 {
        return Err(f.no(format!(
            "`kda.gate_lower_bound` = {bound} is not below 0: llama.cpp aborts on it"
        )));
    }
    let a_dims = vec![1, trunk.attn.shape.n_head];
    let mut layers = hybrid::layers(f, file, trunk, a_dims, |mut hp| {
        hp.gate_lower_bound = Some(bound);
        hp.gates = KdaGates::Whole;
        hp
    })?;
    let q_lora = file.metadata_u64(&f.key("attention.q_lora_rank"));
    for attn in &mut layers.attn {
        attn.q_lora = q_lora.filter(|&n| n > 0).map(|n| n as usize);
        attn.gate = Some(GateWidth::Head);
    }
    Ok(layers)
}

/// `load_arch_hparams` (`:6-41`).
pub fn read_hparams(file: &impl TensorSource) -> Result<Header, LoadError> {
    let f = BAILINGMOE3;
    let sections = "rope.dimension_sections";
    if file.metadata(&f.key(sections)).is_some() {
        return Err(f.no(format!(
            "`{sections}`: the vision variant, whose positions have a height and a width; only \
             the text model is served"
        )));
    }
    let mut header = f.read(file, |trunk| layers(file, trunk))?;
    // Upstream every layer has the first one's (`n_ff_exp()`).
    if header.n_ff_exp.iter().any(|&w| w != header.n_ff_exp[0]) {
        return Err(f.no(
            "`expert_feed_forward_length` differs between layers, and bailingmoe3.cpp gives \
             every layer the first one's",
        ));
    }
    let shared = file.metadata_u64(&f.key("expert_shared_feed_forward_length"));
    if let Some(width) = shared.filter(|&n| n > 0) {
        header.n_ff_shexp.fill(width as usize);
    }
    if let Some(clamps) = read_swiglu_clamps(file, f.arch, &header.trunk)? {
        for (il, acts) in header.acts.iter_mut().enumerate() {
            *acts = [clamps.routed(il), clamps.dense(il)];
        }
    }
    Ok(header)
}

/// Reads a `bailingmoe3` file into its engine.
pub fn load_bailingmoe3_engine(file: &ShardedGguf) -> Result<MlaDsaEngine, LoadError> {
    crate::mla_dsa::engine::load(file, read_hparams(file)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loader::required::testing::Edited;
    use frink_gguf::GgufValue::{self, Array, Bool, F32, U32};
    use frink_moe::{ClampForm, GluAct};

    fn read_of(name: &str, edits: &[(&str, Option<GgufValue>)]) -> Result<Header, LoadError> {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
        let file = &ShardedGguf::open(format!("{dir}/{name}_tiny.gguf")).unwrap();
        let edits = edits.iter().map(|(k, v)| (BAILINGMOE3.key(k), v.clone()));
        let edits = edits.collect();
        read_hparams(&Edited { file, edits })
    }

    fn read(edits: &[(&str, Option<GgufValue>)]) -> Result<Header, LoadError> {
        read_of("bailingmoe3", edits)
    }

    #[test]
    fn the_header_is_bailingmoe3_cpps() {
        let h = read(&[]).expect("a converter-written file loads");
        let delta = h.delta.expect("a hybrid");
        assert_eq!(delta.at, [true, true, false, true, false]);
        assert_eq!(delta.hp.gates, KdaGates::Whole);
        assert_eq!(delta.hp.gate_lower_bound, Some(-2.0));
        let attn = &h.attn[2];
        assert_eq!((attn.q_lora, attn.gate), (Some(32), Some(GateWidth::Head)));
        assert_eq!(attn.shape.rope.as_ref().map(|r| r.n_rot), Some(32));
        assert_eq!((h.n_ff_exp[1], h.n_ff_shexp[1]), (32, 48));
        let at = |limit| match limit > 0.0 {
            true => GluAct::SwigluClamped {
                limit,
                form: ClampForm::AfterSilu,
            },
            false => GluAct::Swiglu,
        };
        let limits = [[0.0, 0.6], [0.5, 0.35], [0.0, 0.5], [0.3, 0.0], [0.4, 0.25]];
        assert_eq!(h.acts, limits.map(|l| l.map(at)));
    }

    /// The trunk ends before the MTP block, in the arrays too.
    #[test]
    fn what_a_file_may_leave_out_has_llama_cpps_defaults() {
        let h = read_of("bailingmoe3_open", &[]).expect("loads");
        assert_eq!((h.hp.n_layer, h.attn[0].q_lora), (4, None));
        assert_eq!(h.delta.unwrap().at, [false, true, false, false]);
        assert_eq!(h.n_ff_shexp[0], 2 * 32);
        assert_eq!(h.acts, [[GluAct::Swiglu; 2]; 4]);
        for zero in ["expert_shared_feed_forward_length", "attention.q_lora_rank"] {
            let h = read_of("bailingmoe3_open", &[(zero, Some(U32(0)))]).expect(zero);
            assert_eq!((h.n_ff_shexp[0], h.attn[0].q_lora), (64, None), "{zero}");
        }
    }

    #[test]
    fn what_is_not_served_is_refused_by_name() {
        let sections = Array([8, 4, 4, 0].map(U32).to_vec());
        let widths = Array([32, 32, 16, 32, 32].map(U32).to_vec());
        for (name, value, why) in [
            (
                "rope.dimension_sections",
                Some(sections),
                "the vision variant",
            ),
            ("kda.safe_gate", Some(Bool(false)), "aborts"),
            ("kda.gate_lower_bound", Some(F32(0.0)), "not below 0"),
            ("kda.gate_lower_bound", Some(F32(f32::NAN)), "not below 0"),
            ("kda.gate_lower_bound", None, ""),
            (
                "expert_feed_forward_length",
                Some(widths),
                "the first one's",
            ),
            ("expert_gating_func", None, ""),
            ("expert_shared_count", None, ""),
            ("kda.head_dim", None, ""),
            ("attention.kv_lora_rank", None, ""),
        ] {
            let err = read(&[(name, value)]).expect_err(name).to_string();
            assert!(err.contains(name) && err.contains(why), "{name}: {err}");
        }
    }
}
