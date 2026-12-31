//! `kimi-k3` (Kimi K3): `src/models/kimi-k3.cpp` at the pin (`447c7e64`), on
//! the shared engine of latent attention ([`crate::mla_dsa`]).
//!
//! It is Kimi Linear ([`crate::models::kimi_linear`]) and five things more,
//! which the file lists itself: attention over the residual
//! ([`crate::mla_dsa::residual`]), routed experts in a latent of their own
//! ([`crate::routed_batch::Latent`]), SiTU for SwiGLU everywhere, a sigmoid
//! on every channel the latent attention answers, and an output gate of the
//! delta attention that is one matrix. The decay has a bound where
//! `kda.gate_lower_bound` is set, and the experts' weights are normed where
//! `expert_weights_norm` says so. Nothing is rotated.
//!
//! A directory with the published checkpoint does not come here: `frink
//! run-kimi` and the server read it with [`crate::kimi_loader`].

use frink_gguf::{ShardedGguf, TensorSource};
use frink_moe::GluAct;

use crate::delta_attn::KdaGates;
use crate::loader::required::{req_f32, req_u64};
use crate::loader::LoadError;
use crate::mla_dsa::engine::{Header, MlaDsaEngine};
use crate::mla_dsa::header::{Family, Layers, Trunk};
use crate::mla_dsa::hybrid;
use crate::mla_dsa::load::GateWidth;

/// The architecture this file reads.
pub const KIMI_K3_ARCH: &str = "kimi-k3";

pub const KIMI_K3: Family = Family {
    arch: KIMI_K3_ARCH,
    name: "Kimi K3",
    source: "kimi-k3.cpp",
    index: None,
    rotates: false,
    // Where a layer has the tensors.
    query_latent: false,
    learned_freqs: false,
    yarn: Err("nothing is rotated"),
    weights_normed: false,
    gating_optional: false,
    bias_optional: false,
    shared_optional: false,
};

/// The layers of Kimi K3, and of Kimi K3.1 as `f`.
pub(super) fn layers(
    f: Family,
    file: &impl TensorSource,
    trunk: &Trunk,
) -> Result<Layers, LoadError> {
    let others = [hybrid::JOINT_QKV, hybrid::JOINT_KV_B];
    hybrid::refuse_tensors(&f, file, trunk.n_layer, &others)?;
    // `kda_gate_lower_bound > -INFINITY` (`:390`).
    let bound = file.metadata_f32(&f.key("kda.gate_lower_bound"));
    let bound = bound.filter(|&b| b > f32::NEG_INFINITY);
    let a_dims = vec![trunk.attn.shape.n_head];
    let mut layers = hybrid::layers(f, file, trunk, a_dims, |mut hp| {
        hp.gate_lower_bound = bound;
        hp.gates = KdaGates::WholeOutput;
        hp
    })?;
    for (il, attn) in layers.attn.iter_mut().enumerate() {
        let has = |name: &str| file.find_tensor(&format!("blk.{il}.{name}.weight"));
        if has("attn_q_a_norm").is_some() {
            attn.q_lora = Some(f.count(file, "attention.q_lora_rank")?);
        }
        attn.gate = has("attn_gate").map(|_| GateWidth::Channel);
    }
    Ok(layers)
}

/// `load_arch_hparams` (`:15-57`).
pub fn read_hparams(file: &impl TensorSource) -> Result<Header, LoadError> {
    read_with(KIMI_K3, file, |trunk| layers(KIMI_K3, file, trunk))
}

/// The keys `f` has like Kimi K3, over its own `layers`.
pub(super) fn read_with(
    f: Family,
    file: &impl TensorSource,
    layers: impl FnOnce(&Trunk) -> Result<Layers, LoadError>,
) -> Result<Header, LoadError> {
    let mut header = f.read(file, layers)?;
    let beta = req_f32(file, &f.key("activation.situ_beta"))?;
    let linear_beta = req_f32(file, &f.key("activation.situ_linear_beta"))?;
    if beta == 0.0 || !beta.is_finite() || !linear_beta.is_finite() {
        return Err(f.no(format!(
            "`activation.situ_beta` = {beta} and `activation.situ_linear_beta` = {linear_beta}: \
             the activation divides by the first and multiplies by both"
        )));
    }
    header.acts.fill([GluAct::Situ { beta, linear_beta }; 2]);
    let latent = file.metadata_u64(&f.key("expert_latent_length"));
    header.expert_latent = latent.filter(|&n| n > 0).map(|n| n as usize);
    let block = req_u64(file, &f.key("attn_res.block_size"))? as usize;
    header.residual_block = (block > 0).then_some(block);
    Ok(header)
}

/// Reads a `kimi-k3` file into its engine.
pub fn load_kimi_k3_engine(file: &ShardedGguf) -> Result<MlaDsaEngine, LoadError> {
    crate::mla_dsa::engine::load(file, read_hparams(file)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loader::required::testing::Edited;
    use frink_gguf::GgufValue::{self, F32, U32};

    fn read_of(name: &str, edits: &[(&str, Option<GgufValue>)]) -> Result<Header, LoadError> {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
        let file = &ShardedGguf::open(format!("{dir}/{name}_tiny.gguf")).unwrap();
        let edits = edits.iter().map(|(k, v)| (KIMI_K3.key(k), v.clone()));
        let edits = edits.collect();
        read_hparams(&Edited { file, edits })
    }

    fn read(edits: &[(&str, Option<GgufValue>)]) -> Result<Header, LoadError> {
        read_of("kimi_k3", edits)
    }

    #[test]
    fn the_header_is_kimi_k3_cpps() {
        let h = read(&[]).expect("a converter-written file loads");
        let delta = h.delta.expect("a hybrid");
        assert_eq!(delta.at, [true, true, false, true, false]);
        assert_eq!(delta.a_dims, [4]);
        assert_eq!(delta.hp.gates, KdaGates::WholeOutput);
        assert_eq!(delta.hp.gate_lower_bound, Some(-2.0));
        assert_eq!(h.attn[2].q_lora, Some(24));
        assert_eq!(h.attn[2].gate, Some(GateWidth::Channel));
        assert_eq!((h.expert_latent, h.residual_block), (Some(16), Some(2)));
        let act = GluAct::Situ {
            beta: 1.5,
            linear_beta: 2.0,
        };
        assert_eq!(h.acts, [[act; 2]; 5]);
    }

    /// What a file may leave out, and the keys that say 0 for it.
    #[test]
    fn what_a_file_leaves_out_is_not_there() {
        let h = read_of("kimi_k3_open", &[]).expect("loads");
        assert_eq!(h.delta.unwrap().hp.gate_lower_bound, None);
        assert_eq!((h.attn[0].q_lora, h.attn[0].gate), (None, None));
        let zero = [("attn_res.block_size", 0), ("expert_latent_length", 0)];
        let h = read(&zero.map(|(k, v)| (k, Some(U32(v))))).expect("loads");
        assert_eq!((h.expert_latent, h.residual_block), (None, None));
        let unbounded = Some(F32(f32::NEG_INFINITY));
        let h = read(&[("kda.gate_lower_bound", unbounded)]).expect("loads");
        assert_eq!(h.delta.unwrap().hp.gate_lower_bound, None);
    }

    #[test]
    fn what_kimi_k3_cpp_requires_is_asked_for_by_name() {
        for name in [
            "attention.q_lora_rank",
            "attention.kv_lora_rank",
            "attention.head_count_kv",
            "ssm.conv_kernel",
            "kda.head_dim",
            "expert_feed_forward_length",
            "expert_shared_count",
            "expert_gating_func",
            "attn_res.block_size",
            "activation.situ_beta",
            "activation.situ_linear_beta",
        ] {
            let err = read(&[(name, None)]).expect_err(name).to_string();
            assert!(err.contains(name), "{name}: {err}");
        }
        for beta in [0.0, f32::NAN] {
            let err = read(&[("activation.situ_beta", Some(F32(beta)))]).expect_err("no beta");
            assert!(err.to_string().contains("situ_beta"), "{err}");
        }
    }
}
