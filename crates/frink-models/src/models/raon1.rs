//! `raon1` (Raon-1 mini): `src/models/raon1-mini.cpp` at the pin
//! (`447c7e64`), on the shared engine of latent attention
//! ([`crate::mla_dsa`]).
//!
//! What is its own there: the residual is several streams, mixed around
//! every block ([`crate::mla_dsa::streams`]), and a head of its delta
//! attention writes by another gate than it erases by (`ssm_rda`). The rest
//! is Kimi K3's ([`crate::models::kimi_k3`]) without attention over the
//! residual and without a latent for the experts: delta attention where
//! `attention.head_count_kv` is 0, latent attention that rotates nothing
//! elsewhere, a sigmoid on every channel it answers, and SiTU for SwiGLU.
//! The norms of the latents have an epsilon of their own, a decay without a
//! bound has its rate inside the softplus, the unit norm of Q and K has its
//! epsilon as a floor and not under the root, and the experts' weights are
//! divided by their sum plus 1e-20.

use frink_gguf::{ShardedGguf, TensorSource};
use frink_moe::{GluAct, WeightNorm};

use crate::delta_attn::KdaGates;
use crate::loader::required::req_f32;
use crate::loader::LoadError;
use crate::mla_dsa::engine::{Header, MlaDsaEngine};
use crate::mla_dsa::header::{Family, Layers, Trunk};
use crate::mla_dsa::hybrid;
use crate::mla_dsa::load::GateWidth;
use crate::mla_dsa::streams::StreamDims;

/// The architecture this file reads.
pub const RAON1_ARCH: &str = "raon1";

pub const RAON1: Family = Family {
    arch: RAON1_ARCH,
    name: "Raon-1 mini",
    source: "raon1-mini.cpp",
    index: None,
    rotates: false,
    query_latent: true,
    learned_freqs: false,
    yarn: Err("nothing is rotated"),
    weights_normed: false,
    gating_optional: false,
    bias_optional: false,
    shared_optional: true,
};

/// A key llama.cpp requires to be above zero.
fn positive(file: &impl TensorSource, name: &str) -> Result<f32, LoadError> {
    match req_f32(file, &RAON1.key(name))? {
        v if v > 0.0 && v.is_finite() => Ok(v),
        v => Err(RAON1.no(format!(
            "`{name}` = {v} is not above 0, which raon1-mini.cpp requires"
        ))),
    }
}

/// A count llama.cpp requires to be one of `served`.
fn one_of(file: &impl TensorSource, name: &str, served: &[usize]) -> Result<usize, LoadError> {
    match RAON1.count(file, name)? {
        n if served.contains(&n) => Ok(n),
        n => Err(RAON1.no(format!(
            "`{name}` = {n} is not one of {served:?}, which raon1-mini.cpp requires"
        ))),
    }
}

fn layers(file: &impl TensorSource, trunk: &Trunk) -> Result<Layers, LoadError> {
    let f = RAON1;
    let others = [hybrid::JOINT_QKV, hybrid::JOINT_KV_B];
    hybrid::refuse_tensors(&f, file, trunk.n_layer, &others)?;
    one_of(file, "ssm.conv_kernel", &[4])?;
    one_of(file, "kda.head_dim", &[16, 32, 64, 128])?;
    let value = f.count(file, "attention.value_length")?;
    if value != trunk.attn.kv_lora {
        return Err(f.no(format!(
            "`attention.value_length` = {value} is not `attention.kv_lora_rank` ({}): the values \
             of the cache are the latents",
            trunk.attn.kv_lora
        )));
    }
    let decay_rank = f.count(file, "ssm.time_step_rank")?;
    let bound = file.metadata_f32(&f.key("kda.gate_lower_bound"));
    let a_dims = vec![trunk.attn.shape.n_head];
    let mut layers = hybrid::layers(f, file, trunk, a_dims, |mut hp| {
        hp.gate_lower_bound = bound.filter(|&b| b > f32::NEG_INFINITY);
        hp.gates = KdaGates::WholeOutput;
        hp.l2_eps = 1e-6;
        hp.l2_floor = true;
        hp.decay_rank = decay_rank;
        hp.rate_inside = true;
        hp.writes_apart = true;
        hp
    })?;
    let eps = positive(file, "attention.latent_norm_rms_epsilon")?;
    for attn in &mut layers.attn {
        attn.gate = Some(GateWidth::Channel);
        attn.shape.rms_eps = eps;
    }
    Ok(layers)
}

/// `load_arch_hparams`.
pub fn read_hparams(file: &impl TensorSource) -> Result<Header, LoadError> {
    let f = RAON1;
    let mut header = f.read(file, |trunk| layers(file, trunk))?;
    let (n_layer, lead) = (header.hp.n_layer, "leading_dense_block_count");
    match file.metadata_u64(&f.key(lead)) {
        None => return Err(LoadError::MissingHparam(f.key(lead))),
        Some(n) if n as usize > n_layer => {
            return Err(f.no(format!("`{lead}` = {n} is above the {n_layer} layers")))
        }
        Some(_) => {}
    }
    // Upstream every layer has the first one's (`n_ff_exp()`).
    if header.n_ff_exp.iter().any(|&w| w != header.n_ff_exp[0]) {
        return Err(f.no(
            "`expert_feed_forward_length` differs between layers, and raon1-mini.cpp gives \
             every layer the first one's",
        ));
    }
    let normed = f.key("expert_weights_norm");
    let normed = file
        .metadata_bool(&normed)
        .ok_or(LoadError::MissingHparam(normed))?;
    header.routing.weight_norm = match normed {
        true => WeightNorm::SumPlus(1e-20),
        false => WeightNorm::Off,
    };
    header.routing.scale = req_f32(file, &f.key("expert_weights_scale"))?;
    header.acts.fill(
        [GluAct::Situ {
            beta: positive(file, "activation.situ_beta")?,
            linear_beta: positive(file, "activation.situ_linear_beta")?,
        }; 2],
    );
    header.streams = Some(StreamDims {
        count: one_of(file, "hyper_connection.count", &[2, 3, 4, 5, 6, 7, 8])?,
        eps: positive(file, "hyper_connection.epsilon")?,
        magnitude: positive(file, "hyper_connection.magnitude")?,
    });
    Ok(header)
}

/// Reads a `raon1` file into its engine.
pub fn load_raon1_engine(file: &ShardedGguf) -> Result<MlaDsaEngine, LoadError> {
    crate::mla_dsa::engine::load(file, read_hparams(file)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loader::required::testing::Edited;
    use frink_gguf::GgufValue::{self, Array, F32, U32};

    fn read_of(name: &str, edits: &[(&str, Option<GgufValue>)]) -> Result<Header, LoadError> {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
        let file = &ShardedGguf::open(format!("{dir}/{name}_tiny.gguf")).unwrap();
        let edits = edits.iter().map(|(k, v)| (RAON1.key(k), v.clone()));
        let edits = edits.collect();
        read_hparams(&Edited { file, edits })
    }

    fn read(edits: &[(&str, Option<GgufValue>)]) -> Result<Header, LoadError> {
        read_of("raon1", edits)
    }

    #[test]
    fn the_header_is_raon1_mini_cpps() {
        let h = read(&[]).expect("a converter-written file loads");
        let delta = h.delta.expect("a hybrid");
        assert_eq!(delta.at, [true, true, false, true, false]);
        assert_eq!(delta.hp.gates, KdaGates::WholeOutput);
        assert_eq!(delta.hp.gate_lower_bound, Some(-2.0));
        assert_eq!((delta.hp.l2_eps, delta.hp.l2_floor), (1e-6, true));
        assert_eq!((delta.hp.decay_rank, delta.hp.writes_apart), (24, true));
        let attn = &h.attn[2];
        assert_eq!(
            (attn.q_lora, attn.gate),
            (Some(32), Some(GateWidth::Channel))
        );
        assert!(attn.shape.rope.is_none());
        assert_eq!((attn.shape.rms_eps, h.hp.rms_eps), (0.05, 1e-3));
        assert_eq!((h.n_ff_exp[1], h.n_ff_shexp[1]), (32, 64));
        assert_eq!(h.routing.weight_norm, WeightNorm::SumPlus(1e-20));
        let situ = GluAct::Situ {
            beta: 1.5,
            linear_beta: 0.75,
        };
        assert_eq!(h.acts, [[situ; 2]; 5]);
        let s = h.streams.expect("several streams");
        assert_eq!((s.count, s.eps, s.magnitude), (4, 0.05, 1.5));
    }

    #[test]
    fn what_a_file_may_leave_out_has_llama_cpps_defaults() {
        let h = read_of("raon1_open", &[]).expect("loads");
        let delta = h.delta.expect("a hybrid");
        assert_eq!(
            (delta.hp.gate_lower_bound, delta.hp.rate_inside),
            (None, true)
        );
        assert_eq!((h.n_ff_shexp[0], h.streams.unwrap().count), (0, 3));
        assert_eq!(h.routing.weight_norm, WeightNorm::Off);
        let open = ("kda.gate_lower_bound", Some(F32(f32::NEG_INFINITY)));
        assert_eq!(
            read(&[open]).unwrap().delta.unwrap().hp.gate_lower_bound,
            None
        );
    }

    #[test]
    fn what_is_not_served_is_refused_by_name() {
        let widths = Array([32, 32, 16, 32, 32].map(U32).to_vec());
        for (name, value, why) in [
            ("ssm.conv_kernel", Some(U32(5)), "is not one of"),
            ("kda.head_dim", Some(U32(48)), "is not one of"),
            ("attention.value_length", Some(U32(48)), "are the latents"),
            ("ssm.time_step_rank", Some(U32(0)), ""),
            (
                "attention.latent_norm_rms_epsilon",
                Some(F32(0.0)),
                "above 0",
            ),
            ("activation.situ_beta", Some(F32(f32::NAN)), "above 0"),
            ("activation.situ_linear_beta", Some(F32(-1.0)), "above 0"),
            ("hyper_connection.epsilon", Some(F32(0.0)), "above 0"),
            ("hyper_connection.magnitude", Some(F32(0.0)), "above 0"),
            ("hyper_connection.count", Some(U32(1)), "is not one of"),
            ("hyper_connection.count", Some(U32(9)), "is not one of"),
            ("leading_dense_block_count", Some(U32(6)), "above the 5"),
            (
                "expert_feed_forward_length",
                Some(widths),
                "the first one's",
            ),
            ("leading_dense_block_count", None, ""),
            ("expert_weights_norm", None, ""),
            ("expert_weights_scale", None, ""),
            ("hyper_connection.count", None, ""),
            ("attention.latent_norm_rms_epsilon", None, ""),
        ] {
            let err = read(&[(name, value)]).expect_err(name).to_string();
            assert!(err.contains(name) && err.contains(why), "{name}: {err}");
        }
    }
}
