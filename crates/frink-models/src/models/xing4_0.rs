//! `xing4_0` (Xing 4.0): `src/models/xing4-0.cpp` at the pin (`447c7e64`),
//! on the shared engine of latent attention ([`crate::mla_dsa`]).
//!
//! It is DeepSeek-V3, latent attention without an indexer and routed experts
//! beside a shared one, over four residual streams
//! ([`crate::mla_dsa::streams::Sinkhorn`]) whose mean the output reads. A
//! file without `expert_gating_func` has a softmax (`:60-63`), and one
//! without `output` has the embedding for it (`:114-118`).
//!
//! The blocks after the trunk, a draft model without streams (`graph_mtp`),
//! are skipped.

use frink_gguf::{ShardedGguf, TensorSource};
use frink_moe::GatingFunction;

use crate::loader::required::req_f32;
use crate::loader::LoadError;
use crate::mla_dsa::engine::{Header, MlaDsaEngine};
use crate::mla_dsa::header::{Family, Layers};
use crate::mla_dsa::hybrid;
use crate::mla_dsa::streams::StreamDims;
use crate::mla_yarn::YarnLogMul;
use crate::models::deepseek4::hc::HC_MULT;

/// The architecture this file reads.
pub const XING4_0_ARCH: &str = "xing4_0";

pub const XING4_0: Family = Family {
    arch: XING4_0_ARCH,
    name: "Xing 4.0",
    source: "xing4-0.cpp",
    index: None,
    rotates: true,
    query_latent: true,
    learned_freqs: false,
    yarn: Ok(YarnLogMul::Read {
        deepseek2_mscale_rule: false,
    }),
    weights_normed: false,
    gating_default: Some(GatingFunction::Softmax),
    bias_optional: true,
    shared_optional: false,
};

/// `load_arch_hparams`.
pub fn read_hparams(file: &impl TensorSource) -> Result<Header, LoadError> {
    let f = XING4_0;
    let mut header = f.read(file, |trunk| {
        const JOINT_EXPERTS: (&str, &str) = (
            "ffn_gate_up_exps",
            "the experts' `gate` and `up` in one tensor; only separate `ffn_gate_exps` and \
             `ffn_up_exps` are served",
        );
        hybrid::refuse_tensors(&f, file, trunk.n_layer, &[JOINT_EXPERTS])?;
        Layers::alike(f, trunk, vec![false; trunk.n_layer])
    })?;
    f.one_expert_width(&header)?;
    let streams = f.count(file, "hyper_connection.count")?;
    if streams != HC_MULT {
        return Err(f.no(format!(
            "`hyper_connection.count` = {streams}: llama.cpp asserts {HC_MULT} (xing4-0.cpp:70)"
        )));
    }
    header.streams = Some(StreamDims::Sinkhorn {
        iters: f.count(file, "hyper_connection.sinkhorn_iterations")?,
        eps: req_f32(file, &f.key("hyper_connection.epsilon"))?,
    });
    // `mtp_only` (`:85`).
    if file.find_tensor("blk.0.attn_norm.weight").is_none() {
        return Err(f.no(
            "the file has no `blk.0.attn_norm.weight`: it is a draft block alone, which is not \
             served",
        ));
    }
    Ok(header)
}

/// Reads an `xing4_0` file into its engine.
pub fn load_xing4_0_engine(file: &ShardedGguf) -> Result<MlaDsaEngine, LoadError> {
    crate::mla_dsa::engine::load(file, read_hparams(file)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loader::required::testing::Edited;
    use frink_gguf::GgufValue::{self, Array, U32};
    use frink_gguf::{GgufError, MmapHandle, TensorInfo};

    fn fixture(name: &str) -> ShardedGguf {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
        ShardedGguf::open(format!("{dir}/{name}_tiny.gguf")).unwrap()
    }

    fn read_of(name: &str, edits: &[(&str, Option<GgufValue>)]) -> Result<Header, LoadError> {
        let file = &fixture(name);
        let edits = edits.iter().map(|(k, v)| (XING4_0.key(k), v.clone()));
        let edits = edits.collect();
        read_hparams(&Edited { file, edits })
    }

    #[test]
    fn the_header_is_xing4_0_cpps() {
        let h = read_of("xing4_0", &[]).expect("a converter-written file loads");
        let streams = StreamDims::Sinkhorn {
            iters: 2,
            eps: 0.05,
        };
        assert_eq!(h.streams, Some(streams));
        assert!(h.delta.is_none());
        assert_eq!(h.attn[0].q_lora, Some(32));
        assert!(h.attn.iter().all(|a| a.shape.rope.is_some()));
        assert_eq!((h.n_ff_exp[1], h.n_ff_shexp[1]), (32, 64));
        assert_eq!(h.routing.gating, GatingFunction::Sigmoid);
    }

    /// A softmax is `xing4-0.cpp:60-63`'s for a key that is absent or 0, and
    /// the block after the trunk is no layer.
    #[test]
    fn what_a_file_may_leave_out_has_llama_cpps_defaults() {
        let h = read_of("xing4_0_tied", &[]).expect("loads");
        assert_eq!(h.routing.gating, GatingFunction::Softmax);
        assert_eq!(h.attn.len(), 3);
        let zero = [("expert_gating_func", Some(U32(0)))];
        let h = read_of("xing4_0", &zero).expect("loads");
        assert_eq!(h.routing.gating, GatingFunction::Softmax);
    }

    #[test]
    fn what_is_not_served_is_refused_by_name() {
        let widths = Array([32, 32, 16, 32].map(U32).to_vec());
        for (name, value, why) in [
            ("hyper_connection.count", Some(U32(3)), "asserts 4"),
            ("hyper_connection.count", None, ""),
            ("hyper_connection.sinkhorn_iterations", None, ""),
            ("hyper_connection.epsilon", None, ""),
            (
                "expert_feed_forward_length",
                Some(widths),
                "the first one's",
            ),
            ("expert_shared_count", None, ""),
            ("attention.q_lora_rank", None, ""),
            ("attention.kv_lora_rank", None, ""),
            ("attention.layer_norm_rms_epsilon", None, ""),
        ] {
            let err = read_of("xing4_0", &[(name, value)]).expect_err(name);
            let err = err.to_string();
            assert!(err.contains(name) && err.contains(why), "{name}: {err}");
        }
    }

    /// The file with one tensor under another name.
    struct Renamed<'a>(&'a ShardedGguf, &'static str, &'static str);

    impl Renamed<'_> {
        fn old<'n>(&self, name: &'n str) -> &'n str {
            match name {
                n if n == self.2 => self.1,
                n if n == self.1 => "",
                n => n,
            }
        }
    }

    impl TensorSource for Renamed<'_> {
        fn metadata(&self, key: &str) -> Option<&GgufValue> {
            TensorSource::metadata(self.0, key)
        }
        fn find_tensor(&self, name: &str) -> Option<&TensorInfo> {
            TensorSource::find_tensor(self.0, self.old(name))
        }
        fn tensor_bytes(&self, name: &str) -> Result<&[u8], GgufError> {
            TensorSource::tensor_bytes(self.0, self.old(name))
        }
        fn tensor_mapped_range(
            &self,
            name: &str,
        ) -> Result<(std::sync::Arc<MmapHandle>, std::ops::Range<usize>), GgufError> {
            TensorSource::tensor_mapped_range(self.0, self.old(name))
        }
    }

    #[test]
    fn a_layout_that_is_not_served_is_refused_by_name() {
        for (from, to, why) in [
            (
                "blk.2.ffn_up_exps.weight",
                "blk.2.ffn_gate_up_exps.weight",
                "in one tensor",
            ),
            (
                "blk.0.attn_norm.weight",
                "blk.9.attn_norm.weight",
                "a draft block alone",
            ),
        ] {
            let err = read_hparams(&Renamed(&fixture("xing4_0"), from, to)).expect_err(to);
            assert!(err.to_string().contains(why), "{to}: {err}");
        }
    }
}
