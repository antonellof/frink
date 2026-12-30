//! Inkling 2's relative attention on the host, and what the kernel
//! registry is told about every op of the engine.
//!
//! On Metal (`-ngl all`) a request runs whole on the device
//! (`super::metal`, `frink_metal::inkling`, #746): the attention is the
//! FA-vec decode kernel over the slot's resident f16 K/V with the
//! relative-bias table, and the convolutions, depth mix, F32 products,
//! routing, experts and loop controllers are device kernels too, one
//! command buffer a token. [`attend`] here is the host body's kernel,
//! the one the CPU parity evidence is for; a request takes it whole when
//! the device run cannot serve the file (see [`probe_kernels`]).

use frink_core::attention::{causal_gqa_attention_biased, AttnGraph, Score};
use frink_core::kernel_registry as reg;

use super::{AttnInputs, Inkling2Engine, KvRowsVec};

/// The ops of a layer beyond its quantized matrices, each with the host
/// body that computes it when the device run does not.
const OPS: &[(&str, &str)] = &[
    (
        "attention.relative_bias",
        "host causal_gqa_attention_biased",
    ),
    (
        "inkling2.short_conv",
        "host ggml_ssm_conv (K, V and both sublayer outputs)",
    ),
    (
        "inkling2.depth_mix",
        "host attention over depth (ggml_f32 products and softmax)",
    ),
    (
        "inkling2.f32_products",
        "host ggml_f32 (router, relative bias table, F32 weights)",
    ),
    ("inkling2.moe_routing", "host sigmoid top-k and weight norm"),
    (
        "inkling2.moe_experts",
        "host expert matvecs, one per expert",
    ),
    ("inkling2.loop_control", "host low-rank loop controllers"),
];

/// One query's attention over the slot's cache (the host body).
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend(
    k_rows: &KvRowsVec,
    v_rows: &KvRowsVec,
    q: &[f32],
    n_head: usize,
    n_head_kv: usize,
    hd: usize,
    seq_len: usize,
    window: Option<usize>,
    bias: &[f32],
    sinks: &[f32],
    graph: AttnGraph,
) -> Vec<f32> {
    causal_gqa_attention_biased(
        q,
        k_rows.rows(),
        v_rows.rows(),
        n_head,
        n_head_kv,
        hd,
        seq_len,
        window,
        Score::per_head_width(None),
        bias,
        Some(sinks),
        graph,
    )
}

impl Inkling2Engine {
    /// Why the device run cannot take this engine on this build, or
    /// `None` when it can.
    fn device_refusal_here(&self) -> Option<&'static str> {
        #[cfg(feature = "metal")]
        return self.device_refusal();
        #[cfg(not(feature = "metal"))]
        Some("built without Metal")
    }

    /// Records every kernel this engine will take on the selected
    /// backend, before the registry is sealed: the quantized matrices
    /// through their own probes, and the layer's other ops as hits where
    /// the device run serves the file, else as slow paths naming why.
    pub fn probe_kernels(&self) {
        if !reg::enabled() {
            return;
        }
        let w = &self.weights;
        w.tok_embd.probe_kernels("token_embd");
        w.output.probe_kernels("output");
        for layer in &w.layers {
            for (m, role) in [
                (&layer.wq, "attn_q"),
                (&layer.wk, "attn_k"),
                (&layer.wv, "attn_v"),
                (&layer.wo, "attn_output"),
                (&layer.w_gate, "attn_gate"),
                (&layer.sink_proj, "attn_sink_proj"),
                (&layer.rel, "attn_rel"),
            ] {
                m.probe_kernels(role);
            }
            if let AttnInputs::Full {
                k_conv_proj,
                v_conv_proj,
                ..
            } = &layer.inputs
            {
                k_conv_proj.probe_kernels("attn_k_conv_proj");
                v_conv_proj.probe_kernels("attn_v_conv_proj");
            }
            for m in layer.gate_up.iter().chain(&layer.down) {
                m.probe_kernels("ffn_exps");
            }
        }
        let backend = frink_core::weight_matrix::active_backend();
        let refusal = match backend {
            reg::Backend::Cpu => None,
            reg::Backend::Metal => self.device_refusal_here(),
            _ => Some("no Inkling 2 device run on this backend"),
        };
        // On the CPU every op is the host body, the kernel the parity
        // evidence is for; the attention is the one the registry lists.
        let ops = if backend.is_accelerator() {
            OPS
        } else {
            &OPS[..1]
        };
        for &(op, host) in ops {
            let outcome = match refusal {
                None => reg::Outcome::Hit,
                Some(_) => reg::Outcome::slow_path(host),
            };
            reg::record_build(
                reg::Lookup::new(backend, op, None).with_role("inkling2"),
                outcome,
            );
        }
        if let Some(why) = refusal {
            eprintln!("frink: Inkling 2 runs on the host body on {backend:?}: {why}");
        }
    }
}
