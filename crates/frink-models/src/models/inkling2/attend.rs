//! Where Inkling 2's relative attention runs, and what the kernel
//! registry is told about every op of the engine.
//!
//! On Metal (`-ngl all`) a layer's attention is the FA-vec decode kernel
//! with the per-head, per-key bias table
//! (`frink_metal::attn::launch_gqa_decode_host_biased`), its quantized
//! matvecs `WeightMatrix::apply`'s Metal kernels. The rest stays on the
//! host by design and is recorded so (see [`probe_kernels`]): the
//! short convolutions, the depth mix, the small F32 products ggml
//! rounds its own way (`frink_core::ggml_f32`), the MoE routing and the
//! loop controllers. A head width the bias kernel has no
//! specialisation for (anything but 128, 256 and 512), an f32 cache, or
//! a failed launch takes the host kernel, which is the one the parity
//! evidence is for.

use frink_core::attention::causal_gqa_attention_biased;
use frink_core::kernel_registry as reg;

use super::{AttnInputs, Inkling2Engine, KvRowsVec};

/// The registry op of the biased attention.
const OP_ATTN_BIASED: &str = "attention.relative_bias";

/// The ops that stay on the host whatever the backend, by design: each
/// is small next to the matvecs around it, and each is rounded as
/// ggml's CPU rounds it, which is what the CPU parity evidence pins.
const HOST_BY_DESIGN: &[(&str, &str)] = &[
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
    ("inkling2.loop_control", "host low-rank loop controllers"),
];

/// Whether the bias kernel covers a head of `head_dim`.
fn metal_covers(head_dim: usize) -> bool {
    matches!(head_dim, 128 | 256 | 512)
}

/// One query's attention over the slot's cache: on Metal when it is
/// selected and covers the shape, else the host kernel.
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
) -> Vec<f32> {
    #[cfg(feature = "metal")]
    if frink_core::weight_matrix::metal_dense_enabled() && metal_covers(hd) {
        if let (KvRowsVec::F16(k), KvRowsVec::F16(v)) = (k_rows, v_rows) {
            let kv_start = window.map_or(0, |w| seq_len.saturating_sub(w));
            match frink_metal::attn::launch_gqa_decode_host_biased(
                q,
                k,
                v,
                n_head,
                n_head_kv,
                hd,
                seq_len,
                kv_start,
                bias,
                Some(sinks),
            ) {
                Ok(out) => return out,
                Err(_) => reg::miss(
                    reg::Lookup::new(reg::Backend::Metal, OP_ATTN_BIASED, None)
                        .with_role("inkling2_attention"),
                    "host causal_gqa_attention_biased (Metal launch failed)",
                ),
            }
        }
    }
    causal_gqa_attention_biased(
        q,
        k_rows.rows(),
        v_rows.rows(),
        n_head,
        n_head_kv,
        hd,
        seq_len,
        window,
        bias,
        Some(sinks),
    )
}

impl Inkling2Engine {
    /// Records every kernel this engine will take on the selected
    /// backend, before the registry is sealed: the quantized matrices
    /// through their own probes, the biased attention as a hit where the
    /// Metal kernel covers the head width, and the host ops by design.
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
        let widths: Vec<usize> = (0..self.hp.n_layer)
            .map(|il| self.hp.head_dim(il))
            .collect();
        let outcome = match backend {
            reg::Backend::Cpu => reg::Outcome::Hit,
            reg::Backend::Metal if widths.iter().all(|&d| metal_covers(d)) => reg::Outcome::Hit,
            reg::Backend::Metal => reg::Outcome::slow_path(
                "host causal_gqa_attention_biased (head width not 128/256/512)",
            ),
            _ => reg::Outcome::slow_path(
                "host causal_gqa_attention_biased (no kernel on this backend)",
            ),
        };
        reg::record_build(
            reg::Lookup::new(backend, OP_ATTN_BIASED, None).with_role("inkling2_attention"),
            outcome,
        );
        if backend.is_accelerator() {
            for &(op, fallback) in HOST_BY_DESIGN {
                reg::record_build(
                    reg::Lookup::new(backend, op, None).with_role("inkling2"),
                    reg::Outcome::by_design(fallback),
                );
            }
        }
    }
}
