//! What `llama-quantize` at the pin chose for a Qwen3.5 file, in the
//! split layout and in the fused one the converter at `ee467158` writes,
//! and the test that [`super::recipe`] chooses the same (#714).
//!
//! At the pin `tensor_get_category` (`src/llama-quant.cpp:127`) files
//! `attn_qkv` and the fused `attn_qkv_gate` ("the qkv rows decide its
//! type") under `ATTENTION_QKV`, and `category_is_attn_v` (`:153`) sends
//! that category down the `attn_v` arm: `use_more_bits` on Q4_K_M and
//! Q5_K_M, the first four on Q4_K_S, on the same counter as `attn_v`.
//! frink's b7650 transcription gave `attn_qkv` a flat Q5_K or Q6_K and
//! `attn_qkv_gate` the target's own type: under Q4_K_M, 7 tensors of
//! the split file and 3 of the fused one came out different.
//!
//! # Reproducing it
//!
//! Eight layers (six delta-net, two attention) with every matmul input a
//! multiple of 256, so no tensor takes the row-length fallback:
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_qwen35_fixture.py wide.gguf --wide
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_qwen35_fixture.py wide_fused.gguf --wide --fused
//! llama-quantize wide.gguf wide-<MIX>.gguf <MIX> 4     # Q4_K_M, Q5_K_M, Q4_K_S
//! ```
//!
//! with `llama-quantize` built from `ee467158`, and the outputs' types
//! read back with gguf-py in the output file's order. `frink quantize`
//! on the same two sources gives the same type for every tensor under
//! all six writable mixes (Q5_K_S, Q6_K and Q8_0 promote nothing beyond
//! the output head here, so they are not columns).

use frink_gguf::GgmlType;

use super::arch::QuantArch;
use super::model_shape::ModelShape;
use super::policy::Target;
use super::recipe_golden::{assert_frink_chooses_what_llama_quantize_chose, rows};

/// Columns: `Q4_K_M`, `Q5_K_M`, `Q4_K_S`.
const MIXES: [Target; 3] = [Target::Q4_K_M, Target::Q5_K_M, Target::Q4_K_S];

/// `qwen35.block_count` 8, no experts.
const WIDE_QWEN35: ModelShape = ModelShape {
    arch: QuantArch::Other,
    n_layer: 8,
    n_expert: 0,
    is_70b: false,
};

/// `make_qwen35_fixture.py --wide --fused` through `llama-quantize`.
const FUSED: &str = "\
output_norm.weight               256          -    -    -
token_embd.weight                256x48       Q6K  Q6K  Q6K
blk.0.attn_norm.weight           256          -    -    -
blk.0.attn_qkv_gate.weight       256x768      Q6K  Q6K  Q5K
blk.0.ffn_down.weight            512x256      Q6K  Q6K  Q5K
blk.0.ffn_gate.weight            256x512      Q4K  Q5K  Q4K
blk.0.ffn_up.weight              256x512      Q4K  Q5K  Q4K
blk.0.post_attention_norm.weight 256          -    -    -
blk.0.ssm_a                      4            -    -    -
blk.0.ssm_beta_alpha.weight      256x8        Q4K  Q5K  Q4K
blk.0.ssm_conv1d.weight          4x512        -    -    -
blk.0.ssm_dt.bias                4            -    -    -
blk.0.ssm_norm.weight            64           -    -    -
blk.0.ssm_out.weight             256x256      Q4K  Q5K  Q4K
blk.1.attn_norm.weight           256          -    -    -
blk.1.attn_qkv_gate.weight       256x768      Q4K  Q5K  Q5K
blk.1.ffn_down.weight            512x256      Q4K  Q5K  Q4K
blk.1.ffn_gate.weight            256x512      Q4K  Q5K  Q4K
blk.1.ffn_up.weight              256x512      Q4K  Q5K  Q4K
blk.1.post_attention_norm.weight 256          -    -    -
blk.1.ssm_a                      4            -    -    -
blk.1.ssm_beta_alpha.weight      256x8        Q4K  Q5K  Q4K
blk.1.ssm_conv1d.weight          4x512        -    -    -
blk.1.ssm_dt.bias                4            -    -    -
blk.1.ssm_norm.weight            64           -    -    -
blk.1.ssm_out.weight             256x256      Q4K  Q5K  Q4K
blk.2.attn_norm.weight           256          -    -    -
blk.2.attn_qkv_gate.weight       256x768      Q4K  Q5K  Q5K
blk.2.ffn_down.weight            512x256      Q4K  Q5K  Q4K
blk.2.ffn_gate.weight            256x512      Q4K  Q5K  Q4K
blk.2.ffn_up.weight              256x512      Q4K  Q5K  Q4K
blk.2.post_attention_norm.weight 256          -    -    -
blk.2.ssm_a                      4            -    -    -
blk.2.ssm_beta_alpha.weight      256x8        Q4K  Q5K  Q4K
blk.2.ssm_conv1d.weight          4x512        -    -    -
blk.2.ssm_dt.bias                4            -    -    -
blk.2.ssm_norm.weight            64           -    -    -
blk.2.ssm_out.weight             256x256      Q4K  Q5K  Q4K
blk.3.attn_k.weight              256x128      Q4K  Q5K  Q4K
blk.3.attn_k_norm.weight         64           -    -    -
blk.3.attn_norm.weight           256          -    -    -
blk.3.attn_output.weight         256x256      Q4K  Q5K  Q4K
blk.3.attn_q.weight              256x512      Q4K  Q5K  Q4K
blk.3.attn_q_norm.weight         64           -    -    -
blk.3.attn_v.weight              256x128      Q6K  Q6K  Q5K
blk.3.ffn_down.weight            512x256      Q6K  Q6K  Q4K
blk.3.ffn_gate.weight            256x512      Q4K  Q5K  Q4K
blk.3.ffn_up.weight              256x512      Q4K  Q5K  Q4K
blk.3.post_attention_norm.weight 256          -    -    -
blk.4.attn_norm.weight           256          -    -    -
blk.4.attn_qkv_gate.weight       256x768      Q4K  Q5K  Q4K
blk.4.ffn_down.weight            512x256      Q4K  Q5K  Q4K
blk.4.ffn_gate.weight            256x512      Q4K  Q5K  Q4K
blk.4.ffn_up.weight              256x512      Q4K  Q5K  Q4K
blk.4.post_attention_norm.weight 256          -    -    -
blk.4.ssm_a                      4            -    -    -
blk.4.ssm_beta_alpha.weight      256x8        Q4K  Q5K  Q4K
blk.4.ssm_conv1d.weight          4x512        -    -    -
blk.4.ssm_dt.bias                4            -    -    -
blk.4.ssm_norm.weight            64           -    -    -
blk.4.ssm_out.weight             256x256      Q4K  Q5K  Q4K
blk.5.attn_norm.weight           256          -    -    -
blk.5.attn_qkv_gate.weight       256x768      Q4K  Q5K  Q4K
blk.5.ffn_down.weight            512x256      Q4K  Q5K  Q4K
blk.5.ffn_gate.weight            256x512      Q4K  Q5K  Q4K
blk.5.ffn_up.weight              256x512      Q4K  Q5K  Q4K
blk.5.post_attention_norm.weight 256          -    -    -
blk.5.ssm_a                      4            -    -    -
blk.5.ssm_beta_alpha.weight      256x8        Q4K  Q5K  Q4K
blk.5.ssm_conv1d.weight          4x512        -    -    -
blk.5.ssm_dt.bias                4            -    -    -
blk.5.ssm_norm.weight            64           -    -    -
blk.5.ssm_out.weight             256x256      Q4K  Q5K  Q4K
blk.6.attn_norm.weight           256          -    -    -
blk.6.attn_qkv_gate.weight       256x768      Q6K  Q6K  Q4K
blk.6.ffn_down.weight            512x256      Q6K  Q6K  Q4K
blk.6.ffn_gate.weight            256x512      Q4K  Q5K  Q4K
blk.6.ffn_up.weight              256x512      Q4K  Q5K  Q4K
blk.6.post_attention_norm.weight 256          -    -    -
blk.6.ssm_a                      4            -    -    -
blk.6.ssm_beta_alpha.weight      256x8        Q4K  Q5K  Q4K
blk.6.ssm_conv1d.weight          4x512        -    -    -
blk.6.ssm_dt.bias                4            -    -    -
blk.6.ssm_norm.weight            64           -    -    -
blk.6.ssm_out.weight             256x256      Q4K  Q5K  Q4K
blk.7.attn_k.weight              256x128      Q4K  Q5K  Q4K
blk.7.attn_k_norm.weight         64           -    -    -
blk.7.attn_norm.weight           256          -    -    -
blk.7.attn_output.weight         256x256      Q4K  Q5K  Q4K
blk.7.attn_q.weight              256x512      Q4K  Q5K  Q4K
blk.7.attn_q_norm.weight         64           -    -    -
blk.7.attn_v.weight              256x128      Q6K  Q6K  Q4K
blk.7.ffn_down.weight            512x256      Q6K  Q6K  Q4K
blk.7.ffn_gate.weight            256x512      Q4K  Q5K  Q4K
blk.7.ffn_up.weight              256x512      Q4K  Q5K  Q4K
blk.7.post_attention_norm.weight 256          -    -    -";

/// `make_qwen35_fixture.py --wide`: `attn_qkv` and `attn_gate` apart.
const SPLIT: &str = "\
output_norm.weight               256          -    -    -
token_embd.weight                256x48       Q6K  Q6K  Q6K
blk.0.attn_gate.weight           256x256      Q4K  Q5K  Q4K
blk.0.attn_norm.weight           256          -    -    -
blk.0.attn_qkv.weight            256x512      Q6K  Q6K  Q5K
blk.0.ffn_down.weight            512x256      Q6K  Q6K  Q5K
blk.0.ffn_gate.weight            256x512      Q4K  Q5K  Q4K
blk.0.ffn_up.weight              256x512      Q4K  Q5K  Q4K
blk.0.post_attention_norm.weight 256          -    -    -
blk.0.ssm_a                      4            -    -    -
blk.0.ssm_alpha.weight           256x4        Q4K  Q5K  Q4K
blk.0.ssm_beta.weight            256x4        Q4K  Q5K  Q4K
blk.0.ssm_conv1d.weight          4x512        -    -    -
blk.0.ssm_dt.bias                4            -    -    -
blk.0.ssm_norm.weight            64           -    -    -
blk.0.ssm_out.weight             256x256      Q4K  Q5K  Q4K
blk.1.attn_gate.weight           256x256      Q4K  Q5K  Q4K
blk.1.attn_norm.weight           256          -    -    -
blk.1.attn_qkv.weight            256x512      Q4K  Q5K  Q5K
blk.1.ffn_down.weight            512x256      Q4K  Q5K  Q4K
blk.1.ffn_gate.weight            256x512      Q4K  Q5K  Q4K
blk.1.ffn_up.weight              256x512      Q4K  Q5K  Q4K
blk.1.post_attention_norm.weight 256          -    -    -
blk.1.ssm_a                      4            -    -    -
blk.1.ssm_alpha.weight           256x4        Q4K  Q5K  Q4K
blk.1.ssm_beta.weight            256x4        Q4K  Q5K  Q4K
blk.1.ssm_conv1d.weight          4x512        -    -    -
blk.1.ssm_dt.bias                4            -    -    -
blk.1.ssm_norm.weight            64           -    -    -
blk.1.ssm_out.weight             256x256      Q4K  Q5K  Q4K
blk.2.attn_gate.weight           256x256      Q4K  Q5K  Q4K
blk.2.attn_norm.weight           256          -    -    -
blk.2.attn_qkv.weight            256x512      Q4K  Q5K  Q5K
blk.2.ffn_down.weight            512x256      Q4K  Q5K  Q4K
blk.2.ffn_gate.weight            256x512      Q4K  Q5K  Q4K
blk.2.ffn_up.weight              256x512      Q4K  Q5K  Q4K
blk.2.post_attention_norm.weight 256          -    -    -
blk.2.ssm_a                      4            -    -    -
blk.2.ssm_alpha.weight           256x4        Q4K  Q5K  Q4K
blk.2.ssm_beta.weight            256x4        Q4K  Q5K  Q4K
blk.2.ssm_conv1d.weight          4x512        -    -    -
blk.2.ssm_dt.bias                4            -    -    -
blk.2.ssm_norm.weight            64           -    -    -
blk.2.ssm_out.weight             256x256      Q4K  Q5K  Q4K
blk.3.attn_k.weight              256x128      Q4K  Q5K  Q4K
blk.3.attn_k_norm.weight         64           -    -    -
blk.3.attn_norm.weight           256          -    -    -
blk.3.attn_output.weight         256x256      Q4K  Q5K  Q4K
blk.3.attn_q.weight              256x512      Q4K  Q5K  Q4K
blk.3.attn_q_norm.weight         64           -    -    -
blk.3.attn_v.weight              256x128      Q6K  Q6K  Q5K
blk.3.ffn_down.weight            512x256      Q6K  Q6K  Q4K
blk.3.ffn_gate.weight            256x512      Q4K  Q5K  Q4K
blk.3.ffn_up.weight              256x512      Q4K  Q5K  Q4K
blk.3.post_attention_norm.weight 256          -    -    -
blk.4.attn_gate.weight           256x256      Q4K  Q5K  Q4K
blk.4.attn_norm.weight           256          -    -    -
blk.4.attn_qkv.weight            256x512      Q4K  Q5K  Q4K
blk.4.ffn_down.weight            512x256      Q4K  Q5K  Q4K
blk.4.ffn_gate.weight            256x512      Q4K  Q5K  Q4K
blk.4.ffn_up.weight              256x512      Q4K  Q5K  Q4K
blk.4.post_attention_norm.weight 256          -    -    -
blk.4.ssm_a                      4            -    -    -
blk.4.ssm_alpha.weight           256x4        Q4K  Q5K  Q4K
blk.4.ssm_beta.weight            256x4        Q4K  Q5K  Q4K
blk.4.ssm_conv1d.weight          4x512        -    -    -
blk.4.ssm_dt.bias                4            -    -    -
blk.4.ssm_norm.weight            64           -    -    -
blk.4.ssm_out.weight             256x256      Q4K  Q5K  Q4K
blk.5.attn_gate.weight           256x256      Q4K  Q5K  Q4K
blk.5.attn_norm.weight           256          -    -    -
blk.5.attn_qkv.weight            256x512      Q4K  Q5K  Q4K
blk.5.ffn_down.weight            512x256      Q4K  Q5K  Q4K
blk.5.ffn_gate.weight            256x512      Q4K  Q5K  Q4K
blk.5.ffn_up.weight              256x512      Q4K  Q5K  Q4K
blk.5.post_attention_norm.weight 256          -    -    -
blk.5.ssm_a                      4            -    -    -
blk.5.ssm_alpha.weight           256x4        Q4K  Q5K  Q4K
blk.5.ssm_beta.weight            256x4        Q4K  Q5K  Q4K
blk.5.ssm_conv1d.weight          4x512        -    -    -
blk.5.ssm_dt.bias                4            -    -    -
blk.5.ssm_norm.weight            64           -    -    -
blk.5.ssm_out.weight             256x256      Q4K  Q5K  Q4K
blk.6.attn_gate.weight           256x256      Q4K  Q5K  Q4K
blk.6.attn_norm.weight           256          -    -    -
blk.6.attn_qkv.weight            256x512      Q6K  Q6K  Q4K
blk.6.ffn_down.weight            512x256      Q6K  Q6K  Q4K
blk.6.ffn_gate.weight            256x512      Q4K  Q5K  Q4K
blk.6.ffn_up.weight              256x512      Q4K  Q5K  Q4K
blk.6.post_attention_norm.weight 256          -    -    -
blk.6.ssm_a                      4            -    -    -
blk.6.ssm_alpha.weight           256x4        Q4K  Q5K  Q4K
blk.6.ssm_beta.weight            256x4        Q4K  Q5K  Q4K
blk.6.ssm_conv1d.weight          4x512        -    -    -
blk.6.ssm_dt.bias                4            -    -    -
blk.6.ssm_norm.weight            64           -    -    -
blk.6.ssm_out.weight             256x256      Q4K  Q5K  Q4K
blk.7.attn_k.weight              256x128      Q4K  Q5K  Q4K
blk.7.attn_k_norm.weight         64           -    -    -
blk.7.attn_norm.weight           256          -    -    -
blk.7.attn_output.weight         256x256      Q4K  Q5K  Q4K
blk.7.attn_q.weight              256x512      Q4K  Q5K  Q4K
blk.7.attn_q_norm.weight         64           -    -    -
blk.7.attn_v.weight              256x128      Q6K  Q6K  Q4K
blk.7.ffn_down.weight            512x256      Q6K  Q6K  Q4K
blk.7.ffn_gate.weight            256x512      Q4K  Q5K  Q4K
blk.7.ffn_up.weight              256x512      Q4K  Q5K  Q4K
blk.7.post_attention_norm.weight 256          -    -    -";

#[cfg(test)]
mod tests {
    use super::*;

    /// Every tensor of both files gets `llama-quantize`'s type under
    /// each mix, the fused `attn_qkv_gate` and the split `attn_qkv`
    /// included.
    #[test]
    fn frink_chooses_llama_quantizes_types_for_both_qwen35_layouts() {
        assert_eq!(
            assert_frink_chooses_what_llama_quantize_chose(
                FUSED,
                MIXES,
                WIDE_QWEN35,
                GgmlType::F32
            ),
            51
        );
        assert_eq!(
            assert_frink_chooses_what_llama_quantize_chose(
                SPLIT,
                MIXES,
                WIDE_QWEN35,
                GgmlType::F32
            ),
            63
        );
    }

    /// The tables exercise the rule: the fused file's `attn_qkv_gate`
    /// types are the split file's `attn_qkv` types layer by layer, and
    /// under Q4_K_M they are not one type (the `use_more_bits` pattern).
    #[test]
    fn the_qkv_tensors_follow_the_attn_v_arm_in_both_layouts() {
        let qkv = |table: &'static str, suffix: &str| -> Vec<[GgmlType; 3]> {
            rows::<3>(table)
                .into_iter()
                .filter(|r| r.name.ends_with(suffix))
                .map(|r| r.chosen.expect("quantized"))
                .collect()
        };
        let fused = qkv(FUSED, "attn_qkv_gate.weight");
        assert_eq!(fused, qkv(SPLIT, "attn_qkv.weight"));
        assert_eq!(fused.len(), 6);
        let q4km: std::collections::BTreeSet<_> =
            fused.iter().map(|c| format!("{:?}", c[0])).collect();
        assert_eq!(q4km.len(), 2, "Q4_K_M qkv types {q4km:?}");
    }
}
