//! The gate on a shared expert's output: `qwen2moe`, the Qwen3.5-style
//! MoE graphs and `clover_moe`.
//!
//! `ffn_gate_inp_shexp` is one `{n_embd}` row, so `ggml_mul_mat` makes
//! one logit of it with `ggml_vec_dot_f32` for a prompt and a token
//! alike (`tinyBLAS` refuses a single row). The graphs then differ in
//! how they spell the sigmoid of that logit, and the two round apart:
//! [`SharedGateForm`].

use std::sync::Arc;

use frink_core::ggml_f32::vec_dot;

/// How a graph turns the gate's logit into a weight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SharedGateForm {
    /// `ggml_sigmoid`: `1 / (1 + expf(-x))`.
    Sigmoid,
    /// `ggml_div(ggml_silu(x), x)` (`qwen2moe.cpp:142`). `ggml_silu` of
    /// one element is the scalar `x / (1 + expf(-x))` on every build
    /// but an SVE one. At `x == 0` ggml divides zero by zero; the limit,
    /// one half, stands here instead of its NaN.
    SiluOverInput,
}

impl SharedGateForm {
    /// The spelling of `arch`'s graph.
    pub fn for_architecture(arch: &str) -> Self {
        if arch == "qwen2moe" {
            SharedGateForm::SiluOverInput
        } else {
            SharedGateForm::Sigmoid
        }
    }

    fn weight(self, logit: f32) -> f32 {
        let d = 1.0 + (-logit).exp();
        match self {
            SharedGateForm::SiluOverInput if logit != 0.0 => (logit / d) / logit,
            _ => 1.0 / d,
        }
    }
}

/// One layer's `ffn_gate_inp_shexp` and its graph's [`SharedGateForm`].
pub struct SharedExpertGate {
    pub row: Arc<[f32]>,
    pub form: SharedGateForm,
}

impl SharedExpertGate {
    /// What one position's shared expert output is multiplied by.
    pub fn scale(&self, x: &[f32]) -> f32 {
        self.form.weight(vec_dot(&self.row, x))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_logit_is_ggmls_dot_and_the_two_sigmoids_round_apart() {
        let row: Vec<f32> = (0..48).map(|i| (i as f32 * 0.37).sin()).collect();
        let (mut dots, mut forms) = (0, 0);
        for s in 0..64 {
            let x: Vec<f32> = (0..48).map(|i| ((i + s) as f32 * 0.53).cos()).collect();
            let logit = vec_dot(&row, &x);
            let plain: f32 = row.iter().zip(&x).map(|(a, b)| a * b).sum();
            dots += usize::from(logit != plain);
            let gate = |form| {
                let row = row.clone().into();
                SharedExpertGate { row, form }.scale(&x)
            };
            let d = 1.0 + (-logit).exp();
            let (a, b) = (
                gate(SharedGateForm::Sigmoid),
                gate(SharedGateForm::SiluOverInput),
            );
            assert_eq!((a, b), (1.0 / d, logit / d / logit));
            forms += usize::from(a != b);
        }
        assert!(dots > 0 && forms > 0, "{dots} dots, {forms} forms apart");
        assert_eq!(SharedGateForm::SiluOverInput.weight(0.0), 0.5);
    }

    #[test]
    fn only_qwen2moe_divides_a_silu() {
        let form = SharedGateForm::for_architecture;
        assert_eq!(form("qwen2moe"), SharedGateForm::SiluOverInput);
        for arch in ["qwen35moe", "qwen3next", "clover_moe"] {
            assert_eq!(form(arch), SharedGateForm::Sigmoid, "{arch}");
        }
    }
}
