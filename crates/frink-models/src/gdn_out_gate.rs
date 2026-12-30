//! The activation of the gated delta net's output gate
//! (`build_norm_gated`), which is not the same function in every graph
//! that builds the block.
//!
//! `qwen35.cpp:171-178` multiplies each head's normed output by
//! `silu(z)`; `qwen4exp.cpp` by `sigmoid(z)`, its one numerical
//! difference from Qwen3.5's block. The Metal kernel takes either
//! (`frink_metal::gdn::GateAct`); the Vulkan one spells the first alone,
//! so a layer with the other stays off that stack.

use frink_core::ggml_f32::silu_row;
use frink_core::matmul::rms_norm;

use crate::gdn::sigmoid;

/// The graphs whose output gate is a sigmoid, with the line.
pub const SIGMOID_GATE_ARCHITECTURES: &[(&str, &str)] =
    &[("qwen4exp", "src/models/qwen4exp.cpp:842")];

/// What the output gate's logits `z` go through.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutGate {
    Silu,
    Sigmoid,
}

impl OutGate {
    /// The rule for `arch`.
    pub fn of(arch: &str) -> Self {
        if SIGMOID_GATE_ARCHITECTURES.iter().any(|(a, _)| *a == arch) {
            OutGate::Sigmoid
        } else {
            OutGate::Silu
        }
    }

    /// The Metal kernel's argument.
    #[cfg(feature = "metal")]
    pub fn metal(self) -> frink_metal::gdn::GateAct {
        match self {
            OutGate::Silu => frink_metal::gdn::GateAct::Silu,
            OutGate::Sigmoid => frink_metal::gdn::GateAct::Sigmoid,
        }
    }

    /// One token's gated output, written to `y`: per head of `norm.len()`
    /// values, `rms_norm(o, norm) * gate(z)`.
    pub fn norm_gated(self, o: &[f32], z: &[f32], norm: &[f32], rms_eps: f32, y: &mut [f32]) {
        let s = norm.len();
        for ((y, o), z) in y
            .chunks_exact_mut(s)
            .zip(o.chunks_exact(s))
            .zip(z.chunks_exact(s))
        {
            let gate = match self {
                OutGate::Silu => silu_row(z),
                OutGate::Sigmoid => z.iter().map(|&z| sigmoid(z)).collect(),
            };
            for ((y, o), g) in y.iter_mut().zip(rms_norm(o, norm, rms_eps)).zip(gate) {
                *y = o * g;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4exp_alone_gates_with_a_sigmoid() {
        let (o, norm) = ([3.0, 3.0, 5.0, 5.0], [2.0, 1.0]);
        let gated = |arch: &str, z: f32| {
            let mut y = [0.0; 4];
            OutGate::of(arch).norm_gated(&o, &[z; 4], &norm, 0.0, &mut y);
            y
        };
        // Each head normed on its own, and `silu(0)` closes the gate where
        // `sigmoid(0)` halves it.
        assert_eq!(gated("qwen4exp", 0.0), [1.0, 0.5, 1.0, 0.5]);
        assert_eq!(gated("qwen35", 0.0), [0.0; 4]);
        assert_eq!(OutGate::of("qwen35moe"), OutGate::Silu);
    }
}
