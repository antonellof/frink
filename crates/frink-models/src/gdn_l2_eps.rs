//! The epsilon of the gated delta net's q / k l2 norm
//! (`build_gdn_l2_norm`), which is not the same number in every graph
//! that builds the block.
//!
//! `qwen35.cpp:296-297`, `qwen35moe.cpp:493-494` and `qwen3next.cpp`
//! pass the model's RMS epsilon (`hparams.f_norm_rms_eps`);
//! `clover-moe.cpp:369-370` passes the LITERAL `1e-6f` and reads the RMS
//! epsilon only for its norms. On a file whose RMS epsilon is 1e-6 the
//! two agree; on any other they part, so the choice is a fact of the
//! architecture ([`FIXED_L2_EPS_ARCHITECTURES`]) and every reader of the
//! block asks [`L2Eps::value`] rather than reusing the RMS epsilon.
//!
//! The Metal branch, layer and prefill kernels take ONE epsilon for the
//! layer's norms and its l2 norms (`frink_metal::gdn_branch::
//! BranchWeights::eps`), so a layer whose two differ stays on the host
//! ([`L2Eps::device_agrees`]).

/// The graphs that pass a literal epsilon to the l2 norm, with the line.
pub const FIXED_L2_EPS_ARCHITECTURES: &[(&str, &str)] =
    &[("clover_moe", "src/models/clover-moe.cpp:369-370")];

/// Which epsilon a layer's q / k l2 norm takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum L2Eps {
    /// The model's RMS epsilon (`qwen35.cpp:296-297`).
    ModelRms,
    /// `1e-6f`, whatever the file says (`clover-moe.cpp:369-370`).
    Fixed1e6,
}

impl L2Eps {
    /// The rule for `arch`.
    pub fn of(arch: &str) -> Self {
        if FIXED_L2_EPS_ARCHITECTURES.iter().any(|(a, _)| *a == arch) {
            L2Eps::Fixed1e6
        } else {
            L2Eps::ModelRms
        }
    }

    /// The epsilon, given the model's RMS one.
    pub fn value(self, rms_eps: f32) -> f32 {
        match self {
            L2Eps::ModelRms => rms_eps,
            L2Eps::Fixed1e6 => 1e-6,
        }
    }

    /// Whether the one epsilon a device kernel takes is right for the
    /// l2 norms too.
    pub fn device_agrees(self, rms_eps: f32) -> bool {
        self.value(rms_eps) == rms_eps
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `clover-moe.cpp:369-370` is a literal; every other graph passes
    /// its RMS epsilon, and a device kernel is only handed a Clover
    /// layer whose RMS epsilon happens to be that literal.
    #[test]
    fn clover_alone_takes_the_literal() {
        assert_eq!(L2Eps::of("clover_moe").value(1e-5), 1e-6);
        assert_eq!(L2Eps::of("qwen35moe").value(1e-5), 1e-5);
        assert!(!L2Eps::of("clover_moe").device_agrees(1e-5));
        assert!(L2Eps::of("clover_moe").device_agrees(1e-6));
        assert!(L2Eps::of("qwen35").device_agrees(1e-5));
    }
}
