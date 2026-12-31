//! The score operands of an attention kernel, and the query as ggml-metal
//! holds it.
//!
//! ggml-metal's flash attention copies the query to threadgroup memory as
//! `half` (`FA_TYPES`, `kernels/fa_vec_f16.metal`) and scales the score
//! after the dot. So the query is rounded before `kq_scale` and after a
//! scale the graph puts on Q itself (Gemma 1 to 3, Phi-2, Phi-3), and
//! the kernels take the two apart: folding one into the other changes
//! which bits are rounded away. A width ggml-metal has no kernel for runs
//! on ggml's CPU, whose f16 dot reads the query in f32, and so does an
//! attention with a bias ([`ggml_metal_runs`]).

/// The score operands of one attention call, as the graph states them
/// (`frink_core::attention::Score`, which this crate is below).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Score {
    /// `None`: `1/sqrt(head_dim)`.
    scale: Option<f32>,
    /// The graph multiplies Q by the scale and passes `kq_scale = 1`.
    on_query: bool,
    /// The graph calls flash attention.
    flash: bool,
    /// The values' width where it is not the keys'.
    v_width: Option<u32>,
    /// Gemma-2's `softcap * tanh(score / softcap)`.
    softcap: Option<f32>,
}

impl Score {
    /// `kq_scale = 1/sqrt(head_dim)`, what most graphs pass.
    pub const fn per_head_width(softcap: Option<f32>) -> Self {
        Self {
            scale: None,
            on_query: false,
            flash: true,
            v_width: None,
            softcap,
        }
    }

    /// The graph's own `kq_scale`; 1 where the caller scaled Q.
    pub const fn scaled(kq_scale: f32, softcap: Option<f32>) -> Self {
        Self {
            scale: Some(kq_scale),
            ..Self::per_head_width(softcap)
        }
    }

    /// A graph that scales Q after RoPE, by `scale` or
    /// `1/sqrt(head_dim)`. The kernel does it as it loads Q.
    pub const fn on_query(scale: Option<f32>, softcap: Option<f32>) -> Self {
        Self {
            scale,
            on_query: true,
            ..Self::per_head_width(softcap)
        }
    }

    /// Whether the graph calls flash attention: without it ggml multiplies
    /// matrices, one query row at a time in f32.
    pub const fn with_flash(self, flash: bool) -> Self {
        Self { flash, ..self }
    }

    /// Rows whose first `v_width` channels are the values and all of them
    /// the keys, as a latent cache's.
    pub const fn with_values(self, v_width: u32) -> Self {
        Self {
            v_width: Some(v_width),
            ..self
        }
    }

    /// The kernels' operands for keys `k_width` wide.
    pub(crate) fn args(self, k_width: u32) -> ScoreArgs {
        let v_width = self.v_width.unwrap_or(k_width);
        let scale = self.scale.unwrap_or(1.0 / (k_width as f32).sqrt());
        let (q_scale, scale) = if self.on_query {
            (scale, 1.0)
        } else {
            (1.0, scale)
        };
        ScoreArgs {
            q_scale,
            scale,
            softcap: self.softcap.filter(|&c| c > 0.0).unwrap_or(0.0),
            half_query: u32::from(self.flash && ggml_metal_runs(k_width, v_width)),
        }
    }
}

impl Default for Score {
    fn default() -> Self {
        Self::per_head_width(None)
    }
}

impl From<Option<f32>> for Score {
    fn from(softcap: Option<f32>) -> Self {
        Self::per_head_width(softcap)
    }
}

/// `ScoreArgs` of [`score_msl`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ScoreArgs {
    pub q_scale: f32,
    pub scale: f32,
    pub softcap: f32,
    pub half_query: u32,
}

impl ScoreArgs {
    /// For an attention with a bias, which ggml-metal does not run.
    pub(crate) fn on_ggmls_cpu(self) -> Self {
        Self {
            half_query: 0,
            ..self
        }
    }
}

/// Whether ggml-metal has a flash-attention kernel for keys `k` wide with
/// values `v` wide (`ggml_metal_device_supports_op`,
/// `GGML_OP_FLASH_ATTN_EXT`). Its scheduler gives any other to the CPU.
fn ggml_metal_runs(k: u32, v: u32) -> bool {
    matches!(
        k,
        32 | 40 | 48 | 64 | 72 | 80 | 96 | 112 | 128 | 192 | 256 | 320 | 512 | 576
    ) && (k == v
        || matches!(
            (k, v),
            (96, 64) | (128, 96) | (192, 128) | (320, 256) | (576, 512)
        ))
}

/// The head of every attention kernel's source: its score operands, and
/// the one way to read a query.
macro_rules! score_msl {
    () => {
        r#"
#include <metal_stdlib>
using namespace metal;

struct ScoreArgs {
    float q_scale;
    float scale;
    float softcap;
    uint half_query;
};

// The query the scores are taken with: scaled where the graph scales it,
// then rounded to half where ggml-metal's kernel does.
inline float4 load_query(float4 q, constant ScoreArgs& a) {
    const float4 s = q * a.q_scale;
    return a.half_query != 0u ? float4(half4(s)) : s;
}
inline float load_query(float q, constant ScoreArgs& a) {
    const float s = q * a.q_scale;
    return a.half_query != 0u ? float(half(s)) : s;
}
"#
    };
}
pub(crate) use score_msl;

#[cfg(test)]
mod tests {
    use super::*;

    /// Each graph's scale lands on its own side of the rounding.
    #[test]
    fn the_scale_stays_on_the_side_of_the_rounding_the_graph_has_it() {
        let own = 1.0 / 96f32.sqrt();
        let of = |s: Score| {
            let a = s.args(96);
            (a.q_scale, a.scale, a.softcap)
        };
        assert_eq!(of(Score::per_head_width(None)), (1.0, own, 0.0));
        assert_eq!(of(Score::scaled(0.3, Some(50.0))), (1.0, 0.3, 50.0));
        assert_eq!(of(Score::on_query(None, None)), (own, 1.0, 0.0));
        assert_eq!(of(Score::on_query(Some(0.3), None)), (0.3, 1.0, 0.0));
    }

    /// The query is rounded only where ggml-metal runs the attention.
    #[test]
    fn a_width_ggml_metal_lacks_keeps_its_query_in_f32() {
        let half = |s: Score, k, v| s.with_values(v).args(k).half_query == 1;
        let flash = Score::per_head_width(None);
        for (k, v) in [(64, 64), (576, 576), (576, 512), (96, 64)] {
            assert!(half(flash, k, v), "{k} {v}");
            assert!(!half(flash.with_flash(false), k, v), "{k} {v}");
        }
        for (k, v) in [(20, 20), (20, 12), (160, 160), (128, 64), (64, 96)] {
            assert!(!half(flash, k, v), "{k} {v}");
        }
        assert_eq!(flash.args(64).on_ggmls_cpu().half_query, 0);
    }
}
