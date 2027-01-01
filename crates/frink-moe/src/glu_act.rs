//! The activation an expert FFN runs between its `up` (and `gate`)
//! projections and its `down` projection, and the one place its
//! arithmetic is spelled.
//!
//! Split out of `lib.rs` when the fourth variant arrived. Three of the
//! four are a unit: SwiGLU, GeGLU, ReGLU. The fourth, xIELU, CARRIES
//! PARAMETERS -- four scalars that llama.cpp reads from the GGUF as
//! per-layer arrays (`apertus.cpp:6-9`) and hands to `ggml_xielu` per
//! layer (`:132-138`). So a `GluAct` is a value a LAYER has, not a
//! model, and `frink_models::ModelConfig::layer_ffn_act(il)` is the
//! accessor that answers it; the uniform case is the special case where
//! every layer answers the same thing.
//!
//! Adding a variant here is a non-exhaustive `match` at every consumer
//! in this crate and in `frink-models`, which is the point: the last
//! time an activation was added, six Metal launch sites had derived a
//! `gelu: bool` as `!is_swiglu()` and would have run it as GELU.

use frink_core::ggml_gelu::{vec_gelu, GeluTable};
use frink_core::mamba2::softplus;
use frink_core::matmul::{geglu, swiglu};

use crate::{SWIGLU_OAI_ALPHA, SWIGLU_OAI_LIMIT};

/// Which gated activation an expert's `down(act(gate(x)) * up(x))` FFN
/// uses.
///
/// A named type rather than a `bool` or an implicit default, and a
/// REQUIRED argument of [`run_expert`](crate::run_expert) /
/// [`run_expert_placed`](crate::run_expert_placed), because the
/// alternative already failed once: every routed-expert path in
/// `frink-models` hardcoded SwiGLU while only the dense arm consulted
/// `ModelConfig::ffn_activation`, so a GeGLU MoE would have computed the
/// wrong activation with nothing to notice. A caller cannot forget an
/// argument the compiler demands.
///
/// [`Geglu`](GluAct::Geglu) is `gelu(gate) * up` with ggml's GELU, the
/// tanh form from an f16 table (`frink_core::ggml_gelu`), which is what
/// `build_moe_ffn` does under `LLM_FFN_GELU` -- the real shape of
/// llama.cpp's `grok` (`src/models/grok.cpp`, `LLM_FFN_GELU` passed to
/// `build_moe_ffn`).
///
/// [`ReluSqr`](GluAct::ReluSqr) is `relu(up)^2`, for an FFN that has
/// NO gate at all: llama.cpp's `LLM_FFN_RELU_SQR` under `LLM_FFN_SEQ`
/// with a null gate (`arcee.cpp:123-128`, also `plm`, `nemotron`,
/// `jais2`, `nemotron-h`) is `down(relu(up(x))^2)`. The loader aliases
/// the expert's `gate` to its `up` matrix so the gated struct serves
/// it; [`GluAct::combine`] reads the `up` operand and ignores the
/// aliased gate, and [`GluAct::ungated`] lets the dense hot paths skip
/// the aliased matmul.
///
/// [`Reglu`](GluAct::Reglu) is `relu(gate) * up` on a REAL gate --
/// llama.cpp's `LLM_FFN_RELU` in `build_moe_ffn` with `gate_exps`
/// present, `ggml_reglu_split` (`llama-graph.cpp:2195-2197`,
/// `smallthinker.cpp:158`). It USED to be the spelling of `ReluSqr` as
/// well, "with the gate aliased to up", and that overload is the
/// defect the SmallThinker fixture found: `ungated()` answered
/// `relu(up)^2` for it, so `run_expert` skipped the gate matmul on a
/// model whose gate is a real tensor and computed `relu(up)^2` where
/// libllama computed `relu(gate) * up` -- silently, at full speed. The
/// two are two variants now; a variant whose meaning depends on what
/// the loader did to the weights is two structures that must agree
/// with nothing enforcing it. See `frink_core::matmul::reglu`.
///
/// [`Xielu`](GluAct::Xielu) is the second ungated one, and the first
/// that carries parameters: `down(xielu(up(x)))` with the four scalars
/// of THIS layer (`apertus.cpp:132-138`). The loader aliases gate to up
/// exactly as for `ReluSqr`, and [`GluAct::combine`] reads the `up`
/// operand and ignores the aliased gate -- there is no `f(gate) * up`
/// spelling of it, so every site that used to assume that shape
/// (`gate_fn`) is a `combine` now.
///
/// [`SwigluClamped`](GluAct::SwigluClamped) is SwiGLU with ONE scalar
/// that llama.cpp reads per layer (`step35.cpp:28-29`, and
/// `deepseek4` / `dflash` on their own engines) and applies in its
/// generic `build_ffn` / `build_moe_ffn` (`llama-graph.cpp:1751-1768`,
/// `:2146-2164`) whenever the layer's entry is above `1e-6`:
///
/// ```text
/// up  = clamp(up, -limit, limit)
/// act = min(silu(gate), limit)
/// out = act * up
/// ```
///
/// (the `else` branch there; the `swiglu_split` branch is DeepSeek-4's
/// own engine). Not the gpt-oss clamp, which is a different formula
/// with an `alpha` and a `+ 1`. A layer whose entry is zero runs plain
/// [`Swiglu`](GluAct::Swiglu), and `frink_models::act_layers` is what
/// decides that per layer.
///
/// Not `Eq`: two variants hold `f32`s. Every comparison in the tree is
/// `assert_eq!` on values, which wants only `PartialEq`.
/// Where the gate's clamp sits relative to the SiLU, which llama.cpp
/// decides by ARCHITECTURE and not by any key.
///
/// `llama-graph.cpp:2221-2241` (the routed experts) and `:1827-1847`
/// (the dense FFN and the shared experts) each branch: `LLM_ARCH_MAPLE`,
/// `LLM_ARCH_DEEPSEEK4`, `LLM_ARCH_HY_V4` and `LLM_ARCH_DFLASH` with a
/// nonzero `dsv4_hc_mult` call `ggml_swiglu_clamp`, whose CPU kernel is
/// `gate = min(g, limit); up = clamp(u, -limit, limit); out = gate *
/// sigmoid(gate) * up` (`ggml/src/ggml-cpu/ops.cpp:3450-3454`); every
/// other architecture takes the `else` branch, which clamps the SiLU's
/// OUTPUT instead.
///
/// The two agree wherever `silu(x) <= limit` and disagree above it, so
/// a fixture whose clamp never binds cannot tell them apart -- which is
/// how `maple` was first measured 0.12 off with everything else
/// already matching.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClampForm {
    /// `min(silu(gate), limit)` -- the generic `else` branch
    /// (`step35`).
    AfterSilu,
    /// `silu(min(gate, limit))` -- `ggml_swiglu_clamp` (`maple`,
    /// `deepseek4`, `hy_v4`, `dflash` with hyper-connections).
    BeforeSilu,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GluAct {
    /// `silu(gate) * up`.
    Swiglu,
    /// `min(silu(gate), limit) * clamp(up, -limit, limit)`, or with
    /// [`ClampForm::BeforeSilu`] `silu(min(gate, limit)) * clamp(up,
    /// -limit, limit)`. The two are NOT the same function and llama.cpp
    /// picks between them by architecture -- see [`ClampForm`].
    SwigluClamped {
        /// The layer's `swiglu_clamp_exp` / `_shexp` entry, above `1e-6`.
        limit: f32,
        /// Where the gate's clamp goes relative to the SiLU.
        form: ClampForm,
    },
    /// gpt-oss's `LLM_FFN_SWIGLU_OAI_MOE` ([`crate::swiglu_oai`]) at its
    /// constants: the limit does not bound the gate from below, and `up`
    /// has 1 added.
    SwigluOai,
    /// `beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb)`, `up` as it is
    /// where `lb` is 0 or less: llama.cpp's `LLM_FFN_SITU`
    /// ([`frink_core::matmul::situ`]).
    Situ {
        /// `activation.situ_beta`.
        beta: f32,
        /// `activation.situ_linear_beta`.
        linear_beta: f32,
    },
    /// `gelu(gate) * up`.
    Geglu,
    /// `gelu_erf(gate) * up`: llama.cpp's `LLM_FFN_GELU_ERF` under
    /// `LLM_FFN_PAR`, `ggml_geglu_erf_split` (`spark2_5` since
    /// `752103e9`, `spark2-5.cpp:122`). The exact GELU over `erff`
    /// (`frink_core::erf`), not [`Self::Geglu`]'s tanh form; no fused
    /// device kernel spells it.
    GegluErf,
    /// `relu(gate) * up`, on a real gate.
    Reglu,
    /// `relu(gate)^2 * up` on a real gate: `LLM_FFN_RELU_SQR` under
    /// `LLM_FFN_PAR` (`quark.cpp:229-233`, `llama-graph.cpp`'s `build_ffn`:
    /// relu, sqr, then the product). [`GluAct::ReluSqr`] is the same
    /// operator under `LLM_FFN_SEQ`, with no gate.
    RegluSqr,
    /// `relu(up)^2`; `gate` is an alias of `up` and is not read.
    ReluSqr,
    /// [`ReluSqr`](GluAct::ReluSqr) of `limit * tanh(up / limit)`:
    /// `build_relu_clamp` (`llama-graph.cpp:2214` at `752103e9`) with a
    /// positive `hparams.relu_clamp`. A soft bound: every positive
    /// activation bends, not only the ones past `limit`. `nemochonk`
    /// (`limit` 16) is its one graph, in the routed experts, the shared
    /// expert and the dense FFN alike. Reads `up` alone.
    ReluSqrTanh { limit: f32 },
    /// `gelu(up)`; `gate` is an alias of `up` and is not read --
    /// llama.cpp's `LLM_FFN_GELU` under `LLM_FFN_SEQ` with a null gate
    /// (`starcoder2.cpp:125-131`, `codeshell.cpp:120-126`), `ggml_gelu`
    /// as ggml's CPU runs it, from its f16 table
    /// (`frink_core::ggml_gelu`), as [`Self::Geglu`]'s gate is.
    GeluUngated,
    /// `gelu_erf(up)`, as [`Self::GeluUngated`] with the exact GELU:
    /// llama.cpp's `LLM_FFN_GELU_ERF` under `LLM_FFN_SEQ` with a null
    /// gate (`gptneox.cpp:48-54`, every size but 20B).
    GeluErfUngated,
    /// `xielu(up)` with this layer's parameters; `gate` is an alias of
    /// `up` and is not read.
    Xielu(XieluParams),
}

/// One layer's xIELU parameters, AFTER the fold `ggml_xielu` applies at
/// graph build (ggml.c:2837-2856).
///
/// llama.cpp stores the raw checkpoint scalars in `hparams` and folds
/// them when it builds the op:
///
/// ```text
/// alpha_n' = beta + softplus(alpha_n)      (op param 1)
/// alpha_p' = softplus(alpha_p)             (op param 2)
/// ```
///
/// with `softplus(x) = x > 20 ? x : ln(1 + e^x)`
/// (`ggml_compute_softplus_f32`, ggml-impl.h:107-109). The CPU op
/// (ggml-cpu/unary-ops.cpp:55-62) is then
///
/// ```text
/// x > 0:   alpha_p' * x * x + beta * x
/// x <= 0:  (expm1(min(x, eps)) - x) * alpha_n' + beta * x
/// ```
///
/// [`XieluParams::from_gguf`] takes the raw four and folds them once,
/// so the per-element function never recomputes a `ln(1 + e^x)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct XieluParams {
    /// `beta + softplus(alpha_n)`, the negative branch's slope.
    pub alpha_n: f32,
    /// `softplus(alpha_p)`, the positive branch's quadratic coefficient.
    pub alpha_p: f32,
    /// The linear term on both branches.
    pub beta: f32,
    /// The clamp on the negative branch's exponent, `min(x, eps)`.
    pub eps: f32,
}

impl XieluParams {
    /// Folds the four scalars as the GGUF carries them (and as the
    /// checkpoint's `act_fn.{alpha_n,alpha_p,beta,eps}` hold them) the
    /// way `ggml_xielu` does.
    pub fn from_gguf(alpha_n: f32, alpha_p: f32, beta: f32, eps: f32) -> Self {
        Self {
            alpha_n: beta + softplus(alpha_n),
            alpha_p: softplus(alpha_p),
            beta,
            eps,
        }
    }

    /// `op_xielu`, ggml-cpu/unary-ops.cpp:55-62, one element.
    #[inline]
    pub fn apply(self, x: f32) -> f32 {
        if x > 0.0 {
            self.alpha_p * x * x + self.beta * x
        } else {
            let min_x_eps = x.min(self.eps);
            (min_x_eps.exp_m1() - x) * self.alpha_n + self.beta * x
        }
    }
}

impl GluAct {
    /// The gated combine itself. One place, so a new variant is a
    /// compile error at every site instead of a silent SwiGLU.
    pub fn apply(self, gate: &[f32], up: &[f32]) -> Vec<f32> {
        match self {
            GluAct::Swiglu => swiglu(gate, up),
            GluAct::SwigluOai => crate::swiglu_oai(gate, up, SWIGLU_OAI_ALPHA, SWIGLU_OAI_LIMIT),
            GluAct::Geglu => geglu(gate, up),
            GluAct::Reglu => frink_core::matmul::reglu(gate, up),
            GluAct::Situ { beta, linear_beta } => {
                frink_core::matmul::situ_and_mul(gate, up, beta, linear_beta)
            }
            GluAct::GegluErf | GluAct::RegluSqr => gate
                .iter()
                .zip(up)
                .map(|(&g, &u)| self.combine(g, u))
                .collect(),
            GluAct::ReluSqr => relu_sqr(up),
            GluAct::ReluSqrTanh { limit } => relu_sqr_tanh(up, limit),
            GluAct::GeluUngated => gelu_row(up),
            GluAct::GeluErfUngated => gelu_erf_row(up),
            GluAct::SwigluClamped { .. } | GluAct::Xielu(_) => gate
                .iter()
                .zip(up)
                .map(|(&g, &u)| self.combine(g, u))
                .collect(),
        }
    }

    /// One element of [`Self::apply`], for callers that fuse the
    /// combine into a loop of their own
    /// (`cpu_moe_topk_parallel_slots`).
    ///
    /// This used to be `gate_fn() -> fn(f32) -> f32`, a function of the
    /// GATE alone that the caller multiplied by `up`. That shape cannot
    /// spell xIELU: with gate aliased to up, `xielu(gate) * up` is
    /// `xielu(up) * up`, which is the wrong function by a factor of the
    /// input. Taking both operands is the only signature all four fit.
    #[inline]
    pub fn combine(self, gate: f32, up: f32) -> f32 {
        match self {
            GluAct::Swiglu => frink_core::matmul::silu(gate) * up,
            GluAct::SwigluClamped { limit, form } => {
                let g = match form {
                    ClampForm::AfterSilu => frink_core::matmul::silu(gate).min(limit),
                    ClampForm::BeforeSilu => frink_core::matmul::silu(gate.min(limit)),
                };
                g * up.clamp(-limit, limit)
            }
            GluAct::SwigluOai => {
                crate::swiglu_oai_one(gate, up, SWIGLU_OAI_ALPHA, SWIGLU_OAI_LIMIT)
            }
            GluAct::Geglu => GeluTable::host().at(gate) * up,
            GluAct::Situ { beta, linear_beta } => {
                frink_core::matmul::situ(gate, up, beta, linear_beta)
            }
            GluAct::GegluErf => frink_core::erf::gelu_erf(gate) * up,
            GluAct::Reglu => frink_core::matmul::relu(gate) * up,
            GluAct::RegluSqr => relu_sqr_one(gate) * up,
            GluAct::ReluSqr => relu_sqr_one(up),
            GluAct::ReluSqrTanh { limit } => relu_sqr_one(tanh_bound(up, limit)),
            GluAct::GeluUngated => GeluTable::host().at(up),
            GluAct::GeluErfUngated => frink_core::erf::gelu_erf(up),
            GluAct::Xielu(p) => p.apply(up),
        }
    }

    /// Whether the fused device kernels, which only implement SwiGLU,
    /// may serve this activation.
    pub fn is_swiglu(self) -> bool {
        matches!(self, GluAct::Swiglu)
    }

    /// Whether the fused dense kernels that take a `gelu: bool` uniform
    /// may serve this activation, and what to pass them.
    ///
    /// `None` is a refusal, and it is the whole reason this exists: six
    /// launch sites in `decoder.rs` used to derive that flag as
    /// `!act.is_swiglu()`, which reads "not SwiGLU, therefore GELU" --
    /// true while the enum had two variants and silently wrong for the
    /// third, which those kernels would have run as GELU. A site that
    /// asks this question cannot get a `bool` for a variant no kernel
    /// implements.
    pub fn fused_kernel_gelu_flag(self) -> Option<bool> {
        match self {
            GluAct::Swiglu => Some(false),
            GluAct::Geglu => Some(true),
            GluAct::GegluErf
            | GluAct::Situ { .. }
            | GluAct::Reglu
            | GluAct::RegluSqr
            | GluAct::ReluSqr
            | GluAct::ReluSqrTanh { .. }
            | GluAct::GeluUngated
            | GluAct::GeluErfUngated
            | GluAct::SwigluClamped { .. }
            | GluAct::SwigluOai
            | GluAct::Xielu(_) => None,
        }
    }

    /// The elementwise function this activation applies to `up` ALONE
    /// when the loader has aliased `gate` to `up`, or `None` for a
    /// genuinely gated activation.
    ///
    /// The dense hot path (`run_expert`) uses it to skip the aliased
    /// gate matmul. Every other path runs `combine` on the aliased
    /// pair, which reads `up` alone for these two and is the same
    /// arithmetic -- `relu_sqr_reads_up_alone_and_reglu_reads_the_gate`
    /// and `xielu_ignores_the_aliased_gate` pin that.
    ///
    /// `Reglu` is `None`: its gate is real, and answering `ReluSqr` for
    /// it is exactly the bug the two variants exist to make
    /// unspellable.
    pub fn ungated(self) -> Option<Ungated> {
        match self {
            GluAct::Swiglu
            | GluAct::SwigluClamped { .. }
            | GluAct::SwigluOai
            | GluAct::Situ { .. }
            | GluAct::Geglu
            | GluAct::GegluErf
            | GluAct::Reglu
            | GluAct::RegluSqr => None,
            GluAct::ReluSqr => Some(Ungated::ReluSqr),
            GluAct::ReluSqrTanh { limit } => Some(Ungated::ReluSqrTanh { limit }),
            GluAct::GeluUngated => Some(Ungated::Gelu),
            GluAct::GeluErfUngated => Some(Ungated::GeluErf),
            GluAct::Xielu(p) => Some(Ungated::Xielu(p)),
        }
    }
}

/// The elementwise function [`GluAct::ungated`] hands back.
///
/// An enum rather than a `fn(&[f32]) -> Vec<f32>` because the xIELU
/// form has parameters and a plain function pointer cannot carry them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Ungated {
    /// `relu(x)^2`.
    ReluSqr,
    /// [`GluAct::ReluSqrTanh`].
    ReluSqrTanh { limit: f32 },
    /// `ggml_gelu(x)`, from ggml's table.
    Gelu,
    /// `ggml_gelu_erf(x)`.
    GeluErf,
    /// `xielu(x)` with the layer's parameters.
    Xielu(XieluParams),
}

impl Ungated {
    /// The function over a whole `up` projection.
    pub fn apply(self, up: &[f32]) -> Vec<f32> {
        match self {
            Ungated::ReluSqr => relu_sqr(up),
            Ungated::ReluSqrTanh { limit } => relu_sqr_tanh(up, limit),
            Ungated::Gelu => gelu_row(up),
            Ungated::GeluErf => gelu_erf_row(up),
            Ungated::Xielu(p) => up.iter().map(|&x| p.apply(x)).collect(),
        }
    }
}

fn gelu_row(up: &[f32]) -> Vec<f32> {
    let mut out = up.to_vec();
    vec_gelu(&mut out);
    out
}

fn gelu_erf_row(up: &[f32]) -> Vec<f32> {
    up.iter().map(|&x| frink_core::erf::gelu_erf(x)).collect()
}

/// `relu(x)^2`, elementwise: [`GluAct::ReluSqr`] over a whole
/// projection.
pub fn relu_sqr(up: &[f32]) -> Vec<f32> {
    up.iter().map(|&x| relu_sqr_one(x)).collect()
}

#[inline]
fn relu_sqr_one(x: f32) -> f32 {
    let r = frink_core::matmul::relu(x);
    r * r
}

/// `ggml_scale(ggml_tanh(ggml_scale(x, 1.0f/limit)), limit)`.
#[inline]
fn tanh_bound(x: f32, limit: f32) -> f32 {
    (x * (1.0 / limit)).tanh() * limit
}

/// [`GluAct::ReluSqrTanh`] over a whole `up` projection.
fn relu_sqr_tanh(up: &[f32], limit: f32) -> Vec<f32> {
    up.iter()
        .map(|&x| relu_sqr_one(tanh_bound(x, limit)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The fold and the two branches, against ggml's arithmetic written
    /// out by hand for one point on each side of zero and one inside
    /// the `eps` clamp.
    #[test]
    fn xielu_matches_ggml_s_op_on_both_branches_and_inside_eps() {
        let p = XieluParams::from_gguf(0.8, 0.8, 0.5, -0.3);
        let sp = |x: f32| (1.0 + x.exp()).ln();
        assert!((p.alpha_n - (0.5 + sp(0.8))).abs() < 1e-6);
        assert!((p.alpha_p - sp(0.8)).abs() < 1e-6);
        // Positive branch: alpha_p' x^2 + beta x.
        let x = 1.5f32;
        assert!((p.apply(x) - (p.alpha_p * x * x + 0.5 * x)).abs() < 1e-6);
        // Negative branch above eps: min(x, eps) = eps.
        let x = -0.1f32;
        let want = ((-0.3f32).exp_m1() - x) * p.alpha_n + 0.5 * x;
        assert!((p.apply(x) - want).abs() < 1e-6);
        // Negative branch below eps: min(x, eps) = x.
        let x = -2.0f32;
        let want = (x.exp_m1() - x) * p.alpha_n + 0.5 * x;
        assert!((p.apply(x) - want).abs() < 1e-6);
        // The softplus's large-x shortcut.
        assert_eq!(softplus(25.0), 25.0);
    }

    /// With the gate aliased to up, `apply` and `combine` must read the
    /// `up` operand and only it: a `Xielu` that read the gate would
    /// still pass on an aliased pair, so this feeds DIFFERENT gate and
    /// up vectors and pins that the gate has no effect.
    #[test]
    fn xielu_ignores_the_aliased_gate() {
        let p = XieluParams::from_gguf(0.2, 1.5, 0.75, -1e-6);
        let act = GluAct::Xielu(p);
        let up = [-1.0f32, -0.2, 0.0, 0.3, 2.0];
        let gate = [5.0f32; 5];
        let want: Vec<f32> = up.iter().map(|&x| p.apply(x)).collect();
        assert_eq!(act.apply(&gate, &up), want);
        for (i, &u) in up.iter().enumerate() {
            assert_eq!(act.combine(gate[i], u), want[i]);
        }
        assert_eq!(act.ungated().expect("ungated").apply(&up), want);
        assert_eq!(act.fused_kernel_gelu_flag(), None);
        assert!(!act.is_swiglu());
    }

    /// The two ReLU forms are two ops. `ReluSqr` reads `up` alone --
    /// fed DIFFERENT gate and up vectors, the gate has no effect, on
    /// `apply`, `combine` and the ungated shortcut alike -- and `Reglu`
    /// reads the gate and has NO shortcut. Before the split one variant
    /// was both, and `run_expert` computed `relu(up)^2` on
    /// SmallThinker's real gate.
    #[test]
    fn relu_sqr_reads_up_alone_and_reglu_reads_the_gate() {
        let up = [-1.0f32, -0.2, 0.0, 0.3, 2.0];
        let gate = [5.0f32, -5.0, 5.0, -5.0, 0.5];
        let sqr: Vec<f32> = up
            .iter()
            .map(|&x| if x > 0.0 { x * x } else { 0.0 })
            .collect();
        assert_eq!(GluAct::ReluSqr.apply(&gate, &up), sqr);
        for (i, &u) in up.iter().enumerate() {
            assert_eq!(GluAct::ReluSqr.combine(gate[i], u), sqr[i]);
        }
        assert_eq!(GluAct::ReluSqr.ungated().expect("ungated").apply(&up), sqr);

        let gated: Vec<f32> = gate
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| if g > 0.0 { g * u } else { 0.0 })
            .collect();
        assert_eq!(GluAct::Reglu.apply(&gate, &up), gated);
        for (i, &u) in up.iter().enumerate() {
            assert_eq!(GluAct::Reglu.combine(gate[i], u), gated[i]);
        }
        assert!(GluAct::Reglu.ungated().is_none(), "the gate is real");
        assert_ne!(gated, sqr, "the vectors must tell the two apart");
        for act in [GluAct::Reglu, GluAct::ReluSqr] {
            assert_eq!(act.fused_kernel_gelu_flag(), None);
            assert!(!act.is_swiglu());
        }
    }

    /// The clamp, against llama-graph.cpp:1751-1768 written out by
    /// hand: `up` is clamped on both sides, `silu(gate)` from above
    /// only, and the two multiply. A gate below the limit and an `up`
    /// inside it reduce to plain SwiGLU.
    #[test]
    fn clamped_swiglu_matches_llama_cpp_s_else_branch() {
        let act = GluAct::SwigluClamped {
            limit: 2.0,
            form: ClampForm::AfterSilu,
        };
        let silu = frink_core::matmul::silu;
        // Both clamps bite.
        assert!((act.combine(5.0, -7.0) - silu(5.0).min(2.0) * -2.0).abs() < 1e-6);
        assert!(
            (silu(5.0) - 2.0).abs() > 0.5,
            "the gate clamp must bite here"
        );
        // Neither bites: plain SwiGLU.
        assert!((act.combine(1.0, 1.5) - GluAct::Swiglu.combine(1.0, 1.5)).abs() < 1e-7);
        // A very negative gate is NOT clamped from below (min only).
        assert!((act.combine(-9.0, 1.0) - silu(-9.0)).abs() < 1e-7);
        assert!(!act.is_swiglu(), "no fused kernel spells the clamp");
        assert_eq!(act.fused_kernel_gelu_flag(), None);
        assert!(act.ungated().is_none());
    }

    /// `combine` is `apply` one element at a time for every variant --
    /// the site that fuses the loop (`cpu_moe_topk_parallel_slots`) and
    /// the sites that call `apply` must not disagree.
    #[test]
    fn combine_is_apply_elementwise_for_every_variant() {
        let gate = [-1.5f32, -0.4, 0.0, 0.7, 2.2];
        let up = [0.9f32, -1.1, 0.5, -0.3, 1.7];
        for act in [
            GluAct::Swiglu,
            GluAct::SwigluClamped {
                limit: 0.5,
                form: ClampForm::AfterSilu,
            },
            GluAct::Geglu,
            GluAct::GegluErf,
            GluAct::Reglu,
            GluAct::ReluSqr,
            GluAct::ReluSqrTanh { limit: 1.5 },
            GluAct::Xielu(XieluParams::from_gguf(0.8, 0.8, 0.5, -1e-6)),
        ] {
            let whole = act.apply(&gate, &up);
            for i in 0..gate.len() {
                let one = act.combine(gate[i], up[i]);
                assert!(
                    (whole[i] - one).abs() < 1e-6,
                    "{act:?} element {i}: apply {} vs combine {one}",
                    whole[i]
                );
            }
        }
    }

    /// The erf GeGLU is ggml's `geglu_erf` (`ggml-cpu/vec.h:1635-1640`)
    /// and not the tanh one: on a gate near 2 the two part by ~1e-4,
    /// which is what moved `spark2_5` against libllama at `752103e9`.
    /// No fused kernel or ungated shortcut may claim it.
    /// The bound is a `tanh`, not a `min`: it bends an activation below
    /// the limit too, and reads `up` alone.
    #[test]
    fn the_tanh_bound_is_soft_and_reads_up_alone() {
        let act = GluAct::ReluSqrTanh { limit: 16.0 };
        let up = [-40.0f32, -1.0, 0.0, 1.0, 8.0, 16.0, 400.0];
        let want: Vec<f32> = up
            .iter()
            .map(|&x| {
                let y = (16.0 * f64::from(x / 16.0).tanh()).max(0.0);
                (y * y) as f32
            })
            .collect();
        let got = act.apply(&[9.0; 7], &up);
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() <= 1e-5 * w.max(1.0), "{g} vs {w}");
        }
        assert!(64.0 - got[4] > 8.0, "8 is under the limit and still bends");
        assert_eq!(got[6], 256.0, "the bound itself");
        assert_eq!(act.ungated().expect("ungated").apply(&up), got);
        assert_eq!(act.fused_kernel_gelu_flag(), None);
    }

    #[test]
    fn geglu_erf_is_ggml_s_erf_form_and_not_the_tanh_one() {
        let gate = [-2.5f32, -0.3, 0.0, 1.0, 2.0];
        let up = [0.7f32, 1.1, -0.4, 1.0, 1.0];
        let want: Vec<f32> = gate
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| {
                0.5 * g * (1.0 + frink_core::erf::erff(g * std::f32::consts::FRAC_1_SQRT_2)) * u
            })
            .collect();
        assert_eq!(GluAct::GegluErf.apply(&gate, &up), want);
        let tanh = GluAct::Geglu.combine(2.0, 1.0);
        assert!((GluAct::GegluErf.combine(2.0, 1.0) - tanh).abs() > 5e-5);
        assert_eq!(GluAct::GegluErf.fused_kernel_gelu_flag(), None);
        assert!(GluAct::GegluErf.ungated().is_none());
        assert!(!GluAct::GegluErf.is_swiglu());
    }
}
