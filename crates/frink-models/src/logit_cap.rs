//! The FINAL LOGIT CAP: the one transform after the output head that
//! bounds every logit, in the two forms upstream graphs spell.
//!
//! ```text
//!   // Gemma-2/3, grok, muse-glimmer, muse-spark, beam, ...: final_logit_softcapping
//!   x = cap * tanh(x / cap)
//!
//!   // src/models/limite.cpp:255-261: final_logit_sigmoid_capping = {a, b, c}
//!   x = ggml_scale_bias(x, 1/c, b/c)   // x * (1/c) + b/c, one fused multiply-add
//!   x = ggml_sigmoid(x)                // 1 / (1 + expf(-x))
//!   x = ggml_scale(x, a)
//! ```
//!
//! One enum rather than a second field beside the tanh cap, because the
//! head paths hand ONE value to [`crate::decoder`]'s `Logits`, the only
//! constructor of a vocabulary of logits: a second field is a site that
//! forwards one and forgets the other, the shape this repo keeps
//! shipping.
//!
//! # Reach -- MEASURED
//!
//! `git grep final_logit_sigmoid_capping src/models` at the pin: one
//! graph, `limite.cpp`, read with `get_arr` (`:11`) into a
//! `std::array<float, 3>` zero-filled, applied only when `a != 0` and
//! `c != 0` (`:257`). A float array of more than three entries throws
//! (`llama-model-loader.cpp:384-386`), and so does any other element
//! type (`:368-382`); [`read_sigmoid_cap`] refuses both.
//!
//! # Where it is applied
//!
//! `Logits::from_output_head`, on the host. Every fused Metal head
//! launch folds the tanh cap into its own command buffer
//! (`WeightMatrix::apply_softcapped`) and has no sigmoid form, so a
//! [`LogitCap::Sigmoid`] keeps the head on the plain host path and the
//! fused stacks refuse the model (`Decoder::metal_can_serve_model`).

use frink_gguf::{GgufValue, TensorSource};

/// How the final logits are capped.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LogitCap {
    /// `cap * tanh(x / cap)`, `final_logit_softcapping`, positive.
    Tanh(f32),
    /// `scale * sigmoid((x + shift) / temperature)`
    /// (`limite.cpp:255-261`), with neither `scale` nor `temperature`
    /// zero.
    Sigmoid {
        scale: f32,
        shift: f32,
        temperature: f32,
    },
}

impl LogitCap {
    /// Caps `x` in place, in ggml's arithmetic.
    pub fn apply(self, x: &mut [f32]) {
        match self {
            LogitCap::Tanh(cap) => frink_core::matmul::softcap_inplace(x, cap),
            LogitCap::Sigmoid {
                scale,
                shift,
                temperature,
            } => {
                // `ggml_scale_bias` stores `1/c` and `b/c` as f32 op
                // params and runs one FMA per element
                // (`ggml_vec_mad1_f32`).
                let s = 1.0 / temperature;
                let b = shift / temperature;
                for v in x.iter_mut() {
                    let z = v.mul_add(s, b);
                    *v = (1.0 / (1.0 + (-z).exp())) * scale;
                }
            }
        }
    }

    /// Whether the cap preserves the order of the logits, which is what
    /// lets a fused head pass an argmax id through uncapped
    /// (`FoldedLmHead`). The tanh cap always does; the sigmoid cap only
    /// when `scale / temperature` is positive.
    pub fn is_increasing(self) -> bool {
        match self {
            LogitCap::Tanh(cap) => cap > 0.0,
            LogitCap::Sigmoid {
                scale, temperature, ..
            } => (scale > 0.0) == (temperature > 0.0),
        }
    }

    /// The tanh cap's value, for the fused head launches that fold it;
    /// `None` for a sigmoid cap, which no kernel spells.
    pub fn tanh(self) -> Option<f32> {
        match self {
            LogitCap::Tanh(cap) => Some(cap),
            LogitCap::Sigmoid { .. } => None,
        }
    }
}

/// `{arch}.final_logit_sigmoid_capping` as `limite.cpp:11,257` reads it,
/// where the architecture's graph reads it (`lines`): `Ok(None)` when
/// the key is absent or its first or third entry is zero (the cap is
/// off), `Err` with the reason for a file upstream throws on.
pub fn read_sigmoid_cap(
    file: &dyn TensorSource,
    arch: &str,
    lines: &str,
) -> Result<Option<LogitCap>, String> {
    let key = format!("{arch}.final_logit_sigmoid_capping");
    let Some(value) = file.metadata(&key) else {
        return Ok(None);
    };
    let GgufValue::Array(items) = value else {
        // `get_arr` with `required` false: a scalar is "not found",
        // and the cap stays zero (`llama-model-loader.cpp:358-363`).
        return Ok(None);
    };
    if items.len() > 3 {
        return Err(format!(
            "`{key}` has {} entries; {lines} reads it into three, and \
             llama-model-loader.cpp:384-386 throws on more",
            items.len()
        ));
    }
    let mut cap = [0.0f32; 3];
    for (slot, item) in cap.iter_mut().zip(items) {
        match item {
            GgufValue::F32(v) => *slot = *v,
            other => {
                return Err(format!(
                    "`{key}` holds {other:?}; {lines} reads a float32 array, and \
                     llama-model-loader.cpp:368-382 throws on any other element type"
                ))
            }
        }
    }
    let [scale, shift, temperature] = cap;
    Ok(
        (scale != 0.0 && temperature != 0.0).then_some(LogitCap::Sigmoid {
            scale,
            shift,
            temperature,
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_source::StubSource;

    /// The sigmoid cap against its formula, with a shift and a
    /// temperature that each move the answer: dropping the shift,
    /// dividing it by nothing, or taking the temperature as a multiplier
    /// all answer otherwise.
    #[test]
    fn the_sigmoid_cap_is_scale_times_sigmoid_of_the_shifted_tempered_logit() {
        let cap = LogitCap::Sigmoid {
            scale: 10.0,
            shift: -0.5,
            temperature: 2.5,
        };
        let raw = [-6.0f32, 0.5, 0.0, 3.0, 12.0];
        let mut got = raw;
        cap.apply(&mut got);
        for (g, x) in got.iter().zip(raw) {
            let want = 10.0 / (1.0 + (-((x as f64 - 0.5) / 2.5)).exp());
            assert!((*g as f64 - want).abs() < 1e-5, "{x}: {g} vs {want}");
        }
        // The shift moves the midpoint: x = -b is scale / 2.
        assert!((got[1] - 5.0).abs() < 1e-6);
        assert!(cap.is_increasing());
        assert!(!LogitCap::Sigmoid {
            scale: -1.0,
            shift: 0.0,
            temperature: 2.0
        }
        .is_increasing());
    }

    #[test]
    fn the_key_is_read_as_limite_reads_it() {
        let lines = "limite.cpp:11,257";
        let with = |v: GgufValue| {
            StubSource::with_tensors(&[]).with_key("limite.final_logit_sigmoid_capping", v)
        };
        let f = |xs: &[f32]| GgufValue::Array(xs.iter().map(|&x| GgufValue::F32(x)).collect());
        assert_eq!(
            read_sigmoid_cap(&StubSource::with_tensors(&[]), "limite", lines),
            Ok(None)
        );
        assert_eq!(
            read_sigmoid_cap(&with(f(&[10.0, -0.5, 2.5])), "limite", lines),
            Ok(Some(LogitCap::Sigmoid {
                scale: 10.0,
                shift: -0.5,
                temperature: 2.5
            }))
        );
        // Short: the temperature stays zero and the cap is off.
        assert_eq!(
            read_sigmoid_cap(&with(f(&[10.0, -0.5])), "limite", lines),
            Ok(None)
        );
        assert_eq!(
            read_sigmoid_cap(&with(f(&[0.0, 1.0, 2.0])), "limite", lines),
            Ok(None)
        );
        assert!(
            read_sigmoid_cap(&with(f(&[1.0, 2.0, 3.0, 4.0])), "limite", lines)
                .unwrap_err()
                .contains("4 entries")
        );
        let ints = GgufValue::Array(vec![GgufValue::U32(1); 3]);
        assert!(read_sigmoid_cap(&with(ints), "limite", lines)
            .unwrap_err()
            .contains("float32 array"));
    }
}
