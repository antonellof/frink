//! F32 fixtures with their matrices stored as Q8_0, for a device whose
//! stacks have no kernel for F32.

use frink_core::weight_matrix::{QuantKind, WeightBytes, WeightMatrix};
use frink_models::decoder::ExpertBacking;
use frink_models::Decoder;

/// `m`, when it is F32, as Q8_0 with zeros up to `rows` and to a whole
/// block of columns.
pub fn store_as_q8_0(m: &mut WeightMatrix, rows: usize) {
    let Some(t) = m.f32_rows().filter(|_| m.cols() > 0) else {
        return;
    };
    let cols = m.cols().next_multiple_of(32);
    let mut data = Vec::new();
    for r in 0..rows {
        let mut row = vec![0f32; cols];
        if r < m.rows() {
            row[..m.cols()].copy_from_slice(&t.data[r * m.cols()..(r + 1) * m.cols()]);
        }
        data.extend(frink_quant::quantize_q8_0(&row));
    }
    *m = WeightMatrix::Quantized {
        data: WeightBytes::Owned(data),
        rows,
        cols,
        kind: QuantKind::Q8_0,
    };
}

/// `d` with the matrices the stack multiplies by stored as Q8_0: it has no
/// kernel for the fixtures' F32. An FFN whose width is not whole blocks
/// gets units that are always zero.
pub fn stored_as_q8_0(mut d: Decoder) -> Decoder {
    let hidden = d.config.hidden_dim;
    // A switched model's adapters are as wide as its FFN.
    if !hidden.is_multiple_of(32) || d.config.adapter_switch.is_some() {
        return d;
    }
    for layer in &mut d.layers {
        let a = &mut layer.attn;
        if a.o_proj.cols() % 32 == 0 {
            for m in [&mut a.q_proj, &mut a.k_proj, &mut a.v_proj, &mut a.o_proj] {
                let rows = m.rows();
                store_as_q8_0(m, rows);
            }
        }
        // These are as wide as the FFN, and keep the model off the stack.
        let moe = &layer.moe;
        if moe.ffn_sub_norm.is_some() || moe.dense_bias.is_some() || moe.expert_norms.is_some() {
            continue;
        }
        if let ExpertBacking::Resident(experts) = &mut layer.moe.experts {
            for e in experts {
                // A plain gated unit of F32 matrices, nothing else.
                let f32s = [&e.gate, &e.up, &e.down].map(|m| m.f32_rows().is_some());
                if f32s != [true; 3]
                    || e.gate.rows() != e.up.rows()
                    || e.gate.rows() != e.down.cols()
                    || [e.gate.cols(), e.up.cols(), e.down.rows()] != [hidden; 3]
                {
                    continue;
                }
                let units = e.gate.rows().next_multiple_of(32);
                store_as_q8_0(&mut e.gate, units);
                store_as_q8_0(&mut e.up, units);
                store_as_q8_0(&mut e.down, hidden);
            }
        }
    }
    d
}
