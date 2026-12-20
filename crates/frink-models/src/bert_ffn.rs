//! What a BERT-family encoder computes between `ffn_up` and `ffn_down`
//! (`bert.cpp:176-208`). Its GELU is ggml's table, gated or not
//! (`frink_core::ggml_gelu`, #969).

use crate::bert_encoder::BertFfn;
use frink_core::ggml_gelu::{vec_gelu, GeluTable};
use frink_core::matmul::silu;

impl BertFfn {
    /// `ffn_down`'s input. `up` is `ffn_up`'s output and `gate`
    /// `ffn_gate`'s, which only the two `Par` forms have.
    pub(crate) fn activate(self, mut up: Vec<f32>, gate: Option<&[f32]>, n_ff: usize) -> Vec<f32> {
        match self {
            BertFfn::GeluSeq => {
                vec_gelu(&mut up);
                up
            }
            BertFfn::SwigluPar | BertFfn::SwigluFusedUp => gated(up, gate, n_ff, silu),
            BertFfn::GegluPar | BertFfn::GegluFusedUp => {
                let table = GeluTable::host();
                gated(up, gate, n_ff, |x| table.at(x))
            }
        }
    }
}

/// `act(gate) * up`. With no `gate`, each row of `up` is `2 * n_ff` wide
/// and its first half is the gate (`ggml_swiglu`, `ggml_geglu`).
fn gated(
    mut up: Vec<f32>,
    gate: Option<&[f32]>,
    n_ff: usize,
    act: impl Fn(f32) -> f32,
) -> Vec<f32> {
    let Some(gate) = gate else {
        let rows = up.chunks_exact(2 * n_ff);
        return rows
            .flat_map(|row| {
                let (gate, up) = row.split_at(n_ff);
                gate.iter().zip(up).map(|(&g, u)| act(g) * u)
            })
            .collect();
    };
    assert_eq!(gate.len(), up.len(), "one gate value a hidden value");
    for (u, &g) in up.iter_mut().zip(gate) {
        *u *= act(g);
    }
    up
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every GELU form takes ggml's table and not the formula, and a fused
    /// row is split gate first.
    ///
    /// Sabotage: give a form `frink_core::matmul::gelu`.
    #[test]
    fn every_gelu_form_is_ggmls_table() {
        let table = GeluTable::host();
        let gate = [1.2345, -0.777, 2.3456, 0.3333];
        let up = [0.5, -2.0, 3.0, 1.5];
        let plain = gate.map(|g| table.at(g));
        assert_ne!(plain, gate.map(frink_core::matmul::gelu));
        let want: Vec<f32> = plain.iter().zip(up).map(|(g, u)| g * u).collect();

        assert_eq!(BertFfn::GeluSeq.activate(gate.to_vec(), None, 4), plain);
        let par = BertFfn::GegluPar.activate(up.to_vec(), Some(&gate), 4);
        assert_eq!(par, want);
        // Two rows of `[gate, up]`, each two wide.
        let fused = [
            gate[0], gate[1], up[0], up[1], gate[2], gate[3], up[2], up[3],
        ];
        let fused = BertFfn::GegluFusedUp.activate(fused.to_vec(), None, 2);
        assert_eq!(fused, want);
    }

    #[test]
    fn a_swiglu_form_gates_with_silu() {
        let want = vec![silu(0.7) * 2.0];
        let par = BertFfn::SwigluPar.activate(vec![2.0], Some(&[0.7]), 1);
        assert_eq!(par, want);
        let fused = BertFfn::SwigluFusedUp.activate(vec![0.7, 2.0], None, 1);
        assert_eq!(fused, want);
    }
}
