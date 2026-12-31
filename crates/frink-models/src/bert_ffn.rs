//! What a BERT-family encoder computes between `ffn_up` and `ffn_down`
//! (`bert.cpp:176-208`). Its GELU is ggml's table, gated or not
//! (`frink_core::ggml_gelu`, #969), but for `modern-bert`'s, which is the
//! exact one.

use crate::bert_encoder::BertFfn;
use frink_core::erf::gelu_erf;
use frink_core::ggml_f32::silu_row;
use frink_core::ggml_gelu::{vec_gelu, GeluTable};

impl BertFfn {
    /// Whether `ffn_up` holds the gate too, `2 * n_ff` rows of it.
    pub(crate) fn gate_is_in_up(self) -> bool {
        match self {
            BertFfn::GeluSeq | BertFfn::SwigluPar | BertFfn::GegluPar => false,
            BertFfn::SwigluFusedUp
            | BertFfn::GegluFusedUp
            | BertFfn::GegluErfFusedUp
            | BertFfn::RegluFusedUp => true,
        }
    }

    /// Whether `ffn_gate` is a matrix of its own.
    pub(crate) fn has_gate(self) -> bool {
        matches!(self, BertFfn::SwigluPar | BertFfn::GegluPar)
    }

    /// `ffn_down`'s input. `up` is `ffn_up`'s output and `gate`
    /// `ffn_gate`'s, which only the two `Par` forms have.
    pub(crate) fn activate(self, mut up: Vec<f32>, gate: Option<&[f32]>, n_ff: usize) -> Vec<f32> {
        match self {
            BertFfn::GeluSeq => {
                vec_gelu(&mut up);
                up
            }
            BertFfn::SwigluPar | BertFfn::SwigluFusedUp => gated(up, gate, n_ff, silu_row),
            BertFfn::GegluErfFusedUp => gated(up, gate, n_ff, |row| {
                row.iter().map(|&x| gelu_erf(x)).collect()
            }),
            BertFfn::RegluFusedUp => gated(up, gate, n_ff, |row| {
                row.iter().map(|&x| x.max(0.0)).collect()
            }),
            BertFfn::GegluPar | BertFfn::GegluFusedUp => {
                let table = GeluTable::host();
                gated(up, gate, n_ff, |row| {
                    row.iter().map(|&x| table.at(x)).collect()
                })
            }
        }
    }
}

/// `act(gate) * up`, `act` over one row of the gate at a time, as ggml's
/// nodes run it (where a row ends decides which SiLU values are left over
/// from its lanes, [`silu_row`]). With no `gate`, each row of `up` is `2 * n_ff` wide
/// and its first half is the gate (`ggml_swiglu`, `ggml_geglu`).
fn gated(
    mut up: Vec<f32>,
    gate: Option<&[f32]>,
    n_ff: usize,
    act: impl Fn(&[f32]) -> Vec<f32>,
) -> Vec<f32> {
    let Some(gate) = gate else {
        let rows = up.chunks_exact(2 * n_ff);
        return rows
            .flat_map(|row| {
                let (gate, up) = row.split_at(n_ff);
                act(gate).into_iter().zip(up).map(|(g, u)| g * u)
            })
            .collect();
    };
    assert_eq!(gate.len(), up.len(), "one gate value a hidden value");
    for (up, gate) in up.chunks_exact_mut(n_ff).zip(gate.chunks_exact(n_ff)) {
        for (u, g) in up.iter_mut().zip(act(gate)) {
            *u *= g;
        }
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

    /// The SiLU is `ggml_vec_swiglu_f32`'s over one row of `n_ff`: a row of
    /// six has values left over from its lanes, whichever row it is.
    ///
    /// Sabotage: hand `act` the whole gate.
    #[test]
    fn a_swiglu_row_ends_where_ggmls_does() {
        let gate: Vec<f32> = (0..600).map(|i| (i as f32 * 0.37).sin() * 4.0).collect();
        let want: Vec<f32> = gate.chunks(6).flat_map(silu_row).collect();
        assert_ne!(want, silu_row(&gate), "the row length changes nothing here");
        let ones = vec![1.0; gate.len()];
        assert_eq!(BertFfn::SwigluPar.activate(ones, Some(&gate), 6), want);
        let rows = gate.chunks(6);
        let fused = rows.flat_map(|g| g.iter().copied().chain([1.0; 6]));
        let fused = BertFfn::SwigluFusedUp.activate(fused.collect(), None, 6);
        assert_eq!(fused, want);
    }

    #[test]
    fn a_swiglu_form_gates_with_silu() {
        let want = vec![silu_row(&[0.7])[0] * 2.0];
        let par = BertFfn::SwigluPar.activate(vec![2.0], Some(&[0.7]), 1);
        assert_eq!(par, want);
        let fused = BertFfn::SwigluFusedUp.activate(vec![0.7, 2.0], None, 1);
        assert_eq!(fused, want);
    }
}
