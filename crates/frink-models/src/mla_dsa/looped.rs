//! A range of layers that runs twice, with the same weights
//! (`glm-dsa.cpp:352-625` with `loop_end` set).
//!
//! The first pass is an ordinary one. The second stores rows of its own and
//! reads them through a window, together with what the first pass stored and
//! chose, under one softmax ([`super::attn::Reads::Again`]). Each pass ends
//! by moving from what it began with towards what it made, as far as a gate
//! says that reads what it began with, a number a token.

use std::ops::Range;
use std::sync::Arc;

use frink_core::matmul::rms_norm;
use frink_core::weight_matrix::WeightMatrix;
use frink_gguf::ShardedGguf;

use crate::gdn::sigmoid;
use crate::loader::LoadError;
use crate::models::deepseek4::graph::mul_mat;
use crate::models::deepseek4::load::Reader;

/// What the keys say of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopRange {
    pub layers: Range<usize>,
    /// The second pass' own positions a token reads, its own among them.
    pub window: usize,
}

/// The weight's product with the RMS-normed row, and a bias, under a sigmoid.
pub struct LoopGate {
    /// `[1][n_embd]`.
    pub w: WeightMatrix,
    pub bias: f32,
}

pub struct Looped {
    pub range: LoopRange,
    /// `loop_gate_0` and `loop_gate_1`, a pass each.
    pub gates: [LoopGate; 2],
    /// `[n_embd]` ones: the gates' norm has no weight.
    pub(super) ones: Arc<[f32]>,
}

/// One step of the walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Visit {
    /// The layer whose weights it runs.
    pub il: usize,
    /// On the second pass, the layer's place in the range.
    pub again: Option<usize>,
    /// The pass that begins with it, and the one that ends.
    pub begins: Option<usize>,
    pub ends: Option<usize>,
}

/// Step `v` of a walk that runs `range` twice.
pub fn visit(range: Option<&LoopRange>, v: usize) -> Visit {
    let Some(Range { start, end }) = range.map(|r| r.layers.clone()) else {
        return Visit {
            il: v,
            again: None,
            begins: None,
            ends: None,
        };
    };
    let width = end - start;
    let pass = |at: usize| [start, end].iter().position(|&p| p == at);
    Visit {
        il: if v < end { v } else { v - width },
        again: (end..end + width).contains(&v).then(|| v - end),
        begins: pass(v),
        ends: (v + 1).checked_sub(width).and_then(pass),
    }
}

/// `ggml_rms_norm`'s epsilon here (`:364`): no key sets it.
pub const GATE_EPS: f32 = f32::EPSILON;

impl LoopGate {
    /// Of every row of `x`.
    fn open(&self, ones: &[f32], x: &[f32]) -> Vec<f32> {
        let d = ones.len();
        let rows = x.chunks_exact(d);
        let normed: Vec<f32> = rows.flat_map(|r| rms_norm(r, ones, GATE_EPS)).collect();
        let raw = mul_mat(&self.w, &normed, x.len() / d);
        raw.into_iter().map(|g| sigmoid(g + self.bias)).collect()
    }
}

impl Looped {
    pub fn load(file: &ShardedGguf, range: LoopRange, n_embd: usize) -> Result<Self, LoadError> {
        let top = Reader::top(file);
        let gate = |i: usize| {
            Ok::<_, LoadError>(LoopGate {
                w: top.mat(&format!("loop_gate_{i}"), &[n_embd, 1])?,
                bias: top.named(&format!("loop_gate_{i}.bias"), &[1])?[0],
            })
        };
        Ok(Self {
            range,
            gates: [gate(0)?, gate(1)?],
            ones: vec![1.0; n_embd].into(),
        })
    }

    pub fn matrices(&self) -> impl Iterator<Item = (&WeightMatrix, &'static str)> {
        self.gates.iter().map(|g| (&g.w, "loop_gate"))
    }
}

/// What a pass on the host began with, and its gate.
pub struct Began {
    rows: Vec<f32>,
    open: Vec<f32>,
}

impl Began {
    pub fn new(looped: &Looped, pass: usize, rows: &[f32]) -> Self {
        Self {
            rows: rows.to_vec(),
            open: looped.gates[pass].open(&looped.ones, rows),
        }
    }

    /// `rows`, what the pass made, to `began + (rows - began) * open`.
    pub fn end(self, rows: &mut [f32]) {
        let d = rows.len() / self.open.len();
        let began = self.rows.chunks_exact(d).zip(&self.open);
        for (row, (began, open)) in rows.chunks_exact_mut(d).zip(began) {
            for (x, b) in row.iter_mut().zip(began) {
                *x = b + (*x - b) * open;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `:352-360`: the range twice in a row, and the layers after it once.
    #[test]
    fn the_range_runs_twice_and_the_rest_once() {
        let range = LoopRange {
            layers: 2..4,
            window: 5,
        };
        let steps: Vec<Visit> = (0..8).map(|v| visit(Some(&range), v)).collect();
        let layers: Vec<usize> = steps.iter().map(|s| s.il).collect();
        assert_eq!(layers, [0, 1, 2, 3, 2, 3, 4, 5]);
        let again: Vec<_> = steps.iter().map(|s| s.again).collect();
        let (n, one) = (None, Some(1));
        assert_eq!(again, [n, n, n, n, Some(0), one, n, n]);
        let begins: Vec<_> = steps.iter().map(|s| s.begins).collect();
        assert_eq!(begins, [n, n, Some(0), n, one, n, n, n]);
        let ends: Vec<_> = steps.iter().map(|s| s.ends).collect();
        assert_eq!(ends, [n, n, n, Some(0), n, one, n, n]);
    }

    /// A range of one layer begins and ends with it.
    #[test]
    fn a_range_of_one_layer() {
        let range = LoopRange {
            layers: 1..2,
            window: 5,
        };
        for (v, pass) in [(1, 0), (2, 1)] {
            let step = visit(Some(&range), v);
            assert_eq!(
                (step.il, step.begins, step.ends),
                (1, Some(pass), Some(pass))
            );
        }
    }
}
