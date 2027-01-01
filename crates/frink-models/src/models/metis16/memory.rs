//! The depth memory (`metis16.cpp:200-259`): what a token met on its way
//! through the layers, for the layers that follow. Each token has its own and
//! starts with none.
//!
//! An attention layer writes an entry after its experts, and so does the end
//! of a pass. Every layer, and the end of a pass, first reads all the entries
//! there are, each stream with a query of its own, and adds what it gets
//! through a gate.

use std::sync::Arc;

use frink_core::ggml_f32::{mul_mat_col, silu_row, soft_max, vec_sum};
use frink_core::weight_matrix::WeightMatrix;

use super::moe::Routed;
use crate::learned_streams::{self, Streams};
use crate::models::deepseek4::graph::mul_mat;

/// A matrix and the bias that follows it.
pub struct Affine {
    pub w: WeightMatrix,
    pub b: Arc<[f32]>,
}

impl Affine {
    fn rows(&self, x: &[f32], n: usize) -> Vec<f32> {
        let mut y = mul_mat(&self.w, x, n);
        add_bias(&mut y, &self.b);
        y
    }
}

fn add_bias(y: &mut [f32], b: &[f32]) {
    for row in y.chunks_exact_mut(b.len()) {
        add(row, b);
    }
}

fn add(y: &mut [f32], x: &[f32]) {
    y.iter_mut().zip(x).for_each(|(y, x)| *y += x);
}

/// `ggml_vec_sigmoid_f32`.
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// A sum of products with one bias, over whichever inputs there are. An
/// absent one is no term at all.
pub struct Joined {
    /// By the stream mean, what was read, what the pass changed, and the
    /// last: the routing history, or the continuation's routing features.
    pub parts: [WeightMatrix; 4],
    pub b: Arc<[f32]>,
}

impl Joined {
    fn rows(&self, inputs: [Option<&[f32]>; 4], n: usize) -> Vec<f32> {
        let mut terms = self.parts.iter().zip(inputs);
        let (first, state) = terms.next().expect("four parts");
        let mut sum = mul_mat(first, state.expect("there always is a state"), n);
        for (part, x) in terms {
            if let Some(x) = x {
                add(&mut sum, &mul_mat(part, x, n));
            }
        }
        add_bias(&mut sum, &self.b);
        sum
    }
}

pub struct DepthMemory {
    pub state_write: WeightMatrix,
    /// Over `[summary | entropy | confidence | continuation]`.
    pub meta_write: WeightMatrix,
    /// `[n_pass * (attention layers + 1)][n_mem]`, by running entry.
    pub entry_bias: Arc<[f32]>,
    pub query: Affine,
    pub key: Affine,
    pub value: Affine,
    pub out: Affine,
    /// `[n_stream][n_embd]`, and a bias a stream.
    pub gate: Arc<[f32]>,
    pub gate_b: Arc<[f32]>,
    pub route: Joined,
}

/// The entries of every token of a ubatch.
#[derive(Default)]
pub struct Bank {
    /// Entry by entry, `[n_tokens][n_mem]`.
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

impl DepthMemory {
    pub fn matrices(&self) -> Vec<(&WeightMatrix, &'static str)> {
        vec![
            (&self.state_write, "depth_mem_state_write"),
            (&self.meta_write, "depth_mem_meta_write"),
            (&self.query.w, "depth_mem_query"),
            (&self.key.w, "depth_mem_key"),
            (&self.value.w, "depth_mem_value"),
            (&self.out.w, "depth_mem_out"),
            (&self.route.parts[0], "depth_mem_route_state"),
            (&self.route.parts[1], "depth_mem_route_retr"),
            (&self.route.parts[2], "depth_mem_route_diff"),
            (&self.route.parts[3], "depth_mem_route_hist"),
        ]
    }

    /// `mem_read`: blends what each stream finds into it, and returns the
    /// mean over the streams of what they found, ahead of the gate. `None`
    /// where there is no entry yet.
    pub fn read(&self, bank: &Bank, streams: &mut Streams, n: usize) -> Option<Vec<f32>> {
        if bank.keys.is_empty() {
            return None;
        }
        let (n_mem, d) = (self.query.b.len(), self.out.b.len());
        let (n_entry, n_s) = (bank.keys.len(), self.gate_b.len());
        // `[n_tokens][n_stream][n_embd]`, as the products take them.
        let mut x = Vec::with_capacity(n * n_s * d);
        for t in 0..n {
            for plane in streams.planes() {
                x.extend_from_slice(&plane[t * d..(t + 1) * d]);
            }
        }
        let queries = self.query.rows(&x, n * n_s);
        let scale = 1.0 / (n_mem as f32).sqrt();
        let mut found = Vec::with_capacity(n * n_s * n_mem);
        for (t, queries) in queries.chunks_exact(n_s * n_mem).enumerate() {
            let at = t * n_mem..(t + 1) * n_mem;
            let keys: Vec<f32> = bank
                .keys
                .iter()
                .flat_map(|k| &k[at.clone()])
                .copied()
                .collect();
            // A row a channel, across the entries.
            let values: Vec<f32> = at
                .flat_map(|c| bank.values.iter().map(move |v| v[c]))
                .collect();
            for q in queries.chunks_exact(n_mem) {
                let mut share = mul_mat_col(&keys, n_mem, q, n_s);
                soft_max(&mut share, scale);
                found.extend(mul_mat_col(&values, n_entry, &share, n_s));
            }
        }
        let found = self.out.rows(&found, n * n_s);

        let mut by_stream = vec![Vec::with_capacity(n * d); n_s];
        for (i, (x, found)) in x.chunks_exact(d).zip(found.chunks_exact(d)).enumerate() {
            let (t, s) = (i / n_s, i % n_s);
            let terms: Vec<f32> = x
                .iter()
                .zip(&self.gate[s * d..(s + 1) * d])
                .map(|(x, w)| x * w)
                .collect();
            let gate = sigmoid(vec_sum(&terms) + self.gate_b[s]);
            let row = &mut streams.planes_mut()[s][t * d..(t + 1) * d];
            row.iter_mut()
                .zip(found)
                .for_each(|(x, found)| *x += found * gate);
            by_stream[s].extend_from_slice(found);
        }
        Some(learned_streams::mean(&by_stream))
    }

    /// `mem_write`: one more entry, from the streams' mean and what the
    /// experts left. `cont` is the continuation the token last had, `None`
    /// before its first.
    pub fn write(&self, bank: &mut Bank, state: &[f32], left: &Routed, cont: Option<&[f32]>) {
        let n = left.entropy.len();
        let n_route = left.summary.len() / n;
        let mut meta = Vec::with_capacity(n * (n_route + 3));
        for (t, summary) in left.summary.chunks_exact(n_route).enumerate() {
            meta.extend_from_slice(summary);
            meta.extend([
                left.entropy[t],
                left.confidence[t],
                cont.map_or(0.0, |c| c[t]),
            ]);
        }
        let mut entry = mul_mat(&self.state_write, state, n);
        add(&mut entry, &mul_mat(&self.meta_write, &meta, n));
        let (n_mem, at) = (self.query.b.len(), bank.keys.len());
        add_bias(&mut entry, &self.entry_bias[at * n_mem..(at + 1) * n_mem]);
        bank.keys.push(self.key.rows(&entry, n));
        bank.values.push(self.value.rows(&entry, n));
    }

    /// `route_features`: of the streams' mean, what was read, what the pass
    /// changed (at its end only) and the routing history.
    pub fn features(&self, inputs: [Option<&[f32]>; 4], n: usize) -> Vec<f32> {
        let mut f = self.route.rows(inputs, n);
        f.iter_mut().for_each(|x| *x = x.tanh());
        f
    }
}

/// The head that reads where a pass left the token (`:373-384`). Nothing stops
/// on it: the value only goes into the memory.
pub struct Continuation {
    pub hidden: Joined,
    /// One row.
    pub output: Affine,
}

/// `sqrt(mean(x^2))` as the graph spells it.
fn rms(x: &[f32]) -> f32 {
    let squares: Vec<f32> = x.iter().map(|x| x * x).collect();
    (vec_sum(&squares) / x.len() as f32).sqrt()
}

impl Continuation {
    pub fn matrices(&self) -> Vec<(&WeightMatrix, &'static str)> {
        vec![
            (&self.hidden.parts[0], "cont_hidden_state"),
            (&self.hidden.parts[1], "cont_hidden_retr"),
            (&self.hidden.parts[2], "cont_hidden_diff"),
            (&self.hidden.parts[3], "cont_hidden_route"),
            (&self.output.w, "cont_output"),
        ]
    }

    /// A value a token, its logit held within `limit` on either side.
    pub fn read(
        &self,
        state: &[f32],
        retrieved: &[f32],
        diff: &[f32],
        features: &[f32],
        limit: f32,
        n: usize,
    ) -> Vec<f32> {
        let inputs = [Some(state), Some(retrieved), Some(diff), Some(features)];
        let h = self.hidden.rows(inputs, n);
        let h: Vec<f32> = h
            .chunks_exact(self.hidden.b.len())
            .flat_map(silu_row)
            .collect();
        let d = state.len() / n;
        self.output
            .rows(&h, n)
            .iter()
            .zip(state.chunks_exact(d).zip(diff.chunks_exact(d)))
            .map(|(logit, (state, diff))| {
                let moved = (rms(diff) / rms(state).max(1.0e-6)).tanh();
                sigmoid((logit + (moved - 0.5)).clamp(-limit, limit))
            })
            .collect()
    }
}
