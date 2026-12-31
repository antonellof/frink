//! SSMax: a head's query times `s * log(pos + 1) + b`, with an `s` and a `b`
//! of its own (`mistral-large4.cpp:236-245`).

use std::sync::Arc;

/// One layer's `attn_ssmax`, or its `indexer_ssmax`.
pub struct HeadGain {
    /// `[heads]` each.
    pub s: Arc<[f32]>,
    pub b: Arc<[f32]>,
}

/// `log(pos + 1)` as the graph has it: the attention temperature's input is
/// `1 + log(pos + 1)`, and the 1 is taken off again in `f32`
/// (`llama-graph.cpp:325-330`).
pub fn log_position(pos: usize) -> f32 {
    ((pos as f32 as f64 + 1.0).ln() + 1.0) as f32 - 1.0
}

impl HeadGain {
    /// `q`, `[tokens][heads][width]` from position `start` on.
    pub(crate) fn apply(&self, q: &mut [f32], width: usize, start: usize) {
        let heads = self.s.len();
        for (i, token) in q.chunks_exact_mut(heads * width).enumerate() {
            let log = log_position(start + i);
            for ((head, s), b) in token.chunks_exact_mut(width).zip(&*self.s).zip(&*self.b) {
                let gain = log * s + b;
                head.iter_mut().for_each(|v| *v *= gain);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each head has its own scale, a token's is its position's, and
    /// position 0 leaves `b` alone.
    #[test]
    fn a_heads_gain_grows_with_the_logarithm_of_the_position() {
        let gain = HeadGain {
            s: [0.5, -2.0].into(),
            b: [1.0, 3.0].into(),
        };
        let mut q = vec![1.0; 2 * 2 * 3];
        gain.apply(&mut q, 3, 0);
        let ln2 = 2f32.ln();
        let want = [1.0, 3.0, 0.5 * ln2 + 1.0, -2.0 * ln2 + 3.0];
        for (head, want) in q.as_chunks::<3>().0.iter().zip(want) {
            assert!(
                head.iter().all(|v| (v - want).abs() < 1e-6),
                "{head:?} {want}"
            );
        }
        assert_eq!(log_position(0), 0.0);
        let mut later = vec![1.0; 6];
        gain.apply(&mut later, 3, 1);
        assert_eq!(later, q[6..]);
    }
}
