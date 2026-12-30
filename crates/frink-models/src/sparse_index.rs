//! The lightning indexer's two halves as `ggml_lightning_indexer` and
//! `ggml_top_k` compute them: a score per cached key, and the keys kept.
//! DeepSeek-V4 and V4.1 score compressed blocks with it, Qwen4 blocks of
//! pooled keys, NemoChonk positions.

use frink_core::ggml_f32::{running_sum, vec_dot};
use frink_core::kv_store::KvBuf;
use frink_core::par;

/// One query over the first `visible` rows of `keys`: the sum over the
/// heads of `max(q . k, 0) * w`. `q` is `[heads][width]`, and `weights`
/// one weight a head, already scaled by `1/sqrt(width * heads)`.
pub(crate) fn scores(q: &[f32], weights: &[f32], keys: &KvBuf, visible: usize) -> Vec<f32> {
    const CHUNK: usize = 64;
    let hd = q.len() / weights.len();
    let mut scores = vec![0f32; visible];
    par::chunks_mut(&mut scores, CHUNK, 1, |c, out| {
        let mut scratch = Vec::new();
        let first = c * CHUNK;
        let range = first * hd..(first + out.len()) * hd;
        let keys = keys.view().read(range, &mut scratch);
        for (s, k) in out.iter_mut().zip(keys.chunks_exact(hd)) {
            *s = q.chunks_exact(hd).zip(weights).fold(0.0, |sum, (q, &w)| {
                running_sum(sum, vec_dot(q, k).max(0.0), w)
            });
        }
    });
    scores
}

/// The `top_k` highest scores' indices, ascending. A tie keeps the lower
/// one (ADR 0009: `ggml_top_k` leaves the order of ties unspecified).
pub(crate) fn top(scores: &[f32], top_k: usize) -> Vec<usize> {
    let mut ids: Vec<usize> = (0..scores.len()).collect();
    if top_k < ids.len() {
        if top_k == 0 {
            return Vec::new();
        }
        ids.select_nth_unstable_by(top_k - 1, |&a, &b| {
            scores[b]
                .partial_cmp(&scores[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        ids.truncate(top_k);
        ids.sort_unstable();
    }
    ids
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_top_come_back_in_order_and_a_tie_keeps_the_lower() {
        let s = [0.5, 2.0, 0.0, 0.5, 3.0, 0.5];
        assert_eq!(top(&s, 3), vec![0, 1, 4]);
        assert_eq!(top(&s, 4), vec![0, 1, 3, 4]);
        assert_eq!(top(&s, 9), (0..6).collect::<Vec<_>>());
        assert_eq!(top(&s, 0), Vec::<usize>::new());
    }

    /// The sum over the heads is fused on arm64 and rounded twice on x86,
    /// as each reference build runs it. It fused on both, which put a
    /// score up to 3 ulp from libllama's on x86: enough to choose another
    /// block where two scores nearly tie.
    #[test]
    fn a_score_sums_its_heads_as_the_reference_build_does() {
        let (heads, hd, blocks) = (4, 8, 6);
        let wave = |n: usize, step: f32| -> Vec<f32> {
            (0..n).map(|i| (i as f32 * step + 0.3).sin()).collect()
        };
        let (q, w, k) = (
            wave(heads * hd, 0.37),
            wave(heads, 0.21),
            wave(blocks * hd, 0.53),
        );
        let mut rows = KvBuf::new(frink_core::kv_store::KvDtype::F32);
        rows.extend_from_f32(&k);
        let by_hand = |step: fn(f32, f32, f32) -> f32| -> Vec<f32> {
            k.chunks_exact(hd)
                .map(|k| {
                    let heads = q.chunks_exact(hd).zip(&w);
                    heads.fold(0.0, |sum, (q, &w)| step(sum, vec_dot(q, k).max(0.0), w))
                })
                .collect()
        };
        let fused = by_hand(|sum, a, b| a.mul_add(b, sum));
        let rounded = by_hand(|sum, a, b| sum + a * b);
        assert_ne!(fused, rounded, "the scores tell the two apart");
        let want = if cfg!(target_arch = "aarch64") {
            fused
        } else {
            rounded
        };
        assert_eq!(scores(&q, &w, &rows, blocks), want);
    }
}
