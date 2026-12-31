//! What a raw K·Q dot is multiplied by before the softmax, and the cap
//! it goes through: the `scale` and `logit_softcap` operands of
//! `ggml_flash_attn_ext`, which its kernels fold into one factor
//! (`scale /= logit_softcap`).

use std::borrow::Cow;

/// The score operands of one attention call, as the graph states them.
///
/// llama.cpp's graphs scale the score in one of two places: most pass
/// `kq_scale` to `build_attn`, and some (Gemma 1 to 3, Phi-2, Phi-3)
/// multiply Q first and pass 1. The two round differently, and a q8_0
/// cache quantizes whichever Q it is handed, so a caller states the one
/// its graph has instead of folding it into Q (#970).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Score {
    /// `None`: `1/sqrt(head_dim)`.
    scale: Option<f32>,
    /// Gemma-2's and Grok's `softcap * tanh(score / softcap)`.
    pub softcap: Option<f32>,
}

impl Score {
    /// `kq_scale = 1/sqrt(head_dim)`, what most graphs pass.
    pub const fn per_head_width(softcap: Option<f32>) -> Self {
        Self {
            scale: None,
            softcap,
        }
    }

    /// The graph's own `kq_scale`; 1 where it scaled Q itself.
    pub const fn scaled(kq_scale: f32, softcap: Option<f32>) -> Self {
        Self {
            scale: Some(kq_scale),
            softcap,
        }
    }

    /// The factor on the raw dot of heads `head_dim` wide.
    pub fn kq_scale(self, head_dim: usize) -> f32 {
        self.scale.unwrap_or_else(|| per_width(head_dim))
    }

    /// Q for a device kernel that has no scale operand (CUDA's) and always
    /// multiplies by `1/sqrt(head_dim)`: any other scale is folded into
    /// Q, which the host kernels never need.
    pub fn q_for_fixed_scale(self, q: &[f32], head_dim: usize) -> Cow<'_, [f32]> {
        match self.scale {
            None => Cow::Borrowed(q),
            Some(s) => {
                let fold = s * (head_dim as f32).sqrt();
                Cow::Owned(q.iter().map(|x| x * fold).collect())
            }
        }
    }
}

/// `1.0f / sqrtf(float(n_embd_head))`.
pub fn per_width(head_dim: usize) -> f32 {
    1.0 / (head_dim as f32).sqrt()
}

#[cfg(test)]
mod tests {
    use super::super::ggml_fa::tiled::causal_gqa_attention_prefill_tiled;
    use super::super::*;
    use crate::cache::PagedKvStore;
    use crate::kv_store::KvRows;

    const HEADS: usize = 2;
    /// `sqrt(64) = 8`, so folding a power of two into Q is exact and the
    /// two spellings must give the same bits.
    const HD: usize = 64;
    const T: usize = 70;

    fn draw(seed: u32, n: usize) -> Vec<f32> {
        let mut x = seed;
        (0..n)
            .map(|_| {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (x >> 9) as f32 / (1u32 << 23) as f32 - 0.5
            })
            .collect()
    }

    /// Every host kernel multiplies the raw dot by the scale it is given.
    /// One that kept its own `1/sqrt(head_dim)` would answer `plain`.
    #[test]
    fn every_host_kernel_applies_the_scale_it_is_given() {
        const SCALE: f32 = 0.5;
        let w = HEADS * HD;
        let q = draw(1, T * w);
        let round = |v: Vec<f32>| -> Vec<f32> {
            v.iter().map(|x| half::f16::from_f32(*x).to_f32()).collect()
        };
        let (k, v) = (round(draw(2, T * w)), round(draw(3, T * w)));
        let folded: Vec<f32> = q.iter().map(|x| x * SCALE * 8.0).collect();
        let last = (T - 1) * w..T * w;
        let mut store = PagedKvStore::new(T, 1, HEADS, HD);
        let mut paged = crate::cache::PagedKvCache::new();
        for t in 0..T {
            let row = t * w..(t + 1) * w;
            paged
                .push(&mut store, &k[row.clone()], &v[row])
                .expect("room for every row");
        }
        let row = |q: &[f32], s, graph| {
            let (k, v): (KvRows<'_>, KvRows<'_>) = ((&k[..]).into(), (&v[..]).into());
            causal_gqa_attention_row(
                &q[last.clone()],
                k,
                v,
                HEADS,
                HEADS,
                HD,
                HD,
                T,
                None,
                None,
                s,
                None,
                graph,
            )
        };
        let mul_mat = AttnGraph::MulMat {
            n_tokens: 1,
            first_cell: 0,
            packed_q: false,
        };
        type Kernel<'a> = Box<dyn Fn(&[f32], Score) -> Vec<f32> + 'a>;
        let kernels: [(&str, Kernel<'_>); 5] = [
            ("one-chunk", Box::new(|q, s| row(q, s, AttnGraph::Flash))),
            ("mul_mat", Box::new(|q, s| row(q, s, mul_mat))),
            (
                "paged",
                Box::new(|q, s| {
                    causal_gqa_attention_paged_sinks(
                        &q[last.clone()],
                        &store,
                        paged.block_table(),
                        HEADS,
                        HEADS,
                        HD,
                        T,
                        None,
                        None,
                        s,
                        None,
                        AttnGraph::Flash,
                    )
                }),
            ),
            (
                "blocked",
                Box::new(|q, s| {
                    causal_gqa_attention_prefill_shared_kv_split(
                        q, &k, &v, HEADS, HEADS, HD, HD, T, 0, s, None, None,
                    )
                }),
            ),
            (
                "tiled",
                Box::new(|q, s| {
                    causal_gqa_attention_prefill_tiled(
                        q, &k, &v, HEADS, HEADS, HD, HD, T, 0, s, None, None,
                    )
                }),
            ),
        ];
        for (name, run) in kernels {
            for cap in [None, Some(2.0)] {
                let got = run(&q, Score::scaled(SCALE, cap));
                assert_eq!(
                    got,
                    run(&folded, Score::per_head_width(cap)),
                    "{name} {cap:?}"
                );
                assert_ne!(got, run(&q, Score::per_head_width(cap)), "{name} {cap:?}");
            }
        }
    }

    #[test]
    fn a_fixed_scale_kernel_gets_q_untouched_or_folded() {
        let q = [1.0f32, -2.0];
        assert_eq!(&*Score::per_head_width(None).q_for_fixed_scale(&q, 64), &q);
        assert_eq!(
            &*Score::scaled(1.0, None).q_for_fixed_scale(&q, 64),
            &[8.0, -16.0]
        );
    }
}
