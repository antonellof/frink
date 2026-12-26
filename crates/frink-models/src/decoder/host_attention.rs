//! The host attention kernels the decoder bodies call: the blocked
//! prefill attention and the single-query GQA reduction.

use frink_core::attention::ggml_fa::tiled;
use frink_core::attention::{
    causal_gqa_attention_prefill_shared_kv_split, causal_gqa_attention_row, Score,
};
use frink_core::kv_store::{KvDtype, KvRows, KvTypes};

#[cfg(any(feature = "cuda", feature = "rocm"))]
use super::cuda_gqa_enabled;
use super::Decoder;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use frink_core::attention::AttnGraph;

impl Decoder {
    /// The blocked prefill attention, on the GPU when this shape is one
    /// the Metal flash kernel serves and on the Rayon host kernel
    /// otherwise, which is the ONE place that choice is made.
    ///
    /// It is reached only by layers the FUSED Metal attention block
    /// cannot take -- a gated softmax attention, a V width that differs
    /// from K's, a projection with no Metal launch -- so the layer's
    /// Q, K and V are on the host either way and there is nothing to
    /// fuse; what is left is whether the `n_q x n_kv` score matrix is
    /// built by six cores or by the GPU. On Bonsai's 16 attention
    /// layers that matrix is the largest single host cost of a prefill
    /// (`dot_f32`, `pv_tile` and `qk_tile` are 11178 of a sampled
    /// prefill's top-of-stack against 1504 for the next thing).
    ///
    /// The refusals are the kernel's, not a guess: it takes no ALiBi
    /// slopes, no attention sink and one head width for K and V, and a
    /// shape it does not serve falls through to the host body below
    /// rather than being approximated. A sliding window it takes, with
    /// the host body's meaning: query `b` sits at cache row
    /// `base_seq_len + b` and reads the `window` rows ending there.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefill_attention_blocked(
        &self,
        q_batch: &[f32],
        cache_k: &[f32],
        cache_v: &[f32],
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        v_head_dim: usize,
        batch_size: usize,
        base_seq_len: usize,
        score: Score,
        window: Option<usize>,
        types: KvTypes,
    ) -> Vec<f32> {
        #[cfg(feature = "metal")]
        if self.metal_takes_blocked_prefill(head_dim, v_head_dim) {
            if let Ok(out) = frink_metal::attn::launch_gqa_prefill_host_ex(
                &score.q_for_fixed_scale(q_batch, head_dim),
                cache_k,
                cache_v,
                n_heads,
                n_kv_heads,
                head_dim,
                batch_size,
                base_seq_len,
                score.softcap,
                window,
            ) {
                return out;
            }
        }
        // An f16 store from 64 query rows: ggml's tiled flash attention,
        // the arithmetic llama.cpp's CPU runs for this batch (#584).
        if types == KvTypes::same(KvDtype::F16) && tiled::takes_tiled(batch_size, v_head_dim) {
            return tiled::causal_gqa_attention_prefill_tiled(
                q_batch,
                cache_k,
                cache_v,
                n_heads,
                n_kv_heads,
                head_dim,
                v_head_dim,
                batch_size,
                base_seq_len,
                score,
                window,
                self.alibi_slopes.as_deref(),
            );
        }
        causal_gqa_attention_prefill_shared_kv_split(
            q_batch,
            cache_k,
            cache_v,
            n_heads,
            n_kv_heads,
            head_dim,
            v_head_dim,
            batch_size,
            base_seq_len,
            score,
            window,
            self.alibi_slopes.as_deref(),
        )
    }

    /// Whether the blocked prefill attention goes to the Metal flash
    /// kernel ([`Self::prefill_attention_blocked`]'s first arm).
    fn metal_takes_blocked_prefill(&self, head_dim: usize, v_head_dim: usize) -> bool {
        #[cfg(feature = "metal")]
        {
            self.alibi_slopes.is_none()
                && v_head_dim == head_dim
                && frink_core::weight_matrix::metal_dense_enabled()
        }
        #[cfg(not(feature = "metal"))]
        {
            let _ = (head_dim, v_head_dim);
            false
        }
    }

    /// Whether a host prefill batch of `batch_size` queries over a store
    /// of `types` takes ggml's one-chunk flash attention, read straight
    /// from the store's rows, rather than the blocked f32 kernel.
    ///
    /// An f16 store does under 64 query rows, as llama.cpp's CPU does
    /// (#584, [`frink_core::attention::ggml_fa`]), and a batch the Metal
    /// kernel takes stays there. A store with a q8_0 half, or whose K and
    /// V types differ (`-ctk` and `-ctv` apart, #788), ALWAYS does, at
    /// every batch width and whatever the Metal kernel would take: ggml's
    /// tiled and split-KV paths take only K and V of one type in f32 or
    /// f16, and the blocked kernels read f32 rows, which for a q8_0 half
    /// would be its dequantized values rather than ggml's q8_0 dot (#535,
    /// `frink_core::kv_q8`).
    pub(super) fn prefill_takes_one_chunk(
        &self,
        batch_size: usize,
        types: KvTypes,
        head_dim: usize,
        v_head_dim: usize,
    ) -> bool {
        match types.uniform() {
            Some(KvDtype::F16) => {
                frink_core::attention::ggml_fa::takes_f16_one_chunk(batch_size)
                    && !self.metal_takes_blocked_prefill(head_dim, v_head_dim)
            }
            Some(KvDtype::F32) => false,
            Some(KvDtype::Q8_0) | None => true,
        }
    }

    /// GQA decode reduction for one token. Uses the CUDA `gqa_decode`
    /// kernel when built with `--features cuda` and `FRINK_CUDA_GQA=1`
    /// (falling back to the host path on any launch error), else the
    /// portable [`causal_gqa_attention`]. With residency enabled the
    /// K/V append stays in [`frink_cuda::attn::CudaKvBuffers`] so only
    /// Q crosses the bus per call (plus a prefix refresh on append).
    /// `score` is the layer's as the caller resolved it for the host
    /// kernel, so both sides apply the same cap (#962); the CUDA kernel's
    /// scale is fixed, so any other goes in through Q.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gqa_attention(
        &self,
        layer: usize,
        q: &[f32],
        k: KvRows<'_>,
        v: KvRows<'_>,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        seq_len: usize,
        score: Score,
    ) -> Vec<f32> {
        let graph = self.config.attn_graph(1);
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        {
            // The CUDA kernels read f32 rows; an f16 host store takes the
            // host kernel below rather than being widened per token.
            if let (KvRows::F32(k), KvRows::F32(v)) = (k, v) {
                if cuda_gqa_enabled()
                    && head_dim <= frink_cuda::attn::GQA_DECODE_MAX_HEAD_DIM
                    && self.config.cache_geometry_uniform()
                    && self.alibi_slopes.is_none()
                    && graph == AttnGraph::Flash
                {
                    let (q, softcap) = (&*score.q_for_fixed_scale(q, head_dim), score.softcap);
                    match frink_cuda::attn::launch_gqa_decode_resident(
                        layer, q, k, v, n_heads, n_kv_heads, head_dim, seq_len, softcap,
                    ) {
                        Ok(out) => return out,
                        Err(e) => {
                            eprintln!(
                                "frink: CUDA GQA resident decode failed, trying full upload: {e}"
                            );
                        }
                    }
                    match frink_cuda::attn::launch_gqa_decode(
                        q, k, v, n_heads, n_kv_heads, head_dim, seq_len, softcap,
                    ) {
                        Ok(out) => return out,
                        Err(e) => {
                            eprintln!("frink: CUDA GQA decode failed, host fallback: {e}");
                        }
                    }
                }
            }
        }
        let _ = layer;
        causal_gqa_attention_row(
            q, k, v, n_heads, n_kv_heads, head_dim, head_dim, seq_len, None, None, score, None,
            graph,
        )
    }
}
