//! CUDA GQA decode (B=1 online-softmax). Structural mirror of
//! `frink-metal::attn::gqa_decode` — one threadgroup per query head,
//! online rescale over the causal KV cache. Weights/QKV projections
//! still enter via `gpu::launch_matvec*`; this only covers the
//! attention reduction itself.
//!
//! Status: compiles under `--features cuda`; numerical parity is
//! gated on hardware (`#[ignore]` tests). The decode kernel is
//! warp-parallel (one warp per head: warp-reduced q·k, per-lane `acc`
//! slices). Wired into `Decoder::forward_token` behind `FRINK_CUDA_GQA=1`
//! (host fallback on error). [`CudaKvBuffers`] keeps K/V resident across
//! tokens so each call only uploads the new Q (+ optional K/V append)
//! instead of the full cache — one step toward one-sync-per-token.
//! CUDA-graph capture lives in [`crate::graph`].

use super::gpu::{ensure_module_loaded, shared_device, CudaError};
use crate::drv::{CudaSlice, LaunchAsync, LaunchConfig};
use std::sync::Mutex;

/// Online-softmax GQA decode: `q` [n_heads * head_dim],
/// `k_cache`/`v_cache` [seq_len * n_kv_heads * head_dim]. `softcap` is
/// the attention logit softcap, `0` for none (#962: the kernel used to
/// go from the scaled dot product straight to the softmax, so a capped
/// model ran uncapped under `FRINK_CUDA_GQA=1`).
pub const GQA_DECODE_KERNEL_SRC: &str = concat!(
    crate::warp::warp_prelude!(),
    r#"
// NVRTC compiles without the C headers, so `INFINITY` is not defined:
// it is a <math.h> macro, and this kernel used it for the online-softmax
// running maximum. The kernel therefore never compiled, and
// `FRINK_CUDA_GQA=1` failed at launch for anyone who set it. Found by
// running the `#[ignore]`d hardware tests on a real GPU for the first
// time, 2026-09-04. The bit pattern is the same value without the
// header dependency.
__device__ __forceinline__ float frink_inf() {
    return __int_as_float(0x7f800000);
}

extern "C" __global__ void gqa_decode(
    const float* q,
    const float* k_cache,
    const float* v_cache,
    float* out,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int seq_len,
    float softcap
) {
    int h = blockIdx.x;
    if (h >= n_heads || seq_len <= 0) return;
    int lane = threadIdx.x;      // 0..W-1 (one logical warp per head)
    const int W = FRINK_WARP_SIZE; // == blockDim.x
    int group_size = n_heads / max(n_kv_heads, 1);
    int kv_h = h / max(group_size, 1);
    float scale = rsqrtf((float)head_dim);
    const float* q_h = q + h * head_dim;

    float acc[8];
    int n_local = 0;
    for (int d = lane; d < head_dim; d += W) { acc[n_local++] = 0.f; }

    float m = -frink_inf();
    float s = 0.f;

    for (int t = 0; t < seq_len; t++) {
        const float* k_t = k_cache + (t * n_kv_heads + kv_h) * head_dim;
        float pdot = 0.f;
        for (int d = lane; d < head_dim; d += W) pdot += q_h[d] * k_t[d];
        // Every lane ends with lane 0's sum, the value the broadcast
        // of a shuffle-down tree's lane 0 gave.
        float dot = frink_warp_sum(pdot);
        float score = dot * scale;
        // Gemma 2 / Grok attention logit softcap, after the scale and
        // before the softmax, as `causal_gqa_attention_row` and
        // `decode_attn` apply it. 0 means no cap.
        if (softcap > 0.f) score = softcap * tanhf(score / softcap);
        float m2 = fmaxf(m, score);
        float a = (m == -frink_inf()) ? 0.f : expf(m - m2);
        float b = expf(score - m2);
        s = s * a + b;
        const float* v_t = v_cache + (t * n_kv_heads + kv_h) * head_dim;
        int li = 0;
        for (int d = lane; d < head_dim; d += W) {
            acc[li] = acc[li] * a + b * v_t[d];
            li++;
        }
        m = m2;
    }
    float inv = (s > 0.f) ? (1.f / s) : 0.f;
    float* out_h = out + h * head_dim;
    int li = 0;
    for (int d = lane; d < head_dim; d += W) {
        out_h[d] = acc[li] * inv;
        li++;
    }
}
"#
);

/// Process-wide resident K/V buffers for dense CUDA decode. Capacity is
/// fixed at construction; appends grow a host staging mirror and refresh
/// the device buffers (full-prefix HtoD). Avoids re-reading the host
/// `KvCache` layout from the decoder and is the stepping stone to a true
/// device-side kv_append kernel.
pub struct CudaKvBuffers {
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    k_host: Vec<f32>,
    v_host: Vec<f32>,
    n_kv_heads: usize,
    head_dim: usize,
    capacity: usize,
    seq_len: usize,
}

// SAFETY: buffers live on the shared CudaDevice; append + decode run
// on the default stream from one decode thread at a time (server uses
// spawn_blocking per request).
unsafe impl Send for CudaKvBuffers {}
// SAFETY: as `Send`.
unsafe impl Sync for CudaKvBuffers {}

impl CudaKvBuffers {
    pub fn new(n_kv_heads: usize, head_dim: usize, capacity: usize) -> Result<Self, CudaError> {
        let dev = shared_device()?;
        let elems = capacity
            .checked_mul(n_kv_heads)
            .and_then(|n| n.checked_mul(head_dim))
            .ok_or_else(|| CudaError::Launch("CudaKvBuffers size overflow".into()))?;
        let k = dev
            .alloc_zeros::<f32>(elems)
            .map_err(|e| CudaError::Launch(format!("kv k alloc: {e:?}")))?;
        let v = dev
            .alloc_zeros::<f32>(elems)
            .map_err(|e| CudaError::Launch(format!("kv v alloc: {e:?}")))?;
        Ok(Self {
            k,
            v,
            k_host: Vec::with_capacity(elems),
            v_host: Vec::with_capacity(elems),
            n_kv_heads,
            head_dim,
            capacity,
            seq_len: 0,
        })
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn clear(&mut self) {
        self.seq_len = 0;
        self.k_host.clear();
        self.v_host.clear();
    }

    /// Append one token's K and V (`n_kv_heads * head_dim` each).
    pub fn append(&mut self, k_tok: &[f32], v_tok: &[f32]) -> Result<(), CudaError> {
        let row = self.n_kv_heads * self.head_dim;
        if k_tok.len() != row || v_tok.len() != row {
            return Err(CudaError::Launch(
                "CudaKvBuffers append length mismatch".into(),
            ));
        }
        if self.seq_len >= self.capacity {
            return Err(CudaError::Launch("CudaKvBuffers capacity exhausted".into()));
        }
        self.k_host.extend_from_slice(k_tok);
        self.v_host.extend_from_slice(v_tok);
        self.seq_len += 1;
        let dev = shared_device()?;
        // Refresh device prefix (capacity-sized buffers; only prefix used).
        let mut k_full = self.k_host.clone();
        k_full.resize(self.capacity * row, 0.0);
        let mut v_full = self.v_host.clone();
        v_full.resize(self.capacity * row, 0.0);
        self.k = crate::xfer::htod_owned(&dev, "kv k refresh", k_full)?;
        self.v = crate::xfer::htod_owned(&dev, "kv v refresh", v_full)?;
        Ok(())
    }
}

static LAYER_KV: Mutex<Option<Vec<CudaKvBuffers>>> = Mutex::new(None);

/// Ensure per-layer resident KV exists for `n_layers` (clears on shape change).
pub fn ensure_layer_kv(
    n_layers: usize,
    n_kv_heads: usize,
    head_dim: usize,
    capacity: usize,
) -> Result<(), CudaError> {
    let mut guard = LAYER_KV.lock().unwrap();
    let needs_new = match guard.as_ref() {
        None => true,
        Some(v) => {
            v.len() != n_layers
                || v.first().is_none_or(|b| {
                    b.n_kv_heads != n_kv_heads || b.head_dim != head_dim || b.capacity != capacity
                })
        }
    };
    if needs_new {
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            layers.push(CudaKvBuffers::new(n_kv_heads, head_dim, capacity)?);
        }
        *guard = Some(layers);
    }
    Ok(())
}

/// Clear all layer KV seq lens (new sequence).
pub fn clear_layer_kv() {
    if let Some(layers) = LAYER_KV.lock().unwrap().as_mut() {
        for b in layers.iter_mut() {
            b.clear();
        }
    }
}

/// The widest head `gqa_decode` serves: its per-lane accumulator holds 8
/// values, one per warp-width stride of the head. A wider head would
/// write past it, so both launchers refuse one, and the decoder sends it
/// to the host kernel.
pub const GQA_DECODE_MAX_HEAD_DIM: usize = 8 * crate::warp::WARP_SIZE;

/// The query shape both launchers require before they touch the device.
/// The kernel reads KV head `h / (n_heads / n_kv_heads)`, which is past
/// the last one when the counts do not divide.
fn check_query(
    q: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
) -> Result<(), CudaError> {
    if n_kv_heads == 0 || !n_heads.is_multiple_of(n_kv_heads) {
        return Err(CudaError::Launch(format!(
            "gqa_decode: {n_heads} heads do not divide over {n_kv_heads} K/V heads"
        )));
    }
    if head_dim == 0 || head_dim > GQA_DECODE_MAX_HEAD_DIM {
        return Err(CudaError::Launch(format!(
            "gqa_decode head_dim={head_dim} out of range (1..={GQA_DECODE_MAX_HEAD_DIM})"
        )));
    }
    if q.len() != n_heads * head_dim {
        return Err(CudaError::Launch("gqa_decode q length mismatch".into()));
    }
    Ok(())
}

/// Run GQA against resident KV. When `host_seq` matches the buffer's
/// length after appending the latest token, uses the device cache. If the
/// resident seq drifts from the host cache, falls back to a full-cache
/// upload via [`launch_gqa_decode`]. Requires `head_dim` of at most
/// [`GQA_DECODE_MAX_HEAD_DIM`].
#[allow(clippy::too_many_arguments)] // mirror launch_gqa_decode + layer
pub fn launch_gqa_decode_resident(
    layer: usize,
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    host_seq: usize,
    softcap: Option<f32>,
) -> Result<Vec<f32>, CudaError> {
    check_query(q, n_heads, n_kv_heads, head_dim)?;
    let row = n_kv_heads * head_dim;
    if host_seq == 0 {
        return Ok(vec![0.0; n_heads * head_dim]);
    }
    if k_cache.len() < host_seq * row || v_cache.len() < host_seq * row {
        return Err(CudaError::Launch(
            "gqa resident cache length mismatch".into(),
        ));
    }
    let k_tok = &k_cache[(host_seq - 1) * row..host_seq * row];
    let v_tok = &v_cache[(host_seq - 1) * row..host_seq * row];

    let mut guard = LAYER_KV.lock().unwrap();
    let Some(layers) = guard.as_mut() else {
        return launch_gqa_decode(
            q, k_cache, v_cache, n_heads, n_kv_heads, head_dim, host_seq, softcap,
        );
    };
    let buf = layers
        .get_mut(layer)
        .ok_or_else(|| CudaError::Launch(format!("CudaKvBuffers missing layer {layer}")))?;

    if buf.seq_len + 1 != host_seq {
        // Drift (mixed host/GPU path, capacity rebuild, etc.): resync
        // from the host cache rather than appending blindly.
        buf.clear();
        for t in 0..host_seq {
            let ks = &k_cache[t * row..(t + 1) * row];
            let vs = &v_cache[t * row..(t + 1) * row];
            buf.append(ks, vs)?;
        }
    } else {
        buf.append(k_tok, v_tok)?;
    }
    let seq_len = buf.seq_len;
    let dev = shared_device()?;
    ensure_module_loaded(
        &dev,
        GQA_DECODE_KERNEL_SRC,
        "frink_gqa_decode",
        "gqa_decode",
    )?;
    let func = dev
        .get_func("frink_gqa_decode", "gqa_decode")
        .ok_or_else(|| CudaError::Launch("gqa_decode func missing after load".into()))?;
    let d_q = crate::xfer::htod(&dev, "gqa q upload", q)?;
    let mut d_out = dev
        .alloc_zeros::<f32>(n_heads * head_dim)
        .map_err(|e| CudaError::Launch(format!("gqa out alloc: {e:?}")))?;
    let cfg = LaunchConfig {
        grid_dim: (n_heads as u32, 1, 1),
        block_dim: (crate::warp::WARP_SIZE as u32, 1, 1),
        shared_mem_bytes: 0,
    };
    // SAFETY: the arguments are the kernel's, in its order. `check_query`
    // held the head counts and widths, `append` that `buf` has `seq_len`
    // rows of `n_kv_heads * head_dim`, and every buffer outlives the
    // download below, which waits.
    unsafe {
        func.launch(
            cfg,
            (
                &d_q,
                &buf.k,
                &buf.v,
                &mut d_out,
                n_heads as i32,
                n_kv_heads as i32,
                head_dim as i32,
                seq_len as i32,
                kernel_softcap(softcap),
            ),
        )
        .map_err(|e| CudaError::Launch(format!("gqa_decode launch: {e:?}")))?;
    }
    crate::xfer::dtoh(&dev, "gqa download", &d_out)
}

/// The kernel's `softcap` argument: `0` for none, as `decode_attn`
/// passes it, so a non-positive cap is no cap on either side.
fn kernel_softcap(softcap: Option<f32>) -> f32 {
    softcap.filter(|c| *c > 0.0).unwrap_or(0.0)
}

/// Launches [`GQA_DECODE_KERNEL_SRC`]. Requires `head_dim` of at most
/// [`GQA_DECODE_MAX_HEAD_DIM`].
#[allow(clippy::too_many_arguments)] // q, K, V, three widths, length, cap
pub fn launch_gqa_decode(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
    softcap: Option<f32>,
) -> Result<Vec<f32>, CudaError> {
    check_query(q, n_heads, n_kv_heads, head_dim)?;
    if k_cache.len() != seq_len * n_kv_heads * head_dim
        || v_cache.len() != seq_len * n_kv_heads * head_dim
    {
        return Err(CudaError::Launch("gqa_decode KV length mismatch".into()));
    }
    if seq_len == 0 {
        return Ok(vec![0.0; n_heads * head_dim]);
    }

    let dev = shared_device()?;
    ensure_module_loaded(
        &dev,
        GQA_DECODE_KERNEL_SRC,
        "frink_gqa_decode",
        "gqa_decode",
    )?;
    let func = dev
        .get_func("frink_gqa_decode", "gqa_decode")
        .ok_or_else(|| CudaError::Launch("gqa_decode func missing after load".into()))?;
    let d_q = crate::xfer::htod(&dev, "gqa q upload", q)?;
    let d_k = crate::xfer::htod(&dev, "gqa k upload", k_cache)?;
    let d_v = crate::xfer::htod(&dev, "gqa v upload", v_cache)?;
    let mut d_out = dev
        .alloc_zeros::<f32>(n_heads * head_dim)
        .map_err(|e| CudaError::Launch(format!("gqa out alloc: {e:?}")))?;

    let cfg = LaunchConfig {
        grid_dim: (n_heads as u32, 1, 1),
        block_dim: (crate::warp::WARP_SIZE as u32, 1, 1),
        shared_mem_bytes: 0,
    };
    // SAFETY: as in [`launch_gqa_decode_resident`]; K and V were checked to
    // hold `seq_len` rows.
    unsafe {
        func.launch(
            cfg,
            (
                &d_q,
                &d_k,
                &d_v,
                &mut d_out,
                n_heads as i32,
                n_kv_heads as i32,
                head_dim as i32,
                seq_len as i32,
                kernel_softcap(softcap),
            ),
        )
        .map_err(|e| CudaError::Launch(format!("gqa_decode launch: {e:?}")))?;
    }
    crate::xfer::dtoh(&dev, "gqa download", &d_out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ensure_layer_kv_shape_helpers_are_callable() {
        // No GPU required: just ensure the static starts empty and clear is safe.
        clear_layer_kv();
    }

    /// The kernel's accumulator and the width the launchers admit are one
    /// number.
    #[test]
    fn the_widest_head_fills_the_kernels_accumulator() {
        let lanes = GQA_DECODE_MAX_HEAD_DIM / crate::warp::WARP_SIZE;
        assert!(GQA_DECODE_KERNEL_SRC.contains(&format!("float acc[{lanes}];")));
    }

    /// Both launchers refuse a head the accumulator cannot hold, before
    /// they touch the device. The resident one used to launch it. An
    /// empty layer list keeps it off its full-upload fallback, whose own
    /// check would hide a missing one.
    #[test]
    fn both_launchers_refuse_a_head_wider_than_the_accumulator() {
        let hd = GQA_DECODE_MAX_HEAD_DIM + 1;
        let row = vec![0f32; hd];
        *LAYER_KV.lock().unwrap() = Some(Vec::new());
        let resident = launch_gqa_decode_resident(0, &row, &row, &row, 1, 1, hd, 1, None);
        *LAYER_KV.lock().unwrap() = None;
        let full = launch_gqa_decode(&row, &row, &row, 1, 1, hd, 1, None);
        for got in [resident, full] {
            let err = format!("{:?}", got.expect_err("too wide"));
            assert!(err.contains("out of range"), "{err}");
        }
    }

    /// Three heads over two K/V heads read a third one.
    #[test]
    fn head_counts_that_do_not_divide_are_refused() {
        for (n_heads, n_kv) in [(3, 2), (2, 4), (2, 0)] {
            let (q, kv) = (vec![0f32; n_heads * 8], vec![0f32; n_kv * 8]);
            let err = launch_gqa_decode(&q, &kv, &kv, n_heads, n_kv, 8, 1, None);
            let err = format!("{:?}", err.expect_err("does not divide"));
            assert!(err.contains("do not divide"), "{err}");
        }
    }

    #[test]
    #[ignore = "needs NVIDIA GPU"]
    fn gqa_decode_runs_on_hardware() {
        let n_heads = 4;
        let n_kv_heads = 2;
        let head_dim = 8;
        let seq_len = 3;
        let q = vec![0.01f32; n_heads * head_dim];
        let k = vec![0.02f32; seq_len * n_kv_heads * head_dim];
        let v = vec![0.03f32; seq_len * n_kv_heads * head_dim];
        let out = launch_gqa_decode(&q, &k, &v, n_heads, n_kv_heads, head_dim, seq_len, None)
            .expect("gpu gqa");
        assert_eq!(out.len(), n_heads * head_dim);
        assert!(out.iter().all(|x| x.is_finite()));
    }

    /// Plain two-pass attention in f64 for one query: the definition the
    /// kernel and `frink_core::attention::causal_gqa_attention_row` both
    /// compute, with the cap after the scale and before the softmax.
    #[allow(clippy::too_many_arguments)]
    fn naive(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        n_heads: usize,
        n_kv_heads: usize,
        hd: usize,
        seq_len: usize,
        softcap: Option<f32>,
    ) -> Vec<f32> {
        let group = n_heads / n_kv_heads;
        let scale = 1.0 / (hd as f64).sqrt();
        let mut out = vec![0f32; n_heads * hd];
        for h in 0..n_heads {
            let kv_h = h / group;
            let qh = &q[h * hd..(h + 1) * hd];
            let s: Vec<f64> = (0..seq_len)
                .map(|t| {
                    let kt = &k[(t * n_kv_heads + kv_h) * hd..][..hd];
                    let mut x = qh.iter().zip(kt).map(|(a, b)| (a * b) as f64).sum::<f64>() * scale;
                    if let Some(c) = softcap.filter(|c| *c > 0.0) {
                        x = c as f64 * (x / c as f64).tanh();
                    }
                    x
                })
                .collect();
            let mx = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = s.iter().map(|x| (x - mx).exp()).collect();
            let z: f64 = e.iter().sum();
            for (t, et) in e.iter().enumerate() {
                let vt = &v[(t * n_kv_heads + kv_h) * hd..][..hd];
                for d in 0..hd {
                    out[h * hd + d] += (et / z * vt[d] as f64) as f32;
                }
            }
        }
        out
    }

    fn wave(n: usize, seed: f32, amp: f32) -> Vec<f32> {
        (0..n)
            .map(|i| amp * ((i as f32) * 0.173 + seed).sin())
            .collect()
    }

    /// #962: the kernel applies the attention logit softcap. The cap of
    /// 0.5 binds (the scaled scores reach about ±4 here), and the check
    /// that capped and uncapped outputs differ keeps the comparison from
    /// passing on data the cap does not touch. A non-positive cap is no
    /// cap, as in `decode_attn` and the host kernel.
    #[test]
    #[ignore = "needs NVIDIA GPU"]
    fn gqa_decode_applies_the_softcap_on_hardware() {
        for (n_heads, n_kv, hd) in [
            (4usize, 2usize, 64usize),
            (3, 1, 128),
            (2, 2, 256),
            (2, 1, 12),
        ] {
            for seq_len in [1usize, 7, 130] {
                let q = wave(n_heads * hd, 0.3, 2.0);
                let k = wave(seq_len * n_kv * hd, 0.7, 2.0);
                let v = wave(seq_len * n_kv * hd, 1.1, 1.0);
                let run = |cap| {
                    launch_gqa_decode(&q, &k, &v, n_heads, n_kv, hd, seq_len, cap).expect("gpu gqa")
                };
                for cap in [None, Some(0.5f32), Some(30.0), Some(0.0), Some(-1.0)] {
                    let got = run(cap);
                    let want = naive(&q, &k, &v, n_heads, n_kv, hd, seq_len, cap);
                    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                        assert!(
                            (g - w).abs() <= 1e-4 * w.abs().max(1.0),
                            "heads={n_heads}/{n_kv} hd={hd} seq={seq_len} cap={cap:?} \
                             [{i}]: gpu {g} want {w}"
                        );
                    }
                }
                if seq_len > 1 {
                    let (capped, plain) = (run(Some(0.5)), run(None));
                    let moved = capped
                        .iter()
                        .zip(&plain)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0f32, f32::max);
                    assert!(
                        moved > 1e-3,
                        "hd={hd} seq={seq_len}: the cap moved the output by only {moved}"
                    );
                }
            }
        }
    }
}
