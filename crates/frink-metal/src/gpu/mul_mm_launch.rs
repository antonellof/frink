//! Launching `mul_mm_sg` by kind, and the scratch pool it borrows from.

use super::*;

/// Launches the simdgroup Q4_K GEMM ([`K_QUANT_MUL_MM_SG_KERNEL_SRC`]).
///
/// `x_batch` is `[batch, cols]` f32, the result is `[batch, rows]` f32 —
/// identical to [`launch_q4_k_mul_mm`], so the two are directly
/// comparable and the tests assert exactly that.
///
/// Requires `cols % 256 == 0` (Q4_K super-block size), which every real
/// Q4_K tensor satisfies by construction.
pub fn launch_q4_k_mul_mm_sg(
    weights: &[u8],
    x_batch: &[f32],
    rows: usize,
    row_bytes: usize,
    batch_size: usize,
) -> Result<Vec<f32>, MetalError> {
    launch_k_quant_mul_mm_sg(
        weights,
        x_batch,
        rows,
        row_bytes,
        batch_size,
        "q4_k_mul_mm_sg",
        144,
        256,
        None,
    )
}

/// Q5_K twin of [`launch_q4_k_mul_mm_sg`] (`*_Q5_K_M` checkpoints).
pub fn launch_q5_k_mul_mm_sg(
    weights: &[u8],
    x_batch: &[f32],
    rows: usize,
    row_bytes: usize,
    batch_size: usize,
) -> Result<Vec<f32>, MetalError> {
    launch_k_quant_mul_mm_sg(
        weights,
        x_batch,
        rows,
        row_bytes,
        batch_size,
        "q5_k_mul_mm_sg",
        176,
        256,
        None,
    )
}

/// Q8_0 twin of [`launch_q4_k_mul_mm_sg`]. Q8_0 carried the *worst*
/// prefill rows in the suite (SmolLM2 metal `pp512` 29.6x behind,
/// Qwen2.5-0.5B 20.6x, Gemma-3-1B 20.8x) purely because no GEMM existed
/// for it and every token re-read the whole matrix.
pub fn launch_q8_0_mul_mm_sg(
    weights: &[u8],
    x_batch: &[f32],
    rows: usize,
    row_bytes: usize,
    batch_size: usize,
) -> Result<Vec<f32>, MetalError> {
    launch_k_quant_mul_mm_sg(
        weights,
        x_batch,
        rows,
        row_bytes,
        batch_size,
        "q8_0_mul_mm_sg",
        34,
        32,
        None,
    )
}

/// Q4_0 twin of [`launch_q4_k_mul_mm_sg`] (OLMoE and the other Q4_0
/// checkpoints). Replaces `launch_q4_0_mul_mm`, which was a batched
/// matvec rather than a tiled GEMM.
pub fn launch_q4_0_mul_mm_sg(
    weights: &[u8],
    x_batch: &[f32],
    rows: usize,
    row_bytes: usize,
    batch_size: usize,
) -> Result<Vec<f32>, MetalError> {
    launch_k_quant_mul_mm_sg(
        weights,
        x_batch,
        rows,
        row_bytes,
        batch_size,
        "q4_0_mul_mm_sg",
        18,
        32,
        None,
    )
}

/// IQ4_XS twin of [`launch_q4_k_mul_mm_sg`]. The IQ codebook kinds were
/// explicitly kept *off* the batched path (`prefers_gpu_batch`) because
/// the batched-matvec fallback lost to N x matvec for them; with a real
/// GEMM that reason no longer applies.
pub fn launch_iq4_xs_mul_mm_sg(
    weights: &[u8],
    x_batch: &[f32],
    rows: usize,
    row_bytes: usize,
    batch_size: usize,
) -> Result<Vec<f32>, MetalError> {
    launch_k_quant_mul_mm_sg(
        weights,
        x_batch,
        rows,
        row_bytes,
        batch_size,
        "iq4_xs_mul_mm_sg",
        136,
        256,
        None,
    )
}

/// PTQ1_0 twin, on the same body through `crate::ternary`'s dequant
/// functor (`MUL_MM_SG_ENTRY(ptq1_0_mul_mm_sg, PTQ1_0Dequant)`).
pub fn launch_ptq1_0_mul_mm_sg(
    weights: &[u8],
    x_batch: &[f32],
    rows: usize,
    row_bytes: usize,
    batch_size: usize,
) -> Result<Vec<f32>, MetalError> {
    launch_k_quant_mul_mm_sg(
        weights,
        x_batch,
        rows,
        row_bytes,
        batch_size,
        "ptq1_0_mul_mm_sg",
        28,
        128,
        None,
    )
}

/// Q6_K twin of [`launch_q4_k_mul_mm_sg`]. `ffn_down` and `attn_v` are
/// Q6_K in every `*_Q4_K_M` checkpoint -- `ffn_down` alone is a third of
/// the FFN -- so leaving Q6_K on the batched-matvec path capped what the
/// Q4_K GEMM could deliver.
pub fn launch_q6_k_mul_mm_sg(
    weights: &[u8],
    x_batch: &[f32],
    rows: usize,
    row_bytes: usize,
    batch_size: usize,
) -> Result<Vec<f32>, MetalError> {
    launch_k_quant_mul_mm_sg(
        weights,
        x_batch,
        rows,
        row_bytes,
        batch_size,
        "q6_k_mul_mm_sg",
        210,
        256,
        None,
    )
}

/// Recycled scratch `MTLBuffer`s, keyed by exact byte length.
///
/// Every batched launch used to allocate its output and intermediates
/// fresh and drop them on return: at batch 512 on an 8B model the FFN
/// down-projection alone allocates and frees 28 MiB, and allocation
/// accounts for roughly 318 ms of an 8B prefill. llama.cpp allocates
/// nothing while encoding a graph — its buffers are kept alive across
/// submissions (`ggml_metal_device_rsets_keep_alive`).
///
/// Reuse is safe because every launch here is synchronous: it commits
/// and calls `waitUntilCompleted` before the guard drops, so the GPU is
/// provably done with the buffer before it returns to the pool.
struct ScratchPool {
    free: HashMap<usize, Vec<Retained<ProtocolObject<dyn MTLBuffer>>>>,
    bytes: usize,
}

// SAFETY: same justification as `SharedMetal` -- `MTLBuffer`s are safe
// to share across threads; only `MTLCommandBuffer`/encoders are not.
unsafe impl Send for ScratchPool {}

static SCRATCH_POOL: Mutex<Option<ScratchPool>> = Mutex::new(None);

/// Upper bound on pooled bytes. Past this, buffers are dropped on return
/// rather than retained, so a one-off huge batch cannot pin memory for
/// the life of the process.
fn scratch_pool_budget_bytes() -> usize {
    std::env::var("FRINK_METAL_SCRATCH_BUDGET_BYTES")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(768 * 1024 * 1024)
}

/// A scratch buffer borrowed from [`SCRATCH_POOL`], returned on drop.
pub(super) struct ScratchBuffer {
    buf: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
    bytes: usize,
}

impl ScratchBuffer {
    pub(super) fn get(&self) -> &ProtocolObject<dyn MTLBuffer> {
        self.buf
            .as_ref()
            .expect("borrowed for the guard's lifetime")
    }
}

impl Drop for ScratchBuffer {
    fn drop(&mut self) {
        let Some(buf) = self.buf.take() else { return };
        let mut guard = match SCRATCH_POOL.lock() {
            Ok(g) => g,
            Err(_) => return,
        };
        let pool = guard.get_or_insert_with(|| ScratchPool {
            free: HashMap::new(),
            bytes: 0,
        });
        if pool.bytes + self.bytes > scratch_pool_budget_bytes() {
            return; // over budget: let it go
        }
        pool.bytes += self.bytes;
        pool.free.entry(self.bytes).or_default().push(buf);
    }
}

/// A zero-initialisation-free scratch buffer of exactly `bytes` bytes.
/// Contents are undefined — every caller either fully overwrites it with
/// a kernel or copies into it first.
pub(super) fn borrow_scratch(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    bytes: usize,
    storage: MTLResourceOptions,
) -> Result<ScratchBuffer, MetalError> {
    // Private and Shared buffers are not interchangeable, so they are
    // pooled under distinct keys: the low bit of the length is unused
    // (every allocation here is a multiple of 4) and carries the mode.
    let key = bytes | usize::from(storage.contains(MTLResourceOptions::StorageModePrivate));
    if let Ok(mut guard) = SCRATCH_POOL.lock() {
        if let Some(pool) = guard.as_mut() {
            if let Some(buf) = pool.free.get_mut(&key).and_then(|v| v.pop()) {
                pool.bytes = pool.bytes.saturating_sub(key);
                return Ok(ScratchBuffer {
                    buf: Some(buf),
                    bytes: key,
                });
            }
        }
    }
    let buf = device
        .newBufferWithLength_options(bytes, storage)
        .ok_or(MetalError::BufferAllocFailed)?;
    Ok(ScratchBuffer {
        buf: Some(buf),
        bytes: key,
    })
}

/// One quantized matrix bound for the simdgroup GEMM, as a descriptor
/// so several can be encoded into a single command buffer.
#[derive(Clone, Copy)]
pub struct MulMmSgLaunch<'a> {
    pub weights: &'a [u8],
    pub rows: usize,
    pub row_bytes: usize,
    pub fn_name: &'static str,
    pub block_bytes: usize,
    pub block_elems: usize,
    /// As [`MatvecLaunch::scale`].
    pub scale: Option<f32>,
}

impl MulMmSgLaunch<'_> {
    pub fn cols(&self) -> usize {
        (self.row_bytes / self.block_bytes) * self.block_elems
    }
}

/// The simdgroup GEMM for any kind [`mul_mm_sg_meta`] names, read off
/// that table. `Ok(None)` is "no GEMM for this kind"; the per-kind
/// `launch_*_mul_mm_sg` wrappers above are this call with the row
/// written out, and `apply_gpu_batch` used to name them one by one in
/// a match that lacked Q5_0 and PTQ1_0 while `gemm_supported` said both
/// had a GEMM, so a Bonsai prefill ran N matvecs per matrix with the
/// kernel registry reporting a GEMM hit.
pub fn launch_mul_mm_sg(
    kind: &str,
    weights: &[u8],
    x_batch: &[f32],
    rows: usize,
    row_bytes: usize,
    batch_size: usize,
) -> Result<Option<Vec<f32>>, MetalError> {
    let Some((fn_name, block_bytes, block_elems)) = mul_mm_sg_meta(kind) else {
        return Ok(None);
    };
    launch_k_quant_mul_mm_sg(
        weights,
        x_batch,
        rows,
        row_bytes,
        batch_size,
        fn_name,
        block_bytes,
        block_elems,
        None,
    )
    .map(Some)
}

/// Kernel name and block geometry for the kinds that have a simdgroup
/// GEMM. `None` for anything still limited to a matvec.
pub fn mul_mm_sg_meta(kind: &str) -> Option<(&'static str, usize, usize)> {
    match kind {
        "Q4_K" => Some(("q4_k_mul_mm_sg", 144, 256)),
        "Q5_K" => Some(("q5_k_mul_mm_sg", 176, 256)),
        "Q6_K" => Some(("q6_k_mul_mm_sg", 210, 256)),
        "Q8_0" => Some(("q8_0_mul_mm_sg", 34, 32)),
        "Q4_0" => Some(("q4_0_mul_mm_sg", 18, 32)),
        "Q5_0" => Some(("q5_0_mul_mm_sg", 22, 32)),
        "IQ4_XS" => Some(("iq4_xs_mul_mm_sg", 136, 256)),
        "PTQ1_0" => Some(("ptq1_0_mul_mm_sg", 28, 128)),
        "Q2_K" => Some(("q2_k_mul_mm_sg", 84, 256)),
        "Q3_K" => Some(("q3_k_mul_mm_sg", 110, 256)),
        "IQ4_NL" => Some(("iq4_nl_mul_mm_sg", 18, 32)),
        "MXFP4" => Some(("mxfp4_mul_mm_sg", 17, 32)),
        _ => crate::gen_kinds::gemm_meta(kind, false),
    }
}

/// The half-activation GEMM over plain f32 weights, llama
/// `kernel_mul_mm_f32_f32` (weights and activations rounded to half in
/// the tile, f32 accumulation), or `None` when `weights` is not `rows` by
/// `cols`. The GEMM pads the end of a row that is not whole steps of 32
/// with zeros, as ggml-metal does. Not a [`mul_mm_sg_meta`] row: no GGUF quant kind is f32.
/// With `bf16` the weights are BF16 values widened, and the tiles bfloat
/// as `kernel_mul_mm_bf16_f32`'s are.
pub fn f32_mul_mm_sg_launch(
    weights: &[f32],
    rows: usize,
    cols: usize,
    bf16: bool,
) -> Option<MulMmSgLaunch<'_>> {
    if cols == 0 || weights.len() != rows * cols {
        return None;
    }
    let bytes = crate::host_copy::bytes_of(weights);
    Some(MulMmSgLaunch {
        weights: bytes,
        rows,
        row_bytes: cols * 4,
        fn_name: if bf16 {
            "f32_bf16_mul_mm_sg"
        } else {
            "f32_mul_mm_sg"
        },
        block_bytes: 4,
        block_elems: 1,
        scale: None,
    })
}

/// `[batch, rows]` of a plain matrix through [`f32_mul_mm_sg_launch`]'s
/// GEMM, in a command buffer of its own, or `None` where ggml-metal's rule
/// ([`crate::few_row::mat_path`]) names another kernel. Those multiply in
/// f32, so the caller's host product is the same one. The weights stay
/// resident from the first launch on.
pub fn launch_plain_gemm(
    weights: &[f32],
    rows: usize,
    cols: usize,
    bf16: bool,
    x_batch: &[f32],
    batch: usize,
) -> Result<Option<Vec<f32>>, MetalError> {
    let Some(l) = f32_mul_mm_sg_launch(weights, rows, cols, bf16) else {
        return Ok(None);
    };
    if crate::few_row::mat_path(&l, 0, batch) != crate::few_row::MatPath::Gemm {
        return Ok(None);
    }
    launch_k_quant_mul_mm_sg(
        l.weights,
        x_batch,
        l.rows,
        l.row_bytes,
        batch,
        l.fn_name,
        l.block_bytes,
        l.block_elems,
        None,
    )
    .map(Some)
}
