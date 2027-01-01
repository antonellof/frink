//! Scratch buffers and the prefill graph that are reused between calls.

use super::*;

/// Process-wide activation scratch for [`launch_decode_dense_stack`].
/// Avoids allocating ~10 MTLBuffers every decode token.
pub(crate) struct DecodeScratch {
    pub(crate) h: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(crate) x: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(crate) x2: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(crate) q: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(crate) k: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(crate) v: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(crate) attn: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(crate) o: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(crate) gate: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(crate) up: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(crate) act: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(crate) down: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(crate) logits: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
    /// Single u32 slot for greedy argmax-in-stack (always resident; 4 bytes).
    pub(crate) chosen: crate::argmax::Choices,
    /// What `x` currently holds, when the dense stack has said so.
    ///
    /// Lives HERE, inside the thing the mutex protects, so the claim
    /// and the buffer it describes cannot be read apart. See
    /// [`crate::resident_act`] for what happened when it did not.
    pub(crate) resident: Option<crate::resident_act::ResidentPublication>,
    hidden_cap: usize,
    max_q_cap: usize,
    max_kv_cap: usize,
    attn_cap: usize,
    max_gate_cap: usize,
    logits_cap: usize,
}

// SAFETY: scratch is gated by DECODE_SCRATCH mutex; only one encode at a time.
unsafe impl Send for DecodeScratch {}

static DECODE_SCRATCH: Mutex<Option<DecodeScratch>> = Mutex::new(None);

/// Process-wide activation scratch for [`launch_prefill_dense_layer`].
/// Same residency idea as [`DecodeScratch`], sized for a batch.
pub(super) struct PrefillScratch {
    pub(super) h: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) x2: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) q: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) k: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) v: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) attn: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) o: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) gate: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) up: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) down: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// The activation plane ([`ActPlane`]), as wide as the widest of
    /// hidden, q and gate.
    pub(super) act: Retained<ProtocolObject<dyn MTLBuffer>>,
    act_bytes: usize,
    batch_cap: usize,
    hidden_cap: usize,
    max_q_cap: usize,
    max_kv_cap: usize,
    max_gate_cap: usize,
    attn_cap: usize,
}

// SAFETY: each is behind a mutex (PREFILL_SCRATCH, or the greedy step's own
// in `super::greedy_step`); one encode at a time.
unsafe impl Send for PrefillScratch {}

static PREFILL_SCRATCH: Mutex<Option<PrefillScratch>> = Mutex::new(None);

/// Shape key for a retained prefill command-buffer plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PrefillCbKey {
    pub layer: u32,
    pub batch: u32,
    pub hidden: u32,
    pub ffn: u32,
    pub q_rows: u32,
}

/// Shape key for a multi-layer prefill command-buffer plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PrefillStackCbKey {
    pub start_layer: u32,
    pub depth: u32,
    pub batch: u32,
    pub hidden: u32,
}

/// Stub cache for one-CB-per-layer encoding plans.
///
/// Partial step toward llama.cpp `ggml_metal_graph_compute`: retain encoded
/// `MTLCommandBuffer` templates (or ICB / graph nodes) keyed by
/// [`PrefillCbKey`] and replay with updated buffer bindings. Today we
/// record shape keys and which compute pipelines are warmed (compiled once
/// via [`MetalGraph::warm_prefill_pipelines`]) so the first dense-prefill
/// layer avoids repeated `ensure_pipeline` / Metal compile latency.
#[derive(Default, Debug)]
pub struct PrefillCbCache {
    keys: HashSet<PrefillCbKey>,
    stack_keys: HashSet<PrefillStackCbKey>,
    /// Kernel function names compiled and resident (process pipeline cache).
    hot_pipelines: HashSet<&'static str>,
}

impl PrefillCbCache {
    pub fn note(&mut self, key: PrefillCbKey) -> bool {
        self.keys.insert(key)
    }

    pub fn note_stack(&mut self, key: PrefillStackCbKey) -> bool {
        self.stack_keys.insert(key)
    }

    pub fn contains(&self, key: &PrefillCbKey) -> bool {
        self.keys.contains(key)
    }

    pub fn contains_stack(&self, key: &PrefillStackCbKey) -> bool {
        self.stack_keys.contains(key)
    }

    pub fn mark_pipeline_hot(&mut self, fn_name: &'static str) {
        self.hot_pipelines.insert(fn_name);
    }

    pub fn is_pipeline_hot(&self, fn_name: &str) -> bool {
        self.hot_pipelines.contains(fn_name)
    }

    pub fn hot_pipeline_count(&self) -> usize {
        self.hot_pipelines.len()
    }

    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }
}

/// Parameters for [`MetalGraph::warm_prefill_pipelines`].
pub struct PrefillWarmParams<'a> {
    pub layer: &'a PrefillDenseLayerMetal<'a>,
    pub rope_layout: MetalRope,
    pub head_dim: u32,
    pub gelu_ffn: bool,
    pub kv_dtype: MetalKvDtype,
}

/// Minimal Metal encode-plan holder (prefill CB cache; decode replay later).
#[derive(Default, Debug)]
pub struct MetalGraph {
    pub prefill: PrefillCbCache,
    prefill_pipelines_warmed: bool,
}

impl MetalGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn prefill_pipelines_warmed(&self) -> bool {
        self.prefill_pipelines_warmed
    }

    /// Compile mul_mm_sg, RMSNorm, RoPE, KV append/dequant, GQA, and FFN
    /// elementwise pipelines used by [`launch_prefill_dense_layer`]. Mirrors
    /// the pipeline residency half of llama.cpp `ggml_metal_graph_compute`
    /// (full CB / graph replay is still TODO).
    pub fn warm_prefill_pipelines(
        &mut self,
        device: &Retained<ProtocolObject<dyn MTLDevice>>,
        params: PrefillWarmParams<'_>,
    ) -> Result<(), MetalError> {
        let mut mark = |name: &'static str| self.prefill.mark_pipeline_hot(name);

        warm_prefill_elem_pipelines(device, params.gelu_ffn)?;
        mark("rms_norm_f32");
        mark("vec_add_f32");
        mark(if params.gelu_ffn {
            "gelu_mul_f32"
        } else {
            "silu_mul_f32"
        });

        let mut launches = vec![&params.layer.q, &params.layer.o];
        if let Some((k, v)) = params.layer.kv.own() {
            launches.extend([k, v]);
        }
        // A MoE layer's id kernels compile on first encode.
        if let Some((gate, up, down)) = params.layer.ffn.dense() {
            launches.extend([gate, up, down]);
        }
        for launch in launches {
            // The exact-tile (`bc_out=false`) siblings: compiled here too,
            // so a prefill whose rows/batch happen to tile exactly does not
            // pay a pipeline build inside its first command buffer.
            // The half twin only where a batch is ever staged as half.
            let twin = crate::gpu::mul_mm_sg_f16_fn(launch.fn_name)
                .filter(|_| crate::few_row::gemm_rounds_activations());
            for base in [Some(launch.fn_name), twin].into_iter().flatten() {
                warm_mul_mm_sg_pipeline(device, base)?;
                mark(base);
                if let Some(a) = crate::gpu::mul_mm_sg_aligned_fn(base) {
                    warm_mul_mm_sg_pipeline(device, a)?;
                    mark(a);
                }
            }
        }

        let (rope_src, rope_name) = crate::rope::rope_kernel(params.rope_layout.layout);
        ensure_pipeline(device, rope_src, rope_name)?;
        mark(rope_name);

        for (src, name) in crate::kv_wire::kv_wire_pipelines(params.kv_dtype) {
            ensure_pipeline(device, src, name)?;
            mark(name);
        }

        warm_gqa_prefill_pipeline(device, params.head_dim, &mut mark)?;

        self.prefill_pipelines_warmed = true;
        Ok(())
    }
}

fn warm_gqa_prefill_pipeline(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    head_dim: u32,
    mark: &mut dyn FnMut(&'static str),
) -> Result<(), MetalError> {
    if metal_fa_vec_enabled() && gqa_prefill_fa_vec_supported(head_dim) {
        let (src, name) = match head_dim {
            64 => (GQA_PREFILL_FA_VEC_D64_KERNEL_SRC, "gqa_prefill_fa_vec_d64"),
            96 => (GQA_PREFILL_FA_VEC_D96_KERNEL_SRC, "gqa_prefill_fa_vec_d96"),
            128 => (GQA_PREFILL_FA_VEC_KERNEL_SRC, "gqa_prefill_fa_vec"),
            256 => (
                GQA_PREFILL_FA_VEC_D256_KERNEL_SRC,
                "gqa_prefill_fa_vec_d256",
            ),
            512 => (
                GQA_PREFILL_FA_VEC_D512_KERNEL_SRC,
                "gqa_prefill_fa_vec_d512",
            ),
            _ => return Err(MetalError::CommandFailed),
        };
        ensure_pipeline(device, src, name)?;
        mark(name);
        if crate::tensor_mm::has_tensor() && crate::fa_tensor::supported(head_dim) {
            mark(crate::fa_tensor::warm(device, head_dim)?);
        }
    } else {
        ensure_pipeline(device, GQA_PREFILL_KERNEL_SRC, "gqa_prefill")?;
        mark("gqa_prefill");
    }
    Ok(())
}

static PREFILL_GRAPH: OnceLock<Mutex<MetalGraph>> = OnceLock::new();

/// Process-wide [`MetalGraph`] (stub). Intended for decode-stack replay
/// and future `ggml_metal_graph_compute`-style CB retention.
pub fn metal_graph() -> std::sync::MutexGuard<'static, MetalGraph> {
    PREFILL_GRAPH
        .get_or_init(|| Mutex::new(MetalGraph::new()))
        .lock()
        .unwrap()
}

pub(crate) struct ScratchCaps {
    pub(crate) hidden: usize,
    pub(crate) max_q: usize,
    pub(crate) max_kv: usize,
    pub(crate) attn: usize,
    pub(crate) max_gate: usize,
    pub(crate) logits: usize,
}

pub(super) struct PrefillScratchCaps {
    pub(super) batch: usize,
    pub(super) hidden: usize,
    pub(super) max_q: usize,
    pub(super) max_kv: usize,
    pub(super) max_gate: usize,
    /// Floats of the attention's answer ([`answer_len`]).
    pub(super) attn: usize,
    /// What the activation plane holds.
    pub(super) act: ActElem,
}

/// The decode scratch, if no one else is using it right now.
///
/// `try_lock` and not `lock`: the only caller outside the decode stack
/// is [`crate::resident_act`], whose whole contract is that a busy
/// scratch means "upload normally". Blocking there would mean waiting
/// out another thread's entire decode step, and it would invert a lock
/// order. Poisoning is treated as busy for the same reason.
pub(crate) fn try_lock_decode_scratch(
) -> Option<std::sync::MutexGuard<'static, Option<DecodeScratch>>> {
    DECODE_SCRATCH.try_lock().ok()
}

pub(crate) fn borrow_decode_scratch(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    caps: ScratchCaps,
) -> Result<std::sync::MutexGuard<'static, Option<DecodeScratch>>, MetalError> {
    let mut guard = DECODE_SCRATCH.lock().unwrap();
    // Handing out the guard is handing out the right to WRITE `x`, so
    // any standing claim about what `x` holds stops being true here.
    // This is the invalidation the old thread-local publication had no
    // way to express: it was not stored with the buffer.
    if let Some(scratch) = guard.as_mut() {
        scratch.resident = None;
    }
    let fits = match guard.as_ref() {
        Some(s) => {
            s.hidden_cap >= caps.hidden
                && s.max_q_cap >= caps.max_q
                && s.max_kv_cap >= caps.max_kv
                && s.attn_cap >= caps.attn
                && s.max_gate_cap >= caps.max_gate
                && s.logits_cap >= caps.logits
        }
        None => false,
    };
    if !fits {
        let logits = if caps.logits > 0 {
            Some(alloc_f32_buffer(device, caps.logits)?)
        } else {
            None
        };
        *guard = Some(DecodeScratch {
            h: alloc_f32_buffer(device, caps.hidden)?,
            x: alloc_f32_buffer(device, caps.hidden)?,
            x2: alloc_f32_buffer(device, caps.hidden)?,
            q: alloc_f32_buffer(device, caps.max_q)?,
            k: alloc_f32_buffer(device, caps.max_kv)?,
            v: alloc_f32_buffer(device, caps.max_kv)?,
            attn: alloc_f32_buffer(device, caps.attn)?,
            o: alloc_f32_buffer(device, caps.hidden)?,
            gate: alloc_f32_buffer(device, caps.max_gate)?,
            up: alloc_f32_buffer(device, caps.max_gate)?,
            act: alloc_f32_buffer(device, caps.max_gate)?,
            down: alloc_f32_buffer(device, caps.hidden)?,
            logits,
            chosen: crate::argmax::Choices::alloc(device, 1)?,
            resident: None,
            hidden_cap: caps.hidden,
            max_q_cap: caps.max_q,
            max_kv_cap: caps.max_kv,
            attn_cap: caps.attn,
            max_gate_cap: caps.max_gate,
            logits_cap: caps.logits,
        });
    }
    Ok(guard)
}

/// Bytes of the activation plane between two matmuls.
fn act_bytes(caps: &PrefillScratchCaps) -> usize {
    let width = caps.hidden.max(caps.max_q).max(caps.max_gate);
    caps.act.bytes(caps.batch * width)
}

impl PrefillScratch {
    /// What a step of the streams may write over: nothing a layer holds from
    /// one of them to the next.
    pub(super) fn free(&self) -> crate::altup::Free<'_> {
        crate::altup::Free {
            hidden: [&self.x2, &self.o],
            wide: [&self.gate, &self.up],
        }
    }

    pub(super) fn fits(&self, caps: &PrefillScratchCaps) -> bool {
        self.batch_cap >= caps.batch
            && self.hidden_cap >= caps.hidden
            && self.max_q_cap >= caps.max_q
            && self.max_kv_cap >= caps.max_kv
            && self.max_gate_cap >= caps.max_gate
            && self.attn_cap >= caps.attn
            && self.act_bytes >= act_bytes(caps)
    }

    pub(super) fn alloc(
        device: &Retained<ProtocolObject<dyn MTLDevice>>,
        caps: &PrefillScratchCaps,
    ) -> Result<Self, MetalError> {
        let bh = caps.batch * caps.hidden;
        let act_bytes = act_bytes(caps);
        Ok(PrefillScratch {
            h: alloc_f32_buffer(device, bh)?,
            x2: alloc_f32_buffer(device, bh)?,
            q: alloc_f32_buffer(device, caps.batch * caps.max_q)?,
            k: alloc_f32_buffer(device, caps.batch * caps.max_kv)?,
            v: alloc_f32_buffer(device, caps.batch * caps.max_kv)?,
            attn: alloc_f32_buffer(device, caps.attn)?,
            o: alloc_f32_buffer(device, bh)?,
            gate: alloc_f32_buffer(device, caps.batch * caps.max_gate)?,
            up: alloc_f32_buffer(device, caps.batch * caps.max_gate)?,
            // No f32 `act` plane: SwiGLU/GeGLU writes straight into
            // the plane for the down matmul, which also saves
            // `batch * max_gate * 4` bytes of scratch.
            down: alloc_f32_buffer(device, bh)?,
            act: device
                .newBufferWithLength_options(act_bytes, MTLResourceOptions::StorageModeShared)
                .ok_or(MetalError::BufferAllocFailed)?,
            act_bytes,
            attn_cap: caps.attn,
            batch_cap: caps.batch,
            hidden_cap: caps.hidden,
            max_q_cap: caps.max_q,
            max_kv_cap: caps.max_kv,
            max_gate_cap: caps.max_gate,
        })
    }
}

pub(super) fn borrow_prefill_scratch(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    caps: PrefillScratchCaps,
) -> Result<std::sync::MutexGuard<'static, Option<PrefillScratch>>, MetalError> {
    let mut guard = PREFILL_SCRATCH.lock().unwrap();
    if !guard.as_ref().is_some_and(|s| s.fits(&caps)) {
        *guard = Some(PrefillScratch::alloc(device, &caps)?);
    }
    Ok(guard)
}
