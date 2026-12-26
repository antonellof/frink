//! The KV cache on the device, and uploads.

use super::*;

/// Growable Metal-resident KV for one layer (`[seq, n_kv, head_dim]`).
///
/// Default **f16** matches llama.cpp `-ctk f16`. With `FRINK_CTK=q8_0` and a
/// viable head layout, stores ggml Q8_0 (~½ the bytes); attention kernels still
/// read f16 via a process-wide dequant scratch shared across layers.
pub struct MetalKvBuffers {
    pub(crate) dtype: MetalKvDtype,
    /// Whether the stored K went through the Hadamard rotation.
    ///
    /// Decided once, at construction, by
    /// [`crate::kv_wire::q4_rotation_viable`], and read by exactly
    /// two places: the append, which rotates, and the attention sites,
    /// which rotate the query to match. A wire written one way and read
    /// the other is a wrong answer rather than an error, so there is one
    /// field and no second derivation of it.
    pub(crate) k_rotated: bool,
    pub(crate) k: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(crate) v: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub seq_len: usize,
    /// How many leading rows of the host `KvCache` paired with this
    /// buffer hold the values this buffer holds.
    ///
    /// Host bookkeeping that no kernel reads. A Metal prefill that keeps
    /// the device authoritative advances the host cache with
    /// placeholder rows, so the host's row count alone cannot tell a
    /// reader whether its rows are real; this can (#630). Zero at
    /// construction, set by [`Self::upload_from_host`], and advanced by
    /// whoever downloads rows to the host.
    pub host_rows_real: usize,
    /// Which host cache this buffer mirrors (`frink_core`'s
    /// `KvCache::identity`), or `None` before anybody said.
    ///
    /// Host bookkeeping that no kernel reads, like `host_rows_real`. A
    /// buffer shared by every sequence a model serves (the decoder's
    /// arena) is matched to the cache in hand by this AND its length:
    /// the length alone passes a different sequence that has as many
    /// rows. Set by the caller that uploads, since this crate does not
    /// know what a host cache is; [`Self::with_capacity`] leaves it
    /// `None`, which matches no cache.
    pub host_owner: Option<u64>,
    pub(crate) capacity: usize,
}

// SAFETY: shared-mode MTLBuffers created once and mutated only from the
// decode thread that owns this cache (same justification as ResidentWeightBuffer).
unsafe impl Send for MetalKvBuffers {}
unsafe impl Sync for MetalKvBuffers {}

fn kv_store_nbytes(dtype: MetalKvDtype, elems: usize) -> Result<usize, MetalError> {
    match dtype {
        MetalKvDtype::F16 => Ok(elems * 2),
        d if d.is_q8_wire() => {
            if !elems.is_multiple_of(frink_quant::Q8_0_BLOCK_ELEMS) {
                return Err(MetalError::CommandFailed);
            }
            Ok((elems / frink_quant::Q8_0_BLOCK_ELEMS) * frink_quant::Q8_0_BLOCK_BYTES)
        }
        MetalKvDtype::Q4_0 => {
            if !elems.is_multiple_of(frink_quant::Q4_KV_GROUP) {
                return Err(MetalError::CommandFailed);
            }
            Ok((elems / frink_quant::Q4_KV_GROUP) * frink_quant::Q4_KV_BLOCK_BYTES)
        }
        _ => Ok(elems * 2),
    }
}

impl MetalKvBuffers {
    pub fn with_capacity(
        n_kv_heads: usize,
        head_dim: usize,
        max_seq_len: usize,
    ) -> Result<Self, MetalError> {
        let dtype = effective_metal_kv_dtype(n_kv_heads, head_dim);
        Self::with_capacity_dtype(n_kv_heads, head_dim, max_seq_len, dtype)
    }

    /// Allocate KV buffers with an explicit store dtype (tests / callers that
    /// bypass `FRINK_CTK`).
    pub fn with_capacity_dtype(
        n_kv_heads: usize,
        head_dim: usize,
        max_seq_len: usize,
        dtype: MetalKvDtype,
    ) -> Result<Self, MetalError> {
        let shared = shared_metal()?;
        let dtype = match dtype {
            d if d.is_q8_wire() && !metal_kv_q8_0_viable(n_kv_heads, head_dim) => {
                return Err(MetalError::CommandFailed);
            }
            MetalKvDtype::Q4_0 if !metal_kv_q4_viable(n_kv_heads, head_dim) => {
                return Err(MetalError::CommandFailed);
            }
            d if d.is_implemented() => d,
            _ => MetalKvDtype::F16,
        };
        let capacity = max_seq_len.max(1);
        let elems = capacity * n_kv_heads * head_dim;
        let nbytes = kv_store_nbytes(dtype, elems)?;
        let k = shared
            .device
            .newBufferWithLength_options(nbytes, MTLResourceOptions::StorageModeShared)
            .ok_or(MetalError::BufferAllocFailed)?;
        let v = shared
            .device
            .newBufferWithLength_options(nbytes, MTLResourceOptions::StorageModeShared)
            .ok_or(MetalError::BufferAllocFailed)?;
        Ok(Self {
            dtype,
            k_rotated: dtype == MetalKvDtype::Q4_0 && crate::kv_wire::q4_rotation_viable(head_dim),
            k,
            v,
            n_kv_heads,
            head_dim,
            seq_len: 0,
            host_rows_real: 0,
            host_owner: None,
            capacity,
        })
    }

    pub fn dtype(&self) -> MetalKvDtype {
        self.dtype
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub(crate) fn elems_per_token(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    /// Overwrites device K/V from host f32 caches (e.g. after CPU prefill),
    /// converting to the store dtype on the host.
    pub fn upload_from_host(
        &mut self,
        k: &[f32],
        v: &[f32],
        seq_len: usize,
    ) -> Result<(), MetalError> {
        assert_eq!(k.len(), seq_len * self.elems_per_token());
        assert_eq!(v.len(), seq_len * self.elems_per_token());
        if seq_len > self.capacity {
            return Err(MetalError::CommandFailed);
        }
        let n = seq_len * self.elems_per_token();
        match self.dtype {
            d if d.is_q8_wire() => {
                let k_q = frink_quant::quantize_q8_0(&k[..n]);
                let v_q = frink_quant::quantize_q8_0(&v[..n]);
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        k_q.as_ptr(),
                        self.k.contents().as_ptr() as *mut u8,
                        k_q.len(),
                    );
                    std::ptr::copy_nonoverlapping(
                        v_q.as_ptr(),
                        self.v.contents().as_ptr() as *mut u8,
                        v_q.len(),
                    );
                }
            }
            MetalKvDtype::Q4_0 => {
                // The store holds K rotated, so host rows are rotated on
                // the way in exactly as `kv_append_q4` rotates the
                // ones the GPU writes. The pair with the unrotate in
                // `tokens_host` is what keeps a sequence that crosses
                // between the two paths reading the same K.
                let k_rot: Vec<f32>;
                let k_in: &[f32] = if self.k_rotated {
                    let mut owned = k[..n].to_vec();
                    for row in owned.chunks_exact_mut(self.elems_per_token()) {
                        frink_quant::kv_rotation::rotate_row_inplace(row, self.head_dim);
                    }
                    k_rot = owned;
                    &k_rot
                } else {
                    &k[..n]
                };
                let k_q = frink_quant::pack_q4_kv_blocks(k_in);
                let v_q = frink_quant::pack_q4_kv_blocks(&v[..n]);
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        k_q.as_ptr(),
                        self.k.contents().as_ptr() as *mut u8,
                        k_q.len(),
                    );
                    std::ptr::copy_nonoverlapping(
                        v_q.as_ptr(),
                        self.v.contents().as_ptr() as *mut u8,
                        v_q.len(),
                    );
                }
            }
            _ => {
                let k_f16: Vec<u16> = k[..n]
                    .iter()
                    .map(|&x| half::f16::from_f32(x).to_bits())
                    .collect();
                let v_f16: Vec<u16> = v[..n]
                    .iter()
                    .map(|&x| half::f16::from_f32(x).to_bits())
                    .collect();
                let nbytes = n * 2;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        k_f16.as_ptr() as *const u8,
                        self.k.contents().as_ptr() as *mut u8,
                        nbytes,
                    );
                    std::ptr::copy_nonoverlapping(
                        v_f16.as_ptr() as *const u8,
                        self.v.contents().as_ptr() as *mut u8,
                        nbytes,
                    );
                }
            }
        }
        self.seq_len = seq_len;
        self.host_rows_real = seq_len;
        Ok(())
    }

    /// Copies the last appended token's K/V to host f32 (after a completed CB).
    pub fn last_token_host(&self) -> (Vec<f32>, Vec<f32>) {
        assert!(self.seq_len > 0);
        let (k, v) = self.tokens_host(self.seq_len - 1, 1);
        (k, v)
    }

    /// `n` tokens from `start` as the device stores them, borrowed, when
    /// the store is f16: a host cache that is f16 too copies them bit
    /// for bit, where [`Self::tokens_host`] widens every element to
    /// round it straight back (1.2 ms of LFM2-1.2B's 512-token prefill
    /// for its six attention layers). `None` for a quantized store.
    /// Only after the command buffers that wrote them completed.
    pub fn tokens_f16(&self, start: usize, n: usize) -> Option<(&[half::f16], &[half::f16])> {
        use half::slice::HalfBitsSliceExt;
        if self.dtype != MetalKvDtype::F16 {
            return None;
        }
        assert!(start + n <= self.seq_len);
        let per = self.elems_per_token();
        let (off, elems) = (start * per, n * per);
        // SAFETY: an f16 store's shared buffers hold `seq_len * per`
        // u16s each (`tokens_host`'s f16 arm reads the same range), and
        // the borrow of `self` keeps them alive and unwritten: every
        // writer takes `&mut self`.
        let (k, v) = unsafe {
            (
                std::slice::from_raw_parts(self.k.contents().as_ptr() as *const u16, off + elems),
                std::slice::from_raw_parts(self.v.contents().as_ptr() as *const u16, off + elems),
            )
        };
        Some((
            k[off..].reinterpret_cast::<half::f16>(),
            v[off..].reinterpret_cast::<half::f16>(),
        ))
    }

    /// Downloads `n` tokens starting at `start` as f32 (after a completed CB).
    pub fn tokens_host(&self, start: usize, n: usize) -> (Vec<f32>, Vec<f32>) {
        assert!(start + n <= self.seq_len);
        let per = self.elems_per_token();
        let off = start * per;
        let elems = n * per;
        match self.dtype {
            d if d.is_q8_wire() => {
                let nbytes =
                    (elems / frink_quant::Q8_0_BLOCK_ELEMS) * frink_quant::Q8_0_BLOCK_BYTES;
                let byte_off =
                    (off / frink_quant::Q8_0_BLOCK_ELEMS) * frink_quant::Q8_0_BLOCK_BYTES;
                let k_ptr = self.k.contents();
                let v_ptr = self.v.contents();
                let k_bytes = unsafe {
                    std::slice::from_raw_parts(k_ptr.as_ptr().add(byte_off) as *const u8, nbytes)
                };
                let v_bytes = unsafe {
                    std::slice::from_raw_parts(v_ptr.as_ptr().add(byte_off) as *const u8, nbytes)
                };
                (
                    frink_quant::dequant_q8_0(k_bytes).expect("q8 k aligned"),
                    frink_quant::dequant_q8_0(v_bytes).expect("q8 v aligned"),
                )
            }
            MetalKvDtype::Q4_0 => {
                let nbytes = (elems / frink_quant::Q4_KV_GROUP) * frink_quant::Q4_KV_BLOCK_BYTES;
                let byte_off = (off / frink_quant::Q4_KV_GROUP) * frink_quant::Q4_KV_BLOCK_BYTES;
                let k_ptr = self.k.contents();
                let v_ptr = self.v.contents();
                let k_bytes = unsafe {
                    std::slice::from_raw_parts(k_ptr.as_ptr().add(byte_off) as *const u8, nbytes)
                };
                let v_bytes = unsafe {
                    std::slice::from_raw_parts(v_ptr.as_ptr().add(byte_off) as *const u8, nbytes)
                };
                let mut k = frink_quant::unpack_q4_kv_blocks(k_bytes).expect("q4 k");
                // The device store holds K rotated; the host cache this
                // feeds is read by host kernels whose queries are not,
                // so the rotation is undone on the way out. This is the
                // one site that reads a rotated store as plain K.
                if self.k_rotated {
                    for row in k.chunks_exact_mut(per) {
                        frink_quant::kv_rotation::unrotate_row_inplace(row, self.head_dim);
                    }
                }
                (k, frink_quant::unpack_q4_kv_blocks(v_bytes).expect("q4 v"))
            }
            _ => {
                let k_ptr = self.k.contents();
                let v_ptr = self.v.contents();
                let k = unsafe {
                    std::slice::from_raw_parts(k_ptr.as_ptr() as *const u16, off + elems)
                };
                let v = unsafe {
                    std::slice::from_raw_parts(v_ptr.as_ptr() as *const u16, off + elems)
                };
                (
                    k[off..off + elems]
                        .iter()
                        .map(|&b| half::f16::from_bits(b).to_f32())
                        .collect(),
                    v[off..off + elems]
                        .iter()
                        .map(|&b| half::f16::from_bits(b).to_f32())
                        .collect(),
                )
            }
        }
    }
}

/// Process-wide f16 view of Q8_0 KV for FA/GQA (one pair shared across layers).
pub(super) struct Q8AttnScratch {
    pub(super) k: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) v: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// Rotated Q for a `k_rotated` store. f32, and sized by the query
    /// rather than the cache, so it rides on the same guard: the
    /// rotated K and the query that can read it are produced under one
    /// lock and cannot be taken apart.
    pub(super) q: Retained<ProtocolObject<dyn MTLBuffer>>,
    q_elems_cap: usize,
    elems_cap: usize,
}

// SAFETY: gated by Q8_ATTN_SCRATCH mutex; encode holds the lock for the CB encode.
unsafe impl Send for Q8AttnScratch {}

static Q8_ATTN_SCRATCH: Mutex<Option<Q8AttnScratch>> = Mutex::new(None);

pub(super) fn borrow_q8_attn_scratch(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    elems: usize,
    q_elems: usize,
) -> Result<std::sync::MutexGuard<'static, Option<Q8AttnScratch>>, MetalError> {
    let mut guard = Q8_ATTN_SCRATCH.lock().unwrap();
    let fits = guard
        .as_ref()
        .is_some_and(|s| s.elems_cap >= elems && s.q_elems_cap >= q_elems);
    if !fits {
        let elems = elems.max(guard.as_ref().map_or(0, |s| s.elems_cap)).max(1);
        let q_elems = q_elems
            .max(guard.as_ref().map_or(0, |s| s.q_elems_cap))
            .max(1);
        let nbytes = elems * 2;
        *guard = Some(Q8AttnScratch {
            k: device
                .newBufferWithLength_options(nbytes, MTLResourceOptions::StorageModeShared)
                .ok_or(MetalError::BufferAllocFailed)?,
            v: device
                .newBufferWithLength_options(nbytes, MTLResourceOptions::StorageModeShared)
                .ok_or(MetalError::BufferAllocFailed)?,
            q: device
                .newBufferWithLength_options(q_elems * 4, MTLResourceOptions::StorageModeShared)
                .ok_or(MetalError::BufferAllocFailed)?,
            q_elems_cap: q_elems,
            elems_cap: elems,
        });
    }
    Ok(guard)
}

pub(crate) fn alloc_f32_buffer(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    n: usize,
) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, MetalError> {
    device
        .newBufferWithLength_options(n * 4, MTLResourceOptions::StorageModeShared)
        .ok_or(MetalError::BufferAllocFailed)
}

pub(super) fn alloc_half_buffer(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    n: usize,
) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, MetalError> {
    device
        .newBufferWithLength_options(n * 2, MTLResourceOptions::StorageModeShared)
        .ok_or(MetalError::BufferAllocFailed)
}

pub(super) fn alloc_u32_buffer(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    n: usize,
) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, MetalError> {
    device
        .newBufferWithLength_options(n * 4, MTLResourceOptions::StorageModeShared)
        .ok_or(MetalError::BufferAllocFailed)
}

pub(crate) fn upload_f32(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    data: &[f32],
) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, MetalError> {
    let mut owned = data.to_vec();
    unsafe {
        device.newBufferWithBytes_length_options(
            NonNull::new(owned.as_mut_ptr() as *mut _).unwrap(),
            owned.len() * 4,
            MTLResourceOptions::StorageModeShared,
        )
    }
    .ok_or(MetalError::BufferAllocFailed)
}

/// Upload host f32 as packed f16 (Metal KV / host-probe GQA).
/// An f16 slice as a shared buffer, bits as they are.
#[cfg(test)]
pub(crate) fn upload_f16(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    data: &[half::f16],
) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, MetalError> {
    // SAFETY: `newBufferWithBytes` copies `data.len() * 2` bytes out of
    // the live slice before returning; an empty slice is never passed
    // (the attention caller holds at least one key).
    unsafe {
        device.newBufferWithBytes_length_options(
            NonNull::new(data.as_ptr() as *mut _).unwrap(),
            data.len() * 2,
            MTLResourceOptions::StorageModeShared,
        )
    }
    .ok_or(MetalError::BufferAllocFailed)
}

pub(crate) fn upload_f16_from_f32(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    data: &[f32],
) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, MetalError> {
    let mut bits: Vec<u16> = data
        .iter()
        .map(|&x| half::f16::from_f32(x).to_bits())
        .collect();
    unsafe {
        device.newBufferWithBytes_length_options(
            NonNull::new(bits.as_mut_ptr() as *mut _).unwrap(),
            bits.len() * 2,
            MTLResourceOptions::StorageModeShared,
        )
    }
    .ok_or(MetalError::BufferAllocFailed)
}

pub(crate) fn copy_f32_into(buf: &ProtocolObject<dyn MTLBuffer>, data: &[f32]) {
    let nbytes = data.len() * 4;
    debug_assert!(buf.length() >= nbytes);
    unsafe {
        std::ptr::copy_nonoverlapping(
            data.as_ptr() as *const u8,
            buf.contents().as_ptr() as *mut u8,
            nbytes,
        );
    }
}
