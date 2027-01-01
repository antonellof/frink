//! Weights and `f32` planes that stay on the device.

use super::*;

/// Process-wide cache of quantized weight `MTLBuffer`s, looked up by
/// the host slice's base pointer and length and served only when the
/// entry can still prove it holds those bytes -- see
/// [`crate::resident_cache`] for why a lookup key is not an identity.
pub(crate) struct ResidentWeightBuffer {
    pub(crate) buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// Byte offset of the weight bytes within `buffer`. Non-zero only on
    /// the zero-copy (`BytesNoCopy`) path, where the buffer wraps pages of
    /// a mapped checkpoint and the tensor starts this far into them.
    /// Copy-path buffers always have offset 0. Every kernel that binds
    /// this buffer at argument slot 0 must bind it at this offset.
    pub(crate) weight_offset: usize,
    nbytes: usize,
    /// Sampled fingerprint of the host bytes this buffer was built from.
    /// `(pointer, length)` is *not* an identity: free a tensor and the
    /// allocator can hand the same address and length to a different one,
    /// after which the cache would serve the old contents. Long-lived
    /// mmap-backed weights never hit that, but owned `WeightBytes` and
    /// short-lived test fixtures do. Checked on every cache hit.
    fingerprint: u64,
    /// The region this entry aliases, whose mapping or slab it keeps
    /// alive; `None` for a copy.
    region: Option<Arc<AliasRegion>>,
}

/// Cheap content fingerprint: FNV-1a over at most 64 sampled 8-byte
/// words spread across the slice, plus the length. Hashing a 200 MB
/// tensor on every matmul would cost more than the upload it is
/// protecting; sampling makes an accidental collision between two
/// distinct tensors of equal length vanishingly unlikely at constant
/// cost.
fn weight_fingerprint(weights: &[u8]) -> u64 {
    const SAMPLES: usize = 64;
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(0x100_0000_01b3);
    };
    mix(weights.len() as u64);
    let stride = (weights.len() / SAMPLES).max(1);
    let mut off = 0usize;
    while off < weights.len() {
        let end = (off + 8).min(weights.len());
        let mut word = [0u8; 8];
        word[..end - off].copy_from_slice(&weights[off..end]);
        mix(u64::from_le_bytes(word));
        off += stride;
    }
    h
}

// SAFETY: same justification as `SharedMetal` -- `MTLBuffer` created
// once and only read by compute kernels is safe to share across threads
// that each build their own command buffer/encoder.
unsafe impl Send for ResidentWeightBuffer {}
// SAFETY: as for `Send`.
unsafe impl Sync for ResidentWeightBuffer {}

impl ResidentWeightBuffer {
    /// The bytes at `offset` of `region`, in place.
    pub(super) fn alias(region: Arc<AliasRegion>, offset: usize) -> Self {
        if region.is_owned() {
            crate::expert_slab::note_slab_bind();
        }
        Self {
            buffer: region.buffer.clone(),
            weight_offset: offset,
            nbytes: 0,      // aliased: no cache-budget cost
            fingerprint: 0, // unused: an aliased address is an identity
            region: Some(region),
        }
    }

    /// A computed tensor at `offset` of `buffer`, bound where a matrix is
    /// for one submission. Never cached.
    pub(crate) fn computed(buffer: Retained<ProtocolObject<dyn MTLBuffer>>, offset: usize) -> Self {
        Self {
            buffer,
            weight_offset: offset,
            nbytes: 0,
            fingerprint: 0,
            region: None,
        }
    }

    pub(super) fn is_alias(&self) -> bool {
        self.region.is_some()
    }
}

impl Resident for ResidentWeightBuffer {
    /// One proof per way this entry can have been built.
    ///
    /// A `BytesNoCopy` alias holds an `Arc<AliasRegion>`, and that
    /// keepalive is what makes its address an identity: the mapping
    /// cannot be unmapped while the entry lives, so the kernel cannot
    /// reissue the range to a second file. There is also nothing to
    /// compare, because the device bytes ARE the host bytes.
    ///
    /// A copied entry owns its bytes, and the host allocation behind
    /// the address can be freed and reissued, so it carries a
    /// fingerprint of what it was built from. Sampled rather than
    /// exhaustive: the copy path is what an expert-streaming lease
    /// takes, where comparing a whole matrix per matvec would cost what
    /// the upload it skips costs. That is a weaker proof than
    /// [`ResidentF32Buffer`]'s, and saying so is the honest version.
    fn still_holds(&self, host: &[u8]) -> bool {
        self.region.is_some() || self.fingerprint == weight_fingerprint(host)
    }

    fn resident_bytes(&self) -> usize {
        self.nbytes
    }
}

type WeightCacheMap = HashMap<HostKey, Arc<ResidentWeightBuffer>>;

static WEIGHT_CACHE: Mutex<Option<WeightCacheMap>> = Mutex::new(None);

thread_local! {
    static TL_WEIGHT_CACHE: RefCell<WeightCacheMap> = RefCell::new(HashMap::new());
}

pub(crate) fn resident_weight_buffer(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    weights: &[u8],
) -> Result<Arc<ResidentWeightBuffer>, MetalError> {
    get_or_build(&WEIGHT_CACHE, &TL_WEIGHT_CACHE, weights, || {
        build_resident_weight_buffer(device, weights)
    })
}

/// Drops the process-wide weight cache's aliases of `region`, for a
/// region whose owner is giving its memory back.
pub(crate) fn forget_aliases_of(region: &Arc<AliasRegion>) {
    if let Some(cache) = WEIGHT_CACHE.lock().unwrap().as_mut() {
        cache.retain(|_, w| !w.region.as_ref().is_some_and(|r| Arc::ptr_eq(r, region)));
    }
}

/// Build a resident weight buffer for `weights`.
///
/// Prefer zero-copy: a slice inside a tensor the loader registered
/// ([`crate::weight_mmap`]), or inside an expert slab, aliases that
/// region's MTLBuffer at its offset there (no `to_vec` double). Owned /
/// unregistered slices fall back to a Shared copy.
fn build_resident_weight_buffer(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    weights: &[u8],
) -> Result<ResidentWeightBuffer, MetalError> {
    if !weights.is_empty() {
        let (start, len) = (weights.as_ptr() as usize, weights.len());
        if let Some((region, offset)) = find_alias(device, start, len) {
            return Ok(ResidentWeightBuffer::alias(region, offset));
        }
    }

    // Fallback: copy the bytes into a fresh Shared buffer (offset 0).
    let buffer = crate::host_copy::upload(device, weights)?;
    Ok(ResidentWeightBuffer {
        buffer,
        weight_offset: 0,
        nbytes: weights.len(),
        fingerprint: weight_fingerprint(weights),
        region: None,
    })
}

static PACKED_WEIGHT_CACHE: Mutex<Option<WeightCacheMap>> = Mutex::new(None);

thread_local! {
    static TL_PACKED_WEIGHT_CACHE: RefCell<WeightCacheMap> = RefCell::new(HashMap::new());
}

/// A weight the kernels cannot read as the host holds it (rows padded
/// to a whole number of GEMM blocks, a BF16 matrix held widened on the
/// host), uploaded as the bytes `pack` writes and cached under the HOST
/// bytes, so the same matrix is packed once (`crate::vision`). `pack`
/// may refuse. The entry's
/// fingerprint is of `host`, which is what [`Resident::still_holds`]
/// compares on every hit: a recycled address with other bytes is a
/// miss, as for [`resident_weight_buffer`]. A cache of its own, because
/// the same host bytes would otherwise look up the unpacked upload.
pub(crate) fn resident_packed_weight_buffer(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    host: &[u8],
    pack: impl FnOnce() -> Result<Vec<u8>, MetalError>,
) -> Result<Arc<ResidentWeightBuffer>, MetalError> {
    get_or_build(&PACKED_WEIGHT_CACHE, &TL_PACKED_WEIGHT_CACHE, host, || {
        let packed = pack()?;
        // SAFETY: `newBufferWithBytes` copies `packed.len()` bytes out of
        // the live vector before returning; a GEMM weight is never empty
        // (`crate::vision` returns before packing an empty product).
        let buffer = unsafe {
            device.newBufferWithBytes_length_options(
                NonNull::new(packed.as_ptr() as *mut _).ok_or(MetalError::BufferAllocFailed)?,
                packed.len(),
                MTLResourceOptions::StorageModeShared,
            )
        }
        .ok_or(MetalError::BufferAllocFailed)?;
        Ok(ResidentWeightBuffer {
            buffer,
            weight_offset: 0,
            nbytes: packed.len(),
            fingerprint: weight_fingerprint(host),
            region: None,
        })
    })
}

pub(crate) struct ResidentF32Buffer {
    pub(crate) buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    nbytes: usize,
    /// The shared plane this was uploaded from, held so its address
    /// stays an identity for as long as this entry lives.
    keep: Arc<[f32]>,
}

impl Resident for ResidentF32Buffer {
    /// An address compare, which is a proof here for the reason an mmap
    /// alias's is: the entry holds the plane's allocation, so the
    /// address cannot have been reissued to other bytes, and nothing
    /// can write through an `Arc` this entry also holds
    /// (`Arc::make_mut` copies first), so the bytes behind it are the
    /// ones uploaded.
    ///
    /// It used to be a compare of every byte, for a borrowed slice
    /// whose allocation the entry could not keep alive (GitHub issue
    /// #180). That was affordable for one norm and not for a decode
    /// token's worth of them: 26 MB a token on gpt-oss's expert biases,
    /// 35 to 94 MB on the Mamba planes, 1 to 8 MB of norms, biases and
    /// conv taps on every other stack, read again on every token and
    /// several times slower while the previous command buffer was
    /// streaming weights. Borrowed slices no longer reach this cache.
    fn still_holds(&self, host: &[u8]) -> bool {
        self.nbytes == host.len() && std::ptr::eq(self.keep.as_ptr() as *const u8, host.as_ptr())
    }

    fn resident_bytes(&self) -> usize {
        self.nbytes
    }

    /// The cache's clone is the last one: the model that owned the
    /// plane is gone, and so is every caller who could look it up.
    fn orphaned(&self) -> bool {
        Arc::strong_count(&self.keep) == 1
    }
}

// SAFETY: same justification as `SharedMetal` -- `MTLBuffer` created
// once and only read by compute kernels is safe to share across threads
// that each build their own command buffer/encoder.
unsafe impl Send for ResidentF32Buffer {}
// SAFETY: as for `Send`.
unsafe impl Sync for ResidentF32Buffer {}

type F32CacheMap = HashMap<HostKey, Arc<ResidentF32Buffer>>;

static F32_CACHE: Mutex<Option<F32CacheMap>> = Mutex::new(None);

thread_local! {
    static TL_F32_CACHE: RefCell<F32CacheMap> = RefCell::new(HashMap::new());
}

/// Lookups [`resident_f32_shared`] answered from the cache, and uploads
/// it made, process-wide (`resident_f32_counts`).
static F32_HITS: AtomicU64 = AtomicU64::new(0);
static F32_UPLOADS: AtomicU64 = AtomicU64::new(0);

/// `(hits, uploads)` of the resident f32 cache since the process
/// started.
///
/// A steady-state decode token makes no uploads. One that does is
/// handed a plane its caller rebuilt for the token, which costs the
/// upload every token and which the cache then keeps until the next
/// miss finds it orphaned. The Metal decode suites pin a steady-state
/// token to zero (`tests/common`'s `decode_with_resident_planes`).
/// Process-wide rather than per thread because a decode token's layers
/// may be encoded on a pool worker; a test reading it must be the only
/// Metal user in its process, which `pin_backend` already asks of it.
pub fn resident_f32_counts() -> (u64, u64) {
    (
        F32_HITS.load(Ordering::Relaxed),
        F32_UPLOADS.load(Ordering::Relaxed),
    )
}

/// The resident copy of an f32 plane its owner shares: norms, biases,
/// conv taps, RoPE divisors, f32 routers. The entry holds a clone of
/// `plane`, which makes a hit an address compare (see
/// [`ResidentF32Buffer::still_holds`]); the plane outlives its owner
/// while the entry is cached, as a mapped file outlives its model behind
/// an mmap alias, until the next miss finds it orphaned and drops it.
///
/// There is no borrowed-slice twin. The plane types the stacks take are
/// `&Arc<[f32]>` so that a caller holding a `Vec` cannot reach this
/// cache with a slice it would then have to compare in full.
pub(crate) fn resident_f32_shared(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    plane: &Arc<[f32]>,
) -> Result<Arc<ResidentF32Buffer>, MetalError> {
    let nbytes = std::mem::size_of_val(&**plane);
    // SAFETY: an initialised `[f32]` is `nbytes` initialised bytes, and
    // `u8` has no alignment requirement. Read-only, and the borrow of
    // `plane` outlives the view.
    let host = unsafe { std::slice::from_raw_parts(plane.as_ptr() as *const u8, nbytes) };
    let mut uploaded = false;
    let got = get_or_build(&F32_CACHE, &TL_F32_CACHE, host, || {
        uploaded = true;
        upload_f32_plane(device, plane)
    })?;
    let counter = if uploaded { &F32_UPLOADS } else { &F32_HITS };
    counter.fetch_add(1, Ordering::Relaxed);
    Ok(got)
}

/// An f32 WEIGHT MATRIX (a prefill router, `ffn_gate_inp`), resident
/// through the weight cache: a `WeightMatrix::F32` owns a `Vec`, which
/// is what that cache's sampled fingerprint proves at constant cost.
/// The f32 plane cache's proof is an address it holds, which a matrix
/// borrowed out of a `Tensor` cannot give it. Bind at `weight_offset`.
pub(crate) fn resident_f32_matrix(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    data: &[f32],
) -> Result<Arc<ResidentWeightBuffer>, MetalError> {
    let bytes = crate::host_copy::bytes_of(data);
    resident_weight_buffer(device, bytes)
}

fn upload_f32_plane(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    plane: &Arc<[f32]>,
) -> Result<ResidentF32Buffer, MetalError> {
    let nbytes = std::mem::size_of_val(&**plane);
    // SAFETY: `plane` holds `nbytes` initialised bytes and outlives the
    // call, which copies them into the buffer.
    let buffer = unsafe {
        device.newBufferWithBytes_length_options(
            NonNull::new(plane.as_ptr() as *mut _).unwrap(),
            nbytes,
            MTLResourceOptions::StorageModeShared,
        )
    }
    .ok_or(MetalError::BufferAllocFailed)?;
    Ok(ResidentF32Buffer {
        buffer,
        nbytes,
        keep: plane.clone(),
    })
}
