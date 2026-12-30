//! Where a packed expert plane lies: bytes the host holds still, or an
//! expert store's slab, parts of which it writes meanwhile.

use std::marker::PhantomData;
use std::sync::Arc;

use super::*;

/// The bytes of one packed plane, from its first matrix on.
///
/// The plane of a streamed layer is the store's whole slab
/// ([`crate::expert_slab`]), and a read may land in a slot no launch has
/// pinned while a launch reads the others. No `&[u8]` may cover it then,
/// so such a plane is an address and a length, which nothing on the host
/// reads through.
#[derive(Clone, Copy)]
pub struct PlaneBytes<'a> {
    start: NonNull<u8>,
    len: usize,
    /// The bytes themselves, for a plane that is not a slab's.
    host: Option<&'a [u8]>,
    _slab: PhantomData<&'a crate::expert_slab::MetalSlab>,
}

// SAFETY: an address nothing here reads through, and a shared slice.
unsafe impl Send for PlaneBytes<'_> {}
// SAFETY: as above.
unsafe impl Sync for PlaneBytes<'_> {}

impl<'a> From<&'a [u8]> for PlaneBytes<'a> {
    fn from(host: &'a [u8]) -> Self {
        Self {
            start: NonNull::from(host).cast(),
            len: host.len(),
            host: Some(host),
            _slab: PhantomData,
        }
    }
}

impl<'a> PlaneBytes<'a> {
    /// `len` bytes at `start` of a [`crate::expert_slab::MetalSlab`]. A
    /// launch over a range no live slab holds is refused.
    pub fn in_slab(start: NonNull<u8>, len: usize) -> Self {
        Self {
            start,
            len,
            host: None,
            _slab: PhantomData,
        }
    }

    pub(super) fn key(&self) -> (usize, usize) {
        (self.start.as_ptr() as usize, self.len)
    }

    /// Whether `buffer`, found under [`Self::key`], still is this plane.
    pub(super) fn is_held_by(&self, buffer: &ResidentWeightBuffer) -> bool {
        match self.host {
            Some(host) => buffer.still_holds(host),
            None => buffer.is_alias(),
        }
    }

    pub(super) fn resident(
        &self,
        device: &Retained<ProtocolObject<dyn MTLDevice>>,
    ) -> Result<Arc<ResidentWeightBuffer>, MetalError> {
        if let Some(host) = self.host {
            return resident_weight_buffer(device, host);
        }
        let (start, len) = self.key();
        find_alias(device, start, len)
            .filter(|(region, _)| region.is_owned())
            .map(|(region, at)| Arc::new(ResidentWeightBuffer::alias(region, at)))
            .ok_or(MetalError::Unsupported("a slab Metal did not allocate"))
    }
}
