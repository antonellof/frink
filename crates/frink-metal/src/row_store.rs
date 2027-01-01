//! Rows on the device that a sequence adds to batch by batch: every row
//! ([`RowStore`]), or the newest ones ([`Window`]).

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLDevice, MTLResourceOptions};

use crate::gpu::MetalError;

type Device = ProtocolObject<dyn MTLDevice>;

/// Rows of one width, half or f32, that grow.
pub(crate) struct RowStore {
    pub buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub width: usize,
    rows: usize,
    /// Halves an element takes: 1 or 2.
    halves: usize,
}

impl RowStore {
    pub(crate) fn half(device: &Device, width: usize, rows: usize) -> Result<Self, MetalError> {
        Self::new(device, width, rows, 1)
    }

    pub(crate) fn f32(device: &Device, width: usize, rows: usize) -> Result<Self, MetalError> {
        Self::new(device, width, rows, 2)
    }

    fn new(device: &Device, width: usize, rows: usize, halves: usize) -> Result<Self, MetalError> {
        let bytes = width * rows * halves * 2;
        let buf = device
            .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
            .ok_or(MetalError::BufferAllocFailed)?;
        Ok(Self {
            buf,
            width,
            rows,
            halves,
        })
    }

    pub(crate) fn is_half(&self) -> bool {
        self.halves == 1
    }

    pub(crate) fn bytes(&self) -> usize {
        self.rows * self.row_bytes()
    }

    fn row_bytes(&self) -> usize {
        self.width * self.halves * 2
    }

    /// Makes room for `rows` rows, keeping the first `held`. No run may be
    /// in flight: each waits for its command buffer.
    pub(crate) fn reserve(
        &mut self,
        device: &Device,
        rows: usize,
        held: usize,
    ) -> Result<(), MetalError> {
        self.reserve_from(device, rows, 0, held)
    }

    /// [`Self::reserve`] keeping `held` rows from row `from`, which become
    /// the first.
    fn reserve_from(
        &mut self,
        device: &Device,
        rows: usize,
        from: usize,
        held: usize,
    ) -> Result<(), MetalError> {
        if rows <= self.rows && from == 0 {
            return Ok(());
        }
        let (at, elems) = (from * self.row_bytes(), held * self.width * self.halves);
        let was = crate::host_copy::read_at::<u16>(&self.buf, at, elems);
        if rows > self.rows {
            *self = Self::new(device, self.width, rows.next_power_of_two(), self.halves)?;
        }
        crate::host_copy::write(&self.buf, &was);
        Ok(())
    }
}

/// The rows of the newest positions, `keep` of them before the next batch.
pub(crate) struct Window {
    pub rows: RowStore,
    keep: usize,
    /// The position of row 0.
    pub first: usize,
}

impl Window {
    /// Over an empty `rows`.
    pub(crate) fn new(rows: RowStore, keep: usize) -> Self {
        Self {
            rows,
            keep,
            first: 0,
        }
    }

    /// The rows a window that keeps `keep` starts with: enough that a
    /// decode moves its rows once in many tokens.
    pub(crate) fn capacity(keep: usize) -> usize {
        (2 * keep).next_power_of_two().max(64)
    }

    /// Makes room for the rows of `n` positions from `start` on, keeping
    /// those of the `keep` before it. No run may be in flight.
    pub(crate) fn reserve(
        &mut self,
        device: &Device,
        start: usize,
        n: usize,
    ) -> Result<(), MetalError> {
        if start - self.first + n <= self.rows.rows {
            return Ok(());
        }
        let oldest = start.saturating_sub(self.keep).max(self.first);
        let held = start - oldest;
        self.rows
            .reserve_from(device, held + n, oldest - self.first, held)?;
        self.first = oldest;
        Ok(())
    }
}

/// `n` f32 rows of `rows` into `store`, from its row `at` on.
pub(crate) fn store_rows(
    encoder: &crate::bind::Enc,
    dev: &crate::bind::Dev,
    rows: &ProtocolObject<dyn MTLBuffer>,
    store: &RowStore,
    at: usize,
    n: usize,
) -> Result<(), MetalError> {
    let (at, elems) = (at * store.width, n * store.width);
    if store.halves == 1 {
        return crate::elem::encode_f32_to_f16_at(encoder, dev, rows, &store.buf, at, elems as u32);
    }
    let to = crate::bind::At::row(&store.buf, at, 1);
    crate::block_index::encode_take(encoder, dev, crate::bind::At::of(rows), to, elems)
}
