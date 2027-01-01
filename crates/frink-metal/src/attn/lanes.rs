//! The sequences a stack's batch is made of.

use super::*;

/// One sequence's part of a stack batch: `rows` consecutive rows, which
/// continue its own device KV. The lanes' rows follow one another in the
/// batch in the lanes' order. A prompt is one lane; the continuous
/// batch's decode step has one per request.
pub struct StackLane<'a> {
    /// The sequence's caches, one per slot the layers name.
    pub kvs: &'a mut [MetalKvBuffers],
    pub rows: usize,
}

impl StackLane<'_> {
    /// Its rows are in its KV, or will be before anything reads them.
    pub(super) fn advance(&mut self) {
        for kv in self.kvs.iter_mut() {
            kv.seq_len += self.rows;
        }
    }
}

/// `Err` where a lane has no room for its rows; panics where the lanes do
/// not make up the batch or their caches differ in shape.
pub(super) fn check_lanes(
    lanes: &[StackLane<'_>],
    batch: usize,
    positions: &RopePositions<'_>,
) -> Result<(), MetalError> {
    assert_eq!(
        lanes.iter().map(|l| l.rows).sum::<usize>(),
        batch,
        "every row belongs to one lane"
    );
    assert!(
        lanes.len() == 1 || !matches!(positions, RopePositions::Run(_)),
        "the rows of several sequences are not one run of positions"
    );
    let first = &*lanes[0].kvs;
    for lane in lanes {
        assert!(lane.rows > 0, "a lane with no rows");
        assert_eq!(lane.kvs.len(), first.len(), "one cache per slot, per lane");
        // Every slot holds the same sequence, so its rows land at one row
        // in all of them; their RoPE positions are `positions`, not that.
        let held = lane.kvs.first().map_or(0, |kv| kv.seq_len);
        for (kv, like) in lane.kvs.iter().zip(first) {
            assert_eq!(kv.seq_len, held, "every slot holds the same rows");
            assert_eq!(
                (kv.n_kv_heads, kv.head_dim, kv.dtype, kv.k_rotated),
                (like.n_kv_heads, like.head_dim, like.dtype, like.k_rotated),
                "one cache shape for every lane"
            );
            if kv.seq_len + lane.rows > kv.capacity {
                return Err(MetalError::CommandFailed);
            }
        }
    }
    Ok(())
}
