//! The sequences a stack's batch is made of.

use super::encode::small_batch;
use super::fa_batch::Queries;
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

/// One sequence's queries in an attention batch: `rows` of them from row
/// `first`, over the `held` rows its own cache has before them and the
/// `rows` appended to it.
#[derive(Clone, Copy)]
pub(crate) struct AttnLane<'a> {
    pub(crate) kv: &'a MetalKvBuffers,
    pub(crate) first: usize,
    pub(crate) rows: usize,
    pub(crate) held: usize,
}

impl<'a> AttnLane<'a> {
    /// A batch that is all one sequence's.
    pub(crate) fn whole(kv: &'a MetalKvBuffers, rows: usize) -> Self {
        Self {
            kv,
            first: 0,
            rows,
            held: kv.seq_len,
        }
    }
}

/// Every lane's K and V buffers.
fn caches_of<'a>(lanes: &[AttnLane<'a>]) -> Vec<&'a ProtocolObject<dyn MTLBuffer>> {
    lanes.iter().flat_map(|l| [&*l.kv.k, &*l.kv.v]).collect()
}

/// Appends every lane's K and V rows to its own cache, as one concurrent
/// set: they read disjoint rows and write different caches.
pub(crate) fn encode_kv_append_lanes(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    mrs: &mut MemRanges,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    k: &ProtocolObject<dyn MTLBuffer>,
    v: &ProtocolObject<dyn MTLBuffer>,
    lanes: &[AttnLane<'_>],
) -> Result<(), MetalError> {
    let caches = caches_of(lanes);
    mrs.begin_op(encoder, &[k, v], &caches);
    for lane in lanes {
        let width = lane.kv.elems_per_token();
        encode_kv_store_append(
            encoder,
            device,
            RowsAt::after_f32(k, lane.first * width),
            RowsAt::after_f32(v, lane.first * width),
            lane.kv,
            (lane.held * width) as u32,
            (lane.rows * width) as u32,
        )?;
    }
    mrs.end_op(&[k, v], &caches);
    Ok(())
}

/// `lanes` cut where the next one has no room beside the others
/// ([`fa_batch::AT_ONCE`]).
fn side_by_side<'s, 'a>(lanes: &'s [Queries<'a>]) -> Vec<&'s [Queries<'a>]> {
    let (mut sets, mut from, mut rows) = (Vec::new(), 0, 0);
    for (i, lane) in lanes.iter().enumerate() {
        rows += lane.n_q as usize;
        if rows > fa_batch::AT_ONCE {
            sets.push(&lanes[from..i]);
            (from, rows) = (i, lane.n_q as usize);
        }
    }
    sets.push(&lanes[from..]);
    sets
}

/// Prefill GQA of every lane against its own KV cache, hazard-tracked
/// through `mrs`. `out` is as long as [`fa_batch::answer_len`] of the lanes.
///
/// The lanes write disjoint rows of `out` and run concurrently, unless
/// the caches are quantized: those are dequantized into a *shared,
/// process-wide* f16 scratch first, so one lane has to finish reading it
/// before the next fills it. That scratch is the one buffer in the
/// prefill layer that is not visible to the caller, so the tracking has
/// to happen in here: the next layer's dequant writes it again (WAR
/// against this layer's GQA read) and nothing outside would know to
/// order those.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_gqa_prefill_with_kv(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    mrs: &mut MemRanges,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    q: &ProtocolObject<dyn MTLBuffer>,
    lanes: &[AttnLane<'_>],
    out: &ProtocolObject<dyn MTLBuffer>,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    score: Score,
    mask: AttnMask<'_>,
) -> Result<(), MetalError> {
    // Both hold an entry per query of the whole batch.
    assert!(mask.visible.is_none() && mask.blocks.is_none() || lanes.len() == 1);
    let q_width = (n_heads * head_dim) as usize;
    let dtype = lanes[0].kv.dtype;
    // Behind the rows of every lane ([`fa_batch::answer_len`]).
    let batch = lanes.iter().map(|l| l.rows).sum::<usize>();
    let parts = RowsAt::after_f32(out, batch * q_width);
    let small = |n_q| small_batch(PrefillAttnKernel::Auto, &mask, head_dim, n_q);
    // Small batches beside each other, or others.
    let attend = |lanes: &[Queries<'_>]| {
        if lanes.iter().all(|l| small(l.n_q)) {
            crate::dispatch::note_attention();
            return fa_batch::encode(
                encoder,
                device,
                lanes,
                parts,
                n_heads,
                n_kv_heads,
                head_dim,
                score.args(head_dim),
                mask,
                dtype,
                None,
            );
        }
        lanes.iter().try_for_each(|l| {
            encode_gqa_prefill(
                encoder,
                device,
                l.q,
                l.k,
                l.v,
                l.out,
                n_heads,
                n_kv_heads,
                head_dim,
                l.n_q,
                l.before,
                score,
                mask,
                PrefillAttnKernel::Auto,
                dtype,
            )
        })
    };
    let at = |lane: &AttnLane<'_>| RowsAt::after_f32(q, lane.first * q_width);
    if !lanes.iter().any(|l| l.kv.dtype.needs_f16_scratch()) {
        let mut srcs = vec![q];
        srcs.extend(caches_of(lanes));
        let queries = lanes.iter().map(|l| Queries {
            q: at(l),
            k: &l.kv.k,
            v: &l.kv.v,
            out: RowsAt::after_f32(out, l.first * q_width),
            n_q: l.rows as u32,
            before: l.held as u32,
        });
        let (few, many): (Vec<_>, Vec<_>) = queries.partition(|l| small(l.n_q));
        for set in side_by_side(&few).into_iter().chain([&many[..]]) {
            if set.is_empty() {
                continue;
            }
            // One set waits for the last through `out`, whose end is the
            // room that both add up in.
            mrs.begin_op(encoder, &srcs, &[out]);
            attend(set)?;
            mrs.end_op(&srcs, &[out]);
        }
        return Ok(());
    }
    // One borrow, at the longest lane's size: growing it between lanes
    // would replace buffers the encoder already refers to.
    let elems = |l: &AttnLane<'_>| (l.held + l.rows) * l.kv.elems_per_token();
    let most = |f: &dyn Fn(&AttnLane<'_>) -> usize| lanes.iter().map(f).max().unwrap_or(0);
    let mut guard = borrow_q8_attn_scratch(device, most(&elems), most(&|l| l.rows * q_width))?;
    let scratch = guard.as_mut().unwrap();
    let (sk, sv, sq) = (scratch.k.as_ref(), scratch.v.as_ref(), scratch.q.as_ref());
    for lane in lanes {
        let kv = lane.kv;
        let (kk, vv, n) = (kv.k.as_ref(), kv.v.as_ref(), elems(lane) as u32);
        mrs.begin_op(encoder, &[kk, vv], &[sk, sv]);
        encode_kv_dequant_to_f16(encoder, device, kv.dtype, &kv.k, &scratch.k, n)?;
        encode_kv_dequant_to_f16(encoder, device, kv.dtype, &kv.v, &scratch.v, n)?;
        mrs.end_op(&[kk, vv], &[sk, sv]);
        let lane_q = if kv.k_rotated {
            mrs.begin_op(encoder, &[q], &[sq]);
            crate::kv_wire::encode_rotate_q_q4(
                encoder,
                device,
                at(lane),
                &scratch.q,
                lane.rows as u32,
                n_heads,
                n_kv_heads,
                head_dim,
            )?;
            mrs.end_op(&[q], &[sq]);
            RowsAt::from(sq)
        } else {
            at(lane)
        };
        // GQA must not race the dequant writes it just queued.
        mrs.begin_op(encoder, &[lane_q.buf, sk, sv], &[out]);
        attend(&[Queries {
            q: lane_q,
            k: &scratch.k,
            v: &scratch.v,
            out: RowsAt::after_f32(out, lane.first * q_width),
            n_q: lane.rows as u32,
            before: lane.held as u32,
        }])?;
        mrs.end_op(&[lane_q.buf, sk, sv], &[out]);
    }
    Ok(())
}
