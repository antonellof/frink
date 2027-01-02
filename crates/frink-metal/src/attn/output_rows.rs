//! The end of a stack on the rows something reads and no other.
//!
//! llama.cpp's graphs gather the output rows (`inp_out_ids`) right after the
//! last layer's attention: its FFN runs on them alone
//! ([`OutputRows::ends_in_the_last_layer`]).
//!
//! llama.cpp's Gemma 4 gathers the ubatch's output rows ahead of the first
//! layer that reads another layer's K/V (`prune_shared`, `gemma4.cpp`):
//! from there on no other row reaches a cache or a logit. It decides the
//! kernels too: one row takes the f32 matvec where the prompt's batch takes
//! the GEMM, which rounds both operands to half (#1192).

use super::*;
use crate::bind::At;
use crate::copy_cols::encode_copy_cols;

/// Which rows of its batch a prefill stack's caller reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputRows {
    All,
    /// The last one: the end of a prompt.
    Last,
    /// None: a chunk with more of the prompt behind it.
    None,
}

impl OutputRows {
    /// How many of `layers` run on the whole batch: all of them, or those
    /// up to the last that writes K/V. Fewer needs one sequence at
    /// consecutive positions, which a prompt is.
    pub(super) fn whole_batch_layers(
        self,
        layers: &[PrefillDenseLayerMetal<'_>],
        lanes: usize,
        positions: &RopePositions<'_>,
    ) -> usize {
        if self == Self::All {
            return layers.len();
        }
        assert!(
            lanes == 1 && matches!(positions, RopePositions::Run(_)),
            "only a prompt leaves rows out"
        );
        let owner = layers.iter().rposition(|l| l.kv.own().is_some());
        owner.map_or(0, |last| last + 1)
    }

    /// Whether the last of the layers, `whole` of which run on the whole
    /// batch, drops every row but the last after its attention. Streams do
    /// not: `gemma3n.cpp` gathers after its last layer.
    pub(super) fn ends_in_the_last_layer(
        self,
        whole: usize,
        layers: usize,
        batch: usize,
        streams: bool,
    ) -> bool {
        self == Self::Last && whole == layers && batch > 1 && !streams
    }
}

/// Row `batch - 1` of the stream, and of the per-layer inputs, to row 0.
pub(super) fn encode_keep_last(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    mrs: &mut MemRanges,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    planes: &[(&ProtocolObject<dyn MTLBuffer>, usize)],
    batch: usize,
) -> Result<(), MetalError> {
    if batch == 1 {
        return Ok(());
    }
    for &(rows, width) in planes {
        let (last, first) = (At::row(rows, batch - 1, width), At::of(rows));
        mrs.begin_op(encoder, &[rows], &[rows]);
        encode_copy_cols(encoder, device, (last, width), (first, width), width, 1)?;
        mrs.end_op(&[rows], &[rows]);
    }
    Ok(())
}
