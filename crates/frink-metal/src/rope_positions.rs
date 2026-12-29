//! Where each row of a prefill batch is for RoPE, apart from where it
//! lands in the KV store (docs/plans/multimodal.md, step 6).
//!
//! A text batch's row `b` is at `start + b`, and it lands at row
//! `kv.seq_len + b` of the device store; the two counts agree for a
//! text-only sequence. They part after an image: its `nx * ny` rows
//! advance the position by `max(nx, ny)` (`mtmd_image_tokens_get_n_pos`),
//! and each row carries four position streams `[t, h, w, e]` of its own
//! (`mtmd_image_tokens_get_decoder_pos`, `MTMD_POS_TYPE_MROPE`). So every
//! launch takes the rows' positions from [`RopePositions`] and their
//! store rows from the store's own `seq_len`, and none derives one from
//! the other.

use crate::gpu::MetalError;
use crate::moe_slot_map::upload_u32;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLDevice};

/// The rotary bands of a head: one per rotated pair, over the rotary
/// width (`MetalRope::rot_dim`, the whole head when `None`).
pub(crate) fn rope_bands(rope: crate::rope::MetalRope, head_dim: usize) -> usize {
    rope.rot_dim.unwrap_or(head_dim).min(head_dim) / 2
}

/// The RoPE positions of a batch's rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopePositions<'a> {
    /// Row `b` at `start + b`, on every rotary band: a batch of tokens.
    Run(usize),
    /// Row `b` at `rows[b]`, on every rotary band: tokens of several
    /// sequences (`crate::attn::StackLane`).
    Rows(&'a [usize]),
    /// Row `b` at its own four M-RoPE streams `pos[b]`, rotary band `i`
    /// turned by stream `band_stream[i]` (`ggml_rope_multi`; the table
    /// is `frink_models::mrope`'s `band_stream`, one entry per band of
    /// the rotary width): a batch of embedding rows.
    Streams {
        pos: &'a [[usize; 4]],
        band_stream: &'a [u8],
    },
}

impl RopePositions<'_> {
    /// The rows' positions as device buffers, for `n_tokens` rows and
    /// `n_bands` rotary bands. `Run` uploads nothing.
    ///
    /// Panics on a `Streams` whose lengths are not the batch's and the
    /// rotary width's, or a stream index past the fourth: a launch that
    /// read past either table would rotate by whatever followed it.
    pub(crate) fn upload(
        &self,
        device: &Retained<ProtocolObject<dyn MTLDevice>>,
        n_tokens: usize,
        n_bands: usize,
    ) -> Result<ResidentPositions, MetalError> {
        Ok(match *self {
            Self::Run(start) => ResidentPositions::Run(u32_pos(start)?),
            Self::Rows(rows) => {
                let pos: Vec<[usize; 4]> = rows.iter().map(|&p| [p; 4]).collect();
                upload_streams(device, n_tokens, &pos, n_bands, &vec![0; n_bands])?
            }
            Self::Streams { pos, band_stream } => {
                upload_streams(device, n_tokens, pos, n_bands, band_stream)?
            }
        })
    }
}

fn upload_streams(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    n_tokens: usize,
    pos: &[[usize; 4]],
    n_bands: usize,
    band_stream: &[u8],
) -> Result<ResidentPositions, MetalError> {
    assert_eq!(pos.len(), n_tokens, "one position row per batch row");
    assert_eq!(band_stream.len(), n_bands, "one stream per rotary band");
    assert!(band_stream.iter().all(|&s| s < 4), "four position streams");
    let flat: Vec<u32> = pos
        .iter()
        .flatten()
        .map(|&p| u32_pos(p))
        .collect::<Result<_, _>>()?;
    let bands: Vec<u32> = band_stream.iter().map(|&s| u32::from(s)).collect();
    Ok(ResidentPositions::Streams {
        pos: upload_u32(device, &flat)?,
        band_stream: upload_u32(device, &bands)?,
    })
}

/// A position as the kernels' `uint`: a sequence past `u32::MAX` is not
/// one any KV store here holds, and a wrapped position is a wrong angle.
fn u32_pos(p: usize) -> Result<u32, MetalError> {
    u32::try_from(p).map_err(|_| MetalError::CommandFailed)
}

/// [`RopePositions`] uploaded for one launch.
pub(crate) enum ResidentPositions {
    Run(u32),
    Streams {
        pos: Retained<ProtocolObject<dyn MTLBuffer>>,
        band_stream: Retained<ProtocolObject<dyn MTLBuffer>>,
    },
}

impl ResidentPositions {
    pub(crate) fn encoded(&self) -> EncodedPositions<'_> {
        match self {
            Self::Run(start) => EncodedPositions::Run(*start),
            Self::Streams { pos, band_stream } => EncodedPositions::Streams { pos, band_stream },
        }
    }
}

/// What the RoPE encoder binds: a start position, or the per-row
/// streams (`uint4` per row) and the per-band stream table (`uint` per
/// band).
#[derive(Clone, Copy)]
pub(crate) enum EncodedPositions<'a> {
    Run(u32),
    Streams {
        pos: &'a ProtocolObject<dyn MTLBuffer>,
        band_stream: &'a ProtocolObject<dyn MTLBuffer>,
    },
}

/// Host-upload RoPE of `n_tokens` rows at `positions` (parity testing,
/// `frink_models`' `metal_rope_tests`, against the host's
/// `apply_mrope`). Layout `[n_tokens, n_heads, head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn launch_rope_heads_at_host(
    vecs: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    n_tokens: usize,
    layout: crate::rope::MetalRope,
    theta: f32,
    positions: RopePositions<'_>,
    freq_factors: Option<&[f32]>,
) -> Result<(), MetalError> {
    use crate::attn::upload_f32;
    use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue};
    assert_eq!(vecs.len(), n_tokens * n_heads * head_dim);
    crate::rope::assert_freq_factors_len(freq_factors, layout, head_dim);
    if n_tokens == 0 {
        return Ok(());
    }
    let shared = crate::gpu::shared_metal()?;
    let device = &shared.device;
    let buf = upload_f32(device, vecs)?;
    let ff_buf = freq_factors.map(|ff| upload_f32(device, ff)).transpose()?;
    let resident = positions.upload(device, n_tokens, rope_bands(layout, head_dim))?;
    let cmd_buf = shared
        .queue
        .commandBuffer()
        .ok_or(MetalError::CommandFailed)?;
    let encoder = cmd_buf
        .computeCommandEncoder()
        .ok_or(MetalError::CommandFailed)?;
    crate::rope::encode_rope_batch(
        &encoder,
        device,
        layout,
        &buf,
        n_heads as u32,
        head_dim as u32,
        theta,
        resident.encoded(),
        n_tokens as u32,
        ff_buf.as_deref(),
    )?;
    encoder.endEncoding();
    cmd_buf.commit();
    crate::dispatch::wait_counted(&cmd_buf);
    let out = crate::host_copy::read::<f32>(&buf, vecs.len());
    vecs.copy_from_slice(&out);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rope::{launch_rope_heads_batch_host, MetalRope, MetalRopeLayout};

    fn rows(n: usize) -> Vec<f32> {
        (0..n).map(|i| (i as f32 * 0.29).cos()).collect()
    }

    /// Every stream at `start + b` is the text kernel's run from
    /// `start`, bit for bit, whatever the band table says: the two
    /// position forms are one rotation where they agree, so a token and
    /// an image row at the same place cannot drift apart.
    #[test]
    #[ignore = "needs a real Metal GPU"]
    fn streams_that_agree_are_the_text_run_bit_for_bit() {
        let (n_heads, head_dim, n_tokens, start) = (2, 12, 3, 9);
        let bands: [u8; 6] = [0, 1, 2, 3, 1, 0];
        let pos: Vec<[usize; 4]> = (0..n_tokens).map(|b| [start + b; 4]).collect();
        for layout in [MetalRopeLayout::Norm, MetalRopeLayout::Neox] {
            let rope = MetalRope::new(layout);
            let ff: Vec<f32> = (0..6).map(|i| 1.0 + i as f32 * 0.3).collect();
            let mut run = rows(n_tokens * n_heads * head_dim);
            let mut streams = run.clone();
            launch_rope_heads_batch_host(
                &mut run,
                n_heads,
                head_dim,
                n_tokens,
                rope,
                1e4,
                start,
                Some(&ff),
            )
            .unwrap();
            launch_rope_heads_at_host(
                &mut streams,
                n_heads,
                head_dim,
                n_tokens,
                rope,
                1e4,
                RopePositions::Streams {
                    pos: &pos,
                    band_stream: &bands,
                },
                Some(&ff),
            )
            .unwrap();
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&run), bits(&streams), "{layout:?}");
        }
    }

    /// Band `i` turns by its own stream's position: with the streams
    /// apart, each band equals the text kernel's rotation of that band
    /// at that stream's position, and a band on a stream at 0 is left as
    /// it was.
    #[test]
    #[ignore = "needs a real Metal GPU"]
    fn each_band_turns_by_its_own_streams_position() {
        let (n_heads, head_dim) = (1, 8);
        let pos = [[5usize, 9, 12, 0]];
        let bands: [u8; 4] = [0, 1, 2, 3];
        let rope = MetalRope::new(MetalRopeLayout::Neox);
        let src = rows(head_dim);
        let mut got = src.clone();
        launch_rope_heads_at_host(
            &mut got,
            n_heads,
            head_dim,
            1,
            rope,
            100.0,
            RopePositions::Streams {
                pos: &pos,
                band_stream: &bands,
            },
            None,
        )
        .unwrap();
        for (band, &stream) in bands.iter().enumerate() {
            let mut want = src.clone();
            launch_rope_heads_batch_host(
                &mut want,
                n_heads,
                head_dim,
                1,
                rope,
                100.0,
                pos[0][usize::from(stream)],
                None,
            )
            .unwrap();
            for i in [band, band + head_dim / 2] {
                assert_eq!(got[i].to_bits(), want[i].to_bits(), "band {band}, lane {i}");
            }
        }
        assert_eq!(got[3], src[3]);
        assert_eq!(got[7], src[7]);
    }
}
