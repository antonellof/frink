//! `rwkv6`: `src/models/rwkv6.cpp` at the pin (`447c7e64`). RWKV-7's norms
//! (one of them on the embedding) around RWKV-6's time mix, a channel mix with
//! a receptance of its own, and a stream that may be halved every few layers.
//! Run by [`super::rwkv`].

use super::rwkv::{Ffn, Layer, RwkvHparams, Time};
use super::rwkv6_base::{Ranks, TimeMix};
use super::rwkv7::norm;
use crate::loader::LoadError;
use crate::models::deepseek4::load::Reader;

pub const RWKV6_ARCH: &str = "rwkv6";

/// Layer `il` (`:50-91`).
pub(super) fn load_layer(
    r: &Reader<'_>,
    il: usize,
    hp: &RwkvHparams,
    ranks: &Ranks,
) -> Result<Layer, LoadError> {
    let (d, ff) = (hp.n_embd, hp.n_ff);
    Ok(Layer {
        time_norm: norm(r, "attn_norm", d)?,
        time: Time::Rwkv6(TimeMix::load(r, il, hp, ranks)?),
        ffn_norm: norm(r, "attn_norm_2", d)?,
        ffn: Ffn::ChannelMix {
            lerp: r.vec("channel_mix_lerp_k", &[d])?.into(),
            key: r.mat("channel_mix_key", &[d, ff])?,
            value: r.mat("channel_mix_value", &[ff, d])?,
            receptance: Some((
                r.vec("channel_mix_lerp_r", &[d])?.into(),
                r.mat("channel_mix_receptance", &[d, d])?,
            )),
        },
    })
}
