//! `rwkv7`: `src/models/rwkv7.cpp` at the pin (`447c7e64`). LayerNorms with a
//! bias, one of them on the embedding, and a channel mix that sees the token
//! before, as the time mix does. Run by [`super::rwkv`].

use super::rwkv::{Ffn, Layer, RwkvHparams, Time};
use super::rwkv7_base::{Ranks, TimeMix};
use crate::loader::LoadError;
use crate::models::deepseek4::load::Reader;
use crate::norm::NormOp;

pub const RWKV7_ARCH: &str = "rwkv7";

/// A `LLM_NORM` with its weight and its bias, both required.
pub(super) fn norm(r: &Reader<'_>, name: &str, d: usize) -> Result<NormOp, LoadError> {
    Ok(NormOp::LayerNormBias {
        weight: r.vec(name, &[d])?,
        bias: r.named(&format!("{name}.bias"), &[d])?,
    })
}

/// Layer `il` (`:66-125`).
pub(super) fn load_layer(
    r: &Reader<'_>,
    il: usize,
    hp: &RwkvHparams,
    ranks: &Ranks,
) -> Result<Layer, LoadError> {
    let (d, ff) = (hp.n_embd, hp.n_ff);
    Ok(Layer {
        time_norm: norm(r, "attn_norm", d)?,
        time: Time::Rwkv7(TimeMix::load(r, il, hp, ranks, true)?),
        ffn_norm: norm(r, "attn_norm_2", d)?,
        ffn: Ffn::ChannelMix {
            lerp: r.vec("channel_mix_lerp_k", &[d])?.into(),
            key: r.mat("channel_mix_key", &[d, ff])?,
            value: r.mat("channel_mix_value", &[ff, d])?,
            receptance: None,
        },
    })
}
