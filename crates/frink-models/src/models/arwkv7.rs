//! `arwkv7`: `src/models/arwkv7.cpp` at the pin (`447c7e64`). RWKV-7's time
//! mix in the place of a transformer's attention: RMS norms, a SiLU-gated FFN
//! that sees no token before, and a file may have no gate and no group norm
//! in the time mix. Run by [`super::rwkv`].

use super::rwkv::{Ffn, Layer, RwkvHparams, Time};
use super::rwkv7_base::{Ranks, TimeMix};
use crate::loader::LoadError;
use crate::models::deepseek4::load::Reader;
use crate::norm::NormOp;

pub const ARWKV7_ARCH: &str = "arwkv7";

/// A `LLM_NORM_RMS` with its weight.
pub(super) fn norm(r: &Reader<'_>, name: &str, d: usize) -> Result<NormOp, LoadError> {
    Ok(NormOp::Rms(r.vec(name, &[d])?.into()))
}

/// The SiLU-gated FFN of a layer.
pub(super) fn gated_ffn(r: &Reader<'_>, hp: &RwkvHparams) -> Result<Ffn, LoadError> {
    let (d, ff) = (hp.n_embd, hp.n_ff);
    Ok(Ffn::Gated {
        gate: r.mat("ffn_gate", &[d, ff])?,
        up: r.mat("ffn_up", &[d, ff])?,
        down: r.mat("ffn_down", &[ff, d])?,
    })
}

/// Layer `il` (`:60-118`).
pub(super) fn load_layer(
    r: &Reader<'_>,
    il: usize,
    hp: &RwkvHparams,
    ranks: &Ranks,
) -> Result<Layer, LoadError> {
    let d = hp.n_embd;
    Ok(Layer {
        time_norm: norm(r, "attn_norm", d)?,
        time: Time::Rwkv7(TimeMix::load(r, il, hp, ranks, false)?),
        ffn_norm: norm(r, "ffn_norm", d)?,
        ffn: gated_ffn(r, hp)?,
    })
}
