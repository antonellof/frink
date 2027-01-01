//! `rwkv6qwen2`: `src/models/rwkv6qwen2.cpp` at the pin (`447c7e64`).
//! RWKV-6's time mix in the place of a transformer's attention, with a gated
//! linear attention for its recurrence and, in some files, fewer heads of keys
//! and values than heads. Norms and FFN are `arwkv7`'s. Run by [`super::rwkv`].

use super::arwkv7::{self, gated_ffn};
use super::rwkv::{Layer, RwkvHparams, Time};
use super::rwkv6_base::{Ranks, TimeMix};
use crate::loader::LoadError;
use crate::models::deepseek4::load::Reader;
use crate::norm::NormOp;

pub const RWKV6QWEN2_ARCH: &str = "rwkv6qwen2";

/// A `LLM_NORM_RMS` with its weight and, where the file has one, a bias:
/// `output_norm`'s is optional (`:32`), and the loader reads no other, so a
/// file with one elsewhere is refused for a tensor nobody took.
pub(super) fn output_norm(r: &Reader<'_>, name: &str, d: usize) -> Result<NormOp, LoadError> {
    let bias = format!("{name}.bias");
    match r.has_named(&bias) {
        true => Ok(NormOp::RmsBias {
            weight: r.vec(name, &[d])?,
            bias: r.named(&bias, &[d])?,
        }),
        false => arwkv7::norm(r, name, d),
    }
}

/// Layer `il` (`:47-83`).
pub(super) fn load_layer(
    r: &Reader<'_>,
    il: usize,
    hp: &RwkvHparams,
    ranks: &Ranks,
) -> Result<Layer, LoadError> {
    Ok(Layer {
        time_norm: arwkv7::norm(r, "attn_norm", hp.n_embd)?,
        time: Time::Rwkv6(TimeMix::load(r, il, hp, ranks)?),
        ffn_norm: arwkv7::norm(r, "ffn_norm", hp.n_embd)?,
        ffn: gated_ffn(r, hp)?,
    })
}
