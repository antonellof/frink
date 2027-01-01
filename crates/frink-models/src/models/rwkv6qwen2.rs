//! `rwkv6qwen2`: `src/models/rwkv6qwen2.cpp` at the pin (`447c7e64`).
//! RWKV-6's time mix in the place of a transformer's attention, with a gated
//! linear attention for its recurrence and, in some files, fewer heads of keys
//! and values than heads. Norms and FFN are `arwkv7`'s. Run by [`super::rwkv`].

use super::arwkv7::{gated_ffn, norm};
use super::rwkv::{Layer, RwkvHparams, Time};
use super::rwkv6_base::{Ranks, TimeMix};
use crate::loader::LoadError;
use crate::models::deepseek4::load::Reader;

pub const RWKV6QWEN2_ARCH: &str = "rwkv6qwen2";

/// Layer `il` (`:47-83`).
pub(super) fn load_layer(
    r: &Reader<'_>,
    il: usize,
    hp: &RwkvHparams,
    ranks: &Ranks,
) -> Result<Layer, LoadError> {
    Ok(Layer {
        time_norm: norm(r, "attn_norm", hp.n_embd)?,
        time: Time::Rwkv6(TimeMix::load(r, il, hp, ranks)?),
        ffn_norm: norm(r, "ffn_norm", hp.n_embd)?,
        ffn: gated_ffn(r, hp)?,
    })
}
