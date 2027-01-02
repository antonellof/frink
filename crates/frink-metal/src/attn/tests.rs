use super::*;
use crate::rope::tests::cpu_rope_norm;

mod decode;
mod decode_stack;
mod extras;
mod fa_batch;
mod kv;
mod prefill;
mod prefill_stack;
mod query_rounding;

use decode::*;
use decode_stack::*;

use prefill::*;

/// Unset is on: `frink parity` never set the switch and attended on the
/// host (#1163). Sabotage: drop `None` from `attn_setting`.
#[test]
fn metal_attention_is_on_unless_it_is_turned_off() {
    for on in [None, Some("1"), Some("true"), Some("on"), Some("attn")] {
        assert!(attn_setting(on), "{on:?}");
    }
    for off in ["0", "false", "off", ""] {
        assert!(!attn_setting(Some(off)), "{off:?}");
    }
}
