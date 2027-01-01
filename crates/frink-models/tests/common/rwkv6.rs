//! The RWKV-6 goldens and how far from them an answer may be.
//!
//! `scripts/make_rwkv6_fixture.py` says what each file shows and how libllama
//! alone chose its seed. A limit is twice the spread, by the rule of
//! [`super::rwkv7`], and was written down before frink read a file.

use super::rwkv7::{hold, quantized, Case};
use super::worst_vs;

const BATCHES: Option<&[usize]> = Some(&[100, 1, 40, 89]);

pub const CASES: &[Case] = &[
    ("rwkv6", "rwkv6", None, 3.6e-5),
    ("rwkv6_long", "rwkv6", None, 4.4e-5),
    ("rwkv6_batches", "rwkv6", BATCHES, 3.9e-5),
    ("rwkv6_600", "rwkv6", None, 2.8e-5),
    ("rwkv6_old", "rwkv6_old", None, 1.7e-5),
    ("rwkv6_old_long", "rwkv6_old", None, 1.7e-5),
    ("rwkv6_old_batches", "rwkv6_old", BATCHES, 1.7e-5),
    ("rwkv6_old_600", "rwkv6_old", None, 1.6e-5),
    ("rwkv6qwen2", "rwkv6qwen2", None, 1.2e-5),
    ("rwkv6qwen2_long", "rwkv6qwen2", None, 1.1e-5),
    ("rwkv6qwen2_batches", "rwkv6qwen2", BATCHES, 1.3e-5),
    ("rwkv6qwen2_600", "rwkv6qwen2", None, 1.2e-5),
    ("rwkv6qwen2_wide", "rwkv6qwen2_wide", None, 1.1e-5),
    ("rwkv6qwen2_wide_long", "rwkv6qwen2_wide", None, 1.0e-5),
    (
        "rwkv6qwen2_wide_batches",
        "rwkv6qwen2_wide",
        BATCHES,
        9.5e-6,
    ),
    ("rwkv6qwen2_wide_600", "rwkv6qwen2_wide", None, 1.0e-5),
    ("rwkv6qwen2_norm_bias", "rwkv6qwen2_norm_bias", None, 1.3e-5),
];

/// A Q8_0 file's limits: the prompt's row, the median of the 32 rows and the
/// worst one.
pub struct Q8Case {
    pub name: &'static str,
    pub prompt_row: f32,
    pub median_row: f32,
    pub worst_row: f32,
}

/// No copy of either file moves the prompt's row, and no copy more than one row
/// of the 32, so those limits are what the oracle calls the same golden.
///
/// The worst row of `rwkv6_q8` is loose, and only it: at the 13th row after the
/// prompt's, 19 of the 64 copies turn one rounding of a Q8_0 activation, which
/// moves libllama's own logits there by up to 1.15e-2 and no other row by
/// anything. The two other limits are the ones that hold that file.
pub const Q8_CASES: [Q8Case; 2] = [
    Q8Case {
        name: "rwkv6_q8",
        prompt_row: 3e-6,
        median_row: 3e-6,
        worst_row: 2.3e-2,
    },
    Q8Case {
        name: "rwkv6qwen2_q8",
        prompt_row: 3e-6,
        median_row: 3e-6,
        worst_row: 3e-6,
    },
];

/// The Q8_0 file `name` within its three limits.
pub fn a_quantized_decode_is_llama_cpps(name: &str) {
    let case = Q8_CASES.iter().find(|c| c.name == name).expect("a case");
    quantized(name, |g, rows, route| {
        let each = rows.iter().zip(&g.logits);
        let mut each: Vec<f32> = each.map(|(a, b)| worst_vs(a, b)).collect();
        let prompt = each[0];
        each.sort_by(f32::total_cmp);
        // The upper of the two in the middle; a NaN sorts last, and `hold`
        // refuses it.
        let median = each[each.len() / 2];
        eprintln!("{name} {route}: prompt {prompt:e}, median {median:e}");
        assert!(prompt <= case.prompt_row, "{name} {route}: {prompt:e}");
        assert!(median <= case.median_row, "{name} {route}: {median:e}");
        hold(name, g, rows, case.worst_row, route);
    });
}
