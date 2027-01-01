//! The RWKV-6 goldens and how far from them an answer may be.
//!
//! `scripts/make_rwkv6_fixture.py` says what each file shows and how libllama
//! alone chose its seed. A limit is twice the spread, by the rule of
//! [`super::rwkv7`], and was written down before frink read a file.

use super::rwkv7::Case;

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
];

/// The Q8_0 files. A copy of the first turns a rounding of an activation at
/// one of its steps, and none moves the prompt's row; no copy of the second
/// moves a logit, so its limit is what the oracle calls the same golden.
pub const Q8_CASES: [(&str, f32); 2] = [("rwkv6_q8", 2.3e-2), ("rwkv6qwen2_q8", 3e-6)];
