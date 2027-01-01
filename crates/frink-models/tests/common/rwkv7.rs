//! The RWKV-7 goldens and how far from them an answer may be.
//!
//! `scripts/make_rwkv7_fixture.py` says what each file shows and how libllama
//! alone chose its seed. The spread of a golden is the most that 64 copies of
//! the file, every F32 tensor moved by one last bit, move any of libllama's own
//! logits by, at the prompt's last token and the 32 steps. A limit is twice the
//! spread. Where libllama's own arm64 answer is further than that from the
//! golden, which is its x86 one, the limit is that gap plus the spread. Nothing
//! else widens it. The rule was written down before the x86 goldens were seen,
//! and the limits before frink read a file.

/// A golden, its file, the batches libllama took its prompt in when it was
/// not whole, and the limit.
pub type Case = (&'static str, &'static str, Option<&'static [usize]>, f32);

const BATCHES: Option<&[usize]> = Some(&[100, 1, 40, 89]);

pub const CASES: &[Case] = &[
    ("rwkv7", "rwkv7", None, 2.3e-5),
    ("rwkv7_long", "rwkv7", None, 1.9e-5),
    ("rwkv7_batches", "rwkv7", BATCHES, 2.0e-5),
    ("rwkv7_600", "rwkv7", None, 2.6e-5),
    ("rwkv7_wide", "rwkv7_wide", None, 2.0e-5),
    ("rwkv7_wide_long", "rwkv7_wide", None, 3.4e-5),
    ("rwkv7_wide_batches", "rwkv7_wide", BATCHES, 3.7e-5),
    ("rwkv7_wide_600", "rwkv7_wide", None, 1.8e-5),
    ("arwkv7", "arwkv7", None, 2.0e-5),
    ("arwkv7_long", "arwkv7", None, 2.0e-5),
    ("arwkv7_batches", "arwkv7", BATCHES, 1.6e-5),
    ("arwkv7_600", "arwkv7", None, 1.6e-5),
    ("arwkv7_wide", "arwkv7_wide", None, 1.5e-5),
    ("arwkv7_wide_long", "arwkv7_wide", None, 1.9e-5),
    ("arwkv7_wide_batches", "arwkv7_wide", BATCHES, 1.8e-5),
    ("arwkv7_wide_600", "arwkv7_wide", None, 1.8e-5),
];

/// No copy of either Q8_0 file moves a logit, so theirs is what the oracle
/// calls the same golden (`tools/oracle/goldens.py --tol`).
pub const Q8_LIMIT: f32 = 3e-6;
