//! libggml's own answers at the pin, as f32 bits, for the inputs [`Lcg`]
//! draws in the order the harness drew them. The harness is
//! `tools/ggml_kv_q8_vectors.c`: `ggml_mul_mat` with
//! `GGML_HINT_SRC0_IS_HADAMARD` for the transforms, the `q8_0` CPU
//! traits' `from_float` and `vec_dot` for the dots, and
//! `ggml_flash_attn_ext` over `q8_0` K and V (no mask) on one thread,
//! then over K and V of different types (`-ctk` and `-ctv` apart, #788),
//! an f32 half cast to f16 first as llama.cpp's graph casts it, and
//! `ggml_vec_dot_f32` itself (#801), and last `ggml_ssm_conv` (#811).
//!
//! The files under `ggml_vectors/` are its stdout, one per ISA the
//! oracle builds libggml for (`tools/oracle/kv_q8_vectors.sh`, run by
//! `scripts/oracle.sh`; ADR 0011: regenerated, never edited):
//!
//! | file | libggml build | frink's forms on the host that reads it |
//! |---|---|---|
//! | `aarch64.txt` | the oracle's build on Apple silicon (NEON) | NEON |
//! | `x86_avx2.txt` | the oracle's x86-64 build (AVX2, FMA, F16C), CI | AVX, fused |
//! | `x86_generic.txt` | SSE4.2 only (a Nehalem), CI | scalar |
//!
//! The softcapped attention case is also the harness's C library: ggml
//! calls `tanhf` per score, and so does frink (`f32::tanh`). Its
//! `tanhf` lines record each capped score and that libm's answer, so a
//! host on another libm (CI's ubuntu-26.04 glibc rounds `tanhf`
//! correctly; the oracle's ubuntu-24.04 glibc 2.39 does not) can tell.

/// The harness's generator: `st = st * 1664525 + 1013904223`, then the
/// top 24 bits as a float in [-2, 2).
pub(crate) struct Lcg(pub(crate) u32);

impl Lcg {
    pub(crate) fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        ((self.0 >> 8) as f32 / 16777216.0 - 0.5) * 4.0
    }
}

pub(crate) const SEED: u32 = 12345;

/// Every ISA's set, by file name.
pub(crate) const SETS: [(&str, &str); 3] = [
    ("aarch64", include_str!("ggml_vectors/aarch64.txt")),
    ("x86_avx2", include_str!("ggml_vectors/x86_avx2.txt")),
    ("x86_generic", include_str!("ggml_vectors/x86_generic.txt")),
];

/// The set whose libggml takes the forms this host's frink takes, or
/// `None` where the oracle builds no such libggml (an x86 host with AVX
/// but not AVX2, FMA and F16C; any other architecture).
pub(crate) fn host_set() -> Option<&'static str> {
    #[cfg(target_arch = "aarch64")]
    {
        Some("aarch64")
    }
    #[cfg(target_arch = "x86_64")]
    {
        if !std::is_x86_feature_detected!("avx") {
            Some("x86_generic")
        } else if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            Some("x86_avx2")
        } else {
            None
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        None
    }
}

/// One set, parsed from the harness's output.
pub(crate) struct Vectors {
    /// `fwht n=64 rows=2`.
    pub(crate) fwht_64: Vec<u32>,
    /// `fwht n=128 rows=1`.
    pub(crate) fwht_128: Vec<u32>,
    /// `dot n=...`: `(n, bits)` for n = 32..=256 by 32.
    pub(crate) dots: Vec<(usize, u32)>,
    /// The seven `case ...` outputs `[D, H, NQ]`, in the harness's order:
    /// three over `q8_0` K and V, then four over K and V of different
    /// types (#788).
    pub(crate) fa: Vec<Vec<u32>>,
    /// `tanhf <s> <tanhf(s)>`: every score the softcapped case capped,
    /// and the harness's libm's `tanhf` of it.
    pub(crate) tanhf: Vec<(u32, u32)>,
    /// `vdot n=...`: `ggml_vec_dot_f32`, `(n, bits)` (#801).
    pub(crate) vdots: Vec<(usize, u32)>,
    /// `ssmconv nc=.. d_inner=.. n_t=..`: `ggml_ssm_conv`'s output
    /// `[d_inner, n_t]` per tap count `nc` (#811).
    pub(crate) ssm_conv: Vec<(usize, Vec<u32>)>,
}

impl Vectors {
    /// Parses the set named `name`; panics, naming it, on a malformed
    /// or empty file (one the oracle has not written yet).
    pub(crate) fn load(name: &str) -> Self {
        let text = SETS
            .iter()
            .find(|(n, _)| *n == name)
            .unwrap_or_else(|| panic!("no vector set {name}"))
            .1;
        let mut sections: Vec<(&str, Vec<u32>)> = Vec::new();
        let mut tanhf = Vec::new();
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix("tanhf ") {
                let (x, y) = rest
                    .split_once(' ')
                    .unwrap_or_else(|| panic!("{name}: bad line {line}"));
                tanhf.push((hex(x), hex(y)));
            } else if line.starts_with("0x") {
                let (_, vals) = sections
                    .last_mut()
                    .unwrap_or_else(|| panic!("{name}: values before a header"));
                vals.extend(
                    line.split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(hex),
                );
            } else if let Some(rest) = line
                .strip_prefix("dot ")
                .or_else(|| line.strip_prefix("vdot "))
            {
                let (n, bits) = rest
                    .split_once(' ')
                    .unwrap_or_else(|| panic!("{name}: bad line {line}"));
                sections.push((line, vec![parse_n(n), hex(bits)]));
            } else {
                sections.push((line, Vec::new()));
            }
        }
        let take = |head: &str| -> Vec<u32> {
            sections
                .iter()
                .find(|(h, _)| *h == head)
                .unwrap_or_else(|| panic!("{name}: no `{head}` (has the oracle written this set?)"))
                .1
                .clone()
        };
        let widths = |prefix: &str| -> Vec<(usize, u32)> {
            sections
                .iter()
                .filter(|(h, _)| h.starts_with(prefix))
                .map(|(_, v)| (v[0] as usize, v[1]))
                .collect()
        };
        let (dots, vdots) = (widths("dot "), widths("vdot "));
        let fa: Vec<Vec<u32>> = sections
            .iter()
            .filter(|(h, _)| h.starts_with("case "))
            .map(|(_, v)| v.clone())
            .collect();
        assert_eq!(dots.len(), 8, "{name}: dots");
        assert_eq!(fa.len(), 7, "{name}: attention cases");
        assert!(!tanhf.is_empty(), "{name}: no softcapped scores");
        assert!(!vdots.is_empty(), "{name}: no f32 dots");
        let ssm_conv: Vec<(usize, Vec<u32>)> = sections
            .iter()
            .filter_map(|(h, v)| {
                let rest = h.strip_prefix("ssmconv nc=")?;
                let nc = rest.split(' ').next()?.parse().ok()?;
                Some((nc, v.clone()))
            })
            .collect();
        assert!(!ssm_conv.is_empty(), "{name}: no ssm_conv cases");
        Vectors {
            fwht_64: take("fwht n=64 rows=2"),
            fwht_128: take("fwht n=128 rows=1"),
            dots,
            fa,
            tanhf,
            vdots,
            ssm_conv,
        }
    }
}

fn hex(s: &str) -> u32 {
    u32::from_str_radix(s.trim_start_matches("0x"), 16).unwrap_or_else(|_| panic!("bad bits {s}"))
}

fn parse_n(s: &str) -> u32 {
    s.strip_prefix("n=")
        .and_then(|n| n.parse().ok())
        .unwrap_or_else(|| panic!("bad dot width {s}"))
}
