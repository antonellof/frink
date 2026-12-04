//! C's number readers, as llama.cpp's command line and GGUF metadata
//! readers call them: `strtol(s, &end, 10)` and `strtof(s, &end)` in the
//! "C" locale.
//!
//! Both read the longest prefix they can and report how far they got,
//! so `"20 tokens"` is 20 and `"0.950000"` read as an integer is 0.
//! Rust's `parse` reads all or nothing, which is why these exist.

/// C's `isspace` in the "C" locale.
pub(crate) fn is_c_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\x0b' | '\x0c' | '\r')
}

/// `strtol(s, &end, 10)` where the caller checks `end != s`: leading C
/// whitespace, one optional sign, at least one decimal digit. `None`
/// when no digit was read. A value past `i64` saturates at
/// `i64::MIN`/`i64::MAX`, as `strtol` returns `LONG_MIN`/`LONG_MAX`
/// with `ERANGE` on an LP64 host.
pub(crate) fn strtol(s: &str) -> Option<i64> {
    let s = s.trim_start_matches(is_c_space);
    let b = s.as_bytes();
    let negative = b.first() == Some(&b'-');
    let start = usize::from(matches!(b.first(), Some(b'+' | b'-')));
    let digits: &[u8] = {
        let mut end = start;
        while b.get(end).is_some_and(u8::is_ascii_digit) {
            end += 1;
        }
        &b[start..end]
    };
    if digits.is_empty() {
        return None;
    }
    let mut v: i64 = 0;
    for d in digits {
        let d = i64::from(d - b'0');
        v = match v.checked_mul(10).and_then(|v| {
            if negative {
                v.checked_sub(d)
            } else {
                v.checked_add(d)
            }
        }) {
            Some(v) => v,
            None => return Some(if negative { i64::MIN } else { i64::MAX }),
        };
    }
    Some(v)
}

/// What `strtof` makes of a string.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum CFloat {
    /// Nothing read (`end == s`).
    NoConversion,
    /// A hexadecimal float, which `strtof` reads and Rust's parser does
    /// not. Every caller refuses it by name rather than guess.
    Hex,
    /// The value read. `erange` is `strtof`'s `ERANGE`: a magnitude
    /// past `f32` (the value is then infinite) or one that underflows to
    /// a subnormal or zero.
    Value { value: f32, erange: bool },
}

/// `strtof(s, &end)`: leading C whitespace skipped, the longest decimal
/// float prefix read (`inf`, `infinity` and `nan` included, in any
/// case), the rest ignored.
pub(crate) fn strtof(s: &str) -> CFloat {
    let s = s.trim_start_matches(is_c_space);
    let b = s.as_bytes();
    let mut i = usize::from(matches!(b.first(), Some(b'+' | b'-')));
    let lower = s[i..].to_ascii_lowercase();
    if lower.starts_with("0x") {
        return CFloat::Hex;
    }
    for word in ["infinity", "inf", "nan"] {
        if lower.starts_with(word) {
            return match s[..i + word.len()].parse() {
                Ok(value) => CFloat::Value {
                    value,
                    erange: false,
                },
                Err(_) => CFloat::NoConversion,
            };
        }
    }
    let int_start = i;
    while b.get(i).is_some_and(u8::is_ascii_digit) {
        i += 1;
    }
    let mut mantissa_digits = i - int_start;
    if b.get(i) == Some(&b'.') {
        let frac_start = i + 1;
        let mut j = frac_start;
        while b.get(j).is_some_and(u8::is_ascii_digit) {
            j += 1;
        }
        if mantissa_digits > 0 || j > frac_start {
            mantissa_digits += j - frac_start;
            i = j;
        }
    }
    if mantissa_digits == 0 {
        return CFloat::NoConversion;
    }
    let mantissa_end = i;
    if matches!(b.get(i), Some(b'e' | b'E')) {
        let mut j = i + 1;
        if matches!(b.get(j), Some(b'+' | b'-')) {
            j += 1;
        }
        let exp_start = j;
        while b.get(j).is_some_and(u8::is_ascii_digit) {
            j += 1;
        }
        if j > exp_start {
            i = j;
        }
    }
    let Ok(value) = s[..i].parse::<f32>() else {
        return CFloat::NoConversion;
    };
    let nonzero_mantissa = s[int_start..mantissa_end]
        .bytes()
        .any(|c| matches!(c, b'1'..=b'9'));
    let erange =
        value.is_infinite() || (nonzero_mantissa && (value == 0.0 || value.is_subnormal()));
    CFloat::Value { value, erange }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `strtol` reads a prefix, skips C whitespace, and saturates.
    #[test]
    fn strtol_reads_the_prefix_c_reads() {
        assert_eq!(strtol("20"), Some(20));
        assert_eq!(strtol("  -7xyz"), Some(-7));
        assert_eq!(strtol("+3"), Some(3));
        assert_eq!(strtol("0.950000"), Some(0));
        assert_eq!(strtol("-0.500000"), Some(0));
        assert_eq!(strtol("true"), None);
        assert_eq!(strtol("-"), None);
        assert_eq!(strtol(""), None);
        assert_eq!(strtol("99999999999999999999"), Some(i64::MAX));
        assert_eq!(strtol("-99999999999999999999"), Some(i64::MIN));
    }

    /// `strtof` reads a prefix, knows `inf` and `nan`, flags `ERANGE`,
    /// and names a hexadecimal float rather than misreading it.
    #[test]
    fn strtof_reads_the_prefix_c_reads() {
        let v = |s: &str| match strtof(s) {
            CFloat::Value { value, erange } => (value, erange),
            other => panic!("{s:?}: {other:?}"),
        };
        assert_eq!(v("0.950000"), (0.95, false));
        assert_eq!(v(" 1.5x"), (1.5, false));
        assert_eq!(v("5."), (5.0, false));
        assert_eq!(v(".5"), (0.5, false));
        assert_eq!(v("1e"), (1.0, false));
        assert_eq!(v("-INF").0, f32::NEG_INFINITY);
        assert!(v("nan").0.is_nan());
        assert_eq!(v("1e50"), (f32::INFINITY, true));
        assert!(v("1e-50").1, "an underflow is ERANGE");
        assert!(!v("0.0").1, "a written zero is not");
        assert_eq!(strtof("0x10"), CFloat::Hex);
        assert_eq!(strtof("abc"), CFloat::NoConversion);
        assert_eq!(strtof("."), CFloat::NoConversion);
        assert_eq!(strtof("e5"), CFloat::NoConversion);
    }
}
