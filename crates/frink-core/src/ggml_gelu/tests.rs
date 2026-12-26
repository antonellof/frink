//! The table held to libggml's answer on every f16 input, for the ggml
//! build that matches the host.

use super::*;

/// `tools/ggml_gelu_vectors.c`'s output, by libggml build
/// (`tools/oracle/gelu_vectors.sh`; ADR 0011: regenerated, never edited).
#[cfg(target_arch = "aarch64")]
fn host_file() -> Option<&'static str> {
    Some(include_str!("aarch64.txt"))
}

#[cfg(target_arch = "x86_64")]
fn host_file() -> Option<&'static str> {
    let avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    if avx2 {
        Some(include_str!("x86_avx2.txt"))
    } else if std::is_x86_feature_detected!("avx") {
        None // no libggml build of the oracle's is this one
    } else {
        Some(include_str!("x86_generic.txt"))
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
fn host_file() -> Option<&'static str> {
    None
}

/// The harness's hash: FNV-1a over the f32 bits, any NaN as one.
fn hash(values: impl Iterator<Item = f32>) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for v in values {
        let bits = if v.is_nan() { 0x7fc0_0000 } else { v.to_bits() };
        for b in bits.to_le_bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

fn every_f16() -> Vec<f32> {
    (0..=u16::MAX).map(|b| f16::from_bits(b).to_f32()).collect()
}

/// The harness's draws.
fn drawn() -> Vec<f32> {
    let mut st = 969u32;
    (0..65536)
        .map(|_| {
            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((st >> 8) as f32 / 16_777_216.0 - 0.5) * 24.0
        })
        .collect()
}

/// One line per 256 answers, as the harness prints them.
fn lines(table: &GeluTable) -> Vec<String> {
    let mut out = vec![];
    for (name, inputs) in [("table", every_f16()), ("drawn", drawn())] {
        for (b, block) in inputs.chunks(256).enumerate() {
            let h = hash(block.iter().map(|&x| table.at(x)));
            out.push(format!("{name} {b} {h:016x}"));
        }
    }
    out
}

/// Every f16 input, and draws that are none, give libggml's bits.
///
/// The table is filled with the C library's `tanhf`, whose last bit
/// differs between libms and is enough to move an entry. So on a libm
/// other than the file's the hashes cannot be compared; the oracle job
/// runs this on the host that wrote the x86 files.
///
/// Sabotage: fill with `!fused`, or round the input by truncation.
#[test]
fn every_f16_input_is_libggmls_answer_on_this_host() {
    let Some(file) = host_file() else {
        return;
    };
    let mut want = file.lines();
    let tanhf = format!("tanhf {:016x}", hash(every_f16().iter().map(|x| x.tanh())));
    let recorded = want.next().expect("an oracle run has written the file");
    if recorded != tanhf {
        eprintln!("this host's tanhf is not the file's ({tanhf}, {recorded}); not compared");
        return;
    }
    let want: Vec<&str> = want.collect();
    let got = lines(GeluTable::host());
    assert_eq!(got.len(), want.len());
    let off: Vec<_> = got.iter().zip(&want).filter(|(g, w)| g != w).collect();
    assert!(off.is_empty(), "{} blocks differ: {off:?}", off.len());
}

/// On any libm, an answer is within one f16 step of the tanh GELU of the
/// f16 the input rounds to.
#[test]
fn every_answer_is_the_tanh_gelu_at_f16_resolution() {
    let table = GeluTable::host();
    for x in drawn() {
        if x.abs() >= 10.0 {
            assert_eq!(table.at(x), x.max(0.0));
            continue;
        }
        let h = f64::from(f16::from_f32(x).to_f32());
        let inner = 0.797_884_583_473_205_6 * h * (1.0 + 0.044715 * h * h);
        let want = (0.5 * h * (1.0 + inner.tanh())) as f32;
        let got = f16::from_f32(table.at(x)).to_bits();
        let off = got.abs_diff(f16::from_f32(want).to_bits());
        // Deep in the negative tail `1 + tanh` cancels in f32.
        assert!(
            off <= 1 || (x < -2.0 && (table.at(x) - want).abs() < 1e-6),
            "{x}"
        );
    }
}

/// A build that fuses and one that does not fill different tables, so the
/// files can tell the two apart.
#[test]
fn the_contraction_changes_the_table() {
    let (fused, plain) = (GeluTable::filled(true), GeluTable::filled(false));
    let differ = fused.0.iter().zip(&plain.0);
    let differ = differ.filter(|(a, b)| a.to_bits() != b.to_bits() && !a.is_nan());
    let differ = differ.count();
    eprintln!("{differ} of 65536 entries differ");
    assert!(differ > 0);
}

/// A row at every length around a block, with both cut-offs and the values
/// that are not finite in it, is [`GeluTable::at`] value by value, and a
/// gated row is that times `up`.
///
/// Sabotage: drop a cut-off in `map`, or give `geglu` the formula.
#[test]
fn a_row_is_its_values_one_at_a_time() {
    let table = GeluTable::host();
    let edges = [-10.0, 10.0, -9.999, 9.999, -1e30, 1e30, -0.0, 0.0];
    let mut all = edges.to_vec();
    all.extend([f32::INFINITY, f32::NEG_INFINITY, f32::NAN]);
    all.extend(&drawn()[..300]);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for n in [0, 1, 63, 64, 65, 128, all.len()] {
        let x = &all[..n];
        let want: Vec<f32> = x.iter().map(|&x| table.at(x)).collect();
        let mut row = x.to_vec();
        vec_gelu(&mut row);
        assert_eq!(bits(&row), bits(&want), "{n} values");

        let up: Vec<f32> = (0..n).map(|i| (i as f32 * 0.41).cos() * 2.5).collect();
        let want: Vec<f32> = want.iter().zip(&up).map(|(g, u)| g * u).collect();
        let got = crate::matmul::geglu(x, &up);
        assert_eq!(bits(&got), bits(&want), "{n} gated values");
    }
}
