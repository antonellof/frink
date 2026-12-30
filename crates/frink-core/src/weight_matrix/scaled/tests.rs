use super::*;
use crate::weight_matrix::hadamard::{FoldSite, HadamardFold};
use crate::weight_matrix::lora::{LoraDelta, LoraScale, LoraStack};
use crate::weight_matrix::tests::ForceIntDot;
use crate::weight_matrix::{HostScope, QuantKind, WeightBytes};

const ROWS: usize = 8;
const COLS: usize = 256;
const SCALE: f32 = 0.37;

fn wave(n: usize, step: f32) -> Vec<f32> {
    (0..n).map(|i| (i as f32 * step).sin() * 1.7).collect()
}

/// One matrix of every storage a scale can sit on: `NVFP4`, a kind with
/// an interleaved tier, one with shared batch activations, and floats.
fn matrices() -> Vec<(&'static str, WeightMatrix)> {
    let w = wave(ROWS * COLS, 0.61);
    let quantized = |kind, bytes: Vec<u8>| WeightMatrix::Quantized {
        data: WeightBytes::Owned(bytes),
        rows: ROWS,
        cols: COLS,
        kind,
    };
    let mut q4k = Vec::new();
    w.as_chunks::<COLS>()
        .0
        .iter()
        .for_each(|r| frink_quant::encode_row_q4_k(r, None, &mut q4k).expect("whole blocks"));
    vec![
        (
            "NVFP4",
            quantized(QuantKind::Nvfp4, frink_quant::nvfp4::quantize_nvfp4(&w)),
        ),
        (
            "Q8_0",
            quantized(QuantKind::Q8_0, frink_quant::quantize_q8_0(&w)),
        ),
        ("Q4_K", quantized(QuantKind::Q4K, q4k)),
        (
            "F32",
            WeightMatrix::F32(Tensor::new(w.clone(), vec![ROWS, COLS])),
        ),
        ("BF16", WeightMatrix::Bf16(Tensor::new(w, vec![ROWS, COLS]))),
    ]
}

fn times(v: &[f32]) -> Vec<u32> {
    v.iter().map(|v| (v * SCALE).to_bits()).collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|v| v.to_bits()).collect()
}

/// Every host product of a scaled matrix is its base's times the scale,
/// bit for bit: the multiply comes after the row dot has closed.
#[test]
fn every_product_is_the_bases_times_the_scale() {
    let _host = HostScope::new();
    let (x, xs) = (wave(COLS, 0.37), wave(6 * COLS, 0.37));
    for int_dot in [false, true] {
        let _int = ForceIntDot::new(int_dot);
        for ((name, base), (_, plain)) in matrices().into_iter().zip(matrices()) {
            let m = plain.scaled(SCALE);
            let same = |how: &str, got: Vec<f32>, want: Vec<f32>| {
                assert_eq!(bits(&got), times(&want), "{name} {how}, int8 {int_dot}");
            };
            same("apply", m.apply(&x), base.apply(&x));
            same("apply_cpu", m.apply_cpu(&x), base.apply_cpu(&x));
            same("batch", m.apply_batch(&xs, 6), base.apply_batch(&xs, 6));
            let acts = m.quantize_batch_acts(&xs, 6);
            assert_eq!(acts.is_some(), base.quantize_batch_acts(&xs, 6).is_some());
            same(
                "shared activations",
                m.apply_batch_with_acts(&xs, 6, acts.as_ref()),
                base.apply_batch(&xs, 6),
            );
            same(
                "routed",
                m.apply_batch_routed(&xs, 6, None),
                base.apply_batch_routed(&xs, 6, None),
            );
            same(
                "unpacked",
                m.apply_unpacked(&x, 6),
                base.apply_unpacked(&x, 6),
            );
            let act = frink_quant::quantize_activations_q8(&x);
            let (got, want) = (m.apply_cpu_q8(&act), base.apply_cpu_q8(&act));
            assert_eq!(got.map(|v| bits(&v)), want.map(|v| times(&v)), "{name}");
            let (a, b) = WeightMatrix::apply_pair(&m, &base, &x);
            same("the scaled one of a pair", a, base.apply(&x));
            assert_eq!(bits(&b), bits(&base.apply(&x)), "{name}: its neighbour");
            same("a row", m.dequant_row(3), base.dequant_row(3));
            // The shape and the kind are the base's; the raw bytes'
            // readers are told there is more to do.
            assert_eq!((m.rows(), m.cols()), (ROWS, COLS));
            assert_eq!(m.quant_kind(), base.quant_kind());
            assert!(m.f32_rows().is_none());
            assert!(m.dot_row_cpu_q8(0, &act).is_none());
            assert!(m.bytes_eq(&m) == base.bytes_eq(&base) && !m.bytes_eq(&base));
        }
    }
}

/// `build_lora_mm`: the fold reads the input, then the product, then the
/// scale, and the adapter's delta is added to that unscaled.
#[test]
fn a_fold_goes_before_the_scale_and_an_adapter_after() {
    let _host = HostScope::new();
    let x = wave(COLS, 0.37);
    let fold = std::sync::Arc::new(HadamardFold {
        block: 64,
        signs: None,
        perm: None,
        site: FoldSite::Input,
    });
    let delta = || {
        let (a, b) = (wave(2 * COLS, 0.23), wave(ROWS * 2, 0.91));
        LoraDelta::new(a, b, 2, ROWS, COLS, 4.0, LoraScale::new(0.8)).unwrap()
    };
    let ((_, base), (_, plain)) = (matrices().remove(0), matrices().remove(0));
    let mut m = plain.scaled(SCALE);
    m.fold_hadamard(fold.clone());
    m.attach_lora(delta());
    let mut want: Vec<f32> = base.apply(&fold.transform_input(&x));
    want.iter_mut().for_each(|v| *v *= SCALE);
    LoraStack::new(delta()).add_to(&x, &mut want);
    assert_eq!(bits(&m.apply(&x)), bits(&want));
}

/// Rows cut from a scaled float matrix keep the storage and the scale.
#[test]
fn cut_rows_keep_the_scale() {
    let _host = HostScope::new();
    let x = wave(COLS, 0.37);
    for (name, m) in matrices() {
        let whole = m.scaled(SCALE);
        match whole.plain_float_rows(2, 3) {
            Some(part) => assert_eq!(part.apply(&x), whole.apply(&x)[2..5], "{name}"),
            None => assert!(whole.quant_kind().is_some(), "{name}"),
        }
    }
}

#[test]
#[should_panic(expected = "attached first, and once")]
fn a_second_scale_is_refused() {
    let _ = matrices().remove(0).1.scaled(2.0).scaled(2.0);
}
