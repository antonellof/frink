use super::*;
use crate::act_quant::{quantize_q8_0_as, Q8_0Form};
use crate::ggml_vectors::{cases, AARCH64, AARCH64_I8MM, X86_AVX2, X86_GENERIC};

/// Hand-packed: the nibble order, the run order and the scale's own
/// format, each read off `ggml-common.h` and `ggml-impl.h`.
#[test]
fn a_hand_packed_block_decodes_in_ggmls_order() {
    let mut block = [0u8; NVFP4_BLOCK_BYTES];
    // 1.0, 1.5, NaN's code, the smallest subnormal.
    block[..4].copy_from_slice(&[0x38, 0x3C, 0x7F, 0x01]);
    block[4] = 0x72; // run 0: element 0 = 1.0, element 8 = 6.0
    block[4 + 8 + 7] = 0xF9; // run 1: element 7 = -0.5, element 15 = -6
    block[4 + 16] = 0x77; // run 2: scaled by zero
    block[4 + 24 + 1] = 0x02; // run 3: element 1 = 1.0
    let v = dequant_nvfp4(&block).unwrap();
    for (j, &v) in v.iter().enumerate() {
        let want = match j {
            0 => 1.0,
            8 => 6.0,
            23 => -0.75,
            31 => -9.0,
            49 => 1.0 / 512.0,
            _ => 0.0,
        };
        assert_eq!(v, want, "element {j}");
    }
}

/// Every scale code decodes as `ggml_ue4m3_to_fp32` spells it, and the
/// encoder gives back every code it can write.
#[test]
fn every_scale_code_is_ue4m3() {
    for x in 0..=255u8 {
        let (e, m) = (i32::from(x >> 3) & 15, f32::from(x & 7));
        let value = match (x, e) {
            (0x7F, _) => 0.0,
            (_, 0) => m * 2f32.powi(-9),
            _ => (1.0 + m / 8.0) * 2f32.powi(e - 7),
        };
        assert_eq!(ue4m3_half(x) * 2.0, value, "{x:#x}");
        if x < 15 << 3 {
            assert_eq!(fp32_to_ue4m3(value), x, "{x:#x}");
        }
    }
    assert_eq!(fp32_to_ue4m3(1e9), 0x7E);
    assert_eq!(fp32_to_ue4m3(-1.0), 0);
    // A mantissa that carries: 1.96875 is nearer 2 than 1.875.
    assert_eq!(fp32_to_ue4m3(1.968_75), 0x40);
}

/// Values the format holds exactly come back exactly, so the quantizer
/// and the decoder agree on every element's place.
#[test]
fn a_representable_row_round_trips() {
    let mut s = 7u32;
    let x: Vec<f32> = (0..256)
        .map(|i| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            // The first of a run is its largest, so the scale is known.
            let code = if i % 16 == 0 { 7 } else { s >> 28 };
            f32::from(CODES[code as usize]) * [0.5, 0.0625, 1.25, 0.375][i / 16 % 4]
        })
        .collect();
    let packed = quantize_nvfp4(&x);
    assert_eq!(dequant_nvfp4(&packed).unwrap(), x);
}

#[test]
fn a_cut_row_is_refused() {
    assert!(dequant_nvfp4(&[0; NVFP4_BLOCK_BYTES + 1]).is_err());
}

#[test]
fn the_f32_dot_is_the_dequantized_rows() {
    let w: Vec<f32> = (0..512).map(|i| (i as f32 * 1.7).sin()).collect();
    let x: Vec<f32> = (0..512).map(|i| (i as f32 * 0.37).cos()).collect();
    let row = quantize_nvfp4(&w);
    let back = dequant_nvfp4(&row).unwrap();
    let want: f64 = back.iter().zip(&x).map(|(&a, &b)| f64::from(a * b)).sum();
    let got = f64::from(dot_nvfp4_f32(&row, &x));
    assert!((got - want).abs() < 1e-4, "{got} {want}");
}

type Dot = fn(&[u8], &Q8Activations) -> f32;

/// Each portable order is libggml's answer for its build, bit for bit,
/// on every host. ggml multiplies the finished product by the file's
/// factor, and so does this.
#[test]
fn every_order_is_libggmls_answer_bit_for_bit() {
    for (file, form, dot) in [
        (AARCH64, Q8_0Form::Neon, neon_order as Dot),
        (AARCH64_I8MM, Q8_0Form::Neon, neon_order),
        (X86_AVX2, Q8_0Form::Avx, avx2_order),
        (X86_GENERIC, Q8_0Form::Scalar, generic_order),
    ] {
        let mut seen = 0;
        for c in cases(file).iter().filter(|c| c.kind == "nvfp4") {
            for a in 0..c.n {
                let act = quantize_q8_0_as(c.act(a), form);
                for r in 0..c.rows {
                    let got = (dot(c.row(r), &act) * c.scale).to_bits();
                    assert_eq!(got, c.out[a * c.rows + r], "{c}: row {r} act {a}");
                    seen += 1;
                }
            }
        }
        assert!(seen > 50, "{seen} cells");
    }
}

/// The orders give different answers on these rows, so none can stand in
/// for another unseen, and what this host dispatches to is its own.
#[test]
fn the_orders_are_told_apart_and_dispatch_picks_the_hosts() {
    #[cfg(target_arch = "aarch64")]
    let twin: Dot = neon_order;
    #[cfg(target_arch = "x86_64")]
    let twin: Dot = if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        avx2_order
    } else {
        generic_order
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let twin: Dot = generic_order;
    let mut differ = [0; 3];
    for c in cases(AARCH64).iter().filter(|c| c.kind == "nvfp4") {
        for a in 0..c.n {
            let act = crate::quantize_activations_q8(c.act(a));
            for r in 0..c.rows {
                let [n, x, g] =
                    [neon_order as Dot, avx2_order, generic_order].map(|f| f(c.row(r), &act));
                differ[0] += usize::from(n != x);
                differ[1] += usize::from(n != g);
                differ[2] += usize::from(x != g);
                let got = dot_nvfp4_q8(c.row(r), &act);
                assert_eq!(
                    got.to_bits(),
                    twin(c.row(r), &act).to_bits(),
                    "{c}: {r} {a}"
                );
            }
        }
    }
    assert!(differ.iter().all(|&n| n > 0), "{differ:?}");
}

/// Short activations are a panic, not a read past their end.
#[test]
#[should_panic(expected = "activations of fewer than")]
fn short_activations_are_refused() {
    let act = crate::quantize_activations_q8(&[0.5; 32]);
    dot_nvfp4_q8(&[0; NVFP4_BLOCK_BYTES], &act);
}
