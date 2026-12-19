use super::*;
use crate::act_quant::{quantize_q8_0_as, Q8_0Form};
use crate::ggml_vectors::{cases, AARCH64};

/// libggml's NEON `ggml_vec_dot_q5_1_q8_1`: an even count of blocks
/// (pairs only) and an odd one (the tail). Every host holds the twin to
/// it, and an aarch64 one the dispatched arm.
#[test]
fn a_q5_1_row_is_libggmls_neon_answer_bit_for_bit() {
    let mut seen = 0;
    for c in cases(AARCH64).iter().filter(|c| c.kind == "q5_1") {
        for a in 0..c.n {
            let act = quantize_q8_0_as(c.act(a), Q8_0Form::Neon);
            for r in 0..c.rows {
                let want = c.out[a * c.rows + r];
                let twin = dot_q5_1_q8_1_scalar(c.row(r), &act);
                assert_eq!(twin.to_bits(), want, "{c}: twin, row {r} act {a}");
                #[cfg(target_arch = "aarch64")]
                let got = dot_q5_1_q8(c.row(r), &act);
                #[cfg(target_arch = "aarch64")]
                assert_eq!(got.to_bits(), want, "{c}: row {r} act {a}");
                seen += 1;
            }
        }
    }
    assert!(seen > 100, "{seen} cells");
}

/// ggml's three Q5_1 bodies are three answers on one of these rows, so
/// none of them can stand in for another unseen.
#[test]
fn the_three_ggml_bodies_are_told_apart() {
    use crate::q8_1_x86_order::{avx2_order, generic_order};
    let mut apart = [false; 3];
    for c in cases(AARCH64).iter().filter(|c| c.kind == "q5_1") {
        let act = quantize_q8_0_as(c.act(0), Q8_0Form::Neon);
        for r in 0..c.rows {
            let neon = dot_q5_1_q8_1_scalar(c.row(r), &act).to_bits();
            let avx2 = avx2_order::<Q5_1>(c.row(r), &act).to_bits();
            let generic = generic_order::<Q5_1>(c.row(r), &act).to_bits();
            apart[0] |= neon != avx2;
            apart[1] |= neon != generic;
            apart[2] |= avx2 != generic;
        }
    }
    assert_eq!(apart, [true; 3]);
}
