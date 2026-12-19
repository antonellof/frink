//! Which Q8_0 product a weight gets by its row count, against
//! [`frink_quant::ggml_q8_0_mul_mat`], the plain one.

use super::tests::ForceIntDot;
use super::*;

const COLS: usize = 96;

fn weight(rows: usize) -> WeightMatrix {
    let data = (0..rows)
        .flat_map(|r| {
            let row: Vec<f32> = (0..COLS)
                .map(|c| ((r * COLS + c) as f32 * 0.713).sin() * (1.0 + c as f32 * 0.01))
                .collect();
            frink_quant::quantize_q8_0(&row)
        })
        .collect();
    WeightMatrix::Quantized {
        data: WeightBytes::Owned(data),
        rows,
        cols: COLS,
        kind: QuantKind::Q8_0,
    }
}

/// Six rows are not four's multiple, so ggml on ARM leaves the weight as
/// it is and `ggml_mul_mat` runs the plain product over all of it:
/// `tinyBLAS` from two columns, `vec_dot` for one, and always `vec_dot`
/// under `ggml_mul_mat_id`. frink ran a row group of four and a tail of
/// two, an ulp off on a third of `nemochonk_mxfp4_tiny`'s `ssm_beta`,
/// which a later activation quantizer turned into a whole step (#885).
#[test]
fn a_weight_of_six_rows_runs_the_plain_product() {
    let _g = ForceIntDot::new(true);
    // A Metal build sends a batch to the GPU, whose kernel does not
    // quantize the activations; the plain product is the CPU's.
    let _host = super::HostScope::new();
    let (rows, n) = (6, 5);
    let w = weight(rows);
    let WeightMatrix::Quantized { data, .. } = &w else {
        unreachable!()
    };
    let x: Vec<f32> = (0..n * COLS)
        .map(|i| (i as f32 * 0.377).cos() * 1.7)
        .collect();
    let plain = |columns: usize| -> Vec<f32> {
        x.as_chunks::<COLS>()
            .0
            .iter()
            .flat_map(|x| plain_q8_0::mul_mat_col(data.as_slice(), COLS, x, columns))
            .collect()
    };
    assert_eq!(w.apply_batch(&x, n), plain(n), "a batch");
    assert_eq!(w.apply_batch_routed(&x, n, None), plain(1), "routed");
    let one: Vec<f32> = x
        .as_chunks::<COLS>()
        .0
        .iter()
        .flat_map(|x| w.apply_cpu(x))
        .collect();
    assert_eq!(one, plain(1), "a token at a time");
    if cfg!(target_arch = "aarch64") {
        assert_ne!(plain(n), plain(1), "the two cells round apart here");
    }
}
