//! Plain float matrices in the shared batch product (`plain_metal`,
//! #1181): the GEMM's rounding where ggml-metal has it, and the host's
//! f32 product everywhere else.

use super::{HostScope, WeightMatrix};
use crate::tensor::Tensor;

const ROWS: usize = 24;

/// Values a half cannot hold, so rounding to one shows.
fn matrix_and_batch(cols: usize, batch: usize) -> (Tensor, Vec<f32>) {
    let w = (0..ROWS * cols)
        .map(|i| (i as f32 * 0.37 + 0.1).sin() * 0.8)
        .collect();
    let x = (0..batch * cols)
        .map(|i| (i as f32 * 0.23 + 0.2).cos() * 1.3)
        .collect();
    (Tensor::new(w, vec![ROWS, cols]), x)
}

fn f32_on_host(t: &Tensor, x: &[f32], batch: usize) -> Vec<f32> {
    let xt = Tensor::new(x.to_vec(), vec![batch, t.cols()]);
    crate::matmul::matmul_f32(&xt, t).data
}

/// A BF16 product as ggml's CPU computes it, every activation rounded
/// to bf16.
fn bf16_on_ggmls_cpu(t: &Tensor, x: &[f32], batch: usize) -> Vec<f32> {
    let sgemm = crate::ggml_bf16::takes_sgemm(t.rows(), batch);
    WeightMatrix::bf16_product(t, x, batch, sgemm)
}

/// A host pin holds a plain matrix on the host at a batch the GEMM would
/// take, bit for bit, and a BF16 one keeps the rounding of ggml's CPU.
#[test]
fn a_host_scope_keeps_a_plain_batch_on_the_host() {
    let _host = HostScope::new();
    for batch in [1, 2, 12] {
        let (t, x) = matrix_and_batch(32, batch);
        let want = f32_on_host(&t, &x, batch);
        let rounded = bf16_on_ggmls_cpu(&t, &x, batch);
        assert_ne!(rounded, want, "the rounding moves nothing here");
        assert_eq!(WeightMatrix::F32(t.clone()).apply_batch(&x, batch), want);
        assert_eq!(WeightMatrix::Bf16(t).apply_batch(&x, batch), rounded);
    }
}

#[cfg(feature = "metal")]
mod on_metal {
    use super::*;
    use crate::weight_matrix::metal_dense_enabled;

    /// In place of ggml-metal's f32 kernels.
    fn f32_for_metal(t: &Tensor, x: &[f32], batch: usize) -> Vec<f32> {
        let xt = Tensor::new(x.to_vec(), vec![batch, t.cols()]);
        crate::matmul::matmul_f32_for_metal(&xt, t).data
    }

    fn worst(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).fold(0.0, |m, (a, b)| m.max((a - b).abs()))
    }

    /// Above 8 rows and from 32 columns the answer is the GEMM's, whose
    /// arithmetic `frink_metal`'s own tests hold to its reference, and it
    /// is not the f32 one. Widths of whole and of broken steps.
    #[test]
    #[ignore = "needs Metal"]
    fn a_long_plain_batch_takes_the_gemm() {
        assert!(metal_dense_enabled());
        for (cols, batch) in [(32, 9), (32, 12), (48, 17), (64, 17), (33, 40)] {
            let (t, x) = matrix_and_batch(cols, batch);
            let exact = f32_for_metal(&t, &x, batch);
            for bf16 in [false, true] {
                let gemm =
                    frink_metal::gpu::launch_plain_gemm(&t.data, ROWS, cols, bf16, &x, batch);
                let m = if bf16 {
                    WeightMatrix::Bf16(t.clone())
                } else {
                    WeightMatrix::F32(t.clone())
                };
                let got = m.apply_batch(&x, batch);
                match gemm.unwrap() {
                    Some(want) => {
                        assert_eq!(got, want, "{cols} by {batch}, bf16 {bf16}");
                        let far = worst(&got, &exact);
                        assert!(far > 1e-4, "{cols} by {batch}: {far:e} from f32");
                    }
                    // A GPU without bfloat has no tile for a BF16 matrix.
                    None => {
                        assert!(bf16 && !frink_metal::has_bfloat());
                        assert_eq!(got, exact);
                    }
                }
            }
        }
    }

    /// Where ggml-metal's rule names an f32 kernel the host multiplies,
    /// and rounds nothing, a BF16 matrix included.
    #[test]
    #[ignore = "needs Metal"]
    fn a_short_or_narrow_plain_batch_is_the_f32_product() {
        assert!(metal_dense_enabled());
        for (cols, batch) in [(32, 1), (32, 2), (32, 8), (64, 16), (31, 12)] {
            let (t, x) = matrix_and_batch(cols, batch);
            let want = f32_for_metal(&t, &x, batch);
            for m in [WeightMatrix::F32(t.clone()), WeightMatrix::Bf16(t)] {
                assert_eq!(m.apply_batch(&x, batch), want, "{cols} by {batch}");
            }
        }
        // Every row is what it is alone, on every host.
        let (t, x) = matrix_and_batch(32, 8);
        let m = WeightMatrix::F32(t);
        let alone: Vec<f32> = x.chunks(32).flat_map(|x| m.apply_batch(x, 1)).collect();
        assert_eq!(m.apply_batch(&x, 8), alone);
        let (t, x) = matrix_and_batch(32, 1);
        let want = f32_for_metal(&t, &x, 1);
        let one = WeightMatrix::Bf16(t).apply(&x);
        assert!(worst(&one, &want) < 1e-5, "one row of a BF16 matrix");
    }

    /// One BF16 matrix on both devices: with Metal on nothing rounds its
    /// activations in a short batch, and on the host ggml's CPU does.
    #[test]
    #[ignore = "needs Metal"]
    fn a_bf16_batch_rounds_its_activations_on_the_host_alone() {
        assert!(metal_dense_enabled());
        for batch in [1, 2, 8] {
            let (t, x) = matrix_and_batch(32, batch);
            let m = WeightMatrix::Bf16(t.clone());
            assert_eq!(m.apply_batch(&x, batch), f32_for_metal(&t, &x, batch));
            let _host = HostScope::new();
            assert_eq!(m.apply_batch(&x, batch), bf16_on_ggmls_cpu(&t, &x, batch));
        }
    }

    /// An expert's tokens follow `mul_mat_id`'s rule, which this product
    /// does not decide: the same batch stays with the host's own cells.
    #[test]
    #[ignore = "needs Metal"]
    fn a_routed_plain_batch_keeps_its_own_path() {
        assert!(metal_dense_enabled());
        let (t, x) = matrix_and_batch(32, 12);
        for m in [WeightMatrix::F32(t.clone()), WeightMatrix::Bf16(t)] {
            let here = m.apply_batch_routed(&x, 12, None);
            let _host = HostScope::new();
            assert_eq!(here, m.apply_batch_routed(&x, 12, None));
        }
    }
}
