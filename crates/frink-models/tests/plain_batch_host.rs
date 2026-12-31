//! `-ngl 0` keeps a plain float matrix on the host at a batch Metal's
//! GEMM would take, with the products of ggml's CPU (#1181). A file of its own: the backend is decided
//! once in a process, and this one decides it.

use frink_core::tensor::Tensor;
use frink_core::WeightMatrix;
use frink_models::gpu_layers::GpuLayers;
use frink_models::offload::{self, OffloadDevice};

#[test]
fn ngl_0_multiplies_a_plain_batch_on_the_host() {
    let device = OffloadDevice::with_offload(None, GpuLayers::Count(0).offload_enabled());
    // SAFETY: the only test of this process, before any thread reads the
    // environment.
    unsafe { offload::select(device) }.unwrap();
    assert_eq!(std::env::var("FRINK_METAL").as_deref(), Ok("0"));

    let (rows, cols, batch) = (24, 32, 12);
    let w: Vec<f32> = (0..rows * cols)
        .map(|i| (i as f32 * 0.37 + 0.1).sin() * 0.8)
        .collect();
    let x: Vec<f32> = (0..batch * cols)
        .map(|i| (i as f32 * 0.23 + 0.2).cos() * 1.3)
        .collect();
    let t = Tensor::new(w, vec![rows, cols]);
    let want = frink_core::matmul::matmul_f32(&Tensor::new(x.clone(), vec![batch, cols]), &t).data;
    assert_eq!(WeightMatrix::F32(t.clone()).apply_batch(&x, batch), want);
    // ggml's CPU rounds a BF16 matrix's activations, and so does `-ngl 0`.
    let sgemm = frink_core::ggml_bf16::takes_sgemm(rows, batch);
    let xr = frink_core::ggml_bf16::round_all(&x);
    let bf16 = WeightMatrix::Bf16(t.clone()).apply_batch(&x, batch);
    for (b, x) in xr.chunks_exact(cols).enumerate() {
        for r in 0..rows {
            let want = frink_core::ggml_bf16::cell(t.row(r), x, sgemm);
            assert_eq!(bf16[b * rows + r].to_bits(), want.to_bits(), "{b} {r}");
        }
    }
}
