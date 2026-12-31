//! One value decides how a batch's activations are stored, how many bytes
//! they are and which kernel reads them.

use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue};

use super::*;
use crate::bind::testing::{buf, noise, read, run};
use crate::few_row::ROWS_MAX;
use crate::gpu::{encode_mul_mm_sg, resident_weight_buffer, shared_metal};

/// 16, 17 and 32 rows: the last batch a few-row kernel can take, the first
/// only the GEMM does, and whole tiles.
const ROWS: [usize; 3] = [ROWS_MAX, ROWS_MAX + 1, 2 * ROWS_MAX];

/// Half needs a GEMM that rounds to half anyway, and tensor units have none.
///
/// Sabotage: leave the tensor units out of `gemm_rounds_activations`; red
/// where there are some.
#[test]
fn half_is_for_a_gemm_that_rounds() {
    let rounds = !crate::tensor_mm::has_tensor();
    let half = |rows, twins| ActElem::of_batch(rows, twins) == ActElem::Half;
    assert_eq!(ROWS.map(|r| half(r, true)), [false, rounds, rounds]);
    assert_eq!(ROWS.map(|r| half(r, false)), [false; 3]);
}

/// The bytes a stack allocates are the bytes the steps write: a plane of
/// exactly those, with a guard behind it that nothing touches.
#[test]
#[ignore = "needs a real Metal GPU"]
fn no_step_writes_past_the_bytes_of_its_own_format() {
    const WIDTH: usize = 96;
    const GUARD: f32 = -7.25;
    for rows in ROWS {
        let elem = ActElem::of_batch(rows, true);
        let n = rows * WIDTH;
        let used = elem.bytes(n) / 4;
        let x = noise(n, 5, 1.0);
        let run_one = |step: &dyn Fn(&ActPlane<'_>, &Enc, &Device, &Buf)| {
            let mut plane = None;
            run(|enc, dev| {
                let to = buf(dev, &vec![GUARD; used + 64]);
                step(&ActPlane::new(&to, rows, elem), enc, dev, &buf(dev, &x));
                plane = Some(to);
            });
            let got = read(&plane.unwrap(), used + 64);
            assert!(got[used..].iter().all(|&g| g == GUARD), "{rows} rows");
            assert_ne!(got[used - 1], GUARD, "{rows} rows: the end is not written");
        };
        run_one(&|p, enc, dev, x| {
            let w = buf(dev, &[1.0; WIDTH]);
            p.rms_norm(enc, dev, x, &w, WIDTH, 1e-6).unwrap()
        });
        run_one(&|p, enc, dev, x| {
            let (w, h) = (buf(dev, &[1.0; WIDTH]), buf(dev, &noise(n, 6, 1.0)));
            p.add_rms_norm(enc, dev, &h, x, &w, WIDTH, 1e-6).unwrap()
        });
        for gelu in [false, true] {
            run_one(&|p, enc, dev, x| p.glu(enc, dev, x, x, n as u32, gelu).unwrap());
        }
    }
}

/// A plane made for the other format is refused before a kernel is encoded.
///
/// Sabotage: drop the assert from `ActPlane::rms_norm`; the panic goes.
#[test]
#[ignore = "needs a real Metal GPU"]
#[should_panic(expected = "activations need")]
fn a_plane_too_small_for_its_format_is_refused() {
    let shared = shared_metal().expect("metal");
    let (rows, width) = (17, 32);
    let halves = ActElem::Half.bytes(rows * width);
    let to = buf(&shared.device, &vec![0.0; halves / 4]);
    let x = buf(&shared.device, &vec![1.0; rows * width]);
    let w = buf(&shared.device, &vec![1.0; width]);
    let cmd = shared.queue.commandBuffer().unwrap();
    let enc = cmd.computeCommandEncoder().unwrap();
    let plane = ActPlane::new(&to, rows, ActElem::F32);
    let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        plane.rms_norm(&enc, &shared.device, &x, &w, width, 1e-6)
    }));
    // An encoder must be ended before it is let go.
    enc.endEncoding();
    if let Err(why) = refused {
        std::panic::resume_unwind(why);
    }
}

/// A product over the plane has the bits of the plain launch's over the same
/// f32 rows, which is ggml-metal's kernel for the shape
/// ([`crate::few_row::mat_path`]): staging changes where a value is rounded,
/// never whether.
///
/// Sabotage: leave the tensor units out of `gemm_rounds_activations`; red
/// from 17 rows where there are some.
#[test]
#[ignore = "needs a real Metal GPU"]
fn a_product_over_the_plane_is_the_plain_products() {
    let (out_rows, width) = (70usize, 96usize);
    let w = noise(out_rows * width, 7, 1.0);
    let bytes = crate::host_copy::bytes_of(&w);
    let l = crate::gpu::f32_mul_mm_sg_launch(&w, out_rows, width, false).unwrap();
    for rows in ROWS {
        let x = noise(rows * width, 8, 1.0);
        let elem = ActElem::of_batch(rows, true);
        let mut outs = None;
        run(|enc, dev| {
            let bound = resident_weight_buffer(dev, bytes).unwrap();
            let room = || buf(dev, &vec![f32::NAN; out_rows * rows]);
            let (x, plain, staged) = (buf(dev, &x), room(), room());
            encode_mul_mm_sg(enc, dev, &l, &bound, &x, &plain, rows).unwrap();
            let to = buf(dev, &vec![0.0; elem.bytes(rows * width).div_ceil(4)]);
            let plane = ActPlane::new(&to, rows, elem);
            let mut mrs = MemRanges::new();
            let act = plane.stage(enc, &mut mrs, dev, &x, width).unwrap();
            mrs.begin_op(enc, &[act], &[&staged]);
            plane.matmul(enc, dev, &l, &bound, act, &staged).unwrap();
            outs = Some((plain, staged));
        });
        let (plain, staged) = outs.unwrap();
        let bits = |b| -> Vec<u32> {
            let v = read(b, out_rows * rows);
            v.iter().map(|v| v.to_bits()).collect()
        };
        assert!(bits(&plain) == bits(&staged), "{rows} rows as {elem:?}");
    }
}
