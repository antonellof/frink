//! The HIP seam on hardware. Every test here needs an RDNA or CDNA GPU
//! and is `#[ignore]`d until it has run on one (docs/plans/amd.md
//! lists the commands).

use super::slice::bounds;
use super::*;

/// The Q8_0 matvec, compiled by the seam for the device's `gfx`,
/// uploaded, launched and read back through the same calls every other
/// kernel uses, against `frink_quant`'s scalar dot. One 256-thread
/// block a row, as `frink-cuda` launches it; the kernel reduces through
/// shared memory, so it assumes no warp width. Shapes cover a
/// non-4-byte-aligned row stride and several blocks a row.
#[test]
#[ignore = "needs an RDNA or CDNA GPU. Run: cargo test -p frink-cuda --features rocm -- --ignored hip_gpu"]
fn hip_gpu_q8_0_matvec_matches_the_scalar_twin() {
    let dev = CudaDevice::new(0).expect("a served (RDNA or CDNA) AMD GPU");
    eprintln!("device: {} ({})", dev.name().unwrap(), dev.gcn_arch());
    let kind = crate::matvec_kinds::KINDS
        .iter()
        .find(|k| k.name == "Q8_0")
        .expect("frink-cuda has a Q8_0 matvec");
    let code = compile(&dev, kind.source().to_string(), None).expect("hiprtc");
    dev.load_ptx(code, kind.module_name, &[kind.fn_name])
        .expect("load");
    for (rows, blocks) in [(1usize, 1usize), (9, 3), (65, 4), (200, 11)] {
        let cols = blocks * 32;
        let row_bytes = blocks * 34;
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.37).sin()).collect();
        let mut w = Vec::with_capacity(rows * row_bytes);
        for r in 0..rows {
            for b in 0..blocks {
                w.extend_from_slice(
                    &half::f16::from_f32(0.01 + (r + b) as f32 * 0.003).to_le_bytes(),
                );
                w.extend((0..32).map(|i| ((i * 7 + r * 3 + b) % 255) as u8));
            }
        }
        let d_w = dev.htod_copy(w.clone()).unwrap();
        let d_x = dev.htod_copy(x.clone()).unwrap();
        let mut d_y = dev.alloc_zeros::<f32>(rows).unwrap();
        let f = dev.get_func(kind.module_name, kind.fn_name).unwrap();
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: (weights, x, y, rows, row_bytes, blocks_per_row) as the
        // kernel declares them; every buffer is sized for the shape.
        unsafe {
            f.launch(
                cfg,
                (
                    &d_w,
                    &d_x,
                    &mut d_y,
                    rows as i32,
                    row_bytes as i32,
                    blocks as i32,
                ),
            )
        }
        .expect("launch");
        let got = dev.dtoh_sync_copy(&d_y).unwrap();
        for r in 0..rows {
            let want = frink_quant::dot_q8_0_f32_scalar(&w[r * row_bytes..(r + 1) * row_bytes], &x);
            let tol = 1e-4 * want.abs().max(1.0);
            assert!(
                (got[r] - want).abs() <= tol,
                "({rows},{blocks}) row {r}: {} vs {want}",
                got[r]
            );
        }
    }
}

/// Lists the AMD GPUs the runtime sees and whether each is served.
#[test]
#[ignore = "needs an RDNA or CDNA GPU. Run: cargo test -p frink-cuda --features rocm -- --ignored hip_gpu --nocapture"]
fn hip_gpu_devices_are_listed_with_their_verdict() {
    let devices = api::devices().expect("libamdhip64");
    assert!(!devices.is_empty(), "no AMD GPU visible");
    for d in devices {
        eprintln!(
            "{} {} wave{}: {:?}",
            d.name,
            d.gcn_arch,
            d.warp_size,
            lookup(&d.gcn_arch).map(|a| a.family)
        );
    }
}

/// A range out of bounds is a panic naming the range, as cudarc's
/// `slice` is, never a view past the allocation. Host-only: the bounds
/// are checked before any device call.
#[test]
fn a_view_past_the_end_is_refused_by_its_range() {
    assert_eq!(bounds(.., 8), (0, 8));
    assert_eq!(bounds(2..5, 8), (2, 5));
    assert_eq!(bounds(3..=7, 8), (3, 8));
    let e = std::panic::catch_unwind(|| bounds(4..9, 8)).unwrap_err();
    let msg = e.downcast_ref::<String>().unwrap();
    assert!(msg.contains("4..9") && msg.contains("8 values"), "{msg}");
    let (hi, lo) = (5, 4);
    assert!(std::panic::catch_unwind(|| bounds(hi..lo, 8)).is_err());
}

/// A device range is passed to a kernel as the address of its 64-bit
/// device pointer, which is what a `T*` parameter is on AMD's targets.
#[test]
fn a_device_range_is_passed_as_the_address_of_its_pointer() {
    assert_eq!(std::mem::size_of::<RawDevicePtr>(), 8);
    let v: CudaView<'_, f32> = CudaView {
        ptr: 0x1000,
        len: 4,
        _marker: std::marker::PhantomData,
    };
    let p = (&v).as_kernel_param();
    // SAFETY: `p` points at `v.ptr`, a live u64.
    assert_eq!(unsafe { *(p as *const u64) }, 0x1000);
    let sub = v.slice(1..3);
    assert_eq!((sub.ptr, sub.len), (0x1004, 2));
}
