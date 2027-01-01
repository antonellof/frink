//! What of a Mamba-2 block is an operation of its own upstream is rounded by
//! itself, to the bit, on inputs that tell one rounding from two. Hardware
//! tests, `#[ignore]`d: `cargo test -p frink-metal --features metal --
//! --ignored ssm_decode`.

use super::*;
use crate::bind::testing::{buf, noise, read, run, Buf};
use crate::ssm_scan::{encode_scan, ScanOperands, ScanShape};

/// `got` is `two`, and `one` is what the same inputs give where the compiler
/// is free.
fn rounded_twice(got: &[f32], want: impl Iterator<Item = (f32, f32)>, what: &str) {
    let (two, one): (Vec<f32>, Vec<f32>) = want.unzip();
    assert_ne!(two, one, "{what}: cannot tell one rounding from two");
    assert_eq!(got, two, "{what}");
}

const SCAN: (usize, usize) = (2, 32);

/// One row through the scan: every state `state`, `b` and 1 for one `B` and
/// its `C` and 0 for the others, so that the answer is that one state.
fn scan_one(state: f32, x: &[f32], b: f32, dt: [f32; 2], d_state: usize) -> Vec<f32> {
    let (n_head, head_dim) = SCAN;
    let n = n_head * head_dim;
    let mut got: Option<Buf> = None;
    run(|enc, dev| {
        let mut bc = vec![0.0f32; 2 * d_state];
        (bc[3], bc[d_state + 3]) = (b, 1.0);
        let held = [x, &bc, &dt, &[-0.37; 2]].map(|x| buf(dev, x));
        let [x, bc, dt, a] = held.each_ref();
        let state = buf(dev, &vec![state; n * d_state]);
        let y = buf(dev, &vec![9.0; n]);
        let shape = ScanShape {
            n_head,
            head_dim,
            d_state,
            n_group: 1,
        };
        let of = ScanOperands {
            state: &state,
            x: (x, 0),
            bc: (bc, 0),
            x_stride: n,
            bc_stride: 2 * d_state,
            dt: (dt, 0),
            dt_stride: n_head,
            dt_bias: None,
            a,
            per_state: false,
            y: &y,
            rows: 1,
        };
        encode_scan(enc, dev, shape, of).unwrap();
        got = Some(y);
    });
    read(&got.unwrap(), n)
}

/// The scan's `x * dt` is rounded before it meets `B`, in the arm of one
/// simdgroup and in the one of several. Above 20 the softplus is its input.
#[test]
#[ignore = "needs Metal"]
fn the_scans_input_is_rounded_before_b() {
    let (x, b, dt) = (noise(SCAN.0 * SCAN.1, 1, 2.0), 1.3f32, [21.7f32, 33.1]);
    for d_state in [8usize, 64] {
        let want = x.iter().enumerate().map(|(i, x)| {
            let dt = dt[i / SCAN.1];
            (b * (x * dt), b * x * dt)
        });
        let got = scan_one(0.0, &x, b, dt, d_state);
        rounded_twice(&got, want, &format!("{d_state} states"));
    }
}

/// Of a step's two products the decay's is the fused one, as in
/// kernel_ssm_scan_f32, and the input's is rounded.
#[test]
#[ignore = "needs Metal"]
fn a_step_of_the_scan_fuses_the_decay() {
    let (x, b, dt) = (noise(SCAN.0 * SCAN.1, 1, 2.0), 1.3f32, [0.4f32, 1.1]);
    for d_state in [8usize, 64] {
        // The decay, and the input's product, as the kernel has them.
        let decay = scan_one(1.0, &x, 0.0, dt, d_state);
        let taken = scan_one(0.0, &x, 1.0, dt, d_state);
        let state = 0.77f32;
        let want = decay.iter().zip(&taken).map(|(d, x)| {
            let other = b.mul_add(*x, state * d);
            (state.mul_add(*d, b * x), other)
        });
        let got = scan_one(state, &x, b, dt, d_state);
        rounded_twice(&got, want, &format!("{d_state} states"));
    }
}
