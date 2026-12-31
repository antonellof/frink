//! The query is ggml-metal's: rounded to half where that has a kernel,
//! before `kq_scale` and after a scale the graph puts on Q (#1157). Bits,
//! no tolerance: the kernels are compared with themselves, on a query that
//! the host has already rounded.

use super::*;

const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const PRE: usize = 37;

/// Values whose f16 neighbours are not themselves.
fn noise(n: usize, seed: u32) -> Vec<f32> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (x >> 8) as f32 / (1 << 23) as f32 - 1.0
        })
        .collect()
}

fn rounded(q: &[f32]) -> Vec<f32> {
    q.iter().map(|&x| half::f16::from_f32(x).to_f32()).collect()
}

/// Every kernel that reads a query, by name: `(name, runs at this width,
/// launch)`.
type Launch<'a> = (String, Box<dyn Fn(&[f32], Score) -> Vec<f32> + 'a>);

fn launches<'a>(d: usize, k: &'a [f32], v: &'a [f32]) -> Vec<Launch<'a>> {
    let rows = |n: usize| &k[..n * KV_HEADS * d];
    let vals = |n: usize| &v[..n * KV_HEADS * d];
    let mut out: Vec<Launch<'a>> = Vec::new();
    if d <= 256 || d == 512 {
        let (k, v) = (rows(PRE + 1), vals(PRE + 1));
        out.push((
            format!("decode d={d}"),
            Box::new(move |q, s| {
                let q = &q[..HEADS * d];
                launch_gqa_decode_host_ex(q, k, v, HEADS, KV_HEADS, d, PRE + 1, 0, s).unwrap()
            }),
        ));
    }
    let mut kernels = vec![(PrefillAttnKernel::Legacy, 3), (PrefillAttnKernel::Auto, 3)];
    if matches!(d, 64 | 128 | 256) {
        kernels.push((PrefillAttnKernel::FaExt, 9));
    }
    for (kernel, n) in kernels {
        let (k, v) = (rows(PRE + n), vals(PRE + n));
        out.push((
            format!("prefill {kernel:?} d={d} n={n}"),
            Box::new(move |q, s| {
                let q = &q[..n * HEADS * d];
                launch_gqa_prefill_host_kernel(q, k, v, HEADS, KV_HEADS, d, n, PRE, s, None, kernel)
                    .unwrap()
            }),
        ));
    }
    out
}

fn for_each_kernel(d: usize, check: impl Fn(&str, &[f32], &dyn Fn(&[f32], Score) -> Vec<f32>)) {
    std::env::set_var("FRINK_METAL_FA_VEC", "1");
    let width = (PRE + 9) * KV_HEADS * d;
    let (k, v) = (noise(width, 5), noise(width, 7));
    let q = noise(9 * HEADS * d, 3);
    assert_ne!(q, rounded(&q));
    for (name, run) in launches(d, &k, &v) {
        check(&name, &q, &*run);
    }
}

#[test]
#[ignore = "needs Metal"]
fn a_width_ggml_metal_runs_reads_its_query_in_half() {
    // 80 has no FA-vec kernel here and one there.
    for d in [64, 80, 96, 128, 256, 512] {
        for_each_kernel(d, |name, q, run| {
            for score in [Score::default(), Score::scaled(0.3, Some(20.0))] {
                assert_eq!(run(q, score), run(&rounded(q), score), "{name}");
                let f32s = score.with_flash(false);
                assert_ne!(run(q, f32s), run(q, score), "{name}: cannot tell");
            }
        });
    }
}

#[test]
#[ignore = "needs Metal"]
fn a_width_ggml_metal_lacks_reads_its_query_in_f32() {
    for d in [20, 160] {
        for_each_kernel(d, |name, q, run| {
            let s = Score::default();
            assert_eq!(run(q, s), run(q, s.with_flash(false)), "{name}");
            assert_ne!(run(q, s), run(&rounded(q), s), "{name}");
        });
    }
}

/// A graph's own scale on Q comes before the rounding, `kq_scale` after.
#[test]
#[ignore = "needs Metal"]
fn a_graphs_scale_on_the_query_comes_before_the_rounding() {
    for d in [64, 80, 96, 128, 256, 512] {
        for_each_kernel(d, |name, q, run| {
            let scaled: Vec<f32> = q.iter().map(|x| x * 0.3).collect();
            let one = Score::scaled(1.0, None);
            let on_query = run(q, Score::on_query(Some(0.3), None));
            assert_eq!(on_query, run(&rounded(&scaled), one), "{name}");
            assert_ne!(on_query, run(q, Score::scaled(0.3, None)), "{name}");
        });
    }
}
