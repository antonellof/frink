//! Each step of the streams against plain arithmetic, for three rows, which
//! no product multiplies in the GEMM and so none rounds to half. 2048 wide, a
//! row's sum is more than one simdgroup's; 40 wide, less than one's.

use super::*;
use crate::bind::testing::{buf, close, noise, read, run};
use crate::gpu::f32_mul_mm_sg_launch;

const ROWS: usize = 3;
const WIDTHS: [usize; 2] = [40, 2048];
const LOW: usize = 64;
const EPS: f32 = 1e-5;
const TOL: f32 = 2e-5;

fn matmul(w: &[f32], x: &[f32], cols: usize) -> Vec<f32> {
    let dot = |r: &[f32], x: &[f32]| r.iter().zip(x).map(|(a, b)| a * b).sum::<f32>();
    (x.chunks_exact(cols))
        .flat_map(|x| w.chunks_exact(cols).map(move |r| dot(r, x)))
        .collect()
}

fn length(x: &[f32]) -> f32 {
    x.iter().map(|v| v * v).sum::<f32>().sqrt()
}

/// `x`, each row as long as that of `like`.
fn to_length(x: Vec<f32>, like: &[f32], d: usize) -> Vec<f32> {
    (x.chunks_exact(d).zip(like.chunks_exact(d)))
        .flat_map(|(x, like)| x.iter().map(move |v| v * length(like) / length(x)))
        .collect()
}

fn norm(x: &[f32], w: &[f32]) -> Vec<f32> {
    (x.chunks_exact(w.len()))
        .flat_map(|x| {
            let by = 1.0 / (length(x).powi(2) / x.len() as f32 + EPS).sqrt();
            x.iter().zip(w).map(move |(v, w)| v * by * w)
        })
        .collect()
}

struct Model {
    d: usize,
    enter: Vec<Vec<f32>>,
    leave: Vec<Vec<f32>>,
    router: Vec<f32>,
    router_norm: Arc<[f32]>,
    predict: Vec<f32>,
    correct: Vec<f32>,
    correct_scale: Arc<[f32]>,
    laurel_l: Vec<f32>,
    laurel_r: Vec<f32>,
    laurel_norm: Arc<[f32]>,
}

impl Model {
    fn new(d: usize) -> Self {
        let by = 1.0 / (d as f32).sqrt();
        let each = |seed| (0..3u32).map(|i| noise(d * d, seed + i, by)).collect();
        let weights = |seed| noise(d, seed, 0.5).iter().map(|v| v + 1.0).collect();
        Self {
            d,
            enter: each(10),
            leave: each(20),
            // Far enough for its tanh to bend.
            router: noise(STREAMS * d, 30, 60.0 * by),
            router_norm: weights(31),
            predict: noise(STREAMS * STREAMS * STREAMS, 32, 0.5),
            correct: noise(STREAMS * STREAMS, 33, 0.5),
            correct_scale: weights(34),
            laurel_l: noise(LOW * d, 35, by),
            laurel_r: noise(d * LOW, 36, 0.1),
            laurel_norm: weights(37),
        }
    }

    fn ends(&self) -> AltupMetal<MulMmSgLaunch<'_>> {
        let square = |m| f32_mul_mm_sg_launch(m, self.d, self.d, false).expect("a launch");
        AltupMetal {
            enter: self.enter.iter().map(|m| square(m)).collect(),
            leave: self.leave.iter().map(|m| square(m)).collect(),
        }
    }

    fn layer(&self) -> LayerAltupMetal<'_, MulMmSgLaunch<'_>> {
        let launch = |m, rows, cols| f32_mul_mm_sg_launch(m, rows, cols, false).expect("a launch");
        LayerAltupMetal {
            router: launch(&self.router, STREAMS, self.d),
            router_norm: &self.router_norm,
            predict: Coefs::new(&self.predict, STREAMS * STREAMS).expect("16 by 4"),
            correct: Coefs::new(&self.correct, STREAMS).expect("4 by 4"),
            correct_scale: &self.correct_scale,
            laurel_l: launch(&self.laurel_l, LOW, self.d),
            laurel_r: launch(&self.laurel_r, self.d, LOW),
            laurel_norm: &self.laurel_norm,
            sparse: None,
        }
    }

    fn coefs(&self, w: &[f32], x: &[f32]) -> Vec<f32> {
        let mut x = norm(x, &self.router_norm);
        x.iter_mut().for_each(|v| *v /= self.d as f32);
        let mut routed = matmul(&self.router, &x, self.d);
        routed.iter_mut().for_each(|v| *v = v.tanh());
        matmul(w, &routed, STREAMS)
    }
}

/// Runs `f` with a model `d` wide, its streams on the device and buffers to
/// write over; answers with both halves of the streams and with `h`.
fn on_gpu(
    m: &Model,
    streams: &[f32],
    h: &[f32],
    f: impl FnOnce(&Planes<'_>, &mut Step<'_, '_>, &Buf, Free<'_>),
) -> (Vec<f32>, Vec<f32>) {
    let plane = ROWS * m.d;
    let mut held = streams.to_vec();
    held.resize(2 * STREAMS * plane, 0.0);
    let mut bufs = None;
    run(|enc, device| {
        let (held, h) = (buf(device, &held), buf(device, h));
        let free = [plane, plane, ROWS * LOW, ROWS * LOW].map(|n| buf(device, &vec![7.0; n]));
        let planes = Planes {
            buf: &held,
            d: m.d,
            rows: ROWS,
        };
        let step = &mut Step {
            enc,
            mrs: &mut MemRanges::new(),
            device,
            eps: EPS,
        };
        let [a, b, c, d] = &free;
        let over = Free {
            hidden: [a, b],
            wide: [c, d],
        };
        f(&planes, step, &h, over);
        bufs = Some((held, h, free));
    });
    let (held, h, _) = bufs.expect("ran");
    (read(&held, 2 * STREAMS * plane), read(&h, plane))
}

#[test]
#[ignore = "needs Metal"]
fn the_way_in_and_out_is_the_hosts() {
    for d in WIDTHS {
        let (m, plane) = (Model::new(d), ROWS * d);
        let x = noise(plane, 1, 3.0);
        let (streams, _) = on_gpu(&m, &[], &x, |p, s, h, free| {
            p.open(s, &m.ends(), h, free).expect("encodes");
        });
        let mut want = x.clone();
        for w in &m.enter {
            want.extend(to_length(matmul(w, &x, d), &x, d));
        }
        close(&streams[..STREAMS * plane], &want, TOL, "open");

        let held = noise(STREAMS * plane, 2, 3.0);
        let (_, mean) = on_gpu(&m, &held, &x, |p, s, h, free| {
            p.close(s, &m.ends(), h, free).expect("encodes");
        });
        let mut want = held[..plane].to_vec();
        for (w, x) in m.leave.iter().zip(held[plane..].chunks_exact(plane)) {
            let back = to_length(matmul(w, x, d), &held[..plane], d);
            want.iter_mut().zip(back).for_each(|(a, b)| *a += b);
        }
        want.iter_mut().for_each(|v| *v /= STREAMS as f32);
        close(&mean, &want, TOL, "close");
    }
}

#[test]
#[ignore = "needs Metal"]
fn a_layers_mixes_are_the_hosts() {
    for d in WIDTHS {
        let (m, plane) = (Model::new(d), ROWS * d);
        let (held, x) = (noise(STREAMS * plane, 3, 3.0), noise(plane, 4, 3.0));
        let (got, first) = on_gpu(&m, &held, &x, |p, s, h, free| {
            p.predict(s, &m.layer(), h, free).expect("encodes");
        });
        let coefs = m.coefs(&m.predict, &held[..plane]);
        let mixed = |at: usize, s: usize| -> f32 {
            let row = &coefs[at / d * 16 + s * 4..][..4];
            (0..4).map(|i| held[i * plane + at] * row[i]).sum()
        };
        let predicted: Vec<f32> = (0..STREAMS * plane)
            .map(|i| held[i] + mixed(i % plane, i / plane))
            .collect();
        close(&got[STREAMS * plane..], &predicted, TOL, "predict");
        close(
            &first,
            &predicted[..plane],
            TOL,
            "the first predicted stream",
        );

        // The predicted ones behind four planes nothing reads.
        let behind = [vec![9.0; STREAMS * plane], predicted.clone()].concat();
        let (got, scaled) = on_gpu(&m, &behind, &x, |p, s, h, free| {
            p.correct(s, &m.layer(), h, free).expect("encodes");
        });
        let coefs = m.coefs(&m.correct, &x);
        let want: Vec<f32> = (0..STREAMS * plane)
            .map(|i| {
                let at = i % plane;
                let c = coefs[at / d * 4 + i / plane] + 1.0;
                predicted[i] + (x[at] - predicted[at]) * c
            })
            .collect();
        close(&got[..STREAMS * plane], &want, TOL, "correct");
        let want: Vec<f32> = (0..plane)
            .map(|i| want[i] * m.correct_scale[i % d])
            .collect();
        close(&scaled, &want, TOL, "the gate's input");

        let (got, _) = on_gpu(&m, &held, &x, |p, s, h, _| {
            p.add_to_rest(s.enc, s.mrs, s.device, h).expect("encodes");
        });
        let want: Vec<f32> = (0..STREAMS * plane)
            .map(|i| held[i] + if i < plane { 0.0 } else { x[i % plane] })
            .collect();
        close(&got[..STREAMS * plane], &want, 0.0, "the other streams");
    }
}

#[test]
#[ignore = "needs Metal"]
fn a_layers_branches_are_the_hosts() {
    for d in WIDTHS {
        let (m, plane) = (Model::new(d), ROWS * d);
        let (x, attended) = (noise(plane, 5, 3.0), noise(plane, 6, 3.0));
        let (_, joined) = on_gpu(&m, &[], &x, |p, s, h, free| {
            let ([out, _], [low, _]) = (free.hidden, free.wide);
            let attended = buf(s.device, &attended);
            p.laurel(s, &m.layer(), h, low, out).expect("encodes");
            p.join(s, h, &attended, out).expect("encodes");
        });
        let low = matmul(&m.laurel_l, &x, d);
        let laurel = norm(&matmul(&m.laurel_r, &low, LOW), &m.laurel_norm);
        let want: Vec<f32> = (0..plane)
            .map(|i| (x[i] + attended[i] + (laurel[i] + x[i])) / 2f32.sqrt())
            .collect();
        close(&joined, &want, TOL, "laurel");

        let by = 1.644_853_4;
        // Rows of unlike centre, of which the gate leaves about one in 20.
        let gate: Vec<f32> = (noise(plane, 7, 1.0).iter().enumerate())
            .map(|(i, v)| v.powi(3) * 2.0 + (i / d) as f32)
            .collect();
        let (_, got) = on_gpu(&m, &[], &gate, |p, s, h, _| {
            p.sparsify(s, by, h, d).expect("encodes");
        });
        let want: Vec<f32> = (gate.chunks_exact(d))
            .flat_map(|x| {
                let mean = x.iter().sum::<f32>() / d as f32;
                let squares: f32 = x.iter().map(|v| (v - mean).powi(2)).sum();
                let cutoff = mean + (squares / (d - 1) as f32).sqrt() * by;
                x.iter().map(move |v| (v - cutoff).max(0.0))
            })
            .collect();
        let open = want.iter().filter(|v| **v > 0.0).count();
        assert!((1..plane / 5).contains(&open), "{open} of {plane} open");
        close(&got, &want, TOL, "the sparse gate");
    }
}
