//! Attention of fewer than 20 queries against ggml-metal's own: to the bit on
//! a GPU of the family that `tools/oracle/fa_vec_bits.sh` ran on, and in every
//! order that the table can ask for near the host's answer on any.

use super::super::fa_batch::{encode, gpu_family, Order};
use super::*;
use crate::kv_wire::MetalKvDtype;

const HEADS: usize = 4;
const KV_HEADS: usize = 2;

fn step(x: &mut u32) -> u32 {
    *x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *x
}

fn unit(x: u32) -> f32 {
    (x >> 8) as f32 / (1 << 23) as f32 - 1.0
}

fn noise(n: usize, mut seed: u32) -> Vec<f32> {
    (0..n).map(|_| unit(step(&mut seed))).collect()
}

/// `fa_vec_bits.cpp`'s cache, as the values that its blocks hold.
fn cache(kv: MetalKvDtype, width: usize, used: usize, mut seed: u32) -> Vec<f32> {
    let n = used * KV_HEADS * width;
    match kv {
        MetalKvDtype::F16 => noise(n, seed)
            .iter()
            .map(|&x| half::f16::from_f32(x).to_f32())
            .collect(),
        MetalKvDtype::Q8_0 | MetalKvDtype::Fp8 => (0..n)
            .map(|_| f32::from((step(&mut seed) >> 24) as u8 as i8) / 128.0)
            .collect(),
        MetalKvDtype::Q4_0 => {
            let mut out = Vec::with_capacity(n);
            while out.len() < n {
                let codes: Vec<u32> = (0..16).map(|_| step(&mut seed) >> 24).collect();
                let of = |c: u32| (c as f32 - 8.0) / 8.0;
                out.extend(codes.iter().map(|c| of(c & 15)));
                out.extend(codes.iter().map(|c| of(c >> 4)));
            }
            out
        }
    }
}

struct Case {
    kv: MetalKvDtype,
    width: usize,
    n_q: usize,
    used: usize,
    /// Rows that the store has dropped.
    first: usize,
    window: usize,
    softcap: Option<f32>,
    sinks: bool,
}

impl Case {
    fn plain(width: usize, n_q: usize, used: usize) -> Self {
        Self {
            kv: MetalKvDtype::F16,
            width,
            n_q,
            used,
            first: 0,
            window: 0,
            softcap: None,
            sinks: false,
        }
    }

    fn query(&self) -> Vec<f32> {
        noise(self.width * self.n_q * HEADS, 3)
    }

    fn run(&self, order: Option<Order>) -> Vec<f32> {
        let shared = shared_metal().unwrap();
        let device = &shared.device;
        let skip = self.first * KV_HEADS * self.width;
        let store = |seed| {
            let rows = cache(self.kv, self.width, self.used, seed);
            upload_f16_from_f32(device, &rows[skip..]).unwrap()
        };
        let (k, v) = (store(5), store(7));
        let q = upload_f32(device, &self.query()).unwrap();
        let sinks = upload_f32(device, &noise(HEADS, 11)).unwrap();
        let n = self.width * self.n_q * HEADS;
        let out = alloc_f32_buffer(device, n).unwrap();
        let mask = AttnMask {
            sinks: self.sinks.then_some(&*sinks),
            window: self.window as u32,
            first: self.first as u32,
            ..AttnMask::default()
        };
        let launch = shared.queue.commandBuffer().unwrap();
        // Concurrent, as a prompt batch's: the two kernels need their barrier.
        let encoder = crate::gpu::compute_encoder_concurrent(&launch).unwrap();
        let encoded = encode(
            &encoder,
            device,
            (&q).into(),
            &k,
            &v,
            (&out).into(),
            HEADS as u32,
            KV_HEADS as u32,
            self.width as u32,
            self.n_q as u32,
            (self.used - self.n_q - self.first) as u32,
            Score::per_head_width(self.softcap).args(self.width as u32),
            mask,
            self.kv,
            order,
        );
        encoder.endEncoding();
        encoded.unwrap();
        launch.commit();
        crate::dispatch::wait_counted(&launch);
        crate::host_copy::read::<f32>(&out, n)
    }
}

fn hash(values: &[f32]) -> u64 {
    values
        .iter()
        .flat_map(|x| x.to_bits().to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
        })
}

/// Every width, batches on each side of every step of the tuning table in
/// cells (1024, 4096, 16384) and in queries, the simdgroups' two steps, a last
/// tile that is not full, and the cache types, the softcap, the sinks and a
/// window.
#[test]
#[ignore = "needs Metal"]
fn a_small_batch_has_ggml_metals_bits() {
    let text = include_str!("fa_batch_bits.txt");
    let family = text.lines().find_map(|l| l.strip_prefix("# family "));
    if family.unwrap() != gpu_family().to_string() {
        eprintln!(
            "the bits are of GPU family {family:?}, not {}",
            gpu_family()
        );
        return;
    }
    let (mut all, mut off) = (0, Vec::new());
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let f: Vec<&str> = line.split(' ').collect();
        let n = |i: usize| f[i].parse::<usize>().unwrap();
        let case = Case {
            kv: parse_metal_kv_dtype(Some(f[0])),
            first: 0,
            window: n(5),
            softcap: Some(f[6].parse().unwrap()).filter(|&c: &f32| c > 0.0),
            sinks: f[7] == "1",
            ..Case::plain(n(1), n(2), n(4))
        };
        all += 1;
        if format!("{:016x}", hash(&case.run(None))) != f[8] {
            off.push(line);
        }
    }
    assert!(all > 400);
    assert!(off.is_empty(), "{} of {all}: {off:#?}", off.len());
}

/// Rows that the store dropped move nothing: the tiles go by position. The
/// window ends before the oldest row that is left.
#[test]
#[ignore = "needs Metal"]
fn a_store_that_dropped_rows_answers_the_same() {
    for (used, first) in [(247, 64), (247, 75), (700, 301)] {
        let whole = Case {
            window: 100,
            ..Case::plain(64, 8, used)
        };
        let want = hash(&whole.run(None));
        assert_eq!(hash(&Case { first, ..whole }.run(None)), want, "{first}");
    }
}

/// Every order that some GPU family takes, on this one.
#[test]
#[ignore = "needs Metal"]
fn every_order_is_the_hosts_answer() {
    let orders = [
        (32, &[4][..]),
        (64, &[2, 4]),
        (96, &[4]),
        (128, &[1, 2, 4]),
        (256, &[1, 2, 4]),
        (512, &[1, 2, 4]),
    ];
    for (width, all) in orders {
        let case = Case::plain(width, 3, 311);
        let half = |x: &f32| half::f16::from_f32(*x).to_f32();
        let q: Vec<f32> = case.query().iter().map(half).collect();
        let of = |seed| cache(case.kv, width, case.used, seed);
        let want = cpu_gqa_prefill(&q, &of(5), &of(7), HEADS, KV_HEADS, width, 3, 308);
        // A rounding a term of the dot, whose size the scale leaves at most
        // sqrt(width), and one a key; nothing here is above 1.
        let terms = (width as f32).powf(1.5) + case.used as f32;
        let limit = 2.0 * f32::EPSILON * terms;
        for &ne in all {
            for nsg in [1, 2, 4] {
                let got = case.run(Some(Order { ne, nsg }));
                let worst = got.iter().zip(&want).map(|(g, w)| (g - w).abs());
                let worst = worst.fold(0f32, |a, b| if b.is_nan() { b } else { a.max(b) });
                assert!(worst < limit, "{width} {ne} {nsg}: {worst:e}, {limit:e}");
            }
        }
    }
}
