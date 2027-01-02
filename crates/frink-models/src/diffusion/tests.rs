//! Held to `tools/oracle/diffusion_ref.cpp`, which is llama.cpp's own loop
//! over the logits [`table_logit`] gives here too. The goldens are the answers
//! of the oracle job's Linux host.

use super::random::Mt19937;
use super::*;

const RANDOM: &str = include_str!("../../tests/fixtures/diffusion/random.txt");
const TABLE: &str = include_str!("../../tests/fixtures/diffusion/table.txt");
const VOCAB: usize = 61;

struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    fn add(&mut self, x: u32) {
        for byte in x.to_le_bytes() {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
        }
    }
}

fn table_logit(seed: u32, sum: u32, own: u32, pos: u32, id: u32) -> f32 {
    let mut h = 2_166_136_261u32;
    for x in [seed, sum, own, pos, id] {
        h = (h ^ x).wrapping_mul(16_777_619);
    }
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    (h >> 12) as f32 / 131_072.0 - 4.0
}

fn table(seed: u32, tokens: &[usize]) -> impl Iterator<Item = f32> + '_ {
    let sum = tokens
        .iter()
        .fold(0u32, |s, &t| s.wrapping_mul(31).wrapping_add(t as u32));
    tokens.iter().enumerate().flat_map(move |(pos, &own)| {
        (0..VOCAB).map(move |id| table_logit(seed, sum, own as u32, pos as u32, id as u32))
    })
}

/// The settings a golden line names.
fn params(line: &str) -> DiffusionParams {
    let get = |key: &str| {
        line.split(',')
            .find_map(|kv| kv.trim().split_once('=').filter(|kv| kv.0 == key))
            .map(|kv| kv.1)
    };
    fn num<T: std::str::FromStr>(text: Option<&str>) -> T {
        text.and_then(|t| t.parse().ok()).expect("a setting")
    }
    DiffusionParams {
        steps: num(get("steps")),
        schedule: match get("block") {
            Some(length) => Schedule::Block {
                length: num(Some(length)),
            },
            None => Schedule::Timestep {
                eps: num(get("eps")),
            },
        },
        algorithm: [
            Algorithm::Origin,
            Algorithm::Entropy,
            Algorithm::Margin,
            Algorithm::Random,
            Algorithm::Confidence,
        ][num::<usize>(get("algorithm"))],
        temperature: num(get("temp")),
        top_k: num(get("top_k")),
        top_p: num(get("top_p")),
        seed: num(get("seed")),
        gumbel_noise: get("gumbel") == Some("1"),
        shift_logits: get("shift") == Some("1"),
        mask: num(get("mask")),
        length: num(get("length")),
    }
}

pub(super) fn ids(text: &str) -> Vec<usize> {
    text.split_whitespace()
        .map(|t| t.parse().expect("an id"))
        .collect()
}

/// A golden line run again.
pub(super) struct Rerun {
    pub(super) params: DiffusionParams,
    pub(super) answer: Vec<usize>,
    /// Every step started from upstream's tokens, and the answer is its.
    pub(super) agrees: bool,
}

/// `<settings> | <prompt> | <steps> <hash of their states> | <answer>`.
pub(super) fn run_line(
    line: &str,
    decode: impl FnMut(&[usize], &mut Vec<f32>) -> Result<(), DiffusionError>,
) -> Rerun {
    let [settings, prompt, states, answer] = line.split('|').collect::<Vec<_>>()[..] else {
        panic!("not a run: {line}");
    };
    let params = params(settings);
    let (mut steps, mut hash) = (0, Fnv::new());
    let got = generate(&params, &ids(prompt), decode, |step, tokens| {
        steps += 1;
        hash.add(step as u32);
        tokens.iter().for_each(|&t| hash.add(t as u32));
    })
    .expect("a run");
    let same_steps = format!("{steps} {:016x}", hash.0) == states.trim();
    Rerun {
        params,
        agrees: same_steps && got == ids(answer),
        answer: got,
    }
}

/// Every step's state and the answer, for every schedule, algorithm and
/// chain. One buffer serves all the steps of a run.
#[test]
fn whole_runs_are_llama_cpps_over_a_table_of_logits() {
    let mut wrong = Vec::new();
    let mut runs = 0;
    for line in TABLE.lines() {
        let (case, rest) = line.split_once(' ').expect("a case");
        let seed = case.parse().expect("a case");
        let mut buffer = None;
        let run = run_line(rest, |tokens, out| {
            let kept = *buffer.get_or_insert_with(|| {
                out.reserve_exact(tokens.len() * VOCAB);
                out.as_ptr()
            });
            assert_eq!(out.as_ptr(), kept, "{line}");
            out.clear();
            out.extend(table(seed, tokens));
            Ok(())
        });
        if !run.agrees {
            wrong.push(format!("{line}\n  got {:?}", run.answer));
        }
        runs += 1;
    }
    assert_eq!(runs, 281);
    assert!(
        wrong.is_empty(),
        "{} of {runs}:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

#[test]
fn the_draws_and_the_transfer_counts_are_the_oracles() {
    let mut checked = [0, 0];
    for line in RANDOM.lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        let mut hash = Fnv::new();
        if words[0] == "seed" {
            let seed = words[1].parse().expect("a seed");
            let [mut raw, mut one, mut two] = [(); 3].map(|()| Mt19937::new(seed));
            for want in words[2..14].chunks(3) {
                assert_eq!(raw.draw().to_string(), want[0], "{line}");
                let (x, y) = (one.uniform_f32().to_bits(), two.uniform_f64().to_bits());
                assert_eq!(format!("{x:08x} {y:016x}"), want[1..].join(" "), "{line}");
            }
            for _ in 0..1500 {
                hash.add(one.uniform_f32().to_bits());
                let y = two.uniform_f64().to_bits();
                hash.add(y as u32);
                hash.add((y >> 32) as u32);
            }
            checked[0] += 1;
        } else {
            let eps = words[1].parse().expect("an eps");
            let steps = words[2].parse().expect("steps");
            for step in 0..steps {
                for left in 1..=512 {
                    hash.add(timestep_count(step, steps, left, eps) as u32);
                }
            }
            checked[1] += 1;
        }
        assert_eq!(&format!("{:016x}", hash.0), words.last().unwrap(), "{line}");
    }
    assert_eq!(checked, [5, 32]);
}

/// The lines of the sweep that another build of llama.cpp answers otherwise:
/// of `512 * steps` counts, how many part when `1 - q * (1 - eps)` is rounded
/// once. Measured with clang on an M5 Max and GCC 15.2 on Ubuntu 26.04, which
/// targets x86-64-v3; the golden is that of GCC 13.3 on 24.04, without FMA.
#[test]
fn a_fused_product_moves_these_transfer_counts() {
    let fused = |step: usize, steps: usize, left: usize, eps: f32| {
        let time = |step: usize| (-(step as f32 / steps as f32)).mul_add(1.0 - eps, 1.0);
        let last = step + 1 == steps;
        let share = if last {
            1.0
        } else {
            1.0 - time(step + 1) / time(step)
        };
        (left as f32 * share) as usize
    };
    let mut parted = Vec::new();
    for eps in [1e-3f32, 1e-2, 0.1, 0.5] {
        for steps in [1usize, 2, 3, 8, 20, 64, 128, 256] {
            let n = (0..steps)
                .flat_map(|step| (1..=512).map(move |left| (step, left)))
                .filter(|&(step, left)| {
                    timestep_count(step, steps, left, eps) != fused(step, steps, left, eps)
                })
                .count();
            if n > 0 {
                parted.push((eps, steps, n));
            }
        }
    }
    let want = [
        (1e-3, 256, 1),
        (1e-2, 3, 2),
        (1e-2, 8, 2),
        (1e-2, 64, 2),
        (1e-2, 128, 1),
        (1e-2, 256, 1),
        (0.1, 3, 73),
        (0.1, 8, 19),
        (0.1, 20, 22),
        (0.1, 64, 68),
        (0.1, 128, 34),
        (0.1, 256, 20),
    ];
    assert_eq!(parted, want);
}

#[test]
fn what_upstream_aborts_on_is_an_error() {
    let base = params(
        "steps=8,algorithm=4,temp=0,top_k=1,top_p=1,seed=1,gumbel=0,shift=0,mask=60,length=32,block=8",
    );
    let run = |change: &dyn Fn(&mut DiffusionParams), prompt: &[usize], logit: f32| {
        let mut p = base.clone();
        change(&mut p);
        let decode = |t: &[usize], out: &mut Vec<f32>| {
            *out = vec![logit; t.len() * VOCAB];
            Ok(())
        };
        generate::<DiffusionError>(&p, prompt, decode, |_, _| {})
    };
    assert!(run(&|_| {}, &[1], 0.0).is_ok());
    assert_eq!(run(&|_| {}, &[], 0.0), Err(DiffusionError::NoPrompt));
    assert_eq!(
        run(&|p| p.length = 1, &[1], 0.0),
        Err(DiffusionError::NoRoom {
            prompt: 1,
            length: 1
        })
    );
    assert_eq!(
        run(&|p| p.steps = 0, &[1], 0.0),
        Err(DiffusionError::NoSteps)
    );
    for block in [0, 7] {
        assert_eq!(
            run(
                &|p| p.schedule = Schedule::Block { length: block },
                &[1],
                0.0
            ),
            Err(DiffusionError::Blocks { length: 32, block })
        );
    }
    assert_eq!(
        run(&|p| p.steps = 9, &[1], 0.0),
        Err(DiffusionError::Steps {
            steps: 9,
            blocks: 4
        })
    );
    assert_eq!(
        run(&|p| p.top_k = 0, &[1], f32::NAN),
        Err(DiffusionError::NotFinite)
    );
    // One NaN of either sign, where top-k would leave it out or alone.
    for (nan, top_k) in [(f32::NAN, 1), (-f32::NAN, 1), (-f32::NAN, 40)] {
        let p = DiffusionParams {
            top_k,
            ..base.clone()
        };
        let decode = |t: &[usize], out: &mut Vec<f32>| {
            *out = vec![0.0; t.len() * VOCAB];
            out.iter_mut().skip(7).step_by(VOCAB).for_each(|l| *l = nan);
            Ok(())
        };
        let got = generate::<DiffusionError>(&p, &[1], decode, |_, _| {});
        assert_eq!(
            got,
            Err(DiffusionError::NotFinite),
            "{nan:?}, top-k {top_k}"
        );
    }
    for values in [0, 31 * VOCAB] {
        let decode = |_: &[usize], out: &mut Vec<f32>| {
            out.resize(values, 0.0);
            Ok(())
        };
        let short = generate::<DiffusionError>(&base, &[1], decode, |_, _| {});
        assert_eq!(short, Err(DiffusionError::Logits { values, length: 32 }));
    }
}
