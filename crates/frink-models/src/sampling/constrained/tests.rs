use super::*;
use crate::grammar::Grammar;
use serde_json::Value;
use std::cell::Cell;
use std::collections::BTreeMap;

const PIECES: &[&str] = &["a", "b", "c", "ab", "", "</s>"];
const EOG: usize = 5;

fn grammar(src: &str, accepted: &[usize]) -> GrammarSampler {
    let parsed = Grammar::from_str_with_root(src, "root").unwrap();
    let mut g = GrammarSampler::new(
        parsed,
        PIECES.len(),
        |id| PIECES[id].as_bytes().to_vec(),
        |id| id == EOG,
    );
    for &t in accepted {
        g.accept(t).unwrap();
    }
    g
}

fn at(temperature: f32) -> SamplingParams {
    SamplingParams {
        temperature,
        ..SamplingParams::default()
    }
}

fn none() -> PenaltyWindow<'static> {
    PenaltyWindow::new(&[], &[])
}

/// A constraint that counts how often each question is asked.
struct Counted<'a> {
    inner: &'a GrammarSampler,
    admits: Cell<usize>,
    masks: Cell<usize>,
}

impl<'a> Counted<'a> {
    fn new(inner: &'a GrammarSampler) -> Self {
        Counted {
            inner,
            admits: Cell::new(0),
            masks: Cell::new(0),
        }
    }
}

impl Constraint for Counted<'_> {
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }
    fn admits(&self, token: usize) -> Result<bool, ConstraintError> {
        self.admits.set(self.admits.get() + 1);
        self.inner.admits(token)
    }
    fn mask(&self, scores: &mut [f32]) -> Result<MaskOutcome, ConstraintError> {
        self.masks.set(self.masks.get() + 1);
        self.inner.mask_logits(scores)
    }
}

/// An allowed first choice never masks the vocabulary, and a refused one
/// masks it once.
#[test]
fn the_vocabulary_is_masked_only_after_a_refusal() {
    let g = grammar(r#"root ::= "a""#, &[]);
    for (logits, masks) in [
        ([9.0, 1.0, 0.0, 0.0, 0.0, 0.0], 0),
        ([1.0, 9.0, 0.0, 0.0, 0.0, 0.0], 1),
    ] {
        let counted = Counted::new(&g);
        let draw = Sampler::new(1)
            .sample_constrained(&logits, &at(0.0), none(), &mut |_| {}, &counted, false)
            .unwrap();
        assert_eq!(draw, Draw::Token { id: 0, probs: None });
        assert_eq!((counted.admits.get(), counted.masks.get()), (1, masks));
    }
}

/// `dist` draws once for each run of the chain, and so does XTC while it
/// can fire, so a refusal leaves the stream twice as far along.
#[test]
fn a_refusal_advances_the_random_stream_twice() {
    let xtc = SamplingParams {
        xtc_probability: 0.5,
        xtc_threshold: 0.1,
        ..at(1.0)
    };
    let g = grammar(r#"root ::= "a""#, &[]);
    for (params, per_run) in [(at(1.0), 1), (xtc, 2)] {
        for (first, runs) in [(0, 1), (1, 2)] {
            let mut logits = [-50.0; PIECES.len()];
            logits[first] = 50.0;
            let mut sampler = Sampler::new(5);
            sampler
                .sample_constrained(&logits, &params, none(), &mut |_| {}, &g, false)
                .unwrap();
            let mut by_hand = Sampler::new(5);
            for _ in 0..per_run * runs {
                by_hand.uniform();
            }
            assert_eq!(sampler.uniform(), by_hand.uniform(), "{per_run} x {runs}");
        }
    }
}

/// The other masks run before both draws: a banned token is neither the
/// first choice nor what a refusal falls back to.
#[test]
fn the_masks_before_the_draw_hold_for_both_draws() {
    let g = grammar(r#"root ::= "a" | "c""#, &[]);
    // b is refused by the grammar, a by the ban.
    let logits = [5.0, 9.0, 1.0, 0.0, 0.0, 0.0];
    let draw = Sampler::new(1)
        .sample_constrained(
            &logits,
            &at(0.0),
            none(),
            &mut |s| s[0] = f32::NEG_INFINITY,
            &g,
            false,
        )
        .unwrap();
    assert_eq!(draw, Draw::Token { id: 2, probs: None });
}

/// A bias, then a penalty, on both draws: the first choice, and the one
/// after the grammar refused it. Token 1 wins only in that order:
/// `(-1 + 2) / 2` is above token 0's 0.3 and `-1 * 2 + 2` is below it.
///
/// Sabotage: penalties before the bias in `chain_input`; red.
#[test]
fn the_bias_is_before_the_penalties_on_both_draws() {
    let params = SamplingParams {
        repetition_penalty: 2.0,
        logit_bias: vec![crate::sampling::logit_bias_arg::parse_entry("1+2").unwrap()],
        ..at(0.0)
    };
    let g = grammar(r#"root ::= "a" | "b""#, &[]);
    for refused_first in [-9.0, 9.0] {
        let logits = [0.3, -1.0, refused_first, -9.0, -9.0, -9.0];
        let window = PenaltyWindow::new(&[1], &[]);
        let draw = Sampler::new(1)
            .sample_constrained(&logits, &params, window, &mut |_| {}, &g, false)
            .unwrap();
        assert_eq!(draw, Draw::Token { id: 1, probs: None });
    }
}

/// With nothing left to draw, the answer is the grammar's: finished, or
/// stuck. Both when the masks before the draw took everything and when
/// the grammar did.
#[test]
fn nothing_left_is_complete_or_an_error() {
    let mut everything = |s: &mut [f32]| s.fill(f32::NEG_INFINITY);
    let mut no_eog = |s: &mut [f32]| s[EOG] = f32::NEG_INFINITY;
    let logits = [1.0; PIECES.len()];
    let done = grammar(r#"root ::= "a""#, &[0]);
    let stuck = grammar(r#"root ::= "a" "z""#, &[0]);
    // A token the grammar would admit, were it not banned.
    let open = grammar(r#"root ::= [abc]+"#, &[]);
    let masks: [crate::sampling::LogitMask<'_>; 2] = [&mut everything, &mut no_eog];
    for before in masks {
        for temperature in [0.0, 1.0] {
            let mut draw = |g: &GrammarSampler| {
                Sampler::new(3).sample_constrained(
                    &logits,
                    &at(temperature),
                    none(),
                    &mut *before,
                    g,
                    false,
                )
            };
            assert_eq!(draw(&done).unwrap(), Draw::Complete);
            assert!(matches!(
                draw(&stuck),
                Err(DrawError::Constraint(ConstraintError::NoAllowedToken {
                    accepted: 1
                }))
            ));
        }
    }
    assert!(matches!(
        Sampler::new(3).sample_constrained(
            &logits,
            &at(1.0),
            none(),
            &mut everything,
            &open,
            false
        ),
        Err(DrawError::Constraint(ConstraintError::NoAllowedToken {
            accepted: 0
        }))
    ));
    assert!(matches!(
        Sampler::new(3).sample_constrained(&[2.0], &at(0.0), none(), &mut |_| {}, &open, false),
        Err(DrawError::Constraint(ConstraintError::VocabMismatch {
            got: 1,
            ..
        }))
    ));
}

/// The grammars and positions the two tests below walk.
fn positions() -> Vec<GrammarSampler> {
    let lazy = |mandatory: bool| {
        let triggers = crate::grammar::LazyTriggers::new().with_word("b").unwrap();
        let triggers = if mandatory {
            triggers.mandatory()
        } else {
            triggers
        };
        let parsed = Grammar::from_str_with_root(r#"root ::= "b" "a""#, "root")
            .unwrap()
            .into_lazy(triggers)
            .unwrap();
        GrammarSampler::new(
            parsed,
            PIECES.len(),
            |id| PIECES[id].as_bytes().to_vec(),
            |id| id == EOG,
        )
    };
    vec![
        grammar(r#"root ::= "a" "b" | "c""#, &[]),
        grammar(r#"root ::= "a" "b" | "c""#, &[0]),
        grammar(r#"root ::= "a" "b"? "#, &[0]),
        grammar(r#"root ::= [a-c]+"#, &[3]),
        grammar(r#"root ::= "a""#, &[0]),
        lazy(false),
        lazy(true),
    ]
}

/// [`Constraint`]'s contract: one token's answer is what the mask leaves
/// of it.
#[test]
fn one_token_is_admitted_exactly_when_the_mask_keeps_it() {
    for (i, g) in positions().iter().enumerate() {
        let mut scores = vec![0.0; PIECES.len()];
        g.mask_logits(&mut scores).unwrap();
        for (id, score) in scores.iter().enumerate() {
            let kept = *score != f32::NEG_INFINITY;
            assert_eq!(g.admits(id).unwrap(), kept, "position {i}, token {id}");
        }
    }
}

/// At temperature 0 the order cannot change the token, ties included:
/// every logit here is one of three values, so most steps tie.
#[test]
fn at_temperature_zero_the_token_is_the_one_masking_first_gives() {
    let mut rng = Sampler::new(11);
    let (mut stood, mut tied_after_refusal) = (0, 0);
    for g in positions() {
        for _ in 0..500 {
            let logits: Vec<f32> = PIECES
                .iter()
                .map(|_| (rng.uniform() * 3.0).floor())
                .collect();
            let counted = Counted::new(&g);
            let mut masked = logits.clone();
            let outcome = g.mask_logits(&mut masked).unwrap();
            let got = Sampler::new(1)
                .sample_constrained(&logits, &at(0.0), none(), &mut |_| {}, &counted, false)
                .unwrap();
            let want = match outcome {
                MaskOutcome::Complete => Draw::Complete,
                MaskOutcome::Allowed => Draw::Token {
                    id: Sampler::new(1).sample(&masked, &at(0.0), none()).unwrap(),
                    probs: None,
                },
            };
            assert_eq!(got, want, "{logits:?}");
            let top = masked.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let ties = masked.iter().filter(|s| **s == top).count();
            stood += usize::from(counted.masks.get() == 0);
            tied_after_refusal += usize::from(counted.masks.get() == 1 && ties > 1);
        }
    }
    assert!(stood > 100 && tied_after_refusal > 100);
}

type Candidates = Vec<(usize, f32)>;

/// libllama's own draws (`tools/oracle/grammar_draw.cpp`): the same
/// tokens, each from the same candidates with the same probabilities, as
/// often. The random streams differ, so the sets of outcomes are compared
/// over many seeds.
#[test]
fn draws_match_libllama() {
    let read = |text: &str| serde_json::from_str::<Value>(text).unwrap();
    let cases = read(include_str!("../../../tests/llama_draws/cases.json"));
    let golden = read(include_str!("../../../tests/llama_draws/golden.json"));
    let pieces: Vec<&str> = golden["pieces"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p.as_str().unwrap())
        .collect();
    let eog = golden["eog"].as_array().unwrap();
    let cases = cases["cases"].as_array().unwrap();
    let answers = golden["cases"].as_array().unwrap();
    assert_eq!(cases.len(), answers.len());

    for (case, answer) in cases.iter().zip(answers) {
        let name = case["name"].as_str().unwrap();
        assert_eq!(answer["name"], name);
        let number = |key: &str, default: f64| case[key].as_f64().unwrap_or(default) as f32;
        let params = SamplingParams {
            temperature: number("temperature", 1.0),
            top_k: number("top_k", 0.0) as usize,
            top_p: number("top_p", 1.0),
            min_p: number("min_p", 0.0),
            ..SamplingParams::default()
        };
        let mut logits = vec![number("rest", 0.0); pieces.len()];
        for pair in case["logits"].as_array().unwrap() {
            logits[pair[0].as_u64().unwrap() as usize] = pair[1].as_f64().unwrap() as f32;
        }
        let src = case["grammar"].as_str().unwrap();
        let mut g = GrammarSampler::new(
            Grammar::from_str_with_root(src, "root").unwrap(),
            pieces.len(),
            |id| pieces[id].as_bytes().to_vec(),
            |id| eog.contains(&Value::from(id)),
        );
        for t in case["accepted"].as_array().unwrap() {
            g.accept(t.as_u64().unwrap() as usize).unwrap();
        }

        const SEEDS: u64 = 4000;
        let mut ours: Vec<(usize, Candidates, f64)> = Vec::new();
        for seed in 1..=SEEDS {
            let draw = Sampler::new(seed)
                .sample_constrained(&logits, &params, none(), &mut |_| {}, &g, true)
                .unwrap();
            let Draw::Token { id, probs } = draw else {
                panic!("{name}: complete");
            };
            // Upstream's greedy sampler computes no probabilities.
            let candidates: Candidates = if params.temperature > 0.0 {
                let probs = probs.unwrap().into_iter().enumerate();
                probs.filter(|(_, p)| *p > 0.0).collect()
            } else {
                Vec::new()
            };
            let one = 1.0 / SEEDS as f64;
            match ours.iter_mut().find(|o| o.0 == id && o.1 == candidates) {
                Some(o) => o.2 += one,
                None => ours.push((id, candidates, one)),
            }
        }

        let ids = |c: &Candidates| c.iter().map(|(id, _)| *id).collect::<Vec<_>>();
        let mut ours: BTreeMap<_, _> = ours
            .into_iter()
            .map(|(id, c, f)| ((id, ids(&c)), (c, f)))
            .collect();
        for outcome in answer["outcomes"].as_array().unwrap() {
            let theirs: Candidates = outcome["candidates"]
                .as_array()
                .unwrap()
                .iter()
                .map(|c| {
                    (
                        c[0].as_u64().unwrap() as usize,
                        c[1].as_f64().unwrap() as f32,
                    )
                })
                .collect();
            let key = (outcome["token"].as_u64().unwrap() as usize, ids(&theirs));
            let (candidates, freq) = ours
                .remove(&key)
                .unwrap_or_else(|| panic!("{name}: never drew {key:?}"));
            for (a, b) in candidates.iter().zip(&theirs) {
                assert!((a.1 - b.1).abs() < 1e-6, "{name}: {a:?} / {b:?}");
            }
            // Two samples of 4000: five standard deviations are 0.056.
            let their_freq = outcome["freq"].as_f64().unwrap();
            assert!(
                (freq - their_freq).abs() < 0.056,
                "{name}: {key:?} {freq} / {their_freq}"
            );
        }
        assert!(ours.is_empty(), "{name}: only here: {ours:?}");
    }
}

/// The model's fault is named as the model's, not as a grammar that allows
/// nothing.
///
/// Sabotage: drop the check from `Sampler::sample_inner`; red.
#[test]
fn an_unusable_row_is_not_the_constraints_fault() {
    struct Anything;
    impl Constraint for Anything {
        fn vocab_size(&self) -> usize {
            3
        }
        fn admits(&self, _: usize) -> Result<bool, ConstraintError> {
            Ok(true)
        }
        fn mask(&self, _: &mut [f32]) -> Result<MaskOutcome, ConstraintError> {
            Ok(MaskOutcome::Allowed)
        }
    }
    for bad in [[0.0, f32::INFINITY, 1.0], [f32::NEG_INFINITY; 3]] {
        let drawn = Sampler::new(1).sample_constrained(
            &bad,
            &SamplingParams::default(),
            PenaltyWindow::new(&[1], &[]),
            &mut |_| {},
            &Anything,
            false,
        );
        assert!(matches!(drawn, Err(DrawError::Row(_))), "{drawn:?}");
    }
}
