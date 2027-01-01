//! A drafted run against an undrafted one, under every kind of grammar.
//!
//! The engine answers a row that is a function of the tokens in its
//! store and of nothing else, so a block's rows have the bits of single
//! steps by construction. A difference between the two runs is then a
//! fault in the round, and never the backend using another kernel for a
//! batch (ADR 0009, #905). And a row left over from a rejected draft
//! changes every later one.

use std::sync::Arc;

use frink_models::grammar::{Grammar, LazyTriggers};
use frink_models::sampling::reasoning_budget::ReasoningBudgetPlan;
use frink_models::sampling::SamplingParams;
use frink_models::tokenizer::StopTokens;

use super::{sample_until_stop, DecodeEngine};
use crate::generate::{DecodeError, FinishReason, GenerationParams};
use crate::grammar_request::GrammarType;

const PIECES: [&str; 10] = [
    "a", "b", "{", "}", "<call>", "<think>", "</think>", "\n", "x", "<eos>",
];
const CLOSE_BRACE: usize = 3;
const CALL: usize = 4;
const OPEN_THOUGHT: usize = 5;
const CLOSE_THOUGHT: usize = 6;
const EOS: usize = 9;

fn mix(mut h: u64) -> u64 {
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

fn row_after(seed: u64, fed: &[usize]) -> Vec<f32> {
    let h = fed
        .iter()
        .fold(mix(seed), |h, &t| mix(h ^ (t as u64 + 1)).wrapping_add(1));
    (0..PIECES.len())
        .map(|i| (mix(h ^ ((i as u64 + 1) << 40)) % 4096) as f32 / 1024.0)
        .collect()
}

/// One verified block: how much of the answer preceded it, its length,
/// and how many of its drafts the sampler agreed with.
struct Round {
    at: usize,
    drafted: usize,
    accepted: usize,
}

struct Hashed {
    seed: u64,
    fed: Vec<usize>,
    /// What the drafter copies from: the undrafted answer. Empty for a
    /// run without a drafter.
    answer: Vec<usize>,
    draws: u64,
    rounds: Vec<Round>,
}

impl DecodeEngine for Hashed {
    fn step(&mut self, token: usize, pos: usize) -> Result<Vec<f32>, DecodeError> {
        assert_eq!(pos, self.fed.len(), "fed at the wrong position");
        self.fed.push(token);
        Ok(row_after(self.seed, &self.fed))
    }

    /// The right continuation, cut at a random length and most often
    /// with one token wrong.
    fn draft(
        &mut self,
        _prompt: &[usize],
        history: &[usize],
        max: usize,
    ) -> Result<Vec<usize>, DecodeError> {
        if self.answer.is_empty() {
            return Ok(Vec::new());
        }
        self.draws += 1;
        let r = mix(self.seed ^ (self.draws << 20));
        let len = 1 + (r % max as u64) as usize;
        let wrong = ((r >> 16) % (max as u64 + 2)) as usize;
        let other = ((r >> 32) % PIECES.len() as u64) as usize;
        self.rounds.push(Round {
            at: history.len(),
            drafted: len,
            accepted: 0,
        });
        Ok((0..len)
            .map(|i| match self.answer.get(history.len() + i) {
                Some(&t) if i != wrong => t,
                _ => other,
            })
            .collect())
    }

    fn batch(&mut self, tokens: &[usize], pos: usize) -> Option<Vec<Vec<f32>>> {
        let fed = tokens.iter().enumerate();
        fed.map(|(i, &t)| self.step(t, pos + i).ok()).collect()
    }

    fn truncate(&mut self, pos: usize) {
        assert!(pos < self.fed.len(), "nothing to roll back");
        self.fed.truncate(pos);
    }

    fn observe(&mut self, accepted: usize, drafted: usize) {
        let round = self.rounds.last_mut().expect("a round was drafted");
        assert_eq!(drafted, round.drafted);
        round.accepted = accepted;
    }
}

/// Everything a caller can see of a run, and the store it leaves.
#[derive(Debug, PartialEq)]
struct Outcome {
    /// Finish reason, ids, final logits, per-token distributions; or
    /// the error.
    result: Result<(FinishReason, Vec<usize>, Vec<f32>, super::PerTokenProbs), String>,
    text: String,
    fed: Vec<usize>,
}

fn run(
    params: &GenerationParams,
    stops: &StopTokens,
    seed: u64,
    answer: &[usize],
) -> (Outcome, Vec<Round>) {
    let mut engine = Hashed {
        seed,
        fed: Vec::new(),
        answer: answer.to_vec(),
        draws: 0,
        rounds: Vec::new(),
    };
    let mut text = String::new();
    let result = sample_until_stop(
        row_after(seed, &[]),
        0,
        &[],
        stops,
        params,
        |ids| ids.iter().flat_map(|&i| PIECES[i].bytes()).collect(),
        &mut engine,
        |s| text.push_str(s),
        &|id| PIECES[id].to_string(),
        5,
    )
    .map_err(|e| e.to_string());
    (
        Outcome {
            result,
            text,
            fed: engine.fed,
        },
        engine.rounds,
    )
}

fn base(temperature: f32, seed: u64) -> GenerationParams {
    GenerationParams {
        priority: None,
        cache_salt: None,
        prompt_logprobs: None,
        reports: crate::token_probs::Reports::AfterSamplers,
        n: 1,
        interleave_choices: false,
        logit_bias: crate::logit_bias::LogitBias::default(),
        keep_special_tokens: false,
        control_text: Default::default(),
        truncate_prompt_tokens: None,
        token_mask: crate::token_mask::TokenMask::default(),
        reasoning: None,
        max_tokens: 24,
        sampling: SamplingParams {
            temperature,
            ..SamplingParams::default()
        },
        seed,
        stop: Vec::new(),
        stop_token_ids: Vec::new(),
        grammar: None,
        grammar_type: GrammarType::User,
        cancel: None,
        serving: None,
        live: None,
        ignore_eos: false,
        reasoning_budget: crate::reasoning_budget::ReasoningBudget::Unrestricted,
        lora: None,
    }
}

fn eager(src: &str) -> Grammar {
    Grammar::from_str_with_root(src, "root").expect("parses")
}

/// One or more calls, and nothing after them.
fn call_grammar(mandatory: bool) -> Grammar {
    let triggers = LazyTriggers::new().with_word("<call>").expect("compiles");
    eager(r#"root ::= ("<call>{" [ab]* "}")+"#)
        .into_lazy(if mandatory {
            triggers.mandatory()
        } else {
            triggers
        })
        .expect("has a trigger")
}

fn thinking(mut p: GenerationParams, budget: u32) -> GenerationParams {
    p.reasoning_budget = crate::reasoning_budget::ReasoningBudget::Armed(
        Arc::new(ReasoningBudgetPlan {
            start_seqs: vec![vec![OPEN_THOUGHT]],
            // The call opener ends a thought too, and is replayed into
            // the grammar it triggers.
            end_seqs: vec![vec![CLOSE_THOUGHT], vec![CALL]],
            forced: vec![CLOSE_THOUGHT],
            budget,
            prefill: vec![OPEN_THOUGHT],
        }),
        None,
    );
    p
}

fn cases(p: &GenerationParams) -> Vec<(&'static str, GenerationParams)> {
    let with = |g: Grammar, kind: GrammarType| GenerationParams {
        grammar: Some(Arc::new(g)),
        grammar_type: kind,
        ..p.clone()
    };
    let object = || eager(r#"root ::= "{" [ab]* "}""#);
    vec![
        ("no grammar", p.clone()),
        (
            "auto call",
            with(call_grammar(false), GrammarType::ToolCalls),
        ),
        (
            "forced call",
            with(call_grammar(true), GrammarType::ToolCalls),
        ),
        // Qwen3-Coder's shape: not lazy, the free text in the grammar, and
        // not held back by a thought, which the call's opener ends.
        (
            "scanned call after a thought",
            thinking(
                with(
                    eager(
                        r#"root ::= | [<] open | [^<] root
open ::= | "call>" rest | [<] open | [^<c] root
rest ::= "{" [ab]* "}" ("<call>{" [ab]* "}")*"#,
                    ),
                    GrammarType::ToolCalls,
                ),
                4,
            ),
        ),
        (
            "auto call after a thought",
            thinking(with(call_grammar(false), GrammarType::ToolCalls), 4),
        ),
        (
            "response format after a thought",
            thinking(with(object(), GrammarType::OutputFormat), 4),
        ),
        ("the caller's grammar", with(object(), GrammarType::User)),
        (
            "a grammar that gets stuck",
            with(eager(r#"root ::= [ab] [ab] [ab] "z""#), GrammarType::User),
        ),
        (
            "a stop string before it gets stuck",
            GenerationParams {
                stop: vec!["ab".into(), "ba".into()],
                ..with(eager(r#"root ::= [ab] [ab] [ab] "z""#), GrammarType::User)
            },
        ),
    ]
}

/// Drafting changes nothing a caller can see: the ids, the text, the
/// finish reason or error, the logprobs, the final logits and the rows
/// left in the store, with and without an end-of-turn token, greedy and
/// sampled.
///
/// The counters hold the test to the places where a grammar's state
/// moves inside a block, which is where it could go wrong.
#[test]
fn drafting_changes_nothing_under_any_grammar() {
    let (mut trigger, mut rejected_in_call, mut ended, mut thought, mut stuck) = (0, 0, 0, 0, 0);
    for seed in 0..400u64 {
        for temperature in [0.0, 1.0] {
            for stops in [StopTokens::from_eos(Some(EOS)), StopTokens::default()] {
                for (label, params) in cases(&base(temperature, seed)) {
                    let (plain, none) = run(&params, &stops, seed, &[]);
                    assert!(none.is_empty());
                    // The drafter needs an answer to copy; after an
                    // error, the tokens the store was fed are it.
                    let answer = match &plain.result {
                        Ok((_, ids, _, _)) => ids.clone(),
                        Err(_) => plain.fed.clone(),
                    };
                    if answer.is_empty() {
                        continue;
                    }
                    let (drafted, rounds) = run(&params, &stops, seed, &answer);
                    // An error leaves no store anyone reads.
                    if plain.result.is_err() {
                        assert_eq!(drafted.result, plain.result, "{label}, seed {seed}");
                        assert_eq!(drafted.text, plain.text, "{label}, seed {seed}");
                        stuck += usize::from(rounds.iter().any(|r| r.accepted > 0));
                        continue;
                    }
                    assert_eq!(drafted, plain, "{label}, seed {seed}, t {temperature}");

                    let finished = matches!(plain.result, Ok((FinishReason::Stop, ..)));
                    for r in &rounds {
                        let agreed = &answer[r.at..(r.at + r.accepted).min(answer.len())];
                        let inside = |t| agreed.iter().rev().skip(1).any(|&a| a == t);
                        let called = label.contains("call") && inside(CALL);
                        trigger += usize::from(called);
                        thought += usize::from(label.contains("thought") && inside(CLOSE_THOUGHT));
                        let before = &answer[..(r.at + r.accepted).min(answer.len())];
                        let open = before.iter().rposition(|&t| t == CALL)
                            > before.iter().rposition(|&t| t == CLOSE_BRACE);
                        rejected_in_call +=
                            usize::from(label.contains("call") && open && r.accepted < r.drafted);
                        ended += usize::from(
                            params.grammar.is_some()
                                && finished
                                && r.accepted > 0
                                && r.at + r.accepted == answer.len()
                                && r.accepted < r.drafted,
                        );
                    }
                }
            }
        }
    }
    println!(
        "trigger {trigger}, rejected in a call {rejected_in_call}, ended {ended}, thought \
         {thought}, stuck {stuck}"
    );
    for (what, n) in [
        ("a trigger inside a block", trigger),
        ("a draft rejected inside a call", rejected_in_call),
        ("a grammar that ended inside a block", ended),
        ("a thought that closed inside a block", thought),
        ("a grammar that got stuck after a block", stuck),
    ] {
        assert!(n > 20, "{what} came up {n} times, so it is not tested");
    }
}

/// A round commits the drafts the sampler agrees with and one token
/// more, for one verify forward and one step.
#[test]
fn a_right_draft_earns_one_extra_token() {
    let mut p = base(0.0, 3);
    p.max_tokens = 6;
    let stops = StopTokens::default();
    let (plain, _) = run(&p, &stops, 3, &[]);
    let Ok((_, ids, _, _)) = &plain.result else {
        panic!("no grammar, no error")
    };
    let mut engine = Hashed {
        seed: 3,
        fed: Vec::new(),
        answer: Vec::new(),
        draws: 0,
        rounds: vec![Round {
            at: 0,
            drafted: 3,
            accepted: 0,
        }],
    };
    let ctx = crate::choice_stream::StepContext {
        params: &p,
        prompt_ids: &[],
        stop_tokens: &stops,
        decode_token: &|id| PIECES[id].to_string(),
    };
    struct Fixed<'a>(&'a mut Hashed, Vec<usize>);
    impl DecodeEngine for Fixed<'_> {
        fn step(&mut self, t: usize, pos: usize) -> Result<Vec<f32>, DecodeError> {
            self.0.step(t, pos)
        }
        fn draft(&mut self, _: &[usize], _: &[usize], _: usize) -> Result<Vec<usize>, DecodeError> {
            Ok(self.1.clone())
        }
        fn batch(&mut self, t: &[usize], pos: usize) -> Option<Vec<Vec<f32>>> {
            self.0.batch(t, pos)
        }
        fn truncate(&mut self, pos: usize) {
            self.0.truncate(pos)
        }
        fn observe(&mut self, accepted: usize, drafted: usize) {
            self.0.observe(accepted, drafted)
        }
    }
    let mut choice = crate::choice_stream::ChoiceStream::new(row_after(3, &[]), 0, &p);
    let drafted = super::speculate(
        &mut choice,
        &ctx,
        &mut Fixed(&mut engine, ids[..3].to_vec()),
        &mut |ids: &[usize]| ids.iter().flat_map(|&i| PIECES[i].bytes()).collect(),
        &mut |_: &str| {},
        3,
    )
    .expect("no grammar, no error");
    assert!(drafted);
    assert_eq!(
        choice.answer.generated_ids,
        ids[..4],
        "three drafts and one more"
    );
    assert_eq!(engine.rounds[0].accepted, 3);
    assert_eq!(engine.fed, ids[..4]);
}
