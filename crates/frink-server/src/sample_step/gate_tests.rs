//! The reasoning block and the sampler: the budget that bounds it, and
//! the constraints that wait for it to close (`super::gate`, #680).

use std::sync::Arc;

use frink_models::grammar::Grammar;
use frink_models::grammar_sampler::GrammarSampler;
use frink_models::sampling::constrained::Constraint;
use frink_models::sampling::reasoning_budget::BudgetState;
use frink_models::tokenizer::StopTokens;

use super::tests::{params, step, token};
use super::*;
use crate::grammar_request::GrammarType;

/// A five-token vocabulary with an opener and a closer, for the
/// budget tests: 0..=2 are words, 3 opens the block, 4 closes it.
fn think_vocab(id: usize) -> String {
    match id {
        3 => "<think>".to_string(),
        4 => "</think>".to_string(),
        other => format!("w{other}"),
    }
}
const OPEN: usize = 3;
const CLOSE: usize = 4;

fn with_budget(mut p: GenerationParams, budget: u32, prefill: &[usize]) -> GenerationParams {
    use frink_models::sampling::reasoning_budget::ReasoningBudgetPlan;
    p.reasoning_budget = crate::reasoning_budget::ReasoningBudget::Armed(
        Arc::new(ReasoningBudgetPlan {
            start_seqs: vec![vec![OPEN]],
            end_seqs: vec![vec![CLOSE]],
            forced: vec![CLOSE],
            budget,
            prefill: prefill.to_vec(),
        }),
        None,
    );
    p
}

/// `reasoning_end` while the block is open: the next draw is the closer,
/// the least likely token, and the model has the word again after it. One
/// that came before the block opened is spent and does not end it.
#[test]
fn a_thought_asked_to_end_closes_at_the_next_draw() {
    let opener_first = vec![1.0, 5.0, 0.5, 9.0, -9.0];
    let words = vec![1.0, 5.0, 0.5, 0.2, -9.0];
    let registry = Arc::new(crate::cancel::CancelRegistry::new());
    let (cancel, _guard) = registry.register("a");
    cancel.allow_thought_control();
    let mut p = with_budget(params(0.0), 1000, &[]);
    p.cancel = Some(cancel);
    let mut state = SampleState::new(7);
    let stops = StopTokens::default();
    let mut out = Vec::new();
    let mut draw = |logits: &[f32]| {
        out.push(token(
            step(&mut state, logits, &p, &out, &stops, &think_vocab).expect("draws"),
        ));
        *out.last().expect("one")
    };
    registry.end_thought("a");
    assert_eq!(draw(&opener_first), OPEN);
    assert_eq!([draw(&words), draw(&words)], [1, 1]);
    registry.end_thought("a");
    assert_eq!([draw(&words), draw(&words)], [CLOSE, 1]);
}

/// The whole hook under a budget, at temperature 0 with the closer
/// the LEAST likely token every step: the model opens the block,
/// spends its budget on its own argmax, and the next draw is the
/// closer whatever the logits say. Then the mask is gone and the
/// argmax is back. This is the property both decode loops get by
/// calling here: a loop that kept its own `Sampler` would think
/// forever.
#[test]
fn the_budget_forces_the_closer_after_n_tokens_of_thought_on_both_loops_path() {
    use frink_models::sampling::reasoning_budget::BudgetState;
    // Argmax is the opener first, then word 1 forever; the closer
    // is always last.
    let opener_first = vec![1.0, 5.0, 0.5, 9.0, -9.0];
    let words = vec![1.0, 5.0, 0.5, 0.2, -9.0];
    let p = with_budget(params(0.0), 2, &[]);
    let mut state = SampleState::new(7);
    let stops = StopTokens::default();
    let mut out = Vec::new();
    let mut draw = |state: &mut SampleState, logits: &[f32]| {
        let id = token(step(state, logits, &p, &out, &stops, &think_vocab).expect("draws"));
        out.push(id);
        id
    };
    assert_eq!(draw(&mut state, &opener_first), OPEN);
    assert_eq!(state.budget_state(), Some(BudgetState::Counting));
    assert_eq!(draw(&mut state, &words), 1, "first of two");
    assert_eq!(
        draw(&mut state, &words),
        1,
        "second of two, still the model's own"
    );
    assert_eq!(state.budget_state(), Some(BudgetState::Forcing));
    assert_eq!(
        draw(&mut state, &words),
        CLOSE,
        "the least likely token, forced over the argmax"
    );
    assert_eq!(state.budget_state(), Some(BudgetState::Done));
    assert_eq!(draw(&mut state, &words), 1, "the answer is unconstrained");
}

/// Sampled rather than greedy, and the budget still lands: the
/// mask leaves one finite logit, so the draw has one candidate.
#[test]
fn the_forced_closer_survives_sampling_at_temperature_one() {
    let words = vec![1.0, 5.0, 0.5, 0.2, -9.0];
    for seed in 0..8u64 {
        let p = with_budget(params(1.0), 0, &[OPEN]);
        let mut state = SampleState::new(seed);
        let chosen = token(
            step(
                &mut state,
                &words,
                &p,
                &[],
                &StopTokens::default(),
                &think_vocab,
            )
            .expect("draws"),
        );
        assert_eq!(chosen, CLOSE, "seed {seed}");
    }
}

/// A budget nobody tokenized is a refusal at the sampler, not a
/// thought served unbounded: the seam that arms it was skipped.
#[test]
fn a_requested_budget_that_was_never_armed_is_an_error_not_a_passthrough() {
    let mut p = params(0.0);
    p.reasoning_budget = crate::reasoning_budget::ReasoningBudget::Requested(5, None);
    let mut state = SampleState::new(7);
    let err = step(
        &mut state,
        &[1.0, 5.0, 0.5, 0.2, -9.0],
        &p,
        &[],
        &StopTokens::default(),
        &think_vocab,
    )
    .expect_err("unresolved");
    assert!(matches!(err, DecodeError::ReasoningBudget { .. }), "{err}");
}

/// The vocabulary for the gate tests, on the same opener and closer ids
/// as [`think_vocab`]: a two-token JSON object, a word, whitespace, a
/// tool-call opener and an end-of-generation token.
fn gate_vocab(id: usize) -> String {
    match id {
        LBRACE => "{".to_string(),
        RBRACE => "}".to_string(),
        WORD => "hmm".to_string(),
        OPEN => "<think>".to_string(),
        CLOSE => "</think>".to_string(),
        GAP => "\n\n".to_string(),
        CALL => "<tool_call>".to_string(),
        _ => "</s>".to_string(),
    }
}
const LBRACE: usize = 0;
const RBRACE: usize = 1;
const WORD: usize = 2;
const GAP: usize = 5;
const CALL: usize = 6;
const EOG: usize = 7;
const GATE_VOCAB: usize = 8;

/// llama.cpp's unrestricted budget, the tracker a constraint arms.
const TRACKER: u32 = i32::MAX as u32;

/// Logits that rank `order` first to last, everything else below.
fn favour(order: &[usize]) -> Vec<f32> {
    let mut logits = vec![-5.0; GATE_VOCAB];
    for (rank, &id) in order.iter().enumerate() {
        logits[id] = 10.0 - rank as f32;
    }
    logits
}

/// A greedy generation under `p`, drawing one token per call and
/// keeping the history `sample_next` reads.
struct Run {
    p: GenerationParams,
    state: SampleState,
    out: Vec<usize>,
}

impl Run {
    fn new(p: GenerationParams) -> Self {
        Self {
            state: SampleState::new(p.seed),
            p,
            out: Vec::new(),
        }
    }

    fn draw(&mut self, order: &[usize]) -> usize {
        let id = token(
            step(
                &mut self.state,
                &favour(order),
                &self.p,
                &self.out,
                &StopTokens::from_eos(Some(EOG)),
                &gate_vocab,
            )
            .expect("draws"),
        );
        self.out.push(id);
        id
    }

    fn block(&self) -> Option<BudgetState> {
        self.state.budget_state()
    }

    fn awaiting_trigger(&self) -> Option<bool> {
        self.state
            .grammar
            .as_ref()
            .map(GrammarSampler::is_awaiting_trigger)
    }
}

/// `p` with a block tracker: the opener and closer above, the closer as
/// the only end sequence unless `tool_ends` adds the tool-call opener.
fn tracked(mut p: GenerationParams, prefill: &[usize], tool_ends: bool) -> GenerationParams {
    use frink_models::sampling::reasoning_budget::ReasoningBudgetPlan;
    let mut end_seqs = vec![vec![CLOSE]];
    if tool_ends {
        end_seqs.push(vec![CALL]);
    }
    p.reasoning_budget = crate::reasoning_budget::ReasoningBudget::Armed(
        Arc::new(ReasoningBudgetPlan {
            start_seqs: vec![vec![OPEN]],
            end_seqs,
            forced: vec![CLOSE],
            budget: TRACKER,
            prefill: prefill.to_vec(),
        }),
        None,
    );
    p
}

fn object_grammar(mut p: GenerationParams, kind: GrammarType) -> GenerationParams {
    p.grammar = Some(Arc::new(
        Grammar::from_str_with_root(r#"root ::= "{" "}""#, "root").expect("parses"),
    ));
    p.grammar_type = kind;
    p
}

fn forced_call_grammar(mut p: GenerationParams) -> GenerationParams {
    use frink_models::grammar::LazyTriggers;
    p.grammar = Some(Arc::new(
        Grammar::from_str_with_root(r#"root ::= "<tool_call>" "{" "}""#, "root")
            .expect("parses")
            .into_lazy(
                LazyTriggers::new()
                    .with_word("<tool_call>")
                    .expect("compiles")
                    .mandatory(),
            )
            .expect("has a trigger"),
    ));
    p.grammar_type = GrammarType::ToolCalls;
    p
}

/// A toggle template with thinking ON: the prompt does not open the
/// block, so the model's first token may open it.
/// `reasoning_parser + space + response_format`
/// (`common/chat-auto-parser-generator.cpp:121`): the thought is free,
/// the turn may not end inside it, whitespace may follow the closer,
/// and then the schema binds -- with no second thought.
///
/// Sabotage: making `Gate::for_step` return `Apply` whenever a tracker
/// exists turns the first draw into `{` (the issue's live
/// `reasoning_tokens: 0`).
#[test]
fn a_response_format_lets_the_model_think_first_on_a_toggle_template() {
    let mut run = Run::new(tracked(
        object_grammar(params(0.0), GrammarType::OutputFormat),
        &[],
        false,
    ));
    assert_eq!(run.draw(&[OPEN, LBRACE]), OPEN, "the thought may open");
    assert_eq!(run.block(), Some(BudgetState::Counting));
    assert_eq!(run.draw(&[WORD, LBRACE]), WORD, "free inside the block");
    assert_eq!(
        run.draw(&[EOG, WORD]),
        WORD,
        "an unfinished parse may not end inside the thought"
    );
    assert_eq!(run.draw(&[CLOSE]), CLOSE);
    assert_eq!(run.block(), Some(BudgetState::Done));
    assert_eq!(run.draw(&[GAP, LBRACE]), GAP, "the space after the closer");
    assert_eq!(
        run.draw(&[OPEN, WORD, LBRACE]),
        LBRACE,
        "one thought only, and then the schema"
    );
    assert_eq!(
        run.draw(&[GAP, OPEN, RBRACE]),
        RBRACE,
        "whitespace is the lead's, not the schema's"
    );
    assert_eq!(run.draw(&[EOG, WORD]), EOG, "a finished parse may end");
}

/// The same request with the model choosing not to think: the schema
/// binds from its first token of its own.
#[test]
fn a_response_format_still_binds_when_the_model_skips_the_thought() {
    let mut run = Run::new(tracked(
        object_grammar(params(0.0), GrammarType::OutputFormat),
        &[],
        false,
    ));
    assert_eq!(run.draw(&[LBRACE, OPEN]), LBRACE);
    assert_eq!(
        run.draw(&[OPEN, WORD, RBRACE]),
        RBRACE,
        "once the schema has begun the opener is text it forbids"
    );
}

/// A forced-open template (the prompt ends in `<think>\n`, R1-distill,
/// an always-open family): the model starts inside the block, and the
/// schema waits for the closer. JSON mode the same way.
///
/// Sabotage: dropping the `Held` arm's early return (masking inside
/// the block) turns the first draw into `{` -- the issue's
/// `reasoning_content: "{\"a\":5}"`.
#[test]
fn a_forced_open_template_thinks_before_the_schema_and_before_json_mode() {
    let mut run = Run::new(tracked(
        object_grammar(params(0.0), GrammarType::OutputFormat),
        &[OPEN, GAP],
        false,
    ));
    assert_eq!(run.block(), None, "built on the first step");
    assert_eq!(run.draw(&[WORD, LBRACE]), WORD);
    assert_eq!(run.block(), Some(BudgetState::Counting));
    assert_eq!(run.draw(&[CLOSE, WORD]), CLOSE);
    assert_eq!(run.draw(&[WORD, LBRACE]), LBRACE);

    // JSON mode: the closer is not JSON, so a grammar applied inside
    // the block could not even close it.
    let mut run = Run::new(tracked(json_mode(params(0.0)), &[OPEN], false));
    assert_eq!(run.draw(&[CLOSE, LBRACE]), CLOSE, "the closer is not JSON");
    assert_eq!(
        run.draw(&[OPEN, LBRACE]),
        LBRACE,
        "and then JSON mode binds"
    );
}

/// `response_format: json_object` exactly as the server builds it,
/// through the same two functions the chat route calls.
fn json_mode(mut p: GenerationParams) -> GenerationParams {
    let format = serde_json::json!({"type": "json_object"});
    p.grammar = crate::grammar_request::for_request(
        crate::off_worker::OffWorker::TEST,
        None,
        Some(&format),
    )
    .expect("compiles");
    p.grammar_type = crate::grammar_request::type_for(None);
    p
}

/// JSON mode with thinking ON (a toggle template): the model reasons
/// first, closes the block, and the answer after the reasoning split is
/// a JSON object that passes the route's final check. The issue's live
/// symptom was `reasoning_tokens: 0`.
///
/// Sabotage: tagging the json_object grammar `User` (no wait) makes the
/// first draw `{` instead of the opener.
#[test]
fn json_mode_with_thinking_on_reasons_first_and_answers_valid_json() {
    let mut run = Run::new(tracked(json_mode(params(0.0)), &[], false));
    assert_eq!(run.draw(&[OPEN, LBRACE]), OPEN, "the thought may open");
    assert_eq!(run.draw(&[WORD, LBRACE]), WORD);
    assert_eq!(run.draw(&[EOG, WORD]), WORD, "no ending inside it");
    assert_eq!(run.draw(&[CLOSE, LBRACE]), CLOSE);
    assert_eq!(run.draw(&[GAP, LBRACE]), GAP);
    assert_eq!(run.draw(&[WORD, OPEN, LBRACE]), LBRACE);
    assert_eq!(run.draw(&[WORD, OPEN, EOG, RBRACE]), RBRACE);
    assert_eq!(run.draw(&[EOG, WORD]), EOG, "a closed object may end");

    let text: String = run.out[..run.out.len() - 1]
        .iter()
        .map(|&id| gate_vocab(id))
        .collect();
    let posture = crate::output::OutputPosture::resolve("Qwen3-8B", "<|im_start|>assistant\n");
    let parsed = crate::output::parse_output(&text, &[], posture);
    assert_eq!(parsed.reasoning.as_deref(), Some("hmmhmm"));
    crate::json_mode::validate_json_object_output(&parsed.content)
        .expect("the answer after the split is a JSON object");
}

/// A toggle template with thinking OFF renders an empty, CLOSED block
/// into the prompt, so the machine starts `Done`: the schema binds at
/// once (after whitespace) and no thought may be opened.
#[test]
fn a_template_with_thinking_off_binds_the_schema_at_once() {
    let mut run = Run::new(tracked(
        object_grammar(params(0.0), GrammarType::OutputFormat),
        &[OPEN, GAP, CLOSE, GAP],
        false,
    ));
    assert_eq!(run.draw(&[OPEN, WORD, GAP, LBRACE]), GAP);
    assert_eq!(run.block(), Some(BudgetState::Done));
    assert_eq!(run.draw(&[OPEN, WORD, LBRACE]), LBRACE);
}

/// The caller's own GBNF is applied from the first token even with a
/// tracker and an open block, as upstream applies a
/// `COMMON_GRAMMAR_TYPE_USER` grammar (`grammar_should_apply` is true
/// for every eager grammar, `common/sampling.cpp:461-473`).
#[test]
fn the_callers_own_grammar_binds_from_the_first_token() {
    let mut run = Run::new(tracked(
        object_grammar(params(0.0), GrammarType::User),
        &[OPEN],
        false,
    ));
    assert_eq!(run.draw(&[WORD, CLOSE, LBRACE]), LBRACE);
}

/// The forced tool call's lazy grammar is held inside the block: a
/// `<tool_call>` the model writes while thinking neither fires the
/// trigger nor ends the turn as a call nobody can read back, and the
/// mandatory grammar still refuses to let the turn end. After the
/// closer, the same marker fires it.
///
/// Sabotage: feeding the grammar on the `Held` gate fires the trigger
/// on the first draw and the next draw is `{`.
#[test]
fn a_forced_tool_call_cannot_fire_inside_the_thought() {
    let mut run = Run::new(tracked(forced_call_grammar(params(0.0)), &[OPEN], false));
    assert_eq!(run.draw(&[CALL, WORD]), CALL);
    assert_eq!(run.awaiting_trigger(), Some(true), "held, not triggered");
    assert_eq!(run.draw(&[WORD, LBRACE]), WORD, "still free text");
    assert_eq!(
        run.draw(&[EOG, WORD]),
        WORD,
        "a mandatory call may not be skipped"
    );
    assert_eq!(run.draw(&[CLOSE]), CLOSE);
    assert_eq!(
        run.awaiting_trigger(),
        Some(true),
        "the closer is not a trigger"
    );
    assert_eq!(run.draw(&[CALL, WORD]), CALL);
    assert_eq!(
        run.awaiting_trigger(),
        Some(false),
        "fired outside the block"
    );
    assert_eq!(run.draw(&[WORD, LBRACE]), LBRACE);
}

/// A family whose tool-call opener ENDS the thought (an end sequence of
/// the budget, `common/chat.cpp:1135,2142`): the token that closes the
/// block is not fed on its own step, so it is replayed, and being the
/// trigger it fires the grammar (`common/sampling.cpp:486-498`).
///
/// Sabotage: deleting the replay leaves the grammar awaiting, and the
/// next draw is `hmm`.
#[test]
fn a_tool_call_that_ends_the_thought_is_replayed_into_its_grammar() {
    let mut run = Run::new(tracked(forced_call_grammar(params(0.0)), &[OPEN], true));
    assert_eq!(run.draw(&[CALL, WORD]), CALL);
    assert_eq!(run.block(), Some(BudgetState::Done));
    assert_eq!(run.awaiting_trigger(), Some(false), "replayed, and fired");
    assert_eq!(run.draw(&[WORD, LBRACE]), LBRACE);
}

/// A tool-call grammar that scans the free text itself is not lazy, and
/// `grammar_should_apply` holds only a lazy one back: it runs inside the
/// thought, so the opener that ends the thought starts the call.
///
/// Sabotage: let `constraint_waits_for_reasoning` hold every tool-call
/// grammar; the draw after the opener is `hmm`.
#[test]
fn a_call_grammar_that_is_not_lazy_runs_inside_the_thought() {
    let mut p = params(0.0);
    p.grammar = Some(Arc::new(
        Grammar::from_str_with_root(
            r#"root ::= | [^<{}]+ root | "<" [a-z_]+ ">" "{" "}""#,
            "root",
        )
        .expect("parses"),
    ));
    p.grammar_type = GrammarType::ToolCalls;
    let mut run = Run::new(tracked(p, &[OPEN], true));
    assert_eq!(run.draw(&[WORD]), WORD);
    assert_eq!(run.draw(&[CALL]), CALL);
    assert_eq!(run.block(), Some(BudgetState::Done));
    assert_eq!(run.draw(&[WORD, LBRACE]), LBRACE);
}

/// With no reasoning format there is no tracker, and every constraint
/// applies from the first token, as it always did.
#[test]
fn without_a_tracker_every_constraint_binds_from_the_first_token() {
    let mut run = Run::new(object_grammar(params(0.0), GrammarType::OutputFormat));
    assert_eq!(run.draw(&[OPEN, WORD, LBRACE]), LBRACE);
    assert_eq!(run.block(), None);
}

/// The gate answers for one token what its mask leaves of it, wherever
/// the thought is: inside it, in front of the constrained text, and past
/// it, under a schema and under a forced call.
#[test]
fn one_token_is_admitted_exactly_when_the_gated_mask_keeps_it() {
    let grammars = [
        object_grammar(params(0.0), GrammarType::OutputFormat),
        forced_call_grammar(params(0.0)),
    ];
    for p in grammars {
        let grammar = GrammarSampler::new(
            p.grammar.as_ref().unwrap().as_ref().clone(),
            GATE_VOCAB,
            |id| gate_vocab(id).into_bytes(),
            |id| id == EOG,
        );
        let extras = [GAP, OPEN];
        for (gate, lead_extras) in [
            (Gate::Apply, &[][..]),
            (Gate::Held, &[][..]),
            (
                Gate::Lead {
                    opener_next: vec![OPEN],
                },
                &extras[..],
            ),
        ] {
            let gated = Gated {
                grammar: &grammar,
                gate: &gate,
                lead_extras,
            };
            let mut scores = vec![0.0; GATE_VOCAB];
            gated.mask(&mut scores).unwrap();
            for (id, score) in scores.iter().enumerate() {
                let kept = *score != f32::NEG_INFINITY;
                assert_eq!(gated.admits(id).unwrap(), kept, "{gate:?}, token {id}");
            }
        }
    }
}
