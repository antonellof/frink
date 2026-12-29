//! llama.cpp's `reasoning_budget_tokens`, from the wire to the sampler.
//!
//! The machine itself is
//! [`frink_models::sampling::reasoning_budget::ReasoningBudget`]; this
//! module is everything between a request body and that machine:
//!
//! - the wire value and its range (`-1` unrestricted, `N >= 0` a budget;
//!   `server-schema.cpp:383-385` hard-limits it to `[-1, INT32_MAX]`,
//!   `arg.cpp:3611` refuses anything below `-1`);
//! - the server default, llama.cpp's `--reasoning-budget`, which a
//!   request's `-1` (or absence) falls back to
//!   (`server-common.cpp:1128-1132`);
//! - which token sequences a checkpoint's opener and closer are, and
//!   whether the prompt already opened the block -- resolved at the one
//!   seam that holds both the tokenizer and the rendered prompt, the
//!   same seam that resolves single-token stop strings.
//!
//! Three shapes ride on [`crate::generate::GenerationParams`] as ONE
//! field, [`ReasoningBudget`], so a decode loop cannot be handed a
//! budget it does not know how to honour: `Unrestricted` is no machine
//! (llama.cpp builds none either, `sampling.cpp:316`), `Requested` is a
//! number waiting for the tokenizer and is an ERROR at the sampler, and
//! `Armed` is a plan the sampler builds its machine from. A path that
//! forgot to resolve the request would stop, not think unbounded.

use std::sync::Arc;

use frink_models::sampling::reasoning_budget::ReasoningBudgetPlan;
use serde::Deserialize;

use crate::policy::parser::{PromptBlock, ReasoningFormat};

/// Env var `--reasoning-budget` lowers to; llama.cpp's own is
/// `LLAMA_ARG_THINK_BUDGET`.
pub(crate) const SERVER_DEFAULT_ENV: &str = "FRINK_REASONING_BUDGET";

/// The wire value of `reasoning_budget_tokens` / `thinking_budget_tokens`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum BudgetTokens {
    /// llama.cpp's `-1`: no machine, the thought runs until the model
    /// closes it or `max_tokens` ends everything.
    Unrestricted,
    /// `N >= 0` tokens of thought after the opener; `0` forces the
    /// closer the moment the block opens (`arg.cpp:3609`).
    Tokens(u32),
}

impl BudgetTokens {
    /// llama.cpp's range: `-1` and every non-negative `int32`.
    pub(crate) fn parse(value: i64) -> Result<Self, String> {
        match value {
            -1 => Ok(BudgetTokens::Unrestricted),
            n if (0..=i64::from(i32::MAX)).contains(&n) => Ok(BudgetTokens::Tokens(n as u32)),
            n => Err(format!(
                "reasoning_budget_tokens must be -1 (unrestricted) or a token count from 0 to \
                 {}, not {n}",
                i32::MAX
            )),
        }
    }

    /// The server's `--reasoning-budget`, or unrestricted when unset.
    pub(crate) fn server_default() -> Self {
        Self::from_env(std::env::var(SERVER_DEFAULT_ENV).ok().as_deref())
    }

    fn from_env(value: Option<&str>) -> Self {
        value
            .and_then(|v| v.trim().parse::<i64>().ok())
            .and_then(|v| Self::parse(v).ok())
            .unwrap_or(BudgetTokens::Unrestricted)
    }

    /// llama.cpp's fallback (`server-common.cpp:1128-1132`): a request
    /// that said nothing, or said `-1`, gets the server's flag.
    pub(crate) fn effective(request: Option<Self>) -> Self {
        match request {
            Some(BudgetTokens::Tokens(n)) => BudgetTokens::Tokens(n),
            Some(BudgetTokens::Unrestricted) | None => Self::server_default(),
        }
    }
}

impl<'de> Deserialize<'de> for BudgetTokens {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = i64::deserialize(deserializer)?;
        BudgetTokens::parse(value).map_err(serde::de::Error::custom)
    }
}

/// llama.cpp's `reasoning_budget_message`: text forced before the
/// closer when the budget runs out (`server-schema.cpp:386-398`). `None`
/// and the empty string both force the closer alone, as there.
pub(crate) type BudgetMessage = Option<Arc<str>>;

/// The budget as it rides on a generation, in the three states the
/// module doc describes. The message rides with it in both live states,
/// so the cache key reads one value whichever state it meets.
#[derive(Debug, Clone)]
pub enum ReasoningBudget {
    Unrestricted,
    /// The caller's `N` and message, not yet tokenized against a
    /// checkpoint.
    Requested(u32, BudgetMessage),
    /// Resolved: the machine is built from this on the first draw. The
    /// message is in the plan's `forced`; it is kept here for the key.
    Armed(Arc<ReasoningBudgetPlan>, BudgetMessage),
}

impl ReasoningBudget {
    pub(crate) fn from_tokens(tokens: BudgetTokens, message: Option<&str>) -> Self {
        match tokens {
            BudgetTokens::Unrestricted => ReasoningBudget::Unrestricted,
            BudgetTokens::Tokens(n) => {
                ReasoningBudget::Requested(n, message.filter(|m| !m.is_empty()).map(Arc::from))
            }
        }
    }

    /// The machine a request with llama.cpp's `reasoning_control` needs so
    /// that its thought can be ended on demand
    /// (`common/sampling.cpp:330`): the budget it has, or one no generation
    /// spends. A family with no marker pair gets none, so there is nothing
    /// to end in it.
    pub(crate) fn controllable(self, format: Option<ReasoningFormat>) -> Self {
        let has_markers = format.is_some_and(|f| f.continuation_markers().is_some());
        match self {
            ReasoningBudget::Unrestricted if has_markers => {
                ReasoningBudget::Requested(UNRESTRICTED_TRACKER, None)
            }
            kept => kept,
        }
    }

    /// The number and message the caller asked for, for the response
    /// cache key: the plan is derived from them and the (already keyed)
    /// model and prompt, so this is the whole of what can differ.
    pub(crate) fn key(&self) -> Option<(u32, BudgetMessage)> {
        match self {
            ReasoningBudget::Unrestricted => None,
            ReasoningBudget::Requested(n, message) => Some((*n, message.clone())),
            ReasoningBudget::Armed(plan, message) => Some((plan.budget, message.clone())),
        }
    }

    /// Whether the sampler has to see the whole vocabulary for this
    /// request: forcing the closer is a mask over every logit, so a
    /// backend that folds `lm_head + argmax` on device cannot serve it.
    pub(crate) fn needs_vocab_logits(&self) -> bool {
        !matches!(self, ReasoningBudget::Unrestricted)
    }

    /// Why a budget cannot be honoured for `format`, or `None` when it
    /// can. ONE rule, asked at the route (a 501 before any prompt is
    /// rendered) and again at the tokenizer seam (an error rather than a
    /// silently unbounded thought, should a path skip the route).
    ///
    /// A checkpoint with no reasoning format has no thought to bound,
    /// which is llama.cpp's own answer (`server-common.cpp:1134`: no
    /// thinking tags, no sampler); the budget is vacuous there, not
    /// dropped. A channel grammar (harmony) has a reasoning block
    /// but no closer a mask can force one token at a time here, so it
    /// is refused BY NAME rather than served unbounded.
    pub(crate) fn unsupported_for(format: Option<ReasoningFormat>) -> Option<String> {
        let format = format?;
        if format.continuation_markers().is_some() {
            return None;
        }
        Some(format!(
            "`reasoning_budget_tokens` is not implemented for the {} reasoning format: its \
             chain of thought is a channel or block grammar, not a marker pair whose closer the \
             sampler can force. Bound the whole completion with `max_tokens`, or send -1.",
            format.as_str()
        ))
    }

    /// Resolve a requested budget against the checkpoint and the
    /// template's generation prompt (`Prompt::generation_prompt`), the
    /// tail it appended after the last message. `encode` is the model's tokenizer with
    /// special-token parsing on, so `<think>` is the control token and
    /// not five pieces of punctuation -- llama.cpp tokenizes its tags
    /// the same way (`server-schema.cpp:391,404`: `parse_special =
    /// true`).
    ///
    /// `gates_constraint` is whether the generation carries a grammar or
    /// JSON mode that must wait for the block to close
    /// (`crate::sample_step`). Such a generation needs the machine even
    /// with no budget, as a tracker: llama.cpp builds its budget sampler
    /// for a lazy grammar at an unrestricted budget for exactly this
    /// (`common/sampling.cpp:314-322`, `INT_MAX` tokens), and its
    /// response-format grammar spells the same block out in GBNF
    /// (`common/chat-auto-parser-generator.cpp:121`). A channel family
    /// has no marker pair to track, so it gets no machine and its
    /// constraint applies from the first token, as before.
    pub(crate) fn armed(
        &self,
        format: Option<ReasoningFormat>,
        generation_prompt: &str,
        encode: impl Fn(&str) -> Vec<usize>,
        gates_constraint: bool,
    ) -> Result<Self, String> {
        let (budget, message) = match self {
            ReasoningBudget::Requested(budget, message) => {
                if let Some(why) = Self::unsupported_for(format) {
                    return Err(why);
                }
                (*budget, message.clone())
            }
            ReasoningBudget::Unrestricted
                if gates_constraint
                    && format.is_some_and(|f| f.continuation_markers().is_some()) =>
            {
                (UNRESTRICTED_TRACKER, None)
            }
            _ => return Ok(self.clone()),
        };
        let Some(format) = format else {
            return Ok(ReasoningBudget::Unrestricted);
        };
        let format = format.in_prompt(generation_prompt);
        let Some((start, end)) = format.continuation_markers() else {
            // `unsupported_for` said this family has markers.
            return Err(format!(
                "{} has no continuation markers although unsupported_for admitted it",
                format.as_str()
            ));
        };
        let closer = encode(end);
        let mut end_seqs = vec![closer.clone()];
        end_seqs.extend(format.other_closer().map(&encode));
        // The message goes in front of the closer, tokenized the same
        // way (`server-schema.cpp:392-396`).
        let mut forced = message.as_deref().map(&encode).unwrap_or_default();
        forced.extend_from_slice(&closer);
        if let Some(tool) = format.tool_marker() {
            // A tool call can open before the block closes
            // (`common/chat.cpp:1135,2142`): it ends the thought too.
            end_seqs.push(encode(tool));
        }
        Ok(ReasoningBudget::Armed(
            Arc::new(ReasoningBudgetPlan {
                start_seqs: vec![encode(start)],
                end_seqs,
                forced,
                budget,
                prefill: prompt_prefill(format, generation_prompt, start, &encode),
            }),
            message,
        ))
    }
}

/// llama.cpp's budget at `-1`: `INT_MAX` tokens, which no generation
/// spends (`common/sampling.cpp:321`).
const UNRESTRICTED_TRACKER: u32 = i32::MAX as u32;

/// What the template's generation prompt put at and after its opener,
/// fed to the machine before the first draw: llama.cpp feeds it the
/// generation prompt alone (`prefill_tokens`,
/// `common/sampling.cpp:282-297,320-327`), never a message, so a
/// `<think>` a user typed starts nothing (#679).
///
/// Decided by [`ReasoningFormat::prompt_block`], the rule the reply
/// parser starts from, so the two cannot disagree:
///
/// - `Open` starts the count from the opener.
/// - `Closed` (`<think>\n\n</think>\n\n`, a toggle template with
///   thinking off) feeds the opener and the closer, leaving the machine
///   `Done`, so nothing waits for a block that already ended.
/// - `Absent` feeds nothing and the machine waits at `Idle`, but for a tail
///   that is the start of the opener (Muse), which the reply finishes.
fn prompt_prefill(
    format: ReasoningFormat,
    generation_prompt: &str,
    start: &str,
    encode: &impl Fn(&str) -> Vec<usize>,
) -> Vec<usize> {
    let opener = (!start.is_empty())
        .then(|| generation_prompt.find(start))
        .flatten();
    match (format.prompt_block(generation_prompt), opener) {
        (PromptBlock::Open | PromptBlock::Closed, Some(at)) => encode(&generation_prompt[at..]),
        _ if !generation_prompt.is_empty() && start.starts_with(generation_prompt) => {
            encode(generation_prompt)
        }
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// llama.cpp's range, both ends: `-1` is the one negative value
    /// (`arg.cpp:3611`), and the schema's hard limit is `INT32_MAX`
    /// (`server-schema.cpp:384`).
    #[test]
    fn the_wire_value_admits_exactly_llama_cpps_range() {
        assert_eq!(BudgetTokens::parse(-1), Ok(BudgetTokens::Unrestricted));
        assert_eq!(BudgetTokens::parse(0), Ok(BudgetTokens::Tokens(0)));
        assert_eq!(BudgetTokens::parse(2000), Ok(BudgetTokens::Tokens(2000)));
        assert_eq!(
            BudgetTokens::parse(i64::from(i32::MAX)),
            Ok(BudgetTokens::Tokens(i32::MAX as u32))
        );
        for bad in [-2, i64::from(i32::MAX) + 1, i64::MIN] {
            let err = BudgetTokens::parse(bad).expect_err("out of range");
            assert!(err.contains("reasoning_budget_tokens"), "{err}");
        }
        let wire: BudgetTokens = serde_json::from_value(serde_json::json!(40)).unwrap();
        assert_eq!(wire, BudgetTokens::Tokens(40));
        assert!(serde_json::from_value::<BudgetTokens>(serde_json::json!("40")).is_err());
        assert!(serde_json::from_value::<BudgetTokens>(serde_json::json!(-2)).is_err());
    }

    /// `server-common.cpp:1128-1132`: the request's own number wins;
    /// `-1` and absence both mean "whatever the server was started
    /// with". Read through `from_env` so the test does not depend on
    /// the process environment.
    #[test]
    fn a_request_saying_nothing_or_minus_one_takes_the_server_flag() {
        assert_eq!(BudgetTokens::from_env(None), BudgetTokens::Unrestricted);
        assert_eq!(
            BudgetTokens::from_env(Some("-1")),
            BudgetTokens::Unrestricted
        );
        assert_eq!(
            BudgetTokens::from_env(Some(" 512 ")),
            BudgetTokens::Tokens(512)
        );
        assert_eq!(
            BudgetTokens::from_env(Some("nonsense")),
            BudgetTokens::Unrestricted
        );
    }

    /// `reasoning_control` arms a machine where there is a closer to force,
    /// and keeps a budget the request already has.
    #[test]
    fn control_arms_an_unbounded_machine_only_for_a_marker_pair() {
        let control = |budget: ReasoningBudget, format| budget.controllable(format).key();
        let think = Some(ReasoningFormat::Think);
        assert_eq!(
            control(ReasoningBudget::Unrestricted, think),
            Some((UNRESTRICTED_TRACKER, None))
        );
        assert_eq!(
            control(ReasoningBudget::Requested(7, None), think),
            Some((7, None))
        );
        for none in [None, Some(ReasoningFormat::GptOss)] {
            assert_eq!(control(ReasoningBudget::Unrestricted, none), None);
        }
    }

    fn encode(text: &str) -> Vec<usize> {
        // A toy tokenizer: each marker is one control token, everything
        // else one token per byte.
        match text {
            "<think>" => vec![1000],
            "</think>" => vec![1001],
            "<｜DSML｜" => vec![1002],
            other if other.starts_with("<think>") => {
                let mut v = vec![1000];
                v.extend(other["<think>".len()..].bytes().map(|b| b as usize));
                v
            }
            other => other.bytes().map(|b| b as usize).collect(),
        }
    }

    /// K2 Horizon's thought ends at the closer of its effort, which is the one
    /// forced, at `high`'s, and at a section of calls.
    ///
    /// Sabotage, each red: in `armed`, leave out `in_prompt`; leave out
    /// `other_closer`.
    #[test]
    fn a_k2_horizon_thought_is_closed_with_the_tag_of_its_effort() {
        use crate::policy::parser::k2_horizon::Effort;
        let armed = ReasoningBudget::Requested(40, None)
            .armed(
                Some(ReasoningFormat::K2Horizon(Effort::High)),
                "<|ifm|im_start|>assistant\n<ifm|think_fast>\n",
                encode,
                false,
            )
            .unwrap();
        let ReasoningBudget::Armed(plan, _) = armed else {
            panic!("{armed:?}");
        };
        assert_eq!(plan.forced, encode("</ifm|think_fast>"));
        assert_eq!(
            plan.end_seqs,
            ["</ifm|think_fast>", "</ifm|think>", "<ifm|tool_calls>"].map(encode)
        );
        assert_eq!(plan.prefill, encode("<ifm|think_fast>\n"));
    }

    /// The plan for a marker family: the opener arms, the closer both
    /// ends and is forced, and a prompt that opened the block feeds its
    /// tail as prefill.
    #[test]
    fn a_marker_family_resolves_to_its_tokenized_opener_and_closer() {
        let budget = ReasoningBudget::Requested(40, None);
        let armed = budget
            .armed(
                Some(ReasoningFormat::Think),
                "<|User|>hi<|Assistant|><think>\n",
                encode,
                false,
            )
            .expect("resolves");
        let ReasoningBudget::Armed(plan, _) = armed else {
            panic!("expected a plan");
        };
        assert_eq!(plan.start_seqs, vec![vec![1000]]);
        assert_eq!(plan.end_seqs, vec![vec![1001]]);
        assert_eq!(plan.forced, vec![1001]);
        assert_eq!(plan.budget, 40);
        assert_eq!(plan.prefill, vec![1000, b'\n' as usize], "opener + newline");

        let closed = ReasoningBudget::Requested(40, None)
            .armed(Some(ReasoningFormat::Think), "<|Assistant|>", encode, false)
            .expect("resolves");
        let ReasoningBudget::Armed(plan, _) = closed else {
            panic!("expected a plan");
        };
        assert!(plan.prefill.is_empty(), "the prompt did not open the block");
    }

    /// `reasoning_budget_message` is tokenized and forced in front of
    /// the closer (`server-schema.cpp:392-396`), and is part of the
    /// key; an empty one forces the closer alone, as there.
    #[test]
    fn a_budget_message_is_forced_before_the_closer() {
        let budget = ReasoningBudget::from_tokens(BudgetTokens::Tokens(4), Some("ok"));
        assert_eq!(budget.key(), Some((4, Some(Arc::from("ok")))));
        let armed = budget
            .armed(Some(ReasoningFormat::Think), "<think>", encode, false)
            .expect("resolves");
        assert_eq!(armed.key(), Some((4, Some(Arc::from("ok")))));
        let ReasoningBudget::Armed(plan, _) = armed else {
            panic!("expected a plan");
        };
        assert_eq!(plan.forced, vec![b'o' as usize, b'k' as usize, 1001]);
        assert_eq!(plan.end_seqs, vec![vec![1001]], "the message ends nothing");

        let empty = ReasoningBudget::from_tokens(BudgetTokens::Tokens(4), Some(""));
        assert_eq!(empty.key(), Some((4, None)));
        let ReasoningBudget::Armed(plan, _) = empty
            .armed(Some(ReasoningFormat::Think), "<think>", encode, false)
            .expect("resolves")
        else {
            panic!("expected a plan");
        };
        assert_eq!(plan.forced, vec![1001]);
        assert!(matches!(
            ReasoningBudget::from_tokens(BudgetTokens::Unrestricted, Some("ok")),
            ReasoningBudget::Unrestricted
        ));
    }

    /// #679, reproduced live on Qwen3-1.7B: a user asking about the
    /// `<think>` tag under `reasoning_budget_tokens: 10` got ONE
    /// reasoning token, because the user's tag was read as the
    /// template's opener and the prefill started the count inside a
    /// block nobody opened. The seam `run_generation_emit` reads
    /// (`Prompt::generation_prompt`) now carries only the template's
    /// tail.
    ///
    /// Sabotage: make `Prompt::Chat`'s `generation_prompt` return the
    /// whole text; the user's opener comes back as prefill and this
    /// goes red.
    #[test]
    fn an_opener_in_a_user_message_starts_no_count() {
        let template = crate::chat_template::PromptTemplate::from_gguf_metadata(
            Some(
                "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n\
                 {% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}",
            ),
            Some("qwen3"),
            false,
            true,
            None,
            None,
        );
        let messages = [crate::ChatMessage {
            role: "user".into(),
            content: Some(crate::MessageContent::Text(
                "What is the <think> tag used for?".into(),
            )),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }];
        let rendered = crate::prompt_from_messages(&messages, &template, &[], Default::default())
            .expect("renders");
        assert!(rendered.text().contains("<think>"));
        let seam = crate::prompt_input::Prompt::from(&rendered).generation_prompt();
        let armed = ReasoningBudget::Requested(10, None)
            .armed(Some(ReasoningFormat::Think), seam, encode, false)
            .expect("resolves");
        let ReasoningBudget::Armed(plan, _) = armed else {
            panic!("expected a plan");
        };
        assert!(plan.prefill.is_empty(), "{:?}", plan.prefill);
    }

    /// A family whose tool opener can arrive inside the thought lists
    /// it as a second end sequence (`common/chat.cpp:2142`).
    #[test]
    fn a_tool_marker_is_a_second_end_sequence() {
        let armed = ReasoningBudget::Requested(5, None)
            .armed(Some(ReasoningFormat::DeepSeekV32), "<think>", encode, false)
            .expect("resolves");
        let ReasoningBudget::Armed(plan, _) = armed else {
            panic!("expected a plan");
        };
        assert_eq!(plan.end_seqs, vec![vec![1001], vec![1002]]);
        assert_eq!(plan.forced, vec![1001], "only the closer is forced");
    }

    /// No reasoning format is llama.cpp's "no thinking tags, no
    /// sampler" (`server-common.cpp:1134`); a channel grammar is a
    /// refusal by name; and the two answers come from the same rule
    /// the route asks.
    #[test]
    fn no_format_is_vacuous_and_a_channel_grammar_is_refused() {
        let plain = ReasoningBudget::Requested(5, None)
            .armed(None, "hello", encode, false)
            .expect("vacuous");
        assert!(matches!(plain, ReasoningBudget::Unrestricted));
        assert_eq!(ReasoningBudget::unsupported_for(None), None);

        for channel in [ReasoningFormat::GptOss, ReasoningFormat::Inkling] {
            let why = ReasoningBudget::unsupported_for(Some(channel)).expect("refused");
            assert!(why.contains(channel.as_str()), "{why}");
            let err = ReasoningBudget::Requested(5, None)
                .armed(Some(channel), "x", encode, false)
                .expect_err("the seam refuses what the route refuses");
            assert_eq!(err, why);
        }
        assert_eq!(
            ReasoningBudget::unsupported_for(Some(ReasoningFormat::Think)),
            None
        );
    }

    /// Unrestricted and already-armed budgets pass through the seam
    /// unchanged, so resolving twice is harmless.
    #[test]
    fn resolving_is_idempotent() {
        let none = ReasoningBudget::Unrestricted
            .armed(Some(ReasoningFormat::Think), "<think>", encode, false)
            .unwrap();
        assert!(matches!(none, ReasoningBudget::Unrestricted));
        let once = ReasoningBudget::Requested(3, None)
            .armed(Some(ReasoningFormat::Think), "<think>", encode, false)
            .unwrap();
        let twice = once
            .armed(Some(ReasoningFormat::Think), "different", encode, false)
            .unwrap();
        let (ReasoningBudget::Armed(a, _), ReasoningBudget::Armed(b, _)) = (&once, &twice) else {
            panic!("both armed");
        };
        assert_eq!(a, b);
    }

    /// A constraint that waits for the block arms the machine as a
    /// tracker even with no budget (llama.cpp's `INT_MAX`,
    /// `common/sampling.cpp:314-322`), only for a marker family, and
    /// only when asked. The prefill says where the prompt left the
    /// block: open, closed at the tail (thinking off), or not started.
    ///
    /// Sabotage: dropping the closed-at-the-tail arm of `prompt_prefill`
    /// leaves the thinking-off prompt with no prefill, and a schema
    /// would then admit a second `<think>`.
    #[test]
    fn a_waiting_constraint_arms_a_tracker_that_knows_where_the_prompt_left_the_block() {
        let plan = |prompt: &str, format| match ReasoningBudget::Unrestricted
            .armed(Some(format), prompt, encode, true)
            .expect("resolves")
        {
            ReasoningBudget::Armed(plan, _) => plan,
            other => panic!("expected a tracker, got {other:?}"),
        };
        let open = plan("<|im_start|>assistant\n<think>\n", ReasoningFormat::Think);
        assert_eq!(open.budget, i32::MAX as u32);
        assert_eq!(open.prefill, vec![1000, b'\n' as usize]);

        let off = plan(
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
            ReasoningFormat::Think,
        );
        assert_eq!(
            off.prefill,
            encode("<think>\n\n</think>\n\n"),
            "opener to the end"
        );

        // An earlier turn's block is in the prompt, not in the
        // generation prompt this is handed (`Prompt::generation_prompt`).
        let on = plan("<|im_start|>assistant\n", ReasoningFormat::Think);
        assert!(on.prefill.is_empty(), "nothing opened this turn");

        assert!(matches!(
            ReasoningBudget::Unrestricted
                .armed(Some(ReasoningFormat::Think), "<think>", encode, false)
                .unwrap(),
            ReasoningBudget::Unrestricted
        ));
        for no_pair in [None, Some(ReasoningFormat::GptOss)] {
            assert!(matches!(
                ReasoningBudget::Unrestricted
                    .armed(no_pair, "<think>", encode, true)
                    .unwrap(),
                ReasoningBudget::Unrestricted
            ));
        }
    }

    /// The cache key sees the number and nothing else about the plan.
    #[test]
    fn the_key_is_the_requested_number() {
        assert_eq!(ReasoningBudget::Unrestricted.key(), None);
        assert_eq!(ReasoningBudget::Requested(7, None).key(), Some((7, None)));
        let armed = ReasoningBudget::Requested(7, None)
            .armed(Some(ReasoningFormat::Think), "<think>", encode, false)
            .unwrap();
        assert_eq!(armed.key(), Some((7, None)));
        assert!(!ReasoningBudget::Unrestricted.needs_vocab_logits());
        assert!(armed.needs_vocab_logits());
        assert!(ReasoningBudget::Requested(0, None).needs_vocab_logits());
    }
}
