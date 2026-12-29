//! One root rule per wire format, derived from the description the
//! PARSER reads that format with.
//!
//! # Why this is not a table of framings
//!
//! `policy::parser::tool_call` already knows how every family spells a
//! call, as `Markers`: the block markers, the invoke and parameter
//! tags, how a value is trimmed. A second table here -- one to read a
//! framing and one to write it -- is this repo's dominant bug shape
//! spelled out in full, and it would decay the usual way: a marker
//! corrected on the reading side, a forced call still emitted in the old
//! spelling, and a 200 whose tool call this server cannot read back.
//!
//! So there is one description. [`shape`] says what KIND of root rule a
//! format needs, and everything else -- every literal in the grammar --
//! comes from `format.markers()`. The formats whose framing cannot be
//! written as a root rule are refused BY NAME with the reason, because a
//! forced call served with a 200 that does not parse is worse than the
//! 501: the caller stops checking.
//!
//! # What each shape is
//!
//! | Shape | Formats | Root |
//! |---|---|---|
//! | [`Shape::Json`] | hermes/qwen2.5, mistral | a marker, a JSON object naming the tool, a closing marker |
//! | [`Shape::Bare`] | llama3 | a JSON object naming the tool, after free text |
//! | [`Shape::Coder`] | qwen3_coder | free text, then an invoke element holding one element per argument, one tag per line |
//! | [`Shape::Elements`] | glm47, minimax, deepseekv32, deepseekv4, minimax_m3 | an invoke element holding one element per argument |
//! | [`Shape::Harmony`] | gpt_oss | free text or whole messages, then a header addressed to `functions.<name>` and JSON |
//! | [`Shape::Pairs`] | gemma4 | free text or a thought, then a name and `k:v` pairs in gemma's own quoting |
//! | [`Shape::Named`] | ministral3 | the opener, the name, `[ARGS]`, then JSON |
//! | [`Shape::Inkling`] | inkling | the call marker, then `{"name": …, "args": …}` and the block closer |
//! | [`Shape::Recipient`] | functionary_v3_2 | text for `all`, then parts of a tool's name and its arguments as JSON |
//! | [`Shape::Olala`] | olala | free text or whole channels, then the tools channel, its calls' arguments as JSON |
//! | [`Shape::Python`] | lfm2 | the marker, a list of `name(key=value)`, the closer |
//!
//! One module per shape, beside this one. What each does about a
//! value's TYPE is written where that shape is built.
//!
mod coder;
mod elements;
mod harmony;
mod headed;
mod inkling;
mod json;
mod keyed;
mod lfm2;
pub(super) mod m3;
mod minicpm5;
mod named;
mod olala;
mod pairs;
mod recipient;
mod tagged;

pub(super) use json::HERMES_AUTO_OPEN;
pub(super) use tagged::Framing;

use serde_json::Value;

use frink_models::grammar::json_schema::GrammarBuilder;
use frink_models::grammar::LazyTriggers;

use super::{escape, internal, invalid, unsupported, ToolSpec};
use crate::policy::parser::json_list::Wrapper;
use crate::policy::parser::ToolCallFormat;
use crate::ApiError;

/// Where a grammar starts.
#[derive(Debug)]
pub(super) enum Start {
    /// With the prompt's generation prompt, which holds what the reply
    /// already has ([`super::start`]). Where that opens the turn with
    /// this text, the grammar begins there.
    Prompt(&'static str),
    /// Where the reply writes the trigger.
    Trigger(LazyTriggers),
}

/// What the request and the template let a turn do with its calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Turn<'a> {
    /// A forced `tool_choice`: no end before a call begins. Otherwise
    /// `tool_choice: "auto"`: upstream's own rule for the family, in a
    /// turn that may end without a call.
    pub(super) forced: bool,
    /// `parallel_tool_calls`. Only Qwen3-Coder's rule reads it for a
    /// forced call; every other family forces exactly one.
    pub(super) parallel: bool,
    /// Qwen3-Coder's rule only: whether `<function=NAME>` opens a call
    /// without its `<tool_call>` ([`super::auto::AutoCalls`]).
    pub(super) bare_invoke: bool,
    /// The tagged families' rule only, under `auto`: the text between
    /// their tags.
    pub(super) framing: Option<&'a Framing>,
}

/// What kind of root rule a format's calls need.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Shape {
    /// A marker, a JSON object naming the tool, and whatever closes it.
    /// `array` is Mistral's one-element list around the object.
    Json { array: bool },
    /// Llama 3's JSON object with no marker around it.
    Bare,
    /// An element grammar: an invoke tag naming the call, one parameter
    /// tag per argument. Entirely described by `Markers`.
    Elements,
    /// gpt-oss's message addressed to a function, after the messages the
    /// same grammar scans.
    Harmony,
    /// Gemma 4's `call:NAME{k:v,k:v}`, a list of pairs in gemma's own
    /// quoting, after the free text or the thought the same grammar
    /// scans.
    Pairs,
    /// Qwen3-Coder's elements, one tag per line, after free text the
    /// same grammar scans.
    Coder,
    /// Ministral 3's `[TOOL_CALLS]NAME[ARGS]{…}`.
    Named,
    /// A head with the name and maybe an id between two markers, and the
    /// arguments after it.
    Headed,
    /// Inkling's call block: the marker, the JSON naming the tool, the
    /// block's closer.
    Inkling,
    /// Olala's channel of calls, after the free text or the channels the
    /// same grammar scans.
    Olala,
    /// Functionary v3.2's calls, after the text the same grammar scans.
    Recipient,
    /// LFM2's Python-like list of calls.
    Python,
    /// MiniCPM5's elements, whose text values may be CDATA.
    Cdata,
    /// JSON calls between tags of the family's own.
    Wrapped(Wrapper),
}

/// The shape a format's root rule takes, or the refusal naming it.
///
/// Exhaustive on purpose: a new wire format must decide what a
/// forced call in it looks like, or say why it cannot, before this
/// compiles.
fn shape(format: ToolCallFormat) -> Result<Shape, ApiError> {
    match format {
        ToolCallFormat::Qwen25 => Ok(Shape::Json { array: false }),
        ToolCallFormat::Llama3 => Ok(Shape::Bare),
        ToolCallFormat::Mistral => Ok(Shape::Json { array: true }),
        ToolCallFormat::Qwen3Coder => Ok(Shape::Coder),
        ToolCallFormat::Glm47
        | ToolCallFormat::Ling3
        | ToolCallFormat::MiniMax
        | ToolCallFormat::SeedOss
        | ToolCallFormat::K2Horizon
        | ToolCallFormat::DeepSeekV32
        | ToolCallFormat::DeepSeekV4
        // MiniMax-M3 is the same shape with its own tags: an invoke
        // naming the call, one element per argument. The doubt about it
        // was that a REPEATED element means an array, so what an element
        // means depends on siblings that have not been written -- but
        // that is a fact about reading arbitrary text, and this writes
        // each declared property exactly once, from the schema. What it
        // cannot do is write two elements of one name, so a forced call
        // never reaches the ambiguity.
        | ToolCallFormat::MiniMaxM3 => Ok(Shape::Elements),
        ToolCallFormat::GptOss => Ok(Shape::Harmony),
        ToolCallFormat::Gemma4 => Ok(Shape::Pairs),
        ToolCallFormat::Inkling => Ok(Shape::Inkling),
        ToolCallFormat::Ministral3 => Ok(Shape::Named),
        ToolCallFormat::KimiK2
        | ToolCallFormat::MistralSmall32
        | ToolCallFormat::FunctionaryV31
        | ToolCallFormat::Solar => Ok(Shape::Headed),
        ToolCallFormat::Olala => Ok(Shape::Olala),
        ToolCallFormat::FunctionaryV32 => Ok(Shape::Recipient),
        ToolCallFormat::Lfm2 => Ok(Shape::Python),
        ToolCallFormat::MiniCpm5 => Ok(Shape::Cdata),
        ToolCallFormat::JsonList(wrapper) => Ok(Shape::Wrapped(wrapper)),
        // The one that stays refused, for a reason about the format
        // rather than about effort.
        ToolCallFormat::MuseGlimmer => Err(refused(
            format,
            "a muse_glimmer call's boundary is not syntactic. The same <atem:function_calls> \
             block is a call inside a channel addressed to a tool and prose inside one addressed \
             to the user, so a grammar over the block alone would force text this server reads \
             back as content -- and forcing the HEADER instead needs two things this seam does \
             not have: which recipient name this checkpoint's template writes (the parser accepts \
             any name that is not \"self\" or \"user\", so the format does not fix it), and how \
             much of that header the rendered prompt already wrote, since a muse_glimmer prompt \
             ends INSIDE one. Both are facts about a template, and no muse_glimmer checkpoint or \
             template is on hand to read them off",
        )),
    }
}

/// Build the body of `root` for `format`, and the trigger that switches
/// the grammar on where it is lazy.
///
/// Every rule this adds to `builder` is added in dependency order, and
/// the exclusion automata come FIRST: their states reference each other
/// by name, so they must be added while nothing but the builtins is
/// bound. See [`text_excluding`].
pub(super) fn build_root(
    builder: &mut GrammarBuilder,
    format: ToolCallFormat,
    tools: &[ToolSpec<'_>],
    turn: Turn<'_>,
) -> Result<(String, Start), ApiError> {
    let shape = shape(format)?;
    match shape {
        Shape::Coder => {
            // Its free text takes the prompt too, whatever opens the turn.
            return Ok((coder::coder_root(builder, tools, turn)?, Start::Prompt("")));
        }
        Shape::Harmony => return harmony::harmony_root(builder, tools, turn),
        Shape::Olala => return olala::olala_root(builder, tools, turn),
        Shape::Recipient => return recipient::recipient_root(builder, tools, turn),
        Shape::Pairs => return pairs::pairs_root(builder, tools, turn),
        _ => {}
    }
    let (root, triggers) = if turn.forced {
        forced_root(builder, shape, format, tools, turn)
    } else {
        match shape {
            Shape::Json { array: false } => json::hermes_auto_root(builder, tools, turn.parallel),
            Shape::Json { array: true } => json::mistral_auto_root(builder, tools, turn.parallel),
            Shape::Wrapped(wrapper) => {
                json::wrapped_auto_root(builder, wrapper, tools, turn.parallel)
            }
            Shape::Named => named::named_root(builder, tools, turn),
            Shape::Headed => headed::headed_root(builder, format, tools, turn),
            Shape::Python => lfm2::lfm2_root(builder, tools, turn),
            Shape::Cdata => minicpm5::minicpm5_root(builder, tools, turn),
            Shape::Bare => json::llama_root(builder, tools, turn),
            Shape::Elements if format == ToolCallFormat::MiniMaxM3 => {
                m3::m3_auto_root(builder, tools, turn.parallel)
            }
            Shape::Elements
                if matches!(format, ToolCallFormat::Ling3 | ToolCallFormat::K2Horizon) =>
            {
                keyed::keyed_root(builder, format, tools, turn.parallel)
            }
            Shape::Elements => tagged::tagged_root(builder, turn.framing, tools, turn.parallel),
            _ => Err(internal(format!(
                "{} has no tool_choice \"auto\" grammar",
                format.as_str()
            ))),
        }
    }?;
    Ok((root, Start::Trigger(triggers)))
}

fn forced_root(
    builder: &mut GrammarBuilder,
    shape: Shape,
    format: ToolCallFormat,
    tools: &[ToolSpec<'_>],
    turn: Turn<'_>,
) -> Result<(String, LazyTriggers), ApiError> {
    match shape {
        Shape::Coder | Shape::Harmony | Shape::Pairs | Shape::Olala | Shape::Recipient => Err(
            internal(format!("{}'s grammar is not lazy", format.as_str())),
        ),
        Shape::Json { array } => json::json_root(builder, format, tools, array),
        Shape::Wrapped(wrapper) => json::json_root(builder, format, tools, wrapper.is_array()),
        Shape::Bare => json::llama_root(builder, tools, turn),
        Shape::Elements => elements::elements_root(builder, format, tools),
        Shape::Named => named::named_root(builder, tools, turn),
        Shape::Headed => headed::headed_root(builder, format, tools, turn),
        Shape::Inkling => inkling::inkling_root(builder, tools),
        Shape::Python => lfm2::lfm2_root(builder, tools, turn),
        Shape::Cdata => minicpm5::minicpm5_root(builder, tools, turn),
    }
}

// ---- shared ----

/// `OPEN body CLOSE`, with the close omitted for the formats that end at
/// end-of-text.
pub(super) fn block(open: &str, body: &str, close: &str) -> String {
    let mut root = format!(r#""{}" {body}"#, escape(open));
    if !close.is_empty() {
        root.push_str(&format!(r#" "{}""#, escape(close)));
    }
    root
}

/// The lazy trigger for a format whose calls open with one marker.
pub(super) fn trigger(open: &str) -> Result<LazyTriggers, ApiError> {
    LazyTriggers::new()
        .with_word(open)
        .map_err(|e| internal(format!("tool-call trigger does not compile: {e}")))
        .map(LazyTriggers::mandatory)
}

/// The trigger under `tool_choice: "auto"`: the turn may end without it,
/// and a marker the vocabulary has one token for is that token.
pub(super) fn auto_trigger(open: &str) -> Result<LazyTriggers, ApiError> {
    LazyTriggers::new()
        .with_vocab_word(open)
        .map_err(|e| internal(format!("tool-call trigger does not compile: {e}")))
}

/// The tool's `parameters`, or the schema of a call that takes none
/// ([`crate::chat_template::states_parameters`]).
pub(super) fn parameters<'a>(tool: &ToolSpec<'a>) -> &'a Value {
    static EMPTY: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
    let stated = tool
        .parameters
        .filter(|p| crate::chat_template::states_parameters(p));
    stated.unwrap_or_else(|| {
        EMPTY.get_or_init(|| {
            serde_json::json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false,
            })
        })
    })
}

/// Every character of an argument's name reaches the grammar as a
/// literal, and several formats end the name at a `>` or a `"`. Held to
/// the same rule as a tool name rather than escaped into something the
/// checkpoint was never trained to write.
pub(super) fn check_key(tool: &str, key: &str) -> Result<(), ApiError> {
    let ok = !key.is_empty()
        && key.len() <= 64
        && key
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.');
    if ok {
        return Ok(());
    }
    Err(invalid(
        format!(
            "tool {tool:?} cannot be forced: its argument {key:?} is written into the wire format \
             as a bare name, and this server accepts only names of 1..=64 characters from \
             [A-Za-z0-9_.-] there"
        ),
        "tools",
    ))
}

pub(super) fn object_expected(tool: &str) -> ApiError {
    invalid(
        format!(
            "tool {tool:?} cannot be forced: this checkpoint's wire format writes a call's \
             arguments as named members, so its \"parameters\" must be an object schema"
        ),
        "tools",
    )
}

pub(super) fn untyped(tool: &str, key: &str, why: &str) -> ApiError {
    invalid(
        format!(
            "tool {tool:?} cannot be forced: its argument {key:?} cannot be given a value \
                 rule, because {why}"
        ),
        "tools",
    )
}

fn refused(format: ToolCallFormat, why: &str) -> ApiError {
    unsupported(format!(
        "tool_choice cannot be enforced for a {} checkpoint: {why}. Use tool_choice \"auto\", \
         which asks for a call in the prompt instead of forcing one.",
        format.as_str()
    ))
}
