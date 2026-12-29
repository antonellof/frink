//! Reasoning-effort levels and thinking states, learned from the
//! checkpoint's own template.
//!
//! A request's `reasoning_effort` reaches the template as the client
//! sent it, as llama-server passes it
//! (`tools/server/server-common.cpp`, `oaicompat_chat_params_parse`):
//! nothing here rewrites a value. What this module decides is what to
//! ADVERTISE on `/v1/models`, so a client picks a gear the template
//! really renders instead of guessing one.
//!
//! The effort levels are llama.cpp's (`common/jinja/caps.cpp`, the
//! `reasoning_effort_levels` capability): each candidate is rendered
//! and kept only when its prompt differs from the prompt of a level the
//! template does not know, because a level that renders the same as an
//! unknown one is not honoured. Levels that share a prompt are aliases
//! and the highest one is kept. A template that interpolates any string
//! and one that validates its vocabulary need no separate rule: both
//! answer the same question.
//!
//! `none` is a candidate too, as at the `ee467158` pin
//! (`common/jinja/caps.cpp:596`). It is the one level that is also a
//! switch: llama-server answers `reasoning_effort: "none"` by turning
//! thinking off, and passes `"none"` on to the template only when the
//! template lists it (`server-common.cpp:1657-1664`). Upstream keeps it
//! out of `reasoning_effort_rejected` for the same reason
//! (`caps.cpp:634-637`); frink has no rejected list, so that exception
//! has nothing to apply to here.
//!
//! Four families interpolate the level without checking it, so a probe
//! would call every candidate a level. llama.cpp states theirs instead
//! ([`FixedLevels`]) and answers a request for another one with an error,
//! and so does this.
//!
//! The thinking toggle (`off` / `on` / `adaptive`) is probed the same
//! way, by rendering the broadcast kwargs and comparing. That half, and
//! the gear list built from both, is ported from FreeToken's
//! `python/freetoken/tokenizer/effort.py` (Apache-2.0); see
//! `docs/THIRD_PARTY_NOTICES.md`.

use std::collections::BTreeMap;

use serde_json::{json, Map, Value};

/// One effort level a template may render distinctly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Effort {
    /// Thinking off, as a level the template may also render.
    None,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

/// The levels llama.cpp tries, lowest first (`common/jinja/caps.cpp`).
pub const EFFORT_CANDIDATES: [Effort; 7] = [
    Effort::None,
    Effort::Minimal,
    Effort::Low,
    Effort::Medium,
    Effort::High,
    Effort::XHigh,
    Effort::Max,
];

/// The level llama.cpp renders to see what a template does with a
/// value it does not know.
const UNKNOWN_EFFORT: &str = "REASONING_EFFORT_UNKNOWN";

impl Effort {
    /// The spelling a client sends and a template reads.
    pub fn as_str(self) -> &'static str {
        match self {
            Effort::None => "none",
            Effort::Minimal => "minimal",
            Effort::Low => "low",
            Effort::Medium => "medium",
            Effort::High => "high",
            Effort::XHigh => "xhigh",
            Effort::Max => "max",
        }
    }
}

/// The effort levels one checkpoint's template renders distinctly.
///
/// `levels` is llama.cpp's `reasoning_effort_levels`, lowest first.
/// `default` is the level whose prompt is the one the template renders
/// when no effort is sent, if any level's is: a template whose own
/// default is a value outside the candidates (Hy3's `no_think`), or the
/// same as an unknown value (Solar-Open's `high`), has none.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffortProfile {
    pub levels: Vec<Effort>,
    pub default: Option<Effort>,
    /// The levels are the family's ([`FixedLevels`]), so another
    /// candidate is refused rather than rendered.
    pub fixed: bool,
}

/// The levels llama.cpp states for a family whose template prints any
/// value it is given (`caps_set_reasoning_effort_levels`,
/// `common/parsers/{gpt-oss,llm-jp-harmony,olala,muse}.cpp`).
struct FixedLevels;

impl FixedLevels {
    fn of(source: &str) -> Option<&'static [Effort]> {
        use Effort::{High, Low, Medium, None as Off, XHigh};
        let has = |needle: &str| source.contains(needle);
        if has("<|channel_start|>") && has("<toolcalls>") {
            return Some(&[Off, Low, Medium, High]);
        }
        if has("<atem:function_calls>") && has("<|eom|>") {
            // Muse Spark and Muse Glimmer 1.5 map their levels themselves.
            return (has("reasoning_strength") && !has("reasoning_effort_map"))
                .then_some(&[Low, Medium, High, XHigh]);
        }
        (has("<|channel|>") || has("chat_format=llm-jp-harmony-v1")).then_some(&[Low, Medium, High])
    }
}

impl EffortProfile {
    /// Whether the template renders `level` distinctly.
    pub fn lists(&self, level: Effort) -> bool {
        self.levels.contains(&level)
    }

    /// Why llama-server refuses `effort` here (`server-common.cpp:1721-1725`):
    /// one of the candidates, and not one of the family's stated levels.
    /// `none` turns thinking off instead, and any other string is rendered
    /// as sent.
    pub fn refusal(&self, effort: &str) -> Option<String> {
        let level = EFFORT_CANDIDATES.iter().find(|e| e.as_str() == effort)?;
        if !self.fixed || *level == Effort::None || self.lists(*level) {
            return None;
        }
        let levels: Vec<&str> = self.levels.iter().map(|e| e.as_str()).collect();
        Some(format!(
            "reasoning_effort \"{effort}\" is not supported by the chat template, supported \
             levels: {}",
            levels.join(", ")
        ))
    }

    /// A template that renders no level distinctly.
    #[cfg(test)]
    pub fn inert() -> Self {
        EffortProfile {
            levels: Vec::new(),
            default: None,
            fixed: false,
        }
    }
}

/// Learn which effort levels a template renders distinctly.
///
/// `render(Some(level))` renders llama.cpp's probe (one user turn,
/// thinking on, the level as `reasoning_effort`) and `render(None)` the
/// same turn with no effort; an error means the template raised. The
/// rule is `common/jinja/caps.cpp`'s: a level that raises, or renders
/// what an unknown level renders, is not honoured, and of levels that
/// render alike the highest is kept.
///
/// `source` is the template's text: a family with [`FixedLevels`] has
/// those, and only its default is probed.
pub fn probe_effort_profile<E>(
    source: &str,
    mut render: impl FnMut(Option<&str>) -> Result<String, E>,
) -> EffortProfile {
    if let Some(levels) = FixedLevels::of(source) {
        let bare = render(None).ok();
        let default = levels.iter().copied().find(|level| {
            let rendered = render(Some(level.as_str())).ok();
            rendered.is_some() && rendered == bare
        });
        return EffortProfile {
            levels: levels.to_vec(),
            default,
            fixed: true,
        };
    }
    let unknown = render(Some(UNKNOWN_EFFORT)).ok();
    let mut levels: Vec<Effort> = Vec::new();
    let mut renders: Vec<String> = Vec::new();
    for level in EFFORT_CANDIDATES {
        let Ok(rendered) = render(Some(level.as_str())) else {
            continue;
        };
        if unknown.as_ref() == Some(&rendered) {
            continue;
        }
        match renders.iter().position(|r| *r == rendered) {
            Some(alias) => levels[alias] = level,
            None => {
                renders.push(rendered);
                levels.push(level);
            }
        }
    }
    let default = render(None)
        .ok()
        .and_then(|bare| renders.iter().position(|r| *r == bare))
        .map(|i| levels[i]);
    EffortProfile {
        levels,
        default,
        fixed: false,
    }
}

/// A checkpoint's thinking controls, learned by probing its template.
///
/// `toggleable`: the off/on broadcasts render differently.
/// `has_adaptive`: `thinking_mode: "adaptive"` is a third distinct
/// state. `default_state`: which state the bare render matches (`On`
/// when not toggleable, or when the bare render matches neither).
/// `reads_enable_thinking`: `enable_thinking` false and true render
/// differently, so the variable is a switch this template has. Inkling's
/// template never reads it: its only lever is the effort level (#745).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThinkingProfile {
    pub efforts: EffortProfile,
    pub toggleable: bool,
    pub reads_enable_thinking: bool,
    pub has_adaptive: bool,
    pub default_state: ThinkingState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkingState {
    On,
    Off,
    Adaptive,
}

/// Protocol-level thinking toggles, broadcast in every spelling the
/// ecosystem's templates read (`enable_thinking` bool: qwen / glm /
/// gemma / dsv4; `thinking_mode` string: minimax-m3). A Jinja template
/// ignores undeclared variables, so each one simply picks the knob it
/// knows -- no per-family routing needed.
pub fn thinking_off_kwargs() -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("enable_thinking".into(), json!(false));
    m.insert("thinking_mode".into(), json!("disabled"));
    m
}

/// What llama-server makes of `reasoning_effort: "none"`
/// (`server-common.cpp:1657-1664`): `enable_thinking` false, the one
/// switch it sets, and the effort itself only where the template lists
/// `none` as a level (`listed`). Not [`thinking_off_kwargs`]: upstream
/// sets no `thinking_mode`, so MiniMax-M3 stays in its own default.
///
/// The ONE place this is spelled: a request's top-level `none` resolves
/// to it and the `none` gear advertises it, less an `enable_thinking`
/// the template does not read ([`derive_think_gears`]).
pub fn none_kwargs(listed: bool) -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("enable_thinking".into(), json!(false));
    if listed {
        m.insert("reasoning_effort".into(), json!(Effort::None.as_str()));
    }
    m
}

pub fn thinking_on_kwargs() -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("enable_thinking".into(), json!(true));
    m.insert("thinking_mode".into(), json!("enabled"));
    m
}

pub fn thinking_adaptive_kwargs() -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("thinking_mode".into(), json!("adaptive"));
    m
}

/// The kwargs that put a template in the thinking state `name` names
/// (`off`, `on`, `adaptive`, any case), when the probe found that state
/// distinct on this template. `None` for anything else, including a
/// state the template does not have: such a name is an effort value
/// like any other and reaches the template as sent.
///
/// The ONE place a state name becomes kwargs: [`derive_think_gears`]
/// advertises these, and a request's `reasoning_effort` naming one of
/// them selects the same, so a gear in `supported_reasoning_efforts`
/// means one thing whichever way a client asks for it.
pub fn thinking_state_kwargs(profile: &ThinkingProfile, name: &str) -> Option<Map<String, Value>> {
    match name.trim().to_ascii_lowercase().as_str() {
        "off" if profile.toggleable => Some(thinking_off_kwargs()),
        "on" if profile.toggleable => Some(thinking_on_kwargs()),
        "adaptive" if profile.has_adaptive => Some(thinking_adaptive_kwargs()),
        _ => None,
    }
}

/// Learn a checkpoint's thinking-toggle behaviour by rendering the
/// broadcast kwargs through its template. `render(kwargs, tools)`
/// returns a comparable rendering and errors on rejection; a template
/// that rejects any toggle probe is treated as not toggleable.
pub fn probe_thinking_profile<E>(
    mut render: impl FnMut(&Map<String, Value>, Option<&[Value]>) -> Result<String, E>,
    efforts: EffortProfile,
) -> ThinkingProfile {
    let inert = |efforts: EffortProfile| ThinkingProfile {
        efforts,
        toggleable: false,
        reads_enable_thinking: false,
        has_adaptive: false,
        default_state: ThinkingState::On,
    };
    let (baseline, off, on) = match (
        render(&Map::new(), None),
        render(&thinking_off_kwargs(), None),
        render(&thinking_on_kwargs(), None),
    ) {
        (Ok(baseline), Ok(off), Ok(on)) => (baseline, off, on),
        // Can't observe the toggle; assume none.
        _ => return inert(efforts),
    };
    let toggleable = off != on;
    // The broadcasts set two variables; this asks about one, so a
    // template that reads only `thinking_mode` (MiniMax-M3) is
    // toggleable without reading `enable_thinking`.
    let switch = |value: bool| {
        let mut kwargs = Map::new();
        kwargs.insert("enable_thinking".into(), json!(value));
        kwargs
    };
    let reads_enable_thinking = match (render(&switch(false), None), render(&switch(true), None)) {
        (Ok(off), Ok(on)) => off != on,
        _ => false,
    };
    let mut has_adaptive = false;
    let mut adaptive: Option<String> = None;
    if toggleable {
        match render(&thinking_adaptive_kwargs(), None) {
            Ok(text) => {
                has_adaptive = text != off && text != on;
                adaptive = Some(text);
            }
            // Adaptive is not a state this template knows.
            Err(_) => has_adaptive = false,
        }
    }
    let mut default_state = ThinkingState::On;
    if toggleable {
        if baseline == off {
            default_state = ThinkingState::Off;
        } else if has_adaptive && adaptive.as_deref() == Some(baseline.as_str()) {
            default_state = ThinkingState::Adaptive;
        }
    }
    ThinkingProfile {
        efforts,
        toggleable,
        reads_enable_thinking,
        has_adaptive,
        default_state,
    }
}

/// What a checkpoint can be *asked for*, as a client would list it.
///
/// One flat vocabulary rather than two fields, because a client picking
/// a control does not care whether "off" is a toggle and "high" is a
/// level. Sending any of them as `reasoning_effort` selects it: a level
/// reaches the template as sent, and a state name is turned into its
/// kwargs by [`thinking_state_kwargs`].
///
/// `kwargs` is what makes the list usable without per-family knowledge:
/// it says, for each gear, exactly what `chat_template_kwargs` selects
/// it. A UI that has only the names still has to know that "off" means
/// broadcasting two booleans and "high" means a string, which is the
/// family knowledge this whole module exists to remove.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThinkGears {
    /// In the order a UI would show them: least thinking first.
    pub supported: Vec<String>,
    /// Which one the checkpoint is already in when asked for nothing,
    /// when one of them is. Always a member of `supported`.
    pub default: Option<String>,
    /// Per gear, the `chat_template_kwargs` that select it. Keyed by the
    /// same strings as `supported`.
    pub kwargs: BTreeMap<String, Map<String, Value>>,
    /// Whether the template has a switch that renders thinking off
    /// (`enable_thinking` or `thinking_mode`, [`ThinkingProfile::toggleable`]).
    /// Without one, a `none` gear is only the template's lowest effort
    /// level, and the model may still think at it: Inkling renders
    /// `none` as `Thinking effort level: 0`, as llama.cpp does (#745).
    pub off_switch: bool,
}

impl ThinkGears {
    /// A checkpoint that says nothing about thinking. Advertising an
    /// empty list would claim it was asked and answered "none"; this is
    /// the difference between "no gears" and "not a reasoning model".
    pub fn is_empty(&self) -> bool {
        self.supported.is_empty()
    }

    /// The kwargs that select `gear`, if it is on offer.
    pub fn kwargs_for(&self, gear: &str) -> Option<&Map<String, Value>> {
        self.kwargs.get(gear)
    }
}

/// The gears to advertise for one checkpoint, from its probed profile.
///
/// The build order is the whole content of this function, and it is
/// least-thinking-first: `off` if the template can be turned off,
/// `adaptive` if it has that third state, `on` when the template can be
/// turned on and no level reproduces thinking at its own default
/// effort, then the effort levels ascending. Only levels the template
/// renders distinctly are offered (llama.cpp's rule, see
/// [`probe_effort_profile`]), so DeepSeek-V4, whose template moves only
/// on `max`, offers `off`, `on` and `max`.
///
/// `parser_configured` covers the one case the template cannot speak
/// for: an always-thinking family whose template has no observable knob
/// at all, but which really does reason and whose output really is
/// being split. It advertises a single `on` gear with EMPTY kwargs --
/// there is nothing to send, and the point is only to let a client
/// label the state rather than show a reasoning model as having none.
///
/// A template with no toggle, no adaptive state, no distinct level and
/// no parser gets an EMPTY list. It is not a reasoning model with zero
/// gears; it is a model that was asked and had nothing to say, and a
/// client should see no such field rather than an empty one.
///
/// The default is the gear the bare render already matches: `off` or
/// `adaptive` when the probe found the template sitting in one of them,
/// then the level whose render the template's own is, then `on`. A
/// template whose own default is none of its gears (Hy3 defaults to
/// `no_think`, Solar-Open to a `high` it renders like an unknown value)
/// has no default rather than an invented one.
pub fn derive_think_gears(profile: &ThinkingProfile, parser_configured: bool) -> ThinkGears {
    let mut offered: Vec<(&str, Map<String, Value>)> = Vec::new();
    let efforts = &profile.efforts;
    let mut states = vec!["off", "adaptive"];
    if efforts.default.is_none() {
        states.push("on");
    }
    for state in states {
        if let Some(k) = thinking_state_kwargs(profile, state) {
            offered.push((state, k));
        }
    }
    for effort in efforts.levels.iter().copied() {
        // The toggle and the level are separate knobs: a template
        // that can be turned off needs to be told it is ON as well
        // as how hard, or selecting a level on a defaults-off
        // checkpoint renders with no reasoning block at all. `none`
        // is the exception: llama-server turns thinking OFF for it
        // whether or not the template toggles, and these are the
        // kwargs a request sending `reasoning_effort: "none"` resolves
        // to (`ChatCompletionRequest::resolve_template_kwargs`), less an
        // `enable_thinking` the template does not read (below).
        let k = if effort == Effort::None {
            none_kwargs(true)
        } else {
            let mut k = if profile.toggleable {
                thinking_on_kwargs()
            } else {
                Map::new()
            };
            k.insert("reasoning_effort".into(), json!(effort.as_str()));
            k
        };
        offered.push((effort.as_str(), k));
    }
    if offered.is_empty() && parser_configured {
        offered.push(("on", Map::new()));
    }
    // A gear advertises only what moves the template. An
    // `enable_thinking` it never reads renders nothing, and listing it
    // under `none` told a client that gear turns thinking off on a
    // template (Inkling) where it is only the lowest effort (#745). A
    // request that sends it anyway is served as llama-server serves it:
    // accepted, and the same bytes rendered.
    if !profile.reads_enable_thinking {
        for (_, k) in &mut offered {
            k.remove("enable_thinking");
        }
    }
    let supported: Vec<String> = offered.iter().map(|(g, _)| g.to_string()).collect();
    let kwargs: BTreeMap<String, Map<String, Value>> = offered
        .into_iter()
        .map(|(g, k)| (g.to_string(), k))
        .collect();

    let has = |gear: &str| supported.iter().any(|g| g == gear);
    let default = match profile.default_state {
        ThinkingState::Off if has("off") => Some("off"),
        ThinkingState::Adaptive if has("adaptive") => Some("adaptive"),
        _ => None,
    }
    .or_else(|| efforts.default.map(Effort::as_str))
    .or_else(|| has("on").then_some("on"))
    .map(str::to_string);

    ThinkGears {
        supported,
        default,
        kwargs,
        off_switch: profile.toggleable,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile(levels: &[Effort], default: Option<Effort>) -> EffortProfile {
        EffortProfile {
            levels: levels.to_vec(),
            default,
            fixed: false,
        }
    }

    /// A render closure for [`probe_effort_profile`] from a table: the
    /// prompt each value renders, `None` for no effort, and an error
    /// for a value the table does not list.
    fn table<'a>(
        rows: &'a [(Option<&'a str>, &'a str)],
    ) -> impl FnMut(Option<&str>) -> Result<String, ()> + 'a {
        move |effort| {
            rows.iter()
                .find(|(value, _)| *value == effort)
                .map(|(_, prompt)| prompt.to_string())
                .ok_or(())
        }
    }

    /// A template that interpolates any string (gpt-oss's `Reasoning:
    /// {{ reasoning_effort }}`) renders every candidate distinctly, and
    /// its own default is the level whose prompt it prints bare.
    #[test]
    fn an_interpolating_template_keeps_every_level() {
        let p = probe_effort_profile("", |effort| {
            Ok::<_, ()>(format!("Reasoning: {}", effort.unwrap_or("medium")))
        });
        assert_eq!(p.levels, EFFORT_CANDIDATES);
        assert_eq!(p.default, Some(Effort::Medium));
    }

    /// The families llama.cpp states levels for print any value, so the
    /// probe would keep all seven. A candidate outside the list is
    /// refused, `none` is a switch, and a string that is no candidate
    /// reaches the template.
    #[test]
    fn a_stated_family_has_its_levels_and_refuses_the_others() {
        use Effort::{High, Low, Medium, None as Off, XHigh};
        let rows: [(&str, &[Effort]); 4] = [
            ("<|channel|>", &[Low, Medium, High]),
            ("chat_format=llm-jp-harmony-v1", &[Low, Medium, High]),
            ("<|channel_start|><toolcalls>", &[Off, Low, Medium, High]),
            (
                "<atem:function_calls><|eom|>reasoning_strength",
                &[Low, Medium, High, XHigh],
            ),
        ];
        let print = |effort: Option<&str>| Ok::<_, ()>(effort.unwrap_or("medium").to_string());
        for (source, levels) in rows {
            let p = probe_effort_profile(source, print);
            assert_eq!(p.levels, levels, "{source}");
            assert_eq!(p.default, Some(Medium), "{source}");
            assert!(p
                .refusal("max")
                .is_some_and(|m| m.contains("low, medium, high")));
            assert!(p.refusal("minimal").is_some(), "{source}");
            for sent in ["none", "low", "no_think"] {
                assert_eq!(p.refusal(sent), Option::None, "{source} {sent}");
            }
        }
        let mapped = "<atem:function_calls><|eom|>reasoning_strength reasoning_effort_map";
        let p = probe_effort_profile(mapped, print);
        assert_eq!(p.levels, EFFORT_CANDIDATES);
        assert_eq!(p.refusal("max"), Option::None);
    }

    /// llama.cpp's rule: a level that renders what an unknown level
    /// renders is not honoured. DeepSeek-V4 moves only on `max`, so
    /// `max` is its one level, and its bare render (thinking on, no
    /// block) is no level's.
    #[test]
    fn a_level_rendering_like_an_unknown_one_is_dropped() {
        let p = probe_effort_profile("", |effort| {
            Ok::<_, ()>(
                if effort == Some("max") {
                    "MAX"
                } else {
                    "plain"
                }
                .to_string(),
            )
        });
        assert_eq!(p.levels, [Effort::Max]);
        assert_eq!(p.default, None);
    }

    /// Levels that render alike are aliases, and the highest is kept in
    /// the place of the first: Solar-Open's `minimal` and `low` both
    /// open an empty think block.
    #[test]
    fn aliases_keep_the_highest_level() {
        let p = probe_effort_profile("", |effort| {
            Ok::<_, ()>(
                match effort {
                    Some("minimal" | "low") => "short",
                    Some("xhigh" | "max") => "long",
                    _ => "plain",
                }
                .to_string(),
            )
        });
        assert_eq!(p.levels, [Effort::Low, Effort::Max]);
    }

    /// A validating template raises on what it does not know, unknown
    /// included, so every level it renders is kept. Hy3's own default
    /// (`no_think`) is none of them, so it has no default level.
    #[test]
    fn a_validating_template_keeps_what_it_renders() {
        let p = probe_effort_profile(
            "",
            table(&[
                (None, "no_think"),
                (Some("low"), "low"),
                (Some("high"), "high"),
            ]),
        );
        assert_eq!(p.levels, [Effort::Low, Effort::High]);
        assert_eq!(p.default, None);
    }

    /// A template that reads no effort renders every level as it
    /// renders an unknown one, and one that raises on everything
    /// renders none: both have no levels.
    #[test]
    fn a_template_that_ignores_or_refuses_effort_has_no_levels() {
        let same = probe_effort_profile("", |_| Ok::<_, ()>("same".to_string()));
        assert_eq!(same, EffortProfile::inert());
        let refuses = probe_effort_profile("", |_| Err::<String, _>(()));
        assert_eq!(refuses, EffortProfile::inert());
    }

    #[test]
    fn thinking_probe_reads_the_toggle_and_its_default() {
        let p = probe_thinking_profile(
            |kwargs, _tools| {
                let enabled = kwargs.get("enable_thinking").and_then(|v| v.as_bool());
                let mode = kwargs.get("thinking_mode").and_then(|v| v.as_str());
                Ok::<_, ()>(match (enabled, mode) {
                    (Some(false), _) => "off".to_string(),
                    (Some(true), _) => "on".to_string(),
                    (None, Some("adaptive")) => "adaptive".to_string(),
                    _ => "off".to_string(),
                })
            },
            EffortProfile::inert(),
        );
        assert!(p.toggleable);
        assert!(p.reads_enable_thinking);
        assert!(p.has_adaptive);
        assert_eq!(p.default_state, ThinkingState::Off);
    }

    #[test]
    fn a_template_with_no_toggle_defaults_to_on() {
        let p = probe_thinking_profile(
            |_kwargs, _tools| Ok::<_, ()>("same".to_string()),
            EffortProfile::inert(),
        );
        assert!(!p.toggleable);
        assert_eq!(p.default_state, ThinkingState::On);
    }

    fn thinking_profile(
        toggleable: bool,
        has_adaptive: bool,
        default_state: ThinkingState,
        efforts: EffortProfile,
    ) -> ThinkingProfile {
        // Every fixture below that toggles does it through
        // `enable_thinking`, as Qwen3 does.
        ThinkingProfile {
            efforts,
            toggleable,
            reads_enable_thinking: toggleable,
            has_adaptive,
            default_state,
        }
    }

    /// The build order is the content of the function, so the test is
    /// an equality on the whole list rather than a membership check.
    #[test]
    fn gears_are_built_least_thinking_first() {
        let gears = derive_think_gears(
            &thinking_profile(
                true,
                true,
                ThinkingState::Off,
                profile(&[Effort::Low, Effort::Medium, Effort::High], None),
            ),
            false,
        );
        assert_eq!(
            gears.supported,
            ["off", "adaptive", "on", "low", "medium", "high"]
        );
        assert_eq!(gears.default.as_deref(), Some("off"));
    }

    /// `on` names thinking at the template's own effort, so it is
    /// offered only when no level already renders that.
    #[test]
    fn a_toggle_offers_on_only_when_no_level_is_the_default() {
        let bare = derive_think_gears(
            &thinking_profile(true, false, ThinkingState::On, EffortProfile::inert()),
            false,
        );
        assert_eq!(bare.supported, ["off", "on"]);
        assert_eq!(bare.default.as_deref(), Some("on"));

        let graded = derive_think_gears(
            &thinking_profile(
                true,
                false,
                ThinkingState::On,
                profile(&[Effort::Low, Effort::High], Some(Effort::High)),
            ),
            false,
        );
        assert_eq!(graded.supported, ["off", "low", "high"]);
        assert_eq!(graded.default.as_deref(), Some("high"));
    }

    /// The distinction the acceptance criterion turns on: a checkpoint
    /// that says nothing about thinking advertises NOTHING, not an
    /// empty list, which would read as "asked, and it has no gears".
    #[test]
    fn a_checkpoint_that_grades_nothing_advertises_nothing() {
        let gears = derive_think_gears(
            &thinking_profile(false, false, ThinkingState::On, EffortProfile::inert()),
            false,
        );
        assert!(gears.is_empty());
        assert_eq!(gears.default, None);
    }

    /// No default is invented: a template whose own render is none of
    /// its levels (Hy3 defaults to `no_think`) advertises its levels
    /// and no default, rather than the top one.
    #[test]
    fn a_default_that_is_no_gear_is_not_advertised() {
        let gears = derive_think_gears(
            &thinking_profile(
                false,
                false,
                ThinkingState::On,
                profile(&[Effort::Low, Effort::High], None),
            ),
            false,
        );
        assert_eq!(gears.supported, ["low", "high"]);
        assert_eq!(gears.default, None);
    }

    /// The half a client cannot derive: what to SEND to select a gear.
    /// Without it a UI still has to know that "off" is two booleans and
    /// "high" is a string, which is the family knowledge this module
    /// exists to remove.
    #[test]
    fn every_advertised_gear_carries_the_kwargs_that_select_it() {
        let gears = derive_think_gears(
            &thinking_profile(
                true,
                true,
                ThinkingState::Off,
                profile(&[Effort::Low, Effort::High], Some(Effort::Low)),
            ),
            false,
        );
        assert_eq!(gears.supported, ["off", "adaptive", "low", "high"]);
        for gear in &gears.supported {
            assert!(gears.kwargs_for(gear).is_some(), "{gear} has no kwargs");
        }
        assert_eq!(
            gears.kwargs_for("off").unwrap()["enable_thinking"],
            json!(false)
        );
        // A gear on a toggleable template must also say "and turn it
        // on": selecting `high` on a defaults-off checkpoint otherwise
        // renders with no reasoning block at all.
        let high = gears.kwargs_for("high").unwrap();
        assert_eq!(high["reasoning_effort"], json!("high"));
        assert_eq!(high["enable_thinking"], json!(true));
    }

    /// A state gear sent as `reasoning_effort` selects the same kwargs
    /// it advertises, in any case; a state the template lacks, or a
    /// level, is not a state.
    #[test]
    fn a_state_name_selects_what_its_gear_advertises() {
        let p = thinking_profile(true, true, ThinkingState::Off, EffortProfile::inert());
        let gears = derive_think_gears(&p, false);
        for gear in ["off", "adaptive", "on"] {
            assert_eq!(
                thinking_state_kwargs(&p, gear).as_ref(),
                gears.kwargs_for(gear),
                "{gear}"
            );
        }
        assert_eq!(
            thinking_state_kwargs(&p, " On "),
            Some(thinking_on_kwargs())
        );
        assert_eq!(thinking_state_kwargs(&p, "high"), None);
        let untoggled = thinking_profile(false, false, ThinkingState::On, EffortProfile::inert());
        assert_eq!(thinking_state_kwargs(&untoggled, "on"), None);
    }

    /// A template with no toggle does not need to be told it is on --
    /// it always is -- so the gear carries the effort alone.
    #[test]
    fn a_gear_on_an_untoggleable_template_carries_only_the_effort() {
        let gears = derive_think_gears(
            &thinking_profile(
                false,
                false,
                ThinkingState::On,
                profile(&[Effort::Low, Effort::High], None),
            ),
            false,
        );
        let low = gears.kwargs_for("low").unwrap();
        assert_eq!(low.len(), 1);
        assert_eq!(low["reasoning_effort"], json!("low"));
    }

    /// #715: `none` is probed first, as at the pin, and its gear sets
    /// `enable_thinking` false on any template that reads the variable,
    /// toggle or not, since llama-server does for
    /// `reasoning_effort: "none"` whatever else the template reads.
    #[test]
    fn a_none_level_is_probed_and_its_gear_turns_thinking_off() {
        assert_eq!(EFFORT_CANDIDATES[0], Effort::None);
        let p = probe_effort_profile(
            "",
            table(&[
                (Some("REASONING_EFFORT_UNKNOWN"), "fallback"),
                (Some("none"), "none"),
                (Some("low"), "low"),
            ]),
        );
        assert_eq!(p.levels, [Effort::None, Effort::Low]);
        for toggleable in [false, true] {
            let mut profile = thinking_profile(toggleable, false, ThinkingState::On, p.clone());
            profile.reads_enable_thinking = true;
            let gears = derive_think_gears(&profile, false);
            let none = gears.kwargs_for("none").expect("a none gear");
            // llama-server's two: no `thinking_mode`, which it never sets.
            assert_eq!(none, &none_kwargs(true), "toggleable {toggleable}");
            assert_eq!(none.len(), 2);
            assert_eq!(none["reasoning_effort"], json!("none"));
            assert_eq!(none["enable_thinking"], json!(false));
            assert_eq!(gears.off_switch, toggleable);
        }
    }

    /// #745: Inkling's template reads `reasoning_effort` and never
    /// `enable_thinking`, so `none` is its lowest effort, not a switch.
    /// Its gear advertises the effort alone, and the gears say the
    /// template has no off switch, so a client can label `none` as what
    /// it is. The probe learns both from the renders: an
    /// `enable_thinking` that moves nothing is not read.
    ///
    /// Sabotage: drop the `enable_thinking` removal in
    /// `derive_think_gears` and the `none` gear has two keys again.
    #[test]
    fn a_none_gear_drops_an_enable_thinking_the_template_does_not_read() {
        let inkling = |kwargs: &Map<String, Value>, _tools: Option<&[Value]>| {
            let level = match kwargs.get("reasoning_effort").and_then(Value::as_str) {
                Some("none") => "0",
                Some("low") => "0.2",
                _ => "0.9",
            };
            Ok::<_, ()>(format!("Thinking effort level: {level}"))
        };
        let efforts = probe_effort_profile("", |effort| {
            let mut kwargs = Map::new();
            if let Some(effort) = effort {
                kwargs.insert("reasoning_effort".into(), json!(effort));
            }
            inkling(&kwargs, None)
        });
        assert_eq!(efforts.levels, [Effort::None, Effort::Low]);
        let profile = probe_thinking_profile(inkling, efforts);
        assert!(!profile.toggleable);
        assert!(!profile.reads_enable_thinking);
        let gears = derive_think_gears(&profile, true);
        assert_eq!(gears.supported, ["none", "low"]);
        let none = gears.kwargs_for("none").expect("a none gear");
        assert_eq!(none.len(), 1, "{none:?}");
        assert_eq!(none["reasoning_effort"], json!("none"));
        assert!(!gears.off_switch);
    }

    /// A template that reads only `thinking_mode` (MiniMax-M3) is
    /// toggleable, and its gears carry no `enable_thinking` either.
    #[test]
    fn a_toggle_read_through_thinking_mode_alone_advertises_only_that() {
        let profile = probe_thinking_profile(
            |kwargs, _tools| {
                Ok::<_, ()>(
                    kwargs
                        .get("thinking_mode")
                        .and_then(Value::as_str)
                        .unwrap_or("enabled")
                        .to_string(),
                )
            },
            EffortProfile::inert(),
        );
        assert!(profile.toggleable);
        assert!(!profile.reads_enable_thinking);
        let gears = derive_think_gears(&profile, false);
        assert!(gears.off_switch);
        let off = gears.kwargs_for("off").expect("an off gear");
        assert_eq!(off.len(), 1, "{off:?}");
        assert_eq!(off["thinking_mode"], json!("disabled"));
    }

    /// The case the template cannot speak for. An always-thinking
    /// family really does reason and its output really is being split;
    /// advertising nothing would show it as a model with no gears.
    #[test]
    fn an_always_thinking_family_with_no_knob_still_advertises_its_state() {
        let profile = thinking_profile(false, false, ThinkingState::On, EffortProfile::inert());

        let unparsed = derive_think_gears(&profile, false);
        assert!(unparsed.is_empty(), "nothing reasons and nothing is parsed");

        let parsed = derive_think_gears(&profile, true);
        assert_eq!(parsed.supported, ["on"]);
        assert_eq!(parsed.default.as_deref(), Some("on"));
        // Empty, deliberately: there is nothing to send. The gear
        // exists so a client can LABEL the state, not select it.
        assert!(parsed.kwargs_for("on").unwrap().is_empty());
    }

    /// A default that names a gear outside the advertised list would
    /// be unaskable; the adaptive state is only the default when it is
    /// actually offered.
    #[test]
    fn the_default_is_always_a_member_of_the_advertised_list() {
        let gears = derive_think_gears(
            &thinking_profile(
                false,
                false,
                ThinkingState::Adaptive,
                profile(&[Effort::Low, Effort::Medium], Some(Effort::Medium)),
            ),
            false,
        );
        assert!(!gears.supported.contains(&"adaptive".to_string()));
        assert_eq!(gears.default.as_deref(), Some("medium"));
        assert!(gears
            .default
            .as_ref()
            .is_some_and(|d| gears.supported.contains(d)));
    }
}
