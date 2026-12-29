//! frink-server's prompt for a request, held to llama-server's.
//!
//! `tools/oracle/chat_renders.py` renders each request in
//! `tests/llama_renders/shapes.json` through llama.cpp's own chat code at
//! the pin (`tools/oracle/chat_render.cpp`): llama-server's flag parser
//! and defaults, and the body handled as its `/v1/chat/completions`
//! handler handles it. Here the same request takes this server's path:
//! the flags parsed and resolved as `frink-server` resolves its own, the
//! body read as a [`ChatCompletionRequest`], then
//! `resolve_template_kwargs` and `render_prompt`. A byte that differs is
//! a token that differs.
//!
//! [`checked_in_renders_match_libllama`] runs on every PR over
//! `tests/llama_renders`, whose renders CI's oracle job regenerates from
//! the pin and fails on if one moved. [`census`], ignored, runs every
//! template llama.cpp bundles, from the renders `scripts/oracle.sh`
//! writes to `FRINK_LLAMA_RENDERS`. Both hold frink to
//! `known_differences.txt`, the pairs that differ today and the issue
//! tracking each: a new difference fails, and so does a listed one that
//! has stopped differing. Beside the prompts, each template's
//! `supports_thinking` (the default of `enable_thinking`) is held to
//! llama.cpp's own answer wherever the template reads the variable, and
//! the effort levels frink probes (what `/v1/models` advertises) to its
//! `reasoning_effort_levels`, and what a template is given a message's
//! content as (a string, a list of parts, or either) to its capabilities.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use clap::Parser as _;
use serde_json::Value;

use crate::chat_template::PromptTemplate;
use crate::ChatCompletionRequest;

#[derive(serde::Deserialize)]
struct Spec {
    bos_token: String,
    eos_token: String,
    shapes: Vec<Shape>,
}

#[derive(serde::Deserialize)]
struct Shape {
    name: String,
    flags: Vec<String>,
    body: Value,
    /// The only templates it is asked of, by name; every one when absent.
    #[serde(default)]
    templates: Option<Vec<String>>,
}

fn spec() -> Spec {
    serde_json::from_str(include_str!("../tests/llama_renders/shapes.json"))
        .expect("tests/llama_renders/shapes.json")
}

/// A served name that says nothing about the model.
const UNNAMED: &str = "oracle";

/// What this server renders for one request, or why it refuses.
fn frink_prompt(source: &str, spec: &Spec, shape: &Shape) -> Result<String, String> {
    frink_prompt_as(UNNAMED, source, spec, shape)
}

/// [`frink_prompt`] for a checkpoint served as `name`, which only a
/// continued message's render reads: a name can say which format a thought
/// has.
fn frink_prompt_as(name: &str, source: &str, spec: &Spec, shape: &Shape) -> Result<String, String> {
    let argv = std::iter::once("frink-server".to_string()).chain(shape.flags.iter().cloned());
    let args = crate::ServerArgs::try_parse_from(argv).map_err(|e| format!("flags: {e}"))?;
    let flags = crate::cli::template_flags(&args).map_err(|e| format!("flags: {e}"))?;
    let template =
        PromptTemplate::as_served(source, &spec.bos_token, &spec.eos_token, flags.kwargs);
    let mut body = shape.body.clone();
    body["model"] = Value::from(name);
    send_images(&mut body);
    let mut request: ChatCompletionRequest =
        serde_json::from_value(body).map_err(|e| format!("body: {e}"))?;
    request.prompt_hints = request.prompt_hints.or(args.prompt_hints);
    let kwargs = request
        .resolve_template_kwargs(&template)
        .map_err(|e| format!("{e:?}"))?;
    request
        .render_prompt(&request.messages, &template, &request.tools, kwargs, name)
        .map(|prompt| {
            let marker = prompt.media().map(|m| m.marker.clone());
            let text = prompt.into_text();
            marker.map_or(text.clone(), |m| text.replace(&m, MARKER))
        })
        .map_err(|e| format!("{e:?}"))
}

/// The marker the shapes put where an image goes.
const MARKER: &str = "<__media__>";

/// A shape holds llama.cpp's own `media_marker` part, what its server has
/// made of an image before it renders. A client sends an image, so each is
/// put back as one, for this server to make the marker of.
fn send_images(body: &mut Value) {
    let messages = body["messages"].as_array_mut().expect("messages");
    for part in messages
        .iter_mut()
        .filter_map(|m| m["content"].as_array_mut())
        .flatten()
        .filter(|part| part["type"] == "media_marker")
    {
        *part = serde_json::json!({"type": "image_url",
            "image_url": {"url": crate::media::tests::png_data_uri("small")}});
    }
}

/// Where frink gives a template its content in another shape than
/// llama.cpp does.
fn content_disagreement(dir: &Path, name: &str, source: &str, spec: &Spec) -> Option<String> {
    use frink_models::chat_template::content::ContentShape;
    let llama = std::fs::read_to_string(dir.join(name).join("content")).ok()?;
    let template = frink_models::chat_template::ChatTemplate::from_jinja(source).ok()?;
    let frink = frink_models::chat_template::reshape::Reshape::for_template(
        &template,
        Some(&spec.bos_token),
        Some(&spec.eos_token),
    )
    .content;
    let same = match llama.trim() {
        "parts" => frink == ContentShape::Parts,
        "either" => frink == ContentShape::Either,
        // "neither" is TranslateGemma's, whose own rewrite joins the parts.
        _ => frink == ContentShape::Text,
    };
    (!same).then(|| format!("frink gives content as {frink:?}, llama.cpp {llama}"))
}

/// Where frink's `supports_thinking` is not llama.cpp's, on a template
/// whose one-turn prompt reads `enable_thinking`. Elsewhere the answer
/// never reaches a prompt.
fn thinking_disagreement(dir: &Path, name: &str, source: &str, spec: &Spec) -> Option<String> {
    let llama = std::fs::read_to_string(dir.join(name).join("supports_thinking")).ok()?;
    let llama = llama.trim() == "true";
    let template = frink_models::chat_template::ChatTemplate::from_jinja(source).ok()?;
    let render = |on: bool| {
        let mut extra = serde_json::Map::new();
        extra.insert("enable_thinking".to_string(), Value::Bool(on));
        template.render(
            &[serde_json::json!({"role": "user", "content": "hi"})],
            &frink_models::chat_template::RenderOptions {
                add_generation_prompt: true,
                bos_token: Some(spec.bos_token.clone()),
                eos_token: Some(spec.eos_token.clone()),
                extra,
                ..Default::default()
            },
        )
    };
    let reads = matches!((render(false), render(true)), (Ok(off), Ok(on)) if off != on);
    let frink = template.supports_thinking(Some(&spec.bos_token), Some(&spec.eos_token));
    (reads && frink != llama)
        .then(|| format!("frink says supports_thinking {frink}, llama.cpp {llama}"))
}

/// Where the effort levels frink probed are not llama.cpp's
/// `reasoning_effort_levels`, the list `/v1/models` advertises gears
/// from.
fn levels_disagreement(dir: &Path, name: &str, source: &str, spec: &Spec) -> Option<String> {
    let llama = std::fs::read_to_string(dir.join(name).join("reasoning_effort_levels")).ok()?;
    let llama: Vec<String> = serde_json::from_str(&llama).expect("a JSON array of levels");
    let frink = frink_levels(source, spec);
    (frink != llama).then(|| format!("frink probes {frink:?}, llama.cpp {llama:?}"))
}

fn frink_levels(source: &str, spec: &Spec) -> Vec<String> {
    PromptTemplate::as_served(source, &spec.bos_token, &spec.eos_token, Default::default())
        .efforts()
        .levels
        .iter()
        .map(|e| e.as_str().to_string())
        .collect()
}

/// libllama's answer, as `chat_renders.py` wrote it, or a refusal where
/// the template dropped or repeated an image: llama-server counts the
/// markers when it tokenizes the prompt (`mtmd_tokenize`).
fn llama_prompt(dir: &Path, template: &str, shape: &Shape) -> Result<String, String> {
    let rendered = dir.join(template);
    let images = shape.body.to_string().matches(MARKER).count();
    let shape = &shape.name;
    match std::fs::read(rendered.join(format!("{shape}.prompt"))) {
        Ok(bytes) => {
            let prompt = String::from_utf8(bytes).expect("a render is UTF-8");
            match prompt.matches(MARKER).count() {
                markers if markers != images => {
                    Err(format!("{markers} markers for {images} images"))
                }
                _ => Ok(prompt),
            }
        }
        Err(_) => Err(
            std::fs::read_to_string(rendered.join(format!("{shape}.error")))
                .unwrap_or_else(|_| panic!("{template}/{shape}: neither .prompt nor .error")),
        ),
    }
}

/// Where two renders part, with a little of each side.
fn first_difference(frink: &str, llama: &str) -> String {
    let at = frink
        .bytes()
        .zip(llama.bytes())
        .position(|(a, b)| a != b)
        .unwrap_or(frink.len().min(llama.len()));
    let around = |s: &str| {
        let start = s.floor_char_boundary(at.saturating_sub(40));
        let end = s.ceil_char_boundary((at + 60).min(s.len()));
        format!("{:?}", &s[start..end])
    };
    format!(
        "byte {at}: frink {} | llama.cpp {}",
        around(frink),
        around(llama)
    )
}

/// Where frink's prompt, or its refusal, is not llama.cpp's.
fn difference(frink: Result<String, String>, llama: &Result<String, String>) -> Option<String> {
    match (frink, llama) {
        (Ok(a), Ok(b)) if a == *b => None,
        (Err(_), Err(_)) => None,
        (Ok(a), Ok(b)) => Some(first_difference(&a, b)),
        (Err(e), Ok(_)) => Some(format!("frink refuses what llama.cpp renders: {e}")),
        (Ok(_), Err(e)) => Some(format!(
            "frink renders what llama.cpp refuses: {}",
            e.trim()
        )),
    }
}

/// The renders in `dir`: how many (template, request) pairs were
/// compared, the templates, and each pair where frink and libllama
/// disagree, keyed `template/request`. Each is rendered for a checkpoint
/// served under the template's name and under [`UNNAMED`]; the key of a
/// difference under one of them only ends in `:named` or `:unnamed`.
struct Census {
    checked: usize,
    templates: BTreeSet<String>,
    differ: BTreeMap<String, String>,
}

fn census_of(dir: &Path) -> Census {
    let spec = spec();
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "jinja"))
        .collect();
    paths.sort();
    assert!(!paths.is_empty(), "no templates in {}", dir.display());
    let mut census = Census {
        checked: 0,
        templates: BTreeSet::new(),
        differ: BTreeMap::new(),
    };
    for path in &paths {
        let name = path.file_stem().unwrap().to_str().unwrap().to_string();
        let source = std::fs::read_to_string(path).unwrap();
        for shape in &spec.shapes {
            if shape.templates.as_ref().is_some_and(|t| !t.contains(&name)) {
                continue;
            }
            census.checked += 1;
            let llama = llama_prompt(dir, &name, shape);
            let differs = |served: &str| {
                let frink = frink_prompt_as(served, &source, &spec, shape);
                difference(frink, &llama)
            };
            // A difference under one name only has a key of its own, so
            // listing it hides nothing under the other.
            let (key, line) = match (differs(&name), differs(UNNAMED)) {
                (None, None) => continue,
                (Some(line), None) => (":named", format!("served as {name}: {line}")),
                (None, Some(line)) => (":unnamed", format!("served as {UNNAMED}: {line}")),
                (Some(named), Some(other)) if named == other => ("", named),
                (Some(named), Some(other)) => (
                    "",
                    format!("served as {name}: {named}; served as {UNNAMED}: {other}"),
                ),
            };
            let key = format!("{name}/{}{key}", shape.name);
            census.differ.insert(key, line);
        }
        if let Some(line) = thinking_disagreement(dir, &name, &source, &spec) {
            census
                .differ
                .insert(format!("{name}/supports_thinking"), line);
        }
        if let Some(line) = content_disagreement(dir, &name, &source, &spec) {
            census.differ.insert(format!("{name}/content"), line);
        }
        if let Some(line) = levels_disagreement(dir, &name, &source, &spec) {
            census
                .differ
                .insert(format!("{name}/reasoning_effort_levels"), line);
        }
        census.templates.insert(name);
    }
    census
}

/// `tests/llama_renders/known_differences.txt`: `template/request` to
/// the issue that tracks it, or to `deviation:<name>`, a difference
/// `docs/API.md` or `docs/CLI.md` lists as deliberate.
fn known_differences() -> BTreeMap<String, String> {
    include_str!("../tests/llama_renders/known_differences.txt")
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            let (key, issue) = l.split_once(' ').expect("`template/request #issue`");
            (key.to_string(), issue.trim().to_string())
        })
        .collect()
}

/// Every difference must be a known one, and every known one for these
/// templates must still differ. `whole` is the census over everything
/// the pin bundles, where a known line naming a template it no longer
/// bundles is stale too.
fn hold_to_libllama(dir: &Path, whole: bool) {
    let census = census_of(dir);
    let known = known_differences();
    let unknown: Vec<String> = census
        .differ
        .iter()
        .filter(|(key, _)| !known.contains_key(*key))
        .map(|(key, line)| format!("{key}: {line}"))
        .collect();
    let stale: Vec<&String> = known
        .keys()
        .filter(|key| {
            let template = key.split('/').next().unwrap();
            (whole || census.templates.contains(template)) && !census.differ.contains_key(*key)
        })
        .collect();
    let mut by_issue: BTreeMap<&str, usize> = BTreeMap::new();
    for key in census.differ.keys() {
        let issue = known.get(key).map_or("not listed", String::as_str);
        *by_issue.entry(issue).or_default() += 1;
    }
    println!(
        "{} of {} prompts differ from libllama's: {by_issue:?}",
        census.differ.len(),
        census.checked
    );
    let mut report = String::new();
    if !unknown.is_empty() {
        let _ = writeln!(report, "{} prompts differ from libllama's:", unknown.len());
        for line in &unknown {
            let _ = writeln!(report, "  {line}");
        }
    }
    if !stale.is_empty() {
        let _ = writeln!(
            report,
            "{} lines of known_differences.txt now match libllama, delete them:",
            stale.len()
        );
        for key in &stale {
            let _ = writeln!(report, "  {key}");
        }
    }
    assert!(report.is_empty(), "{report}");
}

/// FRINK_TEST_CHAT_TEMPLATE_NOW pins `strftime_now`, to the time the
/// renders were made.
fn pin_clock(dir: &Path) {
    let at = std::fs::read_to_string(dir.join("rendered_at"))
        .expect("rendered_at, which chat_renders.py --all writes");
    // SAFETY: the census runs alone (ignored, run by name), and nothing
    // else in it reads the environment concurrently.
    unsafe { std::env::set_var("FRINK_TEST_CHAT_TEMPLATE_NOW", at.trim()) };
}

/// The templates #508 is about, and the requests that tell keeping a
/// thought from dropping it.
#[test]
fn checked_in_renders_match_libllama() {
    // No checked-in template prints the date (chat_renders.py refuses
    // one), so the clock is left alone.
    hold_to_libllama(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/llama_renders"),
        false,
    );
}

/// A row is an open issue or a deviation the docs name, so nothing sits
/// in the list as deliberate without saying why.
#[test]
fn every_listed_difference_names_an_issue_or_a_documented_deviation() {
    // Read, not included: an `include_str!` outside the crate would not
    // build from the published package.
    let docs: String = ["API.md", "CLI.md"]
        .iter()
        .map(|doc| {
            std::fs::read_to_string(
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../docs")
                    .join(doc),
            )
            .unwrap_or_else(|e| panic!("docs/{doc}: {e}"))
        })
        .collect();
    for (key, reason) in known_differences() {
        let issue = reason
            .strip_prefix('#')
            .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()));
        let deviation = reason
            .strip_prefix("deviation:")
            .is_some_and(|name| !name.is_empty() && docs.contains(&format!("`{reason}`")));
        assert!(
            issue || deviation,
            "{key} {reason}: neither #<issue> nor a deviation docs/API.md or docs/CLI.md names"
        );
    }
}

/// Every template llama.cpp bundles, from `scripts/oracle.sh`'s renders.
#[test]
#[ignore = "needs FRINK_LLAMA_RENDERS, the renders scripts/oracle.sh makes from the pin"]
fn census() {
    let dir = PathBuf::from(
        std::env::var("FRINK_LLAMA_RENDERS")
            .expect("FRINK_LLAMA_RENDERS: a chat_renders.py --all output"),
    );
    pin_clock(&dir);
    hold_to_libllama(&dir, true);
}

/// The templates #677 is about that print the date, so their renders
/// cannot be checked in beside the others (`chat_renders.py` refuses
/// them): copies of llama.cpp's `models/templates` at the pin, whose
/// levels the census holds to libllama's.
const DATED_EFFORT_TEMPLATES: [(&str, &str); 3] = [
    (
        "muse-spark",
        include_str!("../tests/effort_templates/muse-spark.jinja"),
    ),
    (
        "upstage-Solar-Open-100B",
        include_str!("../tests/effort_templates/upstage-Solar-Open-100B.jinja"),
    ),
    (
        "openai-gpt-oss-120b",
        include_str!("../tests/effort_templates/openai-gpt-oss-120b.jinja"),
    ),
];

fn effort_template(name: &str) -> String {
    if let Some((_, source)) = DATED_EFFORT_TEMPLATES.iter().find(|(n, _)| *n == name) {
        return source.to_string();
    }
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/llama_renders")
        .join(format!("{name}.jinja"));
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// What `/v1/models` advertises is exactly the levels the template
/// renders distinctly (llama.cpp's `reasoning_effort_levels`, held to
/// libllama by `checked_in_renders_match_libllama` and the census),
/// plus the thinking states it has, and a default only where the bare
/// render is one of them. Before #677 an interpolating template was
/// capped to a fixed ladder (DeepSeek-V4 offered `xhigh` but not `max`,
/// the one level that moves its prompt) and the default fell to the top
/// gear when the bare render matched none (Hy3, Solar-Open).
#[test]
fn the_advertised_gears_are_what_the_template_renders() {
    let spec = spec();
    let cases: [(&str, &[&str], Option<&str>); 8] = [
        ("deepseek-ai-DeepSeek-V4", &["off", "on", "max"], Some("on")),
        (
            "deepseek-ai-DeepSeek-V4-Flash-0731",
            &["off", "on", "high", "max"],
            Some("on"),
        ),
        ("muse-spark", &["minimal", "low", "medium", "high"], None),
        ("upstage-Solar-Open-100B", &["low"], None),
        ("tencent-Hy3", &["low", "high"], None),
        ("Cohere2MoE", &["none"], None),
        ("MiniMax-M3", &["off", "adaptive", "on"], Some("adaptive")),
        (
            "openai-gpt-oss-120b",
            &["low", "medium", "high"],
            Some("medium"),
        ),
    ];
    for (name, supported, default) in cases {
        let template = PromptTemplate::as_served(
            &effort_template(name),
            &spec.bos_token,
            &spec.eos_token,
            Default::default(),
        );
        let gears = template.think_gears(false);
        assert_eq!(gears.supported, supported, "{name}");
        assert_eq!(gears.default.as_deref(), default, "{name}");
    }
}

/// The prompt a request renders on one of the templates above.
fn effort_prompt(name: &str, flags: &[&str], body: Value) -> Result<String, String> {
    let shape = Shape {
        name: "effort".to_string(),
        flags: flags.iter().map(|f| f.to_string()).collect(),
        body,
        templates: None,
    };
    frink_prompt(&effort_template(name), &spec(), &shape)
}

/// A level the family does not have is a 400 that names the ones it has,
/// and one it has is rendered. `none` leaves the template's own default
/// (`server-common.cpp:1710-1726`).
#[test]
fn a_level_the_family_does_not_have_is_refused_by_name() {
    let ask = |effort: &str| {
        let body = serde_json::json!({"reasoning_effort": effort,
            "messages": [{"role": "user", "content": "hi"}]});
        effort_prompt("openai-gpt-oss-120b", &[], body)
    };
    for effort in ["minimal", "xhigh", "max"] {
        let refused = ask(effort).expect_err(effort);
        assert!(refused.contains("(400,"), "{refused}");
        assert!(
            refused.contains("supported levels: low, medium, high"),
            "{refused}"
        );
    }
    assert!(ask("low").unwrap().contains("Reasoning: low"));
    assert!(ask("none").unwrap().contains("Reasoning: medium"));
}

/// A requested effort reaches the template as sent, as llama-server
/// passes it. `max` used to be rewritten to `xhigh` on DeepSeek-V4,
/// which never rendered its one effort block, and `minimal` to `low`
/// on muse-spark (strength 16 instead of 1). The checked-in shapes hold
/// DeepSeek-V4 to libllama byte for byte; these two print the date.
#[test]
fn a_requested_effort_reaches_the_template_as_sent() {
    let user = serde_json::json!([{"role": "user", "content": "hi"}]);
    let muse = effort_prompt(
        "muse-spark",
        &[],
        serde_json::json!({"messages": user, "reasoning_effort": "minimal"}),
    )
    .unwrap();
    assert!(muse.contains("Reasoning strength: 1."), "{muse}");

    // `frink run` hands `--reasoning-effort` to the template untouched;
    // the server does the same, so the two render one prompt.
    let flag = effort_prompt(
        "openai-gpt-oss-120b",
        &["--reasoning-effort", "minimal"],
        serde_json::json!({"messages": user}),
    )
    .unwrap();
    assert!(flag.contains("Reasoning: minimal"), "{flag}");

    // A value the template does not know is its business, as upstream:
    // gpt-oss prints it, and Hy3 raises.
    let odd = effort_prompt(
        "openai-gpt-oss-120b",
        &[],
        serde_json::json!({"messages": user, "reasoning_effort": "High"}),
    )
    .unwrap();
    assert!(odd.contains("Reasoning: High"), "{odd}");
    assert!(effort_prompt(
        "tencent-Hy3",
        &[],
        serde_json::json!({"messages": user, "reasoning_effort": "medium"}),
    )
    .is_err());
}

/// `on` and `adaptive` are advertised as gears on MiniMax-M3, so
/// sending either as `reasoning_effort` selects what its advertised
/// kwargs select, rather than reaching the template as an effort it
/// does not read.
#[test]
fn a_state_gear_sent_as_reasoning_effort_renders_its_kwargs() {
    let name = "MiniMax-M3";
    let spec = spec();
    let gears = PromptTemplate::as_served(
        &effort_template(name),
        &spec.bos_token,
        &spec.eos_token,
        Default::default(),
    )
    .think_gears(false);
    let user = serde_json::json!([{"role": "user", "content": "hi"}]);
    for gear in ["on", "adaptive", "off"] {
        let by_name = effort_prompt(
            name,
            &[],
            serde_json::json!({"messages": user, "reasoning_effort": gear}),
        )
        .unwrap();
        let by_kwargs = effort_prompt(
            name,
            &[],
            serde_json::json!({"messages": user, "chat_template_kwargs": gears.kwargs_for(gear)}),
        )
        .unwrap();
        assert_eq!(by_name, by_kwargs, "{gear}");
    }
    let on = effort_prompt(
        name,
        &[],
        serde_json::json!({"messages": user, "reasoning_effort": "on"}),
    )
    .unwrap();
    let adaptive = effort_prompt(
        name,
        &[],
        serde_json::json!({"messages": user, "reasoning_effort": "adaptive"}),
    )
    .unwrap();
    assert_ne!(on, adaptive, "the two states render alike");
}
