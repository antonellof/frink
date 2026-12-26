//! Every field the server reads from a request is named in
//! `docs/API.md`, which says that a field it does not name is dropped.
//!
//! The fields are read from the source: each `Deserialize` struct whose
//! name ends in `Request`, `Query` or `Body`, and the structs their
//! fields hold. What it cannot see is a field looked up in a raw JSON
//! value, or whether the page says the right thing about a name.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Deserialized by clients of the server, not by the server.
const RESPONSES: [&str; 1] = ["RecentRequest"];

fn sources(dir: &Path, out: &mut Vec<String>) {
    for entry in std::fs::read_dir(dir).expect("a source directory") {
        let path = entry.expect("entry").path();
        if path.is_dir() {
            sources(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(std::fs::read_to_string(&path).expect("utf-8"));
        }
    }
}

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

struct Field {
    /// What a client may write: the name or its rename, and each alias.
    names: Vec<String>,
    flat: bool,
    ty: String,
}

/// The string after each `key = "` in an attribute.
fn values<'a>(attribute: &'a str, key: &str) -> Vec<&'a str> {
    let key = format!("{key} = \"");
    let parts = attribute.split(&key).skip(1);
    parts.filter_map(|rest| rest.split('"').next()).collect()
}

/// `struct Name {` and what follows, to its fields.
fn fields(body: &str) -> Vec<Field> {
    let (mut found, mut attribute) = (Vec::new(), String::new());
    for line in body.lines().map(str::trim) {
        if line == "}" {
            break;
        }
        if line.starts_with("//") || line.is_empty() {
            continue;
        }
        let in_attribute = attribute.matches('[').count() > attribute.matches(']').count();
        if line.starts_with("#[") || in_attribute {
            attribute.push_str(line);
            continue;
        }
        let Some((left, ty)) = line.split_once(": ") else {
            continue;
        };
        let name = left.rsplit(' ').next().unwrap_or(left);
        let name = name.trim_start_matches("r#");
        let mut names = values(&attribute, "alias");
        names.push(values(&attribute, "rename").first().unwrap_or(&name));
        found.push(Field {
            names: names.into_iter().map(str::to_string).collect(),
            flat: attribute.contains("flatten"),
            ty: ty.to_string(),
        });
        attribute.clear();
    }
    found
}

/// Every struct the server or the wire crate can read from JSON.
fn structs() -> BTreeMap<String, Vec<Field>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    sources(&root.join("src"), &mut files);
    sources(&root.join("../frink-api/src"), &mut files);
    let mut out = BTreeMap::new();
    for file in &files {
        for item in file.split("#[derive(").skip(1) {
            let Some((derived, rest)) = item.split_once(")]") else {
                continue;
            };
            let Some((head, body)) = rest.split_once(" {\n") else {
                continue;
            };
            let head = head.lines().last().unwrap_or(head);
            let Some((_, name)) = head.split_once("struct ") else {
                continue;
            };
            if derived.contains("Deserialize") {
                out.insert(name.to_string(), fields(body));
            }
        }
    }
    out
}

#[test]
fn every_request_field_is_named_in_the_api_page() {
    let api = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/API.md");
    let api = std::fs::read_to_string(api).expect("docs/API.md");
    // A name counts where it is written as code (`thinking.budget_tokens`
    // names its last word too) or as a JSON key.
    let code = api
        .lines()
        .flat_map(|line| line.split('`').skip(1).step_by(2));
    let keys = api
        .lines()
        .flat_map(|line| line.split('"').skip(1).step_by(2));
    let named: BTreeSet<&str> = code
        .chain(keys)
        .flat_map(|c| c.split(|c| !is_word(c)))
        .collect();

    let structs = structs();
    let mut left: Vec<&str> = structs
        .keys()
        .map(String::as_str)
        .filter(|name| {
            ["Request", "Query", "Body"]
                .iter()
                .any(|end| name.ends_with(end))
        })
        .filter(|name| !RESPONSES.contains(name))
        .collect();
    let mut seen = BTreeSet::new();
    let mut missing = Vec::new();
    while let Some(name) = left.pop() {
        if !seen.insert(name) {
            continue;
        }
        for field in &structs[name] {
            if !field.flat {
                let unnamed = field.names.iter().filter(|n| !named.contains(n.as_str()));
                missing.extend(unnamed.map(|n| format!("{name}.{n}")));
            }
            let held = field.ty.split(|c| !is_word(c));
            left.extend(
                held.filter_map(|ty| structs.get_key_value(ty))
                    .map(|(k, _)| k.as_str()),
            );
        }
    }
    // The reader found the types it is for, flattened and nested ones too.
    for known in [
        "ChatCompletionRequest",
        "PromptFields",
        "ExtraSamplerFields",
        "NewMessage",
    ] {
        assert!(
            seen.contains(known),
            "{known} was not read; the reader is broken"
        );
    }
    missing.sort();
    assert!(
        missing.is_empty(),
        "read from a request and not named in docs/API.md: {missing:#?}"
    );
}
