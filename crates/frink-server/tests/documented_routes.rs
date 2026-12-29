//! The endpoint table of `docs/API.md` is the routes the server mounts,
//! method by method, in both directions.
//!
//! The mounted side is read from the source: every `.route(PATH, ...)`
//! whose path is a named constant. Unit tests mount string literals on
//! throwaway routers, which is how the two are told apart.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

type Routes = BTreeSet<(String, String)>;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("crates/frink-server has two ancestors")
        .to_path_buf()
}

fn sources(dir: &Path, out: &mut String) {
    for entry in std::fs::read_dir(dir).expect("a source directory") {
        let path = entry.expect("entry").path();
        if path.is_dir() {
            sources(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push_str(&std::fs::read_to_string(&path).expect("utf-8"));
        }
    }
}

/// `{response_id}` and `{id}` name the same hole; a query is not a path.
fn normal(path: &str) -> String {
    let path = path.split('?').next().unwrap_or(path);
    path.split('/')
        .map(|s| if s.starts_with('{') { "{}" } else { s })
        .collect::<Vec<_>>()
        .join("/")
}

/// Up to the parenthesis that closes the one already open.
fn argument(text: &str) -> &str {
    let mut depth = 1;
    let end = text.find(|c| {
        depth += (c == '(') as i32 - (c == ')') as i32;
        depth == 0
    });
    &text[..end.expect("a closed call")]
}

fn mounted() -> Routes {
    let root = repo_root().join("crates");
    let mut api = String::new();
    sources(&root.join("frink-api/src"), &mut api);
    let mut server = String::new();
    sources(&root.join("frink-server/src"), &mut server);

    // rustfmt puts a long path on a line of its own.
    let server = server.replace(": &str =\n    \"", ": &str = \"");

    let mut paths: BTreeMap<&str, &str> = BTreeMap::new();
    for line in api.lines().chain(server.lines()) {
        if let Some((name, value)) = line
            .split_once("const ")
            .and_then(|(_, rest)| rest.split_once(": &str = \"/"))
        {
            let end = value.find('"').expect("a closed string");
            // The slash went with the separator.
            paths.insert(name, &value[..end]);
        }
    }

    let mut out = Routes::new();
    for call in server.split(".route(").skip(1) {
        let (path, handlers) = match argument(call).split_once(',') {
            Some(parts) => parts,
            None => continue,
        };
        let name = if path.contains("cancel_route()") {
            "ADMIN_TASK_CANCEL"
        } else {
            path.trim()
                .trim_end_matches(')')
                .rsplit(|c: char| !(c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'))
                .next()
                .unwrap_or("")
        };
        if path.contains('"') || name.is_empty() {
            continue;
        }
        let path = paths
            .get(name)
            .unwrap_or_else(|| panic!("no constant for the route {path}"));
        for (method, call) in [("GET", "get("), ("POST", "post(")] {
            let whole_word = handlers.match_indices(call).any(|(i, _)| {
                !handlers[..i].ends_with(|c: char| c.is_ascii_alphanumeric() || c == '_')
            });
            if whole_word {
                out.insert((method.into(), normal(&format!("/{path}"))));
            }
        }
    }
    out
}

fn documented() -> Routes {
    let doc = std::fs::read_to_string(repo_root().join("docs/API.md")).expect("docs/API.md");
    let start = doc.find("\n## Endpoints").expect("an Endpoints section") + 1;
    let section = &doc[start..];
    let section = &section[..section[3..].find("\n## ").expect("a next section") + 3];
    let mut out = Routes::new();
    for row in section.lines().filter(|l| l.starts_with("| `")) {
        let first = row[2..].split(" | ").next().unwrap_or("");
        for code in first.split('`').skip(1).step_by(2) {
            if let Some((method, path)) = code.split_once(' ') {
                out.insert((method.into(), normal(path)));
            }
        }
    }
    // Its row says there is nothing there.
    assert!(out.remove(&("GET".into(), "/".into())));
    out
}

#[test]
fn the_endpoint_table_is_what_the_server_mounts() {
    let (mounted, documented) = (mounted(), documented());
    assert!(mounted.len() > 50, "only {} routes found", mounted.len());
    let missing: Vec<_> = mounted.difference(&documented).collect();
    let extra: Vec<_> = documented.difference(&mounted).collect();
    assert!(
        missing.is_empty() && extra.is_empty(),
        "docs/API.md lacks {missing:?} and lists {extra:?}, which no route mounts"
    );
}

/// The page a reader looks a route up on names all of them too.
#[test]
fn the_reference_lists_every_route() {
    let page = "docs/reference/http.md";
    let doc = std::fs::read_to_string(repo_root().join(page)).expect(page);
    let listed: Routes = doc
        .split('`')
        .skip(1)
        .step_by(2)
        .filter_map(|code| code.split_once(' '))
        .filter(|(method, path)| ["GET", "POST"].contains(method) && *path != "/")
        .map(|(method, path)| (method.into(), normal(path)))
        .collect();
    let mounted = mounted();
    let missing: Vec<_> = mounted.difference(&listed).collect();
    let extra: Vec<_> = listed.difference(&mounted).collect();
    assert!(
        missing.is_empty() && extra.is_empty(),
        "{page} lacks {missing:?} and lists {extra:?}, which no route mounts"
    );
}
