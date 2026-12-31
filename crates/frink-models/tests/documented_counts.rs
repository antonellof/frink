//! The numbers the prose states have to be the numbers the code holds.
//!
//! `README.md` said 47 audited architectures, `CLAUDE.md` said 98, and
//! `capability::AUDITED_GENERIC_GQA` held 104. Three numbers for one
//! fact, with nothing enforcing that they agree, which is this repo's
//! dominant bug shape pointed at its own documentation: every row that
//! closed since those sentences were written made them more wrong, and
//! a reader had no way to tell which one to believe.
//!
//! The fix is not to correct them once. It is this test, so the next
//! row that moves the table and forgets the prose turns something red
//! rather than shipping a fourth number.

use std::path::{Path, PathBuf};

use frink_models::{
    architecture_catalog, ensure_generic_decoder, select_engine_kind, EngineSelectError,
    SelectedEngineKind,
};

fn repo_root() -> PathBuf {
    // CARGO_MANIFEST_DIR is `<root>/crates/frink-models`.
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crates/frink-models has two ancestors")
        .to_path_buf()
}

/// `text` with every run of whitespace collapsed to one space.
///
/// Markdown wraps. A phrase a document really carries is split across
/// two source lines, and a raw `contains` reports it missing.
fn flatten(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut ws = false;
    for c in text.chars() {
        if c.is_whitespace() {
            ws = true;
            continue;
        }
        if ws && !out.is_empty() {
            out.push(' ');
        }
        ws = false;
        out.push(c);
    }
    out
}

fn read(rel: &str) -> String {
    let p = repo_root().join(rel);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("reading {}: {e}", p.display()))
}

/// Every "<n> `phrase`" claim, with its file and line so a failure says
/// where to edit.
///
/// The number is the one IMMEDIATELY before the phrase, not the last
/// one on the line: `CLAUDE.md`'s sentence goes on to count the
/// architectures with dedicated engines, and a scan that took the last
/// number on the line read that as the audited count.
fn claimed_counts(doc_name: &str, text: &str, phrase: &str) -> Vec<(String, usize, usize)> {
    // Whitespace-normalised, because markdown wraps: README carries
    // "47 architectures run\n  with a logit comparison", and matching
    // the raw text found nothing there while reporting success. A
    // check that cannot fire is worse than no check.
    let flat: String = {
        let mut f = String::with_capacity(text.len());
        let mut ws = false;
        for c in text.chars() {
            if c.is_whitespace() {
                ws = true;
            } else {
                if ws && !f.is_empty() {
                    f.push(' ');
                }
                ws = false;
                f.push(c);
            }
        }
        f
    };
    let text = flat.as_str();
    let mut out = Vec::new();
    for (i, _) in text.match_indices(phrase) {
        let before = &text[..i];
        // Walk back over the separator between the number and the noun
        // (a space, a newline, and markdown bold markers).
        let head = before.trim_end_matches(|c: char| c.is_whitespace() || c == '*');
        let digits: String = head
            .chars()
            .rev()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        let n: String = digits.chars().rev().collect();
        if let Ok(v) = n.parse::<usize>() {
            // Line numbers are lost by the flattening; report the
            // claim's position in words instead, which still points a
            // reader at the sentence.
            let words_in = before.split_whitespace().count();
            out.push((doc_name.to_string(), words_in, v));
        }
    }
    out
}

#[test]
fn the_docs_state_the_audited_architecture_count_the_catalog_holds() {
    let actual = frink_models::capability::AUDITED_GENERIC_GQA.len();
    let mut claims = Vec::new();
    for doc in ["README.md", "CLAUDE.md"] {
        claims.extend(claimed_counts(doc, &read(doc), "architectures run with"));
    }
    assert!(
        !claims.is_empty(),
        "no doc states the audited count any more; if the sentence moved, \
         this test has to move with it rather than be deleted"
    );
    for (doc, line, claimed) in &claims {
        assert_eq!(
            *claimed, actual,
            "{doc} (about word {line}) says {claimed} audited \
             architectures, capability::AUDITED_GENERIC_GQA holds {actual}"
        );
    }
}

/// Whether a file of this kind runs on an engine of its own, which is what
/// "dedicated engine" means in the count below. A new kind has to be placed
/// here to compile.
fn runs_on_its_own_engine(kind: SelectedEngineKind) -> bool {
    use SelectedEngineKind as K;
    match kind {
        K::Mla | K::Gemma4 | K::Inkling2 | K::Deepseek4 => true,
        K::Nemochonk | K::Qwen4exp | K::Glm5Next | K::MlaDsa => true,
        K::EncoderDecoder => true,
        // The audited count's.
        K::GenericDecoder => false,
        // Kimi's loader reads safetensors, and nothing has run end to end;
        // the other rows of this kind are refused by name.
        K::DedicatedStack => false,
        // No engine yet.
        K::RecurrentHybrid => false,
    }
}

/// The second number of the same sentence was typed by hand and pinned by
/// nothing: two branches each wrote 9, git merged them without a conflict,
/// and the engine table held neither. It counts ARCHITECTURES, as the first
/// does, so an engine that runs four counts four times. The encoders behind
/// `/v1/embeddings` are not text generation and not in it.
#[test]
fn the_docs_state_the_count_of_architectures_with_an_engine_of_their_own() {
    let own = |arch: &&str| {
        let flagged = select_engine_kind(arch).is_ok_and(runs_on_its_own_engine);
        // The generic loader sends each of them to its engine by name, so a
        // kind that got an engine and kept its `false` above shows here.
        let sent = matches!(ensure_generic_decoder(arch),
            Err(EngineSelectError::DedicatedUnavailable(_, to)) if to.contains("ServedEngine::"));
        assert_eq!(
            flagged, sent,
            "{arch}: `runs_on_its_own_engine` and its loader"
        );
        flagged
    };
    let names = architecture_catalog().iter().map(|p| p.gguf_name);
    let held: Vec<_> = names.filter(own).collect();
    let claims = claimed_counts(
        "CLAUDE.md",
        &read("CLAUDE.md"),
        "more have dedicated engines",
    );
    assert!(!claims.is_empty(), "CLAUDE.md no longer states the count");
    for (doc, word, claimed) in claims {
        assert_eq!(
            claimed,
            held.len(),
            "{doc} (about word {word}) says {claimed}; the engine table has {held:?}"
        );
    }
}

/// The manifest is generated from the same catalog (`frink archs
/// --write`), so a stale one is the same defect in a different file.
#[test]
fn the_generated_manifest_lists_every_audited_architecture() {
    let manifest = read("docs/manifests/architecture_manifest.md");
    let missing: Vec<_> = frink_models::capability::AUDITED_GENERIC_GQA
        .iter()
        .filter(|a| !manifest.contains(&format!("`{a}`")))
        .collect();
    assert!(
        missing.is_empty(),
        "docs/manifests/architecture_manifest.md is stale, \
         regenerate with `frink archs --write`; missing: {missing:?}"
    );
}

/// Every relative markdown link in the docs has to resolve.
///
/// Four did not: two plans pointed at `../../CONFIG.md` and
/// `../../benchmarks/RESULTS.md` from a depth that no longer existed
/// after the files moved. Nothing checked, so they rotted quietly and
/// a reader following one got a 404 on GitHub.
#[test]
fn every_relative_doc_link_resolves() {
    // This project's own docs only: the repo-root markdown files
    // (not recursively, or the walk reaches `ui/node_modules`, whose
    // vendored READMEs have link rot of their own and are nobody's
    // business here) plus everything under `docs/`.
    let root = repo_root();
    let mut docs: Vec<PathBuf> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&root) {
        for e in entries.flatten() {
            let p = e.path();
            if p.is_file() && p.extension().is_some_and(|x| x == "md") {
                docs.push(p);
            }
        }
    }
    collect_markdown(&root.join("docs"), &mut docs);
    assert!(docs.len() > 10, "found only {} markdown files", docs.len());

    let mut broken = Vec::new();
    for doc in &docs {
        let text = std::fs::read_to_string(doc).unwrap_or_default();
        for target in relative_link_targets(&text) {
            let resolved = doc.parent().expect("a file has a parent").join(&target);
            if !resolved.exists() {
                broken.push(format!("{}: {target}", doc.display()));
            }
        }
    }
    assert!(
        broken.is_empty(),
        "broken relative links:\n  {}",
        broken.join("\n  ")
    );
}

fn collect_markdown(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            collect_markdown(&p, out);
        } else if p.extension().is_some_and(|x| x == "md") {
            out.push(p);
        }
    }
}

/// `](path.md)` and `](path.md#anchor)`, skipping URLs.
fn relative_link_targets(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i + 1 < bytes.len() {
        if bytes[i] == ']' && bytes[i + 1] == '(' {
            let mut j = i + 2;
            let mut target = String::new();
            while j < bytes.len() && bytes[j] != ')' && bytes[j] != '#' {
                target.push(bytes[j]);
                j += 1;
            }
            if target.ends_with(".md") && !target.contains("://") && !target.starts_with('/') {
                out.push(target);
            }
            i = j;
        }
        i += 1;
    }
    out
}

/// `docs/CONFIG.md` has a "Removed" section saying those switches are
/// gone and setting them does nothing. Both halves of that claim are
/// checkable: a documented LIVE variable must be read somewhere, and a
/// REMOVED one must not be.
///
/// It passes today (90 live, all read; 18 removed, none read). It is
/// here because the removed half is the one that rots: re-adding a
/// knob under an old name would make the documentation actively wrong
/// rather than merely stale.
#[test]
fn documented_environment_variables_match_what_the_code_reads() {
    let text = read("docs/CONFIG.md");
    let removed_start = text
        .find("## Removed")
        .expect("CONFIG.md has a Removed section");
    let removed_end = text[removed_start + 5..]
        .find("\n## ")
        .map(|o| removed_start + 5 + o)
        .unwrap_or(text.len());

    let live: Vec<String> = frink_env_names(&text[..removed_start])
        .into_iter()
        .chain(frink_env_names(&text[removed_end..]))
        .collect();
    let removed = frink_env_names(&text[removed_start..removed_end]);
    assert!(live.len() > 50, "only {} live vars parsed", live.len());
    assert!(!removed.is_empty(), "the Removed section parsed empty");

    let mut sources = String::new();
    let mut files = Vec::new();
    collect_rust(&repo_root().join("crates"), &mut files);
    for f in files {
        sources.push_str(&std::fs::read_to_string(f).unwrap_or_default());
    }

    let unread: Vec<&String> = live
        .iter()
        .filter(|v| !sources.contains(&format!("\"{v}\"")))
        .collect();
    assert!(unread.is_empty(), "documented but never read: {unread:?}");

    let resurrected: Vec<&String> = removed
        .iter()
        .filter(|v| sources.contains(&format!("\"{v}\"")))
        .collect();
    assert!(
        resurrected.is_empty(),
        "listed under Removed and still read: {resurrected:?}"
    );
}

/// The short list of variables names only ones the full list has.
#[test]
fn the_reference_names_only_documented_environment_variables() {
    let full = read("docs/CONFIG.md");
    let removed = full.find("## Removed").expect("a Removed section");
    let known = frink_env_names(&full[..removed]);
    let page = read("docs/reference/environment.md");
    // The installer's two are the script's, not the program's.
    let installer = page.find("## The installer").expect("an installer section");
    let named = frink_env_names(&page[..installer]);
    assert!(named.len() > 25, "only {} parsed", named.len());
    let unknown: Vec<_> = named.iter().filter(|v| !known.contains(v)).collect();
    assert!(unknown.is_empty(), "not in docs/CONFIG.md: {unknown:?}");
}

/// A reader looks a model up by its architecture, so the page has all of
/// those that run.
#[test]
fn the_reference_lists_every_audited_architecture() {
    let page = read("docs/reference/models.md");
    let runs = &page[..page
        .find("## Not supported")
        .expect("a Not supported section")];
    let missing: Vec<_> = frink_models::capability::AUDITED_GENERIC_GQA
        .iter()
        .filter(|arch| !runs.contains(&format!("`{arch}`")))
        .collect();
    assert!(
        missing.is_empty(),
        "docs/reference/models.md lacks {missing:?}"
    );
}

fn frink_env_names(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for part in text.split('`') {
        if part.starts_with("FRINK_")
            && part
                .chars()
                .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
            && !out.contains(&part.to_string())
        {
            out.push(part.to_string());
        }
    }
    out
}

fn collect_rust(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            if p.file_name().is_some_and(|n| n == "target") {
                continue;
            }
            collect_rust(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

/// The unaudited-triage distribution `docs/MODELS.md` prints has to be
/// the one the catalog holds.
///
/// It was not. The table read `new code 1 / unknown 1` while the
/// catalog held three NEW CODE rows and one UNKNOWN, so the document
/// that exists to say how far frink is from llama.cpp on models
/// UNDERSTATED the gap by half -- the same defect this file was
/// written for, on the one table a reader is most likely to quote.
///
/// Counted from the catalog rather than from a second list, so a row
/// that closes moves the number here and the prose has to follow.
#[test]
fn docs_state_the_unaudited_triage_distribution_the_catalog_holds() {
    use frink_models::capability::{
        architecture_catalog, ArchPath, TriageClass, AUDITED_GENERIC_GQA,
    };

    let mut counts = [0usize; 4];
    for p in architecture_catalog() {
        if !matches!(p.path, ArchPath::GenericGqa { .. }) {
            continue;
        }
        if AUDITED_GENERIC_GQA.contains(&p.gguf_name) {
            continue;
        }
        let Some(t) = p.triage else {
            // `TRIAGE_PENDING`'s own test covers this case; an
            // untriaged row is not part of the distribution.
            continue;
        };
        counts[match t.class {
            TriageClass::FixtureAway => 0,
            TriageClass::OneMatchArm => 1,
            TriageClass::NewCode => 2,
            TriageClass::Unknown => 3,
        }] += 1;
    }

    // Whitespace-normalised, for the reason this file's own header
    // gives: markdown wraps, so a sentence that reads correctly on the
    // page is split across two lines in the source. The first version
    // of this check matched the raw text and failed on prose that was
    // right -- the same defect it warns about, one function down.
    let doc = flatten(&read("docs/MODELS.md"));
    for (label, want) in [
        ("fixture-away", counts[0]),
        ("one match arm", counts[1]),
        ("new code", counts[2]),
        ("unknown", counts[3]),
    ] {
        let row = format!("| {label} | {want} |");
        assert!(
            doc.contains(&row),
            "docs/MODELS.md must carry the row `{row}` for the catalog's {want} {label} \
             architecture(s); it does not. The distribution there is stale."
        );
    }

    // The same number, stated in prose elsewhere. The old roadmap
    // ranked the work as "close the 41 unaudited architectures" long
    // after the count reached single digits, which is the same drift
    // in the document a reader uses to decide what to work on. The
    // goal doc that replaced it is held to the same rule.
    let total: usize = counts.iter().sum();
    for (doc_name, doc_text) in [("docs/plans/north-star.md", read("docs/plans/north-star.md"))] {
        for (line_no, line) in doc_text.lines().enumerate() {
            if let Some(at) = line.find(" unaudited architectures") {
                let claimed: String = line[..at]
                    .chars()
                    .rev()
                    .take_while(|c| c.is_ascii_digit())
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect();
                assert_eq!(
                    claimed.parse::<usize>().ok(),
                    Some(total),
                    "{doc_name}:{} claims `{claimed} unaudited architectures`; the catalog \
                     holds {total}",
                    line_no + 1
                );
            }
        }
    }
    assert!(
        total > 0,
        "no unaudited generic architecture is triaged, so this test proved nothing"
    );
    // The prose states the total beside the table, and went stale with it.
    assert!(
        doc.contains(&format!("Unaudited architectures left: {total}.")),
        "docs/MODELS.md must say `Unaudited architectures left: {total}.`"
    );
}

/// **Every version README states has to be the workspace version.**
///
/// It went stale twice in one week, and the second time was one
/// release after a commit that corrected it by hand: the release
/// process bumps `Cargo.toml` and `CHANGELOG.md`, and README is a
/// third structure that has to agree with nothing enforcing it.
///
/// The `frink-inference` line is the one that costs a reader
/// something. It is the dependency they paste, so a stale one points
/// at a release without the feature they came for.
#[test]
fn the_readme_states_the_version_the_workspace_holds() {
    let manifest = read("Cargo.toml");
    let version = manifest
        .lines()
        .find_map(|l| l.strip_prefix("version = \""))
        .and_then(|l| l.split('"').next())
        .expect("the workspace manifest carries a version");
    let (major_minor, _) = version
        .rsplit_once('.')
        .expect("a semver version has two dots");

    let readme = read("README.md");
    for want in [
        // The install script's pin, as a reader would type it.
        format!("FRINK_VERSION=v{version}"),
        // The crates.io dependency line, which tracks major.minor.
        format!("frink-inference = \"{major_minor}\""),
    ] {
        assert!(
            readme.contains(&want),
            "README.md must state `{want}`; the workspace is at {version} and README has not \
             followed. Bump it in the release commit rather than later."
        );
    }

    // And no OTHER version is stated, or the correct line above could
    // sit beside a stale one and this would pass.
    for (i, line) in readme.lines().enumerate() {
        for marker in ["FRINK_VERSION=v", "frink-inference = \""] {
            let Some(at) = line.find(marker) else {
                continue;
            };
            let tail = &line[at + marker.len()..];
            let stated: String = tail
                .chars()
                .take_while(|c| c.is_ascii_digit() || *c == '.')
                .collect();
            assert!(
                stated == version || stated == major_minor,
                "README.md:{} states version `{stated}`; the workspace is at {version}",
                i + 1
            );
        }
    }
}

/// Every `.md` under a directory, recursively.
fn walk_md(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return out;
    };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            out.extend(walk_md(&p));
        } else if p.extension().is_some_and(|x| x == "md") {
            out.push(p);
        }
    }
    out
}

/// `(completed, total)` todos in a plan's YAML frontmatter.
///
/// `None` when the file has no frontmatter: several plans state their
/// status in prose instead, and counting those as `0/0` would report
/// them as finished.
fn plan_todos(text: &str) -> Option<(usize, usize)> {
    let body = text.strip_prefix("---")?;
    let end = body.find("\n---")?;
    let front = &body[..end];
    let mut total = 0;
    let mut done = 0;
    for line in front.lines() {
        let t = line.trim();
        if let Some(v) = t.strip_prefix("status:") {
            total += 1;
            if v.trim() == "completed" {
                done += 1;
            }
        }
    }
    (total > 0).then_some((done, total))
}

/// **A finished plan is deleted, not kept.**
///
/// `docs/plans/` once held 22 archived, 2 done and 2 on-hold plans
/// beside the live ones, with an index of their todo counts that drifted
/// twice. A plan whose todos are all completed has finished: its lasting
/// decisions belong in an ADR and the file in git history (ADR 0007).
#[test]
fn no_plan_in_docs_plans_has_finished() {
    let root = repo_root().join("docs/plans");
    for path in walk_md(&root) {
        let rel = path.strip_prefix(&root).expect("under docs/plans");
        assert_eq!(
            rel.components().count(),
            1,
            "docs/plans/{} is in a sub-directory; plans are flat and a finished one is \
             deleted (ADR 0007)",
            rel.display()
        );
        let Some((done, total)) = plan_todos(&std::fs::read_to_string(&path).expect("read")) else {
            continue;
        };
        assert!(
            done < total,
            "docs/plans/{} has all {total} todos completed; delete it and move its lasting \
             decisions to an ADR (ADR 0007)",
            rel.display()
        );
    }
}

/// No doc carries a merge-conflict marker. A stash pop that conflicted
/// once committed `<<<<<<< Updated upstream` into FEATURES.md and the
/// roadmap, and nothing that builds or tests code reads a doc's prose.
#[test]
fn no_doc_carries_a_merge_conflict_marker() {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, out);
            } else if p.extension().is_some_and(|x| x == "md") {
                out.push(p);
            }
        }
    }
    let root = repo_root();
    let mut docs = vec![
        root.join("README.md"),
        root.join("CONTRIBUTING.md"),
        root.join("CLAUDE.md"),
        root.join("CHANGELOG.md"),
    ];
    walk(&root.join("docs"), &mut docs);
    walk(&root.join("benchmarks"), &mut docs);
    let mut bad = Vec::new();
    for d in docs.iter().filter(|d| d.exists()) {
        let text = std::fs::read_to_string(d).unwrap();
        for (i, line) in text.lines().enumerate() {
            if line.starts_with("<<<<<<< ") || line.starts_with(">>>>>>> ") {
                bad.push(format!("{}:{}", d.display(), i + 1));
            }
        }
    }
    assert!(bad.is_empty(), "merge-conflict markers in docs: {bad:?}");
}
