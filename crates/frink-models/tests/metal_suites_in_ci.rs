//! CI runs every Metal suite that needs no downloaded model.
//!
//! The Metal job names its test files one by one, and a file nobody added
//! never ran: Falcon-H1 lost its first token's state on Metal (#947) with
//! a test for it in the tree.

use std::path::Path;

/// The files with a `#[cfg(feature = "metal")]` and an ignored test that
/// CI does not run, and what each needs.
const NOT_IN_CI: &[(&str, &str)] = &[
    ("gemma2_metal_quality_gate", "a Gemma 2 checkpoint"),
    ("gptoss_mxfp4_metal", "a gpt-oss checkpoint"),
    ("model_swap_isolation", "two checkpoints"),
    ("paged_metal_parity", "the checkpoints under models/"),
    ("qwen_moe_metal_prefill", "a Qwen1.5-MoE checkpoint"),
    ("smollm2_metal_paris", "a SmolLM2 checkpoint"),
];

#[test]
fn every_metal_suite_is_run_by_ci_or_says_what_it_needs() {
    let here = Path::new(env!("CARGO_MANIFEST_DIR"));
    let ci = std::fs::read_to_string(here.join("../../.github/workflows/ci.yml")).unwrap();
    let mut named: Vec<&str> = Vec::new();
    for line in ci
        .lines()
        .filter(|l| l.contains("--features metal") && l.contains("-- --ignored"))
    {
        let mut words = line.split_whitespace();
        while let Some(word) = words.next() {
            if word == "--test" {
                named.extend(words.next());
            }
        }
    }
    let mut wrong = Vec::new();
    for entry in std::fs::read_dir(here.join("tests")).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_stem().unwrap().to_str().unwrap();
        if path.extension().is_none_or(|e| e != "rs") || name == "metal_suites_in_ci" {
            continue;
        }
        let src = std::fs::read_to_string(&path).unwrap();
        if !(src.contains("feature = \"metal\"") && src.contains("#[ignore")) {
            continue;
        }
        let excused = NOT_IN_CI.iter().any(|(n, _)| *n == name);
        if named.contains(&name) == excused {
            wrong.push(name.to_string());
        }
    }
    assert!(
        wrong.is_empty(),
        "add these to the Metal job in ci.yml or to NOT_IN_CI, not both: {wrong:?}"
    );
}
