//! Every thread-local in this crate has a verdict on why it may be one.
//!
//! A decode step runs on a CPU-pool worker, and a worker that waits in a
//! parallel region may run another decode's whole step on the same thread
//! first. So a thread-local may not hold anything one launch leaves for a
//! later one: the MoE decode's residual did, and one sequence continued
//! from another's (#875). A new one fails here until somebody has asked.

use std::collections::BTreeSet;
use std::path::Path;

/// The name, and why a step run on top of another cannot hurt it.
const VERDICTS: &[(&str, &str)] = &[
    ("TL_PIPELINE_CACHE", "mirror of a process-wide cache"),
    ("TL_WEIGHT_CACHE", "mirror of a process-wide cache"),
    ("TL_PACKED_WEIGHT_CACHE", "mirror of a process-wide cache"),
    ("TL_F32_CACHE", "mirror of a process-wide cache"),
    ("TL_MOE_PACKED", "mirror of a process-wide cache"),
    ("TL_MOE_PREFILL", "filled and read inside one launch"),
    (
        "SETTING",
        "a caller's setting, which `frink_core::par::carry` adopts",
    ),
    ("THREAD_WAITS", "a count that tests read"),
    ("TL", "resident_cache's own tests"),
    ("WRAPPED", "no-copy views of host memory, by address"),
];

fn declared(dir: &Path, out: &mut BTreeSet<String>) {
    for entry in std::fs::read_dir(dir).expect("readable") {
        let path = entry.expect("entry").path();
        if path.is_dir() {
            declared(&path, out);
            continue;
        }
        if path.extension().is_none_or(|e| e != "rs") {
            continue;
        }
        let src = std::fs::read_to_string(&path).expect("utf-8");
        for block in src.split("thread_local! {").skip(1) {
            // To the macro's own closing brace.
            let mut depth = 1;
            let end = block
                .find(|c| {
                    depth += (c == '{') as i32 - (c == '}') as i32;
                    depth == 0
                })
                .expect("a closed block");
            // By line, so a `&'static str` in a type is not a declaration.
            for line in block[..end].lines() {
                let Some((before, rest)) = line.split_once("static ") else {
                    continue;
                };
                // Any visibility: a `pub(crate) static` went unseen once.
                let before = before.trim();
                if let (true, Some((name, _))) = (
                    before.is_empty() || before.starts_with("pub"),
                    rest.split_once(':'),
                ) {
                    out.insert(name.to_string());
                }
            }
        }
    }
}

#[test]
fn every_thread_local_says_why_a_stolen_step_cannot_hurt_it() {
    let mut found = BTreeSet::new();
    declared(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
        &mut found,
    );
    let judged: BTreeSet<String> = VERDICTS.iter().map(|(n, _)| n.to_string()).collect();
    assert_eq!(found, judged);
}
