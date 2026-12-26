//! No new source file passes 1000 lines (ADR 0008).
//!
//! The rule was a sentence, and dozens of files went past it. This list
//! holds the ones that already had when the test was written. A file that
//! is not on it may not grow past the limit, and one that no longer needs
//! its place has to leave, so the list only shrinks.
//!
//! It holds names and not sizes: a size would make two branches that
//! touch the same large file conflict here as well.

use std::path::{Path, PathBuf};

const LIMIT: usize = 1000;

/// Files over [`LIMIT`] lines, sorted. Do not add one: split the file.
const OVER_THE_LIMIT: &[&str] = &[
    "crates/frink-cli/src/main.rs",
    "crates/frink-cli/src/run/args.rs",
    "crates/frink-cli/src/run/mod.rs",
    "crates/frink-core/src/attention.rs",
    "crates/frink-core/src/cache.rs",
    "crates/frink-core/src/expert_cache.rs",
    "crates/frink-core/src/expert_slots.rs",
    "crates/frink-core/src/residency.rs",
    "crates/frink-core/src/weight_matrix.rs",
    "crates/frink-core/src/weight_matrix/gpu_backend.rs",
    "crates/frink-cuda/src/gpu.rs",
    "crates/frink-cuda/src/prefill/tests.rs",
    "crates/frink-gguf/src/lib.rs",
    "crates/frink-metal/src/attn.rs",
    "crates/frink-metal/src/decode_dense.rs",
    "crates/frink-metal/src/gdn_branch.rs",
    "crates/frink-metal/src/gpu.rs",
    "crates/frink-models/src/bert_encoder.rs",
    "crates/frink-models/src/capability.rs",
    "crates/frink-models/src/chat_template.rs",
    "crates/frink-models/src/config.rs",
    "crates/frink-models/src/decoder/batch.rs",
    "crates/frink-models/src/decoder/forward_token.rs",
    "crates/frink-models/src/decoder/gdn_prefill.rs",
    "crates/frink-models/src/dry.rs",
    "crates/frink-models/src/gdn.rs",
    "crates/frink-models/src/kimi_decoder.rs",
    "crates/frink-models/src/kimi_gguf_loader.rs",
    "crates/frink-models/src/kimi_loader.rs",
    "crates/frink-models/src/kv_budget.rs",
    "crates/frink-models/src/layer_shapes.rs",
    "crates/frink-models/src/loader/model_config.rs",
    "crates/frink-models/src/scalar_multipliers.rs",
    "crates/frink-models/src/speculative.rs",
    "crates/frink-models/src/tokenizer.rs",
    "crates/frink-models/src/tokenizer/unicode_data.rs",
    "crates/frink-models/src/vision.rs",
    "crates/frink-models/tests/common/mmproj_gemma3_goldens.rs",
    "crates/frink-models/tests/common/mmproj_llava_goldens.rs",
    "crates/frink-models/tests/common/mmproj_pixtral_goldens.rs",
    "crates/frink-models/tests/common/mmproj_qwen2vl_goldens.rs",
    "crates/frink-models/tests/common/mmproj_qwen3vl_goldens.rs",
    "crates/frink-models/tests/decode_step_graphs.rs",
    "crates/frink-models/tests/fixture_away_graphs.rs",
    "crates/frink-models/tests/one_match_arm_graphs.rs",
    "crates/frink-models/tests/unaudited_triage.rs",
    "crates/frink-moe/src/lib.rs",
    "crates/frink-quant/src/encode/imatrix_golden/data.rs",
    "crates/frink-quant/src/iq_tables.rs",
    "crates/frink-quant/src/iq_tier_goldens.rs",
    "crates/frink-quant/src/lib.rs",
    "crates/frink-server/src/admin.rs",
    "crates/frink-server/src/anthropic.rs",
    "crates/frink-server/src/chat_template.rs",
    "crates/frink-server/src/cli/mod.rs",
    "crates/frink-server/src/conversations.rs",
    "crates/frink-server/src/generate.rs",
    "crates/frink-server/src/lib.rs",
    "crates/frink-server/src/openai_extra.rs",
    "crates/frink-server/src/policy/parser/reasoning.rs",
    "crates/frink-server/src/policy/parser/tool_call.rs",
    "crates/frink-server/src/responses.rs",
];

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("read a source directory") {
        let path = entry.expect("read a directory entry").path();
        if path.is_dir() {
            if path.file_name().is_some_and(|n| n != "target") {
                rust_files(&path, out);
            }
        } else if path.extension().is_some_and(|x| x == "rs") {
            out.push(path);
        }
    }
}

#[test]
fn no_new_file_passes_the_line_limit() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crates/frink-models has two ancestors");
    let mut files = Vec::new();
    rust_files(&root.join("crates"), &mut files);
    assert!(
        files.len() > 100,
        "found {} files, so this proved nothing",
        files.len()
    );

    let mut over: Vec<String> = files
        .iter()
        .filter(|f| std::fs::read_to_string(f).expect("read").lines().count() > LIMIT)
        .map(|f| {
            let rel = f.strip_prefix(root).expect("under the root");
            rel.to_string_lossy().replace('\\', "/")
        })
        .collect();
    over.sort();

    let new: Vec<_> = over
        .iter()
        .filter(|f| !OVER_THE_LIMIT.contains(&f.as_str()))
        .collect();
    assert!(
        new.is_empty(),
        "past {LIMIT} lines: {new:?}. Split the file as a pure move first (ADR 0008); do not \
         add it to the list."
    );
    let gone: Vec<_> = OVER_THE_LIMIT
        .iter()
        .filter(|f| !over.iter().any(|o| o == *f))
        .collect();
    assert!(
        gone.is_empty(),
        "no longer past {LIMIT} lines: {gone:?}. Remove them from OVER_THE_LIMIT."
    );
}
