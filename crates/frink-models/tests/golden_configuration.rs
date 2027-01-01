//! Every suite that loads a model says which configuration it runs.
//!
//! The goldens are libllama's with flash attention off, and frink's
//! default is llama.cpp's, on. A suite that forgets to ask for the
//! goldens' graph would still pass most tolerances, so the difference
//! has to show in the source: `common::golden_config` and
//! `common::golden_flash_attn` are the only ways in, and a suite that
//! loads past them is listed here with its reason.

use std::path::Path;

/// Suites that hold nothing to the goldens' configuration.
const ELSEWHERE: &[(&str, &str)] = &[
    ("attn_bias", "frink against itself with a bias zeroed"),
    ("checkpoint_receipts", "a real checkpoint at the defaults"),
    ("cpu_pool_token_parity", "two schedulers against each other"),
    ("decode_scheduler_choice", "counts parallel regions"),
    ("decode_step_allocations", "counts allocations"),
    ("deepseek4_int_dot", "expert budgets against each other"),
    ("qwen4exp_int_dot", "loads through common::qwen4exp"),
    ("qwen4exp_mtp", "a refusal; loads through common::qwen4exp"),
    ("glm5_next_int_dot", "loads through common::glm5_next"),
    ("forward_enters_the_pool_once", "counts pool entries"),
    ("gemma2_metal_quality_gate", "a real checkpoint on Metal"),
    (
        "deepseek4_metal_streamed",
        "libllama's Metal build, at its default configuration",
    ),
    (
        "gemma3n_metal",
        "libllama's own Metal, flash attention on auto, over an f16 cache",
    ),
    (
        "gemma3n_metal_f32_tiles",
        "libllama's own Metal, flash attention on auto, over an f16 cache",
    ),
    (
        "minimax_m3_metal",
        "libllama's own Metal, flash attention on auto, over an f16 cache",
    ),
    (
        "minimax_m3_metal_f32_tiles",
        "libllama's own Metal, flash attention on auto, over an f16 cache",
    ),
    (
        "gemma4_metal",
        "libllama's own Metal, flash attention on, over an f16 cache",
    ),
    ("gemma4_real_contract", "a real checkpoint at the defaults"),
    ("gptoss_metal_stack", "Metal"),
    ("gptoss_mxfp4_metal", "Metal"),
    ("hostile_metadata", "refusals"),
    (
        "inkling2_f16_exact",
        "libllama at its default configuration",
    ),
    ("inkling2_metal", "libllama's own Metal over an f16 cache"),
    ("kv_window_real_checkpoint", "eviction against no eviction"),
    ("lora_real_checkpoint", "a real checkpoint, measured"),
    ("metal_embd_gather", "Metal"),
    ("metal_image_stack", "Metal"),
    ("metal_low_k_quant_decode", "Metal"),
    ("metal_moe_id_kinds", "Metal"),
    ("minimax_m2_file", "reads a header only"),
    ("model_config_snapshot", "the config itself"),
    ("model_swap_isolation", "a model against itself"),
    ("paged_metal_parity", "Metal"),
    (
        "q8_0_host_kv",
        "a q8_0 cache, which has flash attention only",
    ),
    ("q8_0_host_kv_exact", "libllama over a q8_0 cache"),
    ("qwen2moe_paris", "a real checkpoint at the defaults"),
    ("qwen_moe_metal_prefill", "Metal"),
    ("required_key_refusals", "refusals"),
    ("rocm_dense_decode", "CUDA and ROCm"),
    ("rope_factor_refusals", "refusals"),
    ("smollm2_metal_paris", "a real checkpoint on Metal"),
    ("streaming_bytes", "streamed experts against resident ones"),
    ("swa_pattern", "reads a header only"),
    (
        "unusable_rows_metal",
        "scores that leave their range, held to no golden",
    ),
];

/// What loads a model whose attention follows `-fa`.
const LOADERS: &[&str] = &[
    "ModelConfig::from_gguf(",
    "load_gemma4_engine(",
    "load_inkling2_engine_from_path(",
    "load_deepseek4_engine_from_path(",
    "load_nemochonk_engine_from_path(",
    "load_qwen4exp_engine_from_path(",
    "load_glm5_next_engine_from_path(",
    "DFlashDraft::load(",
];

/// Whether `source` loads a model without naming the goldens'
/// configuration. A config is read through `golden_config`, so reading
/// one directly is never right; the engines' loaders take the setting
/// after the load.
fn loads_past_the_helper(source: &str) -> bool {
    let code: String = source
        .lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n");
    code.contains(LOADERS[0])
        || (LOADERS.iter().any(|l| code.contains(l)) && !code.contains("golden_flash_attn()"))
}

#[test]
fn every_suite_takes_the_goldens_configuration_or_says_why_not() {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    let mut wrong = Vec::new();
    let mut seen = Vec::new();
    for entry in std::fs::read_dir(&tests).expect("tests/ is readable") {
        let path = entry.unwrap().path();
        let name = path.file_stem().unwrap().to_string_lossy().into_owned();
        if path.extension().is_none_or(|e| e != "rs") || name == "golden_configuration" {
            continue;
        }
        let past = loads_past_the_helper(&std::fs::read_to_string(&path).unwrap());
        let listed = ELSEWHERE.iter().any(|(n, _)| *n == name);
        if past && !listed {
            wrong.push(format!(
                "{name}: loads a model without common::golden_config or \
                 common::golden_flash_attn. Use them, or list it with a reason"
            ));
        }
        if listed && !past {
            wrong.push(format!("{name}: listed, but loads nothing past the helper"));
        }
        seen.push(name);
    }
    for (name, _) in ELSEWHERE {
        if !seen.iter().any(|s| s == name) {
            wrong.push(format!("{name}: listed, but there is no such suite"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_suite_that_forgets_is_caught() {
    let forgets = "let c = ModelConfig::from_gguf(&file)?;";
    assert!(loads_past_the_helper(forgets));
    assert!(loads_past_the_helper(
        "golden_flash_attn(); ModelConfig::from_gguf(&file)"
    ));
    let engine = "let e = load_deepseek4_engine_from_path(p, None);";
    assert!(loads_past_the_helper(engine));
    assert!(!loads_past_the_helper(&format!(
        "{engine}\ne.flash_attn = common::golden_flash_attn();"
    )));
    assert!(!loads_past_the_helper("// ModelConfig::from_gguf(&file)"));
    assert!(!loads_past_the_helper("common::golden_config(&file)"));
}

/// The functions of `source` that build an engine and do not pin the
/// process's backend. A test of the same binary that pins the CPU while
/// such a load's engine runs moves it from Metal's sum to the CPU's
/// between two answers: `t5_graphs` did so on a Mac without i8mm.
fn builders_without_a_pin(source: &str) -> Vec<String> {
    let mut functions: Vec<(String, String)> = Vec::new();
    for line in source.lines() {
        // A comment names loaders without calling them.
        if line.trim_start().starts_with("//") {
            continue;
        }
        let head = line.strip_prefix("pub ").unwrap_or(line);
        if let Some(rest) = head.strip_prefix("fn ") {
            let name = rest.split(['(', '<']).next().unwrap();
            functions.push((name.to_string(), String::new()));
        }
        if let Some((_, body)) = functions.last_mut() {
            body.push_str(line);
            body.push('\n');
        }
    }
    let builds = |b: &str| b.contains("_engine_from_path(") || b.contains("Decoder::from_gguf");
    let pins = |b: &str| {
        ["backend();", "pin_backend(", "golden_config("]
            .iter()
            .any(|p| b.contains(p))
    };
    functions
        .into_iter()
        .filter(|(_, body)| builds(body) && !pins(body))
        .map(|(name, _)| name)
        .collect()
}

#[test]
fn every_shared_loader_pins_the_backend() {
    let common = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/common");
    let mut wrong = Vec::new();
    for entry in std::fs::read_dir(&common).expect("tests/common is readable") {
        let path = entry.unwrap().path();
        let source = std::fs::read_to_string(&path).unwrap();
        for name in builders_without_a_pin(&source) {
            wrong.push(format!("{}: {name}", path.display()));
        }
    }
    assert!(
        wrong.is_empty(),
        "call common::backend() before the load in:\n{}",
        wrong.join("\n")
    );
}

#[test]
fn a_loader_that_forgets_the_pin_is_caught() {
    let source = "pub fn pinned() {\n    super::backend();\n    \
                  load_t5_engine_from_path(p);\n}\nfn forgets() {\n    // backend();\n    \
                  load_t5_engine_from_path(p);\n}\n";
    assert_eq!(builders_without_a_pin(source), ["forgets"]);
}
