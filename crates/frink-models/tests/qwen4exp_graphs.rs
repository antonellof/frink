//! Qwen4 (`src/models/qwen4exp.cpp`) at the pin, checked against
//! llama.cpp itself, on frink's own engine
//! (`frink_models::models::qwen4exp`).
//!
//! # Where the numbers come from
//!
//! `fixtures/decode_steps/qwen4exp*.txt` are libllama's greedy 32-step
//! decode, the prompt as one batch and every later token as its own
//! one-token `llama_decode` (`scripts/gptoss_reference_logits.cpp`, CPU,
//! F32 KV, flash attention off); `tools/oracle/goldens.tsv` holds the
//! commands. The fixtures are `scripts/make_qwen4exp_fixture.py`'s.
//!
//! The indexer keeps two blocks of four positions. `qwen4exp` starts at
//! six tokens and crosses that while it decodes; `_long` starts at 230.
//! `_q8` is held on the int-dot path in `qwen4exp_int_dot.rs`.

mod common;
use common::engine_golden::{
    assert_engine_matches_golden, greedy, long_prompt, read_golden, worst_rows, STEPS,
};
use common::qwen4exp::load;
use common::{tolerance, worst_vs, GRAPH_PROMPT};
use frink_core::kv_store::KvDtype;
use frink_models::Engine;

/// Another cut of the prompt than the golden's: a batch's width decides
/// which F32 product ggml runs, so the last bits move on every host.
const BATCH_TOL: f32 = 2e-4;

/// How far golden `name` is allowed to be on this host.
///
/// The goldens are the oracle's on x86 with AVX2, and there frink's logits
/// are libllama's to the bit. An ARM host sums an F32 product in another
/// order, as libllama built for it does: on the same prompts the pin's own
/// arm64 build is 1.01e-4 (plain), 3.5e-4 (merged) and 1.86e-4 (dense) from
/// the goldens, and frink on an i8mm Mac 9.97e-5, 6.7e-4 and 1.84e-4.
fn tol(name: &str) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // The comparison is strict.
        return f32::MIN_POSITIVE;
    }
    match name {
        "qwen4exp_merged" => 2e-3,
        "qwen4exp_dense" => 5e-4,
        _ => BATCH_TOL,
    }
}

/// Separate and merged tensors, three streams and four, experts and none.
#[test]
fn every_layout_matches_llama_cpp_prefill_and_greedy_decode() {
    for name in ["qwen4exp", "qwen4exp_merged", "qwen4exp_dense"] {
        assert_engine_matches_golden(&load(name, None), name, &GRAPH_PROMPT, &[6], tol(name));
    }
}

#[test]
fn every_layout_matches_llama_cpp_far_past_the_indexers_budget() {
    for name in ["qwen4exp", "qwen4exp_merged", "qwen4exp_dense"] {
        let golden = format!("{name}_long");
        let engine = load(name, None);
        assert_engine_matches_golden(&engine, &golden, &long_prompt(), &[230], tol(name));
    }
}

/// Wherever the batches end (inside a block, on its edge, or after every
/// token) the answer is the one batch's, and so libllama's: the delta
/// state, the unfinished block's keys, the n-gram's tokens and its
/// convolution's inputs all carry over. libllama's own cut decode is
/// `qwen4exp_long_cut`.
#[test]
fn a_batch_boundary_changes_nothing() {
    let engine = load("qwen4exp", None);
    let prompt = long_prompt();
    let cut = [227, 3];
    assert_engine_matches_golden(&engine, "qwen4exp_long_cut", &prompt, &cut, tol("qwen4exp"));
    let golden = read_golden("qwen4exp_long");
    for batches in [
        vec![1; 230],
        vec![2, 228],
        vec![12, 1, 217],
        vec![11, 100, 119],
    ] {
        let rows = greedy(&engine, &prompt, &batches, STEPS);
        let worst = worst_rows(&rows, &golden.logits);
        assert!(
            worst < tolerance(BATCH_TOL),
            "{} batches starting {:?}: {worst:e}",
            batches.len(),
            &batches[..batches.len().min(3)]
        );
    }
}

/// A prompt longer than one ubatch is cut by [`Engine::prefill`] itself.
#[test]
fn a_prompt_past_one_ubatch_is_the_same_prompt() {
    let engine = load("qwen4exp", None);
    let prompt: Vec<usize> = long_prompt().into_iter().cycle().take(600).collect();
    let whole = engine.prefill(&prompt, 0, &mut engine.new_state());
    let mut state = engine.new_state();
    engine.prefill(&prompt[..301], 0, &mut state);
    let halves = engine.prefill(&prompt[301..], 301, &mut state);
    let worst = worst_vs(&whole, &halves);
    assert!(worst < tolerance(BATCH_TOL), "{worst:e}");
}

/// The default f16 cache runs ggml's flash kernels: the tiled one on the
/// layer that reads everything and the one-row one on the layers that
/// choose. The choice must leave the same positions out.
#[test]
fn the_f16_cache_reads_the_same_positions_on_both_kernels() {
    let mut engine = load("qwen4exp", None);
    engine.kv_dtype = KvDtype::F16;
    engine.flash_attn = Default::default();
    let prompt = long_prompt();
    let golden = read_golden("qwen4exp_long");
    for batches in [vec![230], vec![1; 230]] {
        let rows = greedy(&engine, &prompt, &batches, 4);
        let worst = worst_rows(&rows, &golden.logits[..4]);
        // Rounding K, V and the block keys to f16, not a choice: a wrong
        // block moves these logits by far more.
        assert!(worst < 2e-2, "{} batches: {worst:e}", batches.len());
    }
}

/// A file with its MTP head runs the trunk alone, as upstream's text
/// graph does: the same answer to the bit as the file without one.
#[test]
fn the_mtp_block_is_skipped() {
    let plain = greedy(&load("qwen4exp", None), &GRAPH_PROMPT, &[6], 4);
    let mtp = load("qwen4exp_mtp", None);
    assert_eq!(mtp.hp.n_layer, 7);
    assert_eq!(greedy(&mtp, &GRAPH_PROMPT, &[6], 4), plain);
}

/// Streaming decides where an expert's bytes come from and nothing else.
/// The budget is below one layer's experts, so the store must evict, and
/// the logits are the resident ones to the bit.
#[test]
fn a_small_expert_store_answers_bit_for_bit() {
    let resident = load("qwen4exp_q8", None);
    assert!(resident.expert_store().is_none());
    let prompt = long_prompt();
    let want = greedy(&resident, &prompt, &[230], 12);
    let total = resident.routed_expert_bytes();
    let streamed = load("qwen4exp_q8", Some(total as u64 / 12));
    assert_eq!(greedy(&streamed, &prompt, &[230], 12), want);
    let stats = streamed.expert_store().expect("a store").stats();
    assert!(stats.evictions > 0, "nothing was evicted: {stats:?}");
    assert!(stats.hits + stats.misses > 0);
}

/// Loading reads no row of the n-gram table, and a token at most one a
/// hash head.
#[test]
fn the_n_gram_table_is_read_by_the_row() {
    let engine = load("qwen4exp", None);
    assert_eq!(engine.table_rows_read(), Some(0));
    greedy(&engine, &GRAPH_PROMPT, &[6], 1);
    let read = engine.table_rows_read().unwrap();
    assert!((4..=6 * 4).contains(&read), "{read} rows");
    assert_eq!(load("qwen4exp_dense", None).table_rows_read(), None);
}

/// TEMPORARY (#1086): every combination of fused sums, on CI's x86.
#[test]
fn zz_diagnose_the_hosts_products() {
    let mut table = String::new();
    for l in std::fs::read_to_string("/proc/cpuinfo")
        .unwrap_or_default()
        .lines()
    {
        if l.starts_with("model name") {
            table += &format!("DIAG {l}\n");
            break;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        table += &format!(
            "DIAG avx512f {}\n",
            std::is_x86_feature_detected!("avx512f")
        );
    }
    let grid = || {
        (0x3a80_0000u32..0x4180_0000)
            .step_by(101)
            .map(f32::from_bits)
    };
    let off: Vec<f32> = grid()
        .filter(|x| x.ln_1p() != f64::from(*x).ln_1p() as f32)
        .collect();
    table += &format!(
        "DIAG log1pf not rounded at {} of {}\n",
        off.len(),
        grid().count()
    );
    for x in off.iter().step_by(off.len() / 6 + 1) {
        table += &format!("DIAG at {:#x} is {:#x}\n", x.to_bits(), x.ln_1p().to_bits());
    }
    for bits in [0, 4u8] {
        frink_models::models::qwen4exp::FUSE.store(bits, std::sync::atomic::Ordering::Relaxed);
        for (file, name) in [
            ("qwen4exp", "qwen4exp"),
            ("qwen4exp", "qwen4exp_long"),
            ("qwen4exp_merged", "qwen4exp_merged"),
            ("qwen4exp_merged", "qwen4exp_merged_long"),
            ("qwen4exp_dense", "qwen4exp_dense"),
            ("qwen4exp_dense", "qwen4exp_dense_long"),
        ] {
            let g = read_golden(name);
            let rows = greedy(&load(file, None), &g.prompt, &[g.prompt.len()], STEPS);
            let first = worst_rows(&rows[..1], &g.logits[..1]);
            let all = worst_rows(&rows, &g.logits);
            table += &format!(
                "DIAG pre{} post{} conv{} {name}: prefill {first:e} all {all:e}\n",
                bits & 1,
                bits >> 1 & 1,
                bits >> 2
            );
        }
    }
    panic!("\n{table}");
}

/// TEMPORARY (#1086).
#[test]
fn zz_dump_the_prefill() {
    if std::env::var_os("ZZ_CONV").is_some() {
        frink_models::models::qwen4exp::FUSE.store(4, std::sync::atomic::Ordering::Relaxed);
    }
    let e = load(&std::env::var("ZZ_DUMP").unwrap_or("qwen4exp".into()), None);
    let out = e.prefill(&GRAPH_PROMPT, 0, &mut e.new_state());
    frink_core::ggml_f32::zz_dump("logits", &out);
}
