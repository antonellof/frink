//! A dense llama decode on an AMD GPU is token-identical to the CPU.
//!
//! The backend is pinned once per process (`FRINK_CUDA` is read into a
//! `OnceLock`), so one process cannot run both sides. The test re-runs
//! its own binary twice, once per backend, each child printing the
//! greedy token ids, and compares them. Needs:
//!
//! ```bash
//! FRINK_TEST_SMOLLM2_GGUF=/path/SmolLM2-135M-Instruct-Q8_0.gguf \
//!   cargo test -p frink-models --features rocm --test rocm_dense_decode -- --ignored --nocapture
//! ```
//!
//! **Never run on an AMD GPU.** `#[ignore]`d until it has.

#![cfg(feature = "rocm")]

use std::path::PathBuf;
use std::process::Command;

use frink_gguf::ShardedGguf;
use frink_models::config::ModelConfig;
use frink_models::decoder::Decoder;
use frink_models::tokenizer::{GgufBpeTokenizer, SpecialTokens};

const PROMPT: &str = "The capital of France is";
const NEW_TOKENS: usize = 32;
const CHILD: &str = "FRINK_ROCM_DECODE_CHILD";

fn model_path() -> PathBuf {
    PathBuf::from(
        std::env::var("FRINK_TEST_SMOLLM2_GGUF")
            .expect("FRINK_TEST_SMOLLM2_GGUF names a dense llama GGUF (SmolLM2-135M Q8_0)"),
    )
}

fn argmax(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
        .expect("non-empty logits")
}

/// The greedy ids for [`PROMPT`] on whatever backend this process was
/// started on: the prompt in one batch, then one token at a time.
fn greedy_ids() -> Vec<usize> {
    let path = model_path();
    let file = ShardedGguf::open(&path).expect("open GGUF");
    let config = ModelConfig::from_gguf(&file).expect("from_gguf");
    let tok = GgufBpeTokenizer::from_gguf(&file).expect("tokenizer");
    let decoder = Decoder::from_gguf(&path, config.clone()).expect("load decoder");
    let prompt: Vec<usize> = tok
        .encode(PROMPT, SpecialTokens::Parse)
        .into_iter()
        .map(|t| t as usize)
        .collect();
    let mut caches = config.new_kv_caches();
    let mut logits = decoder
        .forward_batch(&prompt, 0, &mut caches)
        .pop()
        .expect("non-empty prompt");
    let mut out = Vec::with_capacity(NEW_TOKENS);
    for step in 0..NEW_TOKENS {
        let next = argmax(&logits);
        out.push(next);
        logits = decoder.forward_token(next, prompt.len() + step, &mut caches);
    }
    out
}

/// One side of the comparison, run only as a child of the test below:
/// prints `ids: ...` and, on the GPU side, that the GPU was used.
#[test]
#[ignore = "a child of rocm_dense_decode_matches_the_cpu; not run on its own"]
fn child_prints_greedy_ids() {
    if std::env::var_os(CHILD).is_none() {
        return;
    }
    let ids = greedy_ids();
    println!("gpu: {}", frink_core::weight_matrix::cuda_dense_enabled());
    println!(
        "ids: {}",
        ids.iter()
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(",")
    );
}

fn run_child(cuda: &str) -> (bool, String) {
    let exe = std::env::current_exe().expect("the test binary");
    let out = Command::new(exe)
        .args([
            "--ignored",
            "--exact",
            "child_prints_greedy_ids",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .env("FRINK_CUDA", cuda)
        .env("FRINK_METAL", "0")
        .env("FRINK_VULKAN", "0")
        .output()
        .expect("spawn the child");
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(
        out.status.success(),
        "child FRINK_CUDA={cuda} failed:\n{text}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let line = |key: &str| {
        text.lines()
            .find_map(|l| l.strip_prefix(key))
            .unwrap_or_else(|| panic!("child FRINK_CUDA={cuda} printed no `{key}`:\n{text}"))
            .trim()
            .to_string()
    };
    (line("gpu:") == "true", line("ids:"))
}

/// **The R2 hardware gate.** SmolLM2-135M (a dense llama) decodes the
/// same 32 greedy tokens on an RDNA or CDNA GPU as on the CPU.
#[test]
#[ignore = "needs an RDNA or CDNA GPU and FRINK_TEST_SMOLLM2_GGUF. Run: cargo test -p frink-models --features rocm --test rocm_dense_decode -- --ignored --nocapture"]
fn rocm_dense_decode_matches_the_cpu() {
    let (cpu_used_gpu, cpu) = run_child("0");
    let (gpu_used_gpu, gpu) = run_child("1");
    assert!(!cpu_used_gpu, "the CPU side ran on the GPU");
    assert!(gpu_used_gpu, "the ROCm side never enabled the GPU");
    eprintln!("cpu:  {cpu}\nrocm: {gpu}");
    assert_eq!(gpu, cpu, "ROCm and CPU greedy tokens diverge");
}
