//! `frink run` on a checkpoint that suppresses tokens
//! (`tokenizer.ggml.suppress_tokens`, #958), held to libllama's decode
//! (`tools/oracle/suppress_decode.cpp`).

use std::process::Command;

use serde_json::Value;

const TESTS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../frink-models/tests");

fn read(name: &str) -> Value {
    let text = std::fs::read_to_string(format!("{TESTS}/llama_suppress/{name}.json"));
    serde_json::from_str(&text.unwrap()).unwrap()
}

/// Sabotage: `self.logit_bias.clone()` alone in `InferArgs::sampling`; red.
#[test]
fn run_never_samples_a_suppressed_token() {
    let (spec, golden) = (read("cases"), read("golden"));
    let cases = spec["cases"].as_array().unwrap();
    let golden = golden["cases"].as_array().unwrap();
    assert_eq!(cases.len(), golden.len());
    for (case, want) in cases.iter().zip(golden) {
        assert_eq!(case["name"], want["name"]);
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_frink"));
        for switch in frink_models::offload::SWITCHES {
            cmd.env_remove(switch);
        }
        cmd.env("FRINK_QUIET", "1")
            .args(["--allow-multiple-instances", "-dev", "none", "--no-cnv"])
            // As the golden is written.
            .arg("--special")
            .args(["-m", &format!("{TESTS}/fixtures/llama_suppress_tiny.gguf")])
            .args(["-p", spec["prompt"].as_str().unwrap(), "--temp", "0"])
            .args(["-n", &spec["n_predict"].to_string()])
            .arg("--repeat-penalty")
            .arg(case["repeat"].as_f64().unwrap_or(1.0).to_string());
        for bias in case["bias"].as_array().unwrap() {
            cmd.args(["-l", bias.as_str().unwrap()]);
        }
        let out = cmd.output().expect("running frink");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{stderr}");
        let text = String::from_utf8(out.stdout).unwrap();
        assert_eq!(text.trim(), want["text"], "{}: {stderr}", case["name"]);
    }
}
