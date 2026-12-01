use std::path::Path;
use std::process::Command;

#[test]
fn verbose_bench_reports_model_loading_on_stderr_only() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../frink-models/tests/fixtures/llama_biases_tiny.gguf");

    for flag in [None, Some("-v"), Some("--verbose")] {
        let output = Command::new(env!("CARGO_BIN_EXE_frink"))
            .args(["bench", "--allow-multiple-instances", "-m"])
            .arg(&fixture)
            .args(["-ngl", "0", "-p", "2", "-n", "0", "-r", "2"])
            .args(["--max-load", "0", "-o", "json"])
            .args(flag)
            .output()
            .expect("run frink bench on the tiny fixture");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{stderr}");
        assert_eq!(
            stderr.contains("frink bench: loading "),
            flag.is_some(),
            "{flag:?}: {stderr}"
        );
        let rows: serde_json::Value =
            serde_json::from_slice(&output.stdout).expect("stdout contains only benchmark JSON");
        assert_eq!(rows[0]["n_prompt"], 2);
    }
}
