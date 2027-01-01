//! `frink run` where the model's numbers leave their range (#1205): it
//! says so and exits with a failure, and what it had written stays written.

use std::process::{Command, Output};

#[path = "../../frink-models/tests/common/poison.rs"]
mod poison;
use poison::poisoned;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../frink-models/tests/fixtures/llama_suppress_tiny.gguf"
);

fn run(model: &str, extra: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_frink"));
    for switch in frink_models::offload::SWITCHES {
        cmd.env_remove(switch);
    }
    cmd.env("FRINK_QUIET", "1")
        .args(["--allow-multiple-instances", "-dev", "none", "--no-cnv"])
        .args(["-m", model, "-p", "ab", "-n", "8"])
        .args(extra);
    cmd.output().expect("running frink")
}

/// Sabotage: drop the check from `Sampler::sample_inner`; red.
#[test]
fn run_fails_by_name_on_an_unusable_row() {
    assert!(run(FIXTURE, &["--temp", "0"]).status.success());
    let bad = poisoned(FIXTURE, None);
    for extra in [
        &["--temp", "0"][..],
        &["--temp", "0", "--grammar", "root ::= [a-z]+"],
        &["--temp", "1"],
    ] {
        let out = run(bad.path(), extra);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{extra:?}: {stderr}");
        assert!(stderr.contains("the model's output"), "{extra:?}: {stderr}");
        assert!(stderr.contains("after position"), "{extra:?}: {stderr}");
    }
}
