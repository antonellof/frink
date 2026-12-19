//! The device flags decide where the process runs, not only what it
//! writes to the environment.
//!
//! `frink -m model.gguf -ngl 0` ran on Metal (#872): the process
//! registered itself, which fixes the backend for its lifetime, before it
//! read the flags. `offload::select` refuses a run whose backend was
//! fixed to another device, so on a build with a GPU backend each of
//! these fails if that order comes back. `FRINK_METAL` and the other
//! switches are removed, because setting one by hand is what hid it.

use std::process::{Command, Output};

const MODEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../frink-models/tests/fixtures/qwen2vl_text_tiny.gguf"
);
/// One with a tensor `quant-sensitivity` can round-trip.
const QUANTIZABLE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../frink-models/tests/fixtures/llama_biases_tiny.gguf"
);

fn frink(args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_frink"));
    for switch in frink_models::offload::SWITCHES {
        cmd.env_remove(switch);
    }
    cmd.arg("--allow-multiple-instances")
        .env("FRINK_QUIET", "1")
        // The fit check's headroom is more than CI's Mac has free (#863).
        .env("FRINK_SSD_STREAMING", "0")
        .args(args)
        .output()
        .expect("running frink")
}

fn runs(args: &[&str]) {
    let out = frink(args);
    assert!(
        out.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn run_on_the_host_settles_on_the_host() {
    for flags in [&["-dev", "none"][..], &["-dev", "cpu"], &["-ngl", "0"]] {
        let mut args = vec!["-m", MODEL, "-p", "a", "-n", "2", "--temp", "0", "--no-cnv"];
        args.extend(flags);
        runs(&args);
    }
}

#[test]
fn quant_sensitivity_settles_on_the_host() {
    runs(&[
        "quant-sensitivity",
        "-m",
        QUANTIZABLE,
        "-p",
        "a",
        "--layers",
        "0:1",
    ]);
}
