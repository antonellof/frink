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

/// An engine with no device path refuses an offload asked for, and gives
/// the same tokens with no flag as with `-ngl 0`, on every build: a GPU
/// build's default offload must not reach it. With no flag, dropping the
/// engine's `HostScope` sends its matvecs to the device.
#[test]
fn a_host_only_engine_refuses_an_offload_and_answers_the_same_without_one() {
    for fixture in [
        "deepseek4_mxfp4_tiny",
        "nemochonk_mxfp4_tiny",
        "qwen4exp_q8_tiny",
        "glm5_next_q8_tiny",
    ] {
        let model = format!(
            "{}/../frink-models/tests/fixtures/{fixture}.gguf",
            env!("CARGO_MANIFEST_DIR")
        );
        let run = |flags: &[&str]| {
            let mut args = vec!["-m", &model, "-p", "a", "-n", "12", "--temp", "0"];
            args.push("--no-cnv");
            args.extend(flags);
            frink(&args)
        };
        for flags in [&["-ngl", "1"][..], &["-ngl", "99"], &["-ngl", "all"]] {
            let out = run(flags);
            let err = String::from_utf8_lossy(&out.stderr);
            assert!(!out.status.success(), "{fixture} {flags:?} ran");
            assert!(err.contains("Pass -ngl 0"), "{fixture} {flags:?}: {err}");
        }
        let host = run(&["-ngl", "0"]);
        assert!(
            host.status.success(),
            "{fixture}: {}",
            String::from_utf8_lossy(&host.stderr)
        );
        assert!(!host.stdout.is_empty(), "{fixture} printed nothing");
        let default = run(&[]);
        assert_eq!(default.stdout, host.stdout, "{fixture}");
    }
}
