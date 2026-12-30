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

/// `frink run` on a dedicated engine's fixture, for twelve tokens.
fn decode(fixture: &str, flags: &[&str]) -> Output {
    let model = format!(
        "{}/../frink-models/tests/fixtures/{fixture}.gguf",
        env!("CARGO_MANIFEST_DIR")
    );
    let mut args = vec!["-m", &model, "-p", "a", "-n", "12", "--temp", "0"];
    args.push("--no-cnv");
    args.extend(flags);
    frink(&args)
}

fn answers(fixture: &str, flags: &[&str]) -> Vec<u8> {
    let out = decode(fixture, flags);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{fixture} {flags:?}: {err}");
    assert!(
        !out.stdout.is_empty(),
        "{fixture} {flags:?} printed nothing"
    );
    out.stdout
}

fn refuses(fixture: &str, flags: &[&str], why: &str) {
    let out = decode(fixture, flags);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{fixture} {flags:?} ran");
    assert!(err.contains(why), "{fixture} {flags:?}: {err}");
}

/// An engine with no device path refuses an offload asked for, and gives
/// the same tokens with no flag as with `-ngl 0`, on every build: a GPU
/// build's default offload must not reach it. With no flag, dropping the
/// engine's `HostScope` sends its matvecs to the device.
#[test]
fn a_host_only_engine_refuses_an_offload_and_answers_the_same_without_one() {
    for fixture in ["deepseek41_mxfp4_tiny", "nemochonk_mxfp4_tiny"] {
        for flags in [&["-ngl", "1"][..], &["-ngl", "99"], &["-ngl", "all"]] {
            refuses(fixture, flags, "Pass -ngl 0");
        }
        assert_eq!(answers(fixture, &[]), answers(fixture, &["-ngl", "0"]));
    }
}

/// Qwen4 runs whole on Metal or whole on the host (#1086): an offload
/// asked for is done or refused by what it lacks, and is never a run on
/// the host. The fixture is F32: the host multiplies Q8_0 in integers,
/// which on these small models is another answer than f32's.
///
/// Sabotage: drop `require_device` from `run_qwen4exp_infer`, and the f32
/// cache runs.
#[test]
fn an_offload_of_qwen4_is_done_or_refused() {
    an_offload_is_done_or_refused("qwen4exp_tiny");
}

/// And GLM-5.3-Flash (#1100).
///
/// Sabotage: the same line of `run_glm5_next_infer`.
#[test]
fn an_offload_of_glm5_next_is_done_or_refused() {
    an_offload_is_done_or_refused("glm5_next_tiny");
}

/// And DeepSeek-V4 (#1110).
///
/// Sabotage: the same line of `run_deepseek4_infer`.
#[test]
fn an_offload_of_deepseek4_is_done_or_refused() {
    an_offload_is_done_or_refused("deepseek4_tiny");
}

fn an_offload_is_done_or_refused(fixture: &str) {
    let host = answers(fixture, &["-ngl", "0"]);
    assert_eq!(answers(fixture, &[]), host);
    assert_eq!(answers(fixture, &["-ctk", "f32", "-ctv", "f32"]), host);
    if !cfg!(feature = "metal") {
        for flags in [&["-ngl", "1"][..], &["-ngl", "99"], &["-ngl", "all"]] {
            refuses(fixture, flags, "build with --features metal");
        }
        return;
    }
    refuses(fixture, &["-ngl", "1"], "PARTIAL");
    let f32_cache = ["-ctk", "f32", "-ctv", "f32"];
    for ask in [&["-ngl", "all"][..], &["-ngl", "99"], &["-dev", "metal"]] {
        assert_eq!(answers(fixture, ask), host, "{ask:?}");
        refuses(fixture, &[ask, &f32_cache].concat(), "not f16");
    }
}
