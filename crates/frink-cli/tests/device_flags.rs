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

/// A file of the models' fixtures, or the one at an absolute `fixture`.
fn path_of(fixture: &str) -> String {
    let fixtures = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../frink-models/tests/fixtures"
    );
    let path = std::path::Path::new(fixtures).join(format!("{fixture}.gguf"));
    path.to_str().expect("a UTF-8 path").to_string()
}

/// `frink run` on a dedicated engine's fixture, for twelve tokens.
fn decode(fixture: &str, flags: &[&str]) -> Output {
    let model = path_of(fixture);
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
    for fixture in [
        "deepseek41_mxfp4_tiny",
        "nemochonk_mxfp4_tiny",
        "rwkv6_q8_tiny",
        "rwkv6qwen2_q8_tiny",
    ] {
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

/// And ZAYA1 (#1212).
///
/// Sabotage: the same line of `run_zaya1_infer`.
#[test]
fn an_offload_of_zaya1_is_done_or_refused() {
    an_offload_is_done_or_refused("zaya1_tiny");
}

/// And Metis 1.6 (#1212).
///
/// Sabotage: the same line of `run_metis16_infer`.
#[test]
fn an_offload_of_metis16_is_done_or_refused() {
    an_offload_is_done_or_refused("metis16_tiny");
}

/// And RWKV-7 (#1242). Its heads are 64 wide on the device and nothing else:
/// cut into others, the same weights run on the host and are refused there.
///
/// Sabotage: the same line of `run_rwkv_infer`.
#[test]
fn an_offload_of_rwkv7_is_done_or_refused() {
    // Its state is single precision whatever the cache types say.
    for fixture in ["rwkv7_tiny", "arwkv7_tiny"] {
        for ask in an_offload_is_done(fixture).into_iter().flatten() {
            assert_eq!(answers(fixture, &ask), answers(fixture, &["-ngl", "0"]));
        }
    }
    let key = b"rwkv7.wkv.head_size\x04\0\0\0";
    let mut file = std::fs::read(path_of("rwkv7_tiny")).expect("the fixture");
    let at = file.windows(key.len()).position(|w| w == key);
    let at = at.expect("its head size") + key.len();
    assert_eq!(file[at..at + 4], 64u32.to_le_bytes());
    file[at..at + 4].copy_from_slice(&128u32.to_le_bytes());
    let wide = concat!(env!("CARGO_TARGET_TMPDIR"), "/rwkv7_wide_heads");
    std::fs::write(path_of(wide), file).expect("writing it");
    assert_eq!(answers(wide, &[]), answers(wide, &["-ngl", "0"]));
    let why = match cfg!(feature = "metal") {
        true => "is not 64",
        false => "build with --features metal",
    };
    refuses(wide, &["-ngl", "all"], why);
}

/// And DeepSeek-V4 (#1110).
///
/// Sabotage: the same line of `run_deepseek4_infer`.
#[test]
fn an_offload_of_deepseek4_is_done_or_refused() {
    an_offload_is_done_or_refused("deepseek4_tiny");
}

/// The models of `frink_models::mla_dsa` run whole on Metal, or on the host
/// with their products of quantized matrices on the device, and the run says which when it is not the first. A cache it
/// does not have is refused, and a setting it does not read is named.
///
/// Sabotage: drop the notes from `run_mla_dsa_infer`, or `engine_kv_dtype`.
#[test]
fn an_offload_of_latent_attention_is_done_or_explained() {
    for fixture in [
        "glm_dsa_topk_tiny",
        "deepseek32_tiny",
        "dots3note_tiny",
        "mistral_large4_tiny",
        "glm_loop_tiny",
        "kimi_linear_tiny",
        "kimi_k3_tiny",
        "kimi_k31_shared_tiny",
        "bailingmoe3_tiny",
        "raon1_tiny",
        "xing4_0_tiny",
        // Without an indexer. `hy_v4_tiny`'s has a cut nearer than a rounding
        // on this prompt: libllama ends the answer with token 41 on the CPU
        // and with 10 on Metal, and so does Frink.
        "hy_v4_full_tiny",
        "hy_v4_flash_tiny",
        "hy_v4_flash_engram_tiny",
        "minimax_m3_tiny",
    ] {
        an_offload_is_done_or_explained(fixture);
    }
}

/// MiniMax-M3 chooses what it reads only with flash attention, as in
/// llama.cpp, which warns without it.
///
/// Sabotage: drop the notes from `run_mla_dsa_infer`.
#[test]
fn minimax_m3_without_flash_attention_says_so() {
    let said = |flags: &[&str]| {
        let out = decode("minimax_m3_tiny", flags);
        let err = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{err}");
        err.matches("flash attention is off").count()
    };
    let f32_cache = ["-ngl", "0", "-ctk", "f32", "-ctv", "f32"];
    assert_eq!(said(&["-ngl", "0"]), 0);
    assert_eq!(said(&f32_cache), 0);
    assert_eq!(said(&[&f32_cache[..], &["-fa", "off"]].concat()), 1);
    if cfg!(feature = "metal") {
        let off = ["-ngl", "all", "-fa", "off"];
        refuses(
            "minimax_m3_tiny",
            &off,
            "without flash attention on the CPU only",
        );
    }
}

fn an_offload_is_done_or_explained(fixture: &str) {
    let f32_cache = ["-ctk", "f32", "-ctv", "f32"];
    let host = answers(fixture, &["-ngl", "0"]);
    for flags in [
        &[][..],
        &f32_cache,
        &[&f32_cache[..], &["-fa", "off", "-ngl", "0"]].concat(),
    ] {
        assert_eq!(answers(fixture, flags), host, "{flags:?}");
    }
    let q8 = ["-ngl", "0", "-ctk", "q8_0", "-ctv", "q8_0"];
    refuses(fixture, &q8, "it runs f16 (the default) or f32");
    let mixed = ["-ngl", "0", "-ctk", "f32"];
    refuses(fixture, &mixed, "keeps K and V at one type");

    let said = |flags: &[&str], what: &str| {
        let err = decode(fixture, flags).stderr;
        String::from_utf8_lossy(&err).matches(what).count()
    };
    let (unread, partly) = (
        "FRINK_EXPERT_CACHE_BYTES has no effect",
        "K/V store is not f16",
    );
    assert_eq!(said(&["-ngl", "0"], unread), 0);
    if cfg!(feature = "metal") {
        assert_eq!(answers(fixture, &["-ngl", "all"]), host);
        assert_eq!(said(&["-ngl", "all"], partly), 0);
        let whole_not = [&["-ngl", "all"][..], &f32_cache].concat();
        assert_eq!(answers(fixture, &whole_not), host);
        assert_eq!(said(&whole_not, partly), 1);
    }
    let model = format!(
        "{}/../frink-models/tests/fixtures/{fixture}.gguf",
        env!("CARGO_MANIFEST_DIR")
    );
    let out = Command::new(env!("CARGO_BIN_EXE_frink"))
        .env("FRINK_EXPERT_CACHE_BYTES", "1000")
        .args([
            "--allow-multiple-instances",
            "-m",
            &model,
            "-p",
            "a",
            "-n",
            "2",
        ])
        .args(["--temp", "0", "--no-cnv", "-ngl", "0"])
        .output()
        .expect("running frink");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{err}");
    assert_eq!(err.matches(unread).count(), 1, "{err}");
}

/// Over a cache the device does not have, the offload is refused.
fn an_offload_is_done_or_refused(fixture: &str) {
    if let Some(f32_cache) = an_offload_is_done(fixture) {
        for ask in f32_cache {
            refuses(fixture, &ask, "not f16");
        }
    }
}

/// An offload in a build with Metal is whole and gives the host's answer, and is
/// refused in one without. Returns the same offloads over an f32 cache, where
/// there is a device.
fn an_offload_is_done(fixture: &str) -> Option<[Vec<&'static str>; 3]> {
    let host = answers(fixture, &["-ngl", "0"]);
    assert_eq!(answers(fixture, &[]), host);
    let f32_cache = ["-ctk", "f32", "-ctv", "f32"];
    assert_eq!(answers(fixture, &f32_cache), host);
    if !cfg!(feature = "metal") {
        for flags in [&["-ngl", "1"][..], &["-ngl", "99"], &["-ngl", "all"]] {
            refuses(fixture, flags, "build with --features metal");
        }
        return None;
    }
    refuses(fixture, &["-ngl", "1"], "PARTIAL");
    let asks = [&["-ngl", "all"][..], &["-ngl", "99"], &["-dev", "metal"]];
    for ask in asks {
        assert_eq!(answers(fixture, ask), host, "{ask:?}");
    }
    Some(asks.map(|ask| [ask, &f32_cache].concat()))
}
