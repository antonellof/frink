//! `frink run` on an encoder-decoder, from text: the encoder reads the text
//! with the BOS and EOS that the file asks for, and the decoder starts from
//! its own token (`tools/completion/completion.cpp:527-541`).

use std::process::Command;

fn fixture(name: &str) -> String {
    format!(
        "{}/../frink-models/tests/fixtures/{name}_tiny.gguf",
        env!("CARGO_MANIFEST_DIR")
    )
}

/// What `frink run` prints, or its error.
fn run(model: &str, prompt: &str, extra: &[&str]) -> Result<String, String> {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_frink"));
    for switch in frink_models::offload::SWITCHES {
        cmd.env_remove(switch);
    }
    cmd.env("FRINK_QUIET", "1")
        .args(["--allow-multiple-instances", "-dev", "none", "--no-cnv"])
        .args(["-m", model, "-p", prompt, "--temp", "0"])
        .args(extra);
    let out = cmd.output().expect("running frink");
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).into_owned());
    }
    let text = String::from_utf8(out.stdout).unwrap();
    Ok(text.strip_suffix('\n').expect("a last line").to_string())
}

fn answer(model: &str, n: &str) -> String {
    run(&fixture(model), "ab c d ab  e", &["-n", n]).unwrap_or_else(|e| panic!("{model}: {e}"))
}

/// The answers are libllama's (`scripts/gptoss_reference_logits.cpp`) to the
/// ids its tokenizer gives: `49 10 12 49 14 2` for the first file, which
/// adds an EOS, and the same after a BOS for the second.
///
/// Sabotage: the prompt's bare pieces in `run/prompt.rs`; the decoder from
/// token 0 in `T5Engine::encode_prompt`.
#[test]
fn the_answer_to_a_text_is_llama_cpps() {
    // 31 28 3 31 31, the third the unknown token.
    assert_eq!(answer("t5", "5"), "n lnn");
    // 44 26 44 43 30 30 19, then the EOS.
    assert_eq!(answer("t5_gated", "32"), " t k tt m mh");
}

/// `--ignore-eos` bans the end-of-generation tokens, it does not only go on
/// after them. Both answers are llama-completion's, and would have an EOS in
/// them. The second prompt is 601 tokens, past the 512 of a default ubatch
/// (`-ub 1024` there).
///
/// Sabotage: the bans in `InferArgs::sampling`.
#[test]
fn ignore_eos_takes_the_next_best_token_as_llama_completion() {
    let gated = ["-n", "16", "--ignore-eos"];
    let text = run(&fixture("t5_gated"), "ab c d ab  e", &gated).unwrap();
    assert_eq!(text, " t k tt m mhsgpabgpab cg");

    let long = ["-n", "12", "-c", "1024", "--ignore-eos"];
    let text = run(&fixture("t5"), &"a b c d e f ".repeat(100), &long).unwrap();
    assert_eq!(text, " l l j j j ju luch j");

    let grammar = ["-n", "4", "--ignore-eos", "--grammar", "root ::= \"a\""];
    let err = run(&fixture("t5"), "a b c", &grammar).unwrap_err();
    assert!(err.contains("not supported with a grammar"), "{err}");
}

/// The decoder has the whole context to itself, from its start token: the
/// prompt is the encoder's. llama-completion stops after 255 tokens in this
/// file's 256 ("context full"), whatever the prompt.
///
/// Sabotage: `prompt_rows` for the encoder-decoder too in `run_engine`.
#[test]
fn an_answer_stops_where_the_decoders_context_is_full() {
    for (n, tokens) in [("-1", 255), ("1000", 255), ("20", 20)] {
        let text = run(&fixture("t5"), "a b c", &["-n", n, "--ignore-eos"]).unwrap();
        assert_eq!(text, " d".repeat(tokens), "-n {n}");
    }
    let small = ["-n", "1000", "--ignore-eos", "-c", "16"];
    let text = run(&fixture("t5"), "a b c", &small).unwrap();
    assert_eq!(text, " d".repeat(15));
}

#[test]
fn a_prompt_longer_than_the_context_is_an_error() {
    let long = "a b c d ".repeat(80);
    for extra in [&["-n", "4"][..], &["-n", "4", "-c", "16"]] {
        let err = run(&fixture("t5"), &long, extra).unwrap_err();
        assert!(err.contains(">= context size"), "{err}");
    }
    // Past the trained length when asked, as llama-completion.
    run(&fixture("t5"), &long, &["-n", "4", "-c", "1024"]).unwrap();
}

/// With an EOS the empty prompt is one token, and libllama's answer to it is
/// `nn`. With neither BOS nor EOS llama-completion says "input is empty".
#[test]
fn an_empty_prompt_is_its_eos_or_an_error() {
    assert_eq!(run(&fixture("t5"), "", &["-n", "4"]).unwrap(), "nn");

    let mut file = std::fs::read(fixture("t5_gated")).unwrap();
    for key in [
        "tokenizer.ggml.add_bos_token",
        "tokenizer.ggml.add_eos_token",
    ] {
        let at = file.windows(key.len()).position(|w| w == key.as_bytes());
        // The value's type (7, a bool) and the value.
        let value = at.expect(key) + key.len();
        assert_eq!(file[value..value + 5], [7, 0, 0, 0, 1], "{key}");
        file[value + 4] = 0;
    }
    let bare = std::env::temp_dir().join(format!("frink_t5_bare_{}.gguf", std::process::id()));
    std::fs::write(&bare, file).unwrap();
    let got = run(bare.to_str().unwrap(), "", &["-n", "4"]);
    std::fs::remove_file(&bare).unwrap();
    let err = got.unwrap_err();
    assert!(err.contains("at least one token"), "{err}");
}
