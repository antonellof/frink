//! `frink run` on an encoder-decoder, from text: the encoder reads the text
//! with the BOS and EOS that the file asks for, and the decoder starts from
//! its own token (`tools/completion/completion.cpp:527-541`).

use std::process::Command;

fn answer(model: &str, n: &str) -> String {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_frink"));
    for switch in frink_models::offload::SWITCHES {
        cmd.env_remove(switch);
    }
    let model = format!(
        "{}/../frink-models/tests/fixtures/{model}_tiny.gguf",
        env!("CARGO_MANIFEST_DIR")
    );
    cmd.env("FRINK_QUIET", "1")
        .args(["--allow-multiple-instances", "-dev", "none", "--no-cnv"])
        .args(["-m", &model, "-p", "ab c d ab  e", "--temp", "0", "-n", n]);
    let out = cmd.output().expect("running frink");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{model}: {stderr}");
    let text = String::from_utf8(out.stdout).unwrap();
    text.strip_suffix('\n').expect("a last line").to_string()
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
