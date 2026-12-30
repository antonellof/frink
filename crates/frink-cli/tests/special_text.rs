//! `frink run` prints special tokens as `llama-completion` does
//! (`tools/completion/completion.cpp:706`): not at all, and with
//! `--special` all of them, the one that ends the answer included.

use std::process::Command;

fn run(model: &str, extra: &[&str]) -> String {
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
        .args(["-m", &model, "-p", "a b a b", "--temp", "0", "-n", "3"])
        .args(extra);
    let out = cmd.output().expect("running frink");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{model} {extra:?}: {stderr}");
    let text = String::from_utf8(out.stdout).unwrap();
    text.strip_suffix('\n').expect("a last line").to_string()
}

/// `<s>` is a control token and `</s>` ends the answer. The generic
/// decoder, a dedicated engine, and the generic decoder with drafts.
///
/// Sabotage: `SpecialText::Written` for the default, and for `--special`,
/// in `InferArgs::special_text`; red both times.
#[test]
fn special_tokens_are_printed_only_when_asked() {
    let ngram: &[&str] = &["--spec-type", "ngram-simple"];
    for (model, how) in [
        ("llama_biases", &[][..]),
        ("deepseek2", &[]),
        ("llama_biases", ngram),
    ] {
        let printed = |extra: &[&str]| run(model, &[how, extra].concat());
        assert_eq!(printed(&["-l", "1+100"]), "", "{model} {how:?}");
        assert_eq!(printed(&["-l", "2+100"]), "", "{model} {how:?}");
        for flag in ["-sp", "--special"] {
            assert_eq!(printed(&["-l", "1+100", flag]), "<s><s><s>");
            assert_eq!(printed(&["-l", "2+100", flag]), "</s>");
        }
    }
}
