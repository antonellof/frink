//! `frink parity --tokens` names an id the model has no row for, as `frink`
//! does, and does not panic on it (#1231).
//!
//! Three files, for the three ways into an engine: the generic decoder, an
//! engine of its own, and one whose encoder reads the prompt. The dumper is
//! `/usr/bin/false`: the ids are refused before the reference runs.

use std::path::Path;
use std::process::Command;

/// Each file with the rows of its token table.
const VOCABS: [(&str, usize); 3] = [
    ("llama_q1_0_tiny.gguf", 44),
    ("gemma4_q8_tiny.gguf", 48),
    ("t5_q8_tiny.gguf", 52),
];

fn refusal(fixture: &str, tokens: &str) -> String {
    let model = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../frink-models/tests/fixtures")
        .join(fixture);
    let out = Command::new(env!("CARGO_BIN_EXE_frink"))
        .args(["parity", "--allow-multiple-instances", "--tokens", tokens])
        .args(["--dumper", "/usr/bin/false", "-m"])
        .arg(model)
        .env("FRINK_METAL", "0")
        .env("FRINK_CUDA", "0")
        .env("FRINK_VULKAN", "0")
        .output()
        .expect("running frink parity");
    assert!(!out.status.success());
    String::from_utf8_lossy(&out.stderr).into_owned()
}

#[test]
fn an_id_outside_the_vocabulary_is_named() {
    if !Path::new("/usr/bin/false").exists() {
        eprintln!("no /usr/bin/false on this host; skipping");
        return;
    }
    for (fixture, vocab) in VOCABS {
        let err = refusal(fixture, &format!("3,{vocab},1"));
        let named = format!("prompt token {vocab} outside vocab_size {vocab}");
        assert!(err.contains(&named), "{fixture}: {err}");
        assert!(!err.contains("panicked"), "{fixture}: {err}");
        // The last id it has goes on to the reference.
        let err = refusal(fixture, &format!("3,{},1", vocab - 1));
        assert!(!err.contains("outside vocab_size"), "{fixture}: {err}");
        assert!(err.contains("reference dumper"), "{fixture}: {err}");
    }
}
