//! RWKV's tokenizer against `llama_tokenize` over a list of texts, without and
//! with `parse_special`. The vocabulary is `rwkv7_tiny.gguf`'s: all 256 bytes,
//! parts of characters, words that start alike, one spelled twice.

use frink_models::tokenizer::SpecialTokens::{AsText, Parse};
use frink_models::GgufTokenizer;

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");

/// Sabotage: take the shortest token in `ByteTable::longest`, or the first of
/// two that spell the same.
#[test]
fn every_text_is_cut_as_llama_cpp_cuts_it() {
    let file = frink_gguf::ShardedGguf::open(format!("{DIR}/rwkv7_tiny.gguf")).unwrap();
    let tokenizer = GgufTokenizer::from_gguf(&file).unwrap();
    assert_eq!(tokenizer.kind(), "gguf-rwkv");
    let read = |name: &str| std::fs::read_to_string(format!("{DIR}/tokenizer/{name}")).unwrap();
    let texts: Vec<String> = serde_json::from_str(&read("rwkv_cases.json")).unwrap();
    let golden = read("rwkv.txt");
    let lines: Vec<&str> = golden.lines().filter(|l| !l.starts_with('#')).collect();
    assert_eq!(lines.len(), texts.len());
    for (text, line) in texts.iter().zip(lines) {
        let (plain, parsed) = line.split_once('|').unwrap();
        for (mode, want) in [(AsText, plain), (Parse, parsed)] {
            let want: Vec<usize> = want
                .split_whitespace()
                .map(|id| id.parse().unwrap())
                .collect();
            let got = tokenizer.encode(text, mode);
            assert_eq!(got, want, "{text:?} {mode:?}");
            // A token is the bytes it was cut at, so the text comes back.
            assert_eq!(tokenizer.decode(&got), *text, "{mode:?}");
        }
    }
}
