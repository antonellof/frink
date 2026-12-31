//! The library API on a small fixture: the tokens are the engine's own,
//! and each ending is reported as what it was.

use std::ops::ControlFlow;

use frink_inference::core::cache::KvCache;
use frink_inference::gguf::ShardedGguf;
use frink_inference::models::sampling::argmax;
use frink_inference::models::{Decoder, ModelConfig};
use frink_inference::{Finish, GenerateOptions, LoadOptions, Message, Model, SamplingParams};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../frink-models/tests/fixtures/llama_q4k_tiny.gguf"
);
const PROMPT: &str = "hello world";

fn model() -> Model {
    Model::load(FIXTURE).expect("the fixture loads")
}

fn options(n: usize) -> GenerateOptions {
    GenerateOptions::default().max_tokens(n)
}

/// Greedy text, against the argmax of the decoder driven by hand.
#[test]
fn greedy_text_is_the_decoders_argmax() {
    let model = model();
    assert!(
        frink_inference::core::weight_matrix::cpu_int_dot_enabled(),
        "a library that runs other kernels than `frink run` gives other tokens"
    );
    let ids = model.tokenize(PROMPT);
    let config = ModelConfig::from_gguf(&ShardedGguf::open(FIXTURE).unwrap()).unwrap();
    let decoder = Decoder::from_gguf(FIXTURE, config).unwrap();
    let mut kv: Vec<KvCache> = decoder.config.new_kv_caches();
    let mut row = decoder.forward_batch_last(&ids, 0, &mut kv);
    let mut want = Vec::new();
    // This prompt's greedy answer reaches the end token within the budget.
    let end = frink_inference::models::tokenizer::StopTokens::from_gguf(
        &ShardedGguf::open(FIXTURE).unwrap(),
    );
    while !end.contains(argmax(&row)) {
        want.push(argmax(&row));
        row = decoder.forward_token(want[want.len() - 1], ids.len() + want.len() - 1, &mut kv);
    }
    assert!((3..30).contains(&want.len()), "{want:?}");
    let tokenizer =
        frink_inference::models::GgufTokenizer::from_gguf(&ShardedGguf::open(FIXTURE).unwrap())
            .unwrap();

    let answer = model.generate(PROMPT, &options(30)).unwrap();
    assert_eq!(answer.text, tokenizer.decode(&want));
    assert_eq!(answer.finish, Finish::Stop);
    assert_eq!(
        (answer.prompt_tokens, answer.generated_tokens),
        (ids.len(), want.len())
    );
}

#[test]
fn a_stream_is_the_answer_in_pieces_and_can_be_cut() {
    let model = model();
    let whole = model.generate(PROMPT, &options(12)).unwrap();
    let mut pieces = Vec::new();
    let streamed = model
        .stream(PROMPT, &options(12), |piece| {
            pieces.push(piece.to_string());
            ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!(streamed, whole, "a model keeps nothing between calls");
    assert_eq!(pieces.concat(), whole.text);
    assert!(pieces.len() > 2, "one piece would test nothing");

    let cut = model
        .stream(PROMPT, &options(12), |_| ControlFlow::Break(()))
        .unwrap();
    assert_eq!(cut.finish, Finish::Cancelled);
    assert_eq!(cut.text, pieces[0]);

    // A stop string is named and left out.
    let stop = &pieces[2];
    let stopped = model
        .generate(PROMPT, &options(12).stop(stop.clone()))
        .unwrap();
    let at = whole.text.find(stop.as_str()).unwrap();
    assert_eq!(stopped.text, whole.text[..at]);
    assert_eq!(stopped.finish, Finish::StopString(stop.clone()));
}

#[test]
fn a_seed_repeats_and_another_differs() {
    let model = model();
    let draw = |seed| {
        let sampling = SamplingParams {
            temperature: 2.0,
            ..SamplingParams::default()
        };
        let options = options(24).sampling(sampling).seed(seed);
        model.generate(PROMPT, &options).unwrap().text
    };
    assert_eq!(draw(7), draw(7));
    assert_ne!(draw(7), draw(8));
}

/// The context bounds the prompt and the answer together.
#[test]
fn the_context_ends_an_answer_and_refuses_a_prompt_that_fills_it() {
    let prompt = model().tokenize(PROMPT).len();
    let with = |n| Model::load_with(FIXTURE, &LoadOptions::default().context_size(n)).unwrap();
    let answer = with(prompt + 3).generate(PROMPT, &options(50)).unwrap();
    assert_eq!(answer.generated_tokens, 3);
    assert_eq!(answer.finish, Finish::Length);
    let refused = with(prompt).generate(PROMPT, &options(50)).unwrap_err();
    assert!(refused.to_string().contains("the context"), "{refused}");
}

#[test]
fn a_chat_is_the_conversations_prompt_continued() {
    // The builtin framing spells more tokens than the fixture's 64.
    let model = Model::load_with(FIXTURE, &LoadOptions::default().context_size(256)).unwrap();
    let turns = [
        Message::system("Be brief."),
        Message::user("Hi"),
        Message::assistant("Hello."),
        Message::user("Bye"),
    ];
    let prompt = model.chat_prompt(&turns).unwrap();
    let at = |text: &str| prompt.find(text).unwrap_or_else(|| panic!("{prompt}"));
    assert!(at("Be brief.") < at("Hi") && at("Hi") < at("Hello.") && at("Hello.") < at("Bye"));
    assert_eq!(
        model.chat(&turns, &options(6)).unwrap(),
        model.generate(&prompt, &options(6)).unwrap()
    );
}

#[test]
fn one_model_serves_several_threads() {
    let model = model();
    let want = model.generate(PROMPT, &options(8)).unwrap();
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| assert_eq!(model.generate(PROMPT, &options(8)).unwrap(), want));
        }
    });
}

#[test]
fn what_cannot_run_is_refused_in_a_sentence() {
    let missing = Model::load("/no/such/model.gguf").err().unwrap();
    assert!(!missing.to_string().is_empty());
    for (file, arch) in [("nomic_bert_tiny", "nomic-bert"), ("t5_tiny", "\"t5\"")] {
        let other = FIXTURE.replace("llama_q4k_tiny", file);
        let refused = Model::load(other).err().unwrap().to_string();
        assert!(refused.contains(arch), "{refused}");
    }
}

/// The crate README's example is compiled as a doctest; the repository's
/// is the same one.
#[test]
fn both_readmes_show_the_same_example() {
    let example = |readme: &str| {
        let path = format!("{}/{readme}", env!("CARGO_MANIFEST_DIR"));
        let text = std::fs::read_to_string(path).unwrap();
        let start = text.find("```rust").expect("an example");
        let len = text[start + 3..].find("```").unwrap();
        text[start..start + 3 + len].to_string()
    };
    assert_eq!(example("README.md"), example("../../README.md"));
}
