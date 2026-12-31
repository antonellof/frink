//! `--spec-type ngram-*` on the private loop. What each kind drafts is held
//! to llama.cpp in `frink_models::ngram_draft`; here, that the loop asks,
//! verifies and reports back.

use super::*;
use crate::server_draft::{configure, Asked, Deployment, ServerDraft};
use crate::serving::batch::tests::one_kernel_config;
use frink_models::decoder::KvWindowPolicy;

/// What `--spec-type types` and the sizes give for `decoder`.
fn drafters(decoder: &Decoder, types: &str, sizes: &str) -> ServerDraft {
    let asked = Asked {
        types: Some(types.into()),
        sizes: (!sizes.is_empty()).then(|| sizes.into()),
        ..Asked::default()
    };
    configure(
        asked,
        None,
        crate::server_draft::DraftTarget::Decoder(decoder),
        Deployment::default(),
    )
    .expect("configures")
    .expect("asked for")
}

fn run(
    decoder: &Decoder,
    prompt: &str,
    params: &GenerationParams,
    draft: &ServerDraft,
) -> (String, Usage) {
    let mut text = String::new();
    let (.., usage) = generate(
        decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        prompt,
        params,
        None,
        None,
        None,
        None,
        Some(draft),
        |_, s| text.push_str(s),
    )
    .expect("generates");
    (text, usage)
}

const SIZES: [(&str, &str); 5] = [
    ("ngram-simple", "simple-size-n=2,simple-size-m=6"),
    ("ngram-map-k", "map-k-size-n=2,map-k-size-m=6"),
    ("ngram-map-k4v", "map-k4v-size-n=2,map-k4v-size-m=6"),
    ("ngram-mod", "mod-n-match=2,mod-n-min=1,mod-n-max=6"),
    ("ngram-cache", ""),
];

/// Every kind saves forwards on an answer that repeats itself, and `none`
/// drafts nothing; the answer is the same with each.
///
/// Sabotage: in `ServerEngine::draft`, leave the n-gram drafter out; red.
#[test]
fn an_ngram_drafter_changes_the_forward_count_and_not_the_answer() {
    // About a KV cache in host memory; Metal attention keeps it on the device.
    let _host = frink_core::weight_matrix::HostScope::new();
    let decoder = Decoder::new_random_small(one_kernel_config(), 2, 256);
    let params = greedy_params(80);
    let prompt = "abcabcabcabcabcabc";
    let (plain, usage) = run(&decoder, prompt, &params, &drafters(&decoder, "none", ""));
    assert_eq!(usage.draft_tokens, None);
    for (kind, sizes) in SIZES {
        let (text, usage) = run(&decoder, prompt, &params, &drafters(&decoder, kind, sizes));
        assert_eq!(text, plain, "{kind}");
        assert!(usage.accepted_draft_tokens > Some(0), "{kind}: {usage:?}");
    }
}

/// `ngram-map-k` drafts no more after a key than it last kept, so an answer
/// it cannot foresee soon stops it.
///
/// Sabotage: in `ServerEngine::observe`, leave `accepted` out; red.
#[test]
fn the_private_loop_tells_the_drafter_what_was_kept() {
    // About a KV cache in host memory; Metal attention keeps it on the device.
    let _host = frink_core::weight_matrix::HostScope::new();
    let decoder = Decoder::new_random_small(one_kernel_config(), 2, 4);
    let mut params = greedy_params(120);
    params.sampling.temperature = 5.0;
    let draft = drafters(&decoder, "ngram-map-k", "map-k-size-n=1,map-k-size-m=4");
    let prompt = "\u{0}\u{1}\u{2}\u{3}\u{0}\u{1}\u{2}\u{3}";
    let (_, usage) = run(&decoder, prompt, &params, &draft);
    let drafted = usage.draft_tokens.expect("drafted");
    assert!(drafted <= 4 * 4 * 2, "{usage:?}");
}

/// A sliding window keeps a few rows to undo. A longer draft is cut to
/// them; it used to be dropped, so such a target never drafted.
///
/// Sabotage: in `ServerEngine::draft`, leave out the bound; red.
#[test]
fn a_draft_is_cut_to_what_the_window_can_undo() {
    // About a KV cache in host memory; Metal attention keeps it on the device.
    let _host = frink_core::weight_matrix::HostScope::new();
    let mut cfg = one_kernel_config();
    cfg.sliding_window = Some(16);
    let mut decoder = Decoder::new_random_small(cfg, 2, 256);
    let params = greedy_params(80);
    let prompt = "abcabcabcabcabcabc";
    decoder.kv_window = KvWindowPolicy::off();
    let (plain, _) = run(&decoder, prompt, &params, &drafters(&decoder, "none", ""));
    decoder.kv_window = KvWindowPolicy::on();
    let undoable = decoder
        .kv_window
        .window_for(Some(16))
        .unwrap()
        .max_rollback();
    // 24 tokens or none, so that no draft is short by itself.
    let sizes = "mod-n-match=2,mod-n-min=24,mod-n-max=24";
    let draft = drafters(&decoder, "ngram-mod", sizes);
    assert!(draft.max() > undoable);
    let (text, usage) = run(&decoder, prompt, &params, &draft);
    assert_eq!(text, plain);
    // The answer's end cuts the last draft in any case: that is not enough.
    assert!(usage.accepted_draft_tokens > Some(undoable), "{usage:?}");
}
