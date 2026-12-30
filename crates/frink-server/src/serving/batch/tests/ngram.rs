//! `--spec-type ngram-*` in the continuous batch.

use super::speculate::{paged_store, partial_draft_of, sampled_params};
use super::*;
use crate::server_draft::{configure, Asked, Deployment, ServerDraft};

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

fn answer(
    decoder: &Arc<Decoder>,
    prompt: &[usize],
    params: &GenerationParams,
    draft: ServerDraft,
    paged: bool,
) -> (Vec<usize>, Usage) {
    let config = BatcherConfig::default();
    let shape = frink_models::KvShape::host(&decoder.config);
    let batcher = ContinuousBatcher::spawn_with_ceiling(
        Arc::clone(decoder),
        identity_decode(),
        config,
        Arc::new(ContextCeiling::new(config.max_context, shape)),
        paged.then(|| paged_store(decoder)),
        Some(draft),
    );
    let (_, ids, _, usage) = batcher
        .generate(prompt.to_vec(), params.clone(), StopTokens::default())
        .expect("generates");
    (ids, usage)
}

/// The n-gram drafters alone, and in front of a draft model, which then
/// drafts in the rounds they leave: the answer is the one `none` gives.
///
/// Sabotage: in `RowDrafter::propose`, leave the n-gram drafter out, or
/// return before `other`; red each.
#[test]
fn a_row_drafts_by_ngram_first_and_by_model_after() {
    let cfg = one_kernel_config();
    let vocab = cfg.vocab_size;
    let decoder = Arc::new(Decoder::new_random_small(cfg.clone(), 2, vocab));
    let all = "ngram-simple,ngram-map-k,ngram-map-k4v,ngram-mod,ngram-cache";
    let sizes = "simple-size-n=3,simple-size-m=6,map-k-size-n=2,map-k-size-m=5,\
                 map-k4v-size-n=2,map-k4v-size-m=4,mod-n-match=2,mod-n-min=1,mod-n-max=7";
    let ngram = drafters(&decoder, all, sizes);
    let both = ServerDraft {
        model: partial_draft_of(cfg).model,
        ..ngram.clone()
    };
    let prompt = [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3];
    for params in [greedy_params(64, 7), sampled_params(48, 11)] {
        for paged in [false, true] {
            let none = drafters(&decoder, "none", "");
            let (plain, usage) = answer(&decoder, &prompt, &params, none, paged);
            assert_eq!(usage.draft_tokens, None);
            let (ids, alone) = answer(&decoder, &prompt, &params, ngram.clone(), paged);
            assert_eq!(ids, plain);
            assert!(alone.draft_tokens > Some(0), "{alone:?}");
            let (ids, with_model) = answer(&decoder, &prompt, &params, both.clone(), paged);
            assert_eq!(ids, plain);
            assert!(
                with_model.draft_tokens > alone.draft_tokens,
                "{with_model:?} after {alone:?}"
            );
            if params.sampling.temperature == 0.0 {
                assert!(alone.accepted_draft_tokens > Some(0), "{alone:?}");
            }
        }
    }
}

/// `ngram-map-k` drafts no more after a key than it last kept.
///
/// Sabotage: in `settle`, leave `accepted` out; red.
#[test]
fn the_batch_tells_the_drafter_what_was_kept() {
    let decoder = Arc::new(Decoder::new_random_small(one_kernel_config(), 2, 4));
    let mut params = sampled_params(120, 3);
    params.sampling.temperature = 5.0;
    let draft = drafters(&decoder, "ngram-map-k", "map-k-size-n=1,map-k-size-m=4");
    let prompt = [0, 1, 2, 3, 0, 1, 2, 3];
    let (_, usage) = answer(&decoder, &prompt, &params, draft, false);
    let drafted = usage.draft_tokens.expect("drafted");
    assert!(drafted <= 4 * 4 * 2, "{usage:?}");
}
