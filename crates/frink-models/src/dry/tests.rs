/// The request defaults are llama.cpp's at the pin
/// (`common/common.h:248-251`), the scan window included: 64, not
/// the whole context.
#[test]
fn the_dry_defaults_are_llama_cpp_s_at_the_pin() {
    let d = DryRequest::default();
    assert_eq!(
        (d.multiplier, d.base, d.allowed_length, d.penalty_last_n),
        (0.0, 1.75, 2, 64)
    );
    assert_eq!(d.sequence_breakers, ["\n", ":", "\"", "*"]);
}

use super::*;

/// Every expected value below was produced by calling the real
/// `llama_sampler_init_dry_testing` in `libllama` (llama.cpp b7650,
/// `.scratch/llama.cpp`) from a small C++ harness and reading the
/// logits back, not by reasoning about the algorithm. The harness
/// applied the sampler to logits `ln(p)` for the probabilities
/// llama.cpp's own `tests/test-sampling.cpp:357-361` uses, so these
/// cases are upstream's cases with the arithmetic checked against
/// upstream's code as it actually runs.
fn dry(
    multiplier: f32,
    base: f32,
    allowed: i32,
    last_n: i32,
    breakers: &[Vec<usize>],
) -> DryParams {
    DryParams::new(
        multiplier,
        base,
        allowed,
        last_n,
        1024,
        DryBreakers::from_token_sequences(breakers),
    )
}

fn penalties_of(params: &DryParams, history: &[usize]) -> Vec<(usize, f32)> {
    let mut out: Vec<(usize, f32)> = params
        .penalties(PenaltyWindow::new(&[], history))
        .into_iter()
        .collect();
    out.sort_unstable_by_key(|&(token, _)| token);
    out
}

/// The window `a b c a b` repeats its own two-token suffix `a b` at
/// its head, so emitting `c` would extend that repetition to three.
/// At `allowed_length = 2` the exponent is `2 - 2 = 0`, so the
/// penalty is the bare multiplier.
///
/// libllama: logit `ln(0.25) = -1.3862944` became `-2.3862944` for
/// token 2 and nothing else moved.
#[test]
fn a_repeated_suffix_penalises_only_the_token_that_would_extend_it() {
    let params = dry(1.0, 1.1, 2, 5, &[]);
    assert_eq!(penalties_of(&params, &[0, 1, 2, 0, 1]), vec![(2, 1.0)]);

    // The multiplier scales it linearly: libllama gave -3.6094379
    // from ln(0.2) = -1.6094379, i.e. exactly 2.0.
    let doubled = dry(2.0, 1.1, 2, 5, &[]);
    assert_eq!(penalties_of(&doubled, &[0, 1, 2, 0, 1]), vec![(2, 2.0)]);
}

/// A window no longer than `allowed_length` cannot contain a
/// repetition worth penalising, and upstream returns before it looks
/// (`src/llama-sampler.cpp:3161`).
///
/// libllama left all four logits at `ln(0.25)`.
#[test]
fn a_window_within_the_allowed_length_is_never_penalised() {
    let params = dry(1.0, 1.1, 2, 4, &[]);
    assert!(penalties_of(&params, &[0, 1]).is_empty());
}

/// `allowed_length` really is a free allowance: the window
/// `0 1 2 3 4 0 1` repeats a two-token suffix, and at
/// `allowed_length = 4` that is below the threshold, so nothing is
/// penalised at all.
///
/// libllama left all five logits at `ln(0.2)`.
#[test]
fn a_repetition_shorter_than_the_allowed_length_is_free() {
    let params = dry(1.0, 1.1, 4, 7, &[]);
    assert!(penalties_of(&params, &[0, 1, 2, 3, 4, 0, 1]).is_empty());
}

/// The exponent is the repetition length MINUS the allowance, and it
/// grows the penalty geometrically -- which is the whole reason DRY
/// exists where a flat repetition penalty does not.
///
/// Window `0 1 2 3 0 1 2 3 0 1 2` (11 tokens): its seven-token
/// suffix `0 1 2 3 0 1 2` also occurs at the head, so emitting `3`
/// would extend a repetition of length 7. At `allowed_length = 2`
/// and llama.cpp's default `base = 1.75` that is
/// `0.8 * 1.75^5 = 13.130469`.
///
/// libllama: logit `0.0` became `-13.1304693` for token 3, and no
/// other logit moved.
#[test]
fn the_penalty_is_multiplier_times_base_to_the_length_over_the_allowance() {
    let params = dry(0.8, 1.75, 2, -1, &[]);
    let got = penalties_of(&params, &[0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2]);
    assert_eq!(got.len(), 1, "only token 3 extends the repetition: {got:?}");
    assert_eq!(got[0].0, 3);
    assert!(
        (got[0].1 - 13.130_469).abs() < 1e-4,
        "0.8 * 1.75^5 = 13.130469, got {}",
        got[0].1
    );
}

/// A sequence breaker stops the scan, and a breaker that is a whole
/// token by itself is additionally exempt from being penalised.
///
/// Window `0 1 3 4 0 1` with `3` as a single-token breaker: the
/// suffix `0 1` does repeat, and the token that would extend it is
/// `3` -- which is the breaker, so upstream skips it
/// (`src/llama-sampler.cpp:3325-3334`) and NOTHING is penalised.
///
/// libllama left all five logits at `ln(0.2)`. Without the breaker
/// the same window penalises token 3, which is what the second half
/// asserts: a test that only checked the breaker case would pass for
/// an implementation that penalised nothing ever.
#[test]
fn a_single_token_sequence_breaker_is_never_itself_penalised() {
    let with_breaker = dry(1.0, 1.1, 2, 6, &[vec![3]]);
    assert!(penalties_of(&with_breaker, &[0, 1, 3, 4, 0, 1]).is_empty());

    let without = dry(1.0, 1.1, 2, 6, &[]);
    assert_eq!(penalties_of(&without, &[0, 1, 3, 4, 0, 1]), vec![(3, 1.0)]);
}

/// Each of the three switches upstream reads turns DRY off on its
/// own (`src/llama-sampler.cpp:3154`), and
/// [`DryParams::is_enabled`] is the one place that decides.
#[test]
fn a_zero_multiplier_a_base_below_one_or_a_zero_window_all_disable_it() {
    let history = [0usize, 1, 2, 0, 1];
    for params in [
        DryParams::off(),
        dry(0.0, 1.75, 2, -1, &[]),
        dry(1.0, 0.5, 2, -1, &[]),
        dry(1.0, 1.75, 2, 0, &[]),
    ] {
        assert!(!params.is_enabled(), "{params:?} must be disabled");
        assert!(
            params
                .penalties(PenaltyWindow::new(&[], &history))
                .is_empty(),
            "{params:?} penalised something while disabled"
        );
    }
    assert!(dry(1.0, 1.75, 2, -1, &[]).is_enabled());
}

/// `dry_penalty_last_n` bounds how far back the scan looks, so a
/// repetition that has fallen out of the window stops being
/// penalised. `-1` means the whole context.
#[test]
fn the_scan_only_sees_the_last_n_tokens() {
    let history = [0usize, 1, 2, 0, 1];
    // The whole window: the `0 1` prefix is visible, so token 2 is
    // penalised (the case pinned against libllama above).
    assert_eq!(
        penalties_of(&dry(1.0, 1.1, 2, 5, &[]), &history),
        vec![(2, 1.0)]
    );
    // Only the last three tokens `2 0 1`: no repetition left.
    assert!(penalties_of(&dry(1.0, 1.1, 2, 3, &[]), &history).is_empty());
    // `-1` resolves to the context size, which is wide enough here.
    assert_eq!(
        penalties_of(&dry(1.0, 1.1, 2, -1, &[]), &history),
        vec![(2, 1.0)]
    );
}

/// The window is the tail of PROMPT ++ GENERATED, like every other
/// penalty in this engine: llama.cpp feeds prompt tokens to the DRY
/// sampler through `common_sampler_accept` exactly as it feeds
/// generated ones (see [`crate::penalty_window`]).
///
/// The same five tokens split differently across the seam must give
/// the same answer, or the seam is being treated as a boundary DRY
/// does not have.
#[test]
fn the_scan_reads_across_the_prompt_and_generation_seam() {
    let params = dry(1.0, 1.1, 2, 5, &[]);
    let whole = params.penalties(PenaltyWindow::new(&[], &[0, 1, 2, 0, 1]));
    let split = params.penalties(PenaltyWindow::new(&[0, 1, 2], &[0, 1]));
    let all_prompt = params.penalties(PenaltyWindow::new(&[0, 1, 2, 0, 1], &[]));
    assert_eq!(whole, split);
    assert_eq!(whole, all_prompt);
    assert_eq!(whole.len(), 1);
}

/// The exponent is clamped so `base ^ exponent` cannot overflow to
/// infinity, which would make the penalty NaN once subtracted from
/// a `-inf` logit (`src/llama-sampler.cpp:3310-3318`).
///
/// A 400-token repetition at base 1.75 would ask for `1.75 ^ 398`,
/// which is `inf` in an f32.
#[test]
fn a_very_long_repetition_clamps_the_exponent_rather_than_overflowing() {
    let params = dry(1.0, 1.75, 2, -1, &[]);
    let mut history: Vec<usize> = vec![0usize; 400];
    history.push(1);
    history.extend(std::iter::repeat_n(0usize, 400));
    let penalties = params.penalties(PenaltyWindow::new(&[], &history));
    for (token, penalty) in penalties {
        assert!(
            penalty.is_finite(),
            "token {token} got a non-finite penalty {penalty}"
        );
    }
}

/// A vocabulary whose tokens are whole words, so a breaker string
/// can be contained in one token, span the end of one, or be absent.
struct WordVocab {
    words: Vec<&'static str>,
}

impl DryVocab for WordVocab {
    fn n_tokens(&self) -> usize {
        self.words.len()
    }
    fn detokenize(&self, token: usize) -> String {
        self.words[token].to_string()
    }
    fn tokenize(&self, text: &str) -> Vec<usize> {
        // Longest-match-first over the same word list, which is
        // enough to tokenise the short tails a breaker leaves.
        let mut out = Vec::new();
        let mut rest = text;
        'outer: while !rest.is_empty() {
            let mut candidates: Vec<usize> = (0..self.words.len()).collect();
            candidates.sort_by_key(|&i| std::cmp::Reverse(self.words[i].len()));
            for i in candidates {
                let w = self.words[i];
                if !w.is_empty() && rest.starts_with(w) {
                    out.push(i);
                    rest = &rest[w.len()..];
                    continue 'outer;
                }
            }
            break;
        }
        out
    }
}

/// A breaker that is a whole token gets an EMPTY tail, and one that
/// only ever appears at the end of a longer token gets the tokens
/// that must follow it.
///
/// This is the half of `get_overlapping_token_sequences` a naive
/// "is this token equal to the breaker" implementation misses
/// entirely: with a vocabulary where `":"` is only ever the tail of
/// `"foo:"`, such an implementation finds no breakers at all and DRY
/// silently scans across every boundary it was told to stop at.
#[test]
fn a_breaker_is_found_inside_a_token_and_across_a_token_boundary() {
    let vocab = WordVocab {
        words: vec!["foo", "bar", ":", "ab", "c", "abc", "xab"],
    };
    // ":" is token 2 outright.
    let colon = DryBreakers::from_vocab(&vocab, &[":".to_string()]);
    assert_eq!(colon.tails(2), Some([Vec::new()].as_slice()));
    assert_eq!(colon.tails(0), None, "`foo` does not contain a colon");
    assert!(colon.is_single_token_breaker(2));

    // "abc" is token 5 outright, is CONTAINED by nothing else, and
    // OVERLAPS the end of "ab" (token 3, tail "c" = token 4) and of
    // "xab" (token 6, same tail).
    let abc = DryBreakers::from_vocab(&vocab, &["abc".to_string()]);
    assert_eq!(abc.tails(5), Some([Vec::new()].as_slice()));
    assert_eq!(abc.tails(3), Some([vec![4usize]].as_slice()));
    assert_eq!(abc.tails(6), Some([vec![4usize]].as_slice()));
    assert!(!abc.is_single_token_breaker(3), "`ab` needs `c` to follow");
    assert!(abc.is_single_token_breaker(5));
    assert_eq!(abc.tails(0), None);
}

/// A multi-token breaker only fires when its tail actually FOLLOWS,
/// which is the reason the tail is stored at all.
///
/// Two windows differing in one token, and the token differs only in
/// whether it completes the breaker:
///
/// * `foo bar : ab c foo bar : ab c` -- `ab`(3) is immediately
///   followed by `c`(4), so the breaker matches one token from the
///   end and `rep_limit` collapses to 0, below `allowed_length`;
/// * `foo bar : ab xab foo bar : ab xab` -- `ab` is followed by
///   `xab`(6) instead, which is not its tail, so no breaker matches,
///   the five-token suffix is found repeating, and `foo` is
///   penalised for extending it.
///
/// The third case is the control: the FIRST window with no breakers
/// configured at all penalises too, so the emptiness above is the
/// breaker's doing and not the window's.
#[test]
fn a_breaker_with_a_tail_only_stops_the_scan_when_the_tail_follows() {
    let vocab = WordVocab {
        words: vec!["foo", "bar", ":", "ab", "c", "abc", "xab"],
    };
    let breakers = DryBreakers::from_vocab(&vocab, &["abc".to_string()]);
    assert_eq!(breakers.tails(3), Some([vec![4usize]].as_slice()));
    let params = DryParams::new(1.0, 1.1, 2, -1, 1024, breakers);

    let broken = [0usize, 1, 2, 3, 4, 0, 1, 2, 3, 4];
    let unbroken = [0usize, 1, 2, 3, 6, 0, 1, 2, 3, 6];
    assert!(
        params
            .penalties(PenaltyWindow::new(&[], &broken))
            .is_empty(),
        "`ab` followed by `c` is the breaker, one token from the end"
    );
    assert!(
        !params
            .penalties(PenaltyWindow::new(&[], &unbroken))
            .is_empty(),
        "`ab` followed by `xab` is not the breaker, so the scan runs"
    );

    let no_breakers = DryParams::new(1.0, 1.1, 2, -1, 1024, DryBreakers::none());
    assert!(
        !no_breakers
            .penalties(PenaltyWindow::new(&[], &broken))
            .is_empty(),
        "the same window without breakers repeats, so the first \
             assertion is about the breaker and not about the window"
    );
}

/// An empty breaker string is skipped rather than turning every
/// token into a breaker: `word.find("")` is 0 for every string, so a
/// missing guard here would exempt the entire vocabulary from DRY
/// while leaving it switched on.
#[test]
fn an_empty_breaker_string_is_skipped() {
    let vocab = WordVocab {
        words: vec!["foo", "bar"],
    };
    let breakers = DryBreakers::from_vocab(&vocab, &[String::new()]);
    assert!(breakers.is_empty());
    assert_eq!(breakers.raw(), &[String::new()]);
}

/// llama.cpp's defaults, spelled once and read by both front ends.
#[test]
fn the_default_breakers_are_llama_cpps_four() {
    assert_eq!(DEFAULT_SEQUENCE_BREAKERS, ["\n", ":", "\"", "*"]);
}
