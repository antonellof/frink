//! A conversation's later turns on Metal answer as a cold cache does.
//!
//! A reply is decoded on the device and the host does not count its rows
//! (`frink_models::decoder::metal_kv`), so a turn that goes on from a kept
//! prefix reads rows somebody had to bring back first (#1163).
//!
//! `cargo test -p frink-server --features metal --lib metal_turns -- --ignored`

use super::*;

/// A decoder the fused Metal stacks serve, over 128 ids: a byte below 128
/// is one token, so a reply's text is the same tokens in the next prompt.
fn metal_decoder() -> Decoder {
    for k in ["FRINK_METAL", "FRINK_METAL_ATTN"] {
        std::env::set_var(k, "1");
    }
    assert!(
        frink_core::metal_dense_enabled(),
        "Metal is off in this process; this run would test the CPU"
    );
    let mut cfg = test_dense_fixture();
    cfg.hidden_dim = 256;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 64;
    cfg.moe.hidden_dim = 256;
    cfg.moe.expert_ffn_dim = 512;
    Decoder::new_random_small(cfg, 2, 128)
}

fn ascii(n: u32, stride: u32) -> String {
    let byte = |i: u32| char::from_u32(33 + (i * stride) % 90).expect("ASCII");
    (0..n).map(byte).collect()
}

/// First turn, a short second one (few-row kernels), a long one (a
/// batch), and the first turn's prompt again.
fn turns(answer: &mut dyn FnMut(&str) -> (String, usize)) -> Vec<(String, usize)> {
    let first = ascii(40, 7);
    let long = ascii(90, 5);
    let mut all = vec![answer(&first)];
    let after = |end: &str, all: &[(String, usize)]| format!("{first}{}{end}", all[0].0);
    let (short, long) = (after("ab", &all), after(&long, &all));
    for prompt in [&short, &long, &first] {
        let turn = answer(prompt);
        all.push(turn);
    }
    all
}

/// Sabotage: drop `retire_metal_attn_kv` from `request_tail`.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn a_kept_prefix_answers_as_a_cold_cache() {
    let decoder = metal_decoder();
    let mut run =
        |prompt: &str, paged: Option<&PagedKvConfig>, kept: Option<&Mutex<PrefixCache>>| {
            let mut out = String::new();
            let (_, _, _, usage) = generate(
                &decoder,
                &ServerTokenizer::Byte,
                &StopTokens::default(),
                None,
                prompt,
                &greedy_params(24),
                None,
                paged,
                kept,
                None,
                None,
                |_, s| out.push_str(s),
            )
            .expect("generates");
            assert_eq!(out.len(), 24, "a reply is not one byte a token");
            (out, usage.cached_tokens.unwrap_or(0))
        };
    let cold = turns(&mut |p| run(p, None, None));

    let kept = Mutex::new(PrefixCache::new(8));
    let reused = turns(&mut |p| run(p, None, Some(&kept)));
    assert_eq!(texts(&reused), texts(&cold), "prefix cache");
    assert_replies_were_reused(&reused);

    let paged = paged_config_with_radix(&decoder, 8, 256, true);
    let shared = turns(&mut |p| run(p, Some(&paged), None));
    assert_eq!(texts(&shared), texts(&cold), "paged KV");
    assert_replies_were_reused(&shared);
}

fn texts(turns: &[(String, usize)]) -> Vec<&str> {
    turns.iter().map(|t| t.0.as_str()).collect()
}

/// The second turns kept rows of the first reply, past its prompt's 40.
fn assert_replies_were_reused(turns: &[(String, usize)]) {
    let counts: Vec<usize> = turns.iter().map(|t| t.1).collect();
    assert!(
        counts[0] == 0 && counts[1..3].iter().all(|&n| n > 40),
        "no reply was reused: {counts:?}"
    );
}
