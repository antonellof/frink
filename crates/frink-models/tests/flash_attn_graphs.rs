//! `-fa` on the CPU host body (`frink_core::attention::FlashAttn`): that
//! `off` reaches every body, and that a decode step is a batch of one
//! to the bit on the graph a run selects (#908).

mod common;

use common::{argmax, graph_caches, load_graph_fixture, GRAPH_PROMPT};
use frink_core::attention::FlashAttn;
use frink_core::cache::PagedKvCache;
use frink_core::kv_store::KvDtype;
use frink_models::Decoder;

/// Plain, with softcaps, ALiBi, sliding windows and attention sinks.
const FIXTURES: [&str; 6] = [
    "llama_q4k",
    "muse_glimmer",
    "baichuan13b",
    "cohere2",
    "smallthinker_swa2",
    "gptoss",
];
const STEPS: usize = 8;

fn fixture(name: &str, kv: KvDtype, flash_attn: FlashAttn) -> Decoder {
    common::pin_backend(common::Backend::Cpu);
    let mut d = load_graph_fixture(name);
    d.config.kv_types = kv.into();
    d.config.flash_attn = flash_attn;
    d
}

/// The prompt, then [`STEPS`] greedy tokens through `step`.
fn greedy(
    d: &Decoder,
    mut step: impl FnMut(usize, usize, &mut Vec<frink_core::cache::KvCache>) -> Vec<f32>,
) -> Vec<Vec<f32>> {
    let mut kv = graph_caches(d);
    let mut rows = vec![d.forward_batch_last(&GRAPH_PROMPT, 0, &mut kv)];
    for i in 0..STEPS {
        let next = argmax(&rows[i]);
        rows.push(step(next, GRAPH_PROMPT.len() + i, &mut kv));
    }
    rows
}

fn bits(rows: &[Vec<f32>]) -> Vec<Vec<u32>> {
    let row = |r: &Vec<f32>| r.iter().map(|x| x.to_bits()).collect();
    rows.iter().map(row).collect()
}

/// `forward_token` and `forward_batch_last` over one token are the same
/// graph in llama.cpp, a ubatch of one.
#[test]
fn a_decode_step_is_a_batch_of_one_to_the_bit() {
    for (kv, fa) in [
        (KvDtype::F32, FlashAttn::Off),
        (KvDtype::F32, FlashAttn::Auto),
        (KvDtype::F16, FlashAttn::Auto),
    ] {
        for name in FIXTURES {
            let d = fixture(name, kv, fa);
            let step = greedy(&d, |tok, pos, kv| d.forward_token(tok, pos, kv));
            let batch = greedy(&d, |tok, pos, kv| d.forward_batch_last(&[tok], pos, kv));
            assert!(
                bits(&step) == bits(&batch),
                "{name}, {} cache, flash attention {}: a step is not its batch of one",
                kv.name(),
                fa.name()
            );
        }
    }
}

/// The last logits of the prompt on each host body.
fn every_body(d: &Decoder) -> [(&'static str, Vec<f32>); 4] {
    let prefill = d.forward_batch_last(&GRAPH_PROMPT, 0, &mut graph_caches(d));
    let mut kv = graph_caches(d);
    let mut many = vec![graph_caches(d)];
    let store = std::sync::Arc::new(d.config.new_paged_kv(4, 8));
    let mut pages: Vec<PagedKvCache> = (0..d.config.n_layers)
        .map(|_| PagedKvCache::new())
        .collect();
    let (mut row, mut multi, mut paged) = (Vec::new(), Vec::new(), Vec::new());
    for (pos, &tok) in GRAPH_PROMPT.iter().enumerate() {
        row = d.forward_token(tok, pos, &mut kv);
        multi = d.forward_multi_seq(&[tok], &[pos], &mut many).remove(0);
        paged = d
            .forward_token_paged(tok, pos, &mut pages, &store)
            .expect("8 blocks of 4 hold the prompt");
    }
    [
        ("forward_batch_last", prefill),
        ("forward_token", row),
        ("forward_multi_seq", multi),
        ("forward_token_paged", paged),
    ]
}

/// A body that dropped the setting would answer as `auto` does.
#[test]
fn off_reaches_every_body() {
    for name in FIXTURES {
        let off = every_body(&fixture(name, KvDtype::F32, FlashAttn::Off));
        let auto = every_body(&fixture(name, KvDtype::F32, FlashAttn::Auto));
        for ((body, off_row), (_, auto_row)) in off.iter().zip(&auto) {
            assert!(off_row != auto_row, "{name}: {body} ignores -fa off");
        }
        for (body, row) in &off[2..] {
            assert!(*row == off[1].1, "{name}: {body} is not forward_token");
        }
    }
}

/// llama.cpp casts f32 K and V to f16 before flash attention, so `-ctk
/// f32 -ctv f32` answers as the f16 cache does, to the bit: on every body
/// for a short prompt, and from 64 tokens on, where ggml's flash
/// attention is its tiled kernel.
#[test]
fn flash_attention_over_f32_is_flash_attention_over_f16() {
    for name in FIXTURES {
        let wide = fixture(name, KvDtype::F32, FlashAttn::Auto);
        let half = fixture(name, KvDtype::F16, FlashAttn::Auto);
        for ((body, w), (_, h)) in every_body(&wide).iter().zip(&every_body(&half)) {
            assert!(w == h, "{name}: {body}");
        }
        let ids = wide.config.vocab_size;
        let long: Vec<usize> = (0..70).map(|i| (i * 7919 + 13) % ids).collect();
        let run = |d: &Decoder| d.forward_batch_last(&long, 0, &mut graph_caches(d));
        assert!(run(&wide) == run(&half), "{name}: 70 tokens");
    }
}

/// llama.cpp turns flash attention off for Grok whatever `-fa` says.
#[test]
fn grok_runs_without_flash_attention_under_every_setting() {
    let off = every_body(&fixture("grok", KvDtype::F32, FlashAttn::Off));
    for fa in [FlashAttn::Auto, FlashAttn::On] {
        assert!(every_body(&fixture("grok", KvDtype::F32, fa)) == off);
    }
}
