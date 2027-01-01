//! Hy4 Flash (`hy_v4_flash`) on the shared engine of latent attention
//! (`frink_models::mla_dsa`), against llama.cpp at the pin over files with
//! the keys and tensors its converter writes
//! (`scripts/make_hy_v4_flash_fixture.py`).
//!
//! | fixture | what it isolates |
//! |---|---|
//! | `hy_v4_flash` | layers that read a window of 7, with heads and a rope base of their own, beside layers whose indexer keeps 2 blocks of 3 and the token's own; pooled keys turned at a block's first position; a norm after each sublayer; clamped experts at a width of their own |
//! | `hy_v4_flash_plain` | one block of 4 kept, a window of 5, experts as wide as the model, unclamped, behind a softmax router, no dense layer, five streams |
//! | `hy_v4_flash_engram` | the first file with the n-gram memory on a layer of each kind: a token map that is no identity and sends two tokens nowhere, and rows of the table small enough for the epsilon of their norm to show |
//! | `hy_v4_flash_vl` | the first file's trunk with the sections of an image's rotation and an MTP block |
//!
//! `fixtures/decode_steps/hy_v4_flash*.txt` are 32 greedy steps of libllama:
//! over F32 K/V without flash attention, and the `_f16` ones over its
//! defaults, F16 K/V and flash attention (`tools/oracle/goldens.tsv`). The
//! Q8_0 files are `hy_v4_flash_int_dot.rs` and `hy_v4_flash_engram_int_dot.rs`, Metal `hy_v4_flash_metal.rs`.

mod common;
use std::sync::Arc;

use common::engine_golden::{
    aperiodic_prompt, aperiodic_prompt_of, assert_engine_matches_golden, greedy, read_golden,
    worst_rows, STEPS,
};
use common::{tolerance, GRAPH_PROMPT};
use frink_core::attention::FlashAttn;
use frink_core::kv_store::KvDtype;
use frink_models::engram::{Dead, Delta, Engram, Scaled};
use frink_models::mla_dsa::attn::LatentAttn;
use frink_models::mla_dsa::index::{BlockPool, Indexer, Projected};
use frink_models::mla_dsa::Ffn;
use frink_models::{Engine, MlaDsaEngine};
use frink_moe::GluAct;

/// With the limits over an f32 cache and an f16 one: at most twice what the
/// last bit of every F32 weight moves libllama's own logits, over 64 copies
/// (1.1e-4 and 4.9e-3 on the first file, 9.2e-5 and 8.8e-3 on the second,
/// 8.3e-5 and 5.3e-3 on the third).
const FILES: [(&str, f32, f32); 3] = [
    ("hy_v4_flash", 2.2e-4, 9.8e-3),
    ("hy_v4_flash_plain", 1.8e-4, 1.7e-2),
    ("hy_v4_flash_engram", 1.6e-4, 1.0e-2),
];

/// `-ctk f32 -ctv f32 -fa off`.
fn load(name: &str) -> MlaDsaEngine {
    common::backend();
    let mut engine = common::mla_dsa::load(name).expect("loads");
    engine.kv_dtype = KvDtype::F32;
    engine.flash_attn = FlashAttn::Off;
    engine
}

#[test]
fn a_greedy_decode_is_llama_cpps() {
    for (name, tol, _) in FILES {
        let engine = load(name);
        assert_engine_matches_golden(&engine, name, &GRAPH_PROMPT, &[6], tol);
        let (golden, long) = (format!("{name}_long"), aperiodic_prompt());
        assert_engine_matches_golden(&engine, &golden, &long, &[230], tol);
    }
}

/// As a run without a flag on both sides.
#[test]
fn the_default_cache_is_llama_cpps() {
    common::backend();
    for (name, _, tol) in FILES {
        let engine = common::mla_dsa::load(name).expect("loads");
        let golden = format!("{name}_f16");
        assert_engine_matches_golden(&engine, &golden, &GRAPH_PROMPT, &[6], tol);
        let (golden, long) = (format!("{name}_f16_long"), aperiodic_prompt());
        assert_engine_matches_golden(&engine, &golden, &long, &[230], tol);
    }
}

/// A file converted from a checkpoint with images answers a text as the one
/// without does: here to the bit, and in llama.cpp, whose rotation by
/// sections is another kernel, up to a rounding (`hy_v4_flash_vl_long.txt`).
#[test]
fn an_images_sections_change_nothing_for_text() {
    let (name, tol, _) = FILES[0];
    let long = aperiodic_prompt();
    let engine = load("hy_v4_flash_vl");
    assert_engine_matches_golden(&engine, "hy_v4_flash_vl_long", &long, &[230], tol);
    let of = |e: &MlaDsaEngine| greedy(e, &long, &[230], STEPS);
    assert!(of(&engine) == of(&load(name)));
}

/// Blocks end inside batches, at their ends and across them.
#[test]
fn a_batch_boundary_changes_nothing() {
    for (name, tol, _) in FILES {
        let engine = load(name);
        let golden = read_golden(&format!("{name}_long"));
        for batches in [vec![1; 230], vec![2, 228], vec![63, 100, 67]] {
            let rows = greedy(&engine, &golden.prompt, &batches, STEPS);
            let worst = worst_rows(&rows, &golden.logits);
            eprintln!("{name}, {} batches: {worst:e}", batches.len());
            assert!(worst < tolerance(tol), "{name}: {worst:e}");
        }
    }
}

fn attns(e: &mut MlaDsaEngine, edit: impl Fn(&mut LatentAttn)) {
    let layers = e.weights.layers.iter_mut();
    layers.for_each(|l| edit(l.mixer.latent_mut().expect("latent attention")));
}

fn indexers(e: &mut MlaDsaEngine, edit: impl Fn(&mut Indexer)) {
    attns(e, |a| a.indexer.iter_mut().for_each(&edit));
}

fn pools(e: &mut MlaDsaEngine, edit: impl Fn(&mut BlockPool, &mut Projected)) {
    indexers(e, |ix| {
        let pool = ix.pool.as_mut().expect("a pool");
        let mut projected = pool.projected.take().expect("projected");
        edit(pool, &mut projected);
        pool.projected = Some(projected);
    });
}

fn same(w: &mut Arc<[f32]>, value: f32) {
    *w = vec![value; w.len()].into();
}

/// What the graph has of its own shows in the goldens: the answer without
/// one of them is another one, far outside the tolerance.
#[test]
fn every_form_of_its_own_is_visible() {
    type Edit = fn(&mut MlaDsaEngine);
    let both: [(&str, Edit); 12] = [
        ("the window", |e| {
            attns(e, |a| a.shape.window = a.shape.window.map(|_| 999));
        }),
        ("the window's edge", |e| {
            attns(e, |a| a.shape.window = a.shape.window.map(|w| w + 1));
        }),
        ("the window's rope base", |e| {
            let of = |e: &MlaDsaEngine, slides: bool| {
                let mut layers = e.weights.layers.iter();
                let mut a = layers.find_map(|l| {
                    let a = l.mixer.latent().expect("latent attention");
                    (a.shape.window.is_some() == slides).then(|| a.shape.rope.clone())
                });
                a.take().expect("a layer of each kind")
            };
            let full = of(e, false);
            attns(e, |a| a.shape.rope = full.clone());
        }),
        ("the norm after attention", |e| {
            let layers = e.weights.layers.iter_mut();
            layers.for_each(|l| same(&mut l.post.as_mut().expect("post norms").attn, 1.0));
        }),
        ("the norm after the feed-forward", |e| {
            let layers = e.weights.layers.iter_mut();
            layers.for_each(|l| same(&mut l.post.as_mut().expect("post norms").ffn, 1.0));
        }),
        ("the indexer", |e| indexers(e, |ix| ix.kept = 1000)),
        ("one block of those kept", |e| {
            indexers(e, |ix| ix.kept += 1)
        }),
        ("the keys' norm", |e| {
            indexers(e, |ix| same(&mut ix.k_norm, 1.0))
        }),
        ("the places' bias", |e| {
            pools(e, |p, _| same(&mut p.ape, 0.0))
        }),
        ("the gate and the value in their places", |e| {
            pools(e, |p, of| std::mem::swap(&mut p.gate, &mut of.value));
        }),
        ("the pooled keys' norm", |e| {
            pools(e, |_, of| same(&mut of.norm, 1.0))
        }),
        ("a rotation at a key's end", |e| {
            indexers(e, |ix| ix.rope_from = 0);
        }),
    ];
    let first: [(&str, Edit); 1] = [("the clamp of the routed experts", |e| {
        for l in &mut e.weights.layers {
            if let Ffn::Routed(m) = &mut l.ffn {
                m.expert_act = GluAct::Swiglu;
            }
        }
    })];
    let of = |name: &'static str| both.map(|(what, edit)| (name, what, edit));
    let own = first.map(|(what, edit)| (FILES[0].0, what, edit));
    let all = of(FILES[0].0).into_iter().chain(of(FILES[1].0)).chain(own);
    for (name, what, edit) in all {
        let golden = read_golden(&format!("{name}_long"));
        let mut engine = load(name);
        edit(&mut engine);
        let rows = greedy(&engine, &golden.prompt, &[230], STEPS);
        let worst = worst_rows(&rows, &golden.logits);
        eprintln!("{name} without {what}: {worst:e}");
        assert!(worst > 0.1, "{name}: {what} does not show: {worst:e}");
    }
}

/// The n-gram of a batch's first tokens reaches into the batch before, and
/// into more than one where they are shorter than it. Every split of six
/// tokens.
#[test]
fn a_split_inside_an_n_gram_changes_nothing() {
    let (name, tol, _) = FILES[2];
    let engine = load(name);
    let golden = read_golden(name);
    for cuts in 0..32u32 {
        let mut batches = vec![1];
        for at in 0..5 {
            match cuts & (1 << at) {
                0 => *batches.last_mut().expect("one") += 1,
                _ => batches.push(1),
            }
        }
        let rows = greedy(&engine, &golden.prompt, &batches, STEPS);
        let worst = worst_rows(&rows, &golden.logits);
        assert!(worst < tolerance(tol), "{batches:?}: {worst:e}");
    }
}

/// A prompt past one ubatch, which the engine cuts at 512 itself, against
/// the same tokens cut elsewhere around that place.
#[test]
fn an_n_gram_over_the_end_of_a_ubatch_is_whole() {
    let (name, tol, _) = FILES[2];
    let engine = load(name);
    let prompt = aperiodic_prompt_of(600);
    let of = |batches: &[usize]| greedy(&engine, &prompt, batches, 4);
    let whole = of(&[600]);
    for batches in [&[511, 89][..], &[513, 87], &[510, 1, 1, 1, 87]] {
        let worst = worst_rows(&of(batches), &whole);
        eprintln!("{batches:?}: {worst:e}");
        assert!(worst < tolerance(tol), "{batches:?}: {worst:e}");
    }
}

/// A sequence cannot go on from an earlier place: the tokens that n-gram
/// needs are gone.
#[test]
#[should_panic(expected = "a sequence is fed in order")]
fn a_sequence_taken_back_is_stopped() {
    let engine = load(FILES[2].0);
    let mut state = engine.new_state();
    engine.prefill(&GRAPH_PROMPT, 0, &mut state);
    engine.prefill(&GRAPH_PROMPT[4..], 4, &mut state);
}

/// What Engram has of its own here shows in the golden too.
#[test]
fn every_rule_of_engram_is_visible() {
    fn scaled(e: &mut Engram, edit: impl Fn(&mut Scaled)) {
        for site in &mut e.sites {
            match &mut site.delta {
                Delta::Scaled(s) => edit(s),
                Delta::Value => panic!("not Hy4 Flash's"),
            }
        }
    }
    type Edit = fn(&mut Engram);
    let edits: [(&str, Edit); 9] = [
        ("its first layer", |e| e.sites[0].layer = usize::MAX),
        ("its own epsilon", |e| e.eps = 1e-5),
        ("the older tokens of a dead place", |e| {
            e.hash.dead = Dead::WithOlder;
        }),
        ("the mask of a dead token", |e| {
            let pad = e.hash.token_map[e.hash.pad_id];
            let dead = e.hash.token_map.iter_mut().filter(|id| **id == -1);
            dead.for_each(|id| *id = pad);
        }),
        ("the rows' weights", |e| {
            scaled(e, |s| same(&mut s.lookup_norm, 1.0));
        }),
        ("the projection's bias", |e| {
            scaled(e, |s| same(&mut s.bias, 0.0))
        }),
        ("the value's weights", |e| {
            scaled(e, |s| same(&mut s.gamma, 1.0))
        }),
        ("the channels' own gates", |e| {
            scaled(e, |s| same(&mut s.scale, 0.0))
        }),
        ("the streams' gates", |e| {
            e.sites.iter_mut().for_each(|s| same(&mut s.gate, 0.0));
        }),
    ];
    let (name, tol, _) = FILES[2];
    let golden = read_golden(&format!("{name}_long"));
    for (what, edit) in edits {
        let mut engine = load(name);
        edit(engine.weights.engram.as_mut().expect("Engram"));
        let rows = greedy(&engine, &golden.prompt, &[230], STEPS);
        let worst = worst_rows(&rows, &golden.logits);
        eprintln!("{name} without {what}: {worst:e}");
        assert!(worst > 20.0 * tol, "{what} does not show: {worst:e}");
    }
}
