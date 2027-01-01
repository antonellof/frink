//! MiniMax-M3 on the engine of `frink_models::mla_dsa`, held to libllama's
//! 32-step greedy decode of `minimax_m3_tiny.gguf`
//! (`scripts/make_minimax_m3_fixture.py`), for a prompt too short for its
//! indexer to choose and one of many blocks.
//!
//! `minimax_m3*.txt` are without flash attention, where every layer reads
//! the whole history, `_flash` with it over an F32 cache, which the layers
//! with an indexer read as it is, and `_f16` over what a run without a flag
//! has. The Q8_0 file is `minimax_m3_int_dot.rs`.

mod common;
use common::engine_golden::{
    aperiodic_prompt, assert_engine_matches_golden, forced, read_golden, worst_rows,
};
use common::GRAPH_PROMPT;
use frink_core::attention::FlashAttn;
use frink_core::kv_store::KvDtype;
use frink_models::mla_dsa::grouped::{BlockIndexer, GroupedAttn};
use frink_models::mla_dsa::{Ffn, Pairing};
use frink_models::{Engine, MlaDsaEngine};
use frink_moe::GluAct;

/// A golden's suffix, its cache and graph, and the limits of the short and
/// the long prompt: twice what libllama's own answer moves over 64 copies of
/// the file, each with every F32 tensor moved by one last bit. Set before
/// frink read the file, which libllama alone chose.
type Run = (&'static str, KvDtype, FlashAttn, [f32; 2]);
const RUNS: [Run; 3] = [
    ("", KvDtype::F32, FlashAttn::Off, [4.0e-5, 3.2e-5]),
    ("_flash", KvDtype::F32, FlashAttn::On, [1.0e-3, 4.2e-4]),
    ("_f16", KvDtype::F16, FlashAttn::Auto, [3.4e-3, 6.0e-3]),
];

fn load((_, kv, flash_attn, _): Run) -> MlaDsaEngine {
    let mut engine = common::mla_dsa::load("minimax_m3").expect("loads");
    (engine.kv_dtype, engine.flash_attn) = (kv, flash_attn);
    engine
}

#[test]
fn minimax_m3_matches_llama_cpp() {
    for run in RUNS {
        let (engine, (name, .., [short, long])) = (load(run), run);
        let (golden, prompt) = (format!("minimax_m3{name}"), aperiodic_prompt());
        assert_engine_matches_golden(&engine, &golden, &GRAPH_PROMPT, &[6], short);
        let golden = format!("{golden}_long");
        assert_engine_matches_golden(&engine, &golden, &prompt, &[prompt.len()], long);
    }
}

/// The batches of the `_batches` goldens: queries enough for the tiled
/// kernel, one alone, which gathers its blocks, fewer than the tiled kernel
/// takes, and many again with a history before them. libllama's answer to
/// the whole prompt moves by 3.5e-4 when it is cut so.
const BATCHES: [usize; 4] = [100, 1, 40, 89];

/// The prompt in several batches, against libllama's answer to the same ones.
/// The limits are made as those of [`RUNS`].
#[test]
fn every_way_to_read_chosen_blocks_is_llama_cpps() {
    for (run, limit) in [(RUNS[1], 4.2e-4), (RUNS[2], 6.3e-3)] {
        let (engine, prompt) = (load(run), aperiodic_prompt());
        let golden = format!("minimax_m3{}_batches", run.0);
        assert_engine_matches_golden(&engine, &golden, &prompt, &BATCHES, limit);
    }
}

fn attns(e: &mut MlaDsaEngine) -> impl Iterator<Item = &mut GroupedAttn> {
    let layers = e.weights.layers.iter_mut();
    layers.map(|l| l.mixer.grouped_mut().expect("grouped-query attention"))
}

fn indexers(e: &mut MlaDsaEngine) -> impl Iterator<Item = &mut BlockIndexer> {
    attns(e).filter_map(|a| a.indexer.as_mut())
}

/// What the graph has of its own shows in the long golden, fed libllama's
/// tokens, 20 times over the limit.
#[test]
fn every_rule_of_its_own_is_visible() {
    type Edit = fn(&mut MlaDsaEngine);
    let edits: [(&str, Edit); 14] = [
        ("the choice", |e| attns(e).for_each(|a| a.indexer = None)),
        ("the layer that reads everything", |e| {
            let mut other = load(RUNS[1]);
            let borrowed = attns(&mut other).find_map(|a| a.indexer.take());
            let all = attns(e).find(|a| a.indexer.is_none());
            all.expect("a layer without an indexer").indexer = borrowed;
        }),
        ("one block fewer", |e| {
            indexers(e).for_each(|i| i.rule.kept -= 1);
        }),
        ("one local block fewer", |e| {
            indexers(e).for_each(|i| i.rule.local -= 1);
        }),
        ("blocks of one position more", |e| {
            indexers(e).for_each(|i| i.rule.block += 1);
        }),
        ("the norm of the index queries", |e| {
            indexers(e).for_each(|i| i.q_norm = vec![1.0; i.q_norm.len()].into());
        }),
        ("the norm of the index keys", |e| {
            indexers(e).for_each(|i| i.k_norm = vec![1.0; i.k_norm.len()].into());
        }),
        ("the norm of the queries", |e| {
            attns(e).for_each(|a| a.q_norm = vec![1.0; a.q_norm.len()].into());
        }),
        ("the norm of the keys", |e| {
            attns(e).for_each(|a| a.k_norm = vec![1.0; a.k_norm.len()].into());
        }),
        ("the rope base", |e| {
            attns(e).for_each(|a| a.shape.rope.cfg.theta = 10_000.0);
        }),
        ("the rope's pairs", |e| {
            attns(e).for_each(|a| a.shape.rope = a.shape.rope.paired(Pairing::Norm));
        }),
        ("the activation of the dense layers", |e| {
            for l in &mut e.weights.layers {
                if let Ffn::Dense(_, act) = &mut l.ffn {
                    *act = GluAct::Swiglu;
                }
            }
        }),
        ("the activation of the experts", |e| {
            for l in &mut e.weights.layers {
                if let Ffn::Routed(moe) = &mut l.ffn {
                    (moe.expert_act, moe.shared_act) = (GluAct::Swiglu, GluAct::Swiglu);
                }
            }
        }),
        ("the scale of the experts", |e| {
            for l in &mut e.weights.layers {
                if let Ffn::Routed(moe) = &mut l.ffn {
                    moe.routing.scale = 1.0;
                }
            }
        }),
    ];
    let golden = read_golden("minimax_m3_flash_long");
    let moved = |edit: Edit| {
        let mut engine = load(RUNS[1]);
        edit(&mut engine);
        let (mut state, n) = (engine.new_state(), golden.prompt.len());
        let rows = forced(&engine, &mut state, &golden.prompt, &[n], &golden.tokens);
        worst_rows(&rows, &golden.logits)
    };
    let moved = edits.map(|(what, edit)| (what, moved(edit)));
    for (what, worst) in &moved {
        eprintln!("without {what}: {worst:e}");
    }
    for (what, worst) in moved {
        assert!(
            worst > 20.0 * RUNS[1].3[1],
            "{what} does not show: {worst:e}"
        );
    }
}

/// llama.cpp warns that the model reads everything without flash attention.
/// So do `frink` and `frink-server`, which print the engine's notes.
#[test]
fn a_run_without_flash_attention_says_what_it_loses() {
    let notes = |flash_attn| {
        load(("", KvDtype::F32, flash_attn, [0.0; 2]))
            .notes()
            .join("\n")
    };
    let said = notes(FlashAttn::Off);
    assert!(
        said.contains("flash attention is off") && said.contains("MiniMax-M3"),
        "{said}"
    );
    for flash_attn in [FlashAttn::Auto, FlashAttn::On] {
        assert!(!notes(flash_attn).contains("flash attention is off"));
    }
}
