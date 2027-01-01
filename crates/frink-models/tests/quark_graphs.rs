//! Quark (`src/models/quark.cpp`) against libllama: attention beside a short
//! convolution on the sliding layers, every later layer's values mixed with
//! layer 0's, and a depth-scaled residual.
//!
//! `scripts/make_quark_fixture.py` says what each file shows and how libllama
//! alone chose its seed. Each limit below is twice what 64 copies of the file,
//! every F32 tensor moved by one last bit, move libllama's own logits by: at
//! the prompt's last token and, second, at any of the 32 steps. They were
//! written down before frink read a file.

mod common;
use common::engine_golden::{cut, greedy_of, read_golden, Golden, STEPS};
use common::{
    argmax, golden_config, graph_fixture_path, load_decoder, load_graph_fixture,
    try_load_graph_fixture, worst_vs,
};
use frink_core::attention::FlashAttn;
use frink_core::cache::PagedKvCache;
use frink_core::kv_store::{KvDtype, KvTypes};
use frink_models::config::FfnActivation;
use frink_models::residual_form::{ResidualForm, ScaleSteps};
use frink_models::ssm_block::SsmBlock;
use frink_models::value_anchor::ValueAnchor;
use frink_models::Decoder;

/// A golden, its file, its cache, and the two limits.
struct Case {
    golden: &'static str,
    fixture: &'static str,
    f16: bool,
    first: f32,
    worst: f32,
}

const fn case(
    golden: &'static str,
    fixture: &'static str,
    f16: bool,
    first: f32,
    worst: f32,
) -> Case {
    Case {
        golden,
        fixture,
        f16,
        first,
        worst,
    }
}

const CASES: &[Case] = &[
    case("quark", "quark", false, 4.2e-5, 2.1e-4),
    case("quark_long", "quark", false, 6.7e-4, 1.1e-3),
    case("quark_f16", "quark", true, 6.0e-3, 1.5e-2),
    case("quark_f16_long", "quark", true, 7.4e-3, 1.8e-2),
    case(
        "quark_global_first",
        "quark_global_first",
        false,
        4.2e-5,
        1.8e-4,
    ),
    case(
        "quark_global_first_long",
        "quark_global_first",
        false,
        2.0e-4,
        2.0e-4,
    ),
    case(
        "quark_global_first_f16",
        "quark_global_first",
        true,
        3.7e-3,
        8.1e-3,
    ),
    case(
        "quark_global_first_f16_long",
        "quark_global_first",
        true,
        7.8e-3,
        1.5e-2,
    ),
    case("quark_plain", "quark_plain", false, 2.9e-4, 2.9e-4),
    case("quark_plain_long", "quark_plain", false, 1.1e-4, 4.0e-4),
    case("quark_plain_f16", "quark_plain", true, 1.0e-2, 1.0e-2),
    case("quark_plain_f16_long", "quark_plain", true, 4.6e-3, 9.6e-3),
];

/// The same prompt as the `_f16_long` goldens, which libllama took in four
/// batches.
const BATCHES: [usize; 4] = [100, 1, 40, 89];
const BATCH_CASES: &[Case] = &[
    case("quark_f16_batches", "quark", true, 7.1e-3, 1.8e-2),
    case(
        "quark_global_first_f16_batches",
        "quark_global_first",
        true,
        7.5e-3,
        1.5e-2,
    ),
    case(
        "quark_plain_f16_batches",
        "quark_plain",
        true,
        4.7e-3,
        9.0e-3,
    ),
];

fn load(c: &Case) -> Decoder {
    let path = graph_fixture_path(c.fixture);
    let file = frink_gguf::GgufFile::open(&path).expect("opens");
    let mut config = golden_config(&file).expect("config");
    if c.f16 {
        config.kv_types = KvTypes::same(KvDtype::F16);
        config.flash_attn = FlashAttn::Auto;
    }
    load_decoder(&path, config)
}

fn hold(c: &Case, golden: &Golden, rows: &[Vec<f32>], route: &str) {
    let each: Vec<f32> = rows
        .iter()
        .zip(&golden.logits)
        .map(|(a, b)| worst_vs(a, b))
        .collect();
    let worst = each.iter().copied().fold(0f32, common::nan_max);
    eprintln!("{} {route}: first {:e}, worst {worst:e}", c.golden, each[0]);
    assert!(
        each[0] < c.first,
        "{} {route}: first {:e}",
        c.golden,
        each[0]
    );
    assert!(worst < c.worst, "{} {route}: worst {worst:e}", c.golden);
    let tokens: Vec<usize> = rows.iter().map(|r| argmax(r)).collect();
    assert_eq!(tokens, golden.tokens, "{} {route}", c.golden);
}

/// The prompt whole, as libllama had it, then cut so that no batch is as long
/// as the next, then token by token. The window is 5, so a long prompt evicts
/// while the convolution's rows and layer 0's values go on.
#[test]
fn every_cut_of_the_prompt_is_llama_cpps_answer() {
    for c in CASES {
        let (d, g) = (load(c), read_golden(c.golden));
        let n = g.prompt.len();
        for (route, batches) in [
            ("whole", vec![n]),
            ("cut", vec![1, 3, n - 4]),
            ("sevens", cut(&g.prompt, 7)),
            ("single tokens", vec![1; n]),
        ] {
            if batches.contains(&0) {
                continue;
            }
            let rows = greedy_of(c.golden, &d, &g.prompt, &batches, STEPS);
            hold(c, &g, &rows, route);
        }
    }
}

/// The batches libllama took the prompt in, over the cache a run has.
#[test]
fn libllamas_own_batches_are_llama_cpps_answer() {
    for c in BATCH_CASES {
        let (d, g) = (load(c), read_golden(c.golden));
        let rows = greedy_of(c.golden, &d, &g.prompt, &BATCHES, STEPS);
        hold(c, &g, &rows, "batches");
    }
}

/// Token by token over paged blocks.
#[test]
fn paged_blocks_are_llama_cpps_answer() {
    for c in CASES {
        let (d, g) = (load(c), read_golden(c.golden));
        let total = g.prompt.len() + STEPS;
        let store = std::sync::Arc::new(d.config.new_paged_kv(4, total.div_ceil(4) + 1));
        let mut caches: Vec<PagedKvCache> = (0..d.config.n_layers)
            .map(|_| PagedKvCache::new())
            .collect();
        let mut step = |tok, pos| {
            d.forward_token_paged(tok, pos, &mut caches, &store)
                .expect("the store holds every position")
        };
        let mut row = Vec::new();
        for (pos, &tok) in g.prompt.iter().enumerate() {
            row = step(tok, pos);
        }
        let mut rows = vec![row];
        while rows.len() < STEPS {
            let next = argmax(&rows[rows.len() - 1]);
            let row = step(next, g.prompt.len() + rows.len() - 1);
            rows.push(row);
        }
        hold(c, &g, &rows, "paged");
    }
}

/// Two sequences in one batch, the second a token behind the first: each
/// has its own convolution and its own values of layer 0.
#[test]
fn two_sequences_in_one_batch_are_llama_cpps_answer() {
    for c in CASES {
        let (d, g) = (load(c), read_golden(c.golden));
        let mut kv = vec![d.config.new_kv_caches(), d.config.new_kv_caches()];
        let n = g.prompt.len();
        let feed = |rows: &[Vec<f32>], pos: usize| match g.prompt.get(pos) {
            Some(&t) => t,
            None => argmax(&rows[pos - n]),
        };
        d.forward_token(g.prompt[0], 0, &mut kv[0]);
        let mut rows: [Vec<Vec<f32>>; 2] = [Vec::new(), Vec::new()];
        for pos in 1..n + STEPS {
            let tokens = [feed(&rows[0], pos), feed(&rows[1], pos - 1)];
            let out = d.forward_multi_seq(&tokens, &[pos, pos - 1], &mut kv);
            for ((rows, row), at) in rows.iter_mut().zip(out).zip([pos, pos - 1]) {
                if at + 1 >= n {
                    rows.push(row);
                }
            }
        }
        for (i, rows) in rows.iter().enumerate() {
            hold(c, &g, &rows[..STEPS], ["first", "second"][i]);
        }
    }
}

/// Which layer has what, from the file's own pattern: the sliding layers
/// (0, 2, 3, 5) the convolution, the sinks, a base of their own and a
/// magnitude of 1, the global ones the factors and the file's magnitude.
#[test]
fn each_kind_of_layer_has_its_own_parts() {
    let d = load_graph_fixture("quark");
    assert_eq!(d.config.ffn_activation, FfnActivation::RegluSqr);
    assert!(d.config.has_recurrent_layers());
    // No logit of a small file shows the last bit these differ by from
    // Beam's (`residual_form`'s tests hold the scales themselves).
    assert_eq!(
        d.config.residual_form,
        ResidualForm::DepthScaled(ScaleSteps::Single)
    );
    let mut kv = d.config.new_kv_caches();
    d.forward_token(3, 0, &mut kv);
    for (il, layer) in d.layers.iter().enumerate() {
        let slides = [0, 2, 3, 5].contains(&il);
        let (attn, rope) = (&layer.attn, d.config.layer_rope(il).expect("rotates"));
        assert_eq!(
            matches!(attn.ssm, Some(SsmBlock::ShortConv(_))),
            slides,
            "{il}"
        );
        assert_eq!(attn.local_mix.is_some(), slides, "{il}");
        assert_eq!(attn.sinks.is_some(), slides, "{il}");
        assert_eq!(rope.attn_factor, if slides { 1.0 } else { 1.3 }, "{il}");
        assert_eq!(rope.theta, if slides { 20.0 } else { 500.0 }, "{il}");
        let divides = rope
            .freq_factors
            .is_some_and(|f| f.iter().any(|&f| f != 1.0));
        assert_eq!(divides, !slides, "{il}");
        assert_eq!(kv[il].recurrent.is_some(), slides, "{il}");
        assert_eq!(kv[il].rows(), 1, "{il}: attention counts the positions");
        match attn.value_anchor.as_ref().expect("every layer has a part") {
            ValueAnchor::Source => assert_eq!(il, 0),
            ValueAnchor::Mix(m) => assert_eq!((il > 0, m.n_kv_0), (true, 2)),
        }
    }
}

/// Sinks where the graph has none and none where it has them: libllama
/// refuses both files (`tools/oracle/fixtures.tsv`).
#[test]
fn sinks_on_the_wrong_kind_of_layer_are_refused_by_name() {
    for (name, layer, line) in [
        ("quark_global_sinks", "blk.1.attn_sinks", "quark.cpp:70-82"),
        ("quark_no_sinks", "blk.0.attn_sinks", "quark.cpp:71"),
    ] {
        let why = try_load_graph_fixture(name).err().expect(name);
        assert!(why.contains(layer) && why.contains(line), "{name}: {why}");
    }
}
