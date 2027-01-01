//! The text halves of `paddleocr`, `deepseek2-ocr` and `cogvlm`
//! (`src/models/paddleocr.cpp`, `deepseek2ocr.cpp`, `cogvlm.cpp`) against
//! libllama. `scripts/make_ocr_text_fixture.py` says what each file shows and
//! how libllama alone chose its seed.
//!
//! Each limit below is twice what 64 copies of the file, every F32 tensor moved
//! by one last bit, move libllama's own logits by: at the prompt's last token
//! and, second, at any of the 32 steps. They were written down before frink
//! read a file.

mod common;
use common::engine_golden::{cut, greedy_of, read_golden, Golden, STEPS};
use common::{argmax, load_graph_fixture, try_load_graph_fixture, worst_vs};
use frink_core::cache::PagedKvCache;
use frink_models::Decoder;

/// A golden, its file, and the two limits.
struct Case {
    golden: &'static str,
    fixture: &'static str,
    first: f32,
    worst: f32,
}

const fn case(golden: &'static str, fixture: &'static str, first: f32, worst: f32) -> Case {
    Case {
        golden,
        fixture,
        first,
        worst,
    }
}

const CASES: &[Case] = &[
    case("paddleocr", "paddleocr", 8.6e-5, 9.9e-4),
    case("paddleocr_long", "paddleocr", 7.5e-4, 9.7e-4),
    case("paddleocr_batches", "paddleocr", 7.5e-4, 9.7e-4),
    case("paddleocr_600", "paddleocr", 5.2e-4, 1.6e-3),
    case("paddleocr_plain", "paddleocr_plain", 9.2e-5, 2.8e-3),
    case("paddleocr_plain_long", "paddleocr_plain", 2.8e-4, 3.4e-3),
    case("paddleocr_plain_batches", "paddleocr_plain", 2.8e-4, 3.6e-3),
    case("paddleocr_plain_600", "paddleocr_plain", 3.3e-3, 5.6e-3),
    case("deepseek2_ocr", "deepseek2_ocr", 1.3e-4, 3.0e-3),
    case("deepseek2_ocr_long", "deepseek2_ocr", 3.0e-3, 4.6e-3),
    case("deepseek2_ocr_batches", "deepseek2_ocr", 3.0e-3, 4.5e-3),
    case("deepseek2_ocr_600", "deepseek2_ocr", 7.6e-4, 2.8e-3),
    case("deepseek2_ocr_plain", "deepseek2_ocr_plain", 4.4e-4, 4.5e-3),
    case(
        "deepseek2_ocr_plain_long",
        "deepseek2_ocr_plain",
        1.3e-3,
        3.4e-3,
    ),
    case(
        "deepseek2_ocr_plain_batches",
        "deepseek2_ocr_plain",
        1.3e-3,
        3.4e-3,
    ),
    case(
        "deepseek2_ocr_plain_600",
        "deepseek2_ocr_plain",
        1.6e-3,
        5.7e-3,
    ),
    case("cogvlm", "cogvlm", 8.4e-5, 1.3e-3),
    case("cogvlm_long", "cogvlm", 3.3e-3, 3.3e-3),
    case("cogvlm_batches", "cogvlm", 3.2e-3, 3.2e-3),
    case("cogvlm_600", "cogvlm", 6.8e-4, 5.6e-3),
    case("cogvlm_plain", "cogvlm_plain", 8.8e-5, 3.0e-3),
    case("cogvlm_plain_long", "cogvlm_plain", 6.0e-4, 6.8e-3),
    case("cogvlm_plain_batches", "cogvlm_plain", 6.2e-4, 6.9e-3),
    case("cogvlm_plain_600", "cogvlm_plain", 2.3e-3, 4.3e-3),
];

/// What libllama cut the prompt of the `_batches` goldens into.
const BATCHES: [usize; 4] = [100, 1, 40, 89];

fn hold(c: &Case, golden: &Golden, rows: &[Vec<f32>], route: &str, wrong: &mut Vec<String>) {
    let each: Vec<f32> = rows
        .iter()
        .zip(&golden.logits)
        .map(|(a, b)| worst_vs(a, b))
        .collect();
    let worst = each.iter().copied().fold(0f32, common::nan_max);
    let tokens = rows
        .iter()
        .map(|r| argmax(r))
        .eq(golden.tokens.iter().copied());
    let line = format!(
        "{} {route}: first {:e} of {:e}, worst {worst:e} of {:e}, tokens {tokens}",
        c.golden, each[0], c.first, c.worst
    );
    eprintln!("{line}");
    if !(tokens && each[0] < c.first && worst < c.worst) {
        wrong.push(line);
    }
}

/// The prompt as libllama had it, in sevens, and token by token.
///
/// Sabotage, each red here: turn M-RoPE's fourth band; leave out
/// `attn_output.bias`; turn `deepseek2-ocr` as NORM, or half of its head;
/// leave its weights as the softmax gives them; rotate `cogvlm` at the file's
/// base or by its factors; answer a prompt with its first row.
#[test]
fn every_cut_of_the_prompt_is_llama_cpps_answer() {
    let mut wrong = Vec::new();
    for c in CASES {
        let (d, g) = (load_graph_fixture(c.fixture), read_golden(c.golden));
        let n = g.prompt.len();
        let own = match c.golden.ends_with("_batches") {
            true => BATCHES.to_vec(),
            false => vec![n],
        };
        for (route, batches) in [
            ("as libllama", own),
            ("sevens", cut(&g.prompt, 7)),
            ("single tokens", vec![1; n]),
        ] {
            let rows = greedy_of(c.golden, &d, &g.prompt, &batches, STEPS);
            hold(c, &g, &rows, route, &mut wrong);
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Token by token over paged blocks, and two sequences in one batch, the
/// second a token behind the first.
#[test]
fn paged_blocks_and_two_sequences_are_llama_cpps_answer() {
    let mut wrong = Vec::new();
    for c in CASES.iter().filter(|c| c.golden == c.fixture) {
        let (d, g) = (load_graph_fixture(c.fixture), read_golden(c.golden));
        hold(c, &g, &paged(&d, &g.prompt), "paged", &mut wrong);
        for (rows, route) in two_sequences(&d, &g.prompt).iter().zip(["first", "second"]) {
            hold(c, &g, &rows[..STEPS], route, &mut wrong);
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

fn paged(d: &Decoder, prompt: &[usize]) -> Vec<Vec<f32>> {
    let total = prompt.len() + STEPS;
    let store = std::sync::Arc::new(d.config.new_paged_kv(4, total.div_ceil(4) + 1));
    let mut caches: Vec<PagedKvCache> = (0..d.config.n_layers)
        .map(|_| PagedKvCache::new())
        .collect();
    let mut rows: Vec<Vec<f32>> = Vec::new();
    for pos in 0..total - 1 {
        let tok = match prompt.get(pos) {
            Some(&t) => t,
            None => argmax(&rows[pos - prompt.len()]),
        };
        let row = d
            .forward_token_paged(tok, pos, &mut caches, &store)
            .expect("the store holds every position");
        if pos + 1 >= prompt.len() {
            rows.push(row);
        }
    }
    rows
}

fn two_sequences(d: &Decoder, prompt: &[usize]) -> [Vec<Vec<f32>>; 2] {
    let mut kv = vec![d.config.new_kv_caches(), d.config.new_kv_caches()];
    let n = prompt.len();
    let feed = |rows: &[Vec<f32>], pos: usize| match prompt.get(pos) {
        Some(&t) => t,
        None => argmax(&rows[pos - n]),
    };
    d.forward_token(prompt[0], 0, &mut kv[0]);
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
    rows
}

/// libllama refuses or aborts on the first five (`tools/oracle/fixtures.tsv`).
#[test]
fn what_the_graphs_do_not_take_is_refused_by_name() {
    for (name, what, line) in [
        (
            "paddleocr_no_sections",
            "rope.dimension_sections",
            "ernie4-5.cpp:5",
        ),
        ("deepseek2_ocr_base", "rope.freq_base", "deepseek2.cpp:479"),
        ("deepseek2_ocr_kv", "head_count_kv", "deepseek2.cpp:473-474"),
        (
            "deepseek2_ocr_no_shared_count",
            "expert_shared_count",
            "deepseek2ocr.cpp:8",
        ),
        (
            "cogvlm_no_visexp",
            "blk.0.vis_attn_qkv.weight",
            "cogvlm.cpp:33",
        ),
        ("cogvlm_kv", "head_count_kv", "cogvlm.cpp:123-128"),
    ] {
        let why = try_load_graph_fixture(name).err().expect(name);
        assert!(why.contains(what) && why.contains(line), "{name}: {why}");
    }
}
