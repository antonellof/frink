//! Quark with Q8_0 projections, convolution and feed-forward, on the int-dot
//! kernels `frink` ships, against libllama's greedy decode over a run's
//! default cache.
//!
//! A binary of its own, holding one test, because `FRINK_CPU_INT_DOT` is
//! read once per process (`streaming_int_dot.rs`).
//!
//! The file is chosen by libllama alone (`scripts/make_quark_fixture.py`). Of
//! the 64 copies with every F32 tensor moved by one last bit the furthest is
//! 1.08e-2 away at the prompt's last token and 0.211 at a later step, of logits
//! that span 45 (KL 6.6e-6), and every token is the same. The limits are twice
//! that, written down before frink read the file.

mod common;
use common::engine_golden::{greedy_of, read_golden, STEPS};
use common::{argmax, golden_config, graph_fixture_path, load_decoder, worst_vs};
use frink_core::attention::FlashAttn;
use frink_core::kv_store::{KvDtype, KvTypes};

const FIRST: f32 = 2.1e-2;
const WORST: f32 = 0.42;

#[test]
fn a_quantized_decode_is_llama_cpps() {
    std::env::set_var("FRINK_CPU_INT_DOT", "1");
    common::backend();
    assert!(
        frink_core::weight_matrix::cpu_int_dot_enabled(),
        "the switch was read before this test set it"
    );
    let path = graph_fixture_path("quark_q8");
    let file = frink_gguf::GgufFile::open(&path).expect("opens");
    let mut config = golden_config(&file).expect("config");
    config.kv_types = KvTypes::same(KvDtype::F16);
    config.flash_attn = FlashAttn::Auto;
    let d = load_decoder(&path, config);
    let g = read_golden("quark_q8");
    for batches in [vec![g.prompt.len()], vec![1; g.prompt.len()]] {
        let rows = greedy_of("quark_q8", &d, &g.prompt, &batches, STEPS);
        let each: Vec<f32> = rows
            .iter()
            .zip(&g.logits)
            .map(|(a, b)| worst_vs(a, b))
            .collect();
        let worst = each.iter().copied().fold(0f32, common::nan_max);
        eprintln!(
            "quark_q8 in {}: first {:e}, worst {worst:e}",
            batches.len(),
            each[0]
        );
        assert!(
            each[0] < FIRST && worst < WORST,
            "first {:e}, worst {worst:e}",
            each[0]
        );
        let tokens: Vec<usize> = rows.iter().map(|r| argmax(r)).collect();
        assert_eq!(tokens, g.tokens, "greedy tokens");
    }
}
