//! The text halves of `paddleocr`, `deepseek2-ocr` and `cogvlm` with Q8_0
//! matrices, on the int-dot kernels `frink` ships, against libllama's greedy
//! decode over a run's default cache.
//!
//! A binary of its own, holding one test, because `FRINK_CPU_INT_DOT` is read
//! once per process (`streaming_int_dot.rs`).
//!
//! Files and prompts are chosen by libllama alone
//! (`scripts/make_ocr_text_fixture.py`). The limits are twice what its 64
//! copies with every F32 tensor moved by one last bit are away, at the
//! prompt's last token and at any later step, and were written down before
//! frink read a file. Where no copy moves a logit the limit is 3e-6.

mod common;
use common::engine_golden::{greedy_of, read_golden, STEPS};
use common::{argmax, golden_config, graph_fixture_path, load_decoder, worst_vs};
use frink_core::attention::FlashAttn;
use frink_core::kv_store::{KvDtype, KvTypes};

const CASES: [(&str, f32, f32); 3] = [
    ("paddleocr_gpu_q8", 3e-6, 3e-6),
    ("deepseek2_ocr_gpu_q8", 3e-6, 0.27),
    ("cogvlm_gpu_q8", 3e-6, 4.2e-2),
];

#[test]
fn a_quantized_decode_is_llama_cpps() {
    std::env::set_var("FRINK_CPU_INT_DOT", "1");
    common::backend();
    assert!(
        frink_core::weight_matrix::cpu_int_dot_enabled(),
        "the switch was read before this test set it"
    );
    let mut wrong = Vec::new();
    for (name, first, worst) in CASES {
        let path = graph_fixture_path(name);
        let file = frink_gguf::GgufFile::open(&path).expect("opens");
        let mut config = golden_config(&file).expect("config");
        config.kv_types = KvTypes::same(KvDtype::F16);
        config.flash_attn = FlashAttn::Auto;
        let d = load_decoder(&path, config);
        let g = read_golden(name);
        for batches in [vec![g.prompt.len()], vec![1; g.prompt.len()]] {
            let rows = greedy_of(name, &d, &g.prompt, &batches, STEPS);
            let each: Vec<f32> = rows
                .iter()
                .zip(&g.logits)
                .map(|(a, b)| worst_vs(a, b))
                .collect();
            let far = each.iter().copied().fold(0f32, common::nan_max);
            let tokens = rows.iter().map(|r| argmax(r)).eq(g.tokens.iter().copied());
            let line = format!(
                "{name} in {}: first {:e} of {first:e}, worst {far:e} of {worst:e}, tokens {tokens}",
                batches.len(),
                each[0]
            );
            eprintln!("{line}");
            if !(tokens && each[0] < first && far < worst) {
                wrong.push(line);
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
