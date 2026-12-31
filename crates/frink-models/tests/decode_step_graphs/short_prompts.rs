//! A short prompt as one Metal batch against the same tokens one at a time
//! (#902, #1181).

use crate::common;
use frink_metal::few_row::ROWS_MAX;

/// Up to eight rows every product is f32 on both sides: within 5.2e-4 on an
/// M5 Max.
const F32_TOL: f32 = 2e-3;
/// Q4_K's batched dequant rounds the high nibbles' `d / 16` to half and its
/// matvec does not, in ggml-metal too, which on this fixture's small scales
/// is 1.5e-2. The kernel itself is held to 1e-6 in `frink_metal::few_row`.
const Q4K_F32_TOL: f32 = 2e-2;

/// libllama's own worst from 9 to [`ROWS_MAX`] rows, by file: its Metal build
/// at the pin over the prompts below, one batch beside one token at a time,
/// `-ngl 99`, f16 KV and flash attention, the larger of its answers with and
/// without tensor units (M5 Max, 9, 15 and 16 tokens). From 9 rows a matrix
/// whose width is not a multiple of 64 goes through the GEMM, which rounds
/// both operands to half. In these files that is every F32 matrix 32 wide.
const LIBLLAMA_WORST: &[(&str, f32)] = &[
    ("llama_q1_0", 9.1e-3),
    ("llama_q2_0", 1.9e-3),
    ("llama_q2k", 1.7e-2),
    ("llama_q3k", 5.7e-3),
    ("llama_q41", 1.4e-2),
    ("llama_q4k", 1.7e-2),
    ("llama_q51", 9.1e-3),
    ("llama_q5k", 6.7e-3),
    ("llama_q6k", 6.6e-3),
];

/// How far a batch of `rows` may be from the row body: past eight rows twice
/// what libllama is from itself on that file.
fn tol(name: &str, rows: usize) -> f32 {
    let f32_tol = if name == "llama_q4k" {
        Q4K_F32_TOL
    } else {
        F32_TOL
    };
    if rows <= 8 {
        return f32_tol;
    }
    let row = LIBLLAMA_WORST.iter().find(|(file, _)| *file == name);
    let (_, worst) = row.unwrap_or_else(|| panic!("{name}: libllama's spread is not measured"));
    f32_tol.max(2.0 * worst)
}

/// Every prompt length on both sides of each edge of ggml-metal's few-row
/// rule. Both sides keep the same f16 KV, so what is left is the matmul. At
/// 17 rows every matrix is in the GEMM, and the figure is only printed.
pub fn run() {
    let _alone = super::metal::alone();
    if frink_metal::gpu::probe().is_none() {
        eprintln!("skip: no Metal GPU detected");
        return;
    }
    common::pin_backend(common::Backend::Metal);
    frink_models::set_metal_greedy_argmax(false);
    let mut bad = Vec::new();
    for name in common::graph_fixture_names()
        .into_iter()
        .filter(|n| n.starts_with("llama_q"))
    {
        let d = common::load_graph_fixture(&name);
        for n in [2, 3, 4, 5, 8, 9, 15, 16, 17] {
            let prompt: Vec<usize> = (0..n).map(|i| 3 + (i * 7919 + 13) % 41).collect();
            let mut kv = d.config.new_kv_caches();
            let before = frink_metal::metal_encode_stats().dispatches;
            let batch = d.forward_batch_last(&prompt, 0, &mut kv);
            assert!(frink_metal::metal_encode_stats().dispatches > before);
            let mut kv = d.config.new_kv_caches();
            let mut row = Vec::new();
            for (pos, &tok) in prompt.iter().enumerate() {
                row = d.forward_token(tok, pos, &mut kv);
            }
            let worst = batch
                .iter()
                .zip(&row)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, common::nan_max);
            eprintln!("metal-short {name:>12} {n:>2} tokens: {worst:.2e}");
            if n <= ROWS_MAX && worst > tol(&name, n) {
                bad.push(format!("{name} at {n} tokens: {worst:.2e}"));
            }
        }
    }
    assert!(bad.is_empty(), "{bad:?}");
}
