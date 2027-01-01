//! One file and prompt of libllama's own Metal per row, with its own spread
//! as the limits: what the Metal tests of several architectures hold to.

use super::engine_golden::{cut, greedy_of, median_row, read_golden, worst_rows, STEPS};
use super::{argmax, worst_vs};
use frink_models::Engine;

/// How far libllama's 64 copies with the last bit of every F32 weight moved
/// are from its answer, with tensor units and without: the prompt's row, the
/// worst of the [`STEPS`] rows and the median one. These are the limits
/// themselves, not twice them, and are fixed before Frink runs on the golden.
pub struct MetalCase {
    pub file: &'static str,
    pub tokens: usize,
    pub prompt_row: [f32; 2],
    pub worst_row: [f32; 2],
    pub median_row: [f32; 2],
}

/// llama.cpp's tokens, and its logits within its own spread, on every case:
/// golden `{file}_metal_{tokens}`, with `_simd` where there are no tensor
/// units. `batches` gives the sizes to cut a case's prompt into, a whole run
/// for each. All are measured before any is judged.
pub fn hold_to_libllamas_metal<E: Engine>(
    cases: &[MetalCase],
    load: impl Fn(&str) -> E,
    limit: impl Fn(f32) -> f32,
    batches: impl Fn(&MetalCase) -> Vec<usize>,
) {
    let runs = cases.iter().flat_map(|case| {
        let name = format!("{}_metal_{}", case.file, case.tokens);
        let batches = batches(case).into_iter();
        batches.map(move |rows| (name.clone(), case, rows))
    });
    hold(runs, load, limit);
}

/// The same of prompts cut into batches of so many tokens, each against what
/// libllama answers to those batches: golden `{file}_metal_{tokens}_by_{rows}`.
/// ggml-metal takes other kernels for a few rows, so that its own answer to
/// the pieces can be further from its answer to the whole than its spread.
pub fn hold_pieces_to_libllamas_metal<E: Engine>(
    cases: &[(usize, MetalCase)],
    load: impl Fn(&str) -> E,
    limit: impl Fn(f32) -> f32,
) {
    let runs = cases.iter().map(|(rows, case)| {
        let name = format!("{}_metal_{}_by_{rows}", case.file, case.tokens);
        (name, case, *rows)
    });
    hold(runs, load, limit);
}

/// Each golden, without its `_simd`, its case and the size of a batch.
fn hold<'a, E: Engine>(
    runs: impl Iterator<Item = (String, &'a MetalCase, usize)>,
    load: impl Fn(&str) -> E,
    limit: impl Fn(f32) -> f32,
) {
    let simd = usize::from(!frink_metal::gemm_on_tensor_units());
    let mut wrong = Vec::new();
    for (name, case, rows) in runs {
        let engine = load(case.file);
        let name = format!("{name}{}", ["", "_simd"][simd]);
        let g = read_golden(&name);
        assert_eq!(g.prompt.len(), case.tokens, "{name}");
        let limits = [case.prompt_row, case.worst_row, case.median_row].map(|l| limit(l[simd]));
        let got = greedy_of(&name, &engine, &g.prompt, &cut(&g.prompt, rows), STEPS);
        let far = [
            worst_vs(&got[0], &g.logits[0]),
            worst_rows(&got, &g.logits),
            median_row(&got, &g.logits, &name),
        ];
        let tokens: Vec<usize> = got.iter().map(|r| argmax(r)).collect();
        let shown = [far, limits].map(|f| f.map(|x| format!("{x:.1e}")).join(" "));
        let line = format!(
            "{name} by {rows}: prompt, worst, median row {}",
            shown.join(" of ")
        );
        eprintln!("{line}, tokens {}", tokens == g.tokens);
        if tokens != g.tokens || far.iter().zip(limits).any(|(f, l)| f.is_nan() || *f >= l) {
            wrong.push(line);
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The prompt whole.
pub fn whole(case: &MetalCase) -> Vec<usize> {
    vec![case.tokens]
}

/// The prompt whole, and one of 40 tokens as two batches of 20 as well. For
/// files on which that is the same answer in libllama: with routed experts it
/// need not be, as ggml-metal has a batched product for them from 32 rows.
pub fn whole_and_40_by_20(case: &MetalCase) -> Vec<usize> {
    match case.tokens {
        40 => vec![40, 20],
        n => vec![n],
    }
}
