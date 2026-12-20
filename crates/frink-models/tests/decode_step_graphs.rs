//! DECODE checked against llama.cpp, step by step: a greedy 32-token
//! generation whose every distribution is libllama's own.
//!
//! # The hole this closes
//!
//! Every other golden in this directory is the logit vector at the LAST
//! position of a six-token prompt. `assert_all_three_paths_match` does
//! drive `forward_token` over that prompt, but six positions is all it
//! ever sees, so a decode-side defect that only shows past position 5 --
//! a KV push skipped once the cache grows, a RoPE position off by one in
//! the single-token body, a window evicted one row early, a recurrent
//! state not carried -- is invisible to all of them, and to `frink
//! parity`, which reads one token and that token is prefill.
//!
//! That is not hypothetical. A Metal device-attention change once made a
//! hybrid model generate FLUENT NONSENSE while parity stayed MATCH; a
//! greedy 100-token generation against the same build with the device
//! path off is what caught it. This suite is that comparison, against
//! the reference rather than against frink itself.
//!
//! # Where the numbers come from
//!
//! `fixtures/decode_steps/<name>.txt` is llama.cpp's greedy decode of
//! the same `GRAPH_PROMPT` every other golden uses: the prompt as ONE
//! batch, then each argmax fed back as its OWN one-token `llama_decode`,
//! so libllama's single-token graph answers every step after the first.
//! F32 KV and flash attention off, as for every golden here.
//!
//! ```text
//! clang++ -std=c++17 -O2 scripts/gptoss_reference_logits.cpp \
//!     -I$LLAMA/include -I$LLAMA/ggml/include \
//!     -L$LLAMA/build/bin -lllama -Wl,-rpath,$LLAMA/build/bin -o /tmp/ref_logits
//! REF_DECODE_STEPS=32 /tmp/ref_logits \
//!     crates/frink-models/tests/fixtures/<name>_tiny.gguf 3 7 11 19 23 5 \
//!     > crates/frink-models/tests/fixtures/decode_steps/<name>.txt
//! ```
//!
//! Generated against `libllama.0.4.1` built from `.scratch/llama.cpp` at
//! `5b59b83`, except `lfm3` and `bienenelfe1` (then `kolibri1`), whose graphs landed after
//! that pin and were generated against a `libllama` built at `604cc430`
//! (and are CI's answer since, `tools/oracle/goldens.tsv`), and
//! `qwen35_fused`, whose fused tensors only `ee467158` reads; for every fixture
//! below the non-decode output is byte-identical to the last-position
//! golden already committed for it.
//!
//! # What is covered
//!
//! Nine fixtures, chosen for where decode can part from prefill: two
//! plain dense GQA graphs (`mistral3`, `glm4`), three sliding windows of 3
//! (`cohere2` dense, `smallthinker_swa2` and `bienenelfe1` MoE) so 32 steps cross the
//! window ten times over, two hybrids whose recurrent state is a
//! reduction over the whole prefix (`qwen35`'s gated delta net,
//! `granitehybrid`'s Mamba-2), and one whose state is a window of its
//! inputs beside a window of 3 on its sliding layers (`lfm3`'s short
//! convolution), and `qwen35` again over the fused projections a newer
//! converter writes (`qwen35_fused`, #705). Four decode bodies: prefill then the CPU
//! row body (`forward_token`), the row body from position 0, the paged
//! body (`forward_token_paged`), and continuous batching
//! (`forward_multi_seq`) with two sequences at DIFFERENT positions in
//! every batch.
//!
//! Each body free-runs on its own argmax, so a wrong token is reported
//! at the step it happens and every later step inherits it. The
//! goldens' top-1 margins are pinned well above the tolerance
//! (`every_golden_has_a_decisive_argmax`), so a token mismatch is never
//! numeric drift flipping a near tie.
//!
//! `decode_equals_prefill_over_the_generated_sequence` needs no
//! reference: decoding token by token must give what prefilling the
//! whole sequence gives at every position. It runs over more fixtures
//! than the goldens, because it costs nothing to add one.
//!
//! The Metal half is `metal_decode_matches_cpu_and_llama_cpp`
//! (`--features metal -- --ignored`).

mod common;
use common::{argmax, graph_fixture_path, load_graph_fixture, GRAPH_TOL};
use frink_core::cache::PagedKvCache;
use frink_models::Decoder;

/// Greedy steps per golden. 6 + 32 = 38 positions, inside every
/// fixture's `context_length` of 64.
const STEPS: usize = 32;

/// The two hybrids' line. Measured worst over 32 steps and four bodies:
/// 8.0e-5 (`qwen35`; 7.2e-5 since its host prefill steps the delta rule
/// per row, #674), 8.6e-5 (`granitehybrid`), against ~2e-6 at the
/// first step. It is NOT a trend: the per-step worst is spiky and
/// non-monotone (`qwen35` 5.6e-5 at step 12, back to 5.0e-6 at 13), as
/// float32 reduction order amplified through a state that is a
/// reduction over the whole prefix is, and the reference has the same
/// noise in itself -- libllama's own PREFILL of the 37-token sequence
/// differs from its own decode by 1.3e-5 (`qwen35`) and 7.2e-6
/// (`granitehybrid`), measured, where `mistral3`'s differs by 1.5e-7.
/// (That is the `5b59b83` build these goldens come from. At `604cc430`
/// libllama's CPU prefill runs the fused per-token delta rule, so
/// `qwen35`'s differs by 0, and `granitehybrid`'s by 3.3e-5; frink's
/// `qwen35` decode is within 6.9e-5 of that build's, every step.)
/// frink's decode and prefill agree to `GRAPH_TOL` on both
/// (`decode_equals_prefill_over_the_generated_sequence`). 2e-4 is 2.5x
/// the measured worst and three orders under the decode sabotages.
const RECURRENT_DECODE_TOL: f32 = 2e-4;

/// The decode goldens and the line each is held to. The four attention
/// rows sit at `GRAPH_TOL` in their last-position suites and stay there
/// for all 32 steps (worst 1.2e-6); the per-body numbers are in
/// `report_decode_agreement`.
const GOLDENS: &[(&str, f32)] = &[
    ("mistral3", GRAPH_TOL),
    ("glm4", GRAPH_TOL),
    ("cohere2", GRAPH_TOL),
    ("smallthinker_swa2", GRAPH_TOL),
    ("qwen35", RECURRENT_DECODE_TOL),
    ("granitehybrid", RECURRENT_DECODE_TOL),
    // Generated against `libllama` built from llama.cpp at `604cc430`,
    // the first golden here past the `5b59b83` build. A short-conv
    // hybrid with a window of 3 on two of its three attention layers,
    // so 32 steps cross both the conv history and the window.
    ("lfm3", GRAPH_TOL),
    // `604cc430` too. A sliding window of 3 on three of four layers and
    // the router that ranks `logits + exp_probs_b` before the sigmoid
    // (`bienenelfe1.cpp:138`, `kolibri1.cpp` until `752103e9` renamed
    // it), so every step routes on the rule.
    ("bienenelfe1", GRAPH_TOL),
    // `ee467158`: the window array with a file-given RoPE mask, sinks,
    // a leading dense layer and a shared expert (`crate::models::flint`).
    ("flint", GRAPH_TOL),
    // `ee467158`: the depth-scaled residual, the power-form temperature on
    // the NoPE layers and the biased attention gate (`crate::models::beam`).
    ("beam", GRAPH_TOL),
    // `ee467158`: the latent MoE every second layer, NoPE full layers
    // and sandwich norms (`crate::models::maion_coder`).
    ("maion_coder", GRAPH_TOL),
    // `ee467158`: the per-channel residual, the latent experts normed on
    // both sides, the head norm and the weight-first post-FFN norm
    // (`crate::models::muse_spark`).
    ("muse_spark", GRAPH_TOL),
    // `ee467158`: the grouped RMS norm, the base-2 softplus gate and the
    // value experts (`crate::models::k2_horizon`).
    ("k2_horizon", GRAPH_TOL),
    // `752103e9`: `qwen3`'s graph under a per-layer window of 3, the
    // sliding layers at their own RoPE base (`crate::models::aion`).
    ("aion", GRAPH_TOL),
    // `ee467158`: the per-token adapter switch, its router layer's own
    // cache past the last block and the seven switched LoRA deltas
    // (`crate::models::granite_switch`).
    ("granite_switch", GRAPH_TOL),
    // `752103e9`: the per-element sigmoid attention gate, a leading dense
    // layer, `exp_probs_b` and a shared expert under sigmoid routing from
    // no gating key (`crate::models::minicpm5_moe`).
    ("minicpm5_moe", GRAPH_TOL),
    // `752103e9`: the value residual on every layer, a per-layer clamped
    // SwiGLU, the per-element gate and NoPE full layers under a window of
    // 3 (`crate::models::ricursive`).
    ("ricursive", GRAPH_TOL),
    // `752103e9`: `qwen35moe`'s hybrid with a per-layer expert width, the
    // layout from a REQUIRED interval and a shared expert
    // (`crate::models::clover_moe`).
    ("clover_moe", RECURRENT_DECODE_TOL),
    // `752103e9`: the stream scaled per channel, each expert normed by its
    // own row, NoPE full layers under a window of 3
    // (`crate::models::ergo`).
    ("ergo", GRAPH_TOL),
    // `752103e9`: the attention input and residual mixed from earlier
    // layers' inputs, gated value-embedding rows in V, exclusive
    // self-attention and the sigmoid logit cap (`crate::models::limite`).
    ("limite", GRAPH_TOL),
    // `752103e9`: sliding layers at a second, narrower head width with
    // per-layer KV head counts, a partial sliding rotary, NoPE and
    // rotating full layers from the file's mask, a window of 3 and
    // sandwich norms (`crate::models::domynedge`).
    ("domynedge", GRAPH_TOL),
    // `752103e9`: Qwen2's layers under M-RoPE on text positions, with no
    // band on the fourth stream and with band 4 there, unrotated
    // (`crate::mrope`, `crate::models::qwen2vl`).
    ("qwen2vl_text", GRAPH_TOL),
    ("qwen2vl_sections", GRAPH_TOL),
    // `752103e9`: Qwen3's layers under interleaved M-RoPE, two deepstack
    // layers deep with zero slices for a text prompt, with no band on
    // the fourth stream and with band 4 there (`crate::models::qwen3vl`).
    ("qwen3vl_text", GRAPH_TOL),
    ("qwen3vl_sections", GRAPH_TOL),
    // `ee467158` (#705): `qwen35` with the fused `attn_qkv_gate` and
    // `ssm_beta_alpha` the converter writes from that pin on. libllama
    // answers it with `qwen35`'s bytes; this row holds frink's decode
    // over the fused spelling to that answer.
    ("qwen35_fused", RECURRENT_DECODE_TOL),
];

/// Paged block size. Does not divide the six-token prompt, so the
/// first decode step lands mid-block and later ones cross boundaries.
const BLOCK: usize = 4;

struct DecodeGolden {
    prompt: Vec<usize>,
    tokens: Vec<usize>,
    logits: Vec<Vec<f32>>,
}

fn read_golden(name: &str) -> DecodeGolden {
    let path = format!(
        "{}/tests/fixtures/decode_steps/{name}.txt",
        env!("CARGO_MANIFEST_DIR")
    );
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut prompt = None;
    let mut tokens = None;
    let mut logits = Vec::new();
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let mut words = line.split_whitespace();
        let tag = words.next().unwrap_or_default();
        match tag {
            "prompt" => prompt = Some(words.map(|w| w.parse().unwrap()).collect()),
            "tokens" => tokens = Some(words.map(|w| w.parse().unwrap()).collect()),
            "logits" => logits.push(words.map(|w| w.parse().unwrap()).collect()),
            other => panic!("{path}: unknown line tag {other:?}"),
        }
    }
    let golden = DecodeGolden {
        prompt: prompt.unwrap_or_else(|| panic!("{path}: no prompt line")),
        tokens: tokens.unwrap_or_else(|| panic!("{path}: no tokens line")),
        logits,
    };
    assert_eq!(golden.tokens.len(), STEPS, "{path}: token count");
    assert_eq!(golden.logits.len(), STEPS, "{path}: logit row count");
    assert_eq!(golden.prompt, common::GRAPH_PROMPT, "{path}: prompt");
    golden
}

/// One decode body, free-running for [`STEPS`] greedy steps. Row `i` is
/// the distribution the body's `i`-th token is the argmax of.
type Body = fn(&Decoder, &[usize]) -> Vec<Vec<f32>>;

const BODIES: &[(&str, Body)] = &[
    ("prefill + forward_token", prefill_then_row),
    ("forward_token from position 0", row_only),
    ("forward_token_paged", paged),
    ("forward_multi_seq, two sequences", multi_seq),
];

/// The serving shape: one batched prefill, then the row body.
fn prefill_then_row(d: &Decoder, prompt: &[usize]) -> Vec<Vec<f32>> {
    let mut kv = d.config.new_kv_caches();
    let mut logits = d.forward_batch_last(prompt, 0, &mut kv);
    let mut out = Vec::with_capacity(STEPS);
    for pos in prompt.len()..prompt.len() + STEPS {
        let next = argmax(&logits);
        out.push(std::mem::take(&mut logits));
        if out.len() < STEPS {
            logits = d.forward_token(next, pos, &mut kv);
        }
    }
    out
}

/// The row body for every position, prompt included: no batched kernel
/// anywhere in the run.
fn row_only(d: &Decoder, prompt: &[usize]) -> Vec<Vec<f32>> {
    let mut kv = d.config.new_kv_caches();
    let mut logits = Vec::new();
    for (pos, &tok) in prompt.iter().enumerate() {
        logits = d.forward_token(tok, pos, &mut kv);
    }
    let mut out = Vec::with_capacity(STEPS);
    for pos in prompt.len()..prompt.len() + STEPS {
        let next = argmax(&logits);
        out.push(std::mem::take(&mut logits));
        if out.len() < STEPS {
            logits = d.forward_token(next, pos, &mut kv);
        }
    }
    out
}

/// Paged prefill, then the paged row body.
fn paged(d: &Decoder, prompt: &[usize]) -> Vec<Vec<f32>> {
    let blocks = (prompt.len() + STEPS).div_ceil(BLOCK) + 2;
    let store = d.config.new_paged_kv(BLOCK, blocks);
    let mut kv: Vec<PagedKvCache> = (0..d.config.kv_layer_count())
        .map(|_| PagedKvCache::new())
        .collect();
    let mut logits = d
        .forward_batch_last_paged(prompt, 0, &mut kv, &store)
        .expect("store sized for the whole run");
    let mut out = Vec::with_capacity(STEPS);
    for pos in prompt.len()..prompt.len() + STEPS {
        let next = argmax(&logits);
        out.push(std::mem::take(&mut logits));
        if out.len() < STEPS {
            logits = d
                .forward_token_paged(next, pos, &mut kv, &store)
                .expect("store sized for the whole run");
        }
    }
    out
}

/// How many steps the second sequence starts behind the first.
const LAG: usize = 3;

/// How far a row run alone may be from the same row in a batch of `n`,
/// where `one_kernel` is the line on a host whose ggml has one F32 kernel
/// for both.
///
/// Where ggml has `tinyBLAS` the two are different sums
/// (`frink_core::ggml_f32::takes_sgemm`, #918), and these fixtures amplify
/// that last bit. libllama does the same: on an ARM build with `tinyBLAS`
/// its own 32-step decode is up to 1.7e-4 from its own prefill of the same
/// tokens (`qwen3next`, step 4), and on one without it all but the Mamba
/// fixtures are at 0. Frink's worst under x86's rule is 1.8e-4, at that
/// same step.
fn row_against_batch_tol(n: usize, one_kernel: f32) -> f32 {
    if frink_core::ggml_f32::takes_sgemm(4, n, 4) {
        3e-4
    } else {
        one_kernel
    }
}

/// Fixtures whose decode is further than [`GRAPH_TOL`] from their prefill
/// on arm64, with their line. ggml's state-space scan there rounds a
/// batch's first token apart from its later ones (`frink_core::mamba2`,
/// #945), so a decode is not its prefill in libllama either: over these
/// 32 steps and on an M5 Max, its own gap on `granitehybrid` is 9.7e-5 and
/// frink's 5.5e-5. On `mamba2`, which has no attention beside the scan,
/// the two gaps are one number, 6.258e-6 at step 25.
const SCAN_GAPS: [(&str, f32); 1] = [("granitehybrid", 1e-4)];

/// Continuous batching: the same generation twice in one batch, the
/// second sequence admitted [`LAG`] steps late, so every batch holds two
/// rows at DIFFERENT positions with caches of different lengths. Both
/// must reproduce the golden; the first one's rows are returned, and the
/// second's are checked against them here, bit for bit where ggml has one
/// kernel for a row and a batch ([`row_against_batch_tol`]), because
/// batching independent sequences is a scheduling detail, not a math
/// change (`forward_multi_seq`'s contract).
fn multi_seq(d: &Decoder, prompt: &[usize]) -> Vec<Vec<f32>> {
    let mut kv = [d.config.new_kv_caches(), d.config.new_kv_caches()];
    let mut next: [Option<usize>; 2] = [None, None];
    let mut rows: [Vec<Vec<f32>>; 2] = [Vec::new(), Vec::new()];
    // Sequence 0 is prefilled now; sequence 1 at step LAG.
    let first = d.forward_batch_last(prompt, 0, &mut kv[0]);
    next[0] = Some(argmax(&first));
    rows[0].push(first);
    for step in 1..STEPS + LAG {
        if step == LAG {
            let first = d.forward_batch_last(prompt, 0, &mut kv[1]);
            next[1] = Some(argmax(&first));
            rows[1].push(first);
        }
        let live: Vec<usize> = (0..2)
            .filter(|&s| next[s].is_some() && rows[s].len() < STEPS)
            .collect();
        if live.is_empty() {
            break;
        }
        let tokens: Vec<usize> = live.iter().map(|&s| next[s].unwrap()).collect();
        let positions: Vec<usize> = live
            .iter()
            .map(|&s| prompt.len() + rows[s].len() - 1)
            .collect();
        // `forward_multi_seq` takes one cache set per row of the batch.
        let mut batch_kv: Vec<_> = live.iter().map(|&s| std::mem::take(&mut kv[s])).collect();
        let out = d.forward_multi_seq(&tokens, &positions, &mut batch_kv);
        for ((&s, caches), logits) in live.iter().zip(batch_kv).zip(out) {
            kv[s] = caches;
            next[s] = Some(argmax(&logits));
            rows[s].push(logits);
        }
    }
    assert_eq!(rows[1].len(), STEPS, "the lagged sequence did not finish");
    // A step runs alone while the other sequence waits or has finished.
    let tol = row_against_batch_tol(2, 0.0);
    for (i, (a, b)) in rows[0].iter().zip(&rows[1]).enumerate() {
        let worst = common::worst_vs(a, b);
        assert!(
            worst <= tol,
            "multi-seq: step {i} differs by {worst:.3e} > {tol:.0e} between the two sequences"
        );
    }
    let [rows0, _] = rows;
    rows0
}

/// The first step at which `got` parts from `want`, or `None`: the
/// token first, because a wrong token is the defect a reader cares
/// about, then the whole distribution at `tol`.
///
/// Returns rather than panics so a test can report EVERY fixture and
/// body that diverges, not only the first one it reached: which bodies
/// a defect reaches is most of the diagnosis.
fn first_divergence(
    got: &[Vec<f32>],
    want: &[Vec<f32>],
    want_tokens: Option<&[usize]>,
    tol: f32,
) -> Option<String> {
    if got.len() != want.len() {
        return Some(format!("{} steps, expected {}", got.len(), want.len()));
    }
    for (i, (row, w)) in got.iter().zip(want).enumerate() {
        let pos = common::GRAPH_PROMPT.len() + i;
        if let Some(tokens) = want_tokens {
            let picked = argmax(row);
            if picked != tokens[i] {
                return Some(format!(
                    "step {i} (position {pos}): picked token {picked}, expected {}",
                    tokens[i]
                ));
            }
        }
        let worst = common::worst_vs(row, w);
        if worst.is_nan() || worst > tol {
            return Some(format!(
                "step {i} (position {pos}): max logit delta {worst:.3e} > {tol:.0e}"
            ));
        }
    }
    None
}

/// The step with the largest delta, and that delta. A NaN is the worst
/// there is, so it wins.
fn worst_step(per_step: &[f32]) -> (usize, f32) {
    per_step
        .iter()
        .copied()
        .enumerate()
        .fold((0, 0f32), |(bi, bw), (i, w)| {
            if w.is_nan() || (!bw.is_nan() && w > bw) {
                (i, w)
            } else {
                (bi, bw)
            }
        })
}

fn worst_over_steps(got: &[Vec<f32>], golden: &DecodeGolden) -> f32 {
    got.iter()
        .zip(&golden.logits)
        .map(|(a, b)| common::worst_vs(a, b))
        .fold(0f32, f32::max)
}

#[test]
fn greedy_decode_matches_llama_cpp_on_every_body() {
    let mut failures = Vec::new();
    for &(name, tol) in GOLDENS {
        let golden = read_golden(name);
        let d = load_graph_fixture(name);
        for &(body, run) in BODIES {
            let got = run(&d, &golden.prompt);
            if let Some(why) = first_divergence(&got, &golden.logits, Some(&golden.tokens), tol) {
                failures.push(format!("{name} / {body}: {why}"));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "greedy decode parted from llama.cpp's:\n  {}",
        failures.join("\n  ")
    );
}

/// The token assertion above is only sound if a tolerance-sized error
/// cannot flip an argmax. Every golden's top-1 must lead its runner-up
/// by far more than its tolerance at every step; a fixture whose
/// generation wanders into a near tie is the wrong fixture for a token
/// check, and this says so instead of letting the suite flake.
#[test]
fn every_golden_has_a_decisive_argmax() {
    for &(name, tol) in GOLDENS {
        let golden = read_golden(name);
        for (i, row) in golden.logits.iter().enumerate() {
            let top = argmax(row);
            assert_eq!(
                top, golden.tokens[i],
                "{name}: step {i}'s token is not its argmax"
            );
            let runner_up = row
                .iter()
                .enumerate()
                .filter(|&(t, _)| t != top)
                .map(|(_, &v)| v)
                .fold(f32::NEG_INFINITY, f32::max);
            let margin = row[top] - runner_up;
            assert!(
                margin > 10.0 * tol,
                "{name}: step {i}'s top-1 margin is {margin}, too close for a token check"
            );
        }
    }
}

/// The worst logit delta per fixture and body, over all 32 steps.
/// `cargo test --test decode_step_graphs report -- --nocapture`.
#[test]
fn report_decode_agreement() {
    for &(name, _) in GOLDENS {
        let golden = read_golden(name);
        let d = load_graph_fixture(name);
        for &(body, run) in BODIES {
            let got = run(&d, &golden.prompt);
            eprintln!(
                "{name:>18} / {body:<34} worst |frink - llama.cpp| over {STEPS} steps = {:.3e}",
                worst_over_steps(&got, &golden)
            );
        }
    }
}

/// Fixtures the self-consistency check runs on beyond the goldens: a
/// cross-section of the norm, residual, attention and FFN seams, each
/// one more place a decode body could drift from the batched one.
const CONSISTENCY_EXTRA: &[&str] = &[
    "mellum",
    "laguna_swa",
    "gptoss",
    "qwen3moe",
    "qwen3next",
    "granite",
    "gemma",
    "exaone4",
    "olmo2",
    "lfm2",
    "mamba2",
    "jamba",
    "falcon_h1",
    "nemotron_h",
    "deci",
    "llama4",
    "llama4_pattern",
    "llama4_noswa",
    "llama4_noswa_128e",
];

/// No reference needed: the row body decoding one token at a time must
/// agree with ONE batched prefill over the prompt plus everything it
/// generated, at every generated position. A KV-cache or state defect
/// on any fixture shows here whether or not it has a decode golden.
///
/// Every fixture's per-step worst is printed (`--nocapture`), so a run
/// on a new host is the measurement. The two gated delta-net fixtures
/// sit at or under 7.2e-7 on macOS and AArch64 Linux since a host prefill
/// steps the delta rule per row, as ggml's CPU kernel does; when it ran
/// the chunked rule they sat at 1.6e-5 and 2.1e-5 (macOS) and
/// `qwen3next` missed this line at 3.3e-5 on AArch64 Linux (#674).
#[test]
fn decode_equals_prefill_over_the_generated_sequence() {
    let goldens = GOLDENS.iter().map(|&(name, _)| name);
    let mut failures = Vec::new();
    let tol = row_against_batch_tol(common::GRAPH_PROMPT.len(), GRAPH_TOL);
    for name in goldens.chain(CONSISTENCY_EXTRA.iter().copied()) {
        assert!(
            std::path::Path::new(&graph_fixture_path(name)).exists(),
            "{name}: fixture missing"
        );
        let d = load_graph_fixture(name);
        let gap = SCAN_GAPS.iter().find(|(n, _)| *n == name);
        let tol = match gap {
            Some((_, line)) if cfg!(target_arch = "aarch64") => tol.max(*line),
            _ => tol,
        };
        let prompt = common::GRAPH_PROMPT;
        let decoded = row_only(&d, &prompt);
        let mut sequence = prompt.to_vec();
        sequence.extend(decoded.iter().take(STEPS - 1).map(|row| argmax(row)));
        let mut kv = d.config.new_kv_caches();
        let prefilled = d.forward_batch(&sequence, 0, &mut kv);
        assert_eq!(prefilled.len(), sequence.len(), "{name}: prefill row count");
        // Row `i` of the decode is the distribution at position
        // `prompt.len() - 1 + i`.
        let want = &prefilled[prompt.len() - 1..];
        // Every step's max |decode - prefill|, printed whether or not it
        // fails, so a run with `--nocapture` on a new host is the
        // measurement (#674).
        let per_step: Vec<f32> = decoded
            .iter()
            .zip(want)
            .map(|(a, b)| common::worst_vs(a, b))
            .collect();
        let (at, worst) = worst_step(&per_step);
        eprintln!(
            "{name:>18}: worst |decode - prefill| {worst:.3e} at step {at} (position {})",
            prompt.len() + at
        );
        if let Some(why) = first_divergence(&decoded, want, None, tol) {
            failures.push(format!(
                "{name}: {why}; per step [{}]",
                per_step
                    .iter()
                    .map(|d| format!("{d:.2e}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "token-by-token decode parted from one prefill over the same sequence:\n  {}",
        failures.join("\n  ")
    );
}

/// A position's logits do not depend on how many tokens follow it in the
/// batch. From 32 tokens the host runs a routed layer expert by expert
/// (`moe_ffn_batch`), with ggml's `vec_dot` for an F32 expert where the
/// row body ran another dot: `qwen3next` sat 3.4e-5 from its decode on
/// x86 at one position of a 37-token batch, 4.8e-7 in one of 24. The rows
/// are equal, not close (#885).
#[test]
fn a_longer_batch_leaves_the_rows_before_it_alone() {
    const SHORT: usize = 31;
    let sequence: Vec<usize> = (0..40).map(|i| 3 + (i * 7919 + 13) % 29).collect();
    for name in ["qwen3next", "qwen3moe", "bienenelfe1"] {
        let d = load_graph_fixture(name);
        let run = |n: usize| d.forward_batch(&sequence[..n], 0, &mut d.config.new_kv_caches());
        let (short, long) = (run(SHORT), run(sequence.len()));
        for (i, (a, b)) in short.iter().zip(&long).enumerate() {
            assert_eq!(a, b, "{name}: position {i}");
        }
    }
}

/// The Metal golden mode's decode half: EVERY graph fixture, 32 greedy
/// steps on Metal against the same steps on the CPU, and against
/// llama.cpp for the fixtures that have a decode golden.
///
/// Metal is decided once per process, so the CPU half runs in a CHILD
/// of this test binary pinned to the host, and hands its rows back in
/// the golden format; this process is pinned to Metal.
///
/// # The criterion, and why it means something on a GPU
///
/// A device kernel accumulates in its own order and the prefill GEMM
/// rounds its activations to f16 the way llama.cpp's Metal `mul_mm`
/// does, so bit-equality is not the claim. The claim is two things:
///
/// - every step's logits within [`metal::METAL_DECODE_TOL`] of the
///   CPU's, a bound read off the measured distribution (its doc says
///   which part of it is explained, and how);
/// - the SAME greedy tokens. A token may differ only where the CPU's own
///   top-1 lead over the token Metal picked is under twice the bound,
///   which is exactly the flip a bound-sized error can cause. That is
///   reported as a near tie and ends the comparison for that fixture,
///   since every later step decodes a different sequence. A flip with a
///   lead wider than that is a failure: the bound held and the token
///   still moved, so something other than rounding changed.
///
/// `FRINK_GOLDEN_BACKEND=metal cargo test -p frink-models --features metal --test decode_step_graphs -- --ignored --nocapture`
#[test]
#[ignore = "needs Apple Metal GPU"]
fn metal_decode_matches_cpu_and_llama_cpp() {
    if cpu_child() {
        return;
    }
    #[cfg(not(feature = "metal"))]
    eprintln!("skip: built without --features metal");
    #[cfg(feature = "metal")]
    metal::run();
}

/// Prompts of 2 to 17 tokens as one Metal batch against the same tokens
/// one at a time, on every quantized `llama` fixture (#902).
#[test]
#[ignore = "needs Apple Metal GPU"]
fn metal_short_prompts_match_the_row_body() {
    if cpu_child() {
        return;
    }
    #[cfg(not(feature = "metal"))]
    eprintln!("skip: built without --features metal");
    #[cfg(feature = "metal")]
    metal::short_prompts();
}

/// The CPU child of a device gate: when this process was spawned for
/// one fixture, print that fixture's host rows and answer `true`.
fn cpu_child() -> bool {
    let Ok(name) = std::env::var("FRINK_DECODE_STEP_CHILD") else {
        return false;
    };
    common::pin_backend(common::Backend::Cpu);
    let mut d = match common::try_load_graph_fixture(&name) {
        Ok(d) => d,
        Err(why) => {
            println!("FRINK-ROWS refused {why}");
            return true;
        }
    };
    // The Vulkan gate compares f16 KV with f16 KV (`device_gate`).
    if std::env::var("FRINK_DECODE_STEP_KV").as_deref() == Ok("f16") {
        d.config.set_run_attention(
            frink_core::kv_store::KvDtype::F16.into(),
            Default::default(),
        );
    }
    if let Some(cap) = std::env::var("FRINK_DECODE_STEP_SOFTCAP")
        .ok()
        .filter(|cap| !cap.is_empty())
    {
        d.config.attn_logit_softcap = Some(cap.parse().expect("test softcap"));
    }
    if let Ok(width) = std::env::var("FRINK_DECODE_STEP_CHUNK") {
        d.config.sliding_window = Some(width.parse().expect("test chunk width"));
        d.config.swa_layers = frink_models::swa_layers::SwaLayers::All;
        d.config.swa_chunked = true;
    }
    let rows = prefill_then_row(&d, &common::GRAPH_PROMPT);
    for row in rows {
        let vals: Vec<String> = row.iter().map(|v| format!("{v:e}")).collect();
        println!("FRINK-ROWS logits {}", vals.join(" "));
    }
    true
}

#[cfg(any(feature = "metal", feature = "vulkan"))]
#[path = "decode_step_graphs/device_gate.rs"]
mod device_gate;

/// The Vulkan decode gate: every graph fixture, 32 greedy steps on
/// Vulkan against the CPU child and against llama.cpp's decode goldens,
/// by the Metal gate's rules (`device_gate`). It needs a Vulkan device,
/// and with none it skips through `frink_vulkan::skipped`, which CI's
/// lavapipe job turns red. It pins its process to Vulkan, so it is
/// ignored in a plain run, where the other tests pin the CPU, and CI's
/// lavapipe job runs it alone:
///
/// `FRINK_VULKAN=1 FRINK_REQUIRE_VULKAN=1 cargo test --release -p frink-models --features vulkan --test decode_step_graphs -- --ignored --exact vulkan_decode_matches_cpu_and_llama_cpp --nocapture`
#[test]
#[ignore = "pins the process to Vulkan; run alone with --ignored --exact"]
fn vulkan_decode_matches_cpu_and_llama_cpp() {
    if cpu_child() {
        return;
    }
    #[cfg(not(feature = "vulkan"))]
    eprintln!("skip: built without --features vulkan");
    #[cfg(feature = "vulkan")]
    vulkan::run();
}

#[cfg(feature = "vulkan")]
#[path = "decode_step_graphs/vulkan.rs"]
mod vulkan;

#[cfg(feature = "metal")]
mod metal {
    use super::*;

    /// The worst |Metal - CPU| logit delta any step may show, over a
    /// 32-step greedy decode from the serving shape (Metal prefill, then
    /// the Metal row body).
    ///
    /// Read off the distribution (2026-10-28, M2 Pro, 145 fixtures that
    /// reach a kernel): min 2.4e-7, p50 6.8e-4, p90 4.7e-2, then a
    /// CONTINUOUS tail to 1.33e-1 (`minimax_01_fused_qkv`), then nothing
    /// until 4.7e-1, where the fixtures in [`KNOWN_METAL_DIVERGENCES`]
    /// start and run to 7.5. Re-read after #630 (2026-11-13, M5 Max,
    /// 163 fixtures): p50 5.8e-4, p90 9.1e-3, max still 1.33e-1 on the
    /// same fixture, with the 21 fixed rows inside it.
    ///
    /// The continuous part is explained, and by the same choices
    /// llama.cpp's own Metal backend makes: the prefill GEMM
    /// (`mul_mm`) stages BOTH operands as `half` in threadgroup memory
    /// (`simdgroup_half8x8`, f32 accumulate), and the Metal KV store is
    /// f16, where the CPU and every golden here keep f32. Measured in
    /// isolation on the last-position goldens: Metal decode from
    /// position 0 sits at ~1e-6 on f32 KV-free paths, a Metal prefill
    /// at p50 6.4e-4 / max 6.4e-2. Its largest members are recurrent
    /// states (`minimax_01`'s lightning attention, `lora_base`'s deep
    /// stack) carrying that rounding across 32 steps. Switching the
    /// fused attention off leaves the tail where it is, so it is the
    /// GEMM's rounding and not the attention kernel's.
    ///
    /// 0.2 is 1.5x the continuous part's worst and 2.4x under the first
    /// divergence: it absorbs rounding, and nothing it absorbs is a
    /// fixture computing something else.
    pub const METAL_DECODE_TOL: f32 = 0.2;

    /// Fixtures whose Metal decode is NOT within rounding of the CPU's,
    /// each with what was measured. The suite fails if this set and the
    /// measured one differ in EITHER direction, so a fix has to remove
    /// its row and a new divergence cannot hide among the old ones.
    ///
    /// `hrm_text` is the row here, and it is not a Metal fault. Its decode
    /// runs on the host (8 dispatches, all in the prefill GEMMs), and the
    /// model amplifies rounding: the CPU alone, with an f16 KV cache
    /// against its own f32 one, is 6.3e-2 apart at the prefill, past 0.2
    /// by step 4, and parts at step 8 (measured 2026-11-13, M5 Max).
    /// The half-staged prefill GEMM is the same size of perturbation.
    ///
    /// `qwen35_q8` and `qwen35_fused_q8` are not rows: 1.5e-2 from the
    /// CPU child here (measured 2026-12-03, M5 Max), which runs the f32
    /// dequant dot as ggml-metal does. Against llama.cpp's CPU they read
    /// WRONG in `frink parity` (KL 7.2e-2 on the oracle's prompt), and
    /// so does llama.cpp's own Metal build, by the same 7.2e-2: ggml-cpu
    /// quantizes a Q8_0 matmul's activations, ggml-metal does not, and
    /// the delta-net recurrence amplifies the difference. frink's Metal
    /// path is KL 1.8e-6 from llama.cpp's Metal one (#714; the command
    /// is in `docs/CLI.md`, "A Metal run is judged against a Metal
    /// reference").
    ///
    /// The 22 rows #630 found had three causes, fixed there: a Metal
    /// prefill left placeholder rows in the host KV that a host decode
    /// layer then read, or that a device-KV rebuild uploaded (`olmo*`,
    /// `orion`, `stablelm*`, `exaone4*`, `smollm3`, `mellum*`,
    /// `plamo3`); `launch_decode_attn_block` asserted `wo`'s OUTPUT was
    /// the attention width (`bailingmoe`, `ernie4_5_moe`, `glm4moe*`,
    /// `minimax_m2`); and the host-attention device tail skipped the
    /// head-wise output gate (`laguna*`, `step35_noclamp`,
    /// `lfm3_no_post_norm`) and the loop norm (`nanbeige`).
    pub const KNOWN_METAL_DIVERGENCES: &[&str] = &["hrm_text"];

    /// The Metal tests read process-wide counters (dispatches, resident
    /// plane uploads), so one runs at a time.
    static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn alone() -> std::sync::MutexGuard<'static, ()> {
        ONE_AT_A_TIME.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// How far a short batch's logits may be from the row body's. All but
    /// Q4_1's are within 3.4e-5 on an M5 Max, and Q4_1's reach 1.1e-3;
    /// the half-staged GEMM is 3.9e-3 to 3.4e-2 out at 17 tokens.
    ///
    /// Q4_K has its own bound, for a difference ggml-metal has too: its
    /// batched dequant rounds the high nibbles' `d / 16` to half and its
    /// matvec does not, which on this fixture's small scales is 1.5e-2.
    /// The kernel itself is held to 1e-6 in `frink_metal::few_row`.
    fn short_prompt_tol(name: &str) -> f32 {
        match name {
            "llama_q4k" => 2e-2,
            _ => 2e-3,
        }
    }

    /// [`prefill_then_row`], with the resident f32 cache's `(hits,
    /// uploads)` during each row token: `counts[i]` is the token that
    /// produced row `i + 1`.
    fn prefill_then_row_counted(d: &Decoder, prompt: &[usize]) -> (Vec<Vec<f32>>, Vec<(u64, u64)>) {
        let mut kv = d.config.new_kv_caches();
        let mut logits = d.forward_batch_last(prompt, 0, &mut kv);
        let mut out = Vec::with_capacity(STEPS);
        let mut counts = Vec::with_capacity(STEPS);
        for pos in prompt.len()..prompt.len() + STEPS {
            let next = argmax(&logits);
            out.push(std::mem::take(&mut logits));
            if out.len() < STEPS {
                let (h0, u0) = frink_metal::gpu::resident_f32_counts();
                logits = d.forward_token(next, pos, &mut kv);
                let (h1, u1) = frink_metal::gpu::resident_f32_counts();
                counts.push((h1 - h0, u1 - u0));
            }
        }
        (out, counts)
    }

    /// `None` when every decode token from the third on found every f32
    /// plane it bound already resident, else which token uploaded how
    /// many (`tests/common`'s `decode_with_resident_planes` says why).
    fn steady_state_reupload(counts: &[(u64, u64)]) -> Option<String> {
        counts
            .iter()
            .enumerate()
            .skip(2)
            .find(|(_, (_, up))| *up > 0)
            .map(|(i, (_, up))| format!("decode token {} uploaded {up} f32 planes", i + 1))
    }

    /// Every prompt length on both sides of each edge of ggml-metal's
    /// few-row rule (#902), as one batch against the same tokens fed one
    /// at a time. Both sides keep the same f16 KV, so what is left is the
    /// matmul: the few-row kernels and the matvec are f32, and the GEMM,
    /// from 17 rows, rounds both operands to half.
    pub fn short_prompts() {
        let _alone = alone();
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
                    .fold(0f32, f32::max);
                eprintln!("metal-short {name:>12} {n:>2} tokens: {worst:.2e}");
                if n <= frink_metal::few_row::ROWS_MAX && worst > short_prompt_tol(&name) {
                    bad.push(format!("{name} at {n} tokens: {worst:.2e}"));
                }
            }
        }
        assert!(bad.is_empty(), "{bad:?}");
    }

    pub fn run() {
        let _alone = alone();
        if frink_metal::gpu::probe().is_none() {
            eprintln!("skip: no Metal GPU detected");
            return;
        }
        common::pin_backend(common::Backend::Metal);
        // Host lm_head + host argmax: this measures the layer stack, and
        // the rows have to exist to be compared.
        frink_models::set_metal_greedy_argmax(false);
        let mut failures = Vec::new();
        let mut refused = Vec::new();
        let mut on_host = Vec::new();
        let mut spread = Vec::new();
        let mut planes_bound = 0usize;
        for name in common::graph_fixture_names() {
            let Some(cpu) = device_gate::cpu_rows_from_child(
                &name,
                "metal_decode_matches_cpu_and_llama_cpp",
                "f32",
                Default::default(),
            ) else {
                refused.push(name);
                continue;
            };
            assert_eq!(cpu.len(), STEPS, "{name}: CPU child row count");
            let d = common::load_graph_fixture(&name);
            let before = frink_metal::metal_encode_stats().dispatches;
            // A device launch that panics is a finding about one fixture,
            // not a reason to stop measuring the others.
            let run = std::panic::AssertUnwindSafe(|| {
                prefill_then_row_counted(&d, &common::GRAPH_PROMPT)
            });
            let (gpu, counts) = match std::panic::catch_unwind(run) {
                Ok(rows) => rows,
                Err(e) => {
                    let why = e
                        .downcast_ref::<String>()
                        .cloned()
                        .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                        .unwrap_or_default();
                    failures.push((name.clone(), format!("the Metal decode panicked: {why}")));
                    continue;
                }
            };
            let dispatched = frink_metal::metal_encode_stats().dispatches - before;
            if dispatched == 0 {
                // No kernel serves this fixture's storage (an F32 MoE,
                // say): Metal against CPU would be CPU against CPU.
                on_host.push(name);
                continue;
            }
            if let Some(why) = steady_state_reupload(&counts) {
                failures.push((name.clone(), why));
            }
            planes_bound += usize::from(counts.iter().skip(2).any(|(hits, _)| *hits > 0));
            let a = device_gate::agreement(&gpu, &cpu);
            let vs_llama = GOLDENS.iter().find(|(g, _)| *g == name).map(|_| {
                let golden = read_golden(&name);
                (
                    worst_over_steps(&gpu, &golden),
                    first_divergence(&gpu, &golden.logits, Some(&golden.tokens), METAL_DECODE_TOL),
                )
            });
            eprintln!(
                "metal-decode {name:>28}: {dispatched:>6} dispatches, worst |metal - cpu| = \
                 {:.3e} over {} steps{}{}",
                a.worst,
                a.steps,
                a.parted
                    .map(|lead| format!(", PARTED (cpu lead {lead:.3e})"))
                    .unwrap_or_default(),
                vs_llama
                    .as_ref()
                    .map(|(w, _)| format!(", worst |metal - llama.cpp| = {w:.3e}"))
                    .unwrap_or_default(),
            );
            if a.worst.is_nan() || a.worst > METAL_DECODE_TOL {
                failures.push((
                    name.clone(),
                    format!(
                        "worst |metal - cpu| {:.3e} > {METAL_DECODE_TOL:.0e} within {} steps",
                        a.worst, a.steps
                    ),
                ));
            }
            if let Some(lead) = a.parted {
                if lead > 2.0 * METAL_DECODE_TOL {
                    failures.push((
                        name.clone(),
                        format!(
                            "greedy token parted from the CPU's at step {} where the CPU \
                         led by {lead:.3e}, more than a {METAL_DECODE_TOL:.0e} error can flip",
                            a.steps - 1
                        ),
                    ));
                }
            }
            if let Some((_, Some(why))) = vs_llama {
                failures.push((name.clone(), format!("Metal vs llama.cpp: {why}")));
            }
            spread.push((a.worst, name));
        }
        for (name, why) in &failures {
            eprintln!("metal-decode diverges {name}: {why}");
        }
        let diverged: std::collections::BTreeSet<&str> =
            failures.iter().map(|(n, _)| n.as_str()).collect();
        // The distribution the bound is read from: every fixture within
        // rounding. A switch that never reached a kernel would make all
        // of it CPU against CPU, hence the count.
        let mut within: Vec<(f32, &str)> = spread
            .iter()
            .filter(|(_, n)| !diverged.contains(n.as_str()))
            .map(|(w, n)| (*w, n.as_str()))
            .collect();
        within.sort_by(|a, b| a.0.total_cmp(&b.0));
        eprintln!("metal-decode: {planes_bound} fixtures bound resident f32 planes on steady-state tokens");
        assert!(
            planes_bound > 50,
            "only {planes_bound} fixtures bound a resident f32 plane on a steady-state decode \
             token (71 when this was written), so the upload check saw little"
        );
        assert!(
            within.len() > 100,
            "only {} fixtures reached a Metal kernel and agreed; the switch is not live \
             in this process and the comparisons above proved little",
            within.len()
        );
        let q = |p: f64| within[((within.len() - 1) as f64 * p).round() as usize].0;
        eprintln!(
            "metal-decode spread over the {} fixtures within rounding: min {:.3e}, \
             p50 {:.3e}, p90 {:.3e}, p99 {:.3e}, max {:.3e} ({}); {} diverge, {} refused, \
             {} never dispatched: {:?}",
            within.len(),
            q(0.0),
            q(0.5),
            q(0.9),
            q(0.99),
            q(1.0),
            within.last().map(|s| s.1).unwrap_or(""),
            diverged.len(),
            refused.len(),
            on_host.len(),
            on_host
        );
        let known: std::collections::BTreeSet<&str> =
            KNOWN_METAL_DIVERGENCES.iter().copied().collect();
        let new: Vec<_> = diverged.difference(&known).collect();
        let fixed: Vec<_> = known.difference(&diverged).collect();
        assert!(
            new.is_empty() && fixed.is_empty(),
            "Metal decode against the CPU's: NEW divergences {new:?} (see the \
             `metal-decode diverges` lines), and listed ones that now agree {fixed:?} \
             (delete their rows from KNOWN_METAL_DIVERGENCES)"
        );
    }
}
