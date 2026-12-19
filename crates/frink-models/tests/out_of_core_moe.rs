//! A MoE whose expert budget is a fraction of its expert bytes decodes
//! exactly what the fully resident model decodes (issue #406).
//!
//! The committed MoE fixture (`frink_real_moe_test.gguf`) cannot carry
//! this on its own: it has a shared expert, which keeps every routed
//! layer off the Metal top-k launch, so a Metal run of it never puts a
//! streamed expert on the GPU at all. So this writes its own checkpoint
//! per run: a Mixtral-shaped `llama` with 4 layers of 8 routed experts,
//! top-2, no shared expert, every matrix Q4_0, wide enough (128 x 256)
//! that the Metal launches take it.
//!
//! What each budget is checked for, beyond the logits:
//!
//! - the pool really evicted (a run where everything fit would pass the
//!   comparison while testing no reuse at all);
//! - its resident bytes never passed the budget, at the high-water mark,
//!   not just at the end;
//! - a decode token read at most `top_k` experts per routed layer;
//! - on the host, every read the router-time prefetch started was
//!   taken by the acquire that followed, none discarded.
//!
//! CPU: `cargo test -p frink-models --test out_of_core_moe`.
//! Metal: `cargo test -p frink-models --features metal --test
//! out_of_core_moe -- --ignored` (needs a device).

use std::collections::BTreeMap;
use std::path::PathBuf;

use frink_core::cache::KvCache;
use frink_gguf::{GgmlType, GgufValue, GgufWriter, ShardedGguf, TensorPlan};
use frink_models::config::ModelConfig;
use frink_models::decoder::Decoder;

const N_EMBD: usize = 128;
const N_FF: usize = 256;
const N_HEAD: usize = 4;
const N_HEAD_KV: usize = 2;
const HEAD_DIM: usize = N_EMBD / N_HEAD;
const N_LAYER: usize = 4;
const N_EXPERT: usize = 8;
const TOP_K: usize = 2;
const N_VOCAB: usize = 96;

/// Half, a quarter, and one slot's worth. The last is the one that
/// catches a pinned expert being evicted: with one slot, the first
/// expert of a top-k is the only entry when the second one misses, so
/// only the pin keeps the second out of the first's slot. At the larger
/// budgets the hotness policy almost never picks a pinned expert anyway
/// (it was just routed to), which is why they pass that sabotage.
const FRACTIONS: [f64; 3] = [0.5, 0.25, 1.0 / (N_LAYER * N_EXPERT) as f64];

const PROMPT: [usize; 5] = [3, 41, 59, 26, 88];
const DECODE_STEPS: usize = 24;

/// A deterministic, sign-balanced fill.
fn fill(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x = x
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let unit = ((x >> 40) as f32) / ((1u64 << 24) as f32);
            (unit * 2.0 - 1.0) * scale
        })
        .collect()
}

/// ggml's `quantize_row_q4_0_ref`: per 32-value block, `d = max / -8`
/// where `max` is the signed value of largest magnitude, then nibbles
/// `min(15, x / d + 8.5)`, low halves first. Q4_0 because it is the
/// format the Metal launches batch, and frink-quant has no encoder for
/// it (nothing in the engine writes Q4_0).
fn q4_0(cols: usize, w: &[f32]) -> Vec<u8> {
    assert_eq!(cols % 32, 0);
    let mut out = Vec::with_capacity(w.len() / 32 * 18);
    for block in w.chunks(32) {
        let max = block
            .iter()
            .copied()
            .fold(0f32, |m, v| if v.abs() > m.abs() { v } else { m });
        let d = max / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        let q = |v: f32| ((v * id + 8.5) as u8).min(15);
        for j in 0..16 {
            out.push(q(block[j]) | (q(block[j + 16]) << 4));
        }
    }
    out
}

fn metadata() -> BTreeMap<String, GgufValue> {
    let u = |n: usize| GgufValue::U32(n as u32);
    [
        (
            "general.architecture",
            GgufValue::String("llama".to_string()),
        ),
        ("llama.block_count", u(N_LAYER)),
        ("llama.embedding_length", u(N_EMBD)),
        ("llama.feed_forward_length", u(N_FF)),
        ("llama.attention.head_count", u(N_HEAD)),
        ("llama.attention.head_count_kv", u(N_HEAD_KV)),
        ("llama.attention.key_length", u(HEAD_DIM)),
        ("llama.vocab_size", u(N_VOCAB)),
        ("llama.expert_count", u(N_EXPERT)),
        ("llama.expert_used_count", u(TOP_K)),
        ("llama.rope.freq_base", GgufValue::F32(10_000.0)),
        (
            "llama.attention.layer_norm_rms_epsilon",
            GgufValue::F32(1e-5),
        ),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect()
}

/// `(name, GGUF shape fastest-first, bytes, dtype)` for every tensor.
fn tensors() -> Vec<(String, Vec<u64>, Vec<u8>, GgmlType)> {
    let mut seed = 0u64;
    let mut next = || {
        seed += 1;
        seed
    };
    let f32_bytes = |v: Vec<f32>| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let norm = |seed: u64| -> Vec<u8> {
        f32_bytes(
            fill(1000 + seed, N_EMBD, 0.2)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect(),
        )
    };
    let mut out = Vec::new();
    let emb = fill(next(), N_VOCAB * N_EMBD, 1.0);
    out.push((
        "token_embd.weight".to_string(),
        vec![N_EMBD as u64, N_VOCAB as u64],
        f32_bytes(emb),
        GgmlType::F32,
    ));
    let kv = N_HEAD_KV * HEAD_DIM;
    for l in 0..N_LAYER {
        out.push((
            format!("blk.{l}.attn_norm.weight"),
            vec![N_EMBD as u64],
            norm(2 * l as u64),
            GgmlType::F32,
        ));
        for (name, rows, cols) in [
            ("attn_q", N_EMBD, N_EMBD),
            ("attn_k", kv, N_EMBD),
            ("attn_v", kv, N_EMBD),
            ("attn_output", N_EMBD, N_EMBD),
        ] {
            let w = fill(next(), rows * cols, 1.0 / (cols as f32).sqrt());
            out.push((
                format!("blk.{l}.{name}.weight"),
                vec![cols as u64, rows as u64],
                q4_0(cols, &w),
                GgmlType::Q4_0,
            ));
        }
        out.push((
            format!("blk.{l}.ffn_norm.weight"),
            vec![N_EMBD as u64],
            norm(2 * l as u64 + 1),
            GgmlType::F32,
        ));
        // A router with a real spread, so routing is not uniform and
        // some experts are hotter than others.
        let router = fill(next(), N_EXPERT * N_EMBD, 3.0 / (N_EMBD as f32).sqrt());
        out.push((
            format!("blk.{l}.ffn_gate_inp.weight"),
            vec![N_EMBD as u64, N_EXPERT as u64],
            f32_bytes(router),
            GgmlType::F32,
        ));
        for (name, rows, cols) in [
            ("ffn_gate_exps", N_FF, N_EMBD),
            ("ffn_up_exps", N_FF, N_EMBD),
            ("ffn_down_exps", N_EMBD, N_FF),
        ] {
            let w = fill(next(), N_EXPERT * rows * cols, 1.0 / (cols as f32).sqrt());
            out.push((
                format!("blk.{l}.{name}.weight"),
                vec![cols as u64, rows as u64, N_EXPERT as u64],
                q4_0(cols, &w),
                GgmlType::Q4_0,
            ));
        }
    }
    out.push((
        "output_norm.weight".to_string(),
        vec![N_EMBD as u64],
        norm(99),
        GgmlType::F32,
    ));
    let head = fill(next(), N_VOCAB * N_EMBD, 1.0 / (N_EMBD as f32).sqrt());
    out.push((
        "output.weight".to_string(),
        vec![N_EMBD as u64, N_VOCAB as u64],
        q4_0(N_EMBD, &head),
        GgmlType::Q4_0,
    ));
    out
}

fn write_fixture(tag: &str) -> PathBuf {
    let tensors = tensors();
    let plan: Vec<TensorPlan> = tensors
        .iter()
        .map(|(name, shape, bytes, dtype)| TensorPlan {
            name: name.clone(),
            shape: shape.clone(),
            dtype: *dtype,
            byte_len: bytes.len(),
        })
        .collect();
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    std::fs::create_dir_all(&dir).expect("create the fixture directory");
    let path = dir.join(format!("out_of_core_moe_{tag}-{}.gguf", std::process::id()));
    let file = std::fs::File::create(&path).expect("create the fixture");
    let mut w = GgufWriter::create(file, &metadata(), plan).expect("write the header");
    for (name, _, bytes, _) in &tensors {
        w.write_tensor(name, bytes).expect("write a tensor");
    }
    w.finish().expect("finish the fixture");
    path
}

fn config(path: &PathBuf) -> ModelConfig {
    ModelConfig::from_gguf(&ShardedGguf::open(path).expect("open")).expect("config")
}

fn argmax(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
        .expect("non-empty logits")
}

type Run = (Vec<usize>, Vec<Vec<f32>>, Vec<u64>);

/// Greedy decode: prefill, then `DECODE_STEPS` single-token steps, each
/// fed the previous argmax. Returns the tokens, every step's logits
/// (the prefill's last row first), and the store misses each decode
/// step cost (empty when resident).
fn greedy(d: &Decoder) -> Run {
    greedy_from(d, &PROMPT)
}

fn greedy_from(d: &Decoder, prompt: &[usize]) -> Run {
    let mut caches: Vec<KvCache> = d.config.new_kv_caches();
    let mut rows = d.forward_batch(prompt, 0, &mut caches);
    let mut logits = vec![rows.pop().expect("prefill returns a row per token")];
    let mut tokens = vec![argmax(&logits[0])];
    let mut misses = Vec::new();
    for step in 0..DECODE_STEPS {
        let before = d.expert_store_stats().map(|s| s.misses);
        let out = d.forward_token(*tokens.last().unwrap(), prompt.len() + step, &mut caches);
        if let (Some(b), Some(after)) = (before, d.expert_store_stats()) {
            misses.push(after.misses - b);
        }
        tokens.push(argmax(&out));
        logits.push(out);
    }
    (tokens, logits, misses)
}

/// Every routed expert's bytes, summed: what a budget is a fraction of.
fn expert_bytes(d: &Decoder) -> usize {
    d.layers
        .iter()
        .map(|l| {
            (0..l.moe.n_experts())
                .map(|e| l.moe.expert_bytes(e))
                .sum::<usize>()
        })
        .sum()
}

/// How close a streamed run's logits must be to the run it is compared
/// with: bit for bit, or within an absolute tolerance where the two ran
/// different kernels, or tokens alone.
#[derive(Clone, Copy, Debug)]
enum Logits {
    Exact,
    #[cfg_attr(not(feature = "metal"), allow(dead_code))]
    Within(f32),
    TokensOnly,
}

/// A decoder's Metal receipts (`Decoder::streamed_metal_receipts`).
#[cfg(feature = "metal")]
type Receipts = frink_models::decoder::StreamedMetalReceipts;

/// A loaded budget's decoder and its Metal receipts at load
/// (keyed by the store's address, which a store dropped earlier may
/// have held, so a run's own are the difference).
#[cfg_attr(not(feature = "metal"), allow(dead_code))]
struct Budgeted {
    d: Decoder,
    #[cfg(feature = "metal")]
    at_load: Receipts,
}

/// Loads at `fraction` of the expert bytes and checks the run against
/// `want` (tokens always, logits as `logits` says), then the store's
/// bookkeeping.
fn assert_budget_matches(path: &PathBuf, want: &Run, fraction: f64, logits: Logits) -> Budgeted {
    assert_budget_matches_on(path, want, fraction, logits, &PROMPT)
}

fn assert_budget_matches_on(
    path: &PathBuf,
    want: &Run,
    fraction: f64,
    logits: Logits,
    prompt: &[usize],
) -> Budgeted {
    let total = {
        let resident = Decoder::from_gguf(path, config(path)).expect("resident load");
        expert_bytes(&resident)
    };
    let budget = (total as f64 * fraction) as u64;
    let d = Decoder::from_gguf_with_expert_cache(path, config(path), Some(budget))
        .expect("streamed load");
    let store = d
        .expert_store()
        .expect("a budget makes the experts store-backed");
    let slots = store.slot_count().expect("a GGUF store uses the slot pool");
    let n_experts = N_LAYER * N_EXPERT;
    assert!(
        slots < n_experts,
        "fraction {fraction}: {slots} slots hold every one of {n_experts} experts, so nothing \
         would be evicted"
    );

    #[cfg(feature = "metal")]
    let at_load = d.streamed_metal_receipts();
    let got = greedy_from(&d, prompt);
    assert_eq!(got.0, want.0, "fraction {fraction}: greedy tokens differ");
    for (step, (g, w)) in got.1.iter().zip(&want.1).enumerate() {
        match logits {
            Logits::Exact => {
                assert_eq!(g, w, "fraction {fraction}: logits differ at step {step}")
            }
            Logits::Within(tol) => {
                let gap = g
                    .iter()
                    .zip(w)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                assert!(
                    gap <= tol,
                    "fraction {fraction}: logits differ by {gap} at step {step}, over {tol}"
                );
            }
            Logits::TokensOnly => {}
        }
    }

    let st = d.expert_store_stats().unwrap();
    assert!(
        st.evictions > 0,
        "fraction {fraction}: nothing was evicted: {st:?}"
    );
    assert!(
        st.peak_resident_bytes <= budget,
        "fraction {fraction}: the pool held {} bytes against a budget of {budget}",
        st.peak_resident_bytes
    );
    let bound = (N_LAYER * TOP_K) as u64;
    for (step, m) in got.2.iter().enumerate() {
        assert!(
            *m <= bound,
            "fraction {fraction}: decode step {step} read {m} experts, more than \
             top_k x layers = {bound}"
        );
    }
    eprintln!(
        "fraction {fraction}: {slots}/{n_experts} slots ({}), hits {} misses {} evictions {} \
         refused {} peak {} / budget {budget}",
        store.slot_memory_kind().unwrap_or("heap"),
        st.hits,
        st.misses,
        st.evictions,
        st.refused_admissions,
        st.peak_resident_bytes
    );
    Budgeted {
        d,
        #[cfg(feature = "metal")]
        at_load,
    }
}

/// On the host the streamed and resident layers run the same kernels
/// over the same bytes, so the logits are equal bit for bit at a half
/// and at a quarter of the expert bytes.
///
/// Sabotage: in `ExpertStore::victim`, drop the
/// `Arc::strong_count(&e.data) == 1` filter, so a pinned expert (one
/// this very top-k is reading) can be evicted and its slot rewritten
/// by the next miss. The logits go wrong at step 0 of the one-slot
/// budget (checked: `fraction 0.03125: logits differ at step 0`).
///
/// The host body starts each top-k's reads right after the router
/// (`MoeWeights::prefetch_experts`), so on a host build every miss is
/// a read the prefetch started and the acquire took over, none wasted.
/// Sabotage: drop the `prefetch_experts` call in
/// `combine_ffn_outputs_for_position` and `prefetch_used` stays 0.
#[test]
fn a_quarter_of_the_expert_bytes_decodes_the_resident_tokens_on_the_host() {
    let path = write_fixture("cpu");
    let resident = Decoder::from_gguf(&path, config(&path)).expect("resident load");
    let want = greedy(&resident);
    let distinct: std::collections::BTreeSet<_> = want.0.iter().collect();
    assert!(
        distinct.len() > 1,
        "a constant greedy run would compare nothing"
    );
    // On a Metal build the streamed layers take Metal launches the
    // resident host run does not; the Metal test below holds those.
    let logits = if cfg!(feature = "metal") {
        Logits::TokensOnly
    } else {
        Logits::Exact
    };
    for fraction in FRACTIONS {
        let run = assert_budget_matches(&path, &want, fraction, logits);
        if !cfg!(feature = "metal") {
            let st = run.d.expert_store_stats().unwrap();
            assert!(
                st.prefetch_used > 0,
                "fraction {fraction}: no read was prefetched: {st:?}"
            );
            assert_eq!(
                (st.prefetch_used, st.prefetch_discarded),
                (st.prefetched, 0),
                "fraction {fraction}: a prefetched read went unused: {st:?}"
            );
        }
    }
    std::fs::remove_file(&path).ok();
}

/// A host prefill of 32 tokens or more runs one bucket per expert
/// (`moe_ffn_batch`), and a streamed layer reads the next bucket's
/// expert while this one's GEMMs run. That read-ahead must change when
/// bytes are read and nothing else: the prompt's last logits equal the
/// resident model's bit for bit, and every read it started is used.
///
/// Sabotage: drop the read-ahead in `moe_ffn_batch` (`next` always
/// `None`) and `prefetch_used` after the prefill falls to one per layer.
#[test]
fn a_streamed_host_prefill_reads_the_next_expert_ahead_and_answers_the_same() {
    let path = write_fixture("cpu-prefill");
    let prompt: Vec<usize> = (0..40).map(|i| (i * 29 + 7) % N_VOCAB).collect();
    let resident = Decoder::from_gguf(&path, config(&path)).expect("resident load");
    let mut caches: Vec<KvCache> = resident.config.new_kv_caches();
    let want = resident
        .forward_batch(&prompt, 0, &mut caches)
        .pop()
        .unwrap();
    let budget = (expert_bytes(&resident) / 4) as u64;
    let d = Decoder::from_gguf_with_expert_cache(&path, config(&path), Some(budget))
        .expect("streamed load");
    let mut caches: Vec<KvCache> = d.config.new_kv_caches();
    let got = d.forward_batch(&prompt, 0, &mut caches).pop().unwrap();
    if cfg!(feature = "metal") {
        // A Metal build prefills streamed layers on the slab paths;
        // the Metal test below holds those.
        assert_eq!(argmax(&got), argmax(&want));
    } else {
        assert_eq!(got, want, "the read-ahead changed the prefill's logits");
        let st = d.expert_store_stats().unwrap();
        // More than one per layer: the first bucket's read is started
        // just before it is used, so only the read-ahead passes this.
        assert!(
            st.prefetch_used > N_LAYER as u64,
            "experts were not read ahead: {st:?}"
        );
        assert_eq!(
            (st.prefetch_used, st.prefetch_discarded),
            (st.prefetched, 0),
            "a read-ahead went unused: {st:?}"
        );
        assert!(st.evictions > 0, "a quarter budget must evict: {st:?}");
    }
    std::fs::remove_file(&path).ok();
}

/// Gate-ahead prediction (`decoder/gate_ahead.rs`) changes when bytes
/// are read and nothing else. At every budget, with it and without it:
/// the logits are the resident ones bit for bit, each decode step misses
/// the same number of experts, and the store's hits, evictions, refusals
/// and bytes used are the same, so a guess moved nothing in or out.
///
/// Sabotage, each red: acquire the guessed keys in
/// `Decoder::read_ahead_of_router` (the store's counters differ), or
/// route layer `l + 1` on the prediction (the logits differ).
#[test]
fn predicted_reads_change_no_logit_and_no_residency_decision() {
    if cfg!(feature = "metal") {
        return; // Host bodies only; a Metal build routes elsewhere.
    }
    let path = write_fixture("gate-ahead");
    let resident = Decoder::from_gguf(&path, config(&path)).expect("resident load");
    let want = greedy(&resident);
    let total = expert_bytes(&resident) as f64;
    let mut used = 0;
    for fraction in [1.0, FRACTIONS[0], FRACTIONS[1], FRACTIONS[2]] {
        let run = |gate_ahead: bool| {
            let budget = Some((total * fraction) as u64);
            let d = Decoder::from_gguf_with_expert_cache(&path, config(&path), budget)
                .expect("streamed load");
            d.expert_store().unwrap().set_gate_ahead(gate_ahead);
            let got = greedy(&d);
            (got, d.expert_store_stats().unwrap())
        };
        let (off, base) = run(false);
        let (on, st) = run(true);
        assert_eq!(on.1, want.1, "fraction {fraction}: logits differ");
        assert_eq!(on.0, want.0);
        assert_eq!(on.2, off.2, "fraction {fraction}: misses per step differ");
        let decisions = |s: &frink_core::expert_store::ExpertStoreStats| {
            (
                (s.hits, s.misses, s.evictions),
                (s.refused_admissions, s.pass_throughs, s.bytes_read),
            )
        };
        assert_eq!(
            decisions(&st),
            decisions(&base),
            "fraction {fraction}: a prediction changed what was resident"
        );
        assert_eq!((base.predictions, base.predicted), (0, 0));
        assert!(st.predicted > 0, "fraction {fraction}: nothing predicted");
        assert_eq!(
            st.predicted,
            st.predicted_used + st.predicted_wasted + st.predicted_cancelled,
            "fraction {fraction}: {st:?}"
        );
        // The rest of the misses were past the prefetch's byte bound (one
        // slot against a top-2) and read by the acquire itself.
        assert!(
            st.prefetch_used + st.predicted_used <= st.misses,
            "fraction {fraction}: {st:?}"
        );
        // One extra router run per layer after the first, per row the
        // row body decoded: the prompt's and each step's.
        let rows = (PROMPT.len() + DECODE_STEPS) as u64;
        assert!(
            st.predictions <= rows * (N_LAYER as u64 - 1),
            "fraction {fraction}: {st:?}"
        );
        used += st.predicted_used;
        eprintln!(
            "fraction {fraction}: {} predictions, {} reads predicted: {} used, {} wasted, {} \
             cancelled; {} misses",
            st.predictions,
            st.predicted,
            st.predicted_used,
            st.predicted_wasted,
            st.predicted_cancelled,
            st.misses
        );
    }
    assert!(used > 0, "no prediction was ever right");
    std::fs::remove_file(&path).ok();
}

/// With every expert of the next layer resident the router is not run
/// early at all: the prediction could only name bytes already here.
#[test]
fn no_prediction_is_made_for_a_layer_that_is_all_resident() {
    let path = write_fixture("gate-ahead-skip");
    let d = Decoder::from_gguf_with_expert_cache(&path, config(&path), Some(1 << 30))
        .expect("streamed load");
    let store = d.expert_store().unwrap();
    store.set_gate_ahead(true);
    for layer in 0..N_LAYER as u32 {
        for expert in 0..N_EXPERT as u32 {
            store
                .acquire(frink_core::expert_store::ExpertKey { layer, expert })
                .expect("read an expert");
        }
    }
    greedy(&d);
    let st = d.expert_store_stats().unwrap();
    assert_eq!(st.predictions, 0, "{st:?}");
    std::fs::remove_file(&path).ok();
}

/// Turns the Metal backend on for this process. Set before any decode
/// in this binary; Metal's backend probe reads these once.
#[cfg(feature = "metal")]
fn metal_on() {
    // SAFETY: the one Metal test sets these before it loads anything,
    // and the CPU test above reads no Metal variable.
    unsafe {
        std::env::set_var("FRINK_METAL", "1");
        std::env::set_var("FRINK_METAL_ATTN", "1");
    }
}

/// What separates a streamed Metal run from the resident one when they
/// take different kernels: the host-routed prefill multiplies f32
/// activations where the fused stack multiplies f16 ones, and the
/// host-routed decode weighs the experts with the host's softmax rather
/// than the GPU top-k's. Measured at under 1e-3 on this fixture; the
/// resident run itself is bit-stable (asserted below), so anything past
/// this is the streamed path reading wrong bytes.
#[cfg(feature = "metal")]
const METAL_TOLERANCE: f32 = 4e-3;

/// The same on Metal, where the streamed experts live in a Shared
/// `MTLBuffer` slot slab and the packed MoE kernels read it in place
/// (#406 step 2). Each budget is checked for the answer AND for the
/// launches that produced it (`StreamedMetalReceipts`), since a path
/// that silently fell back to the host gives the right tokens too:
///
/// | budget | prefill | decode |
/// |---|---|---|
/// | every expert | fused stack, whole layers pinned | `mul_mv_id` over the slab |
/// | half (two layers) | fused stack, runs of two layers | `mul_mv_id`, or per expert when the policy refuses a miss |
/// | quarter (one layer) | host-routed `launch_moe_prefill_q4_0` over the slab | the same |
/// | one slot | host (a top-2 cannot be pinned in one slot) | per expert |
///
/// The stack over the slab runs the resident model's kernels over the
/// same bytes at other addresses, so its prefill logits are the
/// resident ones bit for bit; the full and half budgets run identical
/// launches and must agree bit for bit too, so a slot read stale or
/// evicted mid-launch shows as a difference.
///
/// Sabotage, each red: read the expert index as the slot in
/// `Decoder::with_packed_plane` (quarter: tokens differ) or in
/// `Decoder::try_metal_moe_experts_streamed` (full: tokens differ);
/// release each layer's pins as soon as its map is built in
/// `Decoder::pin_stack_run` (half: the second run differs, its run's
/// second layer evicting the first's experts by hotness).
///
#[test]
#[ignore = "needs a Metal device"]
#[cfg(feature = "metal")]
fn streamed_layers_take_the_slab_paths_on_metal() {
    metal_on();
    let path = write_fixture("metal");
    let resident = Decoder::from_gguf(&path, config(&path)).expect("resident load");
    let want = greedy(&resident);
    assert_eq!(
        greedy(&resident).1,
        want.1,
        "the resident Metal run must be bit-stable for a tolerance to mean anything"
    );

    // Gate-ahead is the CPU bodies': asked for with Metal on, it is a
    // load error and not a setting that silently does nothing.
    // SAFETY: as in `metal_on`; unset again before the next load.
    unsafe { std::env::set_var("FRINK_EXPERT_GATE_AHEAD", "1") };
    let refused = Decoder::from_gguf_with_expert_cache(&path, config(&path), Some(1 << 30));
    // SAFETY: as above.
    unsafe { std::env::remove_var("FRINK_EXPERT_GATE_AHEAD") };
    let refused = refused.err().expect("gate-ahead on Metal must be refused");
    assert!(refused.to_string().contains("FRINK_EXPERT_GATE_AHEAD"));

    let d = Decoder::from_gguf_with_expert_cache(&path, config(&path), Some(1 << 30))
        .expect("full-budget streamed load");
    assert_eq!(
        d.expert_store().and_then(|s| s.slot_memory_kind()),
        Some("metal"),
        "on Metal the slot pool must be the Shared MTLBuffer slab"
    );
    let at_load = d.streamed_metal_receipts();
    let full = greedy(&d);
    let r = receipts_since(&d, at_load);
    assert_eq!(
        full.0, want.0,
        "streamed tokens differ from resident on Metal"
    );
    assert_eq!(
        full.1[0], want.1[0],
        "the stack over the slab must prefill bit for bit"
    );
    let steps = (N_LAYER * DECODE_STEPS) as u64;
    assert_eq!(r.prefill_stack_layers, N_LAYER as u64, "full: {r:?}");
    assert_eq!(r.decode_packed_layers, steps, "full: {r:?}");

    let decode_layers = |r: &Receipts| r.decode_packed_layers + r.decode_per_expert_layers;
    let half = assert_budget_matches(&path, &full, FRACTIONS[0], Logits::Exact);
    let r = receipts_since(&half.d, half.at_load);
    assert_eq!(r.prefill_stack_layers, N_LAYER as u64, "half: {r:?}");
    assert!(r.decode_packed_layers > 0, "half: {r:?}");
    assert_eq!(
        decode_layers(&r),
        steps,
        "half: every decode layer on Metal: {r:?}"
    );
    // The same prompt again on the same decoder. Decode has made some
    // experts hotter than others by now, so pinning a run's second layer
    // must evict by hotness among entries that include the first
    // layer's: only its pins keep them.
    let again = greedy(&half.d);
    for (step, (g, w)) in again.1.iter().zip(&full.1).enumerate() {
        assert!(
            g == w,
            "half: a second run over a warm slab differs at step {step}"
        );
    }

    let quarter =
        assert_budget_matches(&path, &want, FRACTIONS[1], Logits::Within(METAL_TOLERANCE));
    let r = receipts_since(&quarter.d, quarter.at_load);
    assert_eq!(
        r.prefill_stack_layers, 0,
        "quarter: a run of two layers cannot fit: {r:?}"
    );
    assert_eq!(r.prefill_batch_launches, N_LAYER as u64, "quarter: {r:?}");
    assert_eq!(r.prefill_declined_layers, 0, "quarter: {r:?}");
    assert!(r.decode_packed_layers > 0, "quarter: {r:?}");
    assert_eq!(decode_layers(&r), steps, "quarter: {r:?}");

    let one = assert_budget_matches(&path, &want, FRACTIONS[2], Logits::Within(METAL_TOLERANCE));
    let r = receipts_since(&one.d, one.at_load);
    assert_eq!(r.prefill_declined_layers, N_LAYER as u64, "one slot: {r:?}");
    assert_eq!(r.decode_per_expert_layers, steps, "one slot: {r:?}");

    // One prefill batch routing more experts than the slab holds: three
    // slots against a long prompt, whose every layer routes to more than
    // three of its eight experts. The host-routed launch cuts the batch
    // into chunks the slab can pin whole, each chunk its own launch.
    let long: Vec<usize> = (0..LONG_PROMPT).map(|i| (i * 37 + 5) % N_VOCAB).collect();
    let want_long = greedy_from(&resident, &long);
    let three = 3.0 / (N_LAYER * N_EXPERT) as f64 + 1e-9;
    let chunked = assert_budget_matches_on(
        &path,
        &want_long,
        three,
        Logits::Within(METAL_TOLERANCE),
        &long,
    );
    let r = receipts_since(&chunked.d, chunked.at_load);
    assert_eq!(
        chunked.d.expert_store().and_then(|s| s.slot_count()),
        Some(3)
    );
    assert_eq!(r.prefill_batches_chunked, N_LAYER as u64, "chunked: {r:?}");
    assert!(
        r.prefill_batch_launches > 2 * N_LAYER as u64,
        "chunked: {r:?}"
    );
    assert_eq!(r.prefill_declined_layers, 0, "chunked: {r:?}");
    assert_eq!(r.prefill_stack_layers, 0, "chunked: {r:?}");
    std::fs::remove_file(&path).ok();
}

/// The receipts `d` added since `at_load`.
#[cfg(feature = "metal")]
fn receipts_since(d: &Decoder, at_load: Receipts) -> Receipts {
    let now = d.streamed_metal_receipts();
    Receipts {
        decode_packed_layers: now.decode_packed_layers - at_load.decode_packed_layers,
        decode_per_expert_layers: now.decode_per_expert_layers - at_load.decode_per_expert_layers,
        prefill_batch_launches: now.prefill_batch_launches - at_load.prefill_batch_launches,
        prefill_batches_chunked: now.prefill_batches_chunked - at_load.prefill_batches_chunked,
        prefill_stack_layers: now.prefill_stack_layers - at_load.prefill_stack_layers,
        prefill_declined_layers: now.prefill_declined_layers - at_load.prefill_declined_layers,
    }
}

/// A prompt long enough that one layer's routing spans most experts.
#[cfg(feature = "metal")]
const LONG_PROMPT: usize = 24;
