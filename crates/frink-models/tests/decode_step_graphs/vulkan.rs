//! The Vulkan decode gate's body (`vulkan_decode_matches_cpu_and_llama_cpp`).

use super::*;
use frink_core::kv_store::KvDtype;

/// The floor of the bound on the worst |Vulkan - CPU| logit delta over
/// a 32-step greedy decode (the prefill batch and then the row body,
/// each on the Vulkan stack where it serves a layer and on the matvec
/// and GEMM offload elsewhere). Both sides keep an f16 KV: the device's
/// is f16, the stack declines a host cache that is not, and the CPU
/// child is given the same dtype. What is left is the order a device
/// kernel accumulates in.
///
/// THE BOUND IS PER FIXTURE: this floor, or [`SENSITIVITY_FACTOR`] times
/// the fixture's own SENSITIVITY, whichever is larger. The sensitivity
/// is the distance between two CPU decodes of it that differ only in
/// the KV's rounding (f32 against f16), a perturbation of a part in
/// 2^11 that the product already accepts. A deep or post-normed fixture
/// answers such a perturbation with a large change in its logits, and a
/// constant cannot tell that from a wrong kernel, which this can: a
/// wrong kernel is orders past it and a rounding difference is inside.
///
/// Measured (2026-11-12, M2 Pro through MoltenVK, 36 fixtures served).
/// 32 are under the floor (min 1.2e-7, median 1.8e-5 over all 36). The
/// other four, with their sensitivity:
///
/// | fixture | layers | Vulkan vs CPU | CPU f32 KV vs CPU f16 KV |
/// |---|---|---|---|
/// | `glm4` | 3 | 1.1e-3 | 1.2e-3 |
/// | `exaone4_32b_nowindow` | 64 | 4.1e-3 | 8.8e-3 |
/// | `exaone4_32b` (and `_mtp`) | 64 | 8.8e-3 | 1.8e-2 |
///
/// On `glm4`, which has a llama.cpp decode golden, the device is at
/// 7.3e-4 from it and the CPU with the same f16 KV at 1.2e-3. On
/// lavapipe `glm4` is 2.1e-5 from the CPU.
pub const VULKAN_DECODE_TOL: f32 = 1e-3;

/// How far past its own sensitivity a fixture's Vulkan decode may be.
const SENSITIVITY_FACTOR: f32 = 2.0;

/// The bound against llama.cpp's decode goldens, which keep an f32 KV:
/// the Metal gate's, for the same f16 rounding. Measured at 1.8e-4 on
/// `mistral3`, the one served fixture with a decode golden.
const VULKAN_GOLDEN_TOL: f32 = 0.2;

/// Fixtures the stack served, and agreed. The gate fails below it:
/// fewer means a refusal moved and a fixture now runs on the host,
/// which this gate would otherwise pass in silence.
///
/// 36 at the measurement above, 43 on lavapipe before #720, and 49 on
/// lavapipe (2026-12-03) once the stack took the gated delta net and
/// Qwen3.5's output gate (#720): the six Qwen3.5 fixtures, the two Q8_0
/// ones at worst 1.0e-4 and the four F32 ones at worst 5.2e-5, each one
/// submission per pass.
const MIN_SERVED: usize = 49;

/// Fixtures whose Vulkan decode is not within rounding of the CPU's,
/// or not one submission per run of layers, each with what was
/// measured. The gate fails if this set and the measured one differ in
/// either direction.
///
/// - `qwen3_kv_q8` (#535): within rounding (worst 1.7e-4 against a bound
///   of 1.3e-2 on lavapipe, 2026-12-04), and two submissions per pass
///   where the gate allows one: the layer stack takes both layers in one
///   run, and the output head, Q8_0 here (64 x 128, the tied embedding),
///   is a Vulkan matvec of its own after it (`WeightMatrix::apply` from
///   the decode body).
///   The stack does not take the head; until it does, a quantized head
///   costs a second wait per token.
/// - `gemma_kv_q8` (#970): the same tied Q8_0 head, so the same second
///   submission. Within rounding: worst 1.6e-2 against a bound of 4.4e-1
///   on lavapipe (2026-12-26).
/// - `llama_q2k`, `llama_q3k`, `llama_q41`, `llama_q4k`, `llama_q51`,
///   `llama_q5k`, `llama_q6k` (#895): the same cause. Their
///   `output.weight` is of the fixture's kind, and no other served
///   fixture has a quantized head. All within rounding on lavapipe
///   (2026-12-19), worst |vulkan - cpu| against the bound: 3.2e-5 of
///   7.9e-2, 2.4e-4 of 1.2e-1, 3.9e-5 of 1.0e-1, 1.3e-3 of 5.9e-2,
///   2.7e-4 of 3.9e-2, 6.3e-5 of 5.5e-2 and 4.8e-5 of 4.1e-2, in that
///   order.
/// - `plamo2_q8_out`: the stack does not take PLaMo 2's layers. The one
///   device op is the Q8_0 `ssm_out` of its two state-space layers, a
///   submission each. Within rounding on lavapipe (2026-12-29): worst
///   2.9e-6 against a bound of 5.3e-3. Its split prefill is 8.9e-7 from
///   the whole one because the state-space scan stays on the host, where
///   the CPU alone is 1.1e-6 apart (`SCAN_GAPS`).
/// - `grovemoe_q8`: the stack holds one bank of experts, so it declines
///   GroveMoE's layers, and each Q8_0 matrix is a submission of its own.
///   Within rounding on lavapipe (2026-12-30): worst 3.1e-4 against a
///   bound of 1.8e-2.
/// - `qwen3vlmoe_q8`: the stack takes no routed experts, so each Q8_0
///   matrix is a submission of its own. Within rounding on lavapipe
///   (2026-12-30): worst 5.5e-4 against a bound of 5.2e-3.
/// - `quark_q8`: the stack has neither the value residual nor the
///   convolution beside attention, so it declines both layers, and each
///   Q8_0 matrix is a submission of its own. Within rounding on lavapipe
///   (2027-01-01): worst 1.4e-3 against a bound of 1.9e-2.
/// - `quark_wide_q8`: declined as `quark_q8` is, 995 submissions. Within
///   rounding on lavapipe (2027-01-01): worst 5.0e-3 against a bound of
///   3.0e-2.
/// - `llama_gpu_q8_bias`: the stack has no site for the biases of an FFN, so
///   it declines both layers, and each Q8_0 matrix is a submission of its
///   own. Within rounding on lavapipe (2027-01-01): worst 4.0e-3 against a
///   bound of 8.4e-2.
/// - `glm4moe_qk_bias_q8`: the stack takes no routed experts, so each Q8_0
///   matrix is a submission of its own.
/// - `qwen3_qk_bias_q8`: its head is Q8_0, a second submission, as for
///   `llama_q2k` and the others there.
/// - `llama_gpu_q8`: a Q8_0 head, as `qwen3_qk_bias_q8`.
/// - `deepseek_gpu_q8`: routed experts, as `glm4moe_qk_bias_q8`.
/// - `paddleocr_gpu_q8`, `cogvlm_gpu_q8`: a Q8_0 head, as `llama_gpu_q8`.
/// - `deepseek2_ocr_gpu_q8`: routed experts, as `deepseek_gpu_q8`.
pub const KNOWN_VULKAN_DIVERGENCES: &[&str] = &[
    "cogvlm_gpu_q8",
    "deepseek2_ocr_gpu_q8",
    "deepseek_gpu_q8",
    "gemma_kv_q8",
    "glm4moe_qk_bias_q8",
    "grovemoe_q8",
    "llama_gpu_q8",
    "llama_gpu_q8_bias",
    "llama_q2k",
    "llama_q3k",
    "llama_q41",
    "llama_q4k",
    "llama_q51",
    "llama_q5k",
    "llama_q6k",
    "paddleocr_gpu_q8",
    "plamo2_q8_out",
    "quark_q8",
    "quark_wide_q8",
    "qwen3_kv_q8",
    "qwen3_qk_bias_q8",
    "qwen3vlmoe_q8",
];

/// The fixture whose gated delta-net layers and gated attention layer
/// the stack must serve, and the kernel registry must record as Vulkan
/// hits (#720).
const GDN_FIXTURE: &str = "qwen35_q8";

/// The ops a served [`GDN_FIXTURE`] records as hits.
const GDN_OPS: &[&str] = &[
    frink_core::kernel_registry::op::SSM_CONV,
    frink_core::kernel_registry::op::GATED_DELTA_NET,
    frink_core::kernel_registry::op::ATTN_Q_GATE,
];

/// Whether the registry holds a Vulkan hit for `op`.
fn vulkan_hit(op: &str) -> bool {
    use frink_core::kernel_registry as reg;
    reg::global().entries().iter().any(|e| {
        e.key.backend == reg::Backend::Vulkan && e.key.op == op && e.outcome == reg::Outcome::Hit
    })
}

/// Layers one submission holds: `vulkan_stack`'s `MAX_DISPATCHES /
/// OPS_PER_LAYER`.
const MAX_RUN: usize = frink_vulkan::runtime::MAX_DISPATCHES / 19;

/// A served fixture with F32 weights, which the matvec offload does not
/// take: with an f32 host KV the stack declines and nothing is submitted.
const F32_KV_FIXTURE: &str = "smollm3";

/// Pangu Embedded has a required, nonzero attention output bias.
const OUTPUT_BIAS_FIXTURE: &str = "pangu_embedded";

/// Qwen3's YaRN fixture scales Q and K through the RoPE coefficients.
const ROPE_MSCALE_FIXTURE: &str = "qwen3_yarn";

/// Ten greedy tokens, and the same ten with every device KV mirror
/// dropped after the sixth: the mirrors are rebuilt from the host
/// caches, and the logits are the same bits. On a windowed layer the
/// host has evicted by then, so the rebuild has to place the rows it
/// kept at their positions.
fn a_dropped_mirror_is_rebuilt_to_the_same_logits(d: &Decoder) -> Result<(), String> {
    let prompt = &common::GRAPH_PROMPT;
    let run = |drop_at: Option<usize>| {
        let mut kv = d.config.new_kv_caches();
        let mut logits = d.forward_batch_last(prompt, 0, &mut kv);
        for i in 0..10 {
            if drop_at == Some(i) {
                for c in kv.iter_mut() {
                    c.vulkan_attn = None;
                }
            }
            logits = d.forward_token(argmax(&logits), prompt.len() + i, &mut kv);
        }
        logits
    };
    let (kept, rebuilt) = (run(None), run(Some(6)));
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    if bits(&kept) != bits(&rebuilt) {
        return Err(format!(
            "a decode whose mirrors were dropped and rebuilt differs by {:.3e}",
            common::worst_vs(&rebuilt, &kept)
        ));
    }
    Ok(())
}

/// The prompt prefilled as two batches (two positions, then the rest
/// over that prefix) gives the logits of one batch, bit for bit: the
/// second batch attends over a device KV the first one wrote, at a
/// start position that is not zero.
fn a_split_prefill_is_the_prefill(d: &Decoder) -> Result<(), String> {
    let prompt = &common::GRAPH_PROMPT;
    let mut kv = d.config.new_kv_caches();
    let whole = d.forward_batch_last(prompt, 0, &mut kv);
    let mut kv = d.config.new_kv_caches();
    d.forward_batch_last(&prompt[..2], 0, &mut kv);
    let split = d.forward_batch_last(&prompt[2..], 2, &mut kv);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    if bits(&whole) != bits(&split) {
        return Err(format!(
            "a prefill split at position 2 differs from the whole one by {:.3e}",
            common::worst_vs(&split, &whole)
        ));
    }
    Ok(())
}

fn submissions() -> u64 {
    frink_core::weight_matrix::gpu_backend::vulkan_runtime()
        .and_then(|rt| rt.lock().ok().map(|r| r.submissions()))
        .unwrap_or(0)
}

pub fn run() {
    if let Err(e) = frink_vulkan::device::probe() {
        frink_vulkan::skipped(&format!("no Vulkan device: {e}"));
        return;
    }
    common::pin_backend(common::Backend::Vulkan);
    let mut failures = Vec::new();
    let mut refused = Vec::new();
    let mut on_host = Vec::new();
    let mut spread = Vec::new();
    let mut checked_f32_kv = false;
    let mut checked_output_bias = false;
    let mut checked_rope_mscale = false;
    for name in common::graph_fixture_names() {
        let Some(cpu) = device_gate::cpu_rows_from_child(
            &name,
            "vulkan_decode_matches_cpu_and_llama_cpp",
            "f16",
            Default::default(),
        ) else {
            refused.push(name);
            continue;
        };
        assert_eq!(cpu.len(), STEPS, "{name}: CPU child row count");
        let mut d = common::load_graph_fixture(&name);
        d.config
            .set_run_attention(KvDtype::F16.into(), Default::default());
        let before = submissions();
        let run = std::panic::AssertUnwindSafe(|| prefill_then_row(&d, &common::GRAPH_PROMPT));
        let gpu = match std::panic::catch_unwind(run) {
            Ok(rows) => rows,
            Err(e) => {
                let why = e
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_default();
                failures.push((name.clone(), format!("the Vulkan decode panicked: {why}")));
                continue;
            }
        };
        let submitted = submissions() - before;
        if name == OUTPUT_BIAS_FIXTURE {
            assert!(d.layers.iter().all(|l| l.attn.o_bias.is_some()));
            assert_eq!(
                submitted as usize, STEPS,
                "{name}: the biased layers must stay on the stack for prefill and decode"
            );
            checked_output_bias = true;
        }
        if name == ROPE_MSCALE_FIXTURE {
            assert_ne!(d.config.rope_attn_factor, 1.0);
            assert_eq!(
                submitted as usize, STEPS,
                "{name}: YaRN scaling must stay on the stack for prefill and decode"
            );
            checked_rope_mscale = true;
        }
        if submitted == 0 {
            // No Vulkan path serves this fixture (F32 weights, a kind
            // with no shader): Vulkan against CPU would be CPU against
            // CPU.
            on_host.push(name);
            continue;
        }
        // The stand-in for speed, since nothing here is timed: the
        // prefill batch and each decode token wait once per run of
        // layers, never once per op. `STEPS` forward passes: the
        // prefill, then `STEPS - 1` tokens.
        //
        // A layer with a sliding window stays on the host, so it cuts
        // the run on either side of it: each one allows a run more.
        let windowed = (0..d.layers.len())
            .filter(|&li| d.config.layer_sliding_window(li).is_some())
            .count();
        // So does a routed layer between two dense ones (`llama4`'s
        // `interleave_moe_layer_step` of 2): a run per stretch of dense
        // layers, and the first one is already counted. Asked of the layer
        // and not of the config, which does not know the layers that are
        // dense for want of a router (`hy_v3`).
        let dense = |li: usize| d.layers[li].moe.n_experts() <= 1;
        let dense_runs = (0..d.layers.len())
            .filter(|&li| dense(li) && (li == 0 || !dense(li - 1)))
            .count();
        let split = dense_runs.saturating_sub(1);
        let per_pass = submitted as usize / STEPS;
        if !(submitted as usize).is_multiple_of(STEPS)
            || per_pass > d.layers.len().div_ceil(MAX_RUN) + windowed + split
        {
            failures.push((
                name.clone(),
                format!(
                    "{submitted} submissions over a prefill and {} tokens of {} layers, \
                     {windowed} of them windowed, in {dense_runs} dense runs; the stack is \
                     one per {MAX_RUN} layers and per run between windowed or routed layers",
                    STEPS - 1,
                    d.layers.len()
                ),
            ));
        }
        if let Err(why) = a_split_prefill_is_the_prefill(&d) {
            failures.push((name.clone(), why));
        }
        if let Err(why) = a_dropped_mirror_is_rebuilt_to_the_same_logits(&d) {
            failures.push((name.clone(), why));
        }
        if name == F32_KV_FIXTURE {
            // Use the same checkpoint on both backends with a cap
            // small enough to affect its logits.
            const SOFTCAP: f32 = 0.05;
            let capped_cpu = device_gate::cpu_rows_from_child(
                &name,
                "vulkan_decode_matches_cpu_and_llama_cpp",
                "f16",
                device_gate::AttentionOverrides {
                    softcap: Some(SOFTCAP),
                    ..Default::default()
                },
            )
            .expect("softcapped CPU fixture");
            let original_softcap = d.config.attn_logit_softcap.replace(SOFTCAP);
            let before = submissions();
            let capped_gpu = prefill_then_row(&d, &common::GRAPH_PROMPT);
            assert_eq!(submissions() - before, STEPS as u64);
            let capped = device_gate::agreement(&capped_gpu, &capped_cpu);
            assert!(
                capped.worst <= VULKAN_DECODE_TOL && capped.parted.is_none(),
                "{name}: softcapped Vulkan decode disagrees with CPU, max delta {}",
                capped.worst
            );
            eprintln!(
                "vulkan-decode {name} with softcap: max delta {:.3e}",
                capped.worst
            );
            d.config.attn_logit_softcap = original_softcap;
            // A six-token prefill crosses a chunk boundary. The
            // following tokens also cross boundaries in the KV mirror.
            const CHUNK: usize = 3;
            let chunked_cpu = device_gate::cpu_rows_from_child(
                &name,
                "vulkan_decode_matches_cpu_and_llama_cpp",
                "f16",
                device_gate::AttentionOverrides {
                    chunk_width: Some(CHUNK),
                    ..Default::default()
                },
            )
            .expect("chunked CPU fixture");
            let old_window = d.config.sliding_window.replace(CHUNK);
            let old_pattern = std::mem::replace(
                &mut d.config.swa_layers,
                frink_models::swa_layers::SwaLayers::All,
            );
            let old_chunked = std::mem::replace(&mut d.config.swa_chunked, true);
            let before = submissions();
            let chunked_gpu = prefill_then_row(&d, &common::GRAPH_PROMPT);
            assert_eq!(submissions() - before, STEPS as u64);
            let chunked = device_gate::agreement(&chunked_gpu, &chunked_cpu);
            assert!(
                chunked.worst <= VULKAN_DECODE_TOL && chunked.parted.is_none(),
                "{name}: chunked Vulkan decode disagrees with CPU, max delta {}",
                chunked.worst
            );
            a_dropped_mirror_is_rebuilt_to_the_same_logits(&d).expect("rebuild chunked KV mirror");
            eprintln!(
                "vulkan-decode {name} with {CHUNK}-token chunks: max delta {:.3e}",
                chunked.worst
            );
            d.config.sliding_window = old_window;
            d.config.swa_layers = old_pattern;
            d.config.swa_chunked = old_chunked;
            d.config.kv_types = KvDtype::F32.into();
            let before = submissions();
            prefill_then_row(&d, &common::GRAPH_PROMPT);
            let n = submissions() - before;
            if n != 0 {
                failures.push((
                    name.clone(),
                    format!(
                        "{n} submissions with an f32 host KV, which the f16 device KV must decline"
                    ),
                ));
            }
            checked_f32_kv = true;
        }
        let a = device_gate::agreement(&gpu, &cpu);
        // This fixture's sensitivity, and so its bound: see
        // `VULKAN_DECODE_TOL`.
        let sensitivity = device_gate::cpu_rows_from_child(
            &name,
            "vulkan_decode_matches_cpu_and_llama_cpp",
            "f32",
            Default::default(),
        )
        .map_or(0.0, |f32_kv| device_gate::agreement(&f32_kv, &cpu).worst);
        let tol = VULKAN_DECODE_TOL.max(SENSITIVITY_FACTOR * sensitivity);
        let vs_llama = GOLDENS.iter().find(|(g, _)| *g == name).map(|_| {
            let golden = read_golden(&name);
            (
                worst_over_steps(&gpu, &golden),
                first_divergence(
                    &gpu,
                    &golden.logits,
                    Some(&golden.tokens),
                    VULKAN_GOLDEN_TOL,
                ),
            )
        });
        eprintln!(
            "vulkan-decode {name:>28}: {submitted:>5} submissions, worst |vulkan - cpu| = \
             {:.3e} (bound {tol:.1e}) over {} steps{}{}",
            a.worst,
            a.steps,
            a.parted
                .map(|lead| format!(", PARTED (cpu lead {lead:.3e})"))
                .unwrap_or_default(),
            vs_llama
                .as_ref()
                .map(|(w, _)| format!(", worst |vulkan - llama.cpp| = {w:.3e}"))
                .unwrap_or_default(),
        );
        if a.worst.is_nan() || a.worst > tol {
            failures.push((
                name.clone(),
                format!(
                    "worst |vulkan - cpu| {:.3e} > {tol:.1e} within {} steps",
                    a.worst, a.steps
                ),
            ));
        }
        if let Some(lead) = a.parted {
            if lead > 2.0 * tol {
                failures.push((
                    name.clone(),
                    format!(
                        "greedy token parted from the CPU's at step {} where the CPU led \
                         by {lead:.3e}, more than a {tol:.1e} error can flip",
                        a.steps - 1
                    ),
                ));
            }
        }
        if let Some((_, Some(why))) = vs_llama {
            failures.push((name.clone(), format!("Vulkan vs llama.cpp: {why}")));
        }
        spread.push((a.worst, name));
    }
    for (name, why) in &failures {
        eprintln!("vulkan-decode diverges {name}: {why}");
    }
    let diverged: std::collections::BTreeSet<&str> =
        failures.iter().map(|(n, _)| n.as_str()).collect();
    let mut within: Vec<(f32, &str)> = spread
        .iter()
        .filter(|(_, n)| !diverged.contains(n.as_str()))
        .map(|(w, n)| (*w, n.as_str()))
        .collect();
    within.sort_by(|a, b| a.0.total_cmp(&b.0));
    assert!(
        within.len() >= MIN_SERVED,
        "only {} fixtures reached a Vulkan path and agreed, under the {MIN_SERVED} measured; \
         a refusal moved, or the switch is not live in this process",
        within.len()
    );
    assert!(checked_output_bias, "{OUTPUT_BIAS_FIXTURE} went unchecked");
    assert!(checked_rope_mscale, "{ROPE_MSCALE_FIXTURE} went unchecked");
    assert!(
        checked_f32_kv,
        "{F32_KV_FIXTURE} was not served, so the f32 KV refusal went unchecked"
    );
    assert!(
        within.iter().any(|(_, n)| *n == GDN_FIXTURE),
        "{GDN_FIXTURE} was not served and within rounding"
    );
    let missing: Vec<_> = GDN_OPS.iter().filter(|op| !vulkan_hit(op)).collect();
    assert!(
        missing.is_empty(),
        "the kernel registry holds no Vulkan hit for {missing:?} after {GDN_FIXTURE} ran"
    );
    let q = |p: f64| within[((within.len() - 1) as f64 * p).round() as usize].0;
    eprintln!(
        "vulkan-decode spread over the {} fixtures within rounding: min {:.3e}, p50 {:.3e}, \
         p90 {:.3e}, max {:.3e} ({}); {} diverge, {} refused, {} never submitted",
        within.len(),
        q(0.0),
        q(0.5),
        q(0.9),
        q(1.0),
        within.last().map(|s| s.1).unwrap_or(""),
        diverged.len(),
        refused.len(),
        on_host.len(),
    );
    let known: std::collections::BTreeSet<&str> =
        KNOWN_VULKAN_DIVERGENCES.iter().copied().collect();
    let new: Vec<_> = diverged.difference(&known).collect();
    let fixed: Vec<_> = known.difference(&diverged).collect();
    assert!(
        new.is_empty() && fixed.is_empty(),
        "Vulkan decode against the CPU's: NEW divergences {new:?} (see the `vulkan-decode \
         diverges` lines), and listed ones that now agree {fixed:?}"
    );
}
