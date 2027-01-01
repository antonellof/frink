//! The Metal bodies through an image (docs/plans/multimodal.md, step
//! 6a): the image's rows rotated on the device at their own four
//! streams, the deepstack adds between device runs, and the text after
//! the image at positions behind its rows, then 32 tokens through the
//! row body as `frink run` decodes them.

use super::*;

/// The worst |Metal - libllama| logit any step may show.
///
/// The goldens' f32 KV against Metal's f16 store, and the prefill
/// GEMM staging both operands as `half` (`decode_step_graphs`'s
/// `METAL_DECODE_TOL` says where that rounding comes from), on top of
/// the mmproj's own spread ([`TOL`]). Measured on the M5 Max
/// (2026-12-31): worst 5.3e-3 over every golden and 32 steps
/// (`qwen25vl_wide`), p50 1.0e-3, every token libmtmd's. Twice
/// [`TOL`]: the position sabotages below miss by more than twice it.
const METAL_TOL: f32 = 2.0 * TOL;

/// [`METAL_TOL`] with the encoder on Metal too (step 6b): the image
/// rows then carry the Metal encoder's own spread
/// (`tests/mmproj_metal_graphs.rs`, worst 8.5e-2 on an embedding
/// value), which the text tower carries into the logits. Measured on
/// the M5 Max (2026-12-19): worst 2.02e-2 over the eight goldens and
/// 32 steps (`qwen3vl_large`), p50 1.50e-2, max KL 2.8e-5, every
/// token libmtmd's. 1.5 times the worst; the position sabotages
/// below miss by 4.1e-2 and more. Over every golden on 2026-12-31:
/// worst 2.8e-2 with tensor units (`qwen3vl_small`), 2.3e-2 without
/// (`qwen2vl_two`).
///
/// That judges without tensor units. With them every tower of these goldens
/// has heads ggml-metal has no flash kernel for, and with one added libmtmd's
/// own Metal is up to 0.0414 from them, past GELU without its cubic term
/// (0.0373): the distances are printed, the rest stays exact, and
/// [`towers_with_a_flash_kernel_decode_as_libmtmds_own_metal`] judges.
const METAL_ENCODER_TOL: f32 = 0.03;

/// The two ways a Metal build serves an image, each with its bound:
/// the encoder on the host (`--no-mmproj-offload`, step 6a's
/// evidence) and on Metal (`--mmproj-offload`, the default), the
/// decode through the row body as `frink run` and the server decode.
const SERVES: [(&str, Serve, f32); 2] = [
    (
        "cpu encoder",
        Serve {
            encoder: EncoderDevice::Cpu,
            decode: Decode::Token,
        },
        METAL_TOL,
    ),
    (
        "metal encoder",
        Serve {
            encoder: EncoderDevice::Metal,
            decode: Decode::Token,
        },
        METAL_ENCODER_TOL,
    ),
];

fn metal_pinned() -> bool {
    if frink_metal::gpu::probe().is_none() {
        eprintln!("skip: no Metal GPU detected");
        return false;
    }
    common::pin_backend(common::Backend::Metal);
    true
}

/// Every golden on Metal, with the encoder on the host and on the
/// device ([`SERVES`]): the chunks, the position and the 32 tokens
/// exactly, the logits within [`METAL_TOL`] and
/// [`METAL_ENCODER_TOL`], which judges only without tensor units.
///
/// And that the device served the image: a Metal prefill leaves the
/// rows it wrote as placeholders in the host cache
/// (`KvCache::device_rows_from`), where the host body pushes the real
/// ones. Every layer's image rows being the device's alone is the
/// device arms having taken the embedding batches rather than declining
/// them to the host.
///
/// Sabotage: drop `target.resume_at` from `mmproj/cursor.rs`. Every
/// device check then reads the text after the image as a different
/// sequence and declines it, the host body takes those tokens and
/// pulls the image's rows down from the device first, and the
/// placeholder check goes red at layer 0.
///
/// And with `resume_at` called after the first image only, the lag
/// stays the first image's: the text after the second image is read
/// as another sequence, and `qwen2vl_two`'s placeholder check goes
/// red at layer 0.
#[test]
#[ignore = "needs Apple Metal GPU"]
fn metal_decodes_through_an_image_as_libmtmd_does() {
    if !metal_pinned() {
        return;
    }
    frink_models::set_metal_greedy_argmax(false);
    for (how, serve, tol) in SERVES {
        let printed = serve.encoder == EncoderDevice::Metal && frink_metal::gemm_on_tensor_units();
        let tol = if printed { f32::INFINITY } else { tol };
        let mut spread = Vec::new();
        for (name, mmproj, text, images) in GOLDENS {
            let ((worst, _), got) = check_run(name, mmproj, text, images, tol, serve);
            spread.push(worst);
            let g = golden(name);
            // `muse-glimmer`'s attention gate and post-norm epsilon have no
            // kernel: its text decodes on the host, and says so.
            if text.starts_with("muse_glimmer") {
                let decoder = common::load_graph_fixture(text);
                let why = decoder.placement_notice();
                assert!(
                    why.is_some(),
                    "{text} runs on Metal now: check its rows too"
                );
                continue;
            }
            // An image line's third number is its rows.
            let image_rows = |line: &str| -> Option<usize> {
                line.strip_prefix("image ")?.split(' ').nth(2)?.parse().ok()
            };
            // Every image's cache rows: a text chunk takes one row
            // per token, an image one per merged token.
            let mut images_at = Vec::new();
            let mut row = 0;
            for c in &g.chunks {
                if let Some(n) = image_rows(c) {
                    images_at.push(row..row + n);
                    row += n;
                } else {
                    row += c.split(' ').count() - 1;
                }
            }
            // An image is at least one chunk, a tiled one several.
            assert!(images_at.len() >= images.len(), "{name}");
            for (l, cache) in got.kv.iter().enumerate() {
                for (i, at) in images_at.iter().enumerate() {
                    assert!(
                        cache.device_rows_from().is_some_and(|n| n <= at.start),
                        "{name}: layer {l}'s rows for image {i} are real on the host, so \
                         the host body served them and not the Metal arms"
                    );
                }
            }
        }
        spread.sort_by(f32::total_cmp);
        eprintln!(
            "metal-mtmd ({how}): worst {:.3e}, p50 {:.3e} over {} goldens",
            spread[spread.len() - 1],
            spread[spread.len() / 2],
            spread.len()
        );
    }
}

/// Two towers whose heads ggml-metal has a flash kernel for, decoded through
/// libmtmd's own rows: its encoder on Metal, a golden for each kind of GPU. The
/// text model is the host's there, as in every golden here.
///
/// Each limit is twice what the last bit of the tower's weights moves
/// libmtmd's answer by, over 64 seeds (`a_minicpmv_tower_on_metal_is_libmtmds_own_metal`
/// says how for the F16 one), measured before Frink ran.
#[test]
#[ignore = "needs Apple Metal GPU"]
fn towers_with_a_flash_kernel_decode_as_libmtmds_own_metal() {
    if !metal_pinned() {
        return;
    }
    frink_models::set_metal_greedy_argmax(false);
    let units = frink_metal::gemm_on_tensor_units();
    let (qwen, minicpm) = (
        ("qwen25vl_mmproj_head64", "qwen2vl_text"),
        ("minicpmv40_mmproj_head72", "minicpmv_text"),
    );
    type Row = (
        &'static str,
        (&'static str, &'static str),
        &'static [&'static str],
        [f32; 2],
    );
    // The spreads with tensor units and without.
    let rows: [Row; 3] = [
        ("qwen25vl_wide", qwen, &["wide"], [2.00e-2, 2.39e-2]),
        (
            "qwen25vl_adjacent",
            qwen,
            &["wide", "grid"],
            [1.18e-2, 2.40e-2],
        ),
        (
            "minicpmv40_two",
            minicpm,
            &["tall", "small"],
            [2.89e-3, 4.71e-4],
        ),
    ];
    // All are measured before any is judged.
    let far = rows.map(|(name, (mmproj, text), images, spread)| {
        let simd = if units { "" } else { "_simd" };
        let g = golden_in("mtmd_metal", &format!("decode_{name}{simd}"));
        let got = run(mmproj, text, images, &g, Edit::None, SERVES[1].1);
        let (worst, _) = judge(name, &g, &got, f32::INFINITY);
        (name, worst, 2.0 * spread[usize::from(!units)])
    });
    assert!(far.iter().all(|(_, d, tol)| d <= tol), "{far:?}");
}

/// Gemma 3's image batches are non-causal on the device too: decoded
/// causally, scaled as tokens, or with the text resumed `nx` on, the
/// image misses libmtmd by more than twice [`METAL_TOL`] with the
/// host's encoder and by more than [`METAL_ENCODER_TOL`] with
/// Metal's. Without this, a per-layer launch that dropped its
/// visible ranges (attending causally) would pass the test above
/// wherever the rounding hid it.
///
/// Sabotage: `BatchRows::metal_ranges` answering the causal keys; the
/// test above goes red at `gemma3_small` step 0 (0.09 off).
#[test]
#[ignore = "needs Apple Metal GPU"]
fn metal_gemma3_rows_are_non_causal_unscaled_and_one_position_each() {
    if !metal_pinned() {
        return;
    }
    let floors = [2.0 * METAL_TOL, METAL_ENCODER_TOL];
    for ((how, serve, _), floor) in SERVES.into_iter().zip(floors) {
        let name = "gemma3_small";
        let g = golden(name);
        for edit in [Edit::Causal, Edit::ScaledRows, Edit::AdvanceByNx] {
            let got = run("gemma3_mmproj", "gemma3_text", &["small"], &g, edit, serve);
            let w = common::worst_vs(&got.logits[0], &g.logits[0]);
            eprintln!("{name} ({how}): Metal sabotage misses by {w}");
            assert!(
                w > floor,
                "{name} ({how}): a sabotaged rule misses by only {w} on Metal"
            );
        }
    }
}

/// Pixtral's, LLaVA's (1.5 and 1.6), Idefics3's, InternVL's
/// and MiniCPM-V's image batches are causal on the device too: decoded
/// non-causally, or scaled as Gemma's tokens, the image misses libmtmd
/// by more than twice [`METAL_TOL`] with the host's encoder and by more
/// than [`METAL_ENCODER_TOL`] with Metal's. Without this, a device arm
/// that took every embedding batch as non-causal would pass the test
/// above wherever the rounding hid it.
#[test]
#[ignore = "needs Apple Metal GPU"]
fn metal_text_position_rows_are_causal_and_unscaled() {
    if !metal_pinned() {
        return;
    }
    let floors = [2.0 * METAL_TOL, METAL_ENCODER_TOL];
    for ((how, serve, _), floor) in SERVES.into_iter().zip(floors) {
        for name in [
            "pixtral_small",
            "llava_small",
            "idefics3_large",
            "internvl_large",
            "llava16_large",
            "minicpmv26_two_b5",
        ] {
            let (_, mmproj, text, images) = GOLDENS.iter().find(|g| g.0 == name).unwrap();
            let g = golden(name);
            for edit in [Edit::NonCausal, Edit::ScaledRows] {
                let got = run(mmproj, text, images, &g, edit, serve);
                let w = common::worst_vs(&got.logits[0], &g.logits[0]);
                eprintln!("{name} ({how}): Metal sabotage misses by {w}");
                assert!(
                    w > floor,
                    "{name} ({how}): a sabotaged rule misses by only {w} on Metal"
                );
            }
        }
    }
}

/// The image's positions decide the answer on the device too: its
/// rows' `y` and `x` swapped, or taken at text positions, or (with
/// several images) the text resumed `nx * ny` or `nx` past each, miss
/// libmtmd by more than twice [`METAL_TOL`] with the host's
/// encoder, and by more than [`METAL_ENCODER_TOL`] with Metal's.
/// Without this, a Metal kernel that rotated every embedding row at
/// `t` (the text run) would pass the test above wherever f16
/// rounding hid it.
#[test]
#[ignore = "needs Apple Metal GPU"]
fn metal_image_positions_are_not_interchangeable() {
    if !metal_pinned() {
        return;
    }
    let floors = [2.0 * METAL_TOL, METAL_ENCODER_TOL];
    for ((how, serve, _), floor) in SERVES.into_iter().zip(floors) {
        for (name, mmproj, text) in [
            ("qwen2vl_large", "qwen2vl_mmproj", "qwen2vl_text"),
            ("qwen3vl_large", "qwen3vl_mmproj", "qwen3vl_text"),
        ] {
            let g = golden(name);
            for edit in [Edit::SwapXy, Edit::FlatPositions] {
                let got = run(mmproj, text, &["large"], &g, edit, serve);
                let w = common::worst_vs(&got.logits[0], &g.logits[0]);
                eprintln!("{name} ({how}): Metal sabotage misses by {w}");
                assert!(
                    w > floor,
                    "{name} ({how}): a sabotaged position rule misses by only {w} on Metal"
                );
            }
        }
        // Several images: the text resumed anywhere but `max(nx,
        // ny)` past each image moves every later image and token.
        for name in ["qwen2vl_two", "qwen3vl_three"] {
            let (_, mmproj, text, images) = GOLDENS.iter().find(|g| g.0 == name).unwrap();
            let g = golden(name);
            for edit in [Edit::AdvanceByRows, Edit::AdvanceByNx] {
                let got = run(mmproj, text, images, &g, edit, serve);
                let w = common::worst_vs(&got.logits[0], &g.logits[0]);
                eprintln!("{name} ({how}): Metal advance sabotage misses by {w}");
                assert!(
                    w > floor,
                    "{name} ({how}): a sabotaged advance misses by only {w} on Metal"
                );
            }
        }
    }
}

/// Qwen4 whole on the device, on the goldens whose batches are narrow: a
/// product over more than 8 rows rounds both operands to half there, and
/// this small random model carries that far (`tests/qwen4exp_metal.rs`,
/// whose bound this is). `tests/qwen4exp_metal_f32_tiles.rs` has the others.
///
/// Sabotage: place the rows or the blocks of the indexer at their row number
/// in `Qwen4expRun::begin`; red.
#[test]
#[ignore = "needs Apple Metal GPU"]
fn metal_decodes_qwen4_through_an_image_as_libmtmd_does() {
    if metal_pinned() {
        common::mtmd_qwen4exp::hold(8, 2e-2, common::qwen4exp::load_on_metal);
    }
}
