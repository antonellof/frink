//! A greedy decode through an image, held to libmtmd + libllama
//! (docs/plans/multimodal.md, step 4).
//!
//! Each golden under `fixtures/mtmd_decode/` is `tools/oracle/mtmd_decode`'s
//! answer (`tools/oracle/goldens.tsv`): the prompt, `mtmd_tokenize`'s
//! chunks, the position after `mtmd_helper_eval_chunks`, then 32 greedy
//! tokens and the logits before each. frink runs the same prompt and
//! image through `frink_models::mmproj::decode` and must match the
//! chunks and the position exactly, the tokens exactly, and the logits
//! within [`TOL`].
//!
//! Not `frink parity`: that drives the CLI's prompt path, and an image
//! reaches no flag until step 5 (ADR 0005: a flag accepted but not
//! honoured is an error).
//!
//! The grids are not square (4 by 3, 7 by 5, 6 by 2), so a row's `y`
//! and `x` swapped, or the text resumed `nx * ny` positions on, moves
//! every later logit; the 7 by 5 image is 35 rows, split over three
//! batches of 16 and seven of 5. The `*_sections` text towers put
//! different bands on each stream (`crate::mrope`).
//!
//! The suite runs on the host, pinned there on a Metal build too (the
//! `-ngl 0` case of such a build). The Metal bodies are held to the same
//! goldens by `metal::metal_decodes_through_an_image_as_libmtmd_does`
//! (`--features metal -- --ignored`, docs/plans/multimodal.md, step 6a).
//! CUDA, ROCm and Vulkan builds refuse an image
//! (`mmproj::decode::image_backend_refusal`).

#![cfg(not(any(feature = "cuda", feature = "rocm", feature = "vulkan")))]

mod common;

use common::mmproj::{fixture, read_ppm};
use frink_models::mmproj::config::VisionTower;
use frink_models::mmproj::decode::{
    eval_chunks, tokenize, Chunk, EncoderDevice, ImageRows, PromptText, DEFAULT_MEDIA_MARKER,
};
use frink_models::tokenizer::{GgufSpmTokenizer, SpecialTokens};
use frink_models::{Decoder, ModelConfig};

/// The image rows carry the mmproj's own spread (5e-3 against libmtmd,
/// `common::mmproj::TOL`) into the text model, so the logits are held to
/// the same line rather than to `GRAPH_TOL`.
const TOL: f32 = 5e-3;

struct Golden {
    prompt: String,
    n_batch: usize,
    chunks: Vec<String>,
    n_past: usize,
    tokens: Vec<usize>,
    logits: Vec<Vec<f32>>,
}

fn golden(name: &str) -> Golden {
    let text = std::fs::read_to_string(fixture(&format!("mtmd_decode/{name}.txt"))).unwrap();
    let mut g = Golden {
        prompt: String::new(),
        n_batch: 0,
        chunks: Vec::new(),
        n_past: 0,
        tokens: Vec::new(),
        logits: Vec::new(),
    };
    for line in text.lines() {
        let (head, rest) = line.split_once(' ').unwrap_or((line, ""));
        match head {
            "prompt" => g.prompt = rest.to_string(),
            "n_batch" => g.n_batch = rest.parse().unwrap(),
            "chunk" => g.chunks.push(rest.to_string()),
            "n_past" => g.n_past = rest.parse().unwrap(),
            "tokens" => g.tokens = rest.split(' ').map(|t| t.parse().unwrap()).collect(),
            "logits" => g
                .logits
                .push(rest.split(' ').map(|v| v.parse().unwrap()).collect()),
            _ => assert!(line.starts_with('#'), "{name}: unread line {line:?}"),
        }
    }
    assert_eq!(g.logits.len(), g.tokens.len(), "{name}");
    g
}

/// The chunk lines `tools/oracle/mtmd_decode.cpp` prints.
fn chunk_line(chunk: &Chunk) -> String {
    match chunk {
        Chunk::Text(ids) => {
            let ids: Vec<String> = ids.iter().map(usize::to_string).collect();
            format!("text {}", ids.join(" "))
        }
        Chunk::Image(img) => format!(
            "image {} {} {} {}",
            img.nx,
            img.ny,
            img.n_tokens(),
            img.n_pos()
        ),
    }
}

/// What a sabotage does to a run, for the tests that prove the decode
/// can tell the rules apart.
#[derive(Clone, Copy, PartialEq)]
enum Edit {
    None,
    /// Every row's `y` and `x` swapped.
    SwapXy,
    /// The image's rows taken as `[t, t, t, 0]`, text positions.
    FlatPositions,
}

/// How the 32 greedy tokens after the prompt are decoded.
#[derive(Clone, Copy, PartialEq)]
enum Decode {
    /// One-token batches through the prefill body
    /// (`Decoder::forward_batch_last`), as `mtmd_helper` decodes.
    Batch,
    /// The row body (`Decoder::forward_token`), as `frink run` and the
    /// server decode: on Metal, the decode stack and its arena checks.
    #[cfg_attr(not(feature = "metal"), allow(dead_code))]
    Token,
}

struct Run {
    chunks: Vec<String>,
    n_past: usize,
    tokens: Vec<usize>,
    logits: Vec<Vec<f32>>,
    /// The caches after the decode, for the Metal test's evidence.
    #[cfg_attr(not(feature = "metal"), allow(dead_code))]
    kv: Vec<frink_core::cache::KvCache>,
}

/// How a run is served: the encoder's device and the decode's body.
#[derive(Clone, Copy)]
struct Serve {
    encoder: EncoderDevice,
    decode: Decode,
}

/// libmtmd's own loop on the host: the CPU encoder, one-token batches.
const HOST: Serve = Serve {
    encoder: EncoderDevice::Cpu,
    decode: Decode::Batch,
};

fn run(mmproj: &str, text: &str, image: &str, g: &Golden, edit: Edit, serve: Serve) -> Run {
    let tower = VisionTower::open(fixture(&format!("{mmproj}_tiny.gguf"))).unwrap();
    let rows = tower
        .encode_image_on(&read_ppm(&format!("{image}.ppm")), serve.encoder)
        .unwrap();

    let path = fixture(&format!("{text}_tiny.gguf"));
    let file = frink_gguf::GgufFile::open(&path).unwrap();
    let tok = GgufSpmTokenizer::from_gguf(&file).unwrap();
    let encode = |t: &str, s: SpecialTokens| -> Vec<usize> {
        tok.encode(t, s).into_iter().map(|i| i as usize).collect()
    };
    let config = ModelConfig::from_gguf(&file).unwrap();
    let decoder: Decoder = common::load_decoder(&path, config);
    let bos = file
        .metadata_u64("tokenizer.ggml.bos_token_id")
        .map(|v| v as usize);
    let prompt = PromptText {
        text: &g.prompt,
        marker: DEFAULT_MEDIA_MARKER,
        specials: SpecialTokens::Parse,
        first: bos.filter(|_| frink_models::tokenizer::should_add_bos_token(&file)),
        last: None,
    };
    let chunks = tokenize(&prompt, vec![rows], tower.image_markers(), &encode).unwrap();
    let lines = chunks.iter().map(chunk_line).collect();

    let mut kv = common::graph_caches(&decoder);
    let evaluated = match edit {
        Edit::None => eval_chunks(&decoder, &chunks, 0, g.n_batch, &mut kv).unwrap(),
        Edit::SwapXy | Edit::FlatPositions => {
            eval_by_hand(&decoder, &chunks, g.n_batch, &mut kv, edit)
        }
    };
    let mut logits = vec![evaluated.logits];
    let mut tokens = Vec::new();
    let mut pos = evaluated.n_past;
    while tokens.len() < g.tokens.len() {
        let next = common::argmax(logits.last().unwrap());
        tokens.push(next);
        if tokens.len() == g.tokens.len() {
            break;
        }
        logits.push(match serve.decode {
            Decode::Batch => decoder.forward_batch_last(&[next], pos, &mut kv),
            Decode::Token => decoder.forward_token(next, pos, &mut kv),
        });
        pos += 1;
    }
    Run {
        chunks: lines,
        n_past: evaluated.n_past,
        tokens,
        logits,
        kv,
    }
}

/// `eval_chunks` with the image's positions edited: the sabotages.
fn eval_by_hand(
    decoder: &Decoder,
    chunks: &[Chunk],
    n_batch: usize,
    kv: &mut [frink_core::cache::KvCache],
    edit: Edit,
) -> frink_models::mmproj::decode::Evaluated {
    let mut n_past = 0;
    let mut logits = Vec::new();
    for chunk in chunks {
        match chunk {
            Chunk::Text(ids) => {
                for batch in ids.chunks(n_batch) {
                    logits = decoder.forward_batch_last(batch, n_past, kv);
                    n_past += batch.len();
                }
            }
            Chunk::Image(img) => {
                let pos: Vec<[usize; 4]> = img
                    .positions(n_past)
                    .into_iter()
                    .map(|[t, y, x, z]| match edit {
                        Edit::SwapXy => [t, x, y, z],
                        _ => [t, t, t, 0],
                    })
                    .collect();
                let width = img.width;
                for (rows, pos) in img.data.chunks(n_batch * width).zip(pos.chunks(n_batch)) {
                    decoder.forward_embd_batch(rows, pos, kv).unwrap();
                }
                n_past += img.n_pos();
                for cache in kv.iter_mut() {
                    cache.resume_at(n_past);
                }
            }
        }
    }
    frink_models::mmproj::decode::Evaluated { logits, n_past }
}

/// The worst logit difference and KL over every step, after checking
/// the chunks, the position and the tokens.
fn check(name: &str, mmproj: &str, text: &str, image: &str) -> (f32, f64) {
    check_run(name, mmproj, text, image, TOL, HOST).0
}

/// [`check`] at `tol`, decoding by `decode`, with the run.
fn check_run(
    name: &str,
    mmproj: &str,
    text: &str,
    image: &str,
    tol: f32,
    serve: Serve,
) -> ((f32, f64), Run) {
    let g = golden(name);
    let got = run(mmproj, text, image, &g, Edit::None, serve);
    assert_eq!(got.chunks, g.chunks, "{name}: mtmd_tokenize's chunks");
    assert_eq!(
        got.n_past, g.n_past,
        "{name}: the position after the prompt"
    );
    let mut worst = 0f32;
    let mut kl = 0f64;
    for (step, (a, b)) in got.logits.iter().zip(&g.logits).enumerate() {
        let w = common::worst_vs(a, b);
        assert!(w <= tol, "{name}: step {step} logits off by {w}");
        worst = worst.max(w);
        kl = kl.max(common::kl_vs_golden(a, b));
    }
    assert_eq!(got.tokens, g.tokens, "{name}: greedy tokens");
    eprintln!("{name}: worst {worst:.3e}, max KL {kl:.3e}");
    ((worst, kl), got)
}

/// Every golden: its name, projector, text tower and image.
const GOLDENS: [(&str, &str, &str, &str); 8] = [
    ("qwen2vl_small", "qwen2vl_mmproj", "qwen2vl_text", "small"),
    ("qwen2vl_large", "qwen2vl_mmproj", "qwen2vl_text", "large"),
    (
        "qwen2vl_sections",
        "qwen2vl_mmproj",
        "qwen2vl_sections",
        "large",
    ),
    ("qwen25vl_wide", "qwen25vl_mmproj", "qwen2vl_text", "wide"),
    ("qwen3vl_small", "qwen3vl_mmproj", "qwen3vl_text", "small"),
    ("qwen3vl_large", "qwen3vl_mmproj", "qwen3vl_text", "large"),
    (
        "qwen3vl_large_b5",
        "qwen3vl_mmproj",
        "qwen3vl_text",
        "large",
    ),
    (
        "qwen3vl_sections",
        "qwen3vl_mmproj",
        "qwen3vl_sections",
        "large",
    ),
];

/// [`GOLDENS`] is every golden the suite reads, so the Metal test, which
/// walks the table, holds the device to all of them.
#[test]
fn the_table_names_every_mtmd_golden() {
    let mut on_disk: Vec<String> = std::fs::read_dir(fixture("mtmd_decode"))
        .unwrap()
        .map(|e| {
            let name = e.unwrap().file_name().into_string().unwrap();
            name.trim_end_matches(".txt").to_string()
        })
        .collect();
    on_disk.sort();
    let mut listed: Vec<String> = GOLDENS.iter().map(|g| g.0.to_string()).collect();
    listed.sort();
    assert_eq!(listed, on_disk);
}

#[test]
fn qwen2vl_decodes_through_a_small_image_as_libmtmd_does() {
    check("qwen2vl_small", "qwen2vl_mmproj", "qwen2vl_text", "small");
}

#[test]
fn qwen2vl_decodes_through_a_large_image_in_three_batches() {
    check("qwen2vl_large", "qwen2vl_mmproj", "qwen2vl_text", "large");
}

#[test]
fn qwen2vl_with_its_own_sections_decodes_through_an_image() {
    check(
        "qwen2vl_sections",
        "qwen2vl_mmproj",
        "qwen2vl_sections",
        "large",
    );
}

#[test]
fn qwen25vl_rows_decode_through_the_qwen2vl_text_tower() {
    check("qwen25vl_wide", "qwen25vl_mmproj", "qwen2vl_text", "wide");
}

#[test]
fn qwen3vl_decodes_through_a_small_image_with_deepstack() {
    check("qwen3vl_small", "qwen3vl_mmproj", "qwen3vl_text", "small");
}

#[test]
fn qwen3vl_decodes_through_a_large_image_with_deepstack() {
    check("qwen3vl_large", "qwen3vl_mmproj", "qwen3vl_text", "large");
}

#[test]
fn qwen3vl_decodes_the_same_in_batches_of_five() {
    check(
        "qwen3vl_large_b5",
        "qwen3vl_mmproj",
        "qwen3vl_text",
        "large",
    );
}

#[test]
fn qwen3vl_with_its_own_interleaved_sections_decodes_through_an_image() {
    check(
        "qwen3vl_sections",
        "qwen3vl_mmproj",
        "qwen3vl_sections",
        "large",
    );
}

/// The position rules matter on these fixtures: a row's `y` and `x`
/// swapped, or the image placed at text positions, misses libmtmd by far
/// more than [`TOL`]. Without this, a fixture whose rotation ignored the
/// image streams would pass the suite above by accident.
#[test]
fn the_image_positions_are_not_interchangeable() {
    for (name, mmproj, text) in [
        ("qwen2vl_large", "qwen2vl_mmproj", "qwen2vl_text"),
        ("qwen3vl_large", "qwen3vl_mmproj", "qwen3vl_text"),
    ] {
        let g = golden(name);
        for edit in [Edit::SwapXy, Edit::FlatPositions] {
            let got = run(mmproj, text, "large", &g, edit, HOST);
            let w = common::worst_vs(&got.logits[0], &g.logits[0]);
            eprintln!("{name}: sabotage misses by {w}");
            assert!(
                w > 4.0 * TOL,
                "{name}: a sabotaged position rule misses by only {w}"
            );
        }
    }
}

/// An image whose rows are not the text model's width is refused before
/// anything is decoded.
#[test]
fn rows_of_the_wrong_width_are_refused() {
    let path = fixture("qwen2vl_text_tiny.gguf");
    let file = frink_gguf::GgufFile::open(&path).unwrap();
    let decoder = common::load_decoder(&path, ModelConfig::from_gguf(&file).unwrap());
    let width = decoder.embedding_row_width().unwrap();
    let img = ImageRows {
        data: vec![0.0; 2 * (width + 1)],
        width: width + 1,
        nx: 2,
        ny: 1,
    };
    let mut kv = common::graph_caches(&decoder);
    let err = eval_chunks(&decoder, &[Chunk::Image(img)], 0, 16, &mut kv).unwrap_err();
    assert!(err.contains("not this model's"), "{err}");
}

/// The Metal bodies through an image (docs/plans/multimodal.md, step
/// 6a): the image's rows rotated on the device at their own four
/// streams, the deepstack adds between device runs, and the text after
/// the image at positions behind its rows, then 32 tokens through the
/// row body as `frink run` decodes them.
#[cfg(feature = "metal")]
mod metal {
    use super::*;

    /// The worst |Metal - libllama| logit any step may show.
    ///
    /// The goldens' f32 KV against Metal's f16 store, and the prefill
    /// GEMM staging both operands as `half` (`decode_step_graphs`'s
    /// `METAL_DECODE_TOL` says where that rounding comes from), on top of
    /// the mmproj's own spread ([`TOL`]). Measured on the M5 Max
    /// (2026-12-19): worst 4.2e-3 over the eight goldens and 32 steps
    /// (`qwen25vl_wide`), p50 1.9e-3, every token libmtmd's. Twice
    /// [`TOL`]: the position sabotages below miss by more than twice it.
    const METAL_TOL: f32 = 2.0 * TOL;

    /// [`METAL_TOL`] with the encoder on Metal too (step 6b): the image
    /// rows then carry the Metal encoder's own spread
    /// (`tests/mmproj_metal_graphs.rs`, worst 8.5e-2 on an embedding
    /// value), which the text tower carries into the logits. Measured on
    /// the M5 Max (2026-12-19): worst 2.02e-2 over the eight goldens and
    /// 32 steps (`qwen3vl_large`), p50 1.50e-2, max KL 2.8e-5, every
    /// token libmtmd's. 1.5 times the worst; the position sabotages
    /// below miss by 4.1e-2 and more.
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
    /// [`METAL_ENCODER_TOL`].
    ///
    /// And that the device served the image: a Metal prefill leaves the
    /// rows it wrote as placeholders in the host cache (zeros,
    /// `advance_host_kv_after_metal_prefill`), where the host body
    /// pushes the real ones. Every layer's image rows being zero on the
    /// host is the device arms having taken the embedding batches rather
    /// than declining them to the host.
    ///
    /// Sabotage: drop `cache.resume_at(n_past)` from `eval_chunks`. Every
    /// device check then reads the text after the image as a different
    /// sequence and declines it, the host body takes those tokens and
    /// pulls the image's rows down from the device first, and the
    /// placeholder check goes red at layer 0.
    #[test]
    #[ignore = "needs Apple Metal GPU"]
    fn metal_decodes_through_an_image_as_libmtmd_does() {
        if !metal_pinned() {
            return;
        }
        frink_models::set_metal_greedy_argmax(false);
        for (how, serve, tol) in SERVES {
            let mut spread = Vec::new();
            for (name, mmproj, text, image) in GOLDENS {
                let ((worst, _), got) = check_run(name, mmproj, text, image, tol, serve);
                spread.push(worst);
                let g = golden(name);
                let image_rows = |line: &str| -> Option<(usize, usize)> {
                    let mut f = line.strip_prefix("image ")?.split(' ');
                    let (nx, ny): (usize, usize) =
                        (f.next()?.parse().ok()?, f.next()?.parse().ok()?);
                    Some((nx, ny))
                };
                let before: usize = g
                    .chunks
                    .iter()
                    .take_while(|c| c.starts_with("text"))
                    .map(|c| c.split(' ').count() - 1)
                    .sum();
                let (nx, ny) = g.chunks.iter().find_map(|c| image_rows(c)).unwrap();
                for (l, cache) in got.kv.iter().enumerate() {
                    let width = cache.k_width();
                    let k = cache.k_rows().to_f32_cow_read_as(cache.types().k);
                    let rows = &k[before * width..(before + nx * ny) * width];
                    assert!(
                        rows.iter().all(|&v| v == 0.0),
                        "{name}: layer {l}'s image rows are real on the host, so the host body \
                     served them and not the Metal arms"
                    );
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

    /// The image's positions decide the answer on the device too: its
    /// rows' `y` and `x` swapped, or taken at text positions, miss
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
                    let got = run(mmproj, text, "large", &g, edit, serve);
                    let w = common::worst_vs(&got.logits[0], &g.logits[0]);
                    eprintln!("{name} ({how}): Metal sabotage misses by {w}");
                    assert!(
                        w > floor,
                        "{name} ({how}): a sabotaged position rule misses by only {w} on Metal"
                    );
                }
            }
        }
    }
}
