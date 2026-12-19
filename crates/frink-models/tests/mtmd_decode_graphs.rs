//! A greedy decode through one or more images, held to libmtmd +
//! libllama (docs/plans/multimodal.md, steps 4b and 8).
//!
//! Each golden under `fixtures/mtmd_decode/` is `tools/oracle/mtmd_decode`'s
//! answer (`tools/oracle/goldens.tsv`): the prompt, `mtmd_tokenize`'s
//! chunks (each image with the position it starts at), the position
//! after `mtmd_helper_eval_chunks`, then 32 greedy tokens and the logits
//! before each. frink runs the same prompt and images through
//! `frink_models::mmproj::decode` and must match the chunks and the
//! positions exactly, the tokens exactly, and the logits within [`TOL`].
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
//! Several images (step 8): two with text between them
//! (`qwen2vl_two`), two with none (`qwen25vl_adjacent`, the prompt
//! opening on them, and `qwen3vl_same_adjacent`, two of one size, which
//! libmtmd keeps as two chunks: only video frames merge), and three, the
//! prompt opening on one and the last two adjacent (`qwen3vl_three`,
//! also in batches of five). `tall` is the one image taller than wide
//! (3 by 8), first in `qwen2vl_two` and `qwen3vl_three`, so the next
//! image starts `max(nx, ny) = ny` past it, where `nx` or `nx * ny`
//! would put it elsewhere. Each multi-image prompt was picked so that
//! no step's top two logits are within 0.03 of each other in the
//! oracle's answer: the Metal encoder's rounding moves the logits by up
//! to 3e-2, and a near tie would flip a token there.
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
use frink_models::decoder::{EmbdPositions, RowAttention, RowLayout};
use frink_models::mmproj::config::VisionTower;
use frink_models::mmproj::decode::{
    eval_chunks, tokenize, Chunk, ChunkRows, EncoderDevice, ImageRows, PromptText, TextVocab,
    DEFAULT_MEDIA_MARKER,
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

/// The chunk lines `tools/oracle/mtmd_decode.cpp` prints: an image's
/// with the position it starts at, counted as `mtmd_helper_eval_chunks`
/// advances `n_past` (a token by one, an image by `n_pos`). Its first two
/// numbers are one past the last row's `x` and `y` at position 0
/// (`mtmd_image_tokens_get_decoder_pos`): the grid under M-RoPE, the row
/// count twice at text positions (`MTMD_POS_TYPE_NORMAL`).
fn chunk_lines(chunks: &[Chunk], layout: RowLayout) -> Vec<String> {
    let mut t0 = 0;
    chunks
        .iter()
        .map(|chunk| match chunk {
            Chunk::Text(ids) => {
                t0 += ids.len();
                let ids: Vec<String> = ids.iter().map(usize::to_string).collect();
                format!("text {}", ids.join(" "))
            }
            Chunk::Image(img) => {
                let (x, y) = match layout {
                    RowLayout::Mrope => (img.nx, img.ny),
                    RowLayout::Text => (img.n_tokens(), img.n_tokens()),
                };
                let n_pos = img.n_pos(layout);
                let line = format!("image {x} {y} {} {n_pos} {t0}", img.n_tokens());
                t0 += n_pos;
                line
            }
        })
        .collect()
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
    /// The text after an image resumed `nx * ny` on (one position per
    /// row, as a token advances), not `max(nx, ny)`.
    AdvanceByRows,
    /// The text after an image resumed `nx` on: the same as `max(nx,
    /// ny)` for every image but `tall`.
    AdvanceByNx,
    /// The image's batches decoded causally, as a projector outside
    /// `mtmd_decode_use_non_causal` would have them.
    Causal,
    /// The image's rows scaled by `sqrt(n_embd)`, as Gemma's token
    /// lookup scales a token's row (`gemma3.cpp:88`).
    ScaledRows,
    /// The image's batches decoded non-causally, as a projector inside
    /// `mtmd_decode_use_non_causal` would have them.
    NonCausal,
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

fn run(mmproj: &str, text: &str, images: &[&str], g: &Golden, edit: Edit, serve: Serve) -> Run {
    let tower = VisionTower::open(fixture(&format!("{mmproj}_tiny.gguf"))).unwrap();
    // One encode per image or tile, as libmtmd encodes them: no served
    // graph batches images (`support_batch` is false for them).
    let images = images
        .iter()
        .map(|image| {
            tower
                .encode_image_on(&read_ppm(&format!("{image}.ppm")), serve.encoder)
                .unwrap()
        })
        .collect();

    let path = fixture(&format!("{text}_tiny.gguf"));
    let file = frink_gguf::GgufFile::open(&path).unwrap();
    let tok = GgufSpmTokenizer::from_gguf(&file).unwrap();
    let encode = |t: &str, s: SpecialTokens| -> Vec<usize> {
        tok.encode(t, s).into_iter().map(|i| i as usize).collect()
    };
    let vocab = TextVocab {
        encode: &encode,
        find: &|t| tok.find_piece(t).map(|id| id as usize),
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
    let chunks = tokenize(&prompt, images, &tower.image_markers(), &vocab).unwrap();
    let lines = chunk_lines(&chunks, decoder.embedding_rows().unwrap().layout);

    let mut kv = common::graph_caches(&decoder);
    let evaluated = match edit {
        Edit::None => eval_chunks(&decoder, &chunks, 0, g.n_batch, &mut kv).unwrap(),
        _ => eval_by_hand(&decoder, &chunks, g.n_batch, &mut kv, edit),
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
                let layout = decoder.embedding_rows().unwrap().layout;
                let attention = match edit {
                    Edit::Causal => RowAttention::Causal,
                    Edit::NonCausal => RowAttention::NonCausal,
                    _ => img.attention,
                };
                let scale = (img.width as f32).sqrt();
                let data: Vec<f32> = match edit {
                    Edit::ScaledRows => img.data.iter().map(|v| v * scale).collect(),
                    _ => img.data.clone(),
                };
                let width = img.width;
                match layout {
                    RowLayout::Mrope => {
                        let pos: Vec<[usize; 4]> = img
                            .positions(n_past)
                            .into_iter()
                            .map(|[t, y, x, z]| match edit {
                                Edit::SwapXy => [t, x, y, z],
                                Edit::FlatPositions => [t, t, t, 0],
                                _ => [t, y, x, z],
                            })
                            .collect();
                        for (rows, pos) in data.chunks(n_batch * width).zip(pos.chunks(n_batch)) {
                            let pos = EmbdPositions::Streams(pos);
                            decoder
                                .forward_embd_batch(rows, pos, attention, kv)
                                .unwrap();
                        }
                    }
                    RowLayout::Text => {
                        for (i, rows) in data.chunks(n_batch * width).enumerate() {
                            let pos = EmbdPositions::Run(n_past + i * n_batch);
                            decoder
                                .forward_embd_batch(rows, pos, attention, kv)
                                .unwrap();
                        }
                    }
                }
                n_past += match edit {
                    Edit::AdvanceByRows => img.n_tokens(),
                    Edit::AdvanceByNx => img.nx,
                    _ => img.n_pos(layout),
                };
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
fn check(name: &str, mmproj: &str, text: &str, images: &[&str]) -> (f32, f64) {
    check_run(name, mmproj, text, images, TOL, HOST).0
}

/// [`check`] at `tol`, decoding by `decode`, with the run.
fn check_run(
    name: &str,
    mmproj: &str,
    text: &str,
    images: &[&str],
    tol: f32,
    serve: Serve,
) -> ((f32, f64), Run) {
    let g = golden(name);
    let got = run(mmproj, text, images, &g, Edit::None, serve);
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

/// One golden: its name, projector, text tower and images, in prompt
/// order.
type GoldenRow = (
    &'static str,
    &'static str,
    &'static str,
    &'static [&'static str],
);

/// The three images of `qwen3vl_three` and `qwen3vl_three_b5`.
const THREE: &[&str] = &["tall", "large", "small"];

/// Every golden.
const GOLDENS: [GoldenRow; 34] = [
    (
        "qwen2vl_small",
        "qwen2vl_mmproj",
        "qwen2vl_text",
        &["small"],
    ),
    (
        "qwen2vl_large",
        "qwen2vl_mmproj",
        "qwen2vl_text",
        &["large"],
    ),
    (
        "qwen2vl_sections",
        "qwen2vl_mmproj",
        "qwen2vl_sections",
        &["large"],
    ),
    (
        "qwen25vl_wide",
        "qwen25vl_mmproj",
        "qwen2vl_text",
        &["wide"],
    ),
    (
        "qwen3vl_small",
        "qwen3vl_mmproj",
        "qwen3vl_text",
        &["small"],
    ),
    (
        "qwen3vl_large",
        "qwen3vl_mmproj",
        "qwen3vl_text",
        &["large"],
    ),
    (
        "qwen3vl_large_b5",
        "qwen3vl_mmproj",
        "qwen3vl_text",
        &["large"],
    ),
    (
        "qwen3vl_sections",
        "qwen3vl_mmproj",
        "qwen3vl_sections",
        &["large"],
    ),
    (
        "qwen2vl_two",
        "qwen2vl_mmproj",
        "qwen2vl_sections",
        &["tall", "small"],
    ),
    (
        "qwen25vl_adjacent",
        "qwen25vl_mmproj",
        "qwen2vl_text",
        &["wide", "grid"],
    ),
    ("qwen3vl_three", "qwen3vl_mmproj", "qwen3vl_text", THREE),
    ("qwen3vl_three_b5", "qwen3vl_mmproj", "qwen3vl_text", THREE),
    (
        "qwen3vl_same_adjacent",
        "qwen3vl_mmproj",
        "qwen3vl_sections",
        &["large", "large"],
    ),
    ("gemma3_small", "gemma3_mmproj", "gemma3_text", &["small"]),
    ("gemma3_tall", "gemma3_mmproj", "gemma3_text", &["tall"]),
    (
        "gemma3_large_b5",
        "gemma3_mmproj",
        "gemma3_text",
        &["large"],
    ),
    (
        "gemma3_two_b5",
        "gemma3_mmproj",
        "gemma3_text",
        &["tall", "small"],
    ),
    (
        "pixtral_small",
        "pixtral_mmproj",
        "pixtral_text",
        &["small"],
    ),
    ("pixtral_tall", "pixtral_mmproj", "pixtral_text", &["tall"]),
    (
        "pixtral_large_b5",
        "pixtral_mmproj",
        "pixtral_text",
        &["large"],
    ),
    (
        "pixtral_two_b5",
        "pixtral_mmproj",
        "pixtral_text",
        &["tall", "small"],
    ),
    (
        "pixtral12b_small",
        "pixtral12b_mmproj",
        "pixtral12b_text",
        &["small"],
    ),
    ("llava_small", "llava_mmproj", "pixtral12b_text", &["small"]),
    (
        "llava_large_b5",
        "llava_mmproj",
        "pixtral12b_text",
        &["large"],
    ),
    (
        "llava_two_b5",
        "llava_mmproj",
        "pixtral12b_text",
        &["tall", "small"],
    ),
    (
        "llava_norm_small",
        "llava_norm_mmproj",
        "pixtral12b_text",
        &["small"],
    ),
    (
        "idefics3_large",
        "idefics3_mmproj",
        "idefics3_text",
        &["large"],
    ),
    (
        "idefics3_two_b5",
        "idefics3_mmproj",
        "idefics3_text",
        &["tall", "small"],
    ),
    (
        "idefics3_strip",
        "idefics3_mmproj",
        "idefics3_text",
        &["strip"],
    ),
    (
        "idefics3_noedge_small",
        "idefics3_noedge_mmproj",
        "idefics3_text",
        &["small"],
    ),
    (
        "internvl_large",
        "internvl_mmproj",
        "internvl_text",
        &["large"],
    ),
    (
        "internvl_two_b5",
        "internvl_mmproj",
        "internvl_text",
        &["tall", "small"],
    ),
    (
        "internvl_small",
        "internvl_mmproj",
        "internvl_text",
        &["small"],
    ),
    (
        "internvl_qknorm_strip",
        "internvl_qknorm_mmproj",
        "internvl_text",
        &["strip"],
    ),
];

/// The golden named `name` from [`GOLDENS`], checked on the host.
fn check_named(name: &str) -> (f32, f64) {
    let (_, mmproj, text, images) = GOLDENS.iter().find(|g| g.0 == name).unwrap();
    check(name, mmproj, text, images)
}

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
    check_named("qwen2vl_small");
}

#[test]
fn qwen2vl_decodes_through_a_large_image_in_three_batches() {
    check_named("qwen2vl_large");
}

#[test]
fn qwen2vl_with_its_own_sections_decodes_through_an_image() {
    check_named("qwen2vl_sections");
}

#[test]
fn qwen25vl_rows_decode_through_the_qwen2vl_text_tower() {
    check_named("qwen25vl_wide");
}

#[test]
fn qwen3vl_decodes_through_a_small_image_with_deepstack() {
    check_named("qwen3vl_small");
}

#[test]
fn qwen3vl_decodes_through_a_large_image_with_deepstack() {
    check_named("qwen3vl_large");
}

#[test]
fn qwen3vl_decodes_the_same_in_batches_of_five() {
    check_named("qwen3vl_large_b5");
}

#[test]
fn qwen3vl_with_its_own_interleaved_sections_decodes_through_an_image() {
    check_named("qwen3vl_sections");
}

/// Two images with text between them, the first taller than wide: the
/// second starts at `2 + max(3, 8) + 3 = 13`, and the text after it 4
/// further on.
#[test]
fn qwen2vl_decodes_through_two_images_each_at_its_own_position() {
    check_named("qwen2vl_two");
}

/// Two images with no text between them: Qwen2.5-VL's windowed tower,
/// each image encoded alone, the second's `<|vision_start|>` joined to
/// the first's `<|vision_end|>` in one text chunk.
///
/// Sabotage: a marker's tokens not joined to the text chunk before them
/// (`tokenize`'s `add_text`); this and the next adjacent test go red.
#[test]
fn qwen25vl_decodes_through_two_adjacent_images() {
    check_named("qwen25vl_adjacent");
}

/// Three images, the prompt opening on the tall one, the last two
/// adjacent, with deepstack on every image's rows.
#[test]
fn qwen3vl_decodes_through_three_images() {
    check_named("qwen3vl_three");
}

/// The same in batches of five: text and image batches cut across every
/// chunk boundary.
#[test]
fn qwen3vl_decodes_through_three_images_in_batches_of_five() {
    check_named("qwen3vl_three_b5");
}

/// Two adjacent images of one size stay two chunks: libmtmd merges two
/// bitmaps into one temporal patch only when both are `mergeable`,
/// which only video frames are (`mtmd.cpp:260`, `:1688`).
#[test]
fn two_adjacent_images_of_one_size_are_two_images() {
    check_named("qwen3vl_same_adjacent");
}

/// Gemma 3 (docs/plans/multimodal.md, step 7): the image's 16 rows at
/// text positions 3 to 18, one per row (`MTMD_POS_TYPE_NORMAL`, the
/// `gemma3` tower's NEOX rope), unscaled, decoded with causal attention
/// off, through a text tower whose sliding window of 4 on layers 0 and
/// 2 is shorter than the image.
#[test]
fn gemma3_decodes_through_an_image_at_text_positions() {
    check_named("gemma3_small");
}

/// The image taller than wide, letterboxed across.
#[test]
fn gemma3_decodes_through_a_tall_image() {
    check_named("gemma3_tall");
}

/// In batches of five: each batch of the image sees itself whole and
/// the batches before it within the window, never the ones after
/// (`llama_set_causal_attn(false)` per `llama_decode`).
#[test]
fn gemma3_decodes_an_image_in_batches_of_five_each_non_causal() {
    check_named("gemma3_large_b5");
}

/// Two images, text between: the second starts 16 positions past the
/// first's start plus the text, as many as the first has rows.
#[test]
fn gemma3_decodes_through_two_images_in_batches_of_five() {
    check_named("gemma3_two_b5");
}

/// The rules Gemma 3's decode adds matter on these fixtures: the image
/// decoded causally, its rows scaled as the token lookup scales a
/// token's, or the text resumed `nx` on (the pooled side, as an M-RoPE
/// image would advance it) each miss libmtmd by far more than [`TOL`].
///
/// Sabotage: `VisionTower::decode_attention` answering `Causal` for
/// Gemma 3 turns every `gemma3_*` golden red at step 0; the `embd_rows`
/// refusal of `embedding_scale` restated for every layout refuses
/// them all.
#[test]
fn gemma3_rows_are_non_causal_unscaled_and_one_position_each() {
    for name in ["gemma3_small", "gemma3_large_b5", "gemma3_two_b5"] {
        let (_, mmproj, text, images) = GOLDENS.iter().find(|g| g.0 == name).unwrap();
        let g = golden(name);
        for edit in [Edit::Causal, Edit::ScaledRows, Edit::AdvanceByNx] {
            let got = run(mmproj, text, images, &g, edit, HOST);
            let w = common::worst_vs(&got.logits[0], &g.logits[0]);
            eprintln!("{name}: sabotage misses by {w}");
            assert!(w > 4.0 * TOL, "{name}: a sabotaged rule misses by only {w}");
        }
    }
}

/// Pixtral (docs/plans/multimodal.md, step 7) through Mistral Small
/// 3.1's `mistral3` text tower: no marker before the image, its 14 rows
/// (4 by 3 merged tokens and two `[IMG_BREAK]`s) at text positions 2 to
/// 15, `[IMG_END]` after (`mtmd.cpp:1210-1219`), decoded causally.
#[test]
fn pixtral_decodes_through_an_image_at_text_positions() {
    check_named("pixtral_small");
}

/// The image taller than wide: 4 by 10 merged tokens, nine breaks.
#[test]
fn pixtral_decodes_through_a_tall_image() {
    check_named("pixtral_tall");
}

/// The large image's 83 rows in batches of five, each causal.
#[test]
fn pixtral_decodes_an_image_in_batches_of_five() {
    check_named("pixtral_large_b5");
}

/// Two images, `[IMG]` between: the second starts as many positions past
/// the first as the first has rows.
#[test]
fn pixtral_decodes_through_two_images_in_batches_of_five() {
    check_named("pixtral_two_b5");
}

/// Pixtral 12B through its `llama` text tower: no merger, 6 by 4
/// patches and three breaks.
#[test]
fn pixtral12b_decodes_through_an_image_on_the_llama_tower() {
    check_named("pixtral12b_small");
}

/// The rules Pixtral's decode keeps matter on these fixtures: the image
/// decoded non-causally (Gemma 3's rule), or its rows scaled as Gemma's
/// token lookup scales a token's, each miss libmtmd by far more than
/// [`TOL`].
///
/// Sabotage: `VisionTower::decode_attention` answering `NonCausal` for
/// Pixtral turns every `pixtral*` golden red at step 0.
#[test]
fn pixtral_rows_are_causal_and_unscaled() {
    for name in ["pixtral_small", "pixtral_two_b5", "pixtral12b_small"] {
        let (_, mmproj, text, images) = GOLDENS.iter().find(|g| g.0 == name).unwrap();
        let g = golden(name);
        for edit in [Edit::NonCausal, Edit::ScaledRows] {
            let got = run(mmproj, text, images, &g, edit, HOST);
            let w = common::worst_vs(&got.logits[0], &g.logits[0]);
            eprintln!("{name}: sabotage misses by {w}");
            assert!(w > 4.0 * TOL, "{name}: a sabotaged rule misses by only {w}");
        }
    }
}

/// LLaVA 1.5 (docs/plans/multimodal.md, step 7) through a plain `llama`
/// text tower: the image's 64 rows at text positions with no marker on
/// either side (`mtmd.cpp:1053-1067` sets neither), decoded causally.
#[test]
fn llava_decodes_through_an_image_with_no_markers() {
    check_named("llava_small");
}

/// In batches of five, each causal.
#[test]
fn llava_decodes_an_image_in_batches_of_five() {
    check_named("llava_large_b5");
}

/// Two images with nothing between them, the prompt opening on the
/// first: with no marker, not one text token separates the two chunks.
#[test]
fn llava_decodes_through_two_adjacent_images_in_batches_of_five() {
    check_named("llava_two_b5");
}

/// Yi-VL's normed projector, 36 rows.
#[test]
fn llava_with_a_normed_projector_decodes_through_an_image() {
    check_named("llava_norm_small");
}

/// The rules LLaVA's decode keeps matter on these fixtures, as
/// [`pixtral_rows_are_causal_and_unscaled`] has it for Pixtral's.
///
/// Sabotage: `VisionTower::decode_attention` answering `NonCausal` for
/// LLaVA turns every `llava*` golden red at step 0.
#[test]
fn llava_rows_are_causal_and_unscaled() {
    for name in ["llava_small", "llava_two_b5", "llava_norm_small"] {
        let (_, mmproj, text, images) = GOLDENS.iter().find(|g| g.0 == name).unwrap();
        let g = golden(name);
        for edit in [Edit::NonCausal, Edit::ScaledRows] {
            let got = run(mmproj, text, images, &g, edit, HOST);
            let w = common::worst_vs(&got.logits[0], &g.logits[0]);
            eprintln!("{name}: sabotage misses by {w}");
            assert!(w > 4.0 * TOL, "{name}: a sabotaged rule misses by only {w}");
        }
    }
}

/// Idefics3 (SmolVLM; docs/plans/multimodal.md, step 7) through a `llama`
/// text tower: one image is seven chunks, six tiles row by row (3 across,
/// 2 down), each behind its row and column, a newline between the rows,
/// and the overview last, causal, at text positions.
///
/// Sabotage: `overview_first: true`, or the tile's row and column
/// swapped (`mmproj::markers`); red at the chunk lines.
#[test]
fn idefics3_decodes_through_an_image_of_seven_chunks() {
    check_named("idefics3_large");
}

/// Two images in one prompt, 2 by 3 tiles and 3 by 2, in batches of
/// five: each image's tiles keep their own grid and overview.
#[test]
fn idefics3_decodes_through_two_tiled_images_in_batches_of_five() {
    check_named("idefics3_two_b5");
}

/// A very elongated image: one row of tiles, so no row end at all.
#[test]
fn idefics3_decodes_through_an_elongated_image() {
    check_named("idefics3_strip");
}

/// An image that does not tile is still a 1 by 1 grid beside its
/// overview.
#[test]
fn idefics3_decodes_through_an_image_of_one_tile() {
    check_named("idefics3_noedge_small");
}

/// The rules Idefics3's and InternVL's decodes keep matter on these fixtures, as
/// [`pixtral_rows_are_causal_and_unscaled`] has it for Pixtral's.
#[test]
fn tiled_rows_are_causal_and_unscaled() {
    for name in ["idefics3_large", "idefics3_two_b5", "internvl_large"] {
        let (_, mmproj, text, images) = GOLDENS.iter().find(|g| g.0 == name).unwrap();
        let g = golden(name);
        for edit in [Edit::NonCausal, Edit::ScaledRows] {
            let got = run(mmproj, text, images, &g, edit, HOST);
            let w = common::worst_vs(&got.logits[0], &g.logits[0]);
            eprintln!("{name}: sabotage misses by {w}");
            assert!(w > 4.0 * TOL, "{name}: a sabotaged rule misses by only {w}");
        }
    }
}

/// InternVL (docs/plans/multimodal.md, step 7) through a `qwen2` text
/// tower: `<img>`, six tiles row by row and the overview with no token
/// between them, `</img>`, causal, at text positions.
///
/// Sabotage: `overview_first: true` (`mmproj::markers`): the chunks are
/// the same size, so the logits go red, not the chunk lines.
#[test]
fn internvl_decodes_through_seven_chunks_with_nothing_between() {
    check_named("internvl_large");
}

/// A tiled image (2 by 3) and one that is its overview alone, in one
/// prompt, in batches of five.
#[test]
fn internvl_decodes_through_a_tiled_image_and_a_whole_one() {
    check_named("internvl_two_b5");
}

#[test]
fn internvl_decodes_through_an_image_within_one_tile() {
    check_named("internvl_small");
}

#[test]
fn internvl_with_normed_q_and_k_decodes_through_an_elongated_image() {
    check_named("internvl_qknorm_strip");
}

/// Where the text resumes after each image decides every later image's
/// positions and every later token's: the text resumed `nx * ny` on, or
/// `nx` on, misses libmtmd by far more than [`TOL`] on the goldens with
/// more than one image. `qwen2vl_two` opens on the tall image, so only
/// `max(nx, ny)` places its second image.
///
/// Sabotage: `Edit::AdvanceByNx` advancing by `n_pos`; red at
/// `qwen2vl_two`. And `ImageRows::n_pos` returning `nx` turns every
/// golden holding `tall` red (`qwen2vl_two`, `qwen3vl_three`,
/// `qwen3vl_three_b5`, `qwen3vl_same_adjacent`) at their chunk lines.
#[test]
fn a_later_image_starts_after_the_earlier_ones_longer_side() {
    for name in ["qwen2vl_two", "qwen3vl_three"] {
        let (_, mmproj, text, images) = GOLDENS.iter().find(|g| g.0 == name).unwrap();
        let g = golden(name);
        for edit in [Edit::AdvanceByRows, Edit::AdvanceByNx] {
            let got = run(mmproj, text, images, &g, edit, HOST);
            let w = common::worst_vs(&got.logits[0], &g.logits[0]);
            eprintln!("{name}: advance sabotage misses by {w}");
            assert!(
                w > 4.0 * TOL,
                "{name}: a sabotaged advance misses by only {w}"
            );
        }
    }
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
            let got = run(mmproj, text, &["large"], &g, edit, HOST);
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
        attention: RowAttention::Causal,
    };
    let mut kv = common::graph_caches(&decoder);
    let err = eval_chunks(&decoder, &[Chunk::Image(img)], 0, 16, &mut kv).unwrap_err();
    assert!(err.contains("not this model's"), "{err}");
}

#[cfg(feature = "metal")]
#[path = "mtmd_decode_graphs/metal.rs"]
mod metal;
