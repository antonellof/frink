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

#![cfg(not(any(
    feature = "metal",
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan"
)))]

mod common;

use common::mmproj::{fixture, read_ppm};
use frink_models::mmproj::config::VisionTower;
use frink_models::mmproj::decode::{
    eval_chunks, tokenize, Chunk, ImageRows, PromptText, DEFAULT_MEDIA_MARKER,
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

struct Run {
    chunks: Vec<String>,
    n_past: usize,
    tokens: Vec<usize>,
    logits: Vec<Vec<f32>>,
}

fn run(mmproj: &str, text: &str, image: &str, g: &Golden, edit: Edit) -> Run {
    let tower = VisionTower::open(fixture(&format!("{mmproj}_tiny.gguf"))).unwrap();
    let rows = tower
        .encode_image(&read_ppm(&format!("{image}.ppm")))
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
        logits.push(decoder.forward_batch_last(&[next], pos, &mut kv));
        pos += 1;
    }
    Run {
        chunks: lines,
        n_past: evaluated.n_past,
        tokens,
        logits,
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
            }
        }
    }
    frink_models::mmproj::decode::Evaluated { logits, n_past }
}

/// The worst logit difference and KL over every step, after checking
/// the chunks, the position and the tokens.
fn check(name: &str, mmproj: &str, text: &str, image: &str) -> (f32, f64) {
    let g = golden(name);
    let got = run(mmproj, text, image, &g, Edit::None);
    assert_eq!(got.chunks, g.chunks, "{name}: mtmd_tokenize's chunks");
    assert_eq!(
        got.n_past, g.n_past,
        "{name}: the position after the prompt"
    );
    let mut worst = 0f32;
    let mut kl = 0f64;
    for (step, (a, b)) in got.logits.iter().zip(&g.logits).enumerate() {
        let w = common::worst_vs(a, b);
        assert!(w <= TOL, "{name}: step {step} logits off by {w}");
        worst = worst.max(w);
        kl = kl.max(common::kl_vs_golden(a, b));
    }
    assert_eq!(got.tokens, g.tokens, "{name}: greedy tokens");
    eprintln!("{name}: worst {worst:.3e}, max KL {kl:.3e}");
    (worst, kl)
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
            let got = run(mmproj, text, "large", &g, edit);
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
