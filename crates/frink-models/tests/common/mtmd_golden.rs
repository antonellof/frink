//! `tools/oracle/mtmd_decode`'s goldens, for the test binaries that decode
//! through an image: the file, its prompt in chunks, and the comparison.

use super::mmproj::{fixture, read_ppm};
use frink_models::decoder::RowLayout;
use frink_models::mmproj::config::VisionTower;
use frink_models::mmproj::decode::{
    tokenize, Chunk, ChunkRows, EncoderDevice, PromptText, TextVocab, DEFAULT_MEDIA_MARKER,
};
use frink_models::tokenizer::{GgufSpmTokenizer, SpecialTokens};

/// The image rows carry the mmproj's own spread (5e-3 against libmtmd,
/// `super::mmproj::TOL`) into the text model, so the logits are held to
/// the same line rather than to `GRAPH_TOL`.
pub const TOL: f32 = 5e-3;

pub struct Golden {
    pub prompt: String,
    pub n_batch: usize,
    pub chunks: Vec<String>,
    pub n_past: usize,
    pub tokens: Vec<usize>,
    pub logits: Vec<Vec<f32>>,
}

pub fn golden(name: &str) -> Golden {
    golden_in("mtmd_decode", name)
}

pub fn golden_in(dir: &str, name: &str) -> Golden {
    let text = std::fs::read_to_string(fixture(&format!("{dir}/{name}.txt"))).unwrap();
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
pub fn chunk_lines(chunks: &[Chunk], layout: RowLayout) -> Vec<String> {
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

pub struct Run {
    pub chunks: Vec<String>,
    pub n_past: usize,
    pub tokens: Vec<usize>,
    pub logits: Vec<Vec<f32>>,
    /// The caches after the decode, for the Metal test's evidence.
    #[cfg_attr(not(feature = "metal"), allow(dead_code))]
    pub kv: Vec<frink_core::cache::KvCache>,
}

/// One golden: its name, projector, text tower and images, in prompt
/// order.
pub type GoldenRow = (
    &'static str,
    &'static str,
    &'static str,
    &'static [&'static str],
);

/// `g`'s prompt over `images` in chunks, for the text model at `path`.
pub fn chunks_of(
    mmproj: &str,
    path: &std::path::Path,
    images: &[&str],
    g: &Golden,
    encoder: EncoderDevice,
) -> Vec<Chunk> {
    let tower = VisionTower::open(fixture(&format!("{mmproj}_tiny.gguf"))).unwrap();
    // One encode per image or tile, as libmtmd encodes them: no served
    // graph batches images (`support_batch` is false for them).
    let images = images
        .iter()
        .map(|image| {
            tower
                .encode_image_on(&read_ppm(&format!("{image}.ppm")), encoder)
                .unwrap()
        })
        .collect();

    let file = frink_gguf::GgufFile::open(path).unwrap();
    let tok = GgufSpmTokenizer::from_gguf(&file).unwrap();
    let encode = |t: &str, s: SpecialTokens| -> Vec<usize> {
        tok.encode(t, s).into_iter().map(|i| i as usize).collect()
    };
    let vocab = TextVocab {
        encode: &encode,
        find: &|t| tok.find_piece(t).map(|id| id as usize),
    };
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
    tokenize(&prompt, images, &tower.image_markers(), &vocab).unwrap()
}

/// The worst logit difference and KL of `got`, which is `g` in all else.
pub fn judge(name: &str, g: &Golden, got: &Run, tol: f32) -> (f32, f64) {
    assert_eq!(got.chunks, g.chunks, "{name}: mtmd_tokenize's chunks");
    assert_eq!(
        got.n_past, g.n_past,
        "{name}: the position after the prompt"
    );
    let mut worst = 0f32;
    let mut kl = 0f64;
    for (step, (a, b)) in got.logits.iter().zip(&g.logits).enumerate() {
        let w = super::worst_vs(a, b);
        assert!(w <= tol, "{name}: step {step} logits off by {w}");
        worst = worst.max(w);
        kl = kl.max(super::kl_vs_golden(a, b));
    }
    assert_eq!(got.tokens, g.tokens, "{name}: greedy tokens");
    eprintln!("{name}: worst {worst:.3e}, max KL {kl:.3e}");
    (worst, kl)
}
