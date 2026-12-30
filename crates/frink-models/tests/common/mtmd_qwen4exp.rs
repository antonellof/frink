//! Qwen4 through an image: its own engine, held to the same libmtmd
//! goldens as the generic decoder's text towers.
//!
//! What only this graph has, and the golden that sees it:
//!
//! - an image row is hashed as `ple.image_token_id`, or as the end token in
//!   a file that does not say (`qwen4exp_merged_*`);
//! - a token looks back by position, and finds an image at all of those it
//!   spans (`qwen4exp_two`, two images with nothing between them);
//! - the rows an ubatch cuts off from their image are hashed after the
//!   text in front of it (`*_b5`: 35 rows in batches of 5);
//! - a block of the indexer is rows of the cache, some of an image and some
//!   of the text beside it, and its key is rotated with its first row's
//!   time on the fourth stream too, which the fixtures' sections use.

use super::mmproj::fixture;
use super::mtmd_golden::*;
use frink_models::mmproj::cursor::{ChunkRun, Cursor};
use frink_models::mmproj::decode::eval_run;
use frink_models::mmproj::decode::{Chunk, EncoderDevice};
use frink_models::{Engine, Qwen4expEngine};

include!("mmproj_qwen4exp_goldens.rs");

const MMPROJ: &str = "qwen4exp_mmproj";
pub const PLAIN: &str = "qwen4exp_vision";
const MERGED: &str = "qwen4exp_merged_vision";

pub const GOLDENS: [GoldenRow; 6] = [
    ("qwen4exp_large", MMPROJ, PLAIN, &["large"]),
    ("qwen4exp_large_b5", MMPROJ, PLAIN, &["large"]),
    ("qwen4exp_two", MMPROJ, PLAIN, &["small", "tall"]),
    ("qwen4exp_apart", MMPROJ, PLAIN, &["tall", "small"]),
    ("qwen4exp_merged_small", MMPROJ, MERGED, &["small"]),
    ("qwen4exp_merged_two_b5", MMPROJ, MERGED, &["tall", "large"]),
];

/// `chunks` and the 32 tokens after them.
fn decode(engine: &Qwen4expEngine, chunks: &[Chunk], g: &Golden) -> Run {
    let mut state = engine.new_state();
    let evaluated = {
        let mut target = engine.image_target(&mut state).expect("it takes images");
        let run = ChunkRun::from_start(Cursor::default());
        eval_run(&mut *target, chunks, run, g.n_batch).unwrap()
    };
    let mut logits = vec![evaluated.logits];
    // Fed the golden's own tokens; the rows' choices are compared to them.
    for (i, &token) in g.tokens[..g.tokens.len() - 1].iter().enumerate() {
        logits.push(engine.forward_token(token, evaluated.n_past + i, &mut state));
    }
    Run {
        chunks: chunk_lines(chunks, engine.embedding_rows().layout),
        n_past: evaluated.n_past,
        tokens: logits.iter().map(|row| super::argmax(row)).collect(),
        logits,
        kv: Vec::new(),
    }
}

/// The worst |frink - libllama| logit, given libmtmd's own rows. The rows of
/// frink's tower are within [`TOL`] of them, as every tower's, and this small
/// random model carries that far: the indexer turns it into another choice of
/// blocks. So the tower and the decode are each held to their own golden.
pub const ROWS_TOL: f32 = 5e-4;

/// libmtmd's rows for `image`.
fn libmtmd_rows(image: &str) -> &'static [f32] {
    match image {
        "small" => &QWEN4EXP_SMALL_GOLDEN,
        "large" => &QWEN4EXP_LARGE_GOLDEN,
        "tall" => &QWEN4EXP_TALL_GOLDEN,
        other => panic!("no golden rows for {other}"),
    }
}

/// `row`'s golden, and its chunks with libmtmd's rows for the images.
fn prompt((name, mmproj, text, images): GoldenRow) -> (Golden, Vec<Chunk>) {
    let g = golden(name);
    let path = fixture(&format!("{text}_tiny.gguf"));
    let mut chunks = chunks_of(mmproj, &path, images, &g, EncoderDevice::Cpu);
    let mut names = images.iter();
    for chunk in &mut chunks {
        if let Chunk::Image(img) = chunk {
            let want = libmtmd_rows(names.next().unwrap());
            let off = super::worst_vs(&img.data, want);
            assert!(off <= TOL, "{name}: the tower's rows are off by {off}");
            img.data = want.to_vec();
        }
    }
    (g, chunks)
}

/// The goldens with batches of at most `rows`, on `engine_of`'s engine.
pub fn hold(rows: usize, tol: f32, engine_of: impl Fn(&str) -> Qwen4expEngine) {
    let narrow = |row: &GoldenRow| golden(row.0).n_batch <= rows;
    for row in GOLDENS.into_iter().filter(narrow) {
        let (g, chunks) = prompt(row);
        let got = decode(&engine_of(row.2), &chunks, &g);
        let (worst, kl) = judge(row.0, &g, &got, tol);
        eprintln!("{}: worst {worst:.3e}, max KL {kl:.3e}", row.0);
    }
}
