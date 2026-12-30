//! Qwen4 through an image, on the host
//! (`tests/common/mtmd_qwen4exp.rs` says what the goldens tell apart).

use super::*;
use common::mtmd_qwen4exp::{hold, PLAIN, ROWS_TOL};
use frink_models::mmproj::cursor::{ChunkRun, Cursor};
use frink_models::mmproj::decode::eval_run;
use frink_models::Engine;

/// Sabotage: any of the rules above; red.
#[test]
fn qwen4_decodes_through_an_image_as_libmtmd_does() {
    hold(usize::MAX, ROWS_TOL, |text| {
        common::qwen4exp::load(text, None)
    });
}

/// An image longer than an ubatch is cut where llama.cpp cuts it, at 512
/// rows, whatever `-b` allows: the n-gram hash sees the cut.
///
/// Sabotage: decode the rows in one batch in `Images::image`; red.
#[test]
fn a_long_image_is_cut_at_the_ubatch() {
    let engine = common::qwen4exp::load(PLAIN, None);
    let (nx, ny, width) = (30, 20, engine.embedding_rows().width);
    let rows = (0..nx * ny * width).map(|i| (i as f32 * 0.37).sin() * 0.1);
    let chunks = [
        Chunk::Text(vec![1, 9, 17].into()),
        Chunk::Image(ImageRows {
            data: rows.collect(),
            width,
            nx,
            ny,
            attention: RowAttention::Causal,
        }),
        Chunk::Text(vec![11].into()),
    ];
    let logits = |n_batch: usize| {
        let mut state = engine.new_state();
        let mut target = engine.image_target(&mut state).unwrap();
        let run = ChunkRun::from_start(Cursor::default());
        eval_run(&mut *target, &chunks, run, n_batch)
            .unwrap()
            .logits
    };
    assert_eq!(logits(2048), logits(512));
    assert_ne!(logits(2048), logits(500), "the cut is part of the answer");
}
