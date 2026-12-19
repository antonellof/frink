//! The projectors that cut an image into tiles, each tile an image chunk
//! of its own (docs/plans/multimodal.md, step 7): Idefics3, InternVL and
//! LLaVA 1.6.

use super::*;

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

/// The rules the tiled projectors' decodes keep matter on these fixtures, as
/// [`super::pixtral_rows_are_causal_and_unscaled`] has it for Pixtral's.
#[test]
fn tiled_rows_are_causal_and_unscaled() {
    for name in [
        "idefics3_large",
        "idefics3_two_b5",
        "internvl_large",
        "llava16_large",
    ] {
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

/// LLaVA 1.6 through a `llama` text tower: six tiles row by row (3
/// across, 2 down) and the overview last, with not one token around or
/// between them. The Hugging Face model has the overview first and a
/// learned embedding after each row; the pin has neither.
///
/// Sabotage: `overview_first: true` (`mmproj::markers`): the chunks are
/// the same size, so the logits go red, not the chunk lines.
#[test]
fn llava16_decodes_through_its_tiles_and_then_the_overview() {
    check_named("llava16_large");
}

/// A tiled image (2 by 3) and one that is its overview alone, in one
/// prompt, in batches of five.
#[test]
fn llava16_decodes_through_a_tiled_image_and_a_whole_one() {
    check_named("llava16_two_b5");
}

/// An image two pinpoints hold equally well: cut by the earlier.
#[test]
fn llava16_decodes_through_an_image_two_pinpoints_tie_on() {
    check_named("llava16_square");
}
