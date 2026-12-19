//! The MiniCPM-V vision encoder held to libmtmd's image embeddings:
//! issue #407, docs/plans/multimodal.md, step 7.
//!
//! The goldens (`common/mmproj_minicpmv_goldens.rs`) are what
//! `tools/oracle/mtmd_embd.cpp` prints for a fixture and an image: every
//! row of every chunk in the order the prompt holds them, the overview
//! and then the slices row by row. They are of the version 3 file;
//! versions 2 and 5, whose files leave the query count out, are held by
//! their decodes (`tests/mtmd_decode_graphs/tiled.rs`), and 4, 6 and
//! 100045, which nothing upstream tells from 3 and 5, here by being the
//! same tower.
//!
//! Of at most 6 slices of about 48x48, `grid` (165x143) is cut 3 across
//! and 2 down, `thread` (800x1) 2 by 1 at the pixel cap, and `square`
//! (60x60) is a tie that goes to 1 by 2; `small` (31x19) is its overview
//! alone.
//!
//! Fixtures:
//!
//! ```sh
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_minicpmv_mmproj_fixture.py \
//!     crates/frink-models/tests/fixtures/minicpmv26_mmproj_tiny.gguf
//! ... crates/frink-models/tests/fixtures/minicpmv25_mmproj_tiny.gguf --v25
//! ... crates/frink-models/tests/fixtures/minicpmv40_mmproj_tiny.gguf --v40
//! ... crates/frink-models/tests/fixtures/minicpmv_text_tiny.gguf --text
//! ```

mod common;

use common::mmproj::{fixture, parts, read_ppm, refusal, rewrite, variant, worst, TOL};
use frink_gguf::GgufValue;
use frink_models::mmproj::config::{FfnOp, MmprojError, VisionTower};
use frink_models::mmproj::minicpmv::{MiniCpmVision, Version};
use frink_models::mmproj::ops::{Matrix, NormKind};
use frink_models::mmproj::preprocess::Resize;
use frink_models::mmproj::projector::Projector;
use frink_models::mmproj::siglip::Positions;
use frink_models::mmproj::tiles::{ImageParts, TileResize, TileRule};

include!("common/mmproj_minicpmv_goldens.rs");

const V26: &str = "minicpmv26_mmproj_tiny.gguf";
const V25: &str = "minicpmv25_mmproj_tiny.gguf";
const V40: &str = "minicpmv40_mmproj_tiny.gguf";
const VERSION_KEY: &str = "clip.minicpmv_version";
const QUERY_KEY: &str = "clip.minicpmv_query_num";
const SLICES_KEY: &str = "clip.vision.max_slice_nums";

fn minicpmv(path: impl AsRef<std::path::Path>) -> MiniCpmVision {
    match VisionTower::open(path).unwrap() {
        VisionTower::MiniCpm(v) => *v,
        other => panic!("not a MiniCPM-V tower: {other:?}"),
    }
}

/// `src` with `meta` edited, loaded.
fn edited(src: &str, tag: &str, meta: &[(&str, Option<GgufValue>)]) -> MiniCpmVision {
    let path = variant(src, tag, meta, &[], None);
    let tower = minicpmv(&path);
    let _ = std::fs::remove_file(&path);
    tower
}

/// Every part's rows in prompt order: the overview, then the slices.
fn encode(tower: &MiniCpmVision, image: &str) -> Vec<f32> {
    parts(&tower.hparams, image)
        .iter()
        .flat_map(|part| tower.encode(part).unwrap())
        .collect()
}

fn check(image: &str, golden: &[f32]) {
    let d = worst(&encode(&minicpmv(fixture(V26)), image), golden);
    eprintln!("{V26} {image}: worst {d:e}");
    assert!(d <= TOL, "{V26} {image}: max |delta| {d:e} over {TOL:e}");
}

/// 3 slices across, 2 down, each 60x42.
#[test]
fn the_image_of_six_slices_matches_libmtmd() {
    check("grid.ppm", &MINICPMV_GRID_GOLDEN);
}

/// Two grids equally near the aspect: the first listed, 1 by 2.
#[test]
fn the_image_two_grids_tie_on_matches_libmtmd() {
    check("square.ppm", &MINICPMV_SQUARE_GOLDEN);
}

/// 800x1: an overview and slices whose long edge the pixel cap cuts, to
/// more patches than the position table has columns.
#[test]
fn a_very_elongated_image_matches_libmtmd() {
    check("thread.ppm", &MINICPMV_THREAD_GOLDEN);
}

/// Within a slice on both sides: the overview alone, stretched square.
#[test]
fn an_image_within_one_slice_matches_libmtmd() {
    check("small.ppm", &MINICPMV_SMALL_GOLDEN);
}

#[test]
fn the_minicpmv_mmproj_loads_its_own_parts() {
    let tower = minicpmv(fixture(V26));
    let hp = &tower.hparams;
    assert_eq!(hp.projector, Projector::Resampler);
    assert_eq!((hp.norm, hp.ffn_op), (NormKind::Layer, FfnOp::Gelu));
    assert_eq!((hp.n_merge, tower.n_tokens()), (1, 6));
    assert!(tower.tower.class_embd.is_none());
    assert!(matches!(
        tower.tower.pos_embd,
        Some(Positions::Buckets { side: 70, .. })
    ));
    assert!(matches!(tower.resampler.proj.w, Matrix::F16 { .. }));
    let slices = |max_slices| {
        Resize::Tiles(TileResize {
            side: 48,
            rule: TileRule::Uhd {
                align: 6,
                max_slices,
            },
        })
    };
    assert_eq!(hp.resize, slices(6));
    // The other files name no limit: 9.
    assert_eq!(minicpmv(fixture(V40)).hparams.resize, slices(9));
    let text = frink_gguf::GgufFile::open(fixture("minicpmv_text_tiny.gguf")).unwrap();
    let n_embd = text.metadata_u64("llama.embedding_length").unwrap() as usize;
    assert_eq!(tower.n_embd_out(), n_embd);
}

/// What each `clip.minicpmv_version` the pin takes decides: the queries
/// of a file that does not count them, and the markers. A file that does
/// count them has that many whatever its version, and no version moves
/// the graph.
///
/// Sabotage: 64 for version 2, or 100045 left out of `Version::of`.
#[test]
fn every_version_has_its_query_count_and_its_markers() {
    use GgufValue::{I32, U32};
    let (image, slice) = (&["<image>"][..], &["<slice>"][..]);
    let want = encode(&minicpmv(fixture(V26)), "square.ppm");
    for (key, queries) in [
        (None, 96),
        (Some(0), 96),
        (Some(2), 96),
        (Some(3), 64),
        (Some(4), 64),
        (Some(5), 64),
        (Some(6), 64),
        (Some(100045), 64),
    ] {
        let version = [(VERSION_KEY, key.map(I32))];
        // The file whose query tensor has the version's default count
        // loads without a count, and with a count of 0; the other's
        // tensor is not that long.
        let (right, wrong) = if queries == 96 {
            (V25, V40)
        } else {
            (V40, V25)
        };
        let tower = edited(right, "version", &version);
        assert_eq!(tower.n_tokens(), queries, "{key:?}");
        let zero = [version[0].clone(), (QUERY_KEY, Some(U32(0)))];
        assert_eq!(edited(right, "zero", &zero).n_tokens(), queries, "{key:?}");
        let path = variant(wrong, "count", &version, &[], None);
        let err = VisionTower::open(&path).unwrap_err().to_string();
        let _ = std::fs::remove_file(&path);
        assert!(
            err.contains(&format!("the file's keys say {queries}")),
            "{err}"
        );

        // Stated: six, the same rows as version 3's golden file.
        let stated = edited(V26, "stated", &version);
        assert_eq!(stated.n_tokens(), 6, "{key:?}");
        assert_eq!(encode(&stated, "square.ppm"), want, "{key:?}");

        let v25 = matches!(key, None | Some(0 | 2));
        assert_eq!(stated.version == Version::V25, v25, "{key:?}");
        let markers = VisionTower::MiniCpm(Box::new(stated)).image_markers();
        assert_eq!((markers.begin, markers.end), ("", ""));
        let t = markers.tiles.unwrap();
        assert!(t.overview_first);
        assert_eq!(t.overview_begin, image);
        let begin = match t.tile_begin {
            frink_models::mmproj::decode::TileBegin::Tokens(b) => b,
            other => panic!("{other:?}"),
        };
        assert_eq!(begin, if v25 { image } else { slice }, "{key:?}");
        assert_eq!(t.grid_begin.is_empty(), !v25, "{key:?}");
    }
    // 1 is MiniCPM-V 2, whose preprocessor and projector the pin dropped.
    for bad in [1, 7, 46, 100046, -1] {
        let path = variant(
            V26,
            "badversion",
            &[(VERSION_KEY, Some(I32(bad)))],
            &[],
            None,
        );
        let err = VisionTower::open(&path).unwrap_err().to_string();
        let _ = std::fs::remove_file(&path);
        assert!(err.contains("clip.minicpmv_version"), "{bad}: {err}");
    }
}

/// The fixture tells the candidate forms apart: each change below misses
/// libmtmd by far more than [`TOL`].
#[test]
fn the_buckets_the_positions_and_the_queries_decide_the_rows() {
    let whole = minicpmv(fixture(V26));
    let e = whole.hparams.n_embd;
    let misses = |what: &str, got: &[f32]| {
        let d = worst(got, &MINICPMV_GRID_GOLDEN);
        eprintln!("{what}: misses by {d:e}");
        assert!(d > 4.0 * TOL, "{what}: misses by only {d:e}");
    };
    let Some(Positions::Buckets { side, data }) = &whole.tower.pos_embd else {
        panic!("a table");
    };
    // Other rules for the table's row, over each part's own grid: the
    // rows laid out per patch, which `Positions::PerRow` would add as
    // they come were the slice square. Here the table itself is redrawn
    // so the floor upstream takes lands on the other rule's row.
    type Rule = fn(usize, usize) -> usize;
    let rules: [(&str, Rule); 2] = [
        ("the nearest row of the table", |i, n| {
            (70.0 * i as f64 / n as f64).round() as usize
        }),
        ("the patch's own index", |i, _| i),
    ];
    for (what, rule) in rules {
        let mut got = Vec::new();
        for part in parts(&whole.hparams, "grid.ppm") {
            let (nx, ny) = (part.width / 6, part.height / 6);
            let mut table = data.clone();
            for y in 0..ny {
                for x in 0..nx {
                    let to = (70 * y / ny) * side + 70 * x / nx;
                    let from = rule(y, ny) * side + rule(x, nx);
                    table[to * e..(to + 1) * e].copy_from_slice(&data[from * e..(from + 1) * e]);
                }
            }
            let mut tower = whole.clone();
            tower.tower.pos_embd = Some(Positions::Buckets {
                side: *side,
                data: table,
            });
            got.extend(tower.encode(&part).unwrap());
        }
        misses(what, &got);
    }

    // The first query in every query's place.
    let mut tower = whole.clone();
    let w = tower.n_embd_out();
    let first = tower.resampler.query[..w].to_vec();
    tower.resampler.query = first.repeat(tower.n_tokens());
    misses("one query repeated", &encode(&tower, "grid.ppm"));

    // `kv` transposed in effect: the values' norm taking the queries'.
    let mut tower = whole.clone();
    tower.resampler.ln_kv = tower.resampler.ln_q.clone();
    misses(
        "the queries' norm for the keys'",
        &encode(&tower, "grid.ppm"),
    );
}

/// Every MiniCPM-V variant the graph would build differently, and this
/// build does not, stops by name. The unedited copy loads, so each
/// refusal is its edit's.
#[test]
fn a_minicpmv_variant_this_build_does_not_run_is_refused_by_name() {
    edited(V26, "same", &[]);
    let pinpoints = [(
        "clip.vision.image_grid_pinpoints",
        Some(GgufValue::Array(vec![
            GgufValue::I32(48),
            GgufValue::I32(96),
        ])),
    )];
    let silu = [
        ("clip.use_gelu", None),
        ("clip.use_silu", Some(GgufValue::Bool(true))),
    ];
    for (tag, meta, want) in [
        (
            "v1",
            &[(VERSION_KEY, Some(GgufValue::I32(1)))][..],
            "resampler with clip.minicpmv_version 1",
        ),
        (
            "nogelu",
            &[("clip.use_gelu", None)],
            "resampler without clip.use_gelu",
        ),
        ("silu", &silu, "resampler with clip.use_silu"),
        (
            "size",
            &[("clip.vision.image_size", Some(GgufValue::U32(50)))],
            "resampler with an image of 50 in patches of 6",
        ),
        (
            "pins",
            &pinpoints,
            "resampler with clip.vision.image_grid_pinpoints",
        ),
        (
            "maxslices",
            &[(SLICES_KEY, Some(GgufValue::U32(u32::MAX)))],
            "max_slice_nums 4294967295",
        ),
    ] {
        let msg = refusal(variant(V26, tag, meta, &[], None));
        assert!(msg.contains(want), "{tag}: {msg}");
    }
    for (tag, extra, want) in [
        ("class", "v.class_embd", "resampler with v.class_embd"),
        (
            "other",
            "resampler.other.weight",
            "resampler with tensor resampler.other.weight",
        ),
    ] {
        let msg = refusal(variant(V26, tag, &[], &[], Some(extra)));
        assert!(msg.contains(want), "{tag}: {msg}");
    }
    // Heads are 128 wide whatever the text model's width.
    let msg = refusal(rewrite(V26, "width", &[], |tensors| {
        let t = tensors
            .iter_mut()
            .find(|t| t.0 == "resampler.proj.weight")
            .unwrap();
        t.1 = vec![256, 200];
        t.3.truncate(256 * 200 * 2);
    }));
    assert!(msg.contains("resampler of width 200"), "{msg}");
    // The older table the pin no longer names (`mtmd-impl.h`) is dead.
    let path = variant(V26, "posembed", &[], &[], Some("resampler.pos_embed"));
    minicpmv(&path);
    let _ = std::fs::remove_file(&path);
}

/// Files libmtmd fails on too: the tensors its loader requires or its
/// graph asserts, the positions it never reads among them, and queries
/// that are not as many as the file's keys say.
#[test]
fn a_minicpmv_mmproj_libmtmd_rejects_is_invalid() {
    for name in [
        "v.position_embd.weight",
        "resampler.query",
        "resampler.kv.weight",
        "resampler.attn.k.bias",
        "resampler.attn.out.weight",
        "resampler.ln_post.weight",
        "resampler.pos_embed_k",
        "resampler.proj.weight",
    ] {
        let path = variant(V26, "gone", &[], &[name], None);
        let err = VisionTower::open(&path).unwrap_err();
        let _ = std::fs::remove_file(&path);
        assert!(matches!(err, MmprojError::Invalid(_)), "{err}");
        assert!(err.to_string().contains(name), "{err}");
    }
    let path = variant(
        V26,
        "queries",
        &[(QUERY_KEY, Some(GgufValue::U32(5)))],
        &[],
        None,
    );
    let err = VisionTower::open(&path).unwrap_err();
    let _ = std::fs::remove_file(&path);
    assert!(
        err.to_string()
            .contains("holds 6 queries where the file's keys say 5"),
        "{err}"
    );
}

/// What an image is planned as from its size is what the preprocessor
/// makes of its pixels: the grid, and slices and an overview of sizes of
/// their own.
///
/// Sabotage: `<=` for `<` in `closest_grid` (the tie goes to 2 by 1).
#[test]
fn an_image_is_planned_as_the_parts_it_becomes() {
    let six = minicpmv(fixture(V26)).hparams.resize;
    let nine = minicpmv(fixture(V40)).hparams.resize;
    for (image, resize, want) in [
        ("small", &six, None),
        ("grid", &six, Some((3, 2, (42, 54), (48, 42)))),
        ("grid", &nine, Some((3, 3, (48, 42), (48, 42)))),
        ("square", &six, Some((1, 2, (66, 36), (48, 48)))),
        ("strip", &six, Some((2, 1, (120, 18), (150, 12)))),
        ("thread", &six, Some((2, 1, (516, 6), (516, 6)))),
        ("tall", &six, Some((1, 2, (42, 54), (30, 72)))),
        ("wide", &six, Some((4, 1, (42, 54), (78, 30)))),
    ] {
        let img = read_ppm(&format!("{image}.ppm"));
        let cut = resize.apply(&img).unwrap();
        let cut = cut.try_map(|p| Ok::<_, ()>((p.width, p.height))).unwrap();
        let plan = resize.plan(img.width, img.height).unwrap();
        assert_eq!(plan, cut, "{image}");
        let got = match plan {
            ImageParts::One(size) => {
                assert_eq!(size, (48, 48), "{image}");
                None
            }
            ImageParts::Tiled {
                cols,
                rows,
                tiles,
                overview,
            } => Some((cols, rows, tiles[0], overview)),
        };
        assert_eq!(got, want, "{image}");
    }
    // Past a slice on one edge, though fewer pixels than one holds: one
    // slice is never a grid, so two, as libmtmd cuts it.
    let ImageParts::Tiled { cols, rows, .. } = six.plan(50, 40).unwrap() else {
        panic!("50x40 taken whole");
    };
    assert_eq!((cols, rows), (2, 1));
}
