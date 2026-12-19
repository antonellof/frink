use super::*;
use crate::models::deepseek4::load::read_hparams;
use crate::models::deepseek4::load::tests::Edited;
use crate::models::deepseek4::Deepseek4Hparams;
use GgufValue::{Array, F32, I32, U32, U64};

fn fixture() -> ShardedGguf {
    ShardedGguf::open(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/deepseek41_tiny.gguf"
    ))
    .unwrap()
}

type Edit<'a> = (&'a str, Option<GgufValue>);

fn read(file: &ShardedGguf, edits: &[Edit<'_>]) -> Result<Deepseek4Hparams, LoadError> {
    let edits = edits.iter().map(|(k, v)| (key(k), v.clone())).collect();
    read_hparams(&Edited { file, edits }, DEEPSEEK41_ARCH).map(|h| h.hp)
}

fn u32s(v: &[u32]) -> Option<GgufValue> {
    Some(Array(v.iter().map(|&x| U32(x)).collect()))
}

fn u64s(v: &[u64]) -> Option<GgufValue> {
    Some(Array(v.iter().map(|&x| U64(x)).collect()))
}

const PRIMES: [u64; 8] = [53, 59, 61, 67, 71, 73, 79, 83];

/// `PRIMES` with entry `i` replaced.
fn primes(i: usize, value: u64) -> Option<GgufValue> {
    let mut v = PRIMES;
    v[i] = value;
    u64s(&v)
}

#[test]
fn each_layer_reads_the_latest_source_at_or_before_it() {
    let hp = read(&fixture(), &[]).expect("the fixture's own header reads");
    let got: Vec<Option<(usize, usize, Option<usize>)>> = hp
        .history
        .iter()
        .map(|h| h.map(|h| (h.geometry.ratio, h.rows, h.select)))
        .collect();
    assert_eq!(
        got,
        [
            None,
            Some((2, 1, Some(1))),
            Some((2, 1, Some(1))),
            Some((2, 3, Some(3))),
            Some((2, 3, Some(4))),
            Some((1, 5, Some(5))),
            Some((1, 5, Some(6))),
            Some((1, 5, Some(6))),
            Some((1, 5, Some(8))),
            None,
        ]
    );
    assert_eq!(hp.n_hash_layers, 0);
    assert_eq!(hp.tail_start, Some(6));
}

/// Everything upstream throws on, and what it leaves unspecified, is
/// refused with the key's own name.
#[test]
fn a_header_this_graph_cannot_run_is_refused_by_name() {
    const ROWS: &str = "attention.kv_source_layers";
    const SELECT: &str = "attention.indexer.source_layers";
    const CAND: &str = "attention.indexer.candidate_source_layer";
    const RUNS: &str = "attention.indexer.candidate_top_k_blocks";
    const RUN: &str = "attention.indexer.candidate_block_size";
    const BUCKETS: &str = "ple.head_vocab_sizes";
    let file = fixture();
    let refused = |edits: &[Edit<'_>], says: &str| {
        let Err(err) = read(&file, edits) else {
            panic!("{edits:?} must be refused");
        };
        let err = err.to_string();
        assert!(err.contains(says), "{edits:?}: {err}");
    };
    for (k, v, says) in [
        (ROWS, None, ROWS),
        (ROWS, u32s(&[1, 3, 10]), ROWS),
        (ROWS, u32s(&[0, 1, 3, 5]), "ratio is 0"),
        (ROWS, u32s(&[3, 5]), "layer 1"),
        // Layer 5's blocks are single tokens, and layer 3's are pairs.
        (ROWS, u32s(&[1, 3]), "layer 5"),
        (SELECT, None, SELECT),
        (SELECT, u32s(&[1, 3, 4, 5, 6, 99]), SELECT),
        // Layer 3's blocks, and a choice made among layer 1's.
        (SELECT, u32s(&[1, 4, 5, 6, 8]), "layer 3"),
        (
            "attention.compress_ratios",
            u32s(&[0, 2, 2, 2, 2, 4, 1, 1, 1, 0]),
            "compression ratio 4",
        ),
        ("attention.indexer.top_k", Some(U32(0)), "zero count"),
        (CAND, Some(U32(7)), CAND),
        (CAND, Some(U32(10)), CAND),
        // Layers 5 to 8 choose among another ratio's blocks.
        (CAND, Some(U32(1)), CAND),
        (RUNS, Some(U32(0)), RUNS),
        (RUNS, None, RUNS),
        (RUN, Some(U32(0)), RUN),
        // One run, and the newest may hold a single row.
        (RUNS, Some(U32(1)), "unspecified"),
        ("ple.layers", u32s(&[1, 10]), "ple.layers"),
        ("ple.layers", u32s(&[4, 1]), "ple.layers"),
        ("ple.layers", u32s(&[1, 1]), "ple.layers"),
        ("ple.layers", u32s(&[1]), "ple.layer_multipliers"),
        ("ple.ngram_size", Some(U32(1)), "ple.ngram_size"),
        ("ple.ngram_size", Some(U32(0)), "ple.ngram_size"),
        ("ple.heads_per_ngram", Some(U32(0)), "ple.heads_per_ngram"),
        (
            "ple.heads_per_ngram",
            Some(U32(u32::MAX)),
            "ple.head_offsets",
        ),
        (
            "embedding_length_per_layer_input",
            Some(U32(0)),
            "embedding_length_per_layer_input",
        ),
        (
            "ple.layer_multipliers",
            u64s(&[1; 5]),
            "ple.layer_multipliers",
        ),
        ("ple.head_offsets", u64s(&[0; 7]), "ple.head_offsets"),
        (BUCKETS, primes(3, 0), BUCKETS),
        (BUCKETS, primes(3, 1), BUCKETS),
        (BUCKETS, primes(7, 1 << 31), "largest"),
        ("ple.head_offsets", u64s(&[u64::MAX; 8]), "largest"),
        ("engram.pad_token_id", Some(U32(44)), "engram.pad_token_id"),
        ("engram.pad_token_id", None, "engram.pad_token_id"),
        ("engram.token_map", Some(Array(vec![])), "engram.token_map"),
        ("engram.token_map", Some(F32(1.0)), "engram.token_map"),
        ("hash_layer_count", None, "hash_layer_count"),
    ] {
        refused(&[(k, v)], says);
    }
    // Room for 8 multipliers and 64 columns over all layers.
    refused(
        &[
            ("ple.ngram_size", Some(U32(5))),
            ("ple.layer_multipliers", u64s(&[1; 10])),
        ],
        "room for 8",
    );
    refused(
        &[
            ("ple.heads_per_ngram", Some(U32(17))),
            ("ple.head_offsets", u64s(&[0; 68])),
        ],
        "room for 64",
    );
}

/// The layers after the last one that holds blocks run the end of a batch
/// only while nothing in them needs every token.
#[test]
fn the_tail_is_cut_only_where_upstream_cuts_it() {
    let file = fixture();
    let tail = |edits: &[Edit<'_>]| read(&file, edits).unwrap().tail_start;
    assert_eq!(tail(&[]), Some(6));
    // An Engram layer in the tail hashes every token.
    assert_eq!(tail(&[("ple.layers", u32s(&[1, 7]))]), None);
    assert_eq!(tail(&[("ple.layers", u32s(&[1, 5]))]), Some(6));
    // A candidate source in the tail ranks for every token.
    let cand = "attention.indexer.candidate_source_layer";
    assert_eq!(tail(&[(cand, Some(U32(6)))]), None);
    assert_eq!(tail(&[(cand, Some(I32(-1)))]), Some(6));
    // No layer after the last holder.
    let own: Vec<Option<History>> = (0..2)
        .map(|il| {
            Some(History {
                geometry: Geometry::plain(1),
                rows: il,
                select: Some(il),
            })
        })
        .collect();
    assert_eq!(tail_start(&own, None, &[]), None);
    assert_eq!(tail_start(&[None, None], None, &[]), None);
}

/// Without `ple.layers` there is no Engram, whatever else the file says,
/// and a negative candidate source is none.
#[test]
fn absent_parts_are_absent() {
    let file = fixture();
    let edits = vec![(key("ple.layers"), None)];
    let edited = Edited { file: &file, edits };
    assert!(engram_header(&edited, 10).unwrap().is_none());
    let none = [("attention.indexer.candidate_source_layer", Some(I32(-1)))];
    assert_eq!(read(&file, &none).unwrap().candidates, None);
}

/// Only the Engram table stays on disk, and only in this architecture:
/// Gemma-4 has a tensor of the same name and holds it in memory.
#[test]
fn only_the_engram_table_is_left_out_of_what_must_fit() {
    let file = fixture();
    let table = file.find_tensor(TABLE).unwrap().byte_len().unwrap() as u64;
    assert_eq!(table, 546 * 32 * 4);
    assert_eq!(bytes_read_by_row(&file), table);
    assert!(!is_read_by_row("gemma4", TABLE));
    assert!(!is_read_by_row(DEEPSEEK41_ARCH, "token_embd.weight"));
}

/// A table with fewer rows than the hash can name is refused at load.
#[test]
fn a_table_too_small_for_its_hash_is_refused() {
    let file = fixture();
    let err = |width, rows| match Table::open(&file, width, rows) {
        Ok(_) => panic!("{width} x {rows} must be refused"),
        Err(e) => e.to_string(),
    };
    assert!(Table::open(&file, 32, 546).is_ok());
    assert!(err(32, 547).contains("too few"));
    assert!(err(64, 546).contains("embedding_length_per_layer_input"));
}
