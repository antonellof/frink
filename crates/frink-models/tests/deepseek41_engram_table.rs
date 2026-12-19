//! DeepSeek-V4.1's Engram table stays on disk: loading and decoding read
//! the rows the hashes name and nothing else.
//!
//! A real table is hundreds of gigabytes, so this stands one in: the
//! fixture with its table moved to a hole of 2 GiB at the end of the
//! file, each hash column's rows a quarter gigabyte from the next.

#![cfg(any(target_os = "linux", target_os = "macos"))]

mod common;
use common::deepseek4::{greedy, load, long_prompt};
use common::graph_fixture_path;

use std::fs::{File, OpenOptions};
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use frink_core::kv_store::KvDtype;
use frink_gguf::ShardedGguf;
use frink_models::{load_deepseek4_engine_from_path, Deepseek4Engine, ServedEngine};

#[allow(dead_code)]
#[path = "../../frink-core/src/expert_store/range_file/tests/page_cache.rs"]
mod page_cache;
use page_cache::{evict, page_size, pages_cached};

const TABLE: &str = "per_layer_token_embd.weight";
const WIDTH: usize = 32;
const ROW: usize = WIDTH * 4;
const BUCKETS: [usize; 8] = [53, 59, 61, 67, 71, 73, 79, 83];
/// Rows between the first rows of two columns: 256 MiB.
const APART: usize = (256 << 20) / ROW;

/// What lies between the other tensors and the table.
const GAP: usize = 64 << 20;

fn find(haystack: &[u8], needle: &[u8]) -> usize {
    let mut at = haystack.windows(needle.len()).enumerate();
    let (i, _) = at.find(|(_, w)| *w == needle).expect("in the header");
    i + needle.len()
}

/// The fixture with a sparse 2 GiB table: the same rows, far apart.
/// Returns its path and where the table lies.
fn huge_table() -> (PathBuf, Range<usize>) {
    let source = graph_fixture_path("deepseek41");
    let gguf = ShardedGguf::open(&source).unwrap();
    let table = gguf.tensor_mapped_range(TABLE).unwrap().1;
    let mut bytes = std::fs::read(&source).unwrap();
    let rows = bytes[table.clone()].to_vec();

    // The string is followed by the array tag, the element type and the
    // count, then the u64s.
    let offsets = find(&bytes, b"deepseek41.ple.head_offsets") + 4 + 4 + 8;
    for c in 0..BUCKETS.len() {
        let at = offsets + 8 * c;
        let old: usize = BUCKETS[..c].iter().sum();
        assert_eq!(bytes[at..at + 8], (old as u64).to_le_bytes());
        bytes[at..at + 8].copy_from_slice(&((c * APART) as u64).to_le_bytes());
    }
    // The name is followed by the rank, two sizes, the type and the
    // offset from the start of the data.
    let info = find(&bytes, TABLE.as_bytes()) + 4;
    let place = info + 8 + 8 + 4;
    let old = u64::from_le_bytes(bytes[place..place + 8].try_into().unwrap()) as usize;
    let data = table.start - old;
    // Far enough from the last tensor that the kernel, reading around a
    // fault there, does not reach the table.
    let start = data + (bytes.len() - data + GAP).next_multiple_of(page_size());
    let n_rows = BUCKETS.len() * APART;
    bytes[info + 8..info + 16].copy_from_slice(&(n_rows as u64).to_le_bytes());
    bytes[place..place + 8].copy_from_slice(&((start - data) as u64).to_le_bytes());

    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let path = dir.join(format!("deepseek41_huge_table_{}.gguf", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    let file = OpenOptions::new().write(true).open(&path).unwrap();
    file.set_len((start + n_rows * ROW) as u64).unwrap();
    for (c, &n) in BUCKETS.iter().enumerate() {
        let from = BUCKETS[..c].iter().sum::<usize>() * ROW;
        let to = (start + c * APART * ROW) as u64;
        file.write_all_at(&rows[from..from + n * ROW], to).unwrap();
    }
    file.sync_all().unwrap();
    (path, start..start + n_rows * ROW)
}

fn open(path: &Path) -> Deepseek4Engine {
    let Ok(ServedEngine::Deepseek4(mut e)) = load_deepseek4_engine_from_path(path, None) else {
        panic!("{} does not load", path.display());
    };
    e.kv_dtype = KvDtype::F32;
    *e
}

/// The 2 GiB table gives the small one's logits to the bit. Loading reads
/// no row of it. A prompt of 230 tokens and 8 decoded ones read at most
/// the 546 rows that exist, and leave no more of the table in core than
/// those rows' own pages.
///
/// Sabotage: read the table's bytes anywhere in `Table::open`, or gather
/// through the mapping, and pages of the hole turn up in core.
#[test]
fn only_the_rows_the_hashes_name_are_ever_read() {
    let small = load("deepseek41", None);
    let prompt = long_prompt();
    let want = greedy(&small, &prompt, &[230], 8);

    let (path, table) = huge_table();
    let file = File::open(&path).unwrap();
    let gguf = ShardedGguf::open(&path).unwrap();
    let map = gguf.tensor_mapped_range(TABLE).unwrap().0;
    evict(&file, &map);
    let page = page_size();
    let in_core = || {
        let pages = table.start / page..table.end / page;
        pages_cached(&map)[pages].iter().filter(|&&c| c).count()
    };
    let before = in_core();

    let engine = open(&path);
    assert_eq!(engine.engram_rows_read(), Some(0), "loading reads no row");
    assert!(in_core() <= before, "loading pages none of it in");
    assert_eq!(greedy(&engine, &prompt, &[230], 8), want);
    let read = engine.engram_rows_read().unwrap();
    assert!(read > 0 && read <= 9 * 546, "{read} rows");

    // Every row that exists lies in this many pages, of 131072 or more.
    let named: usize = BUCKETS.iter().map(|n| (n * ROW).div_ceil(page)).sum();
    let after = in_core();
    std::fs::remove_file(&path).unwrap();
    assert!(
        after <= before + named,
        "{after} pages of the table in core"
    );
}
