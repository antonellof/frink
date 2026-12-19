//! What a Metal run of a streamed MoE leaves in core (#406).
//!
//! The expert store reads experts past the file cache, but the mapped
//! checkpoint used to be one `MTLBuffer`, and binding it made every page
//! of the file resident, so a model larger than memory could not stream
//! on Metal. `frink_metal::weight_mmap` now wraps only what the GPU
//! reads. These count pages, and hold the answer where the file is cut
//! into several buffers.
//!
//! `cargo test -p frink-models --features metal --test
//! metal_expert_pages -- --ignored` (needs a Metal device).
#![cfg(all(feature = "metal", target_os = "macos"))]

use std::fs::File;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};

use frink_core::cache::KvCache;
use frink_core::weight_matrix::{WeightBytes, WeightMatrix};
use frink_gguf::{MmapHandle, ShardedGguf};
use frink_metal::weight_mmap::{limit_weight_buffer_length, weight_mmap_stats, WeightMmapStats};
use frink_models::decoder::Decoder;

#[path = "../../frink-core/src/expert_store/range_file/tests/page_cache.rs"]
mod page_cache;
#[path = "common/streamed_moe.rs"]
mod streamed_moe;
use page_cache::{evict, page_size, pages_cached};
use streamed_moe::{config, write_fixture, write_split_fixture, N_EXPERT, N_LAYER, N_VOCAB, TOP_K};

/// Wide enough that the experts fill 28 MB, so pages wholly inside an
/// expert tensor far outnumber what readahead can touch.
const WIDE_FF: usize = 4096;

/// Turns Metal on and keeps this binary's tests apart: one caps the
/// buffer length for the whole process.
fn metal_on() -> MutexGuard<'static, ()> {
    static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());
    let guard = ONE_AT_A_TIME.lock().unwrap_or_else(|p| p.into_inner());
    // SAFETY: every test here takes the lock and sets these before it
    // loads anything, and always to the same values.
    unsafe {
        std::env::set_var("FRINK_METAL", "1");
        std::env::set_var("FRINK_METAL_ATTN", "1");
    }
    guard
}

/// Prefill and eight greedy steps: every step's logits.
fn logits(d: &Decoder) -> Vec<Vec<f32>> {
    let prompt = [3usize, 41, 59, 26, 88];
    let mut caches: Vec<KvCache> = d.config.new_kv_caches();
    let mut out = vec![d.forward_batch(&prompt, 0, &mut caches).pop().unwrap()];
    for step in 0..8 {
        let last = out.last().unwrap();
        let next = (0..N_VOCAB).max_by(|&a, &b| last[a].total_cmp(&last[b]));
        out.push(d.forward_token(next.unwrap(), prompt.len() + step, &mut caches));
    }
    out
}

fn mapping_of(m: &WeightMatrix) -> Arc<MmapHandle> {
    match m {
        WeightMatrix::Quantized {
            data: WeightBytes::Mapped { mmap, .. },
            ..
        } => Arc::clone(mmap),
        _ => panic!("the fixture's matrices are quantized and mapped"),
    }
}

/// The device's view of each mapping the decoder's weights lie in.
fn stats(d: &Decoder) -> Vec<WeightMmapStats> {
    let mut maps = vec![mapping_of(&d.layers[0].attn.q_proj)];
    let last = mapping_of(&d.output_head);
    if !Arc::ptr_eq(&maps[0], &last) {
        maps.push(last);
    }
    maps.iter()
        .map(|m| weight_mmap_stats(m).expect("the run looked a weight up"))
        .collect()
}

fn expert_tensor_names() -> Vec<String> {
    (0..N_LAYER)
        .flat_map(|l| ["gate", "up", "down"].map(|r| format!("blk.{l}.ffn_{r}_exps.weight")))
        .collect()
}

/// A streamed Metal run leaves the streamed experts out of core, in one
/// file and in a split one: of the pages wholly inside an expert tensor,
/// only what readahead past a resident tensor picks up. Pages a resident
/// tensor shares with an expert are counted, at most the two ends of each
/// resident run.
///
/// Sabotage: drop the `note_streamed` call in the loader and every
/// expert page is in core.
#[test]
#[ignore = "needs a Metal device"]
fn a_streamed_run_leaves_the_expert_pages_out_of_core() {
    let _one = metal_on();
    for (tag, paths) in [
        ("pages", vec![write_fixture("pages", WIDE_FF)]),
        (
            "split",
            write_split_fixture("pages-split", WIDE_FF).to_vec(),
        ),
    ] {
        let maps: Vec<(File, MmapHandle)> = paths.iter().map(map).collect();
        for (file, map) in &maps {
            file.sync_all().unwrap();
            evict(file, map);
            let left = pages_cached(map).into_iter().filter(|&c| c).count();
            assert_eq!(left, 0, "{tag}: the fixture's pages could not be evicted");
        }

        // Three quarters of the experts, so the run streams and evicts.
        let gguf = ShardedGguf::open(&paths[0]).unwrap();
        let ranges: Vec<(usize, std::ops::Range<usize>)> = expert_tensor_names()
            .iter()
            .map(|n| {
                let shard = gguf.tensor_shard_index(n).unwrap();
                (shard, gguf.tensor_mapped_range(n).unwrap().1)
            })
            .collect();
        let experts: usize = ranges.iter().map(|(_, r)| r.len()).sum();
        let budget = Some((experts / 4 * 3) as u64);
        let d = Decoder::from_gguf_with_expert_cache(&paths[0], config(&paths[0]), budget)
            .expect("streamed load");
        logits(&d);
        let ran = d.streamed_metal_receipts();
        assert!(ran.decode_packed_layers > 0, "{tag}: not on Metal: {ran:?}");
        let st = d.expert_store_stats().unwrap();
        assert!(st.evictions > 0, "{tag}: nothing was evicted: {st:?}");

        let page = page_size();
        let cached: Vec<Vec<bool>> = maps.iter().map(|(_, m)| pages_cached(m)).collect();
        let (mut inside, mut in_core) = (0, 0);
        for (shard, r) in &ranges {
            let pages = r.start.div_ceil(page)..r.end / page;
            inside += pages.len();
            in_core += cached[*shard][pages].iter().filter(|&&c| c).count();
        }
        let runs: Vec<String> = cached
            .iter()
            .enumerate()
            .map(|(shard, c)| format!("{tag} shard {shard}: {}", cached_runs(&gguf, shard, c)))
            .collect();
        let runs = runs.join("\n");
        let stats = stats(&d);
        let shared: usize = stats.iter().map(|s| s.shared_pages).sum();
        eprintln!("{tag}: {in_core} of {inside} expert pages in core, {shared} shared; {stats:?}");
        assert!(inside > 1500, "{tag}: the fixture is too small to tell");
        assert!(
            in_core * 50 < inside,
            "{tag}: {in_core} of {inside} expert pages are in core; the cached runs:\n{runs}"
        );
        // A resident run between two streamed ones has two ends.
        assert!(
            shared > 0 && shared <= 2 * (N_LAYER + 1),
            "{tag}: {shared} pages shared"
        );
        assert_eq!(stats.len(), paths.len());
        // The control: what the GPU does read was resident.
        assert!(cached.iter().all(|c| c.iter().any(|&p| p)));
        assert_eq!(N_LAYER * N_EXPERT * TOP_K, 64, "the fixture changed shape");
        drop(d);
        for p in &paths {
            std::fs::remove_file(p).ok();
        }
    }
}

/// A file over `maxBufferLength` used to be wrapped by no buffer, so
/// every tensor was copied. Cut into buffers, it answers bit for bit
/// what one buffer over the file does. The cap stands in for the
/// device's, which is tens of gigabytes. Nothing streamed: what streaming
/// leaves of this fixture is runs of two pages, which no cap can cut.
///
/// Sabotage: return `0` from `AliasRegion::offset_of` in
/// `frink_metal::weight_mmap` and the logits differ.
#[test]
#[ignore = "needs a Metal device"]
fn a_file_over_the_buffer_limit_is_split_and_answers_the_same() {
    let _one = metal_on();
    let path = write_fixture("limit", 256);
    let load = || Decoder::from_gguf(&path, config(&path)).expect("load");
    let whole = load();
    let want = logits(&whole);
    assert_eq!(stats(&whole)[0].buffers, 1);
    // Room for the longest tensor, 147 KB of experts.
    limit_weight_buffer_length(256 << 10);
    let cut = load();
    let got = logits(&cut);
    limit_weight_buffer_length(usize::MAX);
    assert!(got == want, "the split changed the logits");
    let s = stats(&cut)[0];
    assert!(s.buffers > 4, "{s:?}");
    std::fs::remove_file(&path).ok();
}

/// The runs of cached pages of one shard, each with the tensors it lies
/// in: `first+length [tensor, ...]`.
fn cached_runs(gguf: &ShardedGguf, shard: usize, cached: &[bool]) -> String {
    let page = page_size();
    let mut tensors: Vec<(std::ops::Range<usize>, &str)> = gguf
        .tensors()
        .filter(|&(si, _)| si == shard)
        .map(|(_, t)| {
            (
                gguf.tensor_mapped_range(&t.name).unwrap().1,
                t.name.as_str(),
            )
        })
        .collect();
    tensors.sort_by_key(|(r, _)| r.start);
    let mut out = Vec::new();
    let mut at = 0;
    for run in cached.chunk_by(|a, b| a == b) {
        let bytes = at * page..(at + run.len()) * page;
        if run[0] {
            let names: Vec<&str> = tensors
                .iter()
                .filter(|(r, _)| r.start < bytes.end && bytes.start < r.end)
                .map(|&(_, n)| n)
                .collect();
            out.push(format!("{at}+{} [{}]", run.len(), names.join(", ")));
        }
        at += run.len();
    }
    out.join("; ")
}

fn map(path: &PathBuf) -> (File, MmapHandle) {
    let file = File::open(path).unwrap();
    // SAFETY: a read-only mapping of a file only this test writes.
    let map = unsafe { MmapHandle::map(&file) }.unwrap();
    (file, map)
}
