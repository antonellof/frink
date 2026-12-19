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

/// Wide enough that the experts fill 57 MB, so over four fifths of the
/// pages wholly inside an expert tensor are out of readahead's reach.
const WIDE_FF: usize = 8192;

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
    logits_from(d, &[3, 41, 59, 26, 88])
}

fn logits_from(d: &Decoder, prompt: &[usize]) -> Vec<Vec<f32>> {
    let mut caches: Vec<KvCache> = d.config.new_kv_caches();
    let mut out = vec![d.forward_batch(prompt, 0, &mut caches).pop().unwrap()];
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

/// How often the streamed model runs on one file. `mincore` cannot say
/// who cached a page, and other processes read files too: Spotlight's
/// read of a new file put 69 to 125 expert pages in core on CI (#893).
/// The fixture's directory keeps Spotlight out. For any other reader:
/// what a run leaves behind it leaves every time, so only a page cached
/// after every run, each from an evicted file, is counted.
const RUNS: usize = 3;

/// A streamed Metal run leaves the streamed experts out of core, in one
/// file and in a split one: no page wholly inside an expert tensor is
/// cached, but for readahead around the resident tensors
/// ([`by_readahead`]). Pages a resident tensor shares with an expert are
/// counted, at most the two ends of each resident run.
///
/// Sabotage: drop the `note_streamed` call in the loader and every
/// expert page is in core; `FRINK_EXPERT_IO=cached` leaves most.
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
            // Again if another process read the file in between.
            let evicted = (0..10).any(|_| {
                evict(file, map);
                !pages_cached(map).contains(&true)
            });
            assert!(evicted, "{tag}: the fixture's pages could not be evicted");
        }
        let gguf = ShardedGguf::open(&paths[0]).unwrap();
        let expert_names = expert_tensor_names();
        let experts: usize = expert_names
            .iter()
            .map(|n| gguf.tensor_mapped_range(n).unwrap().1.len())
            .sum();

        // Per shard, the pages no streamed run may leave cached.
        let (mut inside, mut excused) = (0, 0);
        let judged: Vec<Vec<bool>> = maps
            .iter()
            .enumerate()
            .map(|(shard, (_, m))| {
                let len = m.len().div_ceil(page_size());
                let (expert, resident) =
                    expert_and_resident_pages(&gguf, shard, len, &expert_names);
                let near = by_readahead(&resident);
                inside += expert.iter().filter(|&&e| e).count();
                excused += (0..len).filter(|&p| expert[p] && near[p]).count();
                (0..len).map(|p| expert[p] && !near[p]).collect()
            })
            .collect();

        let (runs, stats): (Vec<_>, Vec<_>) = (0..RUNS)
            .map(|_| cached_after_a_run(tag, &paths, &maps, experts))
            .unzip();
        let shown: Vec<String> = runs
            .iter()
            .enumerate()
            .flat_map(|(run, cached)| cached.iter().enumerate().map(move |(s, c)| (run, s, c)))
            .map(|(run, s, c)| format!("run {run}, shard {s}: {}", cached_runs(&gguf, s, c)))
            .collect();
        let shown = shown.join("\n");

        let leaked: Vec<(usize, usize)> = judged
            .iter()
            .enumerate()
            .flat_map(|(shard, j)| (0..j.len()).filter(|&p| j[p]).map(move |p| (shard, p)))
            .filter(|&(shard, p)| runs.iter().all(|r| r[shard][p]))
            .collect();
        eprintln!("{tag}: {excused} of {inside} expert pages are near a resident tensor\n{shown}");
        assert!(inside > 3000, "{tag}: the fixture is too small to tell");
        assert!(
            excused * 5 < inside,
            "{tag}: readahead excuses {excused} of {inside} pages"
        );
        assert!(
            leaked.is_empty(),
            "{tag}: {} of {inside} expert pages are in core after every run, the first \
             (shard, page) {:?}; what each run left cached:\n{shown}",
            leaked.len(),
            leaked[0]
        );
        for stats in &stats {
            let shared: usize = stats.iter().map(|s| s.shared_pages).sum();
            // A resident run between two streamed ones has two ends.
            assert!(
                shared > 0 && shared <= 2 * (N_LAYER + 1),
                "{tag}: {shared} pages shared: {stats:?}"
            );
            assert_eq!(stats.len(), paths.len());
        }
        for p in &paths {
            std::fs::remove_file(p).ok();
        }
    }
}

/// Evicts the checkpoint, runs it streamed on Metal with three quarters
/// of its `experts` bytes resident, so the run streams and evicts, and
/// says which pages of each shard are cached then, and what Metal maps.
/// Pages an earlier run's buffers cover cannot be evicted: `weight_mmap`
/// keeps those for the life of the process. They are what a run leaves
/// in core, so they count.
fn cached_after_a_run(
    tag: &str,
    paths: &[PathBuf],
    maps: &[(File, MmapHandle)],
    experts: usize,
) -> (Vec<Vec<bool>>, Vec<WeightMmapStats>) {
    for (file, map) in maps {
        evict(file, map);
    }
    let budget = Some((experts / 4 * 3) as u64);
    let d = Decoder::from_gguf_with_expert_cache(&paths[0], config(&paths[0]), budget)
        .expect("streamed load");
    // Both id kernels: `mul_mv_id` below 32 tokens, `mul_mm_id` from there.
    logits(&d);
    let long: Vec<usize> = (0..40).map(|i| (i * 37 + 5) % N_VOCAB).collect();
    logits_from(&d, &long);
    let ran = d.streamed_metal_receipts();
    assert!(ran.decode_packed_layers > 0, "{tag}: not on Metal: {ran:?}");
    let st = d.expert_store_stats().unwrap();
    assert!(st.evictions > 0, "{tag}: nothing was evicted: {st:?}");

    let cached: Vec<Vec<bool>> = maps.iter().map(|(_, m)| pages_cached(m)).collect();
    // The control: what the GPU does read was resident.
    assert!(cached.iter().all(|c| c.iter().any(|&p| p)));
    assert_eq!(N_LAYER * N_EXPERT * TOP_K, 64, "the fixture changed shape");
    (cached, stats(&d))
}

/// For each page of `shard`: whether it lies wholly inside an expert
/// tensor, and whether it holds any byte of another tensor or the header.
fn expert_and_resident_pages(
    gguf: &ShardedGguf,
    shard: usize,
    pages: usize,
    expert_names: &[String],
) -> (Vec<bool>, Vec<bool>) {
    let page = page_size();
    let (mut expert, mut resident) = (vec![false; pages], vec![false; pages]);
    let mut data_start = usize::MAX;
    for (_, t) in gguf.tensors().filter(|&(si, _)| si == shard) {
        let r = gguf.tensor_mapped_range(&t.name).unwrap().1;
        data_start = data_start.min(r.start);
        if expert_names.contains(&t.name) {
            expert[r.start.div_ceil(page)..r.end / page].fill(true);
        } else {
            resident[r.start / page..r.end.div_ceil(page)].fill(true);
        }
    }
    resident[..data_start.div_ceil(page)].fill(true);
    (expert, resident)
}

/// The pages a fault on a resident page may bring in with it: those no
/// further from it than the kernel ever reads ahead of a fault.
fn by_readahead(resident: &[bool]) -> Vec<bool> {
    let reach = readahead_pages();
    let mut near = vec![false; resident.len()];
    for page in (0..resident.len()).filter(|&p| resident[p]) {
        let end = (page + reach + 1).min(near.len());
        near[page.saturating_sub(reach)..end].fill(true);
    }
    near
}

/// `kern.preheat_max_bytes`, 1 MiB on macOS 26 and 27. How much of it a
/// fault uses depends on what was read before, by any process: a fault on
/// one page brings in none after a quiet start, and 7 once the file was
/// read in sequence. So only the ceiling is a bound.
fn readahead_pages() -> usize {
    let mut bytes: libc::c_int = 0;
    let mut len = std::mem::size_of_val(&bytes);
    // SAFETY: the name is NUL-terminated, and `len` is the size of the
    // integer the value is written to.
    let rc = unsafe {
        libc::sysctlbyname(
            c"kern.preheat_max_bytes".as_ptr(),
            (&raw mut bytes).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    assert_eq!(rc, 0, "sysctl: {}", std::io::Error::last_os_error());
    usize::try_from(bytes).unwrap().div_ceil(page_size())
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
