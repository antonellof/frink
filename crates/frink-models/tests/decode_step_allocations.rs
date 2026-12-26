//! What one CPU decode step allocates: a guard on speed that needs no
//! stopwatch and no quiet host.
//!
//! Two things are held. A layer may not allocate more than the ceilings
//! below, and a step may not allocate more as the context grows, which
//! is how a copy of the KV cache or of the history shows itself.
//!
//! Measured when this was written, on an M5 Max: 55 allocations and
//! 45,320 bytes a layer, the same on both schedulers, in debug and in
//! release, at every position. A change that lowers the count lowers the
//! ceiling with it; one that has to raise it says why here.
//!
//! The counter is process-wide, because the workers allocate too, so
//! this file holds one test.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use common::quant_encode;
use common::synthetic_llama::{self, Shape};
use frink_gguf::{GgmlType, ShardedGguf};
use frink_models::config::ModelConfig;
use frink_models::decoder::Decoder;

struct Counting;
static CALLS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);

fn count(bytes: usize) {
    CALLS.fetch_add(1, Relaxed);
    BYTES.fetch_add(bytes as u64, Relaxed);
}

// SAFETY: every call is passed on to `System` unchanged, and counting
// neither allocates nor unwinds.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        // SAFETY: the caller's contract is `System`'s.
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        // SAFETY: as in `alloc`.
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count(new_size);
        // SAFETY: as in `alloc`; `ptr` came from `System`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: as in `realloc`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

const LAYER_ALLOCATIONS: u64 = 64;
/// 512 wide with a 1536 FFN ([`Shape::DEFAULT`]).
const LAYER_BYTES: u64 = 56 << 10;

/// The median (allocations, bytes) of a step over positions 5 to 60, and
/// over the last 55 before 400. A median, because the KV cache grows by
/// doubling and a scheduler queue now and then takes a new block.
fn warm_steps(layers: usize) -> [(u64, u64); 2] {
    let shape = Shape {
        n_layer: layers,
        ..Shape::DEFAULT
    };
    let path = synthetic_llama::write_shaped(
        &format!("allocations_{layers}"),
        shape,
        GgmlType::Q8_0,
        quant_encode::encode,
    );
    let file = ShardedGguf::open(&path).expect("open the fixture");
    let config = ModelConfig::from_gguf(&file).expect("fixture config");
    let decoder = Decoder::from_gguf(&path, config).expect("load the fixture");
    let mut kv = decoder.config.new_kv_caches();
    let _ = decoder.forward_batch(&[3, 141, 59, 265, 358], 0, &mut kv);
    let steps: Vec<(u64, u64)> = (5..400)
        .map(|pos| {
            let before = (CALLS.load(Relaxed), BYTES.load(Relaxed));
            let _ = decoder.forward_token(97, pos, &mut kv);
            (
                CALLS.load(Relaxed) - before.0,
                BYTES.load(Relaxed) - before.1,
            )
        })
        .collect();
    std::fs::remove_file(&path).ok();
    [&steps[..55], &steps[steps.len() - 55..]].map(|window| {
        let mut calls: Vec<u64> = window.iter().map(|s| s.0).collect();
        let mut bytes: Vec<u64> = window.iter().map(|s| s.1).collect();
        calls.sort_unstable();
        bytes.sort_unstable();
        (calls[window.len() / 2], bytes[window.len() / 2])
    })
}

#[test]
fn a_decode_step_allocates_a_bounded_amount_at_any_position() {
    if frink_core::weight_matrix::active_backend() != frink_core::kernel_registry::Backend::Cpu {
        eprintln!("skip: a GPU backend is active, and this counts the CPU step");
        return;
    }
    let [one, _] = warm_steps(1);
    let [early, late] = warm_steps(3);
    // The difference of two depths leaves out the embedding and the head.
    let calls = (early.0 - one.0).div_ceil(2);
    let bytes = (early.1 - one.1).div_ceil(2);
    println!("a layer: {calls} allocations, {bytes} bytes; early {early:?}, late {late:?}");
    assert!(
        calls <= LAYER_ALLOCATIONS && bytes <= LAYER_BYTES,
        "a layer allocates {calls} times and {bytes} bytes a token; \
         the ceilings are {LAYER_ALLOCATIONS} and {LAYER_BYTES}"
    );
    assert!(
        late.0 <= early.0 + 2 && late.1 <= early.1 + early.1 / 20,
        "a step allocates more as the context grows: {early:?}, then {late:?}"
    );
}
