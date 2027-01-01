---
name: "out-of-core MoE: run a model larger than the machine"
overview: "From `north-star.md`'s `t1-out-of-core-execution`: run a MoE checkpoint bigger than RAM, since a token touches only top-k of N experts. Target: DeepSeek-V4-Flash-0731 (`deepseek4`, 304B total / ~13B active, 155 GB at UD-Q4_K_XL) against a 32 GiB M2 Pro, which is 4.8x oversubscription; the plan promises the mechanism, measured, with the ratio it supports stated in the output, not that file on that laptop."
todos:
  - id: measure-what-exists-before-designing-anything
    content: "Run OLMoE-1B-7B Q4_0 and Qwen1.5-MoE resident and under `FRINK_EXPERT_CACHE_BYTES` at several budgets, on CPU and Metal, recording tok/s, `ExpertStoreStats` and RSS. Done means a published table of what streaming costs today."
    status: pending
  - id: stored-experts-disable-metal
    content: "Streamed layers run the packed Metal MoE kernels over the store's slot slab (`decoder/metal_moe_slab.rs`): host-routed decode through `mul_mv_id` (per expert when a pin lands outside the slab), the host-routed prefill in chunks the slab holds, and the fused prefill stack with whole layers pinned and the GPU top-k's ids rewritten to slots. The GPU-routed decode launches stay resident-only by design."
    status: completed
  - id: one-budget-not-two
    content: "One device-side slab holds streamed experts, read straight from the file, with no host byte tier beneath it, so unified memory holds one copy of each hot expert."
    status: completed
  - id: metal-slot-device
    content: "A Metal `SlotDevice` (one Shared `MTLBuffer` per bank) implementing the existing `expert_slots.rs` trait, as `CudaExpertPool` does. The slab is locked in RAM as it fills (`expert_store/slot_lock.rs`) and cut to the device's largest buffer and working set. Remaining refinements: one size class with off-size layers rejected, and halving the allocation on failure."
    status: completed
  - id: byte-budget-to-expert-count
    content: "Wire `expert_budget::plan_cache_budget` and `net_cache_budget_bytes`, which already turn bytes into a slot count with two layers of prefill headroom and have no caller. Add an auto mode beside `FRINK_EXPERT_CACHE_BYTES`, where a bare number is an exact slot count and a `GB` suffix a byte budget, and record why the auto fraction stops where it does."
    status: pending
  - id: shipped-profile-and-runtime-learning
    content: "Learned at runtime and kept between runs: `expert_profile.rs` saves each streamed layer's selections in the cache directory, keyed to the checkpoint, and the next load seeds the ranking and warms the empty slots with them. No profile is shipped with a checkpoint; the first run of a model still starts cold."
    status: completed
  - id: metal-routing-readback-off-the-encode-thread
    content: "The GPU-routed Metal decode stack logs every layer's top-k in one buffer (`crates/frink-metal/src/moe_ids.rs`), read once after the wait the stack already has, so activation counts are the real selections."
    status: completed
  - id: async-expert-reads
    content: "Every expert read runs on the store's reader pool (`expert_store/readers.rs`, `FRINK_EXPERT_READERS` threads, positional reads): an acquire submits all its misses before waiting on any, and `ExpertStore::prefetch` starts a top-k's reads right after the router (`MoeWeights::prefetch_experts`), taken over by the acquire, discarded with the handle when stale. Placement stays at the acquire, in key order, so tokens and logits are those of the one-thread load."
    status: completed
  - id: read-advice
    content: "Superseded by uncached reads: expert reads bypass the page cache (`expert_store/range_file.rs`, `FRINK_EXPERT_IO`), so there is nothing to advise or drop. Where a filesystem refuses, Linux reads without read-ahead and drops each read's pages."
    status: completed
  - id: metal-mapping-keeps-the-experts-resident
    content: "Metal wraps only the ranges resident tensors use (`crates/frink-metal/src/weight_mmap.rs`): a streamed run leaves 6 of 1716 expert pages in core where one buffer over the file left all 1716. A file over `maxBufferLength` is split between tensors. See mmap below."
    status: completed
  - id: priority-reads-and-gate-ahead
    content: "The reader pool takes demand reads before speculative ones, promotes a confirmed guess and cancels an unstarted one; `FRINK_EXPERT_GATE_AHEAD=1` runs the next streamed layer's router on this layer's residual and reads its top-k speculatively, on the host decode bodies and Metal's host-routed arm (`decoder/gate_ahead.rs`). Opt-in until measured. Remaining: a lead of two layers."
    status: completed
  - id: prefill-is-a-different-problem-with-an-easier-answer
    content: "Decode prefetch is intra-layer: start reads right after the router and overlap the rest of the layer, and guess the next layer only as speculation (both done on the host bodies). The host's bucketed prefill reads one expert ahead of the bucket computing. Whole layers streamed double-buffered, through the existing unwired `ExpertCache::prefetch_prefill_layer`, remain."
    status: pending
  - id: simulate-a-smaller-machine
    content: "Add a `--simulate-used-memory N` that mmaps, touches and `mlock`s N GiB in 256 MiB chunks before load, so the oversubscription ratio is testable on the dev machine. Extend `gguf_roundtrip.rs`'s bit-identical store test to Metal and to a 2x, 3x and 5x curve on a model that fits."
    status: pending
  - id: tell-the-user-the-cost-first
    content: "Done: the load says how much of the model is in memory, how much is read from disk, how many experts the cache holds, and that it is slower (`expert_fit::StreamingPlan`). Remaining: an expected tok/s range from this host's own curve, once there is one, and `--strict-budget` over it."
    status: pending
  - id: deepseek4-is-not-the-prerequisite-and-must-not-become-one
    content: "`deepseek4` runs on its own engine through this same store, held to libllama on synthetic files, and compared with llama.cpp on a real one (`deepseek4.md`). Build and verify everything here on MoEs with real checkpoints at hand (OLMoE, Qwen1.5-MoE) and `test_moe_fixture`."
    status: pending
  - id: no-repack-and-what-would-change-that
    content: "Stock GGUF is enough: one expert is one contiguous range per tensor, three seeks for gate, up and down. Interleave them per expert (24 reads to 8 at top-k 8) only if measurement after async reads shows seek count binding."
    status: pending
  - id: the-first-three
    content: "Order: measure what exists, unblock Metal for streamed layers, then build the shrink-the-machine harness and produce a 2x/3x/5x curve. The rest follows in the order under Order below."
    status: pending
isProject: false
---

# Out-of-core MoE: run a model larger than the machine

An MoE touches top-k of N experts per token, so the working set is a
fraction of the weights. This expands `north-star.md`'s
`t1-out-of-core-execution`. The primary reference is a C engine that
already ships this, kept under `.scratch/ds4`.

## Status, 2026-12-19 (issue #406)

- **The residency policy executes.** With `FRINK_EXPERT_CACHE_BYTES`,
  the expert store keeps entries in a `SlotDevice`
  (`crates/frink-core/src/expert_slab.rs`): an anonymous host mapping on
  CPU, one Shared `MTLBuffer` on Metal
  (`crates/frink-metal/src/expert_slab.rs`) that the CPU writes, the CPU
  kernels read in place and the weight cache aliases. One copy per hot
  expert, counted once. This closes `one-budget-not-two` and the device
  half of `metal-slot-device`.
- **Eviction ranks by recent routing**, the fading score in
  `MoeWeights::activation_counts`: the victim is the coldest unpinned
  entry, and a miss colder than every evictable entry is served without
  admission. A top-k is pinned in one `acquire_many`.
- **Evidence.** `crates/frink-models/tests/out_of_core_moe.rs` decodes a
  4-layer, 8-expert Q4_0 MoE at 1/2, 1/4 and one slot of the expert
  bytes: logits bit-identical to resident on the host, tokens identical
  on Metal, evictions and peak resident bytes asserted, and the slab
  asserted bound. Removing the pin check turns it red. On OLMoE-1B-7B
  Q4_0, 64 greedy tokens match at full, half and quarter budgets.
- **Cost today** (M2 Pro, one unpublishable run, file in the page
  cache): Metal decode 133.8 tok/s resident, 40.2 with the store at
  100%, 27.5 at 50%, 15.2 at 25%; CPU 40.0, 17.7, 6.9, 4.6. The 100%
  rows are the path's cost, not misses': a streamed layer takes the
  per-layer top-k launch with host routing, and on the CPU its views are
  never repack-cached. Measured before step 2 put streamed layers on the
  packed kernels; not re-measured since.
- **CPU streaming is correct and pinned.** The OLMoE garbage of August
  came from the int-dot repack cache keying by buffer address while the
  store reused buffers (fixed 2026-08-28). `tests/streaming_int_dot.rs`
  now runs with int-dot on, and one `MoeWeights::with_experts` hands
  either backing to the same body. Slot views are `WeightBytes::Shared`,
  which `WeightBytes::map_id` refuses to key.
- **Metal, step 2 (2026-12).** The slot slab is a packed plane: gate,
  up and down at their offsets in a slot, the slot size as the stride,
  and the slot as the expert id. The packed kernels read it through one
  binding, the same kernels a resident layer runs
  (`decoder/metal_moe_slab.rs`, `frink_metal::moe_slot_map`). Each
  launch pins what it reads first (`ExpertStore::acquire_many_with`)
  and holds the pins until it has completed. The plane it binds is the
  whole slab (`ExpertStore::slab`), so slots nobody has pinned are written
  beside a launch in flight: a pinned slot is never on the free list, and
  an expert is found in a slot only after the slot was written whole:
  - decode routes on the host (`launch_moe_decode_pre`), pins the
    top-k under the ranked policy, and runs `mul_mv_id` over the slab
    (`launch_moe_decode_experts_id`); a miss the policy refused lives
    outside the slab, so that layer runs one matvec launch per expert
    over the same leases;
  - the host-routed prefill pins under `Admission::Required` and cuts
    the batch into token chunks whose experts the slab holds, one launch
    each; a token whose own top-k exceeds the slab sends the layer to
    the host;
  - the fused prefill stack routes inside its command buffer, so every
    expert of each streamed layer in the run is pinned, the run ends
    where the slab cannot hold one more layer, and the GPU top-k's ids
    are rewritten to slots on the device.
  The GPU-routed decode launches (the whole-model stack, the fused
  layer) keep to resident experts: a pin must name its experts before
  the command buffer is encoded, and pinning all of them every token is
  the resident model. `out_of_core_moe.rs` checks each budget for the
  answer and for the launches taken (`Decoder::streamed_metal_receipts`):
  the stack over the slab prefills bit for bit like the resident model,
  the full and half budgets agree bit for bit, the quarter and one-slot
  budgets give the resident tokens within 4e-3 of its logits, and a
  24-token prompt against three slots prefills in chunks.
- **Asynchronous reads (2026-12).** A miss is read on the store's
  reader pool (`crates/frink-core/src/expert_store/readers.rs`,
  `FRINK_EXPERT_READERS` threads, default 8), never on the calling
  thread: an acquire submits every miss of its top-k, then waits, so
  the misses are read at once. The synchronous load is that same
  submit-and-wait; there is no second loader. `ExpertStore::prefetch`
  starts a top-k's reads earlier and returns a `Prefetch` handle; an
  acquire of an in-flight key takes its read over, and dropping the
  handle forgets reads nobody took. A reader only fills a heap buffer.
  The acquiring thread places the reads in key order under the store
  lock, as before, so admission and eviction do not depend on which read
  finished first, and an in-flight read holds no slot to evict or hand
  out twice. A failed read is that acquire's `io::Error` and admits
  nothing. Prefetch bytes in flight are capped at the budget. Wired:
  the host body (`combine_ffn_outputs_for_position`) prefetches right
  after the router and runs the shared experts and the latent
  projection before lending the top-k; the host's bucketed prefill
  (`moe_ffn_batch`) reads the next bucket's expert while this one's
  GEMMs run. The Metal launches pin straight after routing, so there
  they gain the parallel misses, and overlap only with gate-ahead on
  (below). Evidence:
  `expert_store/async_tests.rs` (parallel misses, a failed read, pins
  held while reads wait, an in-flight prefetch, no slot write under a
  lent slab, prefetch-then-acquire reads once), each sabotaged red, and
  `out_of_core_moe.rs`, whose host runs assert every prefetched read
  was used. Tokens and logits were compared before and after at full,
  half, quarter and one-slot budgets on three prompts, host and Metal:
  identical bit for bit. Not measured (ADR 0006).
- **What Magnitude does, adopted (2026-12-19).** Uncached reads, two
  read classes, gate-ahead prediction (opt-in) and fading hotness; the
  next section has the details. Evidence: `out_of_core_moe.rs` holds
  logits, misses per step and every residency counter equal with and
  without prediction at full, half, quarter and one-slot budgets, and
  the logits of every budget, host and Metal, hash to what they did
  before the change. Not measured (ADR 0006).
- **Metal maps only what the GPU reads (2026-12-19).** The loader names
  each tensor it leaves mapped and each one it streams;
  `frink_metal::weight_mmap` wraps the first kind and leaves out the
  second (see mmap). Evidence: `metal_expert_pages.rs` counts pages by
  `mincore` after a streamed Metal run, on one file and on a split GGUF,
  and holds a file cut into buffers to the logits of one buffer. Logits
  and store counters at full, half, quarter and one-slot budgets and
  resident, on three prompts, host and Metal, hash to what they did
  before the change.
- **Gate-ahead on Metal (2026-12-19).** Between a streamed layer's router
  and its experts launch the Metal decode has no other work: a layer with
  shared experts does not take that arm. So a prefetch of the chosen
  experts alone would overlap nothing, and is not started. A guess does
  have something to run behind: this layer's reads and experts launch,
  then the next layer's attention launch. `Decoder::overlap_streamed_reads`
  makes it on the host, from the residual `launch_moe_decode_pre` leaves
  in shared memory, so it adds no command buffer for an F32 router.
  `predicted_reads_change_nothing_on_metal` holds logits, misses per step
  and every residency counter equal with and without it.
- **Decodes running at once on Metal (2026-12-19, #875).** The guess
  above is made in a parallel region, between a layer's two launches,
  and a pool worker waiting in one decode's region may run another
  decode's whole step before it returns. The residual waiting for the
  experts launch was in a thread-local, so that step replaced it and the
  first decode went on from another sequence's stream. It is now a value
  the step owns and passes to each launch (`MoeDecodeStep`,
  `crates/frink-metal/src/attn/moe_decode_step.rs`). Only gate-ahead on
  Metal could meet it (since #870). The same runs showed an older fault
  that needs no streamed experts: the device KV was one arena on the
  `Decoder`, so a second sequence on the same model took it and the first
  came back to rows that were all zero, and the mutex around it could be
  waited for by the thread that held it. The arena now belongs to the
  sequence (`KvCache::metal_arena`, `decoder/metal_kv.rs`). Evidence:
  `concurrent_metal_decodes.rs`, `metal_arena_sequences.rs` and
  frink-server's `concurrent_metal_tests.rs`. Sequences that share one
  model's bounded store still compete for its slots: which launch serves
  a layer, and so the last bits of its logits, can depend on the other
  sequences (within the 4e-3 above), while separate stores are bit for
  bit.
- **Kept between runs, locked, and announced (2026-12-30).**
  - *Profile* (`expert_profile.rs`, `expert_store/warm.rs`). The next load
    seeds each expert's recent score with the one its share of the tokens
    leads to in the steady state (`RoutingCounts::seed_recent`), so a
    restart ranks as one long run would, and fills the empty slots with
    the hottest. Warm-up reads are no third class of the reader pool: a
    pool with one reader would then make a step wait for one. They have
    their own thread, start only while the pool is idle, and are placed
    only in slots nothing holds and never while a launch reads the slab. One such
    read can still share the disk with a step's; what that costs is not
    measured.
  - *No profile for a resident model.* It would cost little, but nothing
    of that model is read from disk, so only a later streamed run could
    use it, and that run writes its own.
  - *Lock* (`expert_store/slot_lock.rs`, `expert_fit::lock_reserve`). Not
    at load, where it would make every page of the slab present at once,
    but behind the slots as they fill, in pieces, asking for free memory
    before each.
  - *Evidence.* `tests/expert_profile.rs`: at the full, half, quarter and
    one-slot budgets, with a warm profile (racing the decode and
    finished), none, a damaged one and another file's, the host's logits
    are the resident ones bit for bit, and Metal's are within the 4e-3
    above; a split model, a profile that cannot be written, and a run
    ended by a signal. `expert_store/warm_tests.rs` holds warm-up reads
    and slabs open and shows that no demand read waits. Not measured (ADR
    0006), and not run on a model larger than memory.
- **Not done:** a shipped hotlist, `--simulate-used-memory`, a run on
  Qwen1.5-MoE (shared experts), a measurement of what step 2 and
  gate-ahead bought (for a person, ADR 0006), and a run on a model that
  really exceeds RAM. The mapping no longer stands in its way on
  Metal; nobody has tried it.
- **It turns itself on (2026-12-19).** `frink_models::expert_fit`
  decides for `frink` and `frink-server`: experts stream when the weights
  do not fit, through what the resident tensors leave free, at least
  2 GiB. Both had refused to, over the OLMoE garbage fixed in August. On
  that model (OLMoE-1B-7B Q4_0, M5 Max) 64 greedy tokens from a short and
  a 45-token prompt are the resident run's at 2 GiB, 512 MiB, and 512 MiB
  with gate-ahead, under `-dev none` and under `-ngl 99`. The trigger
  itself is held by unit tests; no host short of memory has run it.

## What Magnitude does, and what frink takes from it

[Magnitude](https://github.com/magnitudedev/magnitude) (Apache-2.0, read
at `6481d30`) streams MoE experts across VRAM, RAM and NVMe. frink takes
four ideas and no code. Paths on the left are under its `inference/`.

| Magnitude | frink |
|---|---|
| Reads bypass the file cache, with a cached fallback that drops its pages (`docs/seismic/io.md`, `seismic/io/src/disk/`) | **Adopted.** `expert_store/range_file.rs`, one implementation for all three file sources. |
| One scheduler orders reads by due, then deadline, then value, and cancels what nobody started (`seismic/io/src/scheduler/`) | **Two classes only.** `expert_store/readers.rs`: demand first in first out, then speculative; promotion and cancellation. One reader stays free for demand. No deadlines or values: one layer is guessed at a time, so there is no order to choose. |
| At each streamed layer the GPU runs the routers of the next one and two layers on this layer's residual (`engine/kernels/kernels/routed.seismic`, `engine/executor/src/experts/interest.rs`, `watcher/prefetch.rs`) | **One layer ahead, the router run on the host, opt-in.** `decoder/gate_ahead.rs`. |
| Residency ranks by expected uses in the near future, calibrated per layer from recent routing (`engine/executor/src/experts/reuse.rs`) | **A fading count.** `routing_counts.rs`: 7/8 every 16 tokens. No calibration, priors or shadow caches. |
| Reads are gated by a measured price per lead; an `io_uring` backend; a host tier under a VRAM bank; conversion on landing | **Not adopted.** The price needs measurements frink does not have, a second tier buys nothing on unified memory, and stock GGUF needs no conversion. |

**Gate-ahead's cost** is one norm and one router matvec per streamed
layer and token, what that layer's own routing costs, and none when the
next layer is all resident. Its reads start only when no demand read is
queued and hold at most a quarter of the budget (one read is always
allowed). A wrong guess a reader had started is I/O for nothing, at most
a top-k per layer and token, which is why it is off by default. No
streamed gpt-oss checkpoint has run with it: the gpt-oss fixtures are
F32, which loads resident. On the synthetic fixture of
`out_of_core_moe.rs` (random weights, so a check of the mechanism and no
forecast for a trained model):

| budget | extra router runs | reads predicted | used | wasted | misses |
|---|---|---|---|---|---|
| full | 17 | 2 | 2 | 0 | 32 |
| half | 72 | 56 | 40 | 16 | 99 |
| quarter | 72 | 71 | 53 | 18 | 150 |
| one slot | 72 | 48 | 41 | 7 | 221 |

That is the host's. Metal at half and a quarter: 71 and 72 router runs,
58 and 71 reads predicted, 42 and 53 used, 16 and 18 wasted. At the full
budget its prefill has pinned every layer whole, so nothing is guessed.

**To measure** (a person, quiet hardware, ADR 0006), with a checkpoint
larger than RAM on a local NVMe drive and then one that fits:

```bash
export FRINK_EXPERT_CACHE_BYTES=$((16 << 30))
for io in cached direct; do for ahead in 0 1; do
  sudo purge    # Linux: echo 3 | sudo tee /proc/sys/vm/drop_caches
  FRINK_EXPERT_IO=$io FRINK_EXPERT_GATE_AHEAD=$ahead ./target/release/frink \
    -m model.gguf -f prompt.txt -n 128 --temp 0 --no-cnv -dev none
done; done
# Metal. The load says how much of the file it maps and in how many
# buffers ("frink: Metal maps ..."); watch `memory_pressure` beside it.
for io in cached direct; do for ahead in 0 1; do
  sudo purge
  FRINK_EXPERT_IO=$io FRINK_EXPERT_GATE_AHEAD=$ahead ./target/release/frink \
    -m model.gguf -f prompt.txt -n 128 --temp 0 --no-cnv -ngl 99
done; done
# What the guesses came to, from a server started with the same variables:
curl -s localhost:8383/metrics | grep frink_expert_
```

Not `frink bench`: it loads every expert resident and reads none of
these variables.

`cached` can win where the checkpoint fits in RAM, since the page cache
is then a second tier behind the slab; that is what the second run is
for. The fade's 7/8 and 16 tokens want the same runs.

## The questions

| | Answer |
|---|---|
| **Layout** | Stock GGUF, read positionally at raw offsets (`loader/expert_source.rs`), as the reference engine does. A repack would turn 3 seeks per expert into 1; only worth it if seeks prove binding. |
| **Budget** | Bytes in, expert slot count out. `expert_budget::plan_cache_budget` (`pool.rs:170`) already computes it with two layers of prefill headroom. Nothing calls it. |
| **Policy** | Earlier runs' counts seed the start, fading runtime counts take over, through one counter. |
| **Prefetch** | Within a layer: start the load after the router, overlap the rest of the layer (done on the host bodies, `MoeWeights::prefetch_experts`). Prefill streams whole layers, double-buffered (the host's bucketed prefill reads one expert ahead; whole layers remain). |
| **Cost** | ~4.8 tok/s decode and ~3-5 tok/s prefill at 1.47x oversubscription on a 128 GB M5 Max (reference engine's README). |
| **Verification** | Small MoE, tiny budget (`gguf_roundtrip.rs:446`, `out_of_core_moe.rs`), plus a harness that locks RAM away so the ratio is testable on hardware we own. |
| **Order** | Measure, unblock Metal, shrink the machine. |

## Caches

The streamed path now has one slab. What remains is the split
vocabulary: `ExpertCache` + `expert_slots` (plans, hotness histogram,
prefill double buffer, many tests, no external caller) beside the wired
`ExpertStore`, and `ResidencyPlan` defined in both
`frink-core/src/residency.rs` and `frink-moe/src/lib.rs`. A host
`SlotDevice` (`HostSlotMemory`) and the SSD source
(`GgufExpertSource`) both exist.

## Hotness

`MoeWeights::activation_counts` (`crates/frink-models/src/routing_counts.rs`)
counts every selection once and reads two ways. The lifetime totals feed
`placement_plan` and `frink layer-divergence`. The expert store ranks by
the recent score, of which 7/8 is kept every 16 tokens the layer routes,
so an expert the text has moved on from stops outranking the current
ones after a few fades instead of after as many tokens as made it hot.
The clock is tokens, so without a profile the same prompt leaves the
same experts resident on any machine. With one, what is resident also
depends on how far the warm-up had come.

The counts are real on Metal too. The GPU-routed decode stack used to
overwrite one `top_k` buffer per layer and return no ids, so its counts
were zeros; `crates/frink-metal/src/moe_ids.rs` now logs a slot per
layer, read once after the wait the stack already has. Streamed layers
route on the host and count there.

What the device routes a whole batch at a time (the prompt stacks, the batch
lanes, the greedy steps, Qwen4, GLM-5.3-Flash, ZAYA1, Metis 1.6) does not feed these counts. It
reports its choices only to somebody who watches (`routing_watch.rs`,
`GET /admin/experts`), into a tally of its own, so that watching a model
moves neither an eviction nor a placement, nor the saved profile. Giving the
policy those counts too would change all three, and has not been measured.

The profile of earlier runs owns the cold start, which on a
4x-oversubscribed model is every first token. Runtime learning owns the
rest, since what is hot depends on the text. Only the very first run of a
checkpoint has nothing to go by.

## mmap

Free: demand paging, and on Metal the file's own pages aliased by
`MTLBuffer`s (`newBufferWithBytesNoCopy`). Not free: control over
eviction order and readahead, and the page cache competes for the same
RAM. Expert reads therefore go past it (`RangeFile`).

The loader still maps the same file for the resident tensors, and a page
a mapping has faulted in stays cached whatever the uncached descriptor
does. What that keeps, by `mincore` over a streamed run of a 28 MB MoE
whose cache was dropped first (macOS, budget three quarters of the
experts; pages wholly inside an expert tensor):

| run | expert pages cached |
|---|---|
| host, `direct` | 6 of 1716, by readahead past the resident tensors |
| host, `cached` | 1665 of 1716 |
| Metal, `direct`, one buffer over the file (before) | 1716 of 1716 |
| Metal, `direct`, resident ranges only | 6 of 1716 |
| the same, the file split in two shards | 5 of 1716 |

A count after one run can hold pages frink never asked for, because
`mincore` does not say who cached a page. Spotlight reads the first and
last MiB of a new file through the cache (`fs_usage` on CI's macOS 26
image: `mdworker_shared`, once per file), which read as 69 or 125 expert
pages in core (#893). It skips hidden directories, so the fixture lives
in one. `metal_expert_pages.rs` also judges only pages cached after each
of three runs, each from an evicted file, and only those further from a
resident tensor than `kern.preheat_max_bytes` (1 MiB), the most a fault
reads ahead.

A no-copy `MTLBuffer` is resident as a unit: the first command buffer
that binds it faults in every page under it, whatever the kernels read.
`frink_metal::weight_mmap` therefore plans the buffers from what the
loader says each tensor is for:

- a file with nothing streamed that fits one buffer is wrapped whole, as
  before and as llama.cpp does;
- otherwise only registered tensors are wrapped, rounded out to VM pages,
  those whose pages touch sharing a buffer. On the fixture that is
  147 KB in 5 buffers, 4 of its 9 pages shared with an expert tensor. A
  shared page cannot be avoided, since pages are what can be wrapped;
  there are at most two per run of resident tensors, and the load line
  counts them;
- no buffer passes `MTLDevice.maxBufferLength`, and a tensor lies whole
  in one buffer, because a kernel binds one. A single tensor over the
  limit is named on stderr and not mapped.

Each shard of a split GGUF is planned on its own. Every alias holds its
mapping, and drops the buffer before it.

**A file over `maxBufferLength`** (86.6 GB on a 128 GB M5 Max, where
`recommendedMaxWorkingSetSize` is 115.4 GB) used to lose the mapping
without a word: Metal returns nil one page past the limit, and each
tensor was then copied into a buffer of its own on first use, so its
bytes were held twice. Now it is split, streamed or not. The split was
checked on a small file under a lowered limit, not on one that large.
What has to fit the working set is the resident tensors, the slab and the
KV cache; `frink -m` prices that sum against
`recommendedMaxWorkingSetSize` before the load (`residency_report.rs`),
warns when it is over, and refuses under `--strict-budget`.

## Cost, said before the run

Reference numbers, GLM 5.2 IQ2_XXS (188 GiB) on a 128 GB M5 Max, 1.47x
oversubscribed:

| | fully resident (2 Macs, TP) | one Mac, SSD streaming |
|---|---|---|
| decode | ~16.8 tok/s | **~4.8 tok/s** |
| prefill (4096 tok) | ~94 tok/s | **~3-5 tok/s** |

Prefill is the disaster, not decode. The target here is 4.8x
oversubscribed; the reference engine offers no 32 GB recipe for any
DeepSeek V4 model, and its smallest Flash quant (~81 GB, ~2.5x here) is
the reachable target. `run.rs` already prints a budget report and
suggests `FRINK_EXPERT_CACHE_BYTES` when nothing fits, and the load says
what is in memory, what is on disk and how many experts the cache holds.
An expected tok/s range from this host's own curve remains.

## deepseek4 is a consumer, not a gate

`deepseek4` and `deepseek41` run on a dedicated engine
([`deepseek4.md`](deepseek4.md)) whose experts go through this store, on the
CPU and, for `deepseek4`, on the GPU and the CPU together
([how](deepseek4.md#experts-from-disk-on-metal)).
The Engram table of `deepseek41` and `hy_v4_flash`, larger than the experts, goes through no cache:
each row a token names is one positional read by the store's own reader.
`nemochonk` ([`nemochonk.md`](nemochonk.md)) runs on a second one, its
experts through this store too, and `qwen4exp`
([`qwen4exp.md`](qwen4exp.md)) on a third, its n-gram table read as
`deepseek41`'s is, and `glm5-next` ([`glm5-next.md`](glm5-next.md)) on a
fourth, and `zaya1` and `metis16`, whose gate and up are one tensor read as
two halves, on a fifth and a sixth. Mistral 5 Nano and DeepSeek-V4-Flash have streamed from their real
files; no real checkpoint of the others has been run, and `FRINK_EXPERT_GATE_AHEAD=1` is
refused on all of them. Build and verify
everything on MoEs that load from real files (OLMoE Q4_0, Qwen1.5-MoE)
and `test_moe_fixture`.

## Order

```
1  measure what exists          no code; the plan rests on an unmeasured claim
2  unblock Metal                packed and prefill paths for streamed layers
3  shrink the machine           --simulate-used-memory; makes the ratio testable

then  metal mapping             done: weight_mmap.rs wraps resident ranges only
      metal routing readback    done: moe_ids.rs
      async expert reads        done: a pread pool instead of one thread
      read advice               done: uncached reads instead
      priorities, gate-ahead    done, host and Metal, opt-in
      byte budget to slot count
      prefill double buffer     already built in frink-core, unwired
      profile between runs      done: expert_profile.rs; none is shipped
```

`no-repack` stays closed unless step 1 reopens it.
