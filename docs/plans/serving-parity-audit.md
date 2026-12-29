# Continuous-batching serving features: what is here, read against the code

Audited 2026-09-23 against `1c89868`; the preemption section
2026-10-28. Every row carries the file and line that decides it,
because the last two audits of this kind found
prose describing a leak that had been fixed and a refusal called an
absence. A capability table nothing checks is a claim, not an audit.

The reference design is the one the high-throughput serving engines
converged on: one decode loop over every in-flight sequence, KV in
fixed-size pages with a block table, a prefix tree over those pages,
and an admission policy that reads the tree. Each section below says
what frink does, where, and what it does not do.

## Continuous batching

**Implemented.** `crates/frink-server/src/serving/batch/worker.rs:1`
states the loop: *drain, admit, apply cancellations, run one prefill
chunk and one batched decode step, then flush whatever finished.* A
request that arrives mid-generation is admitted on the next tick and
joins the same decode step as the rows already running; it does not
wait for them to finish.

- Admission: `worker.rs:69` (`admit`), capped by both a sequence count
  and a block budget (`block_budget.rs`). A head job that does not fit
  stops the line rather than being skipped, because skipping on SIZE
  is a starvation bug. Among the first eight waiting jobs, request
  `priority` (#541) is ranked ahead of cache depth (absent is `0`, ties
  keep arrival order, and the four-skip anti-starvation bound still
  wins).
- One row's state is a value (`row.rs`, `Slot`), so rows are added and
  removed without a second code path.
- Per-row timing is owned by one type (`clock.rs`), which is why
  `usage` cannot be built without its rates or its prefix reuse.

**Measured**, 2026-09-23, M2 Pro, Llama-3.2-1B Q4_K_M, two interleaved
passes: 37.8 tok/s at concurrency 1 rising to 67.0 at 16, and 48.4
against 61.8 tok/s with batching off and on at concurrency 8. Passes
agreed within 1.2%.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/serving-scaling-dark.svg">
  <img alt="Aggregate throughput rises from 37.8 tok/s at concurrency 1 to 67.0 at concurrency 16." src="../assets/serving-scaling-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/serving-batching-dark.svg">
  <img alt="Eight concurrent requests reach 48.4 tok/s with batching off and 61.8 with it on." src="../assets/serving-batching-light.svg">
</picture>

### Preemption

**Implemented, opt-in** (`FRINK_CB_PREEMPT_AFTER_TICKS`, unset by
default). Recompute-style: a decoding row is evicted, its blocks go
back to the ledger, and when it is re-admitted it prefills its prompt
followed by every token it had generated, then carries on.
`serving/batch/preempt.rs` holds the policy and states it in full.

- **Two triggers.** A wait bound: the job admission would take next
  having waited that many admission passes behind rows that hold
  large reservations. `make_room` (`preempt.rs:148`) then evicts the
  lowest-priority eligible decoding rows (ties most recently admitted
  first, never evicting a row strictly above the waiting request's
  priority), as few as make that job fit under BOTH caps, or none if
  every eligible row together would not. And a block fault: with
  preemption on, rows grow lazily (#690, `serving/batch/growth.rs`). A
  request reserves what its prefill writes, on the block budget and in
  its paged lease, and before each decode step takes the block the step
  writes, plus room for a speculative block when that is free (a draft
  never evicts; a row short of room drafts a shorter block). A step that
  cannot get its block evicts in the same shared order (`eviction_order`,
  lowest priority first, ties newest first), which can be the row
  itself. A paged lease short of pages first takes back pages only the
  radix tree holds, as admission does. Without preemption a request
  still reserves `prompt + max_tokens` up front, because nothing could
  relieve a fault.
- **What survives is one type.** Everything a row has produced that a
  recompute cannot reproduce lives in `answer.rs` (`Answer`): the
  sampler's RNG position, the grammar parse, the reasoning budget, the
  stop matcher's withheld tail, the UTF-8 tail, the text already
  streamed, and the clock. The row is split by `Slot::into_parts`
  (`row.rs:333`), whose destructure has no `..`, so a field added to
  `Slot` does not compile until it is classified as carried or
  recomputed. New and resumed jobs go through the same `admit` and
  `accept`; a resumed one differs only in what its prefill runs.
- **Where it goes.** The front of the queue, behind the job it made
  room for. Placed in front of it, it would be re-admitted into the
  blocks it just gave up.
- **It terminates.** `MAX_PREEMPTIONS = 4` (`preempt.rs:58`) per
  request. Past that a row is admitted with its whole answer, so it
  runs to completion without faulting, and the queue is the strict
  FIFO that already cannot starve. A row that grows can always evict
  itself, so a fault never waits on a row that cannot be evicted.
- **Refused for sliding-window paged rows.** Their KV depends on when
  each slide ran and on anchor state held by the lease, and a
  recompute from tokens reproduces neither. They are not evicted; the
  job waits as before.
- **Refused for image rows** (`BatchPrompt::recomputable`, #407). A
  recompute runs the prompt's tokens followed by the generated ones,
  and those say nothing of an image. An image row reserves its prompt's
  rows and its whole answer at admission, as every row does without
  preemption, so it never faults for a block.
- **A resumed row is never failed mid-stream for want of pages.** The
  block budget can admit it while the paged store refuses (the radix
  tree can pin pages the budget counts as free). A fresh row then gets
  the retryable `KvPoolExhausted`, since it has sent nothing; a resumed
  row goes back to the head of the line with its answer and its
  reservation returned, and asks the store again on the next pass
  without waiting `queue_wait`, which would stall the rows whose pages
  it needs (`accept::Accepted::Requeue`, #408).
- On a paged store the evicted row publishes its pages to the radix
  tree before its lease drops, so re-admission can adopt them. It
  keeps the `cached_tokens` figure from its FIRST admission: what it
  adopts later is mostly its own publish, not reuse.

Tested in `serving/batch/tests/preempt.rs`, each test sabotaged once
and confirmed red: forced preemption produces the unpreempted tokens
at temperature 0 and the same draws under a seeded sampler; streamed
deltas concatenate to the unpreempted text while a stop string is
withholding; two rows that cannot both fit both finish, under either
cap, with at most `MAX_PREEMPTIONS` evictions each; and the paged path
with a prefix tree gives the reference tokens.
`serving/batch/tests/growth.rs` holds lazy growth to the same: two
requests on a budget or a paged store that holds both prompts and not
both answers, with the wait bound out of reach so every eviction is a
block fault, run together, give the reference tokens and streamed
text, and give every block and page back.

Those tests prefill one token per chunk, so a recompute there runs the
same per-token path the evicted row's KV was written by. A server
prefills `prompt ++ generated` in one chunk, which on a GPU is the
batched prefill kernels rewriting positions the decode step wrote.
`serving/batch/tests/recompute.rs` (#691) runs every prompt and every
recompute as one chunk, contiguous, paged, and paged with a prefix
tree, and holds the preempted run to the same requests with preemption
off, token for token, on the CPU and (ignored, any Apple Silicon Mac)
on Metal with the fused attention on:
`cargo test -p frink-server --features metal -- --ignored recompute`.
The Metal run is bit-identical. It first failed on the paged path with
a prefix tree, and not for numerics: the decoder's Metal KV arena was
matched to a sequence by its row count, so a recompute adopting a
prefix as long as the previous prompt attended over that prompt's keys.
The arena now records which cache it mirrors (`KvCache::identity`).

**Measured once, stays opt-in (#761).** On an Apple M5 Max at v0.73.0
(Qwen3-1.7B Q8_0, Metal, `-cb`, `FRINK_CB_KV_BLOCKS=6` of 256 so that
only two requests fit and the rest queue; `frink serve-bench` with 48
requests, concurrency 16, about 500 prompt tokens and 256 output tokens
each), three rounds alternating off, `FRINK_CB_PREEMPT_AFTER_TICKS=0`
and `=16`:

| round | output tok/s off / 0 / 16 | mean TTFT s off / 0 / 16 | p99 TPOT ms off / 0 / 16 |
|---|---|---|---|
| 1 | 18.2 / 12.6 / 17.7 | 173 / 232 / 119 | 504 / 703 / 1895 |
| 2 | 13.9 / 14.7 / 16.6 | 219 / 195 / 162 | 627 / 557 / 1672 |
| 3 | 35.0 / 22.6 / 23.0 | 85 / 127 / 107 | 180 / 383 / 1645 |

The host was an interactive desktop, not a quiet one (the off arm alone
ranges 13.9 to 35.0), so only the paired direction is read from it:
`0` costs throughput in two rounds of three, `16` lowers mean TTFT in
two of three but pushes p99 TPOT past 1.6 s because an evicted row's
re-prefill stalls the tick, and both evict about 190 times for 48
requests, so the per-row cap of four binds and the policy thrashes in
this regime. Nothing here argues for turning it on by default.
`frink_scheduler_preempted_total` on `/metrics` counts evictions.

Preemption happens between ticks, never inside one: a GPU cannot
preempt a running kernel.

### The per-step token budget

A tick runs one prefill chunk and then one decode step over every
in-flight row. The chunk was a CONSTANT and the decode step is
`rows.len()` tokens wide, so a tick cost `chunk + rows`, growing with
the batch, and nothing bounded the pair.

That cost lands on the wrong request: every decoding row waits out the
whole prefill chunk before its next token, so admitting one prompt
raises inter-token latency for everybody already answering, and the
more rows are decoding the more waiting the same chunk causes. The
knob that bounds it cannot exist while prefill and decode are budgeted
separately, because the quantity to bound is their SUM.

The high-throughput serving engines answer this with one budget per
step, spent by prompt tokens and generated tokens alike, with no phase
distinction. `serving/batch/step_budget.rs` is that at this worker's
shape: the decode width is known before the prefill chunk runs, so the
chunk takes what is left of `max_batch_tokens`
(`step_budget.rs:58`, `FRINK_CB_MAX_BATCH_TOKENS`) rather than a fixed
number.

Two properties, both tested rather than argued:

- **It can only take work away.** The configured `prefill_chunk` stays
  the ceiling, so a server tuned by that knob keeps its meaning, and a
  tick of text never costs more than it did before.
- **It cannot deadlock.** A budget alone does: once enough rows are
  decoding the remainder is zero, no prompt advances, and the rows that
  would free the budget wait on a prompt that never runs.
  `MIN_PREFILL_CHUNK` (`step_budget.rs:66`) is the floor, driven to
  completion by `a_saturated_batch_still_advances_its_prompts` rather
  than read off the constant.

The floor means the budget is a TARGET and not a cap: a batch wider
than the budget still costs `rows + MIN_PREFILL_CHUNK`. Bounding it
strictly would mean preempting decoding rows to narrow the step. The
preemption above evicts to ADMIT a waiting job and never to narrow a
step, so the floor stands.

**An image can pass the budget too.** One whose rows attend to each
other is one forward, up to `n_batch` rows, because cutting it would
change its answer; every decoding row waits it out, as on llama-server.
A causal image is cut to the budget like text
(`mmproj::cursor::ChunkRun::next`, #407).

**The first version of the test asserted the wrong property.** It said
per-tick work was FLAT, and it is not: at a narrow batch the
configured chunk binds rather than the budget, so a tick costs
`rows + chunk` there and `max_batch_tokens` once the budget starts
binding. The test failed and the claim was wrong, which is the same
lesson `cache_aware`'s "reordering alone saves nothing" already
carries.

## Paged KV

**Implemented.** `crates/frink-core/src/cache.rs` is the store:
`block_size` positions per block over a shared budget of blocks
(`cache.rs:48`, `cache.rs:58`), handed out as `PageGroup`s. A sequence holds a
lease, not a contiguous buffer, so its KV is scattered and its pages
are returned when it ends.

- Copy-on-write fork: `generate/paged_lease.rs:287`. A fork shares whole page
  groups and copies only the part-written tail. It REFUSES on a
  sliding-window model (`ForkRefused::SlidingWindow`), because two
  sequences recycling out of one page set is a use-after-free that
  reads as another position's tokens.
- Chunked prefill: `serving/batch/prefill.rs:238`, with a test pinning
  that chunking does not change the logits.
- Quantized KV wires: `f16`, `q8_0`, `fp8`, `q4` on Metal, the last
  with a Hadamard rotation on K, one type for K and V; `q8_0` on the
  CPU's host store, behind llama.cpp's attention rotation (#535), K and
  V each at its own type (`-ctk`, `-ctv`, #788).

**Not implemented:** swapping pages to host memory under pressure. The
pool is reclaimed from the prefix tree (below) or the request waits.

## Prefix caching over paged KV

**Implemented.** `crates/frink-server/src/policy/radix/` is a radix
tree over page indices: `match_prefix` (`plain.rs:191`) and
`insert_prefix` (`plain.rs:201`); `lock` (`plain.rs:240`) and `unlock`
(`plain.rs:254`), so a prefix a live lease adopted cannot be taken
from under it; and `evict` (`plain.rs:282`), taking the least recently
matched unlocked leaf and cascading into a newly childless parent.

- Namespaces: `salted.rs` is one tree per caller salt, loaded model and
  set of LoRA scales over one page pool, with round-robin eviction
  across namespaces. Two callers with byte-identical prompts share
  nothing, and neither do two models. A swapped-out model's pages are
  freed at the swap, or with their last reader.
- Reclamation is wired on both decode paths: `generate/paged_acquire.rs:285`
  (`reclaim_from_tree`) calls `evict` for `acquire_paged_caches`,
  which the private loop and the batched worker both go through, and
  for a lease growing mid-answer (`PagedLease::grow_to`, #690); the
  caller retries immediately rather than charging reclamation against
  its deadline.

**Measured**, same conditions: a 757-token shared system prompt is
reused 736 of 757 tokens deep (97.2%), 938 ms cold against 410 ms
warm. A
different salt with identical prompt text reuses nothing. Reported
through `usage.cached_tokens` on both paths since 0.49.0; before
that the batched path adopted correctly and reported zero, which is
what the measurement found.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/serving-prefix-dark.svg">
  <img alt="A cold request answers in 938 ms, a warm one in 410 ms, and one under a different cache salt in 879 ms." src="../assets/serving-prefix-light.svg">
</picture>

**Reproduce:** `frink serve-bench --shared-prefix 4000 --requests 32`.

Every number above comes from
[`benchmarks/receipts/serving/serving_features_m2pro_0.49.0.json`](../../benchmarks/receipts/serving/serving_features_m2pro_0.49.0.json),
which the charts are generated from and which
`documented_serving.rs` checks this prose against. A chart drawn from
numbers typed in beside it is two structures that must agree with
nothing enforcing it.

## Cache-aware admission

**Implemented.** `serving/batch/cache_aware.rs`. When a prefix tree is
configured, admission ranks the first `WINDOW = 8` waiting jobs by how
much of each prompt the tree already holds and admits the deepest.

Two hard bounds make starvation impossible rather than unlikely: only
the first eight are considered, and no job may be passed over more
than `MAX_SKIPS = 4` times, after which nothing overtakes it and the
scan stops at it. `a_job_cannot_be_passed_over_forever` drives the
queue rather than reading the constant.

The peek is read-only (`plain.rs:165`, `peek_cached_len`), so ranking
a job that is not admitted neither splits a node nor stamps the LRU
clock: asking through the ordinary lookup would make recency reflect
what was considered rather than what was served.

**Not measured end to end.** With cache depths held fixed a reordering
saves nothing, and a test says so because the first draft asserted a
saving the arithmetic did not support. The saving is under page
pressure, where a cached prefix is lost by waiting: 3000 prefill
tokens against 1200 on the modelled three-job case. **That is a unit
test with an eviction model in it, not a server reading**, and it is
the one number in this document that did not come off a socket.

## What is not here

| | |
|---|---|
| Preemption / row eviction | Implemented, opt-in (`FRINK_CB_PREEMPT_AFTER_TICKS`). Recompute-style, triggered by a wait bound; see Preemption above. Measured on Metal, no gain, stays off (#761). |
| KV swap to host | Not implemented. Pages come back from the tree or the request waits. |
| Per-layer sliding-window eviction on paged KV | Not implemented. A page group holds one block in every layer, so the paged store slides only a model whose every layer shares one window; an alternating model (Gemma-2/3, gpt-oss) holds its whole context there. The contiguous store, which the server uses without `FRINK_PAGED_KV_BLOCKS`, evicts per layer by default, with speculative rollback, the prefix cache and `n > 1` forks working on it; on the KV pool (`FRINK_KV_POOL_BLOCKS`) a windowed layer reserves only its window's peak, or the prompt when that is longer ([#61](https://github.com/antonellof/frink/issues/61)). |
| Tensor / pipeline parallel | Not implemented. Single process, single device. |
| Disaggregated prefill | Not implemented. |
| Multi-device expert residency | Not implemented. Expert residency executes on one device, through the host and Metal expert slots (`frink-core/src/expert_slab.rs`, #406). Nothing spreads experts across devices. |

Present and worth naming because they are usually listed beside the
above: speculative decoding (prompt lookup, a draft model or a DFlash
draft, on `frink run`, the server's private loop and inside the
continuous batch, #614 and #615),
grammar- and schema-constrained decoding, LoRA adapters
(`frink-models/src/lora.rs`), and an OpenAI- plus Anthropic-compatible
API surface.

## Throughput against another engine

**Not measured, deliberately.** Cross-engine numbers need a quiet box.
The CPU and CUDA rows in `benchmarks/RESULTS.md` come from rented
hardware and every one of them is currently marked stale against this
build. Metal is the one backend a local Mac is the sanctioned hardware
for, and at the time of this audit `suggestd` and `spotlightknowledged`
were each holding about 90% of a core, which `CLAUDE.md` names as
disqualifying. A number taken then would be a fact about the desktop
session.

The serving figures above are self-relative: one build against itself
on one box, interleaved, which is exactly the kind of measurement a
loaded machine can still support, and is why they are quoted and a
throughput comparison is not.
