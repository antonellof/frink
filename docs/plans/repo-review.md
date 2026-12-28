# Repository review, 2026-12-26

North-star section I. What a read of the code, the rules, the docs and
CI found, and the order to fix it in. This is a design doc and not a
second ranking: correctness and speed work that has an issue is ranked
in [`north-star.md`](north-star.md) and is not repeated here. Delete
this file when its last step lands ([ADR 0007](../adr/0007-issues-plans-adrs.md)).

Nothing was timed ([ADR 0006](../adr/0006-measurement.md)). A cost named
below is a hypothesis until a person measures it.

## Performance

1. **Sampled decode allocated for every token.** Done: a top-k that
   runs first no longer sorts the whole vocabulary
   (`Candidates::refill`), and `Sampler` keeps the scores, the candidate
   list and the distribution between tokens. With `--top-k 0` the full
   sort stays.
2. **There is no `[profile.release]`**, so releases build with 16
   codegen units and no LTO, while `frink-core` calls the `frink-quant`
   kernels across a crate boundary. Compare thin LTO and
   `codegen-units = 1` on a quiet host, with the build time beside it.
3. **CUDA kernels are compiled by NVRTC in every process.**
   `frink-cuda/src/modules.rs` keeps the PTX in memory only. Cache it on
   disk, keyed by source hash, target and compiler version.
4. **A cold model file is read with no advice to the OS**, where
   llama.cpp prefetches it. `--load-mode` is accepted now but for `dio`;
   the pinned llama.cpp has no `--mlock` or `--no-mmap`, as the first
   draft of this review said. Left: first-token latency on a cold file,
   which needs a measurement.
5. **Guards on speed that need no stopwatch.** Scheduler switches were
   already held by `tests/decode_scheduler_choice.rs`, which the first
   draft of this review missed. Allocations per decode step now are too,
   by `tests/decode_step_allocations.rs`: 55 a layer for each token, all
   of which could be reused buffers. The kernel chosen per kind was
   already pinned by `docs/KERNELS.md` and its test.

## Safety

6. **`unsafe` without `// SAFETY:`.** Done:
   `clippy::undocumented_unsafe_blocks` is on in every crate that has
   `unsafe`. Writing the comments found lengths that were checked in
   debug builds only (`frink-quant`, `frink-core`), a public `seq_len`
   that could send a read past a KV store, no-copy buffers that outlived
   their pages (`frink-metal`), shared activation quads of another batch
   that sent a write past the output (`frink-core`), and launches wider
   than their buffers (`frink-cuda`). All are checked now.
7. **Nothing was fuzzed.** [`fuzz/`](../../fuzz/README.md) has targets
   for GGUF, safetensors, the grammar and JSON-schema parsers and the
   PNG and JPEG decoders, run weekly. The first run found a panic on a
   PNG palette with a cut colour, now refused, and the first scheduled
   one a leak in `ModelConfig::from_gguf`, now fixed. The tool-call
   parsers, private to the server, are held by
   `policy::parser::hostile` instead.
8. **Miri and the thread sanitizer run over `cpu_pool`**, weekly and on
   a change to it (`.github/workflows/sanitizers.yml`). Both are clean,
   and both report a race when the pool's orderings are relaxed. Miri
   cannot run the SIMD kernels or map a file, and the scalar twins are
   safe code, so it goes no further. Neither covers the server's locks:
   `PagedRoom::of` read-locked one layer of the paged store twice, which
   deadlocks when a writer queues between the two. A stress test found
   it; `sizing_a_request_never_waits_on_itself` holds it now.
9. **Supply chain.** `cargo deny` runs in CI (`deny.toml`), and its
   advisories daily (`.github/workflows/advisories.yml`), so a new one is
   seen without a push. The first run found twelve published advisories
   in the locked HTTP, TLS and JSON crates.

## Structure

10. **Files past the limit of ADR 0008.** The list is in
    `crates/frink-models/tests/file_sizes.rs`, which fails when a file
    joins it. The largest are split, each as a pure move:
    `frink-server/src/lib.rs` and `generate.rs`, `frink-quant/src/lib.rs`,
    `frink-metal/src/gpu.rs` and `attn.rs`, and
    `frink-core/src/attention.rs`. The rest are split before their next
    feature.
11. **About 250 `allow(clippy::too_many_arguments)`.** Give kernel
    launches a parameter struct as their file is split. The CPU attention
    tiles take a `KvTile`, which checks its bounds when it is made. The
    public `causal_gqa_attention_*` functions keep their lists: they are
    published API of `frink-core`.
12. **Goldens compiled as Rust source: left as they are.** About 28,000
    lines under `tests/common/mmproj_*`, but a suite with 10,000 of them
    compiles in 0.40 s against 0.44 s for one with 15, and the oracle
    rewrites the constants in place.
13. **`frink-inference` only re-exported the other crates.** Landed:
    `Model` loads, generates, streams and chats, over the token loop and
    the tokenizer `frink run` uses, and its tests run on a fixture. The
    dedicated engines are not behind it yet and are refused by name.

## Rules and docs

14. **`API.md` and `CLI.md` against the code.** The flags were already
    held both ways by `frink-cli/tests/documented_flags.rs`, which the
    first draft of this review missed. The endpoint table now is too, by
    `frink-server/tests/documented_routes.rs`. The request fields are held
    by `documented_request_fields.rs`.
15. **`multimodal.md` is 2,500 lines, most of it about steps that
    landed.** Move what lasts into an ADR and keep the steps still open.
    Error messages cite the file, so its path stays while #407 is open.
16. **`CHANGELOG.md` was over 7,000 lines.** Releases up to 0.69 are in
    [`docs/changelog/`](../changelog/), by range.

## Cleanup

17. **`allow(dead_code)`.** Most are conditional on a feature or target
    and are right. The one over `policy::parser` is gone, with what it
    hid. `frink-server` keeps an unconditional one only over
    `policy::anchor`, for #61; a field that is read and not used says why
    in an `expect`, which fails the build once it is used.
18. **Override variables whose question is answered.** List the
    `FRINK_*` switches that choose between two code paths, and delete
    the losing path once a receipt exists. The rayon arm of `par` goes
    with #27.
19. **Local branches and worktrees.** Delete the merged ones. The
    unmerged ones and the ignored directories at the root are the
    owner's to decide.

## Checked, and not a problem

- The fixture scripts in `scripts/` are all named by a test, a doc or an
  architecture file. Only `llama_cpp_file_map.py` is not.
- The `FRINK_*` names missing from `CONFIG.md` are C macros in kernel
  sources, and a few variables for tests and builds.
- The variables `CONFIG.md` lists as removed are read by nothing.
- Stale benchmark rows are marked, and `RESULTS.md` says why they stay.
- [ADR 0012](../adr/0012-generation-outside-llama-cpp.md) is not in
  `CLAUDE.md`'s rules because it is still `Proposed`.

## Order

- **Step 0, docs and guards. Landed with this file:** the roadmap brought
  up to date (open issues it did not rank, finished items, closed issues
  cited as open), the finished registry plan folded into ADR 0003,
  `CLAUDE.md`'s missing rule and layout, and the file-size list.
- **Step 1:** 1, 9 and 17 have landed; left is 2, as a branch for a person to measure.
- **Step 2:** 5, then 6 and 7.
- **Step 3:** 8, 10 to 13.
- **Step 4:** 14 to 16, and 4.
- **With the next CUDA rental:** 3 and 18.
