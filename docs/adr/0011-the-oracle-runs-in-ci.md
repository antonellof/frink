# 0011. The oracle runs in CI, and the pin moves on a schedule

Status: Accepted
Date: 2026-10-28

## Context

ADR 0001 makes llama.cpp the oracle, but CI never builds libllama.
Goldens are generated on a laptop and checked in, so a regression
against llama.cpp shows up only when someone regenerates them. Moving
the pin from `5b59b83` to `604cc430` (913 commits) took a manual audit
and found three served architectures whose upstream behaviour had
changed under us.

## Decision

- CI builds llama.cpp at the pin (cached by commit) and the
  `tools/llama_logits.c` dumper against it, and runs `frink parity` on
  every synthetic fixture: tokenizer, first-token logits and a greedy
  multi-step decode.
- A scheduled job runs the same suite against llama.cpp `master` and
  reports which architectures drift. Moving the pin starts from that
  list.
- A checked-in model-level golden is a cache of the oracle's answer,
  not a second source of truth: CI regenerates it and fails when it
  differs. Kernel goldens checked against independent NumPy references
  are unaffected.
- A golden answered by libllama's Metal build is the same cache, for a
  file whose CPU answer is another one. No CI host has that build, so
  its row in `tools/oracle/goldens.tsv` keeps the invocation and CI
  does not regenerate it. An M5's tensor units and an older GPU round a
  GEMM differently, and CI's Mac is an older one, so check a Metal golden
  with both settings before a push: as it is, and with
  `FRINK_METAL_TENSOR=0` against a libllama run with
  `GGML_METAL_TENSOR_DISABLE=1`. Where the two answers part, record both
  (`encoder_metal.rs`). CI's Mac has no bfloat either: run the Metal suites a
  third time with `FRINK_METAL_TENSOR=0 FRINK_METAL_BF16=0`.
  Where ggml-metal has no kernel for a step, libllama's `-ngl 99` answer is a
  mixed run: its scheduler takes that step to the CPU and back. It is still the
  golden, since it is what llama.cpp answers, and the test names the step, which
  the scheduler's log (`GGML_SCHED_DEBUG=2`) shows with all the others on the
  GPU (`rwkv6_metal.rs`: the gated linear attention of `rwkv6qwen2`).
- Where a layer chooses (an indexer's positions, a router's experts), a
  Metal golden's prompt passes `tools/oracle/prompt_margin.py` first:
  libllama alone gives one answer over the cuts of the prompt, under
  last-bit changes of the f32 weights and, for an f32 file, on its CPU.
  Otherwise the golden is one of two right answers and the next GPU gives
  the other. The prompt is never chosen by where frink passes.
  The moved weights can leave a near tie standing, as they did on prompts of
  `grovemoe_q8`, `bienenelfe1` and `mistral_large4` (#1201): libllama takes
  another expert or position with tensor units than without, and its 64
  copies show nothing of it. So a new Metal golden's prompt for such a model
  passes `tools/oracle/choice_margin.py` too.
  Take no golden from `inkling2_loop_tiny` or `inkling2_loop_metal_tiny` over
  a prompt of 20 tokens or more: rounding alone changes the text. On
  libllama's CPU, 3 and 36 of the 64 copies write other tokens at 20, and 62
  and 64 at 40 (#1201). `inkling2_loop_wide_tiny` is the file for longer
  prompts.
  One exception: where the CPU differs only by its order of exactly equal
  scores, which ADR 0009 documents, and Metal's own answer holds over the
  batch sizes and the 64 copies, the golden stands, with the count of ties in
  the test (`glm_dsa_tiny` in `mla_dsa_metal.rs`).
- A Metal golden's limit comes from how far the last bits of the weights move
  libllama: twice that, or that spread itself through `metal_limit`
  (`tests/common/engine_golden.rs`), which doubles it on a GPU where
  ggml-metal multiplies nothing. GitHub's macOS runner is one (`Apple
  Paravirtual device`, family Apple5, no simdgroup reduction): libllama leaves
  the matrix products, the softmax, the routers and the sorts between them to
  the CPU there, so it cannot answer for a GPU, and frink, which does run on it,
  has other last bits than on a real one. With six experts that tie, libllama
  on that runner takes the CPU's order and not ggml-metal's. So a golden is
  neither made nor questioned by a libllama on that runner.
- The same rule gives a limit to Frink's batch of 48 against its batches of 7
  (`deepseek4_metal_f32_tiles.rs`, `xing4_0_metal_f32_tiles.rs`), prompt by
  prompt: `tools/oracle/sevens_limits.py` runs libllama's Metal in sevens over
  the file and 64 copies and writes twice the farthest move. Where one copy alone
  turns a near tie, it is left out of that prompt's limit; where more do, the
  limit keeps them and is weak, and the test names the prompt. These limits
  replaced a flat one after Frink had missed it on two prompts (#1245), so the
  rule was written before libllama's runs but not before Frink's.

## Consequences

CI gets slower by one cached C++ build. In exchange, point 2 of
[the north star's "done means"](../plans/north-star.md#done-means) is
enforced on every PR rather than on each audit (`scripts/oracle.sh`,
the `oracle` job in `ci.yml`; `oracle-master.yml` is the scheduled run
against `master`). Tracked in #402.
