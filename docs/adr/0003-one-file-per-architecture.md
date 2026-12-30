# 0003. One file per architecture, built from shared blocks

Status: Accepted
Date: 2026-10-28

## Context

llama.cpp adds a model as one file in `src/models/<arch>.cpp` that
calls shared builders (`build_norm`, `build_attn`, `build_ffn`,
`build_moe_ffn`) from `llama-graph.cpp`. Its architecture list and
tensor names live in `llama-arch.cpp`, hyperparameter reads in
`llama-model.cpp`.

Frink instead spreads an architecture across about a hundred feature
modules in `crates/frink-models/src/` (one per optional behaviour) and
a set of tables in `capability.rs` (5000+ lines, mostly triage prose)
and `loader/arch_tables.rs`. To answer "what does `kolibri1` do" you
grep a dozen tables. To add one you edit all of them, and a table you
forget fails silently. This is the repo's dominant bug shape: several
structures that must agree, with nothing enforcing it.

## Decision

Mirror llama.cpp's layout, in Rust:

| llama.cpp | frink |
|---|---|
| `llama-arch.cpp` (enum, names, tensor names) | `frink-models/src/arch.rs` |
| `llama-model.cpp` (hparams) | `frink-models/src/loader/` |
| `llama-graph.cpp` (`build_attn`, `build_ffn`, ...) | `frink-models/src/decoder/` blocks |
| `src/models/<arch>.cpp` | `frink-models/src/models/<arch>.rs` |

Each `models/<arch>.rs` holds a `ModelDef { names, source, profile,
facts, evidence }`, and `REGISTRY` lists them. A file names the
llama.cpp source it was read from, with line numbers. What follows from
that:

- The architecture catalog and `AUDITED_GENERIC_GQA` are built from the
  registry at compile time. A name with two rows fails the build.
- The per-layer choices (norm placement, RoPE, window, FFN kind) are one
  value, `ModelConfig::layer_spec(l)`, which the host, Metal, CUDA and
  Vulkan paths read. It is a function and not a cache, because tests
  change `config` after load.
- `ModelDef.names` holds raw GGUF names. An alias resolved by
  `canonical_architecture` (`llama-embed`) stays outside the registry.
- A lookup keyed by name answers through `ArchFacts::of`. A new
  `ModelConfig` field does not compile until the Metal eligibility test
  decides what it means there.
- `gemma3n` and `dflash` stay in the legacy tables until they are audited,
  so a row written ahead cannot be served. An embedding architecture
  (`gemma-embedding`) stays there as well: it has no `ModelDef`.

## Consequences

Adding an architecture becomes: one file, one registry line, one
fixture, one golden. Reviewers compare `models/<arch>.rs` against
`src/models/<arch>.cpp` side by side. The triage prose in
`capability.rs` moves to the triage test and shrinks to one line per
row. The migration (#403) is done; its steps are in the
[plan as it was deleted](https://github.com/antonellof/frink/blob/c5c45d7a/docs/plans/arch-registry-migration.md).
