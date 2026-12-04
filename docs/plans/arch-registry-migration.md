# Architecture registry migration (#403)

Implements [ADR 0003](../adr/0003-one-file-per-architecture.md). Line
numbers are from `e1f8771`.

## Where architecture identity flows today

- `ModelConfig::from_gguf` (`loader/model_config.rs:46-52`) reads
  `general.architecture`, resolves the catalog row
  (`capability::resolve_profile`, `capability.rs:2115`), then makes
  about 60 name-keyed calls in an order the file header says matters.
  The unaudited gate runs last (`:1199`).
- `Decoder::from_gguf` (`loader/decoder_from_gguf.rs:82`) keys its
  tensor tables on the canonical name (`capability.rs:3376`) and
  `family` / `memory` on the raw name (`:775-784`).
- The decoder never reads the name; it reads `ModelConfig`, the layer
  weights, and the hand-written Metal predicates in
  `decoder/metal_eligibility.rs:79-180`.

About 110 static tables and 90 functions are keyed by architecture,
across `capability.rs`, `loader/arch_tables.rs` and roughly 40 feature
modules (norm, QK, FFN, SWA, RoPE, attention, residual, MoE, shapes,
tensors, refusals, engine choice). A few decisions are code, not rows
(`capability.rs:3534`, `:3695`, `:3875`, `rope_layers.rs:252`).

## Target types

- `models/facts.rs`: `ArchFacts`, one field group per table family,
  reusing today's row types; `ArchFacts::DEFAULT` means "absent from
  every table"; `HparamRules` holds function pointers for the
  code-shaped decisions.
- `ModelPlan { config: ModelConfig, layers, decoder: DecoderFacts }`,
  with `DecoderFacts` absorbing `ExecutionPlan`. Not built: step 15
  found `ExecutionPlan` had no reader and every field it held already on
  `ModelConfig` or the catalog's `ArchProfile`, so it was deleted rather
  than folded into a type nothing would read. `ModelConfig` is unchanged
  and the per-layer half is `LayerSpec` (step 13).
- `LayerPlan` is a pure function, `ModelConfig::layer_plan(l)`, built
  from today's per-layer accessors. Not a cache: 86 tests mutate
  `d.config.*` after load. Landed in step 13 as `crate::layer_spec::
  LayerSpec` / `ModelConfig::layer_spec(l)`, because
  `frink_moe::ResidencyPlan::layer_plan` already names the expert
  placement plan.
- `models/mod.rs`: `ModelDef { names, source, profile, facts, evidence,
  plan }` and `REGISTRY`. `AUDITED_GENERIC_GQA` becomes derived from
  entries with evidence, keeping its name and API. Landed without
  `plan`, for the reason `ModelPlan` was not built; `profile` is the
  catalog row, and the catalog is derived from it.

Guards (`models/tests.rs`): every registry name resolves exactly once;
audited if and only if it has evidence; no registry name remains in a
legacy table; an exhaustive `ModelConfig` destructure in the Metal
eligibility test so a new field forces a Metal decision.

## Steps, one PR each, no behaviour change

| # | Content | Verified by |
|---|---|---|
| 0 | Snapshot every fixture's `ModelConfig` (or refusal text) and per-layer weight presence | itself, sabotaged once |
| 1 | `ArchFacts` + `from_tables`; loaders read facts, call order unchanged | snapshots |
| 2 | First family: `llama` + Granite (`granite`, `granitemoe`, `granite-moe`) | `granite_family_graphs.rs`, snapshots |
| 3 | `olmo`, `olmo2`, `exaone4` | `olmo_graphs.rs`, `post_norm_only_graphs.rs` |
| 4 | Qwen family | `qwen3moe_graph.rs`, `qwen2moe_paris.rs` |
| 5 | Triage rows one match arm / fixture away | their tests |
| 6 | MoE routing families (olmoe, dots1, gpt-oss, phimoe, dbrx, grok, llama4) | per-family tests |
| 7 | Parallel residual families | `parallel_residual_graphs.rs` |
| 8 | ALiBi and learned positions | `alibi_graphs.rs`, `position_embd_graphs.rs` |
| 9 | SWA families, in batches 9a to 9c, then 9d for QK norm after RoPE and `talkie`, 9e for the remaining `one_match_arm_graphs` / parallel-dense MoE graphs, and 9f for the biased-LayerNorm, ungated-FFN, and projection-bias dense graphs, 9g for the fixture-away, per-layer-shape, MiniCPM and no-RoPE-layer dense graphs, 9h for the remaining audited dense graphs, 9i and 9j for the hybrid and recurrent graphs (the window's KV eviction itself is #61, separate) | `swa_pattern.rs`, `window_array_graphs.rs`, `one_match_arm_graphs.rs`, `skip_stream_graphs.rs`, `parallel_dense_ffn_graphs.rs`, `biased_layer_norm_graphs.rs`, `proj_bias_graphs.rs`, `per_layer_activation_graphs.rs`, `ungated_ffn_graphs.rs`, `pangu_embedded_graphs.rs`, `fixture_away_graphs.rs`, `per_layer_shape_graphs.rs`, `minicpm_graphs.rs`, `no_rope_layer_graphs.rs`, `sub_norm_graphs.rs`, `glm4_graphs.rs`, `glm4moe_graphs.rs`, `hrm_text_graphs.rs`, `attn_temperature_graphs.rs`, `layer_loop_graphs.rs`, `mamba_graphs.rs`, `falcon_h1_graphs.rs`, `granite_hybrid_graphs.rs`, `lfm2_graphs.rs`, `minimax_01_graphs.rs`, `minimax_m2_graphs.rs`, `nemotron_h_graphs.rs`, `plamo2_graphs.rs`, `qwen35_graphs.rs` |
| 10 | `AUDITED_GENERIC_GQA` derived from the registry | `documented_counts.rs`, `arch_coverage.rs` |
| 11 | Catalog and `ArchProfile` move to `arch.rs` | `arch_coverage.rs` |
| 12 | Triage prose shrinks to one line per row; arguments move into `tests/unaudited_triage.rs`, evidence prose into each `models/<arch>.rs` header | `unaudited_triage.rs` |
| 13 | `layer_plan` on the host paths | decoder tests |
| 14 | Metal eligibility derived from the plan | ignored Metal tests on hardware |
| 15 | Delete `ExecutionPlan` (no reader; its fields are on `ModelConfig` / `ArchProfile`) | `documented_capabilities.rs` (`the_execution_plan_stays_deleted`), the `model_config` snapshots |

## Progress

| Step | Landed | Moved to `models/` or added |
|---|---|---|
| 0 | #415 | `tests/model_config_snapshot.rs` |
| 1a | #428 | `models/facts.rs`, `ArchFacts::from_tables`; `ModelConfig::from_gguf` reads through it |
| 1b | #434 | `TensorFacts`; `Decoder::from_gguf` reads through it |
| 2 | #438 | `llama`, `granite`, `granitemoe` |
| 3 | #442 | `olmo`, `olmo2`, `exaone4` |
| 4 | #450 | the Qwen family |
| 5 | skipped | no triage row was one match arm away |
| 6a | #455 | `olmoe`, `dots1`, `phimoe`, `dbrx`, `grok` |
| 6b | #459 | `gpt-oss`, `llama4` |
| 7a | #462 | `stablelm`, `gptneox`, `phi2`, `falcon`, `plamo` |
| 7b | #465 | `command-r`, `cohere2`, `cohere2moe` |
| 8 | #468 | the ALiBi and learned-position graphs |
| 9a | #472 | `gemma2`, `gemma3`, `mellum`, `plamo3`, `maple`, `spark2_5`, `granite_swa` |
| 9b | #618 | `afmoe`, `exaone-moe`, `laguna`, `smallthinker`, `muse-glimmer` |
| 9c | #647 | `step35`, `mimo2`, `lfm3` |
| 9d | #648 | `hunyuan-dense`, `hunyuan-moe`, `maincoder`, `talkie` |
| 9e | #649 | `arctic`, `bailingmoe`, `bailingmoe2`, `deepseek`, `ernie4_5`, `ernie4_5-moe`, `seed_oss` |
| 9f | #666 | `apertus`, `arcee`, `codeshell`, `jais2`, `nemotron`, `orion`, `pangu-embedded`, `starcoder2` |
| 9g | #780 | `xverse`, `exaone`, `chatglm`, `openelm`, `deci`, `minicpm`, `smollm3` |
| 9h | #783 | `bitnet`, `gemma`, `glm4`, `glm4moe`, `hrm_text`, `internlm2`, `mistral3`, `nanbeige`, `phi3` |
| 9i | #787 | `mamba`, `mamba2`, `jamba`, `falcon-h1`, `granitehybrid`, `granite-hybrid` |
| 9j | #792 | `lfm2`, `lfm2moe`, `minimax-01`, `minimax-m2`, `nemotron_h`, `nemotron_h_moe`, `plamo2`, `qwen35`, `qwen35moe`, `qwen3next` |
| 10 | #794 | `AUDITED_GENERIC_GQA` is `crate::models::AUDITED`, derived at compile time from the definitions with evidence; `NO_TOPK_RENORMALIZE_ARCHITECTURES` and `OUTPUT_BIAS_CREATORS` deleted |
| 11 | #797 | `crate::arch`: the catalog, `ArchProfile` and its types, the resolvers and the triage, split across `arch.rs`, `arch/catalog.rs`, `arch/catalog_neox.rs`, `arch/catalog_dedicated.rs`, `arch/triage.rs` and `arch/tests.rs`; `capability` re-exports them |
| 12 | #798 | the evidence notes into each `models/<arch>.rs` header; each standing triage verdict one line naming what is missing and where, its full argument and the closed verdicts' history in `tests/unaudited_triage/arguments.rs` |
| 13 | #800 | `crate::layer_spec`: `LayerSpec` (dense FFN, window, chunked, RoPE) from `ModelConfig::layer_spec(l)`; the host bodies (`decoder::{rope, qk_norm, attn_block, batch, construct}`) read it, and `layer_window_for_query` / `batch_window` answer through it |
| 14 | #803 | the Metal eligibility (`layer_needs_metal_stack`, `metal_layer_rope`, `device_attention_shape_ok`), the fused decode, prefill and hybrid launches read `LayerSpec`; `every_config_field_has_a_metal_decision` destructures `ModelConfig` with no `..` |
| 15 | #806 | `ExecutionPlan`, `FusedOpCaps`, `MemoryPlan`, `PlanGeometry`, `Decoder::execution_plan` / `plan_cache` and `probe_metal_caps` deleted: built at every load and read by nothing, every field already on `ModelConfig` or `ArchProfile`; the 209 `model_config` snapshots lose their `dec.execution_plan` line |
| CUDA, Vulkan | #807 | the Vulkan stack (`vulkan_stack_layer`: window, chunked, RoPE) and the CUDA prefill stack (its RoPE and window) read `LayerSpec`; the scan in `layer_spec.rs` covers `vulkan_stack.rs`, `cuda_prefill.rs` and `fused_view.rs` and matches the accessors on any receiver. No second field guard: their model-wide fence is Metal's, which `every_config_field_has_a_metal_decision` already pins |
| Profile | this PR | `ModelDef::profile`: each definition states its `ArchProfile` with `const` constructors; `architecture_catalog` is a `static` built at compile time from the registry, `arch/triage.rs`'s triaged rows and `arch/catalog_rows.rs` (`arch/catalog_neox.rs` deleted), and the build fails when a profile is named for another name or a name has two rows. The registry's rows come first, so `docs/manifests/architecture_manifest.md` reorders; every row and every per-name answer is byte-identical |

**Done: steps 0 to 15, the CUDA and Vulkan stacks onto `LayerSpec`,
and `ModelDef.profile` with a `const` catalog.** `gemma3n`,
`gemma-embedding` and `dflash` stay in the legacy tables, and their rows
in `arch/catalog_rows.rs`, until audited (risk 3). Each step's divergences from the pin were filed and fixed
(#439, #470, #620, #650).

What the landed steps taught, and every later step follows:

- `ModelDef` is `{ names, source, profile, facts, evidence }`. `plan`
  was not added: `LayerSpec` (step 13) is a function of `ModelConfig`
  and nothing reads a per-definition plan. `profile` is the first
  name's catalog row; the catalog is built from it at compile time, so
  `ArchFacts::of` reads `profile` from `crate::arch` (the row under the
  name asked for, which differs from `ModelDef::profile` only in
  `gguf_name` for an alias) and `audited` from `evidence` (step 10).
  A new definition states its row with `ArchProfile::gqa_norm` /
  `gqa_neox` and the `with_*` setters, and its catalog row leaves
  `arch/catalog_rows.rs` in the same PR (the build refuses a name with
  two rows).
- A public name-keyed lookup whose row moves has other readers (tests,
  `capability.rs`, other resolvers), so it answers through
  `ArchFacts::of`, and `from_tables` reads a `_from_table` twin so the
  two cannot recurse. Each step does this for every table it empties,
  and deletes a table once its last row has moved.
- A family's rows are not all in the routed tables: a step splits the
  "still direct" resolvers its rows touch.
- A REQUIRED key no table states is an `HparamRules::required_keys`
  row; a throw that is not a missing key is a `load_checks` function.
- A row's citation string moves verbatim, even where the pin's lines
  have since moved (`bitnet`'s head cites `bitnet.cpp:15,164`, `:15,148`
  at `ee467158`): refusal text quotes it, and a move changes no
  behaviour. The file's header cites the pin's lines.
- A resolver that reads a hyperparameter beside the name and is not an
  `ArchFacts` field (`crate::layer_loops`, `crate::attn_temperature`,
  `crate::yarn_magnitude`, `crate::mrope`) stays keyed on the name; the
  definition's header points at it.
- `llama-embed` stays outside the registry: it keeps its catalog row on
  the config side and reaches `llama`'s definition through
  `canonical_architecture`, so `ModelDef.names` holds raw names only.

## Risks

1. Raw versus canonical names must be reproduced exactly by
   `ModelDef.names`.
2. Named refusals must still precede the unaudited refusal.
3. Refused rows with table entries written ahead stay in the legacy
   tables until audited.
4. Metal eligibility parity tests need hardware (step 14): run on the
   development M5 Max (`cargo test -p frink-metal --features metal --
   --ignored`, `cargo test -p frink-models --features metal`) and on
   CI's real-GPU Metal job. The CUDA side of the `LayerSpec` move is
   compile-checked by CI (`--features cuda`, the ROCm census) and still
   needs a GPU run (`cargo test -p frink-cuda --features cuda --
   --ignored` and the CUDA model tests); the Vulkan side runs in CI's
   lavapipe job.
5. The SWA window is shared with KV eviction (#61): steps 13 and 14 must
   not change which positions a windowed layer keeps.
6. The audited count is pinned in several docs; step 10 must keep it.

`capability.rs` fell from about 5000 lines to about 2300 at step 11
(the catalog, its types and the triage moved to `crate::arch`, split so
no file passes 700) and to about 1300 at step 12, when the evidence
notes moved into the model files. What is left is the name-keyed
feature lookups and the SWA rules.
