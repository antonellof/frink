# Parity audit, 2026-12-18: the pin moves to `752103e9`

What this is: the llama.cpp pin moved from `ee467158` (2026-12-02) to
`752103e9` (2026-12-18, master that day; #841). Every census that
frink's capability tables are derived from was re-run against the new
tree in the same PR. It follows
[`parity-audit-2026-12-02.md`](https://github.com/antonellof/frink/blob/e5b5b25e/docs/plans/parity-audit-2026-12-02.md).

Method: every count below came from a command, and the command is
printed beside it. The two trees were compared as plain directories
(`old/` at `ee467158`, `new/` at `752103e9`), so `diff` and `grep` are
enough to re-run any of it. Line numbers are at `752103e9` unless a
row says otherwise. `scripts/oracle.sh` ran at the new pin on an arm64
Mac (section 4). The goldens it is CI's job to rewrite are CI's
answer, not this host's.

## 0. The one-line answer

506 commits, 5 new architecture names, and 5 new graph files, one of
them a rename. Each new name is handled with the line that decides it:

- `aion` is served.
- `kolibri1` is `bienenelfe1` now, and both spellings load.
- `nemochonk` was refused in this audit. It has run on its own engine
  since #885 ([`nemochonk.md`](nemochonk.md)); the counts below are the
  audit's.
- `clef2` and `cohere_asr_v2` are deferred.

Five served paths changed upstream, and each is matched here: EXAONE-4's
window, Spark-2.5's GELU, the Command-R and Cohere2 head, a fused
`qwen35moe`, and two pre-tokenizers. One served change was guarded here
and served after it: `llama4`'s `rope_pattern` (#842). DFlash
drafts gained shapes that frink refused then and loads now (#843).

## 1. What the pin brought

### 1.1 Counts

```
$ git rev-list --count ee467158..752103e9                           # 506
$ ls old/src/models/*.cpp | wc -l                                   # 192
$ ls new/src/models/*.cpp | wc -l                                   # 196
$ diff <(ls old/src/models) <(ls new/src/models)
    # added aion, bienenelfe1, clef2, cohere-asr-v2, nemochonk; removed kolibri1
$ grep -oE '\{ *LLM_ARCH_[A-Z0-9_]+, *"[^"]+" *\}' {old,new}/src/llama-arch.cpp \
    | sed -E 's/.*"([^"]+)".*/\1/' | sort      # 186 names -> 191
```

`crates/frink-models/tests/llama_cpp_arch_names.txt` carries the 191
names. `tests/arch_coverage.rs` holds that each has a catalog row the
resolver reaches. `kolibri1` stays in the 191: `llama-arch.cpp:194-195`
maps it to `LLM_ARCH_BIENENELFE1`, and `llama-model.cpp:418-419`
builds the same model for both.

### 1.2 The five, by what decides them

| arch | catalog answer | what decides it |
|---|---|---|
| `aion` | served (`crate::models::aion`) | `llama_model_aion : llama_model_qwen3` (`models.h:627-631`). The window (`aion.cpp:5`), one flag per layer (`:7-12`) and the sliding layers' RoPE base (`:15`) are all REQUIRED. The sliding layers rotate with YaRN off (`:20-31`), so a file declaring a scaling is refused by name. Its chat markers are `RSTRIP` (`llama-vocab.cpp:3562-3567`) |
| `bienenelfe1` | served, `kolibri1` kept as an alias | `kolibri1.cpp` renamed, line for line (`bienenelfe1.cpp`); `conversion/bienenelfe1.py` writes the new name |
| `nemochonk` | dedicated, refused then, served since (#885) | three hyper-connection residual streams (`nemochonk.cpp:17,87-114`), Householder gated delta-product recurrent layers (`:25,121,236`), MQA under a sparse indexer mask (`:292`), a latent MoE with a `relu_clamp` and a router bias on the logits (`:26-33,299-300`), an MTP head |
| `clef2` | deferred (scoring) | `clef`'s decision head over `qwen4exp`'s trunk (`clef2.cpp:3-18,90`, `models.h:3334`) |
| `cohere_asr_v2` | deferred (audio) | a speech recogniser whose encoder input mtmd builds (`cohere-asr-v2.cpp:3-4,59-66`) |

`aion`'s evidence is `tests/aion_graphs.rs`:

- a fixture with sliding and full layers at their own RoPE bases, a
  window of 3 under a six-token prompt, per-head QK norms and no
  `output.weight`, which matches libllama at max |delta| 2.3e-6 on
  every path
- a 32-step greedy decode, `fixtures/decode_steps/aion.txt`
- a test showing that the sliding base, the window and the per-layer
  pattern each move the logits by more than 1e-2
- a short-pattern fixture that both refuse (`aion.cpp:9-11`)

`bienenelfe1`'s fixtures are the `kolibri1` ones under the new name.
`kolibri1_tiny`, written under the old name, matches as well
(`the_old_kolibri1_name_is_the_same_model`).

The triage is unchanged: no new name is unaudited. `docs/MODELS.md`
carries the LM head rows for the five (`required_tensors_tests.rs`),
and `tests/rope_layout.rs` gained `aion`.

### 1.3 Pre-tokenizers

```
$ diff <(grep -oE 'tokenizer_pre == "[^"]+"' old/src/llama-vocab.cpp | sort -u) \
       <(grep -oE 'tokenizer_pre == "[^"]+"' new/src/llama-vocab.cpp | sort -u)
> bilge  > qwen4
```

- **`qwen4`** joined the QWEN35 arm, with `ignore_merges`
  (`llama-vocab.cpp:2491-2499`). It is served on frink's QWEN35 arm.
- **`bilge`** has its own regex list (`BILGE`) and no `ignore_merges`.
  It is served on a new arm (`tokenizer::pre_patterns::BILGE`).

`get_pre()` now holds the pre-tokenizer mapping
(`llama-vocab.cpp:2490-2825`), and `tools/oracle/regex_split.py` reads
it there.

`unicode.cpp` gained non-backtracking handlers for `flint`'s regex
(upstream `ec358c29`). The split census shows no difference on it
(section 4).

No `tokenizer.ggml.model` was added.

## 2. Served architectures whose upstream behaviour changed

```
$ for f in new/src/models/*.cpp; do b=$(basename $f); [ -f old/src/models/$b ] \
    && ! cmp -s old/src/models/$b $f && echo $b; done | wc -l              # 29
```

Most of the 29 move the last-layer `inp_out_ids` crop before the
output projection or the attention gate. That is a speed change with
the same rows out (`afmoe`, `k2-horizon`, `laguna`, `muse-glimmer`,
`muse-spark`, `spark2-5`, `qwen35`, `qwen35moe`). `clef` and
`vllm-decision2` size the decision head by spans, `inkling2` orders
its graph for fusion, and `lfm2` builds its head under embeddings
too. The rest are graphs frink refuses (`deepseek41`, `qwen4exp`,
`grovemoe`, `ricursive`, `minimax-m3`, `hy-v4*`, `dspark`). The
changes that reach a served path:

| change | reaches | frink |
|---|---|---|
| `exaone4.cpp:4-18` (upstream `f6caa9ec`): the window is the file's at every layer count. The 64-layer gate and its seeded 4096 are gone, and a positive window loads the period-4 pattern. `:79-87` give the sliding layers the model's base and scale | `exaone4` | fixed: `crate::models::exaone4` honours the file's window. A window with no sliding layer is refused (`load_checks`). The sliding layers rotate at the model's base and scale, as `flint`'s do (`rope_base_key_unread`). `exaone4_32b_nowindow_tiny` matches the new answer, and the golden moved by 0.344 |
| `spark2-5.cpp:122` (upstream `c67eecf6`): `LLM_FFN_GELU_ERF` for `LLM_FFN_GELU` | `spark2_5` | fixed: `GluAct::GegluErf` over `frink_core::erf`, which ports musl's `erff`. The device kernels have no erf form and refuse it by name. `SPARK25_GOLDEN` moved by 3.3e-3 and `SPARK25_MODEL_ROPE_GOLDEN` by 9.2e-3 |
| `cohere2.cpp:29-34`, `command-r.cpp:20-24` (upstream `5bc3f57a`): `output.weight` is `TENSOR_NOT_REQUIRED`, with the embedding as fallback | `cohere2`, `command-r` | fixed: `OutputHead::TiedFallback`. `command_r_decoy_output_tiny` went from both-fail to match, and has a libllama golden (`COMMAND_R_DECOY_OUTPUT_GOLDEN`) |
| `qwen35moe.cpp` (upstream `1c22f13f`): the fused `attn_qkv_gate` / `ssm_beta_alpha` are read, as `qwen35`'s are | `qwen35moe` | fixed: `gdn_fused::FUSED_ARCHITECTURES` holds both. `qwen35moe_fused_tiny` went from both-fail to match |
| `llama4.cpp:8-11,26-30,126-134,153` (upstream `e3473aa5`): `attention.rope_pattern` is read with `get_key_or_arr`, the zero window rotates every layer, and the temperature is built only with a NoPE layer | `llama4` | **#842**, served: the key is read with `get_key_or_arr`'s rules (`rope_layers::RopePatternRead::KeyOrArray`), the temperature follows the layers that do not rotate, and a zero window is full attention with neither window nor temperature |
| `qwen35.cpp:40-48`, `qwen35moe.cpp:43-51` (upstream `04b24aa5`): a `d2t` draft-vocabulary trim | `qwen35*`, MTP contexts only (`ml.load_mtp`) | none: frink loads no MTP head |
| `exaone.cpp:4-6`, `qwen.cpp:4-6`: `attention.layer_norm_epsilon` as the fallback for the RMS epsilon | `exaone`, `qwen` | none: the generic loader already falls back to it (`loader/model_config.rs`) |
| `qwen3.cpp:81-124`: the ISWA input when any layer slides | `aion` only, since `qwen3` never sets a window | served as `aion` |
| `dflash.cpp`: erf GELU for `gelu` (upstream `c67eecf6`), optional `fc_norm`, attention biases, an attention gate, and optional QK norms | DFlash drafts | **#843**, served. Two keys had been ignored rather than refused, so a draft with either ran a different graph from `dflash.cpp` (worse drafts, the same output tokens): `attention.rope_pattern` (`:97`) and `selector_softcap_after_correction` (`:52`). Both are served too |

### 2.1 The generic builders

```
$ diff old/src/llama-graph.cpp new/src/llama-graph.cpp | grep -c '^[<>]'    # 117
```

| builder change | reaches | frink |
|---|---|---|
| `build_relu_clamp` (`hparams.relu_clamp`, default 0 is plain ReLU) | `nemochonk` only | none |
| `router_bias_on_logits`: the selection adds the bias to the logits | `nemochonk` only | none |
| the GroveMoE group rescale is gated on `arch == LLM_ARCH_GROVEMOE` | `grovemoe` (unaudited) | none |
| the MoE cache, `set_prec_mm_id`, and `fused_kv_rows` only with a unified KV | performance and precision plumbing | none |
| span sizing for the decision heads (`llm_graph_n_spans`) | `clef`, `clef2`, `vllm-decision2` | none: frink runs no decision head |

`tensor_allows_quantization` (`llama-quant.cpp:288-458`) is unchanged
(`docs/CLI.md`).

### 2.2 Chat templates and the server request

```
$ diff <(ls old/models/templates) <(ls new/models/templates)
> mistralai-NemoChonk.jinja  > Qwen4-35B-A3B.jinja
```

The render census (section 4) covers both new templates.
`--chat-input-special` is new on the server, and its default (`true`,
`common.h:713`) is the old behaviour. Every new flag is in the flag
census:

```
$ python3 scripts/llama_cpp_flags.py new --commit 752103e9522e2b61f4b71d76f96d0487a1cadb87 \
    > crates/frink-cli/tests/llama_cpp_flags.txt
    # cli 209 -> 210, server 268 -> 274, bench 46 -> 46
```

The new flags are `--moe-cache-fit` (cli and server), and
`-cdisk/--cache-disk`, `--cache-disk-max-size`,
`--cache-disk-min-tokens`, `--service-sock` and
`--chat-input-special` (server). frink accepts none of them, so they
are pinned in `llama_flags::PINNED_NOT_ACCEPTED`: cli 129, server 194,
bench 20, and 119 server environment variables.

### 2.3 Every divergence, and what happened to it

| divergence | served? | action |
|---|---|---|
| `exaone4` window from the file at every size | yes | fixed |
| `exaone4` sliding-layer RoPE base (since `ee467158`, `:79-87`) | yes | fixed: `rope.freq_base_swa` was read, and is dead upstream |
| `spark2_5` erf GELU | yes | fixed |
| `cohere2` / `command-r` optional `output.weight` | yes (over-refusal) | fixed |
| fused `qwen35moe` | yes (over-refusal) | fixed |
| `llama4` `attention.rope_pattern`, zero window | yes | fixed (#842) |
| DFlash draft shapes | drafts (over-refusal) | fixed (#843) |
| `bilge`, `qwen4` pre-tokenizers | new | served |
| `aion` `RSTRIP` markers | new | served (`tokenizer::special`) |
| five new architecture names | new | catalog rows (section 1.2) |

## 3. Every census, re-run

`python3 census.py old` and `python3 census.py new` run one regex per
row over `{old,new}/src/models/*.cpp`, the patterns from the last
audit's table. The existing graphs are the 192 present at `ee467158`,
with `kolibri1` read as `bienenelfe1`. A hit gained in an existing
graph is the silent-wrong class.

| census (table it feeds) | old -> new | existing graphs gained / lost | new graphs |
|---|---|---|---|
| NextN readers (`mtp_blocks::NEXTN_READERS`) | 21 -> 22 | none | `nemochonk` |
| `EXPERT_WEIGHTS_SCALE_READERS` | 37 -> 38 | none | `nemochonk` |
| `EXPERT_WEIGHTS_NORM_READERS` | 36 -> 37 | none | `nemochonk` |
| gating key readers | 38 -> 39 | none | `nemochonk` |
| `rope_layers` `ATTENTION_ROPE_PATTERN` readers | 6 -> 7 | gained: `llama4` (#842) | none |
| `rope_layers` gate | 27 -> 27 | none | none |
| `swa_layers` pattern key | 19 -> 20 | none | `aion` |
| `YARN_BETA_FAST` per graph | 1 -> 1 | none | none |
| `yarn_magnitude` | 7 -> 7 | none | none |
| `attn_temperature` | 6 -> 6 | none | none |
| `attn_gate` | 28 -> 30 | gained: `dflash` (#843) | `nemochonk` |
| sinks | 10 -> 10 | none | none |
| `norm::POST_NORM_EPS_LITERAL` | 2 -> 2 | none | none |
| weightless norms | 5 -> 5 | none | none |
| sandwich norms (`ATTN_POST_NORM` / `FFN_POST_NORM`) | 31 -> 31 / 25 -> 25 | none | none |
| `act_layers` clamp arrays | 9 -> 9 | none | none |
| `alibi`, `position_embd` | 8 -> 8 / 5 -> 5 | none | none |
| `mamba1` / `mamba2` | 3 -> 3 / 6 -> 6 | none | none |
| `shortconv`, `gdn` | 5 -> 5 / 7 -> 8 | none | `clef2` |
| `mrope::MROPE_READERS` | 15 -> 15 | none | none |
| `mla` | 17 -> 17 | none | none |
| latent MoE | 5 -> 6 | none | `nemochonk` |
| `proj_bias` (`ATTN_OUT` / `FFN_UP` bias) | 39 -> 40 / 33 -> 33 | gained: `dflash` (#843) | none |
| LayerNorm users, ReLU | 38 -> 39 / 4 -> 4 | none | `nemochonk` |
| exact GELU (`GELU_ERF`, `geglu_erf`) | 3 -> 5 | gained: `spark2-5` (fixed), `dflash` (#843) | none |
| rope factor tensors created | 30 -> 30 | none | none |
| head narrower than the vocabulary (`n_vocab_out`) | 3 -> 5 | gained: `qwen35`, `qwen35moe` (the MTP `d2t` trim, section 2) | none |
| chunked SWA | 1 -> 1 | none | none |
| `output.weight` `TENSOR_NOT_REQUIRED` | 97 -> 99 | gained: `cohere2`, `command-r` (fixed) | none |

Module docs that state a count "at `ee467158`" are measurements at
that pin and stay dated as such.

## 4. The oracle at the new pin

The run was `scripts/oracle.sh --golden-tol 1e-3 --report-only` on an
arm64 Mac, against libllama built portable at `752103e9`. Before the
fixes above, the same run found four goldens past 1e-3 (one of them a
comparison artefact) and three fixtures not at their expected outcome.
After the fixes, nothing differs:

- **Goldens.** 235 rows: 232 match at 1e-3, and 3 are independent
  NumPy references, which are skipped. The first run, before any code
  change, reported these moves:
  - `SPARK25_GOLDEN` by 3.3e-3 and `SPARK25_MODEL_ROPE_GOLDEN` by
    9.2e-3, from the erf GELU
  - `EXAONE4_32B_NOWINDOW_GOLDEN` by 0.344, because the window is now
    the file's
  - `NEO_BERT_GOLDEN` by 5.4e-5, which is inside its line and was left
    alone

  An `APERTUS_VOCAB_OUT_GOLDEN` row read 3e30. That was
  `tools/oracle/goldens.py` subtracting `-FLT_MAX` from itself in
  `f64`, and `goldens.diff` now compares the two values as `f32`.

  This host's libllama wrote six values: the three moved goldens, and
  the new `AION_GOLDEN`, `fixtures/decode_steps/aion.txt` and
  `COMMAND_R_DECOY_OUTPUT_GOLDEN`. The committed values are CI's
  answer (ADR 0011): the oracle job rewrites any value its portable
  AVX2 libllama disagrees with at 3e-6. The bienenelfe1 goldens keep
  CI's `kolibri1` values, because libllama's logits for
  `bienenelfe1_tiny` and `kolibri1_tiny` are byte-identical on this
  host.
- **`frink parity`** on every fixture (first-token logits and a 32-step
  greedy decode), 332 rows: 228 match, 13 refused by frink as
  expected, 82 fail on both sides as expected, 8 fail on the reference
  as expected, and 1 is skipped. That is 331 at their expected
  outcome. Before the fixes, three were not:
  - `command_r_decoy_output_tiny` and `qwen35moe_fused_tiny`. libllama
    now loads both, and each went from both-fail to match.
  - `exaone4_32b_nowindow_tiny`, whose golden moved.

  The new rows are `aion_tiny` (match), `aion_short_pattern_tiny`
  (both-fail) and `kolibri1_tiny` (match). `bienenelfe1_*` are the
  three old `kolibri1_*` rows. `llama4_noswa_tiny` was still both-fail:
  libllama at the pin runs the zero-window branch, but aborted on that
  fixture's heads of 6 at `ggml.c:5570` (the 16-byte Q row assert in
  `sched_reserve`). #842 gave it heads of 8 and it matches, as do the
  two fixtures added with it.
- **Pre-tokenizer splits.** `tools/oracle/regex_split.py` ran 3074
  cases per arm. 93 served pre-tokenizers have 0 differing chunks,
  including `bilge`, `qwen4` and `flint` under upstream's new handlers.
  12 are refused by name on both sides: `domyn-small`, `gemma4`,
  `granite-embed-multi-311m`, `k2-horizon`, `mmbert`,
  `nemotron-3.5-embed`, `raon`, `sarvam-moe`, `soprano`,
  `tekken-num3` (served since, #885), `whitespace` and `zonos3`.
- **Chat renders.** 87 templates x 13 requests were rendered by
  libllama, and 71 of those were refused by libllama itself. Of the
  1131 prompts, 21 differ, and every one is tagged:
  `deviation:string-plus-undefined` 14, `deviation:tool-preamble` 7.
  The checked-in set (`crates/frink-server/tests/llama_renders`,
  13 x 13) is unchanged.
- **Template census.** Every bundled template renders every shape,
  and the speech templates refuse as libllama does.

## 5. Ranked, against the north star

1. **#842** (`llama4` `rope_pattern` and the zero window): done.
2. **#843** (DFlash draft shapes): done.
