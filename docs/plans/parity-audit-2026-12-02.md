# Parity audit, 2026-12-02: the pin moves to `ee467158`

What this is: the llama.cpp pin moved from `604cc430` (2026-10-28) to
`ee467158` (2026-12-02, master that day), and every census frink's
capability tables are derived from was re-run against the new tree in
the same PR, before any new model row. It follows
[`parity-audit-2026-10-28.md`](https://github.com/antonellof/frink/blob/a1579e53/docs/plans/parity-audit-2026-10-28.md),
and moves the pin for #693 (Inkling 2), whose graphs need a reference
that has them.

Method: every count below came from a command, and the command is
printed beside it. The two trees were compared as plain directories
(`old/` at `604cc430`, `new/` at `ee467158`), so `diff` and `grep` are
enough to re-run any of it. Line numbers are at `ee467158` unless a
row says otherwise. `scripts/oracle.sh` ran at the new pin on an arm64
Mac (section 4); the goldens it is CI's job to rewrite are CI's answer,
not this host's.

## 0. The one-line answer

985 commits, 20 new architecture names and 23 new graph files, nothing
removed. Every new name has a catalog row that refuses or defers it
with the line that decides it: Inkling 2 (`inkling2`, `inkling2_loop`)
is refused by name until its own PR. Most of the diff in the 169
existing graphs is one mechanical refactor (`build_rope`, weight scales
moved into `build_lora_mm`) that changes no served graph. What does
change a served path is in the generic loader and the tokenizer, and
each is fixed here or has an issue (section 2.5).

## 1. What the pin brought

### 1.1 Counts

```
$ git rev-list --count 604cc430..ee467158                           # 985
$ ls old/src/models/*.cpp | wc -l                                   # 169
$ ls new/src/models/*.cpp | wc -l                                   # 192
$ diff <(ls old/src/models) <(ls new/src/models)                   # 23 added, 0 removed
$ grep -oE '\{ *LLM_ARCH_[A-Z0-9_]+, *"[^"]+" *\}' {old,new}/src/llama-arch.cpp \
    | sed -E 's/.*"([^"]+)".*/\1/' | sort      # 166 names -> 186
```

`crates/frink-models/tests/llama_cpp_arch_names.txt` carries the 186,
and `tests/arch_coverage.rs` holds that each has a catalog row the
resolver reaches; its `#[ignore]`d re-derivation was run against the
new checkout and agrees. Three of the 23 files add no name:
`dflash2.cpp`, `dspark.cpp` and `lilicorr.cpp` are variants of the
`dflash` draft head split out of `dflash.cpp`, chosen by the tensors a
draft carries (`dflash.cpp:39-53`).

### 1.2 The twenty, by what decides them

| arch | catalog answer | what decides it |
|---|---|---|
| `inkling2` | dedicated engine, served (#693) | relative attention with no RoPE (`inkling2.cpp:11-15,357-386`), a short convolution on K, V and both sublayer outputs (`:210-260`), attention over depth for the residual (`:176-206,398-403`), per-layer head counts, `situ` experts |
| `inkling2_loop` | dedicated engine, served (#693) | `inkling2` with layers `loop.start..loop.end` repeated `loop.count` times over shared weights under a low-rank controller (`inkling2-loop.cpp:10-40,76-123`) |
| `minicpm5_moe` | ONE MATCH ARM | a per-element attention output gate from its own `attn_gate` tensor (`minicpm5-moe.cpp:50,119,133-140`), sigmoid routing with a REQUIRED `exp_probs_b` (`:58`); the rest is served table rows |
| `ergo` | NEW CODE | per-channel residual scales (`ergo.cpp:133,180`), ungated ReLU-squared experts, a per-expert post norm into `build_moe_ffn` (`:68,161`) |
| `limite` | NEW CODE | MUDD cross-layer connections (`limite.cpp:18-29,117-154`), a gated value embedding, exclusive self-attention (`:190-204`), a sigmoid logit cap (`:255-261`) |
| `domynedge` | NEW CODE | per-layer head counts and widths (`domyn-edge.cpp:42,87-89`), a separate sliding-layer rotary width (`:7-11`) |
| `ricursive` | NEW CODE | a value residual from the token embeddings (`ricursive.cpp:87,121,148-155`) |
| `clover_moe` | NEW CODE | `qwen35moe`'s hybrid with a per-layer expert width (`clover-moe.cpp:9,70`) |
| `hy_v4_flash` | dedicated | `hy_v4`'s hyper-connections plus gated MLA, a pooled lightning indexer, a latent MoE and Engram memory |
| `kimi-k31` | dedicated | Kimi-K3 plus a gated DSA (`kimi-k31.cpp:7-13,563-605`) |
| `mistral-large4` | dedicated | MLA with a DSA indexer, per-head SSMax, learned shared RoPE frequencies, cross-layer KV sharing |
| `metis16` | dedicated | a recurrent-depth Mamba2/attention hybrid with hyper-connections and a depth-memory bank |
| `raon1` | dedicated | `kimi-k3`'s family: a gated delta net, nope MLA, Helmert-comb hyper-connections, `situ` |
| `xing4_0` | dedicated | DeepSeek-V3 under four Sinkhorn hyper-connection streams (`xing4-0.cpp:440-577`) |
| `zaya1` | dedicated | a convolutional attention block with a delayed-value KV head and a recurrent router (`zaya1.cpp:130-283`) |
| `clef-omni` | deferred (scoring) | `clef`'s decision head on Qwen3-VL-MoE (`clef-omni.cpp:4-9,93`) |
| `kokoro`, `tiny-voca`, `zonos3` | deferred (audio) | text-to-speech encoders and backbones whose voice pipeline is in the mmproj |
| `moshi` | deferred (audio) | a speech-to-speech backbone whose input rows mtmd builds (`moshi.cpp:3-4`) |

The triage distribution went (0, 0, 8, 1) to (0, 1, 13, 1)
(fixture-away, one match arm, new code, unknown) and the triaged count
9 to 15. `docs/MODELS.md` carries the table and the new LM head rows;
`tests/documented_counts.rs` and `required_tensors_tests.rs` pin them.
`tests/rope_layout.rs` gained the twelve NORM / NEOX names and the six
NONE ones.

### 1.3 Pre-tokenizers

```
$ diff <(grep -oE 'tokenizer_pre == "[^"]+"' old/src/llama-vocab.cpp | sort -u) \
       <(grep -oE 'tokenizer_pre == "[^"]+"' new/src/llama-vocab.cpp | sort -u)
> domyn-edge  > inkling2  > raon  > tekken-num3  > zonos3
```

`domyn-edge` joined the QWEN2 arm (`llama-vocab.cpp:2571-2577`) and is
served on frink's QWEN2 arm. `inkling2` is the GPT4O regex with no BOS
and `ignore_merges` (`:2679-2684`); it is served on frink's GPT4O arm
since #693 step 2, 0 differences in the split census. `raon`
needs a hand-written splitter (`unicode.cpp:1206-1300`), `tekken-num3`
a new digit-grouping list (`:443-449`), `zonos3` a SuperBPE-style list
for a deferred speech model (`:597-602`). Those three are in
`pretokenize::UNSERVED_PRE`. No `tokenizer.ggml.model` was added.

## 2. Served architectures whose upstream behaviour changed

### 2.1 The refactor, and why it changes nothing served

```
$ grep -lE 'build_rope(_indexer)?\(' {old,new}/src/models/*.cpp | wc -l      # 1 -> 139
$ grep -lE 'ggml_rope_(ext|multi)\(' {old,new}/src/models/*.cpp | wc -l      # 127 -> 6
$ grep -lE '::get_rope_params(_indexer)?\(' new/src/models/*.cpp | wc -l    # 25
```

Graphs now call `build_rope(cur, pos, il)` (`llama-graph.cpp:1878`),
which takes `get_rope_params(cparams, il)` (`llama-model.cpp:2938-2954`):
no rotation where `!has_rope(il)`, a per-layer base and scale, and the
factor tensor whenever the loader created one. Each existing graph that
passed `nullptr` factors while its loader creates the tensor
(`falcon-h1`, `llada`, `pangu-embed`, `cogvlm`, `step35`'s sliding
layers) got a `get_rope_params` override that sets them back to null;
each graph that rotated the sliding layers with the global base
(`cohere2`, `cohere2moe`, `exaone4`, `exaone-moe`, `flint`,
`granite-swa`, `lfm2`, `olmo2`) overrides the base back; each per-layer
rotation gate moved into `rope_pattern` with the same rule. The set of
loaders that create `rope_freqs` / `rope_long` / `rope_short` is the
same 29 existing files. So `rope_factors`, `rope_layers` and
`swa_layers` still match. The per-tensor `*_s` arguments moved into
`get_weight_scale` inside `build_lora_mm`; frink refuses per-tensor
scales by name except `talkie`'s (`crate::weight_scales`).

### 2.2 The generic builders

| builder change | reaches | frink |
|---|---|---|
| the four YaRN keys read for every architecture (`llama-model.cpp:1737-1740`), the per-graph reads gone | every YaRN file | fixed (#699): `loader::rope_scaling` reads the four keys for every architecture; `YARN_BETA_READERS` is gone |
| `get_yarn_attn_factor` is a virtual (`llama-model.cpp:2968`); `olmo2.cpp:3-17` overrides it for legacy OLMo 3 files | `olmo2` | fixed (#700): `yarn_magnitude::LEGACY_FINAL_MAGNITUDE` |
| new generic key `{arch}.vocab_size_out` (`llama-model.cpp:1609`) | `apertus` (`apertus.cpp:22-31,168-173`) | fixed (#701): `required_tensors::vocab_pad` reads it for `apertus` alone and `decoder::lm_head::Logits` pads with `-FLT_MAX`; wider than the vocabulary is refused by name (`apertus_vocab_out_tiny`, `apertus_vocab_out_wide_tiny`) |
| optional `output.bias` on `gpt2` (`gpt2.cpp:25,144-145`) | `gpt2` | fixed (#702): `models/gpt2.rs` declares it optional (`gpt2_outbias_tiny`) |
| optional fused `attn_qkv_gate` / `ssm_beta_alpha`, written by default by `conversion/qwen.py:761-764` | `qwen35` (`qwen35moe.cpp` creates only the pairs) | **Fixed (#705)**: `gdn_fused` cuts them by row into the pairs at load; a fused `qwen35moe` is refused by name, as libllama refuses it |
| weight scales generic (`llama-model.cpp:2521-2563`), applied before the bias in `build_ffn` | any file carrying scales | none: refused by name |
| non-flash attention `kq` and three `ffn_down` accumulators moved to a BF16 precision policy | precision only | none; the five encoder goldens moved by 1.0e-3 to 1.5e-3 (section 4), inside their 5e-3 line |
| `build_moe_ffn`: an `expert_weights_norm_eps` branch and `ergo`'s per-expert norm | new graphs only | none |
| the unfused gated-delta-net and lightning-indexer paths removed; the fused op tiles K heads as `ggml_repeat_4d` did | `qwen35*`, `qwen3next`, `glm-dsa` | none |
| sampler chain order and defaults | none | unchanged |

### 2.3 The tokenizer

- **Letter classes** (`unicode.cpp:1648-1677`): `\p{Lu}`, `\p{Ll}` and
  the other letters are three markers now, not one. It reaches the
  arms that spell `\p{Lu}` / `\p{Ll}` (FLINT, YOUTU, TINY_AYA), so on
  `cohere2moe`, which is served, `HelloWorld` splits in two upstream.
  **Fixed (#703)**: frink's regex split takes the case bits from
  upstream's table (`tokenizer/unicode_case_data.rs`), the three arms'
  split goldens were re-dumped from libllama at this pin with a
  case-boundary text, and `tools/oracle/regex_split.py` reads the pin's
  `\u` escapes and finds no differing pre-tokenizer.
- **Metaspace prepend scheme** (`llama-vocab.cpp:3837-3859,710`): SPM
  prefixes the first raw fragment only; BPE with `always` runs instead
  of throwing. **Fixed (#704)**: frink reads the key, honours `first` on
  SPM and BPE as upstream does, and refuses a BPE `always` (and any
  value upstream does not know) by name.

### 2.4 Chat templates and the server request

`tools/oracle/chat_render.cpp` follows `oaicompat_chat_params_parse` at
the new pin: `tool_choice` may be an object and is parsed against the
tools, and `reasoning_effort` keeps `"none"` for a template that lists
it and refuses a level the template rejects (`server-common.cpp`). 11
templates are new and one (`google-gemma-4-31B-it-interleaved`) is
gone.

- **Inkling** templates serialise tools with `tojson(sort_keys=true)`,
  which llama.cpp implements now (`common/jinja/value.cpp:1853-1856`)
  and frink refused. **Fixed** (`chat_template::py_compat::tojson`); both
  Inkling templates render byte for byte as libllama's, and are in the
  checked-in render set (`crates/frink-server/tests/llama_renders`)
  beside the `#715` effort row they share with six others.
- **Apertus 1.5** has a dedicated upstream handler
  (`common/chat.cpp:1380-1384`, `common/parsers/apertus.cpp`) that
  turns thinking on by default and writes back kept reasoning.
  **Fixed (#698)**: `chat_template::reshape::Family::Apertus15` mirrors
  its message rewrite and `supports_thinking` answers `true` for it; the
  template and its renders are in the checked-in set, every one byte
  for byte as libllama's.
- **Qwen3-ASR** ignores `tools`, and frink adds its tool preamble:
  `deviation:tool-preamble`, now named in `docs/API.md`.
- **Four text-to-speech templates** (Kokoro, tiny-voca, ZONOS3,
  MiniMax Music 3) call normalisers llama.cpp defines for them alone or
  raise on anything but their lyric format; libllama refuses every chat
  shape on them too. They are expected refusals in
  `tests/upstream_template_census.rs`.
- The server request changes that are not prompt bytes
  (`response_format` with tools is an error, a bare `schema` under
  `response_format`, the `--json-schema` fallback) are for the server
  work in flight (#684-#689) to take up.

### 2.5 Every divergence, and what happened to it

| divergence | served? | action |
|---|---|---|
| YaRN keys for every architecture | yes | fixed (#699) |
| `olmo2` legacy YaRN magnitude | yes | fixed (#700) |
| `apertus` `vocab_size_out` | yes | fixed (#701) |
| `gpt2` `output.bias` | yes (over-refusal) | fixed (#702) |
| letter classes in the regex split | `cohere2moe` | fixed (#703) |
| metaspace prepend scheme | SPM `llama` files carrying `first` | fixed (#704); BPE `always` refused by name |
| `qwen35` fused tensors | yes (over-refusal) | fixed (#705) |
| Apertus 1.5 thinking default and kept reasoning | prompt bytes | fixed (#698) |
| `none` is a probed effort level (`common/jinja/caps.cpp:596,634-637`) | `/v1/models` effort gears | #715 |
| `tojson(sort_keys=true)` | Inkling templates | fixed |
| `domyn-edge` pre-tokenizer | new | served on QWEN2's arm |
| `inkling2` pre-tokenizer | new | served on GPT4O's arm (#693 step 2) |
| `raon`, `tekken-num3`, `zonos3` pre-tokenizers | new | refused by name |
| twenty new architecture names | new | catalog rows (section 1.2) |

## 3. Every census, re-run

`python3 census.py` (one `grep -l` per pattern over
`{old,new}/src/models/*.cpp`). "Existing graphs" are the 169 present at
`604cc430`; a hit gained there is the silent-wrong class.

| census (table it feeds) | pattern | old -> new | existing graphs gained / lost |
|---|---|---|---|
| NextN readers (`mtp_blocks::NEXTN_READERS`) | `n_layer_nextn\|NEXTN_PREDICT_LAYERS` | 19 -> 21 | none |
| `EXPERT_WEIGHTS_SCALE_READERS` | `LLM_KV_EXPERT_WEIGHTS_SCALE` | 29 -> 37 | lost: `dflash` (split into the variant files) |
| `EXPERT_WEIGHTS_NORM_READERS` | `LLM_KV_EXPERT_WEIGHTS_NORM` | 29 -> 36 | lost: `dflash` |
| gating key readers | `LLM_KV_EXPERT_GATING_FUNC` | 31 -> 38 | lost: `dflash` |
| `build_moe_ffn(` gating by call site | SIGMOID / SOFTMAX / hparam | 80 -> 94 sites; 4/33/43 -> 5/37/52 | none |
| `rope_layers::ROPE_PATTERN_READERS` | `LLM_KV_ATTENTION_ROPE_PATTERN` | 2 -> 6 | gained: `dflash` (enum-only) |
| `rope_layers` gate | `if (is_swa(il))\|use_rope\|has_rope(il)\|rope_pattern` | 14 -> 27 | `baichuan`, `cohere2`, `cohere2moe`, `exaone-moe`, `kolibri1`, `maple`: the same rule, respelled (2.1) |
| `swa_layers` | `LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN` | 15 -> 19 | none |
| `YARN_BETA_READERS` (removed, #699) | `YARN_BETA_FAST` per graph | 4 -> 1 | lost: `laguna`, `mistral3`, `k2-horizon`: read generically now, and frink reads them generically too |
| `yarn_magnitude` | `rope_yarn_log_mul\|YARN_LOG_MUL` | 4 -> 7 | none |
| `attn_temperature` | `attn_temp\|temperature_scale\|build_inp_attn_scale` | 5 -> 6 | none |
| `attn_gate` | `LLM_TENSOR_ATTN_GATE` | 19 -> 28 | none |
| sinks | `ATTN_SINKS` | 8 -> 10 | none |
| `norm::POST_NORM_EPS_LITERAL` | `post_norm_eps\|POST_NORM_EPS` | 2 -> 2 | none |
| weightless norms | `build_norm(x, nullptr, nullptr` | 5 -> 7 | none |
| sandwich norms | `ATTN_POST_NORM` / `FFN_POST_NORM` | 26 -> 31 / 21 -> 25 | none |
| `act_layers` clamp arrays | `LLM_KV_SWIGLU_CLAMP` | 7 -> 9 | lost: `dflash` |
| `alibi`, `position_embd` | `f_max_alibi_bias` / `POS_EMBD` | 8 -> 8 / 4 -> 5 | none |
| `mamba1` / `mamba2` | `build_mamba_layer(` / `build_mamba2_layer(` | 3 -> 3 / 5 -> 6 | none |
| `shortconv`, `gdn` | `shortconv` / `build_layer_attn_linear` | 4 -> 5 / 5 -> 7 | none |
| `mrope::MROPE_READERS` | `ROPE_DIMENSION_SECTIONS` | 14 -> 15 | none |
| `mla` | `ATTN_KV_A_MQA` | 11 -> 17 | none |
| latent MoE refusal | `MOE_LATENT_SIZE` | 3 -> 5 | none |
| `proj_bias` | `ATTN_OUT, "bias"` / `FFN_UP, "bias"` | 36 -> 38 / 6 -> 6 | lost: `dflash` |
| LayerNorm users, ReLU, exact GELU | `LLM_NORM,` / `LLM_FFN_RELU[^_]` / `LLM_FFN_GELU_ERF` | 34 -> 38 / 4 -> 4 / 1 -> 2 | none |
| rope factor tensors created | `ROPE_FREQS\|ROPE_FACTORS_(LONG\|SHORT)` | 29 -> 30 | none (`mistral-large4`) |
| head narrower than the vocabulary | `n_vocab_out` | 1 -> 3 | gained: `apertus` (fixed, #701) |
| `router_input`, `xielu`, residual scale, output bias, chunked SWA, `moe_interleave` | as in the module docs | unchanged | none |

Module docs that state a count "at `604cc430`" are measurements at that
pin and stay dated as such; where a census grew, it grew by new graphs
only, except the rows above.

## 4. The oracle at the new pin

`scripts/oracle.sh --golden-tol 1e-3` on an arm64 Mac, libllama built
portable at `ee467158`:

- **Goldens**: 197 rows; 189 the same at 1e-3, 3 independent NumPy
  references skipped, and 5 rewritten: the BERT-family embeddings
  (`NOMIC`, `JINA_V2`, `JINA_V3`, `NEO_BERT`, `EUROBERT`), each moved by
  1.0e-3 to 1.5e-3, consistent with the attention precision policy in
  2.2. frink still meets each within its 5e-3 line. The committed
  goldens are CI's answer (ubuntu, portable AVX2 libllama, tol 3e-6,
  run 46969478825's `oracle-rewritten-goldens`): beside the five BERT
  rows it moved `FH1_GOLDEN`, `FH1_OUTPUT_GOLDEN`, `FH1_ROPE_GOLDEN`
  (up to 4.0e-6), `JAMBA_GOLDEN` (4.8e-6) and the `granitehybrid`
  decode (1.8e-5). Main's oracle job passed at `604cc430` on the same
  runner image the day before, so those moves are the pin's, not the
  host's; each is far inside its test's line.
- **`frink parity`** on every fixture (first-token logits and a 32-step
  greedy decode): 190 match, 13 refused by frink as expected, 62 both
  fail as expected, 8 reference failures as expected. Four outcomes
  moved, all on the reference side: `deci_attn_ffnfree_tiny`,
  `lfm2_window_tiny` and `minicpm_attention_scale_tiny` now abort in
  libllama's context creation (the fused-op probe builds a
  flash-attention graph and `ggml.c:5531` asserts 16-byte Q rows, which
  these fixtures' head widths are not), and `plamo2_tiny` aborts at
  `ggml-backend.cpp:535` where `604cc430` hung. `tools/oracle/fixtures.tsv`
  records each.
- **Chat renders** (with #687's effort shapes, after merging main): 85
  templates x 12 requests, 59 refused by libllama (the speech templates,
  two role-alternation ones, and effort levels a template rejects). 40
  prompts differed, every one listed: 13 under #698, 7 under #715, 13
  `deviation:string-plus-undefined`, 7 `deviation:tool-preamble`. With
  #698 fixed, 27 differ, the 13 under #698 matching.
  The checked-in renders took the oracle's new answer: Cohere2MoE now
  lists `none` as an effort level, and Hy3's three rejected levels fail
  with the new "not supported by the chat template" refusal.
- **Template census**: every bundled template renders every shape, the
  four speech templates refusing as libllama does.

## 5. Ranked, against the north star

1. **Inkling 2** (#693 steps 2 to 4): the `inkling2` pre-tokenizer arm
   is in, and so is the server's output parser for the Inkling chat
   format (`policy::parser::inkling`), the two graphs (bit for bit on
   the CPU), the Metal path (#736), and `frink serve` loading the
   engine on either. CUDA and Vulkan paths are what remains.
2. ~~**#699** (YaRN keys)~~: fixed.
3. ~~**#705** (Qwen3.5 fused tensors)~~: fixed.
4. ~~**#700**~~ (fixed), ~~**#701**~~ (fixed),
   ~~**#698**~~ (fixed), ~~**#702**~~ (fixed).
5. **`minicpm5_moe`**, the one ONE MATCH ARM row.
