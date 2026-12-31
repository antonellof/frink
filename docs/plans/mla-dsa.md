# Latent attention with an indexer (`mla_dsa`)

Tracked in [#1152](https://github.com/antonellof/frink/issues/1152). Read
against `src/models/glm-dsa.cpp`, `src/models/deepseek32.cpp`,
`src/models/dots3note.cpp`, `src/models/mistral-large4.cpp`,
`src/models/glm5-next.cpp` and `llama-graph.cpp` at the pin (`447c7e64`).

DeepSeek's sparse attention is multi-head latent attention whose tokens read
only the positions a small second attention, the lightning indexer, ranks
highest. `frink_models::mla_dsa` has it once. Five models use it:

| Model | What is its own | State |
|---|---|---|
| GLM-5.3-Flash (`glm5-next`) | no rotation; keys that stand for blocks; its streams, delta attention and body ([`glm5-next.md`](glm5-next.md)) | CPU and Metal |
| GLM-5.2 (`glm-dsa`) | which layers have an indexer (`models/glm_dsa.rs`) | CPU and Metal |
| DeepSeek-V3.2 (`deepseek32`) | an indexer on every layer, whose heads rotate split halves where the attention's rotate neighbours; an epsilon of 1e-6 in the index key's LayerNorm; YaRN on both rotations and, squared, on the scores (`models/deepseek32.rs`) | CPU and Metal |
| dots3-note (`dots3note`, text) | layers that read a sliding window beside layers with an indexer, each kind with heads, widths and a rope base of its own; a norm of a row's rotated channels before the rotation; a sigmoid a head on its answer (`models/dots3note.rs`) | CPU and Metal |
| Mistral Large 4 (`mistral-large4`) | queries made without a latent of their own; a gain a head on them, and on the indexer's, that grows with the logarithm of the position; a norm of the indexer's input; layers that rotate nothing; layers that read an earlier layer's rows; learned divisors of the rotation, times YaRN's; a cap on the logits (`models/mistral_large4.rs`) | CPU and Metal |

All but the first are one engine (`engine.rs`) and one header reader (`header.rs`).
`glm-loop` is the same attention with more parameters, and is refused by name
until it is added. llama.cpp also runs a DSpark draft for Mistral Large 4; frink
refuses a draft for these models.

**No real checkpoint has been run**, and no speed measured.

## The attention

| Part | What it does | Here |
|---|---|---|
| Row | A position is cached as one row: the RMS-normed latent (`attention.kv_lora_rank`), then the rotated channels all heads share (`rope.dimension_count`). It is K whole, and V in its latent channels. Keys and values are not expanded | `attn.rs`, `frink_core::attention::latent` |
| Query | Each head's unrotated channels go through its own `attn_k_b` into the latent's space, beside its rotated channels. The answer comes back through `attn_v_b` | `attn.rs` |
| Index key | One a position: `indexer.attn_k`, a LayerNorm, the rotation of the first channels, then a Walsh-Hadamard rotation of the whole key | `index.rs` |
| Choice | A position's score is the sum over the indexer's heads of the positive part of query times key, times the head's weight, which is the token's own. A token keeps the best `indexer.top_k`. Below that many positions it reads all | `index.rs` |
| Layers without an indexer | read what the last layer with one kept (`indexer.types`), or, in dots3-note, a window of the last `attention.sliding_window` positions | `engine.rs`, `attn.rs` |

The body of the models on `engine.rs` is pre-norm residual blocks with dense layers
first and then routed experts beside a shared one, `deepseek4::moe`'s. The block
past the trunk (MTP) is not run.

**The cache** is f16 by default, as in llama.cpp, and f32 with `-ctk f32 -ctv
f32`, where `-fa off` also works on the CPU. Beside the rows it has the index
keys, in the same type. A layer with a window keeps every row, where llama.cpp
drops those the window has left: the same answer for more memory. `q8_0` and K and V of two types are refused by name.

**Gap: a `q8_0` cache, for the whole family.** From the source at the pin
(`llama-context.cpp`), llama.cpp runs these models with K and V both `q8_0` when
the row's widths are whole blocks of 32, which real widths are (512 and 512 +
64), and refuses two types. frink has no `q8_0` store for these rows. This was
read, not run.

## On Metal

`-ngl all` runs a request whole on the GPU (`frink_metal::mla_dsa`): a batch of
up to 512 tokens, or one token, is one command buffer and one wait. The rows and
the index keys stay on the device between batches, a set a sequence. The
attention is `frink_metal::latent_attn`, the same for every model: a row is
bound as K and as V, the attention kernel answers in the row's whole width, and
the rotated channels of the answer are dropped before `attn_v_b`. The choice is
`block_index.rs`'s with blocks of one position.

On the host: the tokens' embedding rows and sampling.

A model on `engine.rs` that cannot run whole runs on the host, and its larger
matrix products go to the device. The run says so once on stderr, with the
reason:

- a K/V store that is not f16 (`-ctk f32 -ctv f32`);
- experts chosen by group;
- a weight kind or an expert count without Metal kernels; a row wider than
  4096; a routed layer with other than one shared expert.

GLM-5.3-Flash refuses the offload instead
([its page](glm5-next.md#on-metal)). `-ngl` above 0 and below the block count is
refused for both. With CUDA, ROCm or Vulkan, the models on `engine.rs` have single
products on the device; that has not been run since they share it.

`FRINK_EXPERT_CACHE_BYTES` has no effect on them: their experts are
resident, and a run with it set says so.

## How it is held

- `tests/glm_dsa_graphs.rs`: libllama's first-token logits on four fixtures, and
  its 32-step greedy decode on `glm_dsa_topk_tiny` from 6 tokens and from 230,
  where a token keeps 4 positions: over f32 rows without flash attention, and
  over f16 rows with it, llama.cpp's default. The long prompt also in ones, as
  2 and 228, and as 63, 100 and 67.
- `tests/mla_dsa_metal.rs`, in CI's Metal job: the same decodes against
  libllama's own Metal build (f16, flash attention, `-ngl 99`), the long prompt
  in batches of 1, 7 and 8; one submission a batch; stores that grow; a failed
  batch that ends its own sequence; and what falls back, by name.
- `tests/deepseek32_graphs.rs`: the same decodes of `deepseek32_tiny`, and of a
  file without YaRN, `exp_probs_b` and an output matrix; an MTP block that
  changes nothing; and each thing of its own taken out, which moves the answer
  by 5 logits or more.
- `tests/dots3note_graphs.rs`: the same of `dots3note_tiny`, whose window is 5
  positions, with a tied head and with an MTP block.
- `tests/mistral_large4_graphs.rs`: the same of `mistral_large4_tiny`, whose six
  layers mix rotation, choice and rows of their own, and of a file without the
  optional keys; and each thing of its own taken out, which moves the answer by
  2.8 logits or more under a cap of 1.5.
- `models/glm_dsa.rs`, `models/deepseek32.rs`, `models/dots3note.rs`,
  `models/mistral_large4.rs`: the headers' refusals.
- `tests/device_flags.rs` of the CLI: the cache types, the offload and the two
  notes.
- `frink parity` on every fixture, and on `glm_dsa_topk_tiny`,
  `deepseek32_tiny`, `dots3note_tiny` and `mistral_large4_tiny` at 100 tokens.

**How close it is**, as the worst distance of a logit on an M5 Max:

| Golden (`glm_dsa_topk`) | Cache | CPU | Metal |
|---|---|---|---|
| 6 tokens, 32 steps | f32, no flash attention | 6.3e-6 | |
| 230 tokens, 32 steps | f32, no flash attention | 6.2e-6 | |
| 6 tokens, 32 steps | f16, flash attention | 5.2e-6 | 7.4e-6 |
| 230 tokens, 32 steps | f16, flash attention | 1.2e-4 | 1.2e-4 |

| Golden (`deepseek32`) | Cache | CPU | Metal |
|---|---|---|---|
| 6 tokens, 32 steps | f32, no flash attention | 5.8e-6 | |
| 230 tokens, 32 steps | f32, no flash attention | 6.3e-6 | |
| 6 tokens, 32 steps | f16, flash attention | 6.3e-6 | 4.1e-6 |
| 230 tokens, 32 steps | f16, flash attention | 5.7e-5 | 3.4e-5 |

| Golden (`dots3note`) | Cache | CPU | Metal |
|---|---|---|---|
| 6 tokens, 32 steps | f32, no flash attention | 2.1e-6 | |
| 230 tokens, 32 steps | f32, no flash attention | 4.9e-6 | |
| 6 tokens, 32 steps | f16, flash attention | 1.6e-5 | 7.9e-6 |
| 230 tokens, 32 steps | f16, flash attention | 5.1e-5 | 3.6e-4 |

| Golden (`mistral_large4`) | Cache | CPU | Metal |
|---|---|---|---|
| 6 tokens, 32 steps | f32, no flash attention | 1.2e-5 | |
| 230 tokens, 32 steps | f32, no flash attention | 1.2e-5 | |
| 6 tokens, 32 steps | f16, flash attention | 8.2e-6 | 1.6e-5 |
| 230 tokens, 32 steps | f16, flash attention | 1.0e-4 | 5.2e-4 |

The Metal column is against libllama's Metal build, the CPU column against its CPU.
**In that Metal build the attention and the indexer of these files ran on the CPU**
(`GGML_SCHED_DEBUG=2` shows it): ggml-metal has flash attention for rows of 32, 40,
48, 64 and some wider ones, and the indexer for keys of 128, and the files' rows are
narrower and their keys 64. Frink runs both on the GPU. So these goldens hold frink's
GPU attention to ggml's CPU attention, and no golden here covers ggml-metal's. In
`glm_dsa_topk`'s last row libllama's CPU parts from itself by 1.2e-4 when only the cut of the
prompt changes. On Metal the long prompt is held in batches of up to 8: a wider
one takes ggml-metal's GEMM, whose half-precision rounding makes libllama's
Metal choose other positions than its CPU on this fixture.

libllama's attention for these Metal goldens ran on its CPU
(`GGML_SCHED_DEBUG=2`: `FLASH_ATTN` on `CPU`), because ggml-metal has no kernel
for the fixtures' head widths. Its CPU reads the query in f32, and so does
Frink's kernel at such a width; at one ggml-metal has, both round it to half.

**Where dots3-note's 3.6e-4 comes from**: the f16 rows, and it is one step of the
32. Against libllama's Metal, over prompts of 30, 60, 120, 230 and 460 tokens,
the worst step is 6.7e-5, 1.1e-3, 1.7e-5, 3.6e-4 and 2.9e-4 off and the median
one 2e-6 to 3e-5, with the same tokens. How the prompt is cut (1, 2, 4, 5, 7 or 8)
changes nothing, on either side. libllama's CPU parts from its own Metal build
(the attention on the CPU in both) by 1.1e-3 and 3.6e-4 at the same steps of the 60 and the 230 token prompts, and with
f32 rows and no flash attention by at most 1.5e-5 at any of the five. A tolerance of 1e-3
would therefore not hold at every length.

**Mistral Large 4's fixture was chosen by its seed.** With four positions kept
and f16 rows, rounding alone changes the choice on most seeds: libllama then
parts from itself by up to 4e-2 when only the prompt's cut changes. On the seed
taken, its cuts and its Metal build stay within 1.2e-4 of each other.

**Where Mistral Large 4's 5.2e-4 comes from**: rounding, in two places. Every stage of
every layer was compared with libllama's at all 262 positions. The position's
logarithm is the same to the bit. The first difference is in the rotated channels of
layer 0: Metal's RoPE kernel computes `pos * (1 / pow(base, i / n))` and ggml-metal
`pos * pow(base, -i / n)`, each then divided by the learned factor. With ggml's order
the worst step falls from 5.2e-4 to 2.9e-4. The kernel is every model's, so it is not
changed here. The rest appears in layer 0's attention, which is the GPU's here and the
CPU's in libllama; it was not traced to one operation. The 1.2e-4 between libllama's
two builds has no attention on two devices in it and is no measure for this.

**Known gap: at the widths real files have, frink's Metal is not shown to choose the
positions ggml-metal does** (#1164). The attention's and the indexer's query are rounded
to half as ggml-metal's are (#1157). Measured on 28 files made for it (rows of 96 with
values of 64, index keys of 128, 4 positions kept, 230 tokens and 32 steps, all of it on
the GPU in both engines), counting a file when some step is more than 1e-2 off:

| Pair | Files |
|---|---|
| libllama's Metal in ones and in sevens | 6 of 28 |
| libllama's Metal in twenties and in sevens | 28 of 28 |
| frink's Metal and libllama's, both in sevens, before the indexer rounded its query | 21 of 28 |
| the same now | 16 of 28 |

So one choice changes much in these files, and they cannot say how far frink is off.
One deviation is known: frink folds YaRN into divisors of the angle, where ggml-metal
mixes the two angles on the GPU. That puts the turned index query 1.4e-4 off instead of
1.7e-5; with ggml-metal's form 15 of 28 files miss, so it is not most of it. How the
index keys are rotated makes no difference at 8 heads; above 16 ggml-metal would take
its GEMM, which rounds to half, and frink does not.

With every position kept, 10 of 12 files are within 3.5e-2 and 2 choose another expert on
a margin of 4.9e-3 and 1.9e-3 (1.1e-1, 2.2e-1). The files are not checked in.

The GPU's tensor units, which an M5 has and CI's Mac has not, make no
difference to these numbers: with `FRINK_METAL_TENSOR=0` they are the same digit
for digit, since a batch of up to 8 rows takes no GEMM.

**Ties.** `glm_dsa_tiny` keeps 64 positions, and 3 of its 974 choices from 230
tokens tie at a score of exactly 0 on the cut. There libllama's CPU, its Metal
and frink each keep others
([ADR 0009](../adr/0009-numerics-follow-ggml.md)), so the long decode is held on
`glm_dsa_topk_tiny`, which has no such tie.

## What refuses

- A header without the `_mla` head widths or the indexer's keys, or whose first
  layer has no indexer.
- YaRN on GLM-5.2, which llama.cpp runs and no golden holds here yet. On
  DeepSeek-V3.2, YaRN without its original context, or with an extrapolation
  factor of 0.
- DeepSeek-V3.2 and dots3-note without `expert_gating_func`, which their graphs
  require.
- dots3-note with YaRN; without a key of its window layers or `exp_probs_b`; with
  a layer that has both a window and an indexer, or neither; or with a
  `rope.dimension_count_swa` or `attention.key_length_swa` other than its
  tensors'.
- Images and audio on dots3-note, which are a gap: see below.
- On the command line and the server: `--lora`, drafts, `--mmproj`, a `q8_0`
  cache or K and V of two types, and RoPE overrides. One request at a time.

**Gap: images and audio on dots3-note.** llama.cpp runs both at the pin and
frink neither (#1152). Images (`dots3note_v`) go through `dots_ocr`'s graph, with
routed feed-forwards in some of its blocks (`tools/mtmd/models/dotsocr.cpp`,
`build_moe_ffn` in `mtmd-graph.cpp`); frink has no `dots_ocr` either. Audio
(`dots3note_a`) has a graph and a preprocessor of its own
(`tools/mtmd/models/dots3note.cpp`, `mtmd-audio.cpp`).
