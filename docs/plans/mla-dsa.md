# Latent attention with an indexer (`mla_dsa`)

Tracked in [#1152](https://github.com/antonellof/frink/issues/1152). Read
against `src/models/glm-dsa.cpp`, `src/models/glm5-next.cpp` and
`llama-graph.cpp` at the pin (`447c7e64`).

DeepSeek's sparse attention is multi-head latent attention whose tokens read
only the positions a small second attention, the lightning indexer, ranks
highest. `frink_models::mla_dsa` has it once. Two models use it:

| Model | What is its own | State |
|---|---|---|
| GLM-5.3-Flash (`glm5-next`) | no rotation; keys that stand for blocks; its streams, delta attention and body ([`glm5-next.md`](glm5-next.md)) | CPU and Metal |
| GLM-5.2 (`glm-dsa`) | the header (`models/glm_dsa.rs`) | CPU and Metal |

`deepseek32`, `dots3note`, `mistral-large4` and `glm-loop` are the same
attention with more parameters, and are refused by name until they are added.

**No real checkpoint has been run**, and no speed measured.

## The attention

| Part | What it does | Here |
|---|---|---|
| Row | A position is cached as one row: the RMS-normed latent (`attention.kv_lora_rank`), then the rotated channels all heads share (`rope.dimension_count`). It is K whole, and V in its latent channels. Keys and values are not expanded | `attn.rs`, `frink_core::attention::latent` |
| Query | Each head's unrotated channels go through its own `attn_k_b` into the latent's space, beside its rotated channels. The answer comes back through `attn_v_b` | `attn.rs` |
| Index key | One a position: `indexer.attn_k`, a LayerNorm, the rotation of the first channels, then a Walsh-Hadamard rotation of the whole key | `index.rs` |
| Choice | A position's score is the sum over the indexer's heads of the positive part of query times key, times the head's weight, which is the token's own. A token keeps the best `indexer.top_k`. Below that many positions it reads all | `index.rs` |
| Layers without an indexer | read what the last layer with one kept (`indexer.types`) | `engine.rs` |

The body of GLM-5.2 (`engine.rs`) is pre-norm residual blocks with dense layers
first and then routed experts beside a shared one, `deepseek4::moe`'s. The block
past the trunk (MTP) is not run.

**The cache** is f16 by default, as in llama.cpp, and f32 with `-ctk f32 -ctv
f32`, where `-fa off` also works on the CPU. Beside the rows it has the index
keys, in the same type. `q8_0` and K and V of two types are refused by name.

**Gap: a `q8_0` cache, for the whole family.** From the source at the pin
(`llama-context.cpp`), llama.cpp runs these models with K and V both `q8_0` when
the row's widths are whole blocks of 32, which real widths are (512 and 512 +
64), and refuses two types. frink has no `q8_0` store for these rows. This was
read, not run.

## On Metal

`-ngl all` runs a request whole on the GPU (`frink_metal::mla_dsa`): a batch of
up to 512 tokens, or one token, is one command buffer and one wait. The rows and
the index keys stay on the device between batches, a set a sequence. The
attention is `frink_metal::latent_attn`, the same for both models: a row is
bound as K and as V, the attention kernel answers in the row's whole width, and
the rotated channels of the answer are dropped before `attn_v_b`. The choice is
`block_index.rs`'s with blocks of one position.

On the host: the tokens' embedding rows and sampling.

GLM-5.2 that cannot run whole does what it did before it had a device run: the
host runs it and its larger matrix products go to the device. The run says so
once on stderr, with the reason:

- a K/V store that is not f16 (`-ctk f32 -ctv f32`);
- a router that is a softmax, or experts chosen by group;
- a weight kind or an expert count without Metal kernels; a row wider than
  4096; a routed layer with other than one shared expert.

GLM-5.3-Flash refuses the offload instead
([its page](glm5-next.md#on-metal)). `-ngl` above 0 and below the block count is
refused for both. With CUDA, ROCm or Vulkan, GLM-5.2 has single products on the
device; that was not run again for this change.

`FRINK_EXPERT_CACHE_BYTES` has no effect on GLM-5.2, whose experts are
resident, and a run with it set says so.

## How it is held

- `tests/glm_dsa_graphs.rs`: libllama's first-token logits on four fixtures, and
  its 32-step greedy decode on `glm_dsa_topk_tiny` from 6 tokens and from 230,
  where a token keeps 4 positions: over f32 rows without flash attention, and
  over f16 rows with it, llama.cpp's default. The long prompt also in ones, as
  2 and 228, and as 63, 100 and 67.
- `tests/glm_dsa_metal.rs`, in CI's Metal job: the same decodes against
  libllama's own Metal build (f16, flash attention, `-ngl 99`), the long prompt
  in batches of 1, 7 and 8; one submission a batch; stores that grow; a failed
  batch that ends its own sequence; and what falls back, by name.
- `models/glm_dsa.rs`: the header's refusals.
- `tests/device_flags.rs` of the CLI: the cache types, the offload and the two
  notes.
- `frink parity` on the four fixtures, and on `glm_dsa_topk_tiny` at 100 tokens.

**How close it is**, as the worst distance of a logit on an M5 Max:

| Golden (`glm_dsa_topk`) | Cache | CPU | Metal |
|---|---|---|---|
| 6 tokens, 32 steps | f32, no flash attention | 6.3e-6 | |
| 230 tokens, 32 steps | f32, no flash attention | 6.2e-6 | |
| 6 tokens, 32 steps | f16, flash attention | 3.9e-6 | 7.4e-6 |
| 230 tokens, 32 steps | f16, flash attention | 1.8e-4 | 1.2e-4 |

The Metal column is against libllama's Metal, the CPU column against its CPU. In
the last row libllama's CPU parts from itself by 1.2e-4 when only the cut of the
prompt changes. On Metal the long prompt is held in batches of up to 8: a wider
one takes ggml-metal's GEMM, whose half-precision rounding makes libllama's
Metal choose other positions than its CPU on this fixture.

**Ties.** `glm_dsa_tiny` keeps 64 positions, and 3 of its 974 choices from 230
tokens tie at a score of exactly 0 on the cut. There libllama's CPU, its Metal
and frink each keep others
([ADR 0009](../adr/0009-numerics-follow-ggml.md)), so the long decode is held on
`glm_dsa_topk_tiny`, which has no such tie.

## What refuses

- A header without the `_mla` head widths, with YaRN, without the indexer's
  keys, or whose first layer has no indexer.
- On the command line and the server: `--lora`, drafts, `--mmproj`, a `q8_0`
  cache or K and V of two types, and RoPE overrides. One request at a time.
