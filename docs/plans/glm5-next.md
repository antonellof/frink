# GLM-5.3-Flash (`glm5-next`)

Tracked in [#1100](https://github.com/antonellof/frink/issues/1100). Read
against `src/models/glm5-next.cpp`, `llama-graph.cpp` and
`conversion/glm.py` at the pin (`447c7e64`).

**State.** Steps 1 and 2 of three: served as a text model on the host CPU and
whole on Metal, held to libllama on five synthetic fixtures. No real checkpoint
has been run, and no speed measured.

## What the graph needs

| Part | Upstream | Here (`frink_models::models::glm5_next`) |
|---|---|---|
| Residual | DeepSeek-V4's manifold-constrained hyper-connection: four streams, mixed by a Sinkhorn-normalised matrix in front of and behind every sublayer. The output reads the plain mean of the four, where V4 has a gated one | `deepseek4::graph::sublayer`, shared; the mean in `graph.rs` |
| Linear layers (`attention.head_count_kv` 0) | Kimi's delta attention. Q, K and V each go through a causal depthwise convolution and a silu, Q and K are normed to length 1, and a gated delta net reads and writes a state a head. The decay is one a head and key channel: `kda.gate_lower_bound` times a sigmoid, or a softplus in a file without the key. The output is RMS-normed head by head under a sigmoid gate | `kda.rs`, over `frink_core::gdn`, whose decay may be per channel |
| Latent attention (the other layers) | DeepSeek's multi-head latent attention without a rotation. A position is cached as one latent, both K and V; each query head is taken into the latent's space and its answer back out | `mla_dsa::attn`, shared with GLM-5.2 ([`mla-dsa.md`](mla-dsa.md)) |
| k-pool indexer | the sequence is cut into blocks of `attention.indexer.kpool` positions. A finished block has one key: channel by channel, its positions' index keys weighted by a softmax of a learned gate plus a bias for the place in the block. A token keeps the best `top_k / kpool` blocks and always reads the unfinished one it is in. The weight of each indexer head is the token's own. A layer whose `attention.indexer.types` is false reads what the last one with an indexer kept, over the linear layers between | `mla_dsa::index`, over `pooled_index.rs`, which Qwen4 shares |
| FFN | `leading_dense_block_count` dense SwiGLU layers, then routed experts under a sigmoid router with a selection bias, beside an ungated shared expert. The gate is clamped before the silu, with one limit for the routed experts and one for the rest | `deepseek4::moe`, shared |
| MTP | one block past the trunk, which the text graph does not run | `load.rs` |

**What carries over between batches**: a linear layer's convolution inputs
and delta state, a latent layer's latents, the finished blocks' keys, and the
index key and gate of every position. The delta state cannot be
rewound, so the engine takes tokens in order and has no prefix reuse.

**Tokenizer and chat.** The converter writes the `glm4` pre-tokenizer, and
frink takes `glm5` for the same, as upstream does. llama.cpp ships no template
for this model at the pin: the one in the file is rendered, and tool calls and
thoughts are recognised by its text, as for every GLM.

## On Metal

`-ngl all` runs a request whole on the GPU (`frink_metal::glm5_next`): a batch
of up to 512 tokens, or one token, is one command buffer and one wait. The four
streams, the delta state, the three convolutions' inputs, the latents and the
indexer's keys and gates stay on the device between batches, a set a sequence.
The engine and both executors share one order of layers (`graph.rs`,
`BatchExec`).

| Part | Kernels |
|---|---|
| Delta rule | `gdn_seq_rows`, which now takes a decay a head or one a key channel; each of Q, K and V has a convolution dispatch of its own |
| Latent attention (`frink_metal::latent_attn`, shared with GLM-5.2) | `gqa_prefill` with the latents bound as K and as V, over the kept blocks and the unfinished one (`AttnMask::blocks`). Q is scaled first, since the kernel divides by the root of the latent's width and the graph by that of `key_length_mla` |
| `attn_k_b` and `attn_v_b`, a matrix a head | the routed experts' `mul_mv_id` and `mul_mm_id`, every head an expert that every token takes |
| Block choice | `block_score` and `block_top`, or `block_top_sorted` where ggml-metal sorts (up to 128 columns, #1220), in `block_index.rs`, shared with Qwen4. A head's weight may be the token's own and negative, so a score has a sign |
| Routed experts | the prefill stack's block, with `moe_topk_sigmoid_batch` for the router and a clamped SwiGLU |
| Only this graph's: the gates and the Sinkhorn mix, the reduction and the write, the log decay, `beta`, the k-pool | `g5n_gates`, `g5n_reduce`, `g5n_write`, `kda_decay`, `kda_sigmoid`, `g5n_pool` |

On the host: the tokens' embedding rows, dequantized before the batch, and
sampling.

**Whole or refused.** An offload that was asked for (`-ngl` above 0, `-dev
metal`) is refused by what is missing, and with no flag the run goes to the
host and says why on stderr:

- a K/V store that is not f16 (`-ctk f32`);
- streamed experts (`FRINK_EXPERT_CACHE_BYTES`): the device run indexes a
  layer's experts as one resident plane;
- a matrix of a kind, or an expert count, without Metal kernels; a
  `kda.head_dim` that is not a power of two from 4 to 128; a convolution outside
  2 to 8 taps; a latent wider than 4096; a routed layer with other than one
  shared expert;
- `-ngl` above 0 and below the block count, as for every model;
- any other device, and a build without Metal.

A batch that fails on the GPU ends its sequence with that error, and the server
goes on with the others, as for [Qwen4](qwen4exp.md#on-metal).

**How close it is.** Up to 8 rows a product is f32. From 6 tokens, and from 230
in batches of 1, 7 and 8, the F32 fixtures give libllama's 32 greedy tokens,
within 0.0081 of its CPU logits. libllama's own Metal build at the pin, in
batches of 7 over an f16 cache, is within 0.0080 of them. The Q8_0 fixture is
held to that Metal build, whose answer is not its CPU's (they part after one
token): the same 32 tokens, within 0.012. libllama's Metal is itself 0.011 from
that golden when the prompt is cut in ones. It scores the blocks on its CPU, by
default as well: ggml-metal's `kernel_lightning_indexer` takes keys 128 wide and
no others, and these files' are 32. Frink scores them on the GPU.

A wider batch takes ggml-metal's GEMM, which stages both sides as half, and
these random models carry the rounding into another choice of blocks. Both were
fed the golden's tokens after 230 in one batch, on an M5 Max. Distance to the
CPU golden over the 32 steps, in logits, and how many greedy choices differ:

| Fixture | libllama Metal: first, median, worst, others | frink Metal: first, median, worst, others | frink Metal, f32 tiles: worst, others |
|---|---|---|---|
| `glm5_next_long` | 0.051, 0.045, 4.2, 1 | 0.045, 0.045, 4.2, 1 | 0.0051, 0 |
| `glm5_next_open_long` | 0.15, 0.030, 0.55, 0 | 0.057, 0.025, 1.1, 0 | 0.0080, 0 |
| `glm5_next_dense_long` | 0.044, 0.050, 4.8, 1 | 0.037, 0.053, 4.8, 1 | 0.0056, 0 |
| `glm5_next_long_cut` (227 and 3) | 0.034, 0.040, 4.2, 1 | 0.027, 0.039, 4.2, 1 | 0.0051, 0 |

The last column is the same run with that rounding alone taken out
(`frink_metal::tiles_as_f32`, for tests): the narrow batches' distance, so
nothing else about a wide batch differs.

The table is the M5's tensor units. On its simdgroup arm, which older chips
run (`FRINK_METAL_TENSOR=0`, `GGML_METAL_TENSOR_DISABLE`), both round
otherwise. Median, worst, others:

| Fixture | libllama Metal | frink Metal |
|---|---|---|
| `glm5_next_long` | 0.045, 4.2, 1 | 0.045, 4.2, 1 |
| `glm5_next_open_long` | 0.029, 6.7, 2 | 0.028, 6.7, 2 |
| `glm5_next_dense_long` | 0.012, 1.0, 0 | 0.020, 1.0, 1 |
| `glm5_next_long_cut` | 0.036, 4.2, 1 | 0.037, 4.2, 1 |

The one choice libllama keeps and frink does not is a tie. At position 240 of
the dense fixture, layer 5 keeps block 6 over block 40 by 0.060 on libllama's
CPU, by 0.0021 on its Metal (0.0007 with its flash attention), and loses it by
0.0021 here. With f32 tiles frink keeps it by 0.066.

A second one depends on the chip: two steps later the CPU golden's best two
logits are 0.063 apart. libllama's Metal still has 0.056 between them on the M5
Max, frink 0.0011, and on the GPU of CI's Mac runner frink takes the other. No
libllama has been run on that GPU. The test leaves these two steps out of its
count, by name.

## How it is held

- `tests/glm5_next_graphs.rs`: libllama's first token and 32-step greedy
  decode from 6 tokens (crossing the indexer's 2 blocks while it decodes) and
  from 230, for three layouts: the bounded decay with a shared indexer, dense
  layers and clamps; the softplus decay with blocks of 3 and normed expert
  weights; and no experts. Also libllama's own decode of a prompt cut inside
  a block and four more cuts; the f16 cache; an MTP file equal to the plain
  one; a store smaller than one layer's experts equal to resident, to the bit.
- `tests/glm5_next_int_dot.rs`: Q8_0 experts and projections on the int-dot
  kernels, resident and streamed.
- `models/glm5_next/tests.rs`: every header upstream asserts on, refused by
  its key; unit tests of each part beside its code.
- `tests/glm5_next_metal.rs`, in CI's Metal job: on the device, libllama's
  tokens and logits for every layout from 6 tokens and from 230 in batches of 1,
  7 and 8, and its own Metal build's for the Q8_0 file; one batch of 230 no
  further from the goldens than twice that build's median, with no more other
  choices outside those two steps; two sequences fed in turns, one dropped half way, stores that grow,
  a failed batch that ends its own sequence alone, one submission a batch, and
  the refusals.
- `tests/glm5_next_metal_f32_tiles.rs`, in the same job: one batch of 230, and
  227 and 3, as close as the narrow ones with f32 tiles.
- `frink_metal::glm5_next`'s tests: each kernel, and each parameter added to a
  shared one, against a scalar twin.
- The oracle's `frink parity` on the five fixtures, and on three of them at
  100 tokens over f16 and f32 caches with flash attention.

**Roundings.** The goldens are the oracle's: x86 with AVX2, Ubuntu 24.04.
There every logit of the F32 fixtures is libllama's to the bit, and
`scripts/oracle.sh` holds that. Elsewhere libllama moves too, as with
[Qwen4](qwen4exp.md#how-it-is-held): an ARM host sums an F32 product in
another order, and `log1pf` in the softplus is another C library's. An i8mm
Mac is up to 9e-5 from the goldens. Against the pin's own build on that Mac the
F32 fixtures are within 3e-5 and the Q8_0 one is exact.

Four things were found while writing them:

- **The long prompt must not repeat.** The other engines' repeats after 45
  tokens. Nothing in this index knows a position, and the delta state
  forgets, so two blocks 45 apart scored the same to the last bit or two and
  rounding chose between them: libllama's own answer moved by up to 2 when
  only the batches changed. `aperiodic_prompt` has no repeat.
- **The clamps must not be tight.** With limits under 1, libllama's answer
  moved by 3e-4 with where a batch is cut, against 1e-5 without clamps.
- **A prompt of 64 tokens or more takes ggml's tiled flash attention.** The
  selection reaches the kernel as an ordinary mask, where Qwen4 may hand over
  a list of cells and stay on the one-query kernel. Taking Qwen4's rule here
  was a last-bit difference in F32, and with Q8_0 weights another token at
  step 30 on x86 alone. The oracle's parity run found it.
- **The Q8_0 golden's prompt must survive a last-bit difference.** Activations
  are rounded to int8 before each Q8_0 product, and a flipped rounding can
  change which block is read. On two earlier prompts libllama's own x86 and
  arm64 builds were 22 and 0.17 apart. Perturbing every matmul input by one
  ulp moves both by more than 20 here too, and wide margins on the tokens and
  blocks did not predict it. Of 1502 prompts, 35 did not move over 64 seeds;
  the golden's is the steadiest of those, unmoved at 2 ulps over 256 seeds.
  `frink parity` holds any other prompt to the host's own libllama.

## What refuses

- Every header upstream asserts on, by the key's name, before a size in the
  file sizes an allocation. Also grouped experts, a router that is not a
  sigmoid, a `rope.dimension_count` other than 0, a key or value length that
  is not the latent's, and a first latent layer without an indexer.
- `attention.indexer.kpool_select_tail` = false, under which the first tokens
  would have nothing to read.
- A linear layer with `attn_qkv` in one tensor: upstream loads it and its
  graph then reads the three separate ones.
- A file that holds the MTP head alone.
- On the command line and the server: an offload Metal cannot do whole
  ([above](#on-metal)), `--lora`, drafts, `--mmproj`, a `q8_0` cache or K and V of two types,
  RoPE overrides, and `FRINK_EXPERT_GATE_AHEAD=1`. One request at a time.

## Next

3. The MTP block as a drafter, and images. Upstream's converter writes the
   vision tower as an mmproj (`conversion/qwen3vl.py`).

A real file is needed before a speed or a quality claim. `frink parity -m
<gguf> --dumper target/llama_logits` compares it with libllama.
