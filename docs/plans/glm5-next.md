# GLM-5.3-Flash (`glm5-next`)

Tracked in [#1100](https://github.com/antonellof/frink/issues/1100). Read
against `src/models/glm5-next.cpp`, `llama-graph.cpp` and
`conversion/glm.py` at the pin (`447c7e64`).

**State.** Step 1 of three: served as a text model on the host CPU, held to
libllama on five synthetic fixtures. No real checkpoint has been run.

## What the graph needs

| Part | Upstream | Here (`frink_models::models::glm5_next`) |
|---|---|---|
| Residual | DeepSeek-V4's manifold-constrained hyper-connection: four streams, mixed by a Sinkhorn-normalised matrix in front of and behind every sublayer. The output reads the plain mean of the four, where V4 has a gated one | `deepseek4::graph::sublayer`, shared; the mean in `graph.rs` |
| Linear layers (`attention.head_count_kv` 0) | Kimi's delta attention. Q, K and V each go through a causal depthwise convolution and a silu, Q and K are normed to length 1, and a gated delta net reads and writes a state a head. The decay is one a head and key channel: `kda.gate_lower_bound` times a sigmoid, or a softplus in a file without the key. The output is RMS-normed head by head under a sigmoid gate | `kda.rs`, over `frink_core::gdn`, whose decay may now be per channel |
| Latent attention (the other layers) | DeepSeek's multi-head latent attention without a rotation. A position is cached as one latent, both K and V; each query head is taken into the latent's space and its answer back out | `dsa.rs`, over the attention kernel the other indexed engines use |
| k-pool indexer | the sequence is cut into blocks of `attention.indexer.kpool` positions. A finished block has one key: channel by channel, its positions' index keys weighted by a softmax of a learned gate plus a bias for the place in the block. A token keeps the best `top_k / kpool` blocks and always reads the unfinished one it is in. The weight of each indexer head is the token's own. A layer whose `attention.indexer.types` is false reads what the last one with an indexer kept, over the linear layers between | `index.rs`, over `pooled_index.rs`, which Qwen4 shares |
| FFN | `leading_dense_block_count` dense SwiGLU layers, then routed experts under a sigmoid router with a selection bias, beside an ungated shared expert. The gate is clamped before the silu, with one limit for the routed experts and one for the rest | `deepseek4::moe`, shared |
| MTP | one block past the trunk, which the text graph does not run | `load.rs` |

**What carries over between batches**: a linear layer's convolution inputs
and delta state, a latent layer's latents, the finished blocks' keys, and the
index keys and gates of the unfinished one. The delta state cannot be
rewound, so the engine takes tokens in order and has no prefix reuse.

**Tokenizer and chat.** The converter writes the `glm4` pre-tokenizer, and
frink takes `glm5` for the same, as upstream does. llama.cpp ships no template
for this model at the pin: the one in the file is rendered, and tool calls and
thoughts are recognised by its text, as for every GLM.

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
- On the command line and the server: any `-ngl` above 0 and `-dev`,
  `--lora`, drafts, `--mmproj`, a `q8_0` cache or K and V of two types,
  RoPE overrides, and `FRINK_EXPERT_GATE_AHEAD=1`. One request at a time.

## Next

2. Metal: the stream mixing, the delta net with a decay per channel, the
   latent attention over chosen positions and the k-pool have no kernels.
3. The MTP block as a drafter, and images. Upstream's converter writes the
   vision tower as an mmproj (`conversion/qwen3vl.py`).

A real file is needed before a speed or a quality claim. `frink parity -m
<gguf> --dumper target/llama_logits` compares it with libllama.
