# Latent attention, with an indexer or without (`mla_dsa`)

Tracked in [#1152](https://github.com/antonellof/frink/issues/1152) and, for Kimi's
models, [#1159](https://github.com/antonellof/frink/issues/1159), and for MiniMax-M3
[#1212](https://github.com/antonellof/frink/issues/1212). Read
against `src/models/glm-dsa.cpp` (GLM-5.4 too), `src/models/deepseek32.cpp`,
`src/models/dots3note.cpp`, `src/models/mistral-large4.cpp`,
`src/models/glm5-next.cpp`, `src/models/kimi-linear.cpp`, `src/models/kimi-k3.cpp`,
`src/models/kimi-k31.cpp`, `src/models/bailingmoe3.cpp`,
`src/models/raon1-mini.cpp`, `src/models/xing4-0.cpp`, `src/models/hy-v4.cpp`,
`src/models/hy-v4-flash.cpp`, `src/models/minimax-m3.cpp` and `llama-graph.cpp` at the pin (`447c7e64`).

DeepSeek's sparse attention is multi-head latent attention whose tokens read
only the positions a small second attention, the lightning indexer, ranks
highest. `frink_models::mla_dsa` has it once. These models use it:

| Model | What is its own | State |
|---|---|---|
| GLM-5.3-Flash (`glm5-next`) | no rotation; keys that stand for blocks; its streams, delta attention and body ([`glm5-next.md`](glm5-next.md)) | CPU and Metal |
| GLM-5.2 (`glm-dsa`) | which layers have an indexer (`models/glm_dsa.rs`) | CPU and Metal |
| DeepSeek-V3.2 (`deepseek32`) | an indexer on every layer, whose heads rotate split halves where the attention's rotate neighbours; an epsilon of 1e-6 in the index key's LayerNorm; YaRN on both rotations and, squared, on the scores (`models/deepseek32.rs`) | CPU and Metal |
| dots3-note (`dots3note`, text) | layers that read a sliding window beside layers with an indexer, each kind with heads, widths and a rope base of its own; a norm of a row's rotated channels before the rotation; a sigmoid a head on its answer (`models/dots3note.rs`) | CPU and Metal |
| Mistral Large 4 (`mistral-large4`) | queries made without a latent of their own; a gain a head on them, and on the indexer's, that grows with the logarithm of the position; a norm of the indexer's input; layers that rotate nothing; layers that read an earlier layer's rows; learned divisors of the rotation, times YaRN's; a cap on the logits (`models/mistral_large4.rs`) | CPU and Metal |
| GLM-5.4 (`glm-loop`) | GLM-5.2 with a range of layers that runs twice ([below](#layers-that-run-twice); `looped.rs`, `models/glm_loop.rs`) | CPU and Metal |
| Kimi Linear (`kimi-linear`) | no indexer and no rotation; queries made without a latent of their own; delta attention on most layers ([below](#kimi-linear); `mixer.rs`, `models/kimi_linear.rs`) | CPU and Metal |
| Kimi K3 (`kimi-k3`) | Kimi Linear with attention over the residual, experts in a latent, SiTU, a sigmoid a channel on the attention's answer ([below](#kimi-k3); `residual.rs`, `models/kimi_k3.rs`) | CPU and Metal |
| Kimi K3.1 (`kimi-k31`) | Kimi K3 with an indexer whose keys and queries nothing rotates ([below](#kimi-k31); `models/kimi_k31.rs`) | CPU and Metal |
| Ling 3.0 (`bailingmoe3`, text) | no indexer; delta attention on most layers, each gate one matrix; a rotation, and a sigmoid a head, on the others; limits on the activations, layer by layer ([below](#ling-30); `models/bailingmoe3.rs`) | CPU and Metal |
| Raon-1 mini (`raon1`) | Kimi K3 without attention over the residual, on several residual streams; a write gate of its own in the delta attention; an epsilon of its own in the latents' norms ([below](#raon-1-mini); `streams.rs`, `models/raon1.rs`) | CPU and Metal |
| Xing 4.0 (`xing4_0`) | no indexer; a layout like DeepSeek-V3's, YaRN included, on DeepSeek-V4's four residual streams with the mix read the other way round; a softmax router when the file names none ([below](#xing-40); `streams.rs`, `models/xing4_0.rs`) | CPU and Metal |
| Hy4 (`hy_v4`) | an indexer whose keys and queries rotate their last channels, by an epsilon of the model's; attention sinks; a sigmoid a channel on the answer; streams that never mix, summed at the end by learned weights; a limit on the routed experts' activation, layer by layer ([below](#hy4); `streams.rs`, `models/hy_v4.rs`) | CPU and Metal |
| Hy4 Flash (`hy_v4_flash`) | Hy4 with layers that read a window, with heads and a rotation base of their own, beside layers whose indexer chooses blocks of positions; a norm after each attention and feed-forward; experts at a width of their own ([below](#hy4-flash); `index.rs`, `models/hy_v4_flash.rs`) | CPU and Metal |
| MiniMax-M3 (`minimax-m3`, text) | grouped-query attention in place of the latent one, whose K/V heads each choose blocks; gpt-oss's activation in every feed-forward ([below](#minimax-m3); `grouped.rs`, `models/minimax_m3.rs`) | CPU and Metal |

All but the first are one engine (`engine.rs`) and one header reader (`header.rs`).
llama.cpp also runs a DSpark draft for Mistral Large 4; frink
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

## Kimi Linear

A layer whose `attention.head_count_kv` is 0 is delta attention
(`frink_models::delta_attn`, shared with GLM-5.3-Flash;
`frink_metal::delta_attn`). Its state is a convolution's last inputs and a matrix a
head, as large after a thousand tokens as after one. Two things differ from
GLM-5.3-Flash's: the decay has no lower bound, and Q and K are brought to unit length
with the header's `attention.layer_norm_rms_epsilon` where the other has 1e-6.

The other layers are latent attention that reads every position. The last
`rope.dimension_count` channels of a head and of a row are cached beside the latent as
the rotated ones are elsewhere, but nothing rotates them. The experts' weights are
normed whatever `expert_weights_norm` says, as in llama.cpp's graph, and the
`rope.scaling` keys are not read.

## Kimi K3

Its layers are Kimi Linear's (`hybrid.rs`), and the file says which of the following it
has.

- **Attention over the residual** (`attn_res.block_size`, 0 for none; `residual.rs`,
  `frink_metal`'s `residual_mix`). Every `block_size` layers the residual is stored, and
  starts again from that layer's own attention answer. Before each attention, each
  feed-forward and the output, every token reads a sum of the stored states and the
  running one. The weights are a softmax of `sum(rms_norm(state) * score)`; the states
  are summed as they are, not normed. They are of one batch: nothing of them is kept.
- **Experts in a latent** (`expert_latent_length`; `routed_batch::Latent`, which Mistral
  5's experts have too). The router and the shared expert read the model's width. The
  experts read `ffn_routed_down`'s, and their sum goes through `ffn_routed_norm`, where
  there is one, and `ffn_routed_up`.
- **SiTU** for SwiGLU in every feed-forward: `b tanh(g/b) sigmoid(g) * l tanh(u/l)`.
- The sigmoid on what the latent attention answers is one a channel, not one a head, and
  the delta attention's output gate is one matrix, not two.
- The decay has a lower bound where `kda.gate_lower_bound` is set, and the experts'
  weights are normed where `expert_weights_norm` says so.

A Hugging Face directory of Kimi K3 does not come here. `frink run-kimi` and the server
read it with a loader of its own (`kimi_loader.rs`), which is not held to llama.cpp. That
there are two is a temporary exception to
[ADR 0004](../adr/0004-one-path-per-layer.md), open in
[#1159](https://github.com/antonellof/frink/issues/1159).

**BF16 matrices and MXFP4 experts in a batch on Metal** multiply on bfloat tiles, as in
ggml-metal ([#1160](https://github.com/antonellof/frink/issues/1160)); a plain MXFP4 matrix
on half ones, as there. The experts of `kimi_k3_mxfp4_tiny` are too narrow for the GEMM:
`kimi_linear_mxfp4_tiny` covers those.

**One batch of more than 8 tokens on Metal** was farther from libllama than its own last
bits move it, for two reasons
([#1177](https://github.com/antonellof/frink/issues/1177)):

- The router was multiplied in f32. ggml-metal multiplies it as any other matrix, on
  half tiles above 8 rows. Some graphs ask for `GGML_PREC_F32` on it with
  `ggml_prec_set_acc`, but that is the precision of the sum, which ggml-metal does not
  read; it reads only what `ggml_prec_set_src` writes. In libllama's log DeepSeek V4, V4.1
  and Inkling 2, whose graphs ask, run `kernel_mul_mm_f32_f32`.
- `attn_output` is 48 wide there, and a width that is not a multiple of 32 went row by
  row. ggml-metal's rule is `ne00 >= 32`, and it fills the last step with zeros.

| 32 steps after one batch of 12, worst KL, four prompts | before | now |
|---|---|---|
| without tensor units | 2.6e-3 to 3.4e-3 on three, 0.25 on the fourth | 1.3e-6 to 2.0e-5 on three, 0.25 on the fourth |
| with them | 6.1e-5 to 4.5e-4 | 3.6e-6 to 2.6e-5 |

The fourth prompt is a tie without tensor units: at its fifth step the last bit of the
weights alone changes libllama's own answer in 5 of 64 trials, by as much as Frink is off.
Such a near tie can fall the other way after a change that brings the numbers closer. With
230 tokens in one batch that happens on Kimi K3.1's file.

## Kimi K3.1

Kimi K3 with an indexer on its latent attention; the other layers are as they were.

- The index queries are made of the query latent, so a file whose latent layers have
  none is refused. Neither they nor the index keys are rotated, by a rope or by the
  Walsh-Hadamard matrix, and `attention.indexer.key_length` may be any width.
- The epsilon of the index key's LayerNorm is `attention.layer_norm_epsilon`, 1e-5
  without the key.
- `attention.indexer.types` says which layers have an indexer, all of them without the
  key. What it says of a delta layer is not read. A latent layer without one reads what
  the latent layer before it kept, across the delta layers between them. The converter
  writes an indexer for every latent layer.

A Hugging Face directory of Kimi K3.1 is refused by name.

**Test files.** Nothing gives a position to a first layer that is latent attention, so
its index gives a token the same key wherever it stands, and equal tokens tie on the
cut. The checked-in files begin with a delta layer, as Kimi's own do, and have twelve
index heads in pairs of opposite weights, so no choice ties at a score of 0
([ties](#on-metal)).

## Ling 3.0

Kimi's delta attention where `attention.head_count_kv` is 0, latent attention elsewhere,
and routed experts beside a shared one.

- Of a delta layer, the decay gate (`ssm_f_a`) and the output gate (`ssm_g_a`) are one
  matrix each. `ssm_a` is stored positive, where Kimi's files have it negative; the
  loader turns the sign. The decay always has a lower bound, `kda.gate_lower_bound`.
- The latent layers rotate neighbours, and each head of the answer goes through a
  sigmoid of the layer's input (`attn_gate`). Their queries come from a latent where
  `attention.q_lora_rank` is not 0.
- `swiglu_clamp_exp` limits a layer's routed experts, `swiglu_clamp_shexp` its shared
  expert or, in a dense layer, the feed-forward. The gate is bounded behind the SiLU, not
  in front of it as in DeepSeek-V4; 0 is no limit.
- The shared expert is `expert_shared_feed_forward_length` wide, or without the key as
  many routed experts' widths as there are shared experts. A file without an output
  matrix uses the embedding's.

The MTP blocks after the trunk are skipped, as in a plain llama.cpp run. Refused by name:
drafting with them, the vision variant (`rope.dimension_sections`), YaRN, and
`kda.safe_gate` false, on which llama.cpp aborts.

## Raon-1 mini

Kimi K3's layers without attention over the residual and without a latent for the experts.
The residual is `hyper_connection.count` streams instead, 2 to 8.

- Before every block a matrix (`hc_attn_fn`, `hc_ffn_fn`) reads all of a token's streams at
  once, divided by their root mean square, and gives three things: how much of each stream
  the block reads, how much of its answer each stream gets (up to
  `hyper_connection.magnitude`), and a matrix that mixes the streams. That matrix is
  `(I + 1/n) / 2` plus a term in the Helmert basis, shrunk until no weight is negative, and
  only a part of it is applied, by one learned number a block. The output norm reads the
  mean of the streams.
- A head of the delta attention writes by another gate than it erases by: `ssm_rda` is added
  to `ssm_beta` before the sigmoid. Without `kda.gate_lower_bound` the decay has its rate
  inside the softplus. The unit norm of Q and K has its epsilon as a floor, where the other
  graphs add it under the root.
- The norms of the latents have an epsilon of their own
  (`attention.latent_norm_rms_epsilon`), and each channel of the latent attention's answer
  goes through a sigmoid of the layer's input.
- The experts' weights are divided by their sum plus 1e-20. `expert_shared_count` 0 is a
  layer without a shared expert.

Refused by name, as llama.cpp does: another convolution than 4 wide, a delta head other
than 16, 32, 64 or 128 wide, and an `attention.value_length` that is not the width of the
latents.

On Metal the streams stay on the device and every number of them runs there. ggml-metal
writes back to four streams only (`DSV4_HC_POST`), so on the test file with three, libllama
did that one step on its CPU; with four, all of a layer ran on its GPU.

## Xing 4.0

DeepSeek-V3's layers, without an indexer, on four residual streams.

- Before every block a matrix (`hc_attn_fn`, `hc_ffn_fn`) reads all of a token's streams,
  divided by their root mean square, as in Raon-1 mini, but makes DeepSeek-V4's three
  things of it: four gates to read by, four to write by, and a mix of the streams that is a
  softmax and `hyper_connection.sinkhorn_iterations` of normalisation.
- Two things differ from DeepSeek-V4. A gate to read by has no epsilon added, and the
  mix's numbers come one stream of the result after another, where DeepSeek-V4's come one
  stream of the source after another. The output norm reads the mean of the streams.
- `expert_gating_func` absent, or 0, is a softmax. A file without `output` reads the
  embedding for it.

**llama.cpp has two graphs of the mix, and they are not one function.** The one with the
fused op (`ggml_dsv4_hc_comb`) takes its numbers as they are and adds the epsilon after
the softmax. The one without it first cuts them to 30 on either side, as the comment there
says the original does, and adds nothing. Frink computes the fused one, which llama.cpp
builds by default. No flag of llama.cpp chooses: it turns the fused op off by itself when
the op would run on another device than its layer (`resolve_fused_ops` in
`llama-context.cpp`), and its log says which it took. In the log of every golden here it
was the fused one, on the CPU and on Metal. The test file has numbers of 38 and 45 in one
mix, so the other graph would show.

Refused by name: a stream count other than 4, as llama.cpp does; `ffn_gate_up_exps`, the
experts' two matrices in one, which llama.cpp reads; a file with the draft block alone.
Drafting with the MTP block, which llama.cpp has, is an open point of
[#1159](https://github.com/antonellof/frink/issues/1159).

On Metal the streams stay on the device and every number of them runs there, by
DeepSeek-V4's kernels; so did libllama's.

The chat template is the file's own. llama.cpp has no built-in one by this model's name.

## Hy4

GLM-5.2's attention and choice of positions, on residual streams of another kind.

- **The streams never mix.** Before every block a matrix (`hc_attn_fn`, `hc_ffn_fn`) reads
  all of a token's streams, divided by their root mean square, and gives a gate to read each
  one by and a gate to write each one by. The block's answer is added to every stream,
  times its gate, and no stream reads another. There may be any number of them. The gates
  to write by are multiplied by `hyper_connection.magnitude`, and both kinds have
  `hyper_connection.epsilon` added. After the last layer `output_hc_*` gives one gate a
  stream, and the output norm reads the sum: DeepSeek-V4's head, whose function it is.
- **The indexer** rotates the last `rope.dimension_count` channels of a head, where the
  other models rotate the first, takes the model's RMS epsilon for its LayerNorm and has no
  Walsh-Hadamard rotation. `indexer.types` says which layers have one, and
  `indexer.top_k` of 0 that none has.
- **Sinks.** `attn_sinks` is one score a head that takes part in the softmax and gives no
  value, as in gpt-oss and DeepSeek-V4, whose path it takes on the CPU and on Metal.
- `swiglu_clamp_exp` limits the routed experts' gate before its SiLU, layer by layer, and
  0 is no limit. llama.cpp does not read `swiglu_clamp_shexp` for this model,
  so it does nothing here either.

Refused by name: a first layer without an indexer when others have one, and indexer tensors
on a layer that `indexer.types` gives none; a rotation as wide as an index head; YaRN,
since llama.cpp's graph leaves its scale out of the scores; `expert_gating_func` absent or
0, where llama.cpp aborts; experts whose width differs by layer. The converter does not
write the MTP block.

On Metal every number runs on the device, as in libllama.

The chat template is the file's own. llama.cpp has no built-in one by this model's name, and
its detection knows two of Hunyuan's templates by their markers, not this model's.

## Hy4 Flash

Hy4, with two kinds of layer over one latent geometry.

- **A layer with a window** (`sliding_window_pattern`) reads the last `sliding_window`
  positions, has a number of heads of its own and turns by `rope.freq_base_swa`. A file must
  have such a layer and one with an indexer: llama.cpp throws without.
- **A layer with an indexer** chooses blocks of `indexer.kpool` positions. Each position's key
  is normed by its root mean square, a matrix gives the value it adds to its block and
  another a gate a channel, to which the place in the block adds its own bias. The gates are a
  softmax over the block's members. The sum is normed again, and its last channels turn by
  the block's *first* position.
- **A token does not score the block it is in**, not even one that it finishes: it reads that
  block whatever the scores say. GLM-5.3-Flash and Qwen4 score a block from its last token
  on. `indexer.top_k` counts positions, the token's own block among them, so
  `top_k / kpool - 1` blocks are chosen. Which rule holds is a parameter of the one pooled
  index (`pooled_index::Own`, and `own_read` in the Metal kernels).
- **The pooled keys are f32** on both sides, where the other models' are halves: llama.cpp
  caches the positions' values and gates and pools them again in every batch. Frink keeps the
  finished blocks' keys. ggml-metal rounds them to half as it scores, and so does Frink there.
- A norm follows every attention and feed-forward (`post_attention_norm`, `post_ffw_norm`),
  before the streams take the answer. With `expert_latent_length` the routed experts work at
  that width, as in Kimi K3. `swiglu_clamp_exp` limits them as in Hy4.

`rope.dimension_sections` splits the rotation between the axes of an image. The graph gives a
text token the same position on all four of them, so for text the key changes nothing: a
fixture with it and with an MTP block gives the file's without. The MTP block is skipped.

**Engram** (`engram.rs`, shared with DeepSeek-V4.1): on the layers of
`ple.layers`, hashes of the last 2 to `ple.ngram_size` tokens name rows of a table that stays
on disk. What they hold is added to the streams before the layer's attention reads them. It
differs from DeepSeek-V4.1's in this:

- A token without an id in the hashed vocabulary hashes as the pad token, and the older ones
  of its n-gram keep theirs; in DeepSeek-V4.1 they become pad tokens too.
- Such a token adds nothing when it is the current one. The comment in `hy-v4-flash.cpp` says
  that only an embedding position does not; the code masks a token that `engram.token_map`
  sends to -1 as well, and Frink follows the code.
- Each row is normed and weighted a channel, the projection has a bias, the value is normed,
  and every channel of a stream has a gate of its own beside the stream's. The norms' epsilon
  is `FLT_EPSILON`, not the file's.
- The multipliers have no limit in number. DeepSeek-V4.1 has room for 8.

A sequence keeps the last `ple.ngram_size - 1` tokens for the next hash and cannot be cut back:
what would serve a prefix cache or drafts has to restore them (`engram::History`).

Refused by name: an image, whose encoder Frink does not have; `kpool_select_tail` other than
true, with which a token would not read itself; and what Hy4 refuses.

On Metal every number runs on the device, as in libllama. Of Engram the host hashes the tokens
and reads the table's rows, and uploads them; the rest is in the batch's command buffer
(`frink_metal::engram`).

The chat template is the file's own, as for Hy4.

## MiniMax-M3

Not latent attention but ordinary grouped-query attention, with a norm a head on Q and K and
a rotation of the first channels, on this engine's blocks, experts and cache
(`grouped.rs`). What is its own is which positions a token reads (MiniMax Sparse Attention):

- Each position has one index key, and each K/V head a query, both normed and rotated as Q
  and K are. The query heads of one K/V head share its choice, so there is an indexer head for
  each K/V head, and a file with another number is refused, where llama.cpp asserts.
- History is cut into blocks of `indexer.block_size` positions. A block scores the best product
  of the query with a key of its positions that the token sees. A block is scored before it is
  full.
- A token reads the best `indexer.top_k` blocks. The last `indexer.local_blocks` are always
  among them: 1e30 is added to their scores. With `top_k` below `local_blocks` the blocks that
  tie would decide what is read, and the file is refused by name.
- `indexer.types` says which layers choose. Without it they are the routed ones, and the dense
  ones that have the tensors. The others read everything.

**How a batch reads.** One token gathers the rows of its blocks side by side, in the order
`ggml_top_k` gives them, and attends over those. Several tokens attend over the whole history
under a mask a K/V head, by the tiled kernel from 64 tokens on. All three are held to libggml's
bits on Apple silicon (`tools/ggml_msa_vectors.c`). These layers hand flash attention K and V
as the cache holds them: an f32 cache is not cast to f16 there, as it is everywhere else
(`AttnGraph::FlashAsStored`).

**Without flash attention** (`--flash-attn off`) every layer reads the whole history, as in
llama.cpp, which warns that the answers may be worse. `frink` and `frink-server` print the same.
llama.cpp also falls back to that with several sequences in one unified cache. Frink keeps a
cache a sequence and always chooses.

**Near-ties.** Where the last block kept and the first left out score almost the same, a
rounding chooses. Over the goldens' steps the smallest distance between the two is 1.2e-3 in the
F32 file and 5.1e-3 in the Q8_0 one, measured in Frink on libllama's tokens, and libllama keeps
its choices when the last bit of every weight moves.

Refused by name: images, a draft model, heads or expert widths that differ between layers, and a
rope scaling, which no converter writes.

**On Metal** every layer runs on the GPU (`frink_metal::grouped_attn`), with an f16 cache and
flash attention. Over an f32 cache it runs on the host, and says so; without flash attention it is
refused off the CPU, as every model is.

- The index keys are kept as f16, as ggml's cache has them. The product of queries and keys is
  asked for in f32 by `ggml_prec_set_acc`, which ggml-metal does not read: it multiplies there
  as it does any two matrices, on half tiles past 8 rows (a row is one K/V head's query of one
  token), and so does Frink.
- ggml-metal sorts up to 128 blocks with its bitonic kernel and takes the best of more with its
  radix select, and the two order equal scores differently. Here the only equal scores are the
  1e30 of the last blocks, which are all kept, so neither order changes what is read. Frink
  gives the blocks in ascending order.
- A choice flips on a last bit where two blocks score almost the same, and a wide batch has
  many choices: of 61 pairs of a file and a prompt that libllama's Metal was asked about, it kept
  its own answer on two when the last bit of every F32 weight moved. Those are the goldens
  (`scripts/make_minimax_m3_fixture.py`).
- Under a mask a K/V head, attention runs Frink's own kernel, as Qwen4's and GLM-5.3-Flash's
  blocks do, where ggml-metal has its flash kernels. Layers that read everything take the
  kernel any model's attention takes.

The chat template is found as in llama.cpp, whose parser for MiniMax-M3 the server has.

## Layers that run twice

GLM-5.4 runs the layers from `loop.start` to `loop.end` twice in a row, with the same
weights (`glm-dsa.cpp:351-625`).

- The first pass is an ordinary one.
- On the second, a layer stores rows of its own. A token reads them through a window of
  `attention.sliding_window` positions, together with the first pass' rows at the
  positions that layer read the first time, under one softmax. No indexer runs again, so
  a layer after the range that has none reads what the range's last indexer chose.
- Each pass has a gate, one number a token: the sigmoid of `loop_gate_0` or `_1` on the
  RMS-normed row the pass began with. The pass ends at what it began with plus that part of
  the change it made.

The cache has one more set of rows for each layer of the range, without index keys. On
Metal the second attention is the kernel DeepSeek-V4 has for a second bank of rows, and
each layer of the range keeps its choice in a buffer of its own until the second pass.

## On Metal

`-ngl all` runs a request whole on the GPU (`frink_metal::mla_dsa`): a batch of
up to 512 tokens, or one token, is one command buffer and one wait. The rows and
the index keys stay on the device between batches, a set a sequence. The
attention is `frink_metal::latent_attn`, the same for every model: a row is
bound as K and as V, the attention kernel answers in the row's whole width, and
the rotated channels of the answer are dropped before `attn_v_b`. The choice is
`block_index.rs`'s with blocks of one position.

On the host: the tokens' embedding rows, the hashes and table rows of Engram, and sampling.

A model on `engine.rs` that cannot run whole runs on the host, and its products
of quantized matrices go to the device; those of F32 and BF16 ones stay on the
host. The run says so once on stderr, with the reason:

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
- `tests/glm_loop_graphs.rs`: the same of `glm_loop_tiny`, six layers of which the third
  and fourth run twice under a window of 5, and of a file with a tied head and no
  `exp_probs_b`; and each part of the loop taken out, which moves the answer by 6
  logits or more. On Metal `tests/mla_dsa_metal.rs` holds it, with the attention and
  the indexer on the GPU in libllama too.
- `tests/kimi_linear_graphs.rs`: the same of three files, with a latent layer first, a
  softmax router and no experts among them; a prompt cut in three ways; and each form of
  its own taken out, which moves the answer by 1.5 logits or more.
  `kimi_linear_int_dot.rs` is a Q8_0 file on the integer kernels, equal to libllama's
  answer to the last printed digit, and `kimi_linear_metal.rs` is Metal.
- `tests/kimi_k3_graphs.rs`: the same of three files, one without attention over the
  residual and a latent, one without anything a file may leave out; and each form of its
  own taken out, which moves the answer by 17 logits or more. `kimi_k3_int_dot.rs` is the
  file with the converter's types, equal to libllama's answer to the last printed digit,
  and `kimi_k3_metal.rs` is Metal.
- `models/kimi_linear.rs`, `models/kimi_k3.rs`, `models/glm_dsa.rs`, `models/deepseek32.rs`, `models/dots3note.rs`,
  `models/mistral_large4.rs`, `models/glm_loop.rs`: the headers' refusals.
- `tests/device_flags.rs` of the CLI: the cache types, the offload and the two
  notes.
- `frink parity` on every fixture, and on `glm_dsa_topk_tiny`,
  `deepseek32_tiny`, `dots3note_tiny`, `mistral_large4_tiny` and `glm_loop_tiny` at 100
  tokens.

**How close it is**, as the worst distance of a logit on an M5 Max:

| Golden (`glm_dsa_topk`) | Cache | CPU | Metal |
|---|---|---|---|
| 6 tokens, 32 steps | f32, no flash attention | 6.3e-6 | |
| 230 tokens, 32 steps | f32, no flash attention | 6.2e-6 | |
| 6 tokens, 32 steps | f16, flash attention | 5.2e-6 | 5.8e-6 |
| 230 tokens, 32 steps | f16, flash attention | 1.2e-4 | 1.5e-4 |

| Golden (`deepseek32`) | Cache | CPU | Metal |
|---|---|---|---|
| 6 tokens, 32 steps | f32, no flash attention | 5.8e-6 | |
| 230 tokens, 32 steps | f32, no flash attention | 6.3e-6 | |
| 6 tokens, 32 steps | f16, flash attention | 6.3e-6 | 4.0e-6 |
| 230 tokens, 32 steps | f16, flash attention | 5.7e-5 | 4.4e-5 |

| Golden (`dots3note`) | Cache | CPU | Metal |
|---|---|---|---|
| 6 tokens, 32 steps | f32, no flash attention | 2.1e-6 | |
| 230 tokens, 32 steps | f32, no flash attention | 4.9e-6 | |
| 6 tokens, 32 steps | f16, flash attention | 1.6e-5 | 1.2e-5 |
| 230 tokens, 32 steps | f16, flash attention | 5.1e-5 | 2.0e-5 |

| Golden (`mistral_large4`) | Cache | CPU | Metal |
|---|---|---|---|
| 6 tokens, 32 steps | f32, no flash attention | 1.2e-5 | |
| 230 tokens, 32 steps | f32, no flash attention | 1.2e-5 | |
| 6 tokens, 32 steps | f16, flash attention | 8.2e-6 | 8.9e-5 |
| 230 tokens, 32 steps | f16, flash attention | 1.0e-4 | 3.1e-4 |

| Golden (`mistral_large4_wide`) | Cache | CPU | Metal |
|---|---|---|---|
| 60 tokens, 32 steps | f32, no flash attention | 2.4e-5 | |
| 60 tokens, 32 steps | f16, flash attention | no golden | 2.4e-3 |

| Golden (`glm_loop`) | Cache | CPU | Metal |
|---|---|---|---|
| 6 tokens, 32 steps | f32, no flash attention | 7.0e-6 | |
| 230 tokens, 32 steps | f32, no flash attention | 6.2e-6 | |
| 6 tokens, 32 steps | f16, flash attention | 2.7e-5 | 3.4e-4 |
| 230 tokens, 32 steps | f16, flash attention | 2.7e-4 | 6.2e-4 |

| Golden | Cache | CPU | Metal |
|---|---|---|---|
| `kimi_linear`, 6 and 230 tokens | f32, no flash attention | 5.2e-5, 3.0e-5 | |
| `kimi_linear_open`, 6 and 230 tokens | f32, no flash attention | 3.3e-5, 5.2e-5 | |
| `kimi_linear`, 6 and 230 tokens | f16, flash attention | 3.9e-4, 4.7e-4 | 5.2e-4, 6.7e-4 |
| `kimi_linear_open`, 6 and 230 tokens | f16, flash attention | 4.0e-4, 6.7e-4 | 6.4e-4, 7.7e-4 |
| `kimi_linear`, 20 tokens in one batch | f16, flash attention | | 2.8e-3 with tensor units, 2.6e-3 without |
| `kimi_linear_q8`, 6 tokens | f32 without flash attention on the CPU, f16 with it on Metal | 0 | 1.2e-3 |
| `kimi_k3`, 6 and 230 tokens | f32, no flash attention | 9.7e-5, 1.1e-4 | |
| `kimi_k3_open`, 6 and 230 tokens | f32, no flash attention | 4.8e-4, 1.2e-3 | |
| `kimi_k3_flat`, 6 and 230 tokens | f32, no flash attention | 5.4e-5, 4.8e-5 | |
| `kimi_k3`, 6 and 230 tokens | f16, flash attention | 2.4e-3, 6.7e-3 | 4.6e-3, 6.4e-3 |
| `kimi_k3_open`, 6 and 230 tokens on the CPU, 12 and 30 on Metal | f16, flash attention | 7.9e-3, 6.1e-3 | 3.7e-4, 9.9e-4 |
| `kimi_k3_flat`, 6 and 230 tokens | f16, flash attention | | 4.5e-3, 2.3e-3 |
| `kimi_k3`, 12 tokens in one batch | f16, flash attention | | 7.3e-3 with tensor units, 3.7e-3 without |
| `kimi_k3`, 230 tokens in one batch, Frink's GEMM over f32 tiles | f16, flash attention | | 8.1e-3 |
| `kimi_k3_mxfp4`, 6 tokens | f32 without flash attention on the CPU, f16 with it on Metal | 0 | 5.2e-3 |
| `kimi_k31`, 6 and 230 tokens | f32, no flash attention | 1.2e-4, 1.3e-4 | |
| `kimi_k31_shared`, 6 and 230 tokens | f32, no flash attention | 2.3e-4, 2.0e-4 | |
| `kimi_k31`, 6 and 230 tokens | f16, flash attention | 8.7e-4, 4.3e-3 | 2.3e-3, 3.9e-3 |
| `kimi_k31_shared`, 6 and 230 tokens | f16, flash attention | 7.7e-3, 2.2e-3 | 5.5e-3, 5.6e-3 |
| `kimi_k31` and `_shared`, 230 tokens in one batch, Frink's GEMM over f32 tiles | f16, flash attention | | 4.2e-3, 4.9e-3 |
| `kimi_k31_mxfp4`, 6 tokens | f32 without flash attention on the CPU, f16 with it on Metal | 0 | 1.9e-2 |
| `bailingmoe3`, 6 and 230 tokens | f32, no flash attention | 9.9e-5, 1.1e-4 | |
| `bailingmoe3_open`, 6 and 230 tokens | f32, no flash attention | 5.5e-5, 8.7e-5 | |
| `bailingmoe3`, 6 and 230 tokens | f16, flash attention | 2.0e-4, 5.8e-3 | 4.2e-3, 1.7e-3 |
| `bailingmoe3_open`, 6 and 230 tokens on the CPU, 6 and 30 on Metal | f16, flash attention | 2.6e-4, 1.0e-3 | 4.7e-4, 6.7e-3 |
| `bailingmoe3`, 20 tokens in one batch | f16, flash attention | | 3.1e-3 with tensor units, 6.0e-3 without |
| `bailingmoe3` and `_open`, 230 and 30 tokens in one batch, Frink's GEMM over f32 tiles | f16, flash attention | | 5.7e-3, 6.9e-3 |
| all three, 40 prompts of 48 in one batch against Frink's own sevens, f32 tiles | f16, flash attention | | 7.8e-3 |
| `bailingmoe3_q8`, 6 tokens | f32 without flash attention on the CPU, f16 with it on Metal | 0 | 4.6e-3 |
| `raon1`, 6 and 230 tokens | f32, no flash attention | 7.5e-5, 9.8e-5 | |
| `raon1_open`, 6 and 230 tokens | f32, no flash attention | 4.4e-5, 3.8e-5 | |
| `raon1`, 6 and 230 tokens | f16, flash attention | 9.0e-4, 1.3e-3 | 2.0e-3, 5.3e-3 |
| `raon1_open`, 6 and 230 tokens | f16, flash attention | 2.8e-3, 3.0e-3 | 4.0e-3, 4.6e-3 |
| `raon1`, 20 tokens in one batch | f16, flash attention | | 1.2e-2 with tensor units, 1.3e-2 without |
| `raon1_open`, 20 tokens in one batch | f16, flash attention | | 9.0e-3 with tensor units, 5.3e-3 without |
| `raon1` and `_open`, 230 tokens in one batch, Frink's GEMM over f32 tiles | f16, flash attention | | 1.8e-3, 4.8e-3 |
| all three, 40 prompts of 48 in one batch against Frink's own sevens, f32 tiles | f16, flash attention | | 1.3e-2 |
| `raon1_q8`, 6 tokens | f32 without flash attention on the CPU, f16 with it on Metal | 0 | 4.5e-3 |
| `xing4_0`, 6 and 230 tokens | f32, no flash attention | 7.7e-5, 1.8e-4 | |
| `xing4_0_tied`, 6 and 230 tokens | f32, no flash attention | 1.5e-4, 1.9e-4 | |
| `xing4_0`, 6 and 230 tokens | f16, flash attention | 3.3e-3, 1.8e-3 | 1.6e-3, 5.2e-3 |
| `xing4_0_tied`, 6 and 230 tokens | f16, flash attention | 1.3e-3, 2.7e-3 | 3.7e-3, 8.8e-3 |
| `xing4_0`, 20 tokens in one batch | f16, flash attention | | 1.5e-2 with tensor units, 7.3e-3 without |
| `xing4_0_tied`, 20 tokens in one batch | f16, flash attention | | 1.1e-2 with tensor units, 6.7e-3 without |
| `xing4_0` and `_tied`, 230 tokens in one batch, Frink's GEMM over f32 tiles | f16, flash attention | | 5.0e-3, 7.0e-3 |
| all three, 40 prompts of 48 in one batch against Frink's own sevens, f32 tiles | f16, flash attention | | 1.7e-2 |
| `xing4_0_q8`, 6 tokens | f32 without flash attention on the CPU, f16 with it on Metal | 0 | 7.9e-3 |
| `hy_v4`, 6 and 230 tokens | f32, no flash attention | 3.2e-5, 3.0e-5 | |
| `hy_v4_full`, 6 and 230 tokens | f32, no flash attention | 3.6e-5, 5.0e-5 | |
| `hy_v4`, 6 and 230 tokens | f16, flash attention | 4.7e-4, 8.2e-4 | 3.8e-3, 1.0e-2 |
| `hy_v4_full`, 6 and 230 tokens | f16, flash attention | 4.1e-3, 2.3e-3 | 4.8e-3, 7.1e-3 |
| `hy_v4`, 20 tokens in one batch | f16, flash attention | | 4.4e-3 with tensor units, 2.8e-3 without |
| `hy_v4_full`, 20 tokens in one batch | f16, flash attention | | 1.3e-2 with tensor units, 9.3e-3 without |
| `hy_v4` and `_full`, 230 tokens in one batch, Frink's GEMM over f32 tiles | f16, flash attention | | 5.3e-3, 4.5e-3 |
| all three, 40 prompts of 48 in one batch against Frink's own sevens, f32 tiles | f16, flash attention | | 4.9e-3 |
| `hy_v4_q8`, 6 tokens | f32 without flash attention on the CPU, f16 with it on Metal | 0 | 4.1e-3 |
| `hy_v4_flash`, 6 and 230 tokens | f32, no flash attention | 1.9e-5, 1.7e-5 | |
| `hy_v4_flash_plain`, 6 and 230 tokens | f32, no flash attention | 1.8e-5, 2.3e-5 | |
| `hy_v4_flash_vl`, 230 tokens | f32, no flash attention | 1.6e-5 | |
| `hy_v4_flash`, 6 and 230 tokens | f16, flash attention | 6.6e-5, 1.6e-3 | 3.9e-3, 3.3e-3 |
| `hy_v4_flash_plain`, 6 and 230 tokens | f16, flash attention | 2.9e-3, 1.9e-3 | 1.0e-2, 9.8e-3 |
| `hy_v4_flash`, 20 tokens in one batch | f16, flash attention | | 1.3e-3 with tensor units, 3.8e-3 without |
| `hy_v4_flash_plain`, 20 tokens in one batch | f16, flash attention | | 6.0e-3 with tensor units, 1.1e-2 without |
| `hy_v4_flash` and `_plain`, 230 tokens in one batch, Frink's GEMM over f32 tiles | f16, flash attention | | 2.0e-3, 9.3e-3 |
| `hy_v4_flash`, `_plain` and `_q8`, 40 prompts of 48 in one batch against Frink's own sevens, f32 tiles | f16, flash attention | | 4.7e-3 |
| `hy_v4_flash_q8`, 6 tokens | f32 without flash attention on the CPU, f16 with it on Metal | 0 | 2.9e-3 |
| `hy_v4_flash_engram`, 6 and 230 tokens | f32, no flash attention | 1.1e-5, 2.1e-5 | |
| `hy_v4_flash_engram`, 6 and 230 tokens | f16, flash attention | 1.6e-3, 9.4e-4 | 1.4e-3, 2.7e-3 |
| `hy_v4_flash_engram`, 20 tokens in one batch | f16, flash attention | | 8.1e-3 with tensor units, 4.5e-3 without |
| `hy_v4_flash_engram`, 230 tokens in one batch, Frink's GEMM over f32 tiles | f16, flash attention | | 2.1e-3 |
| `hy_v4_flash_engram_q8`, 6 tokens | f32 without flash attention on the CPU, f16 with it on Metal | 0 | 4.4e-3 |
| `minimax_m3`, 6 and 230 tokens | f32, no flash attention | 7.6e-6, 8.2e-6 | |
| `minimax_m3`, 6 and 230 tokens | f32, flash attention | 1.8e-4, 2.6e-5 | |
| `minimax_m3`, 6 and 230 tokens | f16, flash attention | 1.4e-3, 7.8e-4 | |
| `minimax_m3`, 230 tokens in batches of 100, 1, 40 and 89 | f32 and f16, flash attention | 2.6e-5, 7.7e-4 | |
| `minimax_m3_q8`, 20 tokens | f16, flash attention | 0 | |
| `minimax_m3_wide`, 12, 20, 40, 230 and 600 tokens in one batch (600 in two ubatches) | f16, flash attention | | 4.1e-3 with tensor units, 4.7e-3 without |
| `minimax_m3_wide_q8`, the same | f16, flash attention | | 5.5e-3 with tensor units, 5.1e-3 without |
| `minimax_m3_wide` and `_wide_q8`, 230 tokens in one batch, Frink's GEMM over f32 tiles | f16, flash attention | | 2.3e-3, 2.1e-3 |

**A matrix a head in a wide batch.** `attn_k_b` and `attn_v_b` go through the routed
experts' Metal kernel here (`frink_metal::by_head`), and through the plain one in
ggml-metal. With tensor units those round differently: the experts' takes the activations
as half, the plain one as they are and with relaxed precision. Frink had the experts'
rounding for both until Hy4's file showed it (1.4e-1 at one step, 4.4e-3 since; Xing 4.0
went from 3.6e-2 to 1.5e-2). The
product by head has kernel entries of its own now, made from the plain product's, and a
test holds the two to the same bits.

Both Kimis' files have rows and heads that ggml-metal has kernels for, so in libllama's
Metal build all of a layer ran on the GPU.
libllama itself moves by up to 1.6e-4 (f32) and 1.6e-2 (f16 on Metal) on the Kimis'
files, by up to 4.0e-4 and 2.0e-2 on Xing's, by up to 1.9e-4 and 1.1e-2 on Hy4's, and by up to 1.1e-4 and 1.2e-2 on Hy4 Flash's, when the last bit of every weight does,
which is where the tests' limits come from. Kimi K3's
files amplify rounding more.
A prompt of 20 tokens in one batch moves it further, because the GEMM rounds both operands to
half. With Engram the worst of 64 copies is at 3.8e-2 with tensor units and 3.5e-2 without, the
median copy at 2.5e-2 and 2.0e-2, and no copy changes a token. That test's limit, 7.0e-2, is
twice the 3.5e-2.

**On the host with its products on Metal** (`--ctk f32 --ctv f32`, and whatever else keeps a
model off the device run), a Q8_0 file is further from libllama's Metal than twice libllama's
own spread: 1.2e-2 at the worst step of `hy_v4_flash_q8`, and 2.7e-2 with Engram on another
prompt. The cause is where the attention runs, not Frink (#1201). libllama's Metal with flash
attention alone left to its CPU (`tools/oracle/host_ops.patch`) is as far from itself, at the
prompt's row, the median, the second worst and the worst step:

| file | Frink | libllama, attention on its CPU | and all but products and cache | the same, attention on the GPU |
|---|---|---|---|---|
| `hy_v4_flash_q8` | 4.0e-3, 5.6e-3, 1.1e-2, 1.2e-2 | 4.0e-3, 5.4e-3, 1.1e-2, 1.2e-2 | 4.0e-3, 5.5e-3, 1.1e-2, 1.2e-2 | 3.8e-6, 8.3e-4, 5.2e-3, 5.3e-3 |
| `hy_v4_flash_engram_q8` | 3.0e-3, 5.9e-3, 1.3e-2, 2.7e-2 | 3.0e-3, 5.8e-3, 1.3e-2, 2.7e-2 | 3.0e-3, 5.8e-3, 1.3e-2, 2.7e-2 | 6.5e-4, 5.5e-5, 4.2e-3, 5.1e-3 |

The tokens are the same throughout. The cache's type is not it: on both files libllama whole on
Metal gives the same bits over f32 rows as over f16 ones.

**Prompts for these files' Metal goldens** are chosen by libllama alone
(`tools/oracle/prompt_margin.py`): one is taken when batches of 1 to 8, the GPU's tensor
units, the last bit of every weight and, for an F32 file, libllama's CPU all leave its
answer alone. On others two experts or positions are so close that another GPU may choose
the other one. The first two checks alone passed prompts that the last one failed.

The Metal column is against libllama's Metal build, the CPU column against its CPU.
**In that Metal build the indexer of these files ran on the CPU, and their attention on the
GPU as plain products and a softmax** (flash attention on auto turns itself off there, #1217),
in all but `mistral_large4_wide_tiny`'s and `glm_loop_tiny`'s
(`GGML_SCHED_DEBUG=2` shows it): ggml-metal has flash attention for rows of 32, 40,
48, 64 and some wider ones, and the indexer for keys of 128, and the files' rows are
narrower and their keys 64. Frink runs both on the GPU. So these goldens hold frink's
GPU indexer to ggml's CPU one, and its flash form to ggml-metal's plain products.
In `glm_dsa_topk`'s last row libllama's CPU parts from itself by 1.2e-4 when only the cut of the
prompt changes. On Metal the long prompt is held in batches of up to 8: a wider
one takes ggml-metal's GEMM, whose half-precision rounding makes libllama's
Metal choose other positions than its CPU on this fixture.

**Limits on auto** (#1217), fixed by libllama alone before Frink was compared with these
answers. Fifteen goldens, of the five files above and of MiniMax-01 (two files) and GroveMoE, were recorded with
flash attention forced, and were measured on auto with the prompts they have. 64 copies of each file, the last bit of
every F32 weight moved, keep every token on auto. How far they are from the answer:

| golden | prompt's row | median row | any row | limit |
|---|---|---|---|---|
| `minimax_01_metal` | 6.2e-02 | 1.4e-02 | 1.8e-01 | 6.2e-2 and 1.4e-2 |
| `minimax_01_metal_simd` | 4.8e-02 | 2.0e-02 | 9.3e-02 | 4.8e-2 and 1.9e-2 |
| `minimax_01_fused_qkv_metal` | 1.9e-02 | 1.7e-02 | 1.4e-01 | 1.9e-2 and 1.7e-2 |
| `minimax_01_fused_qkv_metal_simd` | 6.4e-03 | 7.7e-03 | 8.7e-02 | 6.4e-3 and 7.6e-3 |
| `grovemoe_q8_metal` | 1.0e-05 | 2.9e-04 | 1.5e-03 | 3.0e-3 |
| `glm_dsa_topk_metal` | 6.1e-06 | 4.1e-06 | 2.8e-05 | 1e-3 |
| `glm_dsa_topk_metal_long` | 1.7e-05 | 5.0e-06 | 1.5e-04 | 1e-3 |
| `deepseek32_metal` | 7.1e-05 | 2.0e-04 | 1.4e-03 | 2.7e-3 |
| `deepseek32_metal_long` | 1.1e-05 | 1.4e-05 | 2.7e-04 | 1e-3 |
| `deepseek32_plain_metal` | 9.5e-06 | 1.0e-05 | 1.1e-04 | 1e-3 |
| `deepseek32_plain_metal_long` | 9.6e-05 | 5.1e-05 | 3.1e-04 | 1e-3 |
| `dots3note_metal` | 3.9e-06 | 8.8e-06 | 1.8e-04 | 1e-3 |
| `dots3note_metal_long` | 4.9e-06 | 5.7e-06 | 4.2e-04 | 1e-3 |
| `mistral_large4_metal` | 8.4e-05 | 3.6e-05 | 4.4e-04 | 1e-3 |
| `mistral_large4_metal_long` | 4.9e-04 | 2.0e-04 | 2.3e-03 | 4.6e-3 |

Each test keeps the form its limit had. MiniMax-01's are the spread itself, on the prompt's
row and on the median row. The others' are 1e-3 on any row, or twice the spread where that
is more. GroveMoE's Q8_0 matrices were not moved, only its F32 ones.

Then Frink was compared, on an M5 Max:

- **The eleven** are on auto, and all of them on 1e-3: Frink is at most 3.1e-4 away. For
  `grovemoe_q8_metal`, `deepseek32_metal` and `mistral_large4_metal_long` the limit
  in the table is wider and not needed. If another GPU goes over 1e-3, that one is
  taken, not a new one.
- **MiniMax-01's four stay on forced flash attention**, the form Frink runs (ADR 0009, the
  row on head widths). On auto two of them are over the limit: 2.1e-2 against 1.4e-2 on
  the median row of `minimax_01_metal`, and 9.3e-3 against 7.6e-3 on
  `minimax_01_fused_qkv_metal_simd`; the tokens are libllama's in all four. That is a
  known difference, most likely the form of the attention, which was not isolated. A row
  at a time, the fault of #1184, is 2.1e-2 or more on that row, so on auto
  these goldens would not catch it. `minimax_01_wide`, with heads of 128, holds the
  default run.

**One step of `minimax_01_output` is not explained** (#1232). Over a prompt of 20 tokens on Metal
without tensor units, Frink is 2.8e-3 (KL) from libllama's Metal at one greedy step, with the
same tokens and the same experts. libllama's 64 copies move by at most 7e-5 there, but its own
modes are about 8e-2 apart.

**dots3-note at other lengths**: before Metal's RoPE took ggml-metal's order (#1157), over
prompts of 30, 60, 120, 230 and 460 tokens, the worst step was 6.7e-5, 1.1e-3, 1.7e-5,
3.6e-4 and 2.9e-4 off. The 230 token prompt is 2.7e-5 off since; the others were not
measured again. libllama's CPU parts from its own Metal build by 1.1e-3 at 60 tokens and
3.6e-4 at 230 on f16 rows, and by at most 1.5e-5 on f32 rows.

**Mistral Large 4's fixture was chosen by its seed.** With four positions kept
and f16 rows, rounding alone changes the choice on most seeds: libllama then
parts from itself by up to 4e-2 when only the prompt's cut changes. On the seed
taken, its cuts and its Metal build stay within 1.2e-4 of each other.

**Where Mistral Large 4's 3.1e-4 comes from**: rounding. Against the golden with flash
attention forced it was 5.2e-4 before Metal's RoPE kernel took ggml-metal's order,
`pos * pow(base, -i / n)` (#1157), and 2.8e-4 since. There the rest appeared in layer 0's
attention, the GPU's here and the CPU's in libllama; it was not traced to one operation.
The golden on auto (#1217) was not traced.

**At the widths real files have** (#1164) `mistral_large4_wide_tiny` holds Metal: rows of
96 with values of 64, index keys of 128, 20 index heads, 4 positions kept, with attention
and indexer on the GPU in libllama too. Three things there are ggml-metal's:

- The attention's and the indexer's query are rounded to half (#1157).
- The index queries and keys are rotated by a matrix product, which these graphs write as
  a plain `ggml_mul_mat`; DeepSeek-V4, DeepSeek V4.1 and Qwen4-Exp ask for the butterfly
  (`llama_mul_mat_hadamard`). ggml-metal takes its kernel by the heads of one token, so
  above 16 index heads the queries go through the GEMM and its rounding
  (`frink_metal::index_rotation`). GLM-5.3-Flash rotates nothing.
- YaRN is mixed into the angle on the GPU, after the learned divisor. Folded into divisors
  beforehand, as the CPU has it, the angle has other last bits.

Such a file is a hard judge: with four positions kept, one changed choice moves a logit by
whole units. Its first golden, from 230 tokens, was one of two right answers: libllama
agreed with itself in batches of 1 to 8, but gave other tokens on 10 of 12 files whose f32
weights were moved by one last bit, and on its CPU. No 230 token prompt of 40 tried holds
under all three. The golden is from 60 tokens and holds (`tools/oracle/prompt_margin.py`:
1.3e-3, 3.7e-3 and 1.0e-2). A prompt that firm does not notice which kernel rotates, so a
kernel test in `index_rotation.rs` holds that. Of 160 seeds of such a file, libllama gave
one answer in batches of 1 and 7, with and without the GPU's tensor units, on 29. On those
frink missed by more than 1e-2 on 13 with the butterfly and misses on 6 now, and all 6 are
such ties by the same script.

**Not done:** the other models with YaRN still fold it into divisors on Metal.

The GPU's tensor units, which an M5 has and CI's Mac has not, make no
difference to these numbers: with `FRINK_METAL_TENSOR=0` they are the same digit
for digit, since a batch of up to 8 rows takes no GEMM.

**Ties.** `glm_dsa_tiny` keeps 64 positions, and 3 of its 974 choices from 230
tokens tie at a score of exactly 0 on the cut. On Metal libllama keeps the lowest of
them, and so does Frink: the two keep the same positions in all 332 choices of the prompt
in batches of 7, and `mla_dsa_metal.rs` holds the long decode on this file. (ggml-metal's
indexer takes no key but one 128 wide, so the scores of this file are made on libllama's
CPU, but the choice is the GPU's.) libllama's CPU keeps others, by its C++ library's sort
([ADR 0009](../adr/0009-numerics-follow-ggml.md)), so on the CPU the long decode is held
on `glm_dsa_topk_tiny`, which has no such tie. The prompt in one batch of 230 is not held:
there libllama's Metal keeps other positions than it does itself in batches of 7.

**A choice and a wide batch.** A batch of more than 8 rows rounds to half, which may
change a kept position and then the tokens. On Kimi K3.1's two F32 files no prompt of 240
tried, 12 or 20 tokens in one batch, keeps libllama's answer within 1e-1 of itself, so
none is a golden; `kimi_k31_metal_f32_tiles.rs` holds the wide batch to the narrow one.

A prompt that repeats itself does the same without any rounding to half: on the 100
tokens of `tools/oracle/parity.py`, which repeat after 45, last-bit changes of
that file's weights gave libllama other answers for 3 of 12 files over an f16 cache. The
file is held on a prompt without repeats.

`kimi_k31_mxfp4_tiny` is not run over 100 tokens either. ggml's CPU rounds activations for
MXFP4, and the same changes gave libllama other answers for 11 of 12 files. No other
prompt of 80 keeps its answer within parity's noise. `kimi_k31_tiny` is run over 100.

**Scores.** ggml-metal's `kernel_lightning_indexer` takes index keys 128 wide and no
others (`ggml-metal-device.m`, `OP_LIGHTNING_INDEXER_DK`), with an f16 mask, and rounds
queries and keys to half. For another width libllama scores the positions on its CPU.
Kimi K3.1's files have keys of 128, so that its Metal goldens are scored on the GPU.
`block_score` (`frink_metal::block_index`) rounds the queries at that width too, for every
graph that scores with `ggml_lightning_indexer`: with f32 queries `kimi_k31` was 5.6e-1
off on 230 tokens, over other kept positions, and 3.3e-3 with them rounded.

## What refuses

- A header without the `_mla` head widths or the indexer's keys, or whose first
  layer has no indexer.
- YaRN on GLM-5.2, which llama.cpp runs and no golden holds here yet. On
  DeepSeek-V3.2, YaRN without its original context, or with an extrapolation
  factor of 0.
- Kimi Linear with `attn_qkv` (Q, K and V of a delta layer in one tensor), with
  `attn_kv_b` (older files, for a cache of whole keys and values) or with a query latent,
  which llama.cpp's loader takes and its graph never reads; a row that is not
  `attention.key_length` wide; and layers all of one kind, on which llama.cpp aborts.
- Kimi K3 with `attn_qkv` or `attn_kv_b`; without a shared expert, which llama.cpp allows;
  and layers all of one kind, on which llama.cpp aborts.
- GLM-5.4 where llama.cpp calls the loop invalid (`glm-dsa.cpp:79-82`): a count
  other than 2, a range that is empty or has no layer after it, a window outside
  1 to the context length, more than 512 layers with those that run twice counted
  twice, an MTP block; without one of the loop's keys or `indexer.types`; and with a
  dense layer in the range, whose second pass would need a router.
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
