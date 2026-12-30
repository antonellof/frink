# Qwen4 (`qwen4exp`)

Tracked in [#1086](https://github.com/antonellof/frink/issues/1086).
Qwen4-35B-A3B and Qwen3.8-Flash-Next are one architecture. Read against
`src/models/qwen4exp.cpp`, `delta-net-base.cpp`, `llama-graph.cpp` and
`conversion/qwen4exp.py` at the pin (`447c7e64`).

**State.** Steps 1 and 2 of three: served as a text model on the host CPU and
whole on Metal, held to libllama on five synthetic fixtures. No real checkpoint
has been run, and no speed measured.

## What the graph needs

| Part | Upstream | Here (`frink_models::models::qwen4exp`) |
|---|---|---|
| Residual | `hyper_connection.count` streams per token and no layer norm. In front of a sublayer each stream is RMS-normed on its own, a low-rank projection of all of them makes a gate for every element of every stream, and the gated streams are averaged. The sublayer's answer is added to each stream times `2 * sigmoid(w)`, `w` a number per stream read from the same normed streams. The output's norm is the same reduction. Not `deepseek4`'s hyper-connection: no Sinkhorn step, and the streams do not mix | `hc.rs` |
| Linear layers | Qwen3.5's gated delta net with a sigmoid on the output gate where that has a silu | `frink_models::gdn`, the gate in `gdn_out_gate.rs` |
| Full-attention layers (every fourth) | grouped-query attention under IMROPE, the query projection holding `[q \| gate]` head by head, the gate a sigmoid on the output | `attend.rs` |
| QSA (Qwen's sparse attention) | the sequence is cut into blocks of `attention.compress_ratios` positions. A finished block has one key, the mean of its positions' index keys, normed and rotated to the block's first position. A token keeps the best `indexer.top_k / ratio` finished blocks and always reads the unfinished one it is in; a token that finishes its block has none, so its own block competes. A layer with a ratio of 0 reads every position | `index.rs`, over `sparse_index.rs` |
| PLE (the n-gram table) | on one linear layer, the last `ple.ngram_size` tokens are hashed into rows of `per_layer_token_embd`. What they hold is added to every stream, gated by how well it matches the stream, and again after a causal depthwise convolution dilated by the n-gram size | `ple.rs`; the rows are read from disk one by one, by `row_table.rs`, which DeepSeek-V4.1's Engram shares |
| FFN | routed SwiGLU experts, softmax over the selected ones, beside a shared expert under its own sigmoid gate; dense SwiGLU in a file without experts | `ffn.rs`, over `routed_batch.rs` |
| MTP | one block past the trunk, which the text graph does not run | `load.rs` |

**The hash.** Going back from a token, the first place that holds
`ple.eos_token_id` or lies before the sequence reads as that token, and so
does every older one. The token's own being the end token cuts nothing.
DeepSeek-V4.1's hash has a token map in place of this rule.

**What carries over between batches**: the delta nets' state, K and V, the
finished blocks' keys and the raw keys of the unfinished one, the last
`ngram_size - 1` tokens, and `(kernel - 1) * ngram_size` rows of the
convolution's input. The delta state cannot be rewound, so the engine takes
tokens in order and has no prefix reuse.

**Tensors.** The converter writes `[down | inject]`, `[qkv | gate]` and
`[beta | alpha]` as one tensor each; a file may have them apart. Both load.

## On Metal

`-ngl all` runs a request whole on the GPU (`frink_metal::qwen4exp`): a batch
of up to 512 tokens, or one token, is one command buffer and one wait. The
residual streams, the delta nets' state, K and V, the indexer's keys and the
convolution's history stay on the device between batches. The engine and both
executors share one order of layers (`graph.rs`, `BatchExec`).

| Part | Kernels |
|---|---|
| Delta net, gated attention, dense and routed FFN | the prefill stack's own blocks (`gdn_prefill.rs`, `gdn_prefill_attn.rs`), called without its residual add. The output gate's activation is a parameter of `gdn_gated_norm` |
| Stream norms, the convolution | `rms_norm_rows` with one gamma a stream, and Mamba's convolution with a dilation |
| Block choice | `q4x_pool`, `q4x_score` and `q4x_top`; the attention kernel then reads the kept blocks and the unfinished one (`AttnMask::blocks`) |
| Stream reduction and write, the n-gram gate, the last row | `q4x_low`, `q4x_reduce`, `q4x_write`, `q4x_match`, `q4x_take` |
| F32 experts, which the fixtures have | `f32` entries of the `mul_mv_id` and `mul_mm_id` kernels |

On the host: the token embedding's rows, the n-gram hash and its rows, which
are read from the file one by one and are the reason a batch cannot be encoded
before its tokens are known, and sampling.

**Whole or refused.** An offload that was asked for (`-ngl` above 0, `-dev
metal`) is refused by what is missing, and with no flag the run goes to the
host and says why on stderr:

- a K/V store that is not f16 (`-ctk f32`);
- streamed experts (`FRINK_EXPERT_CACHE_BYTES`): the device run indexes a
  layer's experts as one resident plane;
- a matrix of a kind, or an expert count, without Metal kernels; a
  convolution outside 2 to 8 taps; a head width the attention kernel has no
  form for;
- `-ngl` above 0 and below the block count, as for every model;
- any other device, and a build without Metal.

A batch that fails on the GPU stops the process with the error. It does not
continue on the host, whose state is not the sequence's.

**What a wide batch rounds.** Up to 8 rows a product is f32, and up to 16 where
the few-row kernels take the matrix's width, which these fixtures' widths are
not. Past that it is ggml-metal's GEMM, which stages both sides as half. Small random models carry that far: the delta net's state multiplies it,
and the indexer turns it into another choice of blocks. So the same was
measured on libllama's own Metal build at the pin, on an M5 Max, with the
golden's tokens fed after a prompt of 230 in one batch and an f16 cache. Distance to the
CPU golden, at the first token and over all 32 steps, in logits:

| Fixture | libllama Metal: first, median, worst | frink Metal: first, median, worst |
|---|---|---|
| `qwen4exp_dense_long` | 0.039, 0.009, 0.13 | 0.040, 0.009, 0.13 |
| `qwen4exp_long` | 0.10, 0.015, 0.10 | 0.11, 0.011, 0.62 |
| `qwen4exp_merged_long` | 0.36, 0.62, 4.6 | 0.73, 0.58, 3.9 |

On `qwen4exp_merged_long` libllama's CPU with an f16 cache is itself 4.9 from
the golden, whose cache is f32, at its worst step. With every product in f32
frink's Metal is within 5e-3 of all three goldens. Which of the two is nearer
on a real file is not known.

## How it is held

- `tests/qwen4exp_graphs.rs`: libllama's first token and 32-step greedy
  decode from 6 tokens (crossing the indexer's 2 blocks of 4 while it
  decodes) and from 230, for separate tensors, merged ones, and a file
  without experts, table or blocks; libllama's own decode of a prompt cut
  inside a block and four more cuts; the f16 cache on both of ggml's
  attention kernels; an MTP file equal to the plain one; a store smaller
  than one layer's experts equal to resident, to the bit.
- `tests/qwen4exp_int_dot.rs`: Q8_0 experts, projections and table with a
  `.scale`, on the int-dot kernels, resident and streamed.
- `models/qwen4exp/tests.rs`: every header upstream throws on, refused by
  its key; unit tests of each part beside its code.
- `tests/qwen4exp_metal.rs`, in CI's Metal job: on the device, libllama's
  greedy tokens and logits within 0.02 for the three F32 layouts and the MTP
  file, from 6 tokens and from 230 in batches of 1, 7 and 8; the Q8_0 file
  within 0.01 (the median step) of the host's f32 products in the same
  batches; one batch of 230, and 227 then 3, on two layouts, by the median step
  and at most two other greedy choices; one wait a batch; what is refused, by
  name.
- `frink_metal::qwen4exp`'s tests: each kernel, and each parameter added to
  a shared one, against its scalar twin.
- The oracle's `frink parity` on the five fixtures, and on four of them at
  100 tokens over f16 and f32 caches with flash attention.

**Roundings.** The goldens are the oracle's: x86 with AVX2, Ubuntu 24.04.
There every logit of the F32 fixtures, over both prompts and all 32 steps,
is libllama's to the bit, and `scripts/oracle.sh` holds that. Elsewhere
libllama moves too, for two reasons (ADR 0009):

- `log1pf`, in the softplus of the delta net's gate, is not the same in
  glibc 2.39 and 2.43. With 2.43 on the same CPU the fixtures are 1e-5 to
  1.5e-4 off.
- An ARM host sums an F32 product in another order. An i8mm Mac is 3e-5 to
  7e-4 off, and the pin's own build there 2e-5 to 3.5e-4, on logits of up
  to 12.

Positions with equal block scores are ordered by position here and by
`std::partial_sort` upstream (ADR 0009). The fixtures have sixteen indexer
heads of both signs, so none ties at 0 where the choice is cut.

## What refuses

- Every header upstream throws on, by the key's name, before a size in
  the file sizes an allocation. Also a scaled rotation, grouped experts,
  an expert width or count that differs by layer, and
  `attention.recurrent_layers` as one value.
- A file that holds the MTP head alone.
- `attn_qkv` on a full-attention layer and `ffn_gate_up_exps`, two merged
  forms upstream takes and its converter for this model does not write.
- Any tensor used element by element that is not F32, by its type: ggml
  has no kernel for another. A `per_layer_token_embd.scale` that is not
  F32, as upstream.
- FP8 weights (`F8_E4M3`), which `convert_hf_to_gguf.py` keeps from an
  FP8 checkpoint by default. frink has no FP8 kernels for any model.
- On the command line and the server: an offload Metal cannot do whole
  ([above](#on-metal)), `--lora`, drafts, `--mmproj`, a `q8_0` cache or K and V of two types,
  RoPE overrides, and `FRINK_EXPERT_GATE_AHEAD=1`. One request at a time.

## Next

3. The MTP block as a drafter, and images.

A real file is needed before a speed or a quality claim. `frink parity -m
<gguf> --dumper target/llama_logits` compares it with libllama.
