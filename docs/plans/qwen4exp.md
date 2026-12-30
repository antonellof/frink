# Qwen4 (`qwen4exp`)

Tracked in [#1086](https://github.com/antonellof/frink/issues/1086).
Qwen4-35B-A3B and Qwen3.8-Flash-Next are one architecture. Read against
`src/models/qwen4exp.cpp`, `delta-net-base.cpp`, `llama-graph.cpp` and
`conversion/qwen4exp.py` at the pin (`447c7e64`).

**State.** Step 1 of three: served as a text model on the host CPU, held to
libllama on five synthetic fixtures. No real checkpoint has been run.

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
- On the command line and the server: any `-ngl` above 0 and `-dev`,
  `--lora`, drafts, `--mmproj`, a `q8_0` cache or K and V of two types,
  RoPE overrides, and `FRINK_EXPERT_GATE_AHEAD=1`. One request at a time.

## Next

2. Metal: the reduction and write of the streams, the delta net's sigmoid
   gate, the block-sparse attention and the convolution have no kernels.
3. The MTP block as a drafter, and images.

A real file is needed before a speed or a quality claim. `frink parity -m
<gguf> --dumper target/llama_logits` compares it with libllama.
