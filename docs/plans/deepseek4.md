# DeepSeek-V4 (`deepseek4`)

North-star items 7 (#406) and 9 (#538). The target behind both is
DeepSeek-V4.1-Flash (`deepseek41`), whose upstream model is built on this
one. Read against `src/models/deepseek4.cpp`,
`src/llama-kv-cache-dsv4.cpp` and `conversion/` at the pin.

**State.** `deepseek4` is served as a text model on the host CPU, held to
libllama on four synthetic fixtures. **No real checkpoint has been run**
(the smallest published one is over 80 GB). `deepseek41` is refused.

## What the graph needs

| Part | Upstream | Here (`frink_models::models::deepseek4`) |
|---|---|---|
| Residual | four streams per token. Each sublayer reads `sum(pre[i] * stream[i])` and writes `out * post[dst] + sum(comb[dst,src] * stream[src])`; `comb` is a softmax and `sinkhorn_iterations` of normalisation (`ggml_dsv4_hc_{pre,post,comb}`). The output head reduces with pre gates only | `hc.rs` |
| Attention | low-rank query, one K row per token that is also V, sinks, RoPE on the trailing `rope.dimension_count` channels, the inverse RoPE on the output, a grouped low-rank output projection | `attend.rs` |
| Raw window | the last `attention.sliding_window` rows, the token's own included | `attend::LayerCache` |
| Compressed blocks | `attention.compress_ratios[il]`: 0 none, 4 (CSA), 128 (HCA). A block is a softmax-gated sum of its tokens' rows, normed, rotated at its first token's position. CSA blocks overlap: each also reads the block before it | `compress.rs` |
| Lightning indexer | CSA layers only: a second compressor, Hadamard-rotated; per block `sum_heads(max(q.k, 0) * w)`, and the token attends to the `indexer.top_k` best | `attend::Indexer` |
| Experts | `sqrt(softplus)` scores, `exp_probs_b` on the selection only, weights over their clamped sum times a scale. The first `hash_layer_count` layers take the experts from `ffn_gate_tid2eid[token]`. SwiGLU clamped in front of the SiLU; one shared expert | `moe.rs` |
| MTP | `nextn_predict_layers` blocks skipped by the text graph; the count is ignored when the tensors are absent | `load.rs` |

**Keys.** Required under `deepseek4.`:
`attention.{layer_norm_rms_epsilon, q_lora_rank, sliding_window,
output_group_count, output_lora_rank, compress_ratios,
compress_rope_freq_base}`, `attention.indexer.{head_count, key_length,
top_k}`, `hyper_connection.{count, sinkhorn_iterations, epsilon}`,
`hash_layer_count`, `expert_{feed_forward_length, shared_count,
weights_scale, weights_norm, gating_func}`, `swiglu_clamp_exp`.
`swiglu_clamp_shexp` defaults to `swiglu_clamp_exp`. Dead upstream and
here: `rope.scaling.attn_factor`, and `compress_ratios` past the block
count. `exp_probs_b_vl` is read for image tokens only, so it is unused.

**Cache behaviour.** A token at `pos` sees `(pos + 1) / ratio` blocks, so
a block is visible to the token that completes it. The compressors carry
the tokens of the unfinished block (and, overlapped, the block before)
between batches, so a batch may end anywhere. That state cannot be
rewound: the engine takes tokens in order and has no prefix reuse.

## How it is held

- `tests/deepseek4_graphs.rs`: libllama's first token and 32-step greedy
  decode from 6 and from 230 tokens (both block kinds attended, 54 of 57
  blocks left out by the top-k, the second 128-token block completed
  token by token); five ways of cutting the prompt into batches; an MTP
  file equal to the plain one; a store of an eighth of the expert bytes
  equal to resident, to the bit.
- `tests/deepseek4_int_dot.rs`: the MXFP4 fixture on the int-dot kernels
  `frink` ships, resident and streamed, from a six-token prompt. From 230
  tokens libllama's own arm64 and x86 answers are 0.19 apart on this
  fixture, because one activation rounding to the next int8 moves its
  logits by 0.1; frink gives each host's answer on that host.
- The oracle's `frink parity` on the four fixtures.

Every named tensor of the prompt graph was compared with libllama's on an
M5 Max (f32 cache, flash attention off, 230 and 300 tokens, F32, Q8_0 and
MXFP4): bit for bit. What is left under the default f16 cache is in ADR
0009's table: the split-KV and tiled attention kernels, and the order of
tied blocks in the top-k.

## What refuses

- Any offload: `-ngl` above 0, `-ngl all`, `-dev` naming a device. The
  engine has no device path.
- `attention.key_length` equal to `attention.indexer.key_length`:
  libllama at the pin loops forever building that cache
  (`llama-kv-cache.cpp:328-336`), so nothing can be held to it. The
  released models have 512 and 128.
- An indexer head that is not a multiple of 64 wide, a compression ratio
  other than 0, 4 and 128, scaled RoPE that is not YaRN, grouped routing.
- `--lora`, a draft model, RoPE overrides, a `q8_0` cache, slots, a KV
  pool and the prefix cache, as on the other dedicated engines.

## Checking a real checkpoint

Nobody has done this. With the file on a fast local disk:

```bash
frink inspect DeepSeek-V4-Flash.gguf
frink parity -m DeepSeek-V4-Flash.gguf --decode-steps 16 \
  --dumper target/llama_logits --dumper target/llama_logits_scratch
FRINK_EXPERT_CACHE_BYTES=16000000000 frink -m DeepSeek-V4-Flash.gguf \
  -p "The capital of France is" -n 32 --temp 0 --no-cnv -ngl 0
```

`FRINK_EXPERT_CACHE_BYTES` bounds the experts in memory; without it frink
streams by itself when the file does not fit.

## What `deepseek41` adds

Not started. In the order it would be built:

1. **Compressors.** Ratio 2 without overlap in the CSA slot, ratio 1 in
   the HCA slot (no gate: the row is the projected token). `Geometry`
   holds both already.
2. **Source and consumer layers.** Only `attention.kv_source_layers` own
   compressed rows; the layers after one read its rows. Only
   `attention.indexer.source_layers` score blocks; the layers after one
   reuse its top-k.
3. **Index K.** Projected from the block before its rotation
   (`indexer.attn_k`, `indexer.k_norm`) and stored beside the row, not
   Hadamard-rotated, in place of the second compressor.
4. **Candidate blocks.** One source layer also picks
   `candidate_top_k_blocks` spans of `candidate_block_size` rows by their
   best score, the newest always kept; later sources score inside them.
5. **Engram.** On the listed layers, hashes of the last n tokens (through
   a token map, with per-layer multipliers and prime bucket counts) index
   one very large table, read lazily; a gated value is added to each
   stream.
6. **Smaller.** Each sublayer is reduced with the pre gates of the one
   before it (the first reads stream 0), and the output with the last
   one's, so there is no `output_hc_*`. No norm on the query heads, no
   hash-routed layers, expert weights over `sum + 1e-20`. After the last
   source layer a long prompt is cut to the rows the window needs, which
   by upstream's own comment makes the logits depend on the batch size.

The engram tables are the part that decides whether it runs at all: the
converter writes about 200 GB of them in BF16, beside the experts.
