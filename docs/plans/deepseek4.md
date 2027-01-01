# DeepSeek-V4 (`deepseek4`)

Issues #406, #538 and #1110. The target behind both is
DeepSeek-V4.1-Flash (`deepseek41`), whose upstream model is built on this
one and which runs on the same engine ([below](#deepseek-v41-deepseek41)).
Read against `src/models/deepseek4.cpp`,
`src/llama-kv-cache-dsv4.cpp` and `conversion/` at the pin.

**State.** `deepseek4` is served as a text model on the host CPU and
[on Metal](#on-metal), with its experts resident or [streamed from
disk](#experts-from-disk-on-metal), held to
libllama on four synthetic fixtures. One real file, a 155 GB split of MXFP4 and
Q8_0, has [run on a Mac with 128 GiB](#on-a-real-file), on the CPU and on Metal. `deepseek41` is served on the CPU, held on three fixtures, and no real file of it has been run either.

## What the graph needs

| Part | Upstream | Here (`frink_models::models::deepseek4`) |
|---|---|---|
| Residual | four streams per token. Each sublayer reads `sum(pre[i] * stream[i])` and writes `out * post[dst] + sum(comb[dst,src] * stream[src])`; `comb` is a softmax and `sinkhorn_iterations` of normalisation (`ggml_dsv4_hc_{pre,post,comb}`). The output head reduces with pre gates only | `hc.rs` |
| Attention | low-rank query, one K row per token that is also V, sinks, RoPE on the trailing `rope.dimension_count` channels, the inverse RoPE on the output, a grouped low-rank output projection | `attend.rs` |
| Raw window | the last `attention.sliding_window` rows, the token's own included | `cache::LayerCache` |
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
0009's table: the split-KV attention kernel, and the order of tied blocks
in the top-k. Two more were here until V4.1's longer runs found them, both
from 64 tokens up and both a last bit that an int8 activation turned into a
step: ggml's tiled attention kernel, and the grouped output projection, a
3D weight that ggml does not repack. `tools/oracle/parity.py` now runs these
fixtures at 100 tokens in llama.cpp's default configuration as well, on one
thread.

## On Metal

`frink_metal::deepseek4` runs a batch, a prompt's ubatch or one token, as one
command buffer with one wait, walked by the same `graph::walk` as the host
(ADR 0004). Everything in it is a kernel other graphs use, and what this graph
added to them is a parameter: the streams, the pooled blocks and the products
by head are GLM-5.3-Flash's; the attention takes the blocks as a second store
after the window (`AttnMask::more`); the router scores by the root of a
softplus, or weighs experts it is given; and YaRN, the inverse rotation and a
block's step of `ratio` positions are each one RoPE divisor a band.

The raw rows and the compressors' unfinished blocks are windows that slide, so
only the finished blocks grow with the context. The host dequantizes the
embedding rows and looks up the hash-routed layers' experts.

**Held to** libllama's own Metal build at the pin (`-ngl 99`, f16 cache, flash attention), F32,
Q8_0 and MXFP4: 6 tokens, and 230 in batches of 1, 3, 7 and 8, then 32 greedy
steps. The tokens are the same and no logit is further than 8.0e-3. Against the
CPU's f32-cache golden the F32 file is within 1.7e-2 from 6 tokens; the f16
cache alone costs libllama's CPU up to 2.0e-2. The long prompt is held to Metal
only: there libllama's CPU and its Metal, whose flash attention rounds the
query to half ([ADR 0009](../adr/0009-numerics-follow-ggml.md)), are 1.6 apart. In the F32 and Q8_0
files that Metal build scores the blocks on its CPU, by default as well: ggml-metal's
`kernel_lightning_indexer` takes keys 128 wide and no others, and theirs are 64. The
MXFP4 file's are 128. Frink scores all three on the GPU.

**Near ties.** The indexer keeps 3 blocks, and rounding alone can move one past
another. Of 72 prompts of 230 tokens on the three files, libllama's Metal in
ones and in sevens differs by more than 1e-2 at some step on 14, and Frink and
libllama, both in sevens, on 8, of which 6 are among the 14. Agreeing
with itself over the cuts is not enough: moving every element of the f32 tensors
by one last bit, at random, can flip a choice that all cuts agree on. So the F32
file's `long` and the MXFP4 file's `aperiodic` golden have prompts that libllama
answers one way however they are cut and under 12 such changes, the F32 one on its
CPU too (`tools/oracle/goldens.tsv` says which prompts failed). The same measure sets
a limit where it is large: the Q8_0 file's `aperiodic` golden moves by 9.9e-3, and
is held to twice that (`metal_tol`); the others are held to 1e-2. A miss where libllama agrees
with itself is worth a look before it is called a tie: 4 more on the MXFP4 file
were the indexer's query, which ggml-metal rounds to half where the index keys
are 128 wide, as that file's are, and Frink did not. A streamed run whose missing
experts the CPU multiplies can part from the resident one in the same way
(#1162: scores of 18.2547 and 18.2530), so the test that counts choices feeds
both the same tokens.

**A batch over 8 rows** takes ggml-metal's GEMM, which rounds both operands to
half, and in these small models a rounding can move a block or an expert past
another and the logits by up to 4. One prompt then says little. Over 40
prompts of 48 tokens the median distance from the same prompt in sevens is:

| Fixture | libllama Metal, tensor units | without them | frink Metal |
|---|---|---|---|
| F32 | 0.029 | 0.025 | 0.026 |
| Q8_0 | 0.026 | 0.019 | 0.019 |
| MXFP4 | 0.019 | 0.019 | 0.018 |

With f32 tiles in place of the half ones, one batch of 230 is as close as the
narrow ones (8.0e-3), and on each of the 40 prompts a batch of 48 is within
4.5e-3 of the same in sevens.

A dumper built before `REF_NGL` and `REF_KV_F16` were added ignores both, and
one linked to a CPU build runs `REF_NGL=99` on the CPU without a word. A
`metal` golden needs `assigned to device MTL0` in its log.

## Experts from disk, on Metal

With an expert cache smaller than the experts, the expert store's slots are one
Shared Metal buffer, the slab, and the GPU, the CPU and the disk work on a batch
together (`models/deepseek4/streamed.rs`, `frink_metal::deepseek4::routed`). An
expert is held once: the CPU and the GPU read the same slot.

**Up to 8 rows, a decode step among them, run ahead.** The layers are encoded one
after another as if every expert the routers will choose were in the slab. A
kernel maps each chosen expert to its slot and notes one that has none. After
the wait the host reads the choices, and the first layer that lacked an expert
is done again from its saved input: the GPU multiplies the experts it has while
the others are read and multiplied on the CPU, and the rows are summed in the
router's order. What later layers chose on that wrong input is only a
prediction, used to start their reads. Nothing computed behind a miss is kept,
so the answer is the one of a run that stopped at every layer. The run ahead
doubles its length after a success and starts short after a miss. The
hash-routed layers' experts follow from the token ids, so their reads start with
the batch.

**A wider batch stops after each streamed layer's router** and brings the
layer's experts in lots of at most 32, fewer when the slab is smaller, down to
one slot. The device multiplies all of them: from 32 rows its GEMM rounds to
half, and a product from the CPU would be another number. When other sequences
pin every slot, an expert goes through one spare slot of the batch's own.

What the launches read is pinned until they have been waited for, and the store
neither writes nor gives away a pinned slot, so a read may land in another slot
while a launch runs.

**Counts** on the MXFP4 fixture (6 layers, 4 experts a layer), which say how
the design behaves and nothing about a real file's hit rate:

| Per token | Submissions | Waits |
|---|---|---|
| every expert in the slab | 1 | 1 |
| 12 of 24 slots, over 100 tokens | 8.1 | 2.9 |
| a wait after every router | 7 | 7 |

The other ways considered: a wait after every router is the simplest and costs a
wait a layer when nothing is missing, which is the common case with a warm slab.
One command buffer whose layers wait on a shared event, signalled by the host
once a layer's experts are in, needs the host in the loop at every layer and
leaves the GPU's queue held by a slow or failed read.

**One answer in the last digits.** In a batch of up to 8 rows, the CPU and the
GPU both compute in f32 but sum in another order, so logits move with what the
slab holds: up to 2e-4 on the fixtures. An exact tie could fall differently.

**Held to** (`tests/deepseek4_metal_streamed.rs`, in CI's Metal job) libllama's
Metal goldens on the Q8_0 and MXFP4 files with 24, 12, 6 and 1 of 24 slots: the
same tokens over 32 greedy steps, no logit further than 8.4e-3. Wide batches
equal the resident run to the bit. A read that fails ends its own request with
the expert's name. Sequences that share 2 slots answer as each does alone. F32
experts are not a kind the store takes.

A cache below one slot is refused with `-ngl`.

The start says what a run of the context `-c` may hold, what the cache came to,
and what runs where (`DeepSeek-V4 runs on metal; the CPU computes ...`).
`GET /admin/experts` says the same, and every choice of the routers is counted
there whether or not somebody watches.

**What fits.** With `FRINK_EXPERT_CACHE_BYTES` unset, the cache is what is left
of the free memory once the other weights, a sequence's history at the run's
context (`-c`) and the system's reserve have their share: 4 GiB, or an eighth of
the machine's memory where that is more, which is what the lock leaves too. It
is also no more than the GPU's recommended working set leaves beside the same,
less 4 GiB, and than the GPU's largest buffer (`expert_fit`). A budget set by hand is cut to what the GPU holds. The
history is priced from the header (`deepseek4/history.rs`), and a test holds that
price to the buffers a sequence comes to. By that arithmetic the 155 GB file on
a Mac with 128 GiB gets a cache of 80.6 GiB, the largest buffer, with 104 GiB or
more of memory free. With other programs running it has chosen 41.50 GiB
([below](#on-a-real-file)); no run has used a larger one. Only the tensors that stay resident are mapped for the GPU, each
shard on its own, so the size of the file is not bound by a buffer's.

## On a real file

A 155 GB split file, routed experts in MXFP4 and most of the rest in Q8_0, on an
M5 Max with 128 GiB, 40 GB of cache (2991 of 11008 experts) and `-c 4096`,
against llama.cpp build 12977 on its CPU. That is not the pin; its `deepseek4`
graph is the pin's but for renames and MTP. No run was a measurement of speed.

- 48 greedy tokens from a 10-token raw prompt are the same, on frink's CPU path
  and on Metal.
- On Metal, a 624-token prompt cut at 18 lengths from 3 to 624 tokens has the
  same most likely token at each. Among frink's five best, the largest
  difference in log-probability was between 0.04 and 0.85, depending on the
  length, the large ones on very unlikely tokens.
- Six tokens written after the 624 have the odds, to 0.003, that they have when
  they are part of the prompt.
- 160 greedy tokens after the 624, on Metal: the text is llama.cpp's for the
  first 565 of about 800 characters. There one word differs ("graphics card" for
  "graphics processor"), and both go on with the same sentence. It is a near-tie:
  given the same 741 tokens up to that word, the log-probabilities are

  | | processor | card | chip | hardware | processing |
  |---|---|---|---|---|---|
  | llama.cpp | -0.854 | -0.964 | -1.677 | -5.781 | -6.191 |
  | frink | -1.017 | -0.833 | -1.620 | -6.005 | -6.181 |
- The footprint stays at 40 GB on Metal; on the CPU it peaked at 46 GB.

What the cache does, on Metal in `frink-server` with `-c 4096`: one prompt of 741
tokens and one token of answer, each after a new start.

| Cache | Held 45 s after the start | Hits | Reads on demand | Read on demand |
|---|---|---|---|---|
| 40 GB, `FRINK_EXPERT_PROFILE=0` | none | 2,731 | 12,318 | 164.7 GB |
| 40 GB, with a profile | all 2,991 | 5,357 | 9,692 | 129.6 GB |
| automatic: 41.50 GiB, 3,333 experts | all 3,333 | 6,015 | 9,029 | not noted |

The profile saved 21 % of the reads on demand. That is the best case: it came from
two earlier runs of the same prompt. The three runs give the same five
log-probabilities to the last digit printed. The automatic cache put 48.88 GiB of
the model in memory, with a footprint of at most 45,056 MB, and swap did not move
in any of the runs. By the rule [above](#experts-from-disk-on-metal) its size means
about 65 GiB were available, which is derived and was not measured. The greedy
tokens were compared with the 40 GB cache only.

## What refuses

- An offload that is not the whole model on Metal: a part of its layers,
  another device, a `--ctk` other than f16, or an expert cache that holds no
  expert in memory the GPU shares. Any
  offload of `deepseek41`.
- `attention.key_length` equal to `attention.indexer.key_length`:
  libllama at the pin loops forever building that cache
  (`llama-kv-cache.cpp:328-336`), so nothing can be held to it. The
  released models have 512 and 128.
- An indexer head that is not a multiple of 64 wide, a compression ratio
  other than 0, 4 and 128, scaled RoPE that is not YaRN, grouped routing.
- `--lora`, a draft model, RoPE overrides, a `q8_0` cache, slots, a KV
  pool and the prefix cache, as on the other dedicated engines.

## Checking a real checkpoint

What has been compared is [above](#on-a-real-file). With the
file on a fast local disk:

```bash
frink inspect DeepSeek-V4-Flash.gguf
frink parity -m DeepSeek-V4-Flash.gguf --decode-steps 16 \
  --dumper target/llama_logits --dumper target/llama_logits_scratch
FRINK_EXPERT_CACHE_BYTES=16000000000 frink -m DeepSeek-V4-Flash.gguf \
  -p "The capital of France is" -n 32 --temp 0 --no-cnv -ngl 99
```

`-ngl 0` keeps the run on the CPU. `FRINK_EXPERT_CACHE_BYTES` bounds the experts
in memory; without it frink streams by itself when the file does not fit. Run llama.cpp on a file this
size with `--no-repack -lm mmap` only: its default repacks the whole model into
anonymous memory.

## DeepSeek-V4.1 (`deepseek41`)

The same engine (`Deepseek4Engine`), with the differences read as data in
`frink_models::models::deepseek41`. Read against
`src/models/deepseek41.cpp` at the pin.

| Part | Upstream | Here |
|---|---|---|
| Compressors | ratio 2 without overlap, and ratio 1, which has no gate: the row is the projected token. No `ape` | `compress::Geometry::plain` |
| Sources | only `attention.kv_source_layers` own compressed rows and only `attention.indexer.source_layers` score them; every other layer uses the latest source's at or before it | `select::{History, Selections}` |
| Index key | projected from the pooled block before its rotation (`indexer.attn_k`, `indexer.k_norm`), each block a product of one column however many a batch completes; there is no second compressor | `attend::IndexKeys::Projected` |
| Candidates | `candidate_source_layer` also ranks runs of `candidate_block_size` rows by their best score and keeps `candidate_top_k_blocks` of them, the newest always; later sources score inside those | `select::Candidates` |
| Engram | on `ple.layers`, rolling hashes of the last 2 to `ple.ngram_size` tokens (through `engram.token_map`) name rows of one table; their projection, gated per stream, is added to the four streams | `engram.rs` |
| Hyper-connections | a sublayer is reduced with the pre gates of the one before it (the first reads stream 0), the output with the last one's; no `output_hc_*` | `Deepseek4Hparams::lagged_gates` |
| Experts | no hash-routed layers; weights over `sum + 1e-20` | `frink_moe::WeightNorm::SumPlus` |
| Tail | the layers after the last owner of rows run only the last `sliding_window` tokens of a batch, unless the candidate source or an Engram layer is among them | `Deepseek4Hparams::tail_start` |

**The answer depends on the batch size.** The tail cut acts on one
`llama_decode`, so on `-b` (2048 by default) and not on `-ub`: libllama
gives the same logits at `-ub` 64 and 512, and others when a prompt ends in
a batch shorter than two windows less one token. `frink run`, `frink parity`
and the library use 2048; `frink-server` takes `-b`. llama-server evaluates
the last 4 tokens of a prompt as a batch of their own when it keeps context
checkpoints (its default), so its logits after a prompt can differ from
those of `llama-completion` and of frink.

**The Engram table is never loaded**, and neither is
[Hy4 Flash's](mla-dsa.md#hy4-flash). The converter writes it in BF16: two
Engram layers of about 384 million rows of 256 values, about 393 GB for both.
`row_table::RowTable` opens the file and reads each row a batch's hashes name with
one positional read through `frink_core::expert_store::RangeFile`, the
expert store's reader. The loader notes the tensor as streamed, so neither
the mapping nor Metal's resident buffers touch it, and `expert_fit::Weights`
leaves it out of what has to fit in memory. (`frink inspect-plan` prices the
generic decoder only, and refuses this architecture as it does `deepseek4`.)

### How it is held

- `tests/deepseek41_graphs.rs`: libllama's first token and 32-step greedy
  decode from 6 and from 230 tokens, the long prompt as one batch, token by
  token and as `227,3`, which are three different answers; batches that
  must not change the answer; a small expert store equal to resident, to
  the bit. The goldens are CI's x86 answers; on arm64 frink is within
  5e-5 of them, as libllama's own arm64 build is.
- `tests/deepseek41_engram_table.rs`: the fixture with its table spread over
  a 2 GiB hole gives the same logits to the bit; loading reads no row, and
  neither it nor a prompt and 8 decode steps leave a page of the table in
  core. Its file is in a hidden directory: Spotlight reads the last MiB of a
  new file through the page cache, which is 64 pages of the table (#935).
- `models/deepseek41/tests.rs`: every header upstream throws on, refused by
  its key.
- The oracle's `frink parity` on the F32, Q8_0 and MXFP4 fixtures, at 6
  tokens with an f32 cache and at 100 in the default configuration. On an
  M5 Max, at 56 prompt lengths from 1 to 300 tokens with 32 decode steps, all
  three are KL 0 at every step against a one-thread libllama. Against one with
  more threads the decode leaves KL 0 past 256 cells, where llama.cpp's
  split-KV kernel follows the thread count: up to 0.59 nats on the MXFP4
  fixture (ADR 0009).

### What refuses

What `deepseek4` refuses, except equal head widths (libllama's loop is
`deepseek4`'s only), and by name:

- a compression ratio other than 0, 1 and 2; a source outside the layers,
  of another ratio, or missing;
- `candidate_top_k_blocks` runs that can hold fewer rows than
  `indexer.top_k`: llama.cpp then attends to rows whose order is
  unspecified;
- a hash with fewer than 2 buckets, rows past `i32::MAX` or past the table,
  a pad token outside the map, arrays of the wrong length;
- images: text only.

### What a device run lacks

`deepseek41` runs on the CPU only; `Deepseek4Engine::plan` refuses its graph. Missing on
Metal, against `deepseek4`'s run: the compressors without overlap and those of ratio 1, rows
shared between layers, the candidate runs, gates taken from the sublayer before, the experts'
weights over `sum + 1e-20`, and the cut at the last layers. Engram's step is there for
[Hy4 Flash](mla-dsa.md#hy4-flash) (`frink_metal::engram`) and needs V4.1's form: no bias, no
norm of the rows or of the value, and one gate a stream.

### A real file

Nobody has run one. By arithmetic from the released config (40 layers, 384
experts a layer, 2304 wide): 393 GB of Engram table in BF16 (209 GB in
Q8_0), 289 GB of experts in MXFP4, and about 8 billion other weights, which
stay resident. So the converter's own output needs about 700 GB of disk,
and a file with a smaller table less. In memory: the other weights (8 to
16 GB), the expert cache, and the KV cache. With 80 GB of cache, 28% of the
MXFP4 experts are in memory; a token uses 240 experts of 18.8 MB, so at
worst it reads 4.5 GB. On a 128 GB Mac, on the CPU:

```bash
frink inspect DeepSeek-V4.1-Flash.gguf
FRINK_EXPERT_CACHE_BYTES=80000000000 frink -m DeepSeek-V4.1-Flash.gguf \
  -p "The capital of France is" -n 32 --temp 0 --no-cnv -ngl 0
FRINK_EXPERT_CACHE_BYTES=80000000000 frink parity -m DeepSeek-V4.1-Flash.gguf \
  --decode-steps 16 --dumper target/llama_logits \
  --dumper target/llama_logits_scratch
```

The tokenizer, the chat template and the speed on a real file are all
unchecked.
