# Qwen4 (`qwen4exp`)

Tracked in [#1086](https://github.com/antonellof/frink/issues/1086).
Qwen4-35B-A3B and Qwen3.8-Flash-Next are one architecture. Read against
`src/models/qwen4exp.cpp`, `delta-net-base.cpp`, `llama-graph.cpp` and
`conversion/qwen4exp.py` at the pin (`447c7e64`).

**State.** Served on the host CPU and whole on Metal, with its MTP block as a
drafter (`--mtp`) and with images (`--mmproj`), held to libllama and libmtmd on
synthetic fixtures. The Q4_K_M file of Qwen4-35B-A3B has been run too
([below](#a-real-file)); no speed has been measured.

## What the graph needs

| Part | Upstream | Here (`frink_models::models::qwen4exp`) |
|---|---|---|
| Residual | `hyper_connection.count` streams per token and no layer norm. In front of a sublayer each stream is RMS-normed on its own, a low-rank projection of all of them makes a gate for every element of every stream, and the gated streams are averaged. The sublayer's answer is added to each stream times `2 * sigmoid(w)`, `w` a number per stream read from the same normed streams. The output's norm is the same reduction. Not `deepseek4`'s hyper-connection: no Sinkhorn step, and the streams do not mix | `hc.rs` |
| Linear layers | Qwen3.5's gated delta net with a sigmoid on the output gate where that has a silu | `frink_models::gdn`, the gate in `gdn_out_gate.rs` |
| Full-attention layers (every fourth) | grouped-query attention under IMROPE, the query projection holding `[q \| gate]` head by head, the gate a sigmoid on the output | `attend.rs` |
| QSA (Qwen's sparse attention) | the sequence is cut into blocks of `attention.compress_ratios` positions. A finished block has one key, the mean of its positions' index keys, normed and rotated to the block's first position. A token keeps the best `indexer.top_k / ratio` finished blocks and always reads the unfinished one it is in; a token that finishes its block has none, so its own block competes. A layer with a ratio of 0 reads every position | `index.rs`, over `pooled_index.rs`, which GLM-5.3-Flash shares |
| PLE (the n-gram table) | on one linear layer, the last `ple.ngram_size` tokens are hashed into rows of `per_layer_token_embd`. What they hold is added to every stream, gated by how well it matches the stream, and again after a causal depthwise convolution dilated by the n-gram size | `ple.rs`; the rows are read from disk one by one, by `row_table.rs`, which DeepSeek-V4.1's Engram shares |
| FFN | routed SwiGLU experts, softmax over the selected ones, beside a shared expert under its own sigmoid gate; dense SwiGLU in a file without experts | `ffn.rs`, over `routed_batch.rs` |
| MTP | one block past the trunk, which the text graph does not run and which drafts for it ([below](#the-mtp-block-as-a-drafter)) | `mtp.rs` |

**The hash.** Going back from a token, the first place that holds
`ple.eos_token_id` or lies before the sequence reads as that token, and so
does every older one. The token's own being the end token cuts nothing.
DeepSeek-V4.1's hash has a token map in place of this rule.

**What carries over between batches**: the delta nets' state, K and V, the
finished blocks' keys and the raw key of every position, the last
`ngram_size - 1` tokens, and `(kernel - 1) * ngram_size` rows of the
convolution's input. The delta state cannot be rewound, so the engine takes
tokens in order and has no prefix reuse; a rejected draft is undone from a
[checkpoint](#taking-a-draft-back).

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
| Block choice | `q4x_pool`, then `block_score` and `block_top`, or `block_top_sorted` where ggml-metal sorts (up to 128 columns, #1220), all in `block_index.rs` and shared with GLM-5.3-Flash; the attention kernel then reads the kept blocks and the unfinished one (`AttnMask::blocks`) |
| Stream reduction and write, the n-gram gate, the last row | `q4x_low`, `q4x_reduce`, `q4x_write`, `q4x_match`, `block_take` |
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

A batch that fails on the GPU ends its sequence with that error, and so does a
sequence the device has no room for. The server answers that request with a 500
that says the step failed on the device, or with an error event in a stream, and
goes on serving; the command line stops with the error. It does not continue on
the host, whose state is not the sequence's.

**What a wide batch rounds.** Up to 8 rows a product is f32, and up to 16 where
the few-row kernels take the matrix's width, which these fixtures' widths are
not. Past that it is ggml-metal's GEMM, which stages both sides as half and, on
the M5's tensor units, multiplies them in `matmul2d`'s relaxed precision. Small
random models carry that far: the delta net's state multiplies it, and the
indexer turns it into another choice of blocks. libllama's own Metal build at
the pin moves on them too. There the blocks are scored on its CPU, by default as
well: ggml-metal's `kernel_lightning_indexer` takes keys 128 wide and no others,
and these files' are 32. Frink scores them on the GPU. `qwen4exp_dense_long` has
no compress ratios, so nothing is scored there. Both were fed the golden's tokens after a prompt of
230 in one batch, on an M5 Max with an f16 cache. Distance to the CPU golden,
over the 32 steps, in logits:

| Fixture | libllama Metal: first, median, worst | frink Metal: first, median, worst | frink Metal, f32 tiles: worst |
|---|---|---|---|
| `qwen4exp_dense_long` | 0.039, 0.009, 0.13 | 0.040, 0.009, 0.13 | 0.0033 |
| `qwen4exp_long` | 0.10, 0.015, 0.10 | 0.11, 0.011, 0.62 | 0.0016 |
| `qwen4exp_merged_long` | 0.36, 0.62, 4.6 | 0.73, 0.58, 3.9 | 0.0046 |

The last column is the same run with that rounding alone taken out
(`frink_metal::tiles_as_f32`, for tests). It is the narrow batches' distance, on
either GEMM arm, so nothing else about a wide batch differs.

Where the 0.62 on `qwen4exp_long` comes from, comparing the two runs tensor by
tensor:

- The first tensor that differs is the first GEMM's output, the first layer's
  `hc_attn_down` product, by 0.0069 on values up to 14. Its input is equal to
  the bit.
- The first block choice that differs is position 135's in the first indexed
  layer: block 1 scores 9.8935 and block 27 9.8786, 0.015 apart, and half tiles
  make it 9.8751 and 9.8912. In the prompt 1 of 219 choices moves there and 12
  of 219 in the second indexed layer.
- The 0.62 is one row, position 254. There the second indexed layer keeps block
  53 in place of block 7, whose scores are 19.4898 and 19.6529 in f32 and
  19.4860 and 19.4819 after the rounded prompt. No other row is past 0.11.

On `qwen4exp_merged_long` 13 and 86 of the 219 choices move. libllama's CPU with
an f16 cache is itself 4.9 from that golden, whose cache is f32, at its worst
step.

**Q8_0 has two answers.** libllama's CPU rounds the activations to Q8_0 and its
Metal build does not, so on `qwen4exp_q8` they part by up to 12 in a logit. On
Metal frink is held to libllama's Metal (`-ngl 99`): the same 32 greedy tokens,
within 0.0024, from 6 tokens and from 230 in batches of 1, 7 and 8. With the 230
in one batch each was compared on this M5 Max as it ships: the same 32 tokens,
0.18 apart at the first, 0.033 in the median and 0.22 at worst. libllama's own
wide and narrow batches part after four tokens on this file.

## The MTP block as a drafter

`--mtp` (`--spec-type draft-mtp`) drafts with the block in the model's own file,
and `-md` with one in a file of its own, which the converter's `--mtp` writes.
The graph is `graph_mtp` (`qwen4exp.cpp:669-770`):

```text
x_s    = eh_proj([enorm(embedding of token p) | hnorm(h of p - 1)_s])   every stream s
h_p    = layer(x)          full attention with an indexer, the trunk's kind
logits = output(hc_head(h_p))
```

It differs from the heads of `qwen35`, `qwen3next` and `glm4moe`
(`frink_models::mtp`) in what passes between target and head. There `h` is one
row after the final norm. Here it is every residual stream after the last layer,
before any norm or reduction: `hnorm` is one RMS over all of them, and the
embedding is repeated for each. The block has a reduction of its own in front of
the shared output, never reads the n-gram table, and keeps K, V and index keys
of its own. The loop around it is the other heads' (`stream_head.rs`): the first
token is paired with zeros, each later one with the target's streams of the token
before it, and a drafted one with the block's own.

It runs where the target runs, whole on Metal or on the host. On Metal each batch
of the block is one command buffer, and its output for a drafted token another.

### Taking a draft back

K, V and the index keys are cut to any length. For that an indexer keeps the raw
key of every position, not only of the unfinished block, and a block cut into is
pooled again when it fills. A delta net's state and the convolution's history hold
every token at once and cannot be cut. They are copied before a block is
verified. On a rejection the copy is put back and the tokens that stay are run
again, one more forward (`rewind.rs`), as frink does for every recurrent target.
On Metal the copy is of the device's buffers and the replay is a batch there.
libllama replays inside the op, from inputs it keeps (`rs_replay`), and arrives at
the same state. Because a rejection costs a forward, the server drafts for Qwen4
only when it was told what with, not by prompt lookup as for other models.

The n-gram types (`--spec-type ngram-*`) run on the same loop, alone or in front
of the block. Refused by name for Qwen4: `draft-simple`, DFlash, DSpark and
EAGLE-3 drafts, a head of another family or width, and a file without the block.

## How it is held

- `tests/qwen4exp_graphs.rs`: libllama's first token and 32-step greedy
  decode from 6 tokens (crossing the indexer's 2 blocks of 4 while it
  decodes) and from 230, for separate tensors, merged ones, and a file
  without experts, table or blocks; libllama's own decode of a prompt cut
  inside a block and four more cuts; the f16 cache on both of ggml's
  attention kernels; an MTP file equal to the plain one; a store smaller
  than one layer's experts equal to resident, to the bit.
- `tests/qwen4exp_mtp.rs`: the block's drafts and their scores equal
  libllama's (`tools/oracle/mtp_reference.cpp`) over six rounds, for separate
  tensors with three streams and merged ones with four, whether a block is shown
  to the head before or after it is verified; greedy decoding is the same with
  and without the drafter over 24 prompts, some drafts accepted and some not,
  past the indexer's budget; after a rejection at every length the next eight
  tokens' logits are those of a sequence that never saw it, to the bit; the
  block's own file drafts the same.
- `tests/qwen4exp_mtp_metal.rs`, in CI's Metal job: the same with target and
  block on the device, and a batch that fails in a round, or in the replay, ends
  the sequence.
- `frink-server`'s `engine_serve_tests.rs` and `frink-cli`'s
  `tests/engine_drafts.rs`: the answers with the block, with its own file and
  with n-grams are those without, greedy and, on the server, sampled.
- `tests/qwen4exp_int_dot.rs`: Q8_0 experts, projections and table with a
  `.scale`, on the int-dot kernels, resident and streamed.
- `models/qwen4exp/tests.rs`: every header upstream throws on, refused by
  its key; unit tests of each part beside its code.
- `tests/qwen4exp_metal.rs`, in CI's Metal job: on the device, libllama's
  greedy tokens and logits within 0.02 for the three F32 layouts and the MTP
  file from 6 tokens, and libllama's Metal tokens and logits as closely for the
  same layouts from 230, in batches of 1, 7 and 8, and for the Q8_0 file; one batch of 230, and
  227 then 3, with the kernels as they ship on two layouts, by the median step
  and at most two other greedy choices; one wait a batch; what is refused, by
  name.
- `tests/qwen4exp_metal_f32_tiles.rs`, in the same job: one batch of 230, and
  227 then 3, with f32 tiles, on the three F32 layouts and the Q8_0 file:
  libllama's tokens, and its logits within 0.01.
- `frink-server`'s `engine_serve_tests.rs`: a batch reported as failed, at the
  prompt and inside the answer, fails its request by name and the next one is
  answered. The failure is injected; no GPU fault was provoked.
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

## Images

The converter writes the projector as `qwen3vl_merger`
(`Qwen4ExpVisionModel`, `conversion/qwen4exp.py`), the tower frink already runs
for Qwen3-VL, without deepstack: a row is one embedding, as wide as a token's.
What is new is the text model's side (`images.rs`, `placed.rs`):

- **Rows and positions part.** An image's rows share one `t` and have their
  place in its grid as `y` and `x`; the text resumes past the grid's longer side.
  K, V, the indexer's blocks, the delta nets and the convolution go by rows. The
  rotations go by positions, under the bands [11, 11, 10].
- **Block keys.** A block is cut from the rows, so it may hold the end of the text
  and the start of an image. Its key is rotated to its first row's position, with
  `t` for the fourth stream, where the row itself has 0.
- **The n-gram hash.** Every row of an image counts as `ple.image_token_id`, or as
  the end token in a file without one. A token looks back by position and finds
  the image at every position it spans. An image's row looks back by row, but
  only inside its ubatch: before that it reads the text in front of the image. So
  where an image is cut, every 512 rows as upstream's `n_ubatch`, is part of the
  answer.
- **Streams.** A row starts every residual stream, as a token's embedding does.

On Metal an image's rows go through the same command buffer as a prompt's, with
the positions uploaded once a batch. An image of more than eight rows meets the
half-precision tiles [above](#on-metal), and so it does in libllama's own Metal
build. Both were measured on an M5 Max with an f16 cache, on the committed
goldens' prompts, from the committed rows of libmtmd (`MTMD_ROWS`) and fed the
goldens' tokens (`MTMD_FEED`). Distance to libllama's CPU over the 32 steps, and
how many of the 32 greedy choices are other than the CPU's:

| Case, rows a batch | libllama Metal: first, median, worst, other | frink Metal: first, median, worst, other | frink Metal, f32 tiles: worst, other | frink from libllama, both on Metal: median, worst, other |
|---|---|---|---|---|
| `qwen4exp_large`, 16 | 0.16, 0.16, 1.4, 2 | 0.16, 0.17, 1.4, 2 | 0.0023, 0 | 0.0024, 0.0066, 0 |
| `qwen4exp_large_b5`, 5 | 0.0006, 0.0005, 0.0020, 0 | 0.0006, 0.0005, 0.0020, 0 | 0.0020, 0 | 0.0001, 0.0001, 0 |
| `qwen4exp_two`, whole | 0.15, 0.14, 1.0, 0 | 0.14, 0.14, 1.0, 0 | 0.0032, 0 | 0.0039, 0.022, 0 |
| `qwen4exp_apart`, whole | 0.015, 0.013, 0.63, 1 | 0.012, 0.010, 0.63, 1 | 0.0054, 0 | 0.0046, 0.066, 0 |
| `qwen4exp_merged_small`, whole | 0.098, 0.021, 0.19, 0 | 0.13, 0.023, 0.19, 0 | 0.0068, 0 | 0.0058, 0.037, 0 |
| `qwen4exp_merged_two_b5`, 5 | 0.0008, 0.0007, 0.0037, 0 | 0.0008, 0.0007, 0.0037, 0 | 0.0037, 0 | 0.00004, 0.0002, 0 |
| `qwen4exp_large`, whole | 0.79, 0.30, 2.3, 6 | 0.69, 0.37, 2.3, 7 | 0.0068, 0 | 0.016, 0.78, 2 |
| `qwen4exp_large_b5`, whole | 0.53, 0.30, 3.3, 6 | 0.54, 0.31, 3.2, 7 | 0.0014, 0 | 0.0045, 1.1, 1 |
| `qwen4exp_merged_two_b5`, whole | 0.13, 0.029, 0.38, 0 | 0.13, 0.017, 0.13, 0 | 0.0028, 0 | 0.0079, 0.39, 0 |

The last three are the cut cases run whole, against libllama's CPU at that batch.
On the goldens the two Metal builds choose the same token at every step. Whole,
they part at three of 96 steps, and with f32 tiles frink has the CPU's token at
all of them.

**How much a row's rounding moves.** libmtmd's own rows are up to 0.0023 apart
between CI's x86 host and an Arm Mac. libllama, given the one or the other,
answered three of the first six prompts with other tokens, one from the first
step, and random changes of that size do the same. From CI's rows frink's CPU
gave CI's tokens on all six, within 0.00023. So those three prompts were changed
to ones that both hosts' rows answer alike, the logits within 0.021. Few prompts
also stand random changes of up to 0.0023: the ones taken for `qwen4exp_large` and
`qwen4exp_large_b5` stand five of the six tried. An oracle on a third
kind of host may still give those two other tokens.

A prompt with an image is not drafted for. The CLI refuses the pair, the server
refuses `--mmproj` beside a draft model at startup and leaves an n-gram drafter
out of an image's answer: a sequence is taken back by rows and a draft goes by
position. llama.cpp does draft there, so this is a gap ([Next](#next)).

Held to libmtmd and libllama (`tools/oracle/mtmd_decode`), on synthetic files of
both tensor layouts, by `tests/mtmd_decode_graphs.rs`: one image, two side by
side or apart, one whose file names no image token, with the image whole and in
batches of five. The projector's rows are checked against libmtmd's and the
decode then takes libmtmd's own, because the random text model amplifies the
tower's rounding. On Metal every logit is within 0.007 of libmtmd's in batches of
five, and whole with f32 tiles (`tests/qwen4exp_metal_f32_tiles.rs`); the tower
there is within 0.016 (`tests/mmproj_metal_graphs.rs`). The CLI's `image_cli.rs`
and the server's `media/tests` run it end to end with frink's own rows, through
every chat route, the text decoded on the host.

## What refuses

- Every header upstream throws on, by the key's name, before a size in
  the file sizes an allocation. Also a scaled rotation, grouped experts,
  an expert width or count that differs by layer, and
  `attention.recurrent_layers` as one value.
- A file that holds the MTP head alone, as a model; `-md` takes it.
- More than one MTP block, and the drafts named [above](#taking-a-draft-back).
- `attn_qkv` on a full-attention layer and `ffn_gate_up_exps`, two merged
  forms upstream takes and its converter for this model does not write.
- Any tensor used element by element that is not F32, by its type: ggml
  has no kernel for another. A `per_layer_token_embd.scale` that is not
  F32, as upstream.
- FP8 weights (`F8_E4M3`), which `convert_hf_to_gguf.py` keeps from an
  FP8 checkpoint by default. frink has no FP8 kernels for any model.
- On the command line and the server: an offload Metal cannot do whole
  ([above](#on-metal)), `--lora`, a `q8_0` cache or K and V of two types,
  RoPE overrides, and `FRINK_EXPERT_GATE_AHEAD=1`. One request at a time.

## Next

**Drafting after an image** (#1086). llama.cpp's server takes `--mmproj` with a
drafter and drafts for the answer. It hands every image batch to the drafter
(`process_mtmd_chunk`, `server-context.cpp:1073`): the MTP block reads the image's
rows in place of token embeddings, each beside the target's streams of the row
before (`common/speculative.cpp`, `qwen4exp.cpp:669`), a draft model reads them if
its width is the same and zeros if not, and the n-gram types go by the text
tokens. frink needs a rewind by row where positions repeat, and the MTP block fed
with rows. The refusal is the same for every model with images here.

## A real file

`Qwen4-35B-A3B-UD-Q4_K_M` (35.2 GB) on an M5 Max, frink 0.92.0 beside llama.cpp
build 12977, on 26 prompts of 31 to 1949 tokens. For each prompt, the worst
difference in log-probability over llama.cpp's most likely next tokens (those above
-4), then the mean over the prompts:

| Compared | Mean | Median | Largest | Same first token |
|---|---|---|---|---|
| llama.cpp's CPU and Metal | 0.34 | 0.25 | 1.36 | 22 of 26 |
| llama.cpp's CPU, `-ub 512` and `-ub 64` | 0.21 | 0.19 | 0.71 | 25 of 26 |
| Metal, llama.cpp and frink | 0.23 | 0.20 | 1.01 | 24 of 26 |
| CPU, llama.cpp and frink | 0.38 | 0.33 | 1.08 | 21 of 26 |

The differences do not grow with the prompt. On Metal frink is nearer to llama.cpp
than llama.cpp's two backends are to each other; on the CPU it is a little further.
Where the first tokens differ, llama.cpp's own margin between its first two is 0.29
at most. On four short prompts the 64 greedy tokens on Metal have llama.cpp's text,
and on the CPU one of four has. So a difference between a K-quant file's answers is no
evidence of a bug by itself, and none of a match either: the synthetic F32 and Q8_0
fixtures stay the proof. The MTP block and the projector of the real model have not
been run.
