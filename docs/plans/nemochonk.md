# Mistral 5 (`nemochonk`)

North-star items 7 (#406) and 9 (#538); tracked in
[#885](https://github.com/antonellof/frink/issues/885). Mistral 5 Nano
(95B, 7B active) and Flash (422B, 24B active) are one architecture. Read
against `src/models/nemochonk.cpp`, `delta-net-base.cpp`,
`llama-graph.cpp` and `conversion/nemochonk.py` at the pin (`752103e9`).

**State.** Served as a text model on the host CPU, held to libllama on
four synthetic fixtures. **No real checkpoint has been run.**

## What the graph needs

| Part | Upstream | Here (`frink_models::models::nemochonk`) |
|---|---|---|
| Residual | three streams per token. A sublayer reads `sum(read[s] * stream[s])` under an RMS norm and writes `mix @ streams + write x out`. The weights are numbers in the file, the same for every token, so this is not `deepseek4`'s hyper-connection, which computes its gates from the streams | `streams.rs` |
| Recurrent layers (`head_count_kv` 0) | a gated delta product: a 4-tap convolution over the projected queries, keys and values, SiLU, then three updates of one fast-weight state per token. The decay applies before the first update, clamped to `ssm.decay_min` when that is negative, and the query reads after the last. Keys are 128 wide and values 64, padded with zeros into a square state. The output is gated first and normed per head after | `gdp.rs`, over `frink_core::gdn::delta_product_step` |
| Attention layers (`head_count_kv` 1) | many query heads over one K and V head, no position encoding, over the `indexer.top_k` positions a lightning indexer keeps | `attend.rs`, over `sparse_index.rs` |
| FFN | `relu(16 * tanh(x / 16))^2`, ungated, in the dense FFN, the shared expert and the routed experts. The bound is soft: it bends every positive activation, not only those past 16 | `moe.rs`, `GluAct::ReluSqrTanh` |
| Experts | sigmoid scores, `exp_probs_b` added to the score or to the logit (`router_bias_space`) for the selection only. The experts work in `moe_latent_size`; their sum is RMS-normed and projected up. The router and the latent projection read the streams before the layer's mixer writes; the shared expert reads the FFN's own input | `moe.rs`, over `routed_batch.rs` |
| MTP | one block past the trunk, which the text graph does not run | `load.rs` |

A layer may have no FFN. The expert count used and the FFN widths may
differ by layer. The delta state cannot be rewound, so the engine takes
tokens in order and has no prefix reuse.

**When the indexer starts.** Upstream builds the mask once the cells a
graph sees, the used ones rounded up to 256, pass `top_k`. Cells the
causal mask hides score `-inf`, so a token keeps every position until it
has more than `top_k` visible ones; the rounding does not show. The
indexer's keys are cached from the first position.

## How it is held

- `tests/nemochonk_graphs.rs`: libllama's first token and 32-step greedy
  decode from 6 tokens (crossing the indexer's top-k of 12 while it
  decodes) and from 230, for both bias spaces; four ways of cutting the
  prompt into batches; the f16 cache on both of ggml's attention kernels;
  an MTP file equal to the plain one; a store of a sixth of the expert
  bytes equal to resident, to the bit.
- `tests/nemochonk_int_dot.rs`: MXFP4 experts with Q8_0 projections, as
  the converter writes them, on the int-dot kernels, resident and
  streamed.
- The oracle's `frink parity` on the four fixtures.
- The chat template, rendered by libllama for the 13 request shapes of
  `crates/frink-server/tests/llama_renders`, and the `tekken-num3`
  pre-tokenizer, held to libllama's splits (`tools/oracle/regex_split.py`,
  3074 texts).

**Bit for bit on arm64.** On an M5 Max every intermediate of the plain
and the MXFP4 fixture equals libllama's on a 30-token prompt, with an
f32 and with an f16 cache. Getting there took four fixes outside the
graph, each found by dumping every node: the delta net's key norm
(`gdn_l2_norm`), softplus as `log1pf(expf(x))`, ggml's plain product for
a Q8_0 weight of 2 or 6 rows, and its repacked cell for MXFP4 (ADR
0009). An ulp from any of them shows as nothing until an int8 activation
rounds the other way, so the 6-token prompt matched before the fixes
while others did not. `tools/oracle/parity.py` runs one that did not
(`ULP_PROMPT`). It is compared with the libllama of the host, not with a
golden, because libllama's x86 and arm64 Q8_0 kernels add in different
orders and part on it (ADR 0009). Unit tests hold each fix.

A position that no indexer head likes scores exactly 0, and the order of
equal scores is open in `ggml_top_k` (ADR 0009). The first version of the
fixtures had four indexer heads, hit such ties, and drifted from libllama
from the first one on. The checked-in ones have sixteen. A prompt that
repeats with a short period can still tie: its positions get identical
keys.

## What refuses

- Every header upstream throws on, by the key's name, before a size in
  the file sizes an allocation; and grouped expert routing.
- A file that holds the MTP head alone. Drafting with the head is not
  served (`--model-draft` is refused).
- Any offload: `-ngl` above 0, `-ngl all`, `-dev` naming a device. There
  is no device path yet.
- `--lora`, RoPE overrides, a `q8_0` cache, slots, a KV pool and the
  prefix cache, as on the other dedicated engines.
- Images. llama.cpp has no projector for them at the pin.

**Not parsed in replies yet.** The prompt is llama.cpp's, tool turns
included, but the model answers with `[TOOL_CALLS]name[ARGS]{...}` and
`[THINK]...[/THINK]`, and `frink-server` reads neither form: its Mistral
parser expects the older JSON array. Both arrive as text in `content`.

## Memory, and how Flash would run

The Nano figures are from the header of a real MXFP4 file; the Flash ones
are estimates from its parameter count.

| | experts | everything else | file |
|---|---|---|---|
| Nano, 95B | 47.92 GB | 5.45 GB | 53 GB |
| Flash, 422B | about 210 GB | 20 to 45 GB | 230 to 260 GB |

Nano's file has 1048 tensors in 40 blocks and no MTP block, which ships as
a file of its own. `indexer.top_k` is 2048, with 4 indexer heads of 128;
attention has 16 query heads of 256. The router bias goes on the score,
there is no `ssm.decay_min`, and the `hc_*_mix` matrices are BF16.

Four indexer heads make exact ties at score 0 likely (see above). They
matter only when the 2048th best score is itself 0, so a first difference
from libllama just past 2048 tokens should be checked for one before
anything else.

Flash does not fit in 128 GB. Everything but the experts stays in
memory, and the experts come from disk through the store of
[`out-of-core-moe.md`](out-of-core-moe.md), which turns itself on when
the weights do not fit. `FRINK_EXPERT_CACHE_BYTES` sets its size. An
expert has no gate tensor, so a slot holds its up and down matrices
only. Streaming is slower than memory, and no speed has been measured.
The delta state is `group_count * 64 * 128` floats per recurrent layer
whatever the context; attention layers keep one K and one V head, and
the indexer's key, per position.

## Checking a real checkpoint

Nobody has done this. With a Nano file on a fast local disk:

```bash
frink inspect NemoChonk-Nano-95B-A7B.gguf
frink parity -m NemoChonk-Nano-95B-A7B.gguf --decode-steps 16 \
  --dumper target/llama_logits --dumper target/llama_logits_scratch
FRINK_EXPERT_CACHE_BYTES=16000000000 frink -m NemoChonk-Nano-95B-A7B.gguf \
  -p "The capital of France is" -n 32 --temp 0 --no-cnv -ngl 0
```

Use a prompt longer than the file's `attention.indexer.top_k` for one of
the parity runs (`--prompt-tokens`), or the indexer never chooses.

## Upstream after the pin

None of these is followed, and none should be before the pin moves.

- ggml-org/llama.cpp PR 35052: the MTP head as a draft model.
- PR 35206: rollback of the recurrent state.
- PR 35176: `n_kv_max`, the cells a graph sees. It touches the count that
  decides when the indexer's mask is built; re-read `attend.rs` against
  it.

## Next

1. A real Nano file against libllama (the commands above).
2. Metal kernels for the delta product and the masked attention, then
   CUDA.
3. The `[ARGS]` tool calls and `[THINK]` blocks in the server's reply
   parsers.
4. The MTP head as a draft, once the pin has PR 35052.
