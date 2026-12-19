# Mistral 5 (`nemochonk`)

North-star items 7 (#406) and 9 (#538); tracked in
[#885](https://github.com/antonellof/frink/issues/885). Mistral 5 Nano
(95B, 7B active) and Flash (422B, 24B active) are one architecture. Read
against `src/models/nemochonk.cpp`, `delta-net-base.cpp`,
`llama-graph.cpp` and `conversion/nemochonk.py` at the pin (`752103e9`).

**State.** Served as a text model on the host CPU, held to libllama on
four synthetic fixtures and compared with it on the real Nano file
([below](#on-the-real-nano-file)). Flash has not been run.

## What the graph needs

| Part | Upstream | Here (`frink_models::models::nemochonk`) |
|---|---|---|
| Residual | three streams per token. A sublayer reads `sum(read[s] * stream[s])` under an RMS norm and writes `mix @ streams + write x out`. The weights are numbers in the file, the same for every token, so this is not `deepseek4`'s hyper-connection, which computes its gates from the streams. The product follows the stored type: the converter leaves the mixes BF16, and ggml then rounds the streams to bf16 on every write | `streams.rs` |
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

**Roundings.** On an M5 Max every intermediate of the plain and the MXFP4
fixture equalled libllama's on a 30-token prompt, with an f32 and with an
f16 cache. Getting there took four fixes outside the graph, each found by
dumping every node: the delta net's key norm (`gdn_l2_norm`), softplus as
`log1pf(expf(x))`, ggml's plain product for a Q8_0 weight of 2 or 6 rows,
and its repacked cell for MXFP4 (ADR 0009). An ulp from any of them shows
as nothing until an int8 activation rounds the other way. The fifth, the
product of a BF16 mix, came from the real file
([below](#on-the-real-nano-file)), after which the MXFP4 fixture took that
file's types. Unit tests hold each fix.

For the same reason libllama's x86 and arm64 builds part on the MXFP4
fixture, so `tools/oracle/parity.py` compares it with the libllama of the
host, and its golden is on a prompt where the two agree (ADR 0009).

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
- A stream matrix stored as anything but F32 or BF16, and any tensor used
  element by element (norms, biases, the convolution) that is not F32:
  ggml's product depends on the stored type, or has no kernel for it.
- Any offload: `-ngl` above 0, `-ngl all`, `-dev` naming a device. There
  is no device path yet.
- `--lora`, RoPE overrides, a `q8_0` cache, slots, a KV pool and the
  prefix cache, as on the other dedicated engines.
- Images. llama.cpp has no projector for them at the pin.

## Replies

`frink-server` reads `[TOOL_CALLS]name[ARGS]{...}` as tool calls and
`[THINK]...[/THINK]` as reasoning on its three chat routes, as
`common/parsers/ministral3.cpp` does; the rules are in
[`API.md`](../API.md#ministral-3-and-mistral-5). The oracle is
llama.cpp's own chat code: `tools/oracle/chat_parse.cpp` reads the
outputs in `crates/frink-server/tests/llama_replies/cases.json`, whole
and a character at a time, and `frink-server`'s `llama_replies` tests
hold both answers at every cut of the text.

On the real Nano file, at temperature 0 on `/v1/chat/completions`, a
request with one tool came back as a thought and one call, and a streamed
question as a thought and an answer. Put back between their markers, the
streamed parts equal the text the model wrote, byte for byte.

Found on the way: the pinned parser never refuses a reply. Its grammar
has no end anchor, so text between two calls silently loses the second
call. llama-server does not meet this, because a grammar constrains its
output from `[TOOL_CALLS]` on even under `tool_choice: "auto"`. So does
frink-server (#898,
[`API.md`](../API.md#tool-calls-under-auto)).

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
matter only when the 2048th best score is itself 0, which happens on the
real file ([below](#on-the-real-nano-file)).

## On the real Nano file

`NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (53 GB) on an arm64 Mac,
`frink parity` against libllama at the pin. "Branch" is this code at
`49b7edb6`. "Scratch" is an earlier build: the engine at `d0d01eb9`, the
GGUF parser fix of #892, without which the file does not load, and a
trial patch of the BF16 mix product.

| Prompt | Build | Cache | libllama's threads | Greedy steps | First token, KL | Worst step, KL | Verdict |
|---|---|---|---|---|---|---|---|
| 6 tokens | branch | f16 | default | 16 | 0 | 0 | MATCH |
| 480 tokens | scratch | f16 | one | 4 | 0 | 0 | MATCH |
| 1,835 tokens | scratch | f16 | one | 4 | 0 | 0 | MATCH |
| 2,786 tokens, past `indexer.top_k` | branch, and scratch | f16 | one | 8 | 1.074e-4 | 7.900e-4 | MATCH |
| 2,786 tokens | scratch | f16 | default | 8 | 1.074e-4 | 7.713e-4 | MATCH, top-10 overlap 10/10 |
| 6 tokens | scratch | f32 | default | 8 | 4.383e-4 | 1.433e-3 | DRIFT |

The tokenizer matches on all 23 cases, with and without `parse_special`.
"The capital of France is" continues " Paris. It is the largest city in",
with the experts streamed through an 8 GB cache.

**The long prompt's gap is tied indexer choices and nothing else.** In one
of the eight attention blocks (22) the score at the cut is exactly 0 in 152
of 738 choosing rows, with more zeros than fit. frink keeps the lower
positions and libllama what `std::partial_sort` leaves, up to 162 positions
apart. A scratch build with libc++'s order is KL 0 on the first token and
all 8 steps. frink keeps its rule, because the C++ standard leaves that
order open (ADR 0009).

**The f32 cache's gap is the listed deviation.** libllama casts an f32
cache to f16 before flash attention, so its logits with the two caches are
byte-identical on this model; frink keeps f32 (ADR 0009). That row compares
frink's f32 with libllama's f16.

The first run of the 6-token prompt was DRIFT, 2.341e-3 nats on the first
token and 2.558e-3 at worst. The file stores `hc_*_mix` as BF16, whose product
rounds the streams too; frink widened the mixes and took the F32 product.
Every fixture stored them as F32, so none could show it.
`nemochonk_mxfp4_tiny` now carries the real file's types.

Not run on x86, and Flash not at all. To repeat or extend it:

```bash
frink parity -m NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf --decode-steps 16 \
  --dumper target/llama_logits --dumper target/llama_logits_scratch
FRINK_EXPERT_CACHE_BYTES=8000000000 frink \
  -m NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  -p "The capital of France is" -n 32 --temp 0 --no-cnv -ngl 0
```

`--prompt-tokens` sets a longer prompt for `parity`.

## Upstream after the pin

None of these is followed, and none should be before the pin moves.

- ggml-org/llama.cpp PR 35052: the MTP head as a draft model.
- PR 35206: rollback of the recurrent state.
- PR 35176: `n_kv_max`, the cells a graph sees. It touches the count that
  decides when the indexer's mask is built; re-read `attend.rs` against
  it.

## Next

1. Metal kernels for the delta product and the masked attention, then
   CUDA.
2. The MTP head as a draft, once the pin has PR 35052.
