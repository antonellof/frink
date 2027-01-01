# Faster serving: drafters, overlap, kernels, several GPUs

The design of roadmap items 17 and 22 to 25. Metal and the CPU come first:
they can be checked on our own hardware. llama.cpp at the pin stays the
reference for tokens and for the names of the options.

One rule covers every step: none of them changes an answer. A drafted,
overlapped or split run gives the greedy tokens of the plain one, up to the
near ties that
[ADR 0009](../adr/0009-numerics-follow-ggml.md) describes. Speed is
measured by a person on a quiet host
([ADR 0006](../adr/0006-measurement.md)).

## 1. Drafters

All of them propose through `speculative::Drafter`, and one rule keeps a
draft: `accept_draft`, on the private loop, in the continuous batch and in
`frink run`.

| Step | State |
|---|---|
| The five `ngram-*` types | Done, `frink_models::ngram_draft` |
| `draft-mtp`, the prediction head in the target's own file (#533) | Done for six families in `frink_models::mtp` and for `qwen4exp` on its own engine ([`qwen4exp.md`](qwen4exp.md)). Chained heads (`step35`, `mimo2`, `hy-v3`), `nemotron_h_moe` and a reduced vocabulary (`d2t`) are refused |
| `draft-mtp` with Gemma 4's assistant | On `frink run`, on the CPU, `frink_models::models::gemma4_assistant`. Left (#1141): a batched forward of the Gemma 4 host body, without which it saves no time; Metal, where every Gemma 4 is refused with a draft, one without `attn_v` too since #1198, because the target's K/V and hidden rows have to come off the device; and the server, whose engine loop is Qwen4's |
| `draft-eagle3`, a small model that reads the target's layers | Done, `frink_models::eagle3`, on the MTP head's loop (`stream_head`) |
| Trees of drafts | Not planned: llama.cpp's EAGLE-3 driver drafts one line, so there is no reference for a tree |
| `draft-dspark`, on the DFlash code | Done, `frink_models::dflash::markov`. The DeepSeek-V4 and Mistral Large 4 backbones, the recurrent Markov head and sampled drafts are refused or not used |

A drafter that reads the target's stream is a
`tapped_drafter::TappedDrafter`: the loops show it every position the target
decodes and take back the rejected ones. An MTP head runs as a decoder of one
layer, so its KV may live on the Metal device and is rolled back with
`Decoder::truncate_kv`, which an autoregressive draft model does not do yet: that
one is still refused on Metal. An EAGLE-3 layer attends over a token and a row
side by side, which no other layer does, so it has a small forward of its own
with its KV in host memory.

## 2. Overlapped scheduling

It needs a device step for the whole batch, so that came first: on Metal the
batch decodes in one command buffer, each sequence a lane of the prefill stack
over its own KV (`decoder/metal_multi_seq.rs`, #1081). A model the stack does
not serve whole, and paged KV, still attend on the host there.

Then the overlap, in two parts. The switch is `FRINK_CB_OVERLAP`, and the
answers are the same both ways.

1. Done: a token's text is decoded, held to the stop strings and sent beside
   the forward that feeds it (`serving/batch/overlap.rs`). A row that a stop
   string ends has one step thrown away. The tokens a speculative block settles
   are still told at once, since the next draft is held to them.
2. Done on Metal: a step is launched before the last one's tokens are read
   (`serving/batch/ahead.rs`, `decoder/greedy_steps.rs`). The embedding, the
   layers, the final norm, the head and a greedy argmax run in the batch's own
   command buffer, and the next step reads its tokens from the buffer the last
   one wrote. A row that ends has at most one step thrown away, and its KV
   rows are taken back.

   It is for a batch whose every row is greedy, with no grammar, penalty,
   logit bias, probabilities or reasoning budget, over contiguous KV. A row
   that drafts is left out too, because a draft is made from the token before
   it, and the server drafts by prompt lookup unless told not to: so today
   this needs `--spec-type none`. The model has to run whole on the prefill
   stack, with a quantized embedding table that is neither scaled nor normed,
   an RMS final norm, experts that are not streamed, and logits nothing
   changes after the head (no bias, cap, scale or padding). Any other step
   runs as before.

   The set of rows is fixed while steps are in flight. Nothing more is
   launched once a row ends, a request or a cancellation arrives, or a row
   has no room in its device KV or its blocks, so admission, eviction and
   prefill never meet a running step. If the device reports that a step
   failed, that step and the one after it are not used, the step runs again
   the ordinary way, and the worker launches none ahead from then on.

   Speed is not measured. Left: choosing between a drafted block and a step
   launched ahead, and rows that sample.

## 3. Kernels

Check [`KERNELS.md`](../KERNELS.md) first ([ADR
0010](../adr/0010-coverage-before-speed.md)). Candidates, on Metal and the CPU:
attention over paged KV without a copy, latent (MLA) attention, grouped expert
matrix products, the gated attention of Muse Glimmer, top-k and sampling on the
device, batched dense layers (#928), one CPU worker pool (#27), and command
buffers recorded once and replayed, which is what CUDA graphs (#537) are on
NVIDIA.

## 4. Models

In this order: Qwen3.8-27B (`qwen35`, which runs), with images and its
prediction head; GLM-5.3-Flash
([`glm5-next.md`](glm5-next.md), which runs on the CPU and Metal); Qwen3.8-Flash-Next
([`qwen4exp.md`](qwen4exp.md), which runs on the CPU and Metal); GLM-5.3 (`glm-dsa`); DeepSeek V4.1 Flash
([`deepseek4.md`](deepseek4.md)) on Metal and with images. Each is held to
libllama on a synthetic file. Only the first fits our Mac whole.

## 5. Several GPUs

Splitting tensors, experts and attention over 1 to 8 ranks. The split and the
exchange are written against a transport trait and tested with several ranks
in one process on the CPU. The NVIDIA transport and its tests wait for
hardware, as do CUDA graphs and the CUDA side of section 3.
