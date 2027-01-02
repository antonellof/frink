# Feature status

What is built, how far it goes and what it was checked on. The
[guides](guide/introduction.md) show how to use it.

Frink is a pure-Rust GGUF inference engine for dense and MoE models.
Weights stay quantized in the mmapped file and are dequantized inside
the matvec. Backends: CPU, Apple Metal and CUDA, plus an opt-in Vulkan
backend.

## Models

Every architecture in `capability::AUDITED_GENERIC_GQA` runs with a
benchmark row, a pinned logit comparison against `libllama`, or a
fixture behind it (the README states the count, which a test pins).
Architectures read but not audited stop with an error naming what is
missing. `frink archs` prints the list; [`MODELS.md`](MODELS.md) says
what runs, what refuses and why.

Speed against llama.cpp is in
[`benchmarks/RESULTS.md`](../benchmarks/RESULTS.md), one row per host,
backend and checkpoint. Most rows are marked stale (measured on an
older build). On them Metal is level on prefill and ahead on decode,
CPU is behind on prefill, and CUDA is behind on both.

| Shape | Examples |
|---|---|
| Dense GQA, MoE | Llama 3.x, Qwen2.5/3, Gemma-2/3, Mistral, Phi-4-mini, SmolLM2, OLMoE, Mixtral |
| MLA, with and without the absorption optimization | DeepSeek-V2/V3, Mistral-Large-3, PLM, MiniCPM3 |
| Dedicated engines | Gemma-4 (per-layer embeddings, shared KV; on Metal, the fused dense decode and prefill stacks, the whole prompt batched), and on the same engine Gemma 3n (four residual streams, on the same stacks) |
| Speculative drafts | An autoregressive draft GGUF, prompt lookup, llama.cpp's five `ngram-*` types, the model's own MTP head (six families), and DFlash, DFlash2 and DSpark block drafts (llama.cpp's `dflash` architecture) |
| Sliding-window attention: per layer, per-layer arrays, chunked | Gemma-2/3, gpt-oss, Llama 4, Mistral, Cohere2 |
| Recurrent blocks at the attention site | Mamba-1 and Mamba-2 (Jamba, FalconMamba, Granite 4.0, Nemotron-H, Falcon-H1), short convolutions (LFM2), gated delta nets (Qwen3.5, Qwen3-Next), lightning attention (MiniMax-01), PLaMo-2 |
| Position encodings other than NEOX RoPE | NORM RoPE, partial rotary, two rotary widths, per-layer RoPE gates, YaRN and LongRoPE, RoPE factor tensors applied only where llama.cpp's graph applies them ([`MODELS.md`](MODELS.md#rope-factor-tensors)), M-RoPE on text positions, learned absolute tables (GPT-2, StarCoder), ALiBi (BLOOM, MPT, Refact, Jais, Baichuan-13B), no rotation at all |
| Norms | RMS and LayerNorm, each with and without weights and biases, pre/post/both, per-head and per-head-distinct QK norms, norms inside the sublayers (BitNet), weightless embedding norms |
| Residual topologies | Sequential, parallel (`x + attn(norm x) + ffn(norm x)`), normed-input (MiniMax-01), skip streams, the same physical layers run more than once (Nanbeige) |
| FFN activations | SwiGLU and its clamped forms, GeGLU, ReGLU, ungated GELU and ReLU-squared, xIELU, per-layer activation parameters |
| MoE routing | Softmax and sigmoid, router biases, expert-weight scales and norms, shared experts, a dense FFN summed with the routed output (Arctic, Grok-2), routing on the raw layer input (SmallThinker), the weight on the expert's input (Llama 4), interleaved experts |
| Attention extras | Sinks, gates (sigmoid and softplus), per-position temperature, logit softcaps, split K/V head widths, MTP blocks skipped inside `block_count` |
| Encoders | BERT, nomic-bert and its MoE, ModernBERT, jina-bert-v2 (ALiBi), jina-bert-v3, NeoBERT and EuroBERT (pre-norm RMS), and T5's encoder for `/v1/embeddings`; a cross-encoder rank head for `/v1/rerank` and `/v1/score` |
| Encoder-decoders | T5 and Flan-T5 on `frink -m`, with cross-attention. The server refuses them by name |
| Images | An mmproj beside the text model (`--mmproj`), on CPU and Metal builds: Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Qwen4, Gemma 3, Pixtral, LLaVA 1.5, Muse Glimmer (1.0 and 1.5), and Idefics3 (SmolVLM), InternVL, LLaVA 1.6 and MiniCPM-V (2.5 to 4.5) with their tiles ([CLI](CLI.md), [API](API.md), [MODELS](MODELS.md)) |
| Hugging Face directories | `-m <dir>` reads `config.json` + safetensors + `tokenizer.json` or a SentencePiece `tokenizer.model` as the GGUF llama.cpp's converter writes, byte for byte: BF16 and F16 Qwen2, Qwen3 and Llama (Mistral through the same converter class, llama3 RoPE included) today, everything else refused by name ([`MODELS.md`](MODELS.md#hugging-face-directories)). Quantized safetensors (FP8, GPTQ, AWQ) are not read yet (#539) |
| Quantization beyond llama.cpp's | PrismML `PTQ1_0` with a folded Hadamard rotation, verified on the real Ternary-Bonsai-2-27B checkpoint |

Mistral 5 Nano matches libllama on its real file with the default f16 cache
([`plans/nemochonk.md`](plans/nemochonk.md#on-the-real-nano-file)) and has no
measured speed, so it is not in the table. GLM-5.2, GLM-5.3-Flash, GLM-5.4, Kimi Linear, Kimi K3, Kimi K3.1, Ling 3.0, Raon-1 mini, Xing 4.0, Hy4, Hy4 Flash, MiniMax-M3, Qwen4, ZAYA1, Metis 1.6, dots3-note, Mistral Large 4, DeepSeek-V3.2 and V4.1
have not run end to end on a real checkpoint, and DeepSeek-V4 has with no speed
measured, so they are not either. All of them match libllama on synthetic files shaped
like the converter's.

Limits that affect model choice:

- On Metal, Llama 4 runs on the host path: its chunked window does not
  fit the fused launches. gpt-oss runs on the fused stacks (#627): two
  command buffers per decode token (the GPU starts on the first layers
  while the rest encode) and one per prefill chunk, with its sinks,
  biases, sliding window and clamped SwiGLU on the device. CUDA's
  resident stack runs it too.
- Gemma-4 on Metal runs the fused dense stacks, level with llama.cpp
  on prefill and decode.
- The Metal decode agrees with the CPU within rounding on every graph
  fixture (`tests/decode_step_graphs.rs`, run by CI), both over an f16
  cache with flash attention.
  A batch of 2 to 16 tokens takes ggml-metal's few-row kernels, in f32,
  under its own per-kind rule, and a routed expert's batch of fewer than
  32 tokens runs `mul_mv_id`, in f32 too (`frink_metal::few_row`, #902,
  #909).
- A recurrent model gets no prefix-cache reuse, since its state cannot
  be truncated mid-sequence: no stored prefix, no shared pages of a
  paged store and no slot files, which hold K and V rows only. LFM2's
  convolution keeps its inputs as rows, so its pages are shared. A
  recurrent model can be a speculation target (state checkpointed before
  each verify, replayed after a rejection) on the CLI, the server's
  private loop and, when a drafter was named, in the continuous batch,
  but not on the paged store, and it cannot be a draft.

## Backends

| Backend | Capabilities |
|---|---|
| **CPU** | Dense and MoE. An integer dot against quantized activations for every weight kind (ggml's `vec_dot_type`, ADR 0009), with AVX2 and NEON bodies, in decode and prefill alike on every host; on by default in both binaries, `FRINK_CPU_INT_DOT=0` selects the f32 path. Interleaved Q4_Kx8 / Q8_0x4 GEMV, a Q8_0x4 batch GEMM for prefill, and a thread pool sized to the performance cores. Attention over the f16 KV cache is ggml's CPU flash attention (the one-chunk kernel under 64 query rows and in decode, the tiled f32 kernel from 64), and over a `q8_0` cache (`--ctk q8_0`) the one-chunk kernel at every width, and RoPE takes ggml's angles, so pure Q2_K, Q3_K and Q8_0 checkpoints match libllama bit for bit (#584) |
| **Metal** | FA-vec attention (decode d=64/96/128/256/512, and prefill in the steps of ggml-metal's vector kernel for fewer than 20 tokens, d=32 too), concurrent FFN/QKV encode, fused MoE groups, `mul_mv_id` / `mul_mm_id` prefill. Every decode and prefill attention kernel (the tensor one included) takes attention sinks and a sliding window, so a windowed layer's prefill chunk may be any length; the MoE decode stack and the prefill stack carry gpt-oss's `wo` bias, router bias, expert biases and clamped SwiGLU. On an M5 the prefill GEMMs (dense and MoE) and prefill flash attention run on the GPU's matrix units through the Metal 4 tensor API, as llama.cpp's tensor kernels do (`FRINK_METAL_TENSOR`); quantized KV (`q8_0` / `fp8` / `q4_0`, the last with a Hadamard rotation on K). A gated delta-net model (Qwen3.5 dense and MoE, Qwen3-Next, Bonsai) prefills a prompt batch as one command buffer and decodes a token with one wait, the residual resident across the stack: the recurrent layers, the attention layers between them with their QK norms, RoPE and gated attention against the sequence's f16 KV mirror, a routed FFN with its shared expert, and, in decode, the output head. An LFM2 short-convolution hybrid, a Mamba, FalconMamba or Mamba-2 model, Granite 4.0 hybrid and Falcon-H1 prefill a prompt batch as one command buffer (the conv, Mamba-1 and Mamba-2 layers with their GEMMs, batched conv and scan, the attention layers between them whole, Falcon-H1's attention beside its Mamba-2 block) and decode a token as one command buffer (the dense stack runs the same blocks as token mixers), on layers with or without an FFN, the recurrent state advanced in place in host memory and a conv layer's history handed back to its host cache. Quark runs on the same two launches, whole or not at all: its convolution beside attention, the first layer's values mixed into the others', `relu(gate)^2 * up` and a factor for each side of a residual add (`crate::decoder::whole_run`). Granite's `residual_scale` and `attention.scale` and FalconMamba's dt/B/C norms are uniforms of both launches. Inkling 2 runs a request whole on the device (`frink_metal::inkling`): every slot's f16 K/V and conv state resident, each token one command buffer and one wait, the relative-bias attention reading the per-head bucket table in the FA-vec kernel, the depth mix, short convolutions, sigmoid top-k routing, `situ` experts and loop controllers as kernels of their own. Qwen4 does too (`frink_metal::qwen4exp`), a prompt batch or a token in one command buffer: the prefill stack's delta net, attention and FFN between its own kernels for the residual streams, the choice of blocks and the n-gram gate. The continuous batch decodes on the device as well, all its requests in one command buffer, for a model whose whole stack runs there; paged KV and the hybrids attend on the host in a batch |
| **CUDA** | Resident weights and a resident stack for prefill and decode (`--features cuda`): norms, QKV bias, QK norm, RoPE, attention, SwiGLU or GeGLU and residuals on the device, K/V rows back to the host cache through page-locked memory. Prefill multiplies `Q8_0` and `Q4_K` on the int8 tensor cores and the other kinds on the f16 ones, and a prefill batch's attention runs on the tensor cores at head widths 64, 128 and 256 (`sm_80` and up). Decode matvecs for `Q4_K`, `Q6_K`, `Q8_0` and `MXFP4` dot a q8_1 activation with `dp4a`, as llama.cpp does. Routed MoE layers route on the device for plain softmax and gpt-oss routing, and a prefill batch's experts run as one grouped GEMM per projection. gpt-oss runs with its sinks, biases and clamped SwiGLU on the device. A routed layer that falls out of the stack -- shared experts, a down scale, a dense bias, a router that reads anything but the normed FFN input, or one whose experts were not packed contiguously at load -- runs its routed experts on the device through the stack's own launches (`frink_cuda::prefill::launch_routed`) rather than one host matvec per expert; a latent layer or a per-slot input weighting keeps the host path. `FRINK_CUDA_GRAPH=1` replays a decode token from a CUDA graph; it is off by default and has not run on a GPU |
| **ROCm** | The CUDA backend's code and kernels compiled for AMD RDNA and CDNA GPUs over HIP (`--features rocm`, exclusive with `cuda`; `--device rocm`), as llama.cpp's `ggml-hip` is `ggml-cuda`. Prefill and decode take the generic bodies: the int8 and f16 tensor-core GEMMs and the tensor-core attention are NVIDIA PTX and never selected on AMD; graph replay is refused. Compiles in CI and every kernel compiles for every RDNA and CDNA target there; **it has not run on an AMD GPU**: see below |
| **Vulkan** | Matvec, prefill GEMM and embedding gather for every weight kind, resident weights, and a decode and prefill stack (`--features vulkan`, opt-in with `--device vulkan` or `FRINK_VULKAN=1`). Correct, not yet faster than the CPU: see below |

[`KERNELS.md`](KERNELS.md) shows which quant kinds each backend runs per
op (matvec, GEMM, `get_rows`) and which fall back to the host. It is
generated by `frink caps --kernels` and a test fails when it drifts. A
fallback prints a `NO KERNEL` line at load, and `frink inspect-plan`
lists the tensors of one GGUF that would take one.

### Vulkan

GLSL shaders in `crates/frink-vulkan/shaders`, compiled SPIR-V
committed beside them. Each kind is tested against its `frink_quant`
scalar twin on a real device (M2 Pro through MoltenVK) and on lavapipe
in CI. Weights stay resident.

The stack runs a run of layers per submission (one per 26 layers on a
deeper model), for decode or prefill: pre-norm (RMS, LayerNorm,
weightless or biased), QKV and output projection biases, QK norm, RoPE
with `mscale`, an f16 KV mirror, sliding and chunked attention windows,
score softcapping, Qwen3.5's output gate in `wq`, `wo`, post-norm,
SwiGLU or GeGLU, and residuals. A gated delta-net layer with a dense FFN
(Qwen3.5) runs in the same submission (#720): its four projections,
the gates, the causal conv, the delta
rule with the l2 norms of q and k, the gated norm and `ssm_out`, a
prefill batch stepping the recurrence one token at a time as
ggml-vulkan does. K and V rows and the recurrent state go back to the
host cache, which stays the authority. A layer it does not serve
(attention sinks, routed experts, a conv wider than
8 taps, a delta-net head wider than 256, or an attention layer under
`--ctk f32`) runs on the host with its matvecs offloaded, as does every
layer of a model with any other recurrent block (a short convolution, Mamba) or with
attention at other head counts. The output head is not in the stack: a
quantized one is a matvec with a submission of its own, so such a model
waits twice per token.

It is held to the CPU and llama.cpp's decode goldens on lavapipe
(`decode_step_graphs::vulkan_decode_matches_cpu_and_llama_cpp`). The
same gate passed on an NVIDIA GB10 (driver 580.178.04), where the
biased Pangu Embedded fixture used one submission for the prefill and
one per decode token, with a worst logit delta of `1.96e-5` against the
CPU with the same f16 KV. `frink parity` is MATCH on Llama-3.2-3B
Q4_K_M at a 300-token prompt.
It stays opt-in until measured against the CPU on rented hardware (ADR
0006). It gives AMD and Intel GPUs a path, including ones ROCm does not
support. The `frink verify --backend vulkan` result #409 closed on
(Llama-3.2-1B Q8_0 and Q4_K_M) is void: until #651 the verify children
never set `FRINK_VULKAN`, so that run compared the CPU with itself, Vulkan
with itself, or Metal with the CPU. With the routing fixed, Qwen3-1.7B
Q8_0 is token-identical to the CPU on MoltenVK (Apple M5 Max) for 128
tokens after a 5-token and after a 300-token prompt, and for 256 after a
17-token one. The Llama-3.2-1B Q8_0 and Q4_K_M runs must be re-taken.
What is left is #651.

### CUDA

The GEMM's hardware test passes every kind and shape on an RTX 3090,
and `frink verify --backend cuda` is token-identical to the CPU on
Q4_K_M, Q5_K_M, Q6_K, Q8_0 and IQ4_XS checkpoints. On rented L40S, A10G
and RTX PRO 6000 cards every dense model checked was token-identical to
the CPU and at parity MATCH with llama.cpp; the tensor-core attention
and `dp4a` matvecs are token-identical to the CPU on an A100. The
`Q4_1`, `Q5_1`, `TQ1_0`, `PTQ1_0` and seven IQ1/IQ2/IQ3 kernels, the
`get_rows` gather and the CUDA graph replay have not yet run on
hardware (#405, #537).

CUDA is correct but behind llama.cpp on speed; the gap per card is in
[`benchmarks/RESULTS.md`](../benchmarks/RESULTS.md). `/health` reports
each capability with a reason string.

### ROCm

A `--features rocm` build drives an AMD GPU through the same stack:
`frink_cuda::drv` is the one module that names a GPU runtime, and under
`rocm` it gives the names the code uses over a `dlopen`ed `libamdhip64`
and `libhiprtc` (no ROCm needed to build). The kernels are `frink-cuda`'s
text behind a four-line HIP prelude, compiled by `hiprtc` for the
device's `gfx` target. RDNA2 to RDNA4 (wave32) and CDNA2 to CDNA4
(wave64: MI210/MI250, MI300, MI350/MI355) are served; any other `gfx`,
or a device whose wavefront is not the table's, is refused when the
device opens. One kernel body serves both widths: every kernel reduces
over a 32-lane logical warp and passes that width to each shuffle, as
llama.cpp's `WARP_SIZE` does, so on wave64 two logical warps share a
wavefront. The kernel rows in [`KERNELS.md`](KERNELS.md) are
the `cuda` column: one dispatch table serves both builds. `/health`
reports a `rocm` capability with the device's `gfx`.

Verified: CI builds and lints the stack with `rocm`, compiles every
kernel for every RDNA and CDNA target under ROCm 6.4's `hiprtc`, and checks the
HIP enum values and struct offsets the seam uses against ROCm's
headers. The decode matvecs and the one-row attention run on the host
at a 64-lane wavefront under HIP's shuffle rules and match their twins
bit for bit. Not verified: anything on an AMD GPU. The Q8_0 launch and a
dense decode token-identical to the CPU are written and `#[ignore]`d
(`docs/plans/amd.md` lists the commands).

## Quantization

| Status | Kinds |
|---|---|
| Parsed and executable | `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `MXFP4`, `TQ1_0`, `TQ2_0`, `PTQ1_0`, `Q1_0`, `Q2_0`, `NVFP4` |
| Recognized and sized, refused at execution by name | `I32`, `PQ2_0` |

Every weight kind has a matvec and a GEMM kernel on CPU and Metal, and
all but `Q1_0`, `Q2_0`, `TQ2_0` and `NVFP4` on CUDA and Vulkan, whose products of
those four run on the host ([`KERNELS.md`](KERNELS.md)); `Q8_1` is ggml's
activation format and marked `n/a`. Some CUDA kernels have not run on a GPU (#405).

Metal's MoE id kernels: `mul_mv_id` runs decode and, by
llama.cpp's rule, a prefill of fewer than 32 tokens, weight rows under
64 wide and layers of more than 1024 experts; `mul_mm_id` runs the rest.
Both cover every kind with a Metal kernel but `PTQ1_0`, whose experts
run one matvec each.

`IQ2_XS`, `IQ2_S`, `IQ3_S` and `IQ1_M` are bit-exact against
llama.cpp's `dequantize_row_*` (linked from `ggml-quants.c`), but not
yet validated end to end on a published `UD-*` checkpoint.

## CLI

llama.cpp-style flags (`-m`, `-p`, `-n`, `-ngl`, `--ctk`, …), plus
`frink chat`, `pull`, `inspect`, `inspect-plan`, `archs`, `presets`,
`gguf-split`, `batched-bench`, `verify` (a GPU backend against the CPU),
`parity` (frink against llama.cpp) and `layer-divergence`. Everything
below is detailed in [`CLI.md`](CLI.md).

| Feature | Notes |
|---|---|
| Constrained decoding | `--grammar`, `--grammar-file`, `-j` / `--json-schema`, the same stack machine as the HTTP `grammar` field |
| KV precision | `--ctk` sets the K cache type and `--ctv` the V cache type, as in llama.cpp (#788). Host KV is `f16` by default, `f32` when the flag says so. On the CPU `q8_0` keeps a half as ggml's `q8_0` behind llama.cpp's attention rotation, with ggml's flash attention over the blocks: bit for bit with libllama's `-ctk q8_0 -ctv q8_0` on Qwen3-1.7B Q8_0 (#535), and with its `q8_0`/`f16` and `f16`/`q8_0` pairs. The CPU store keeps any pair of `f32`, `f16` and `q8_0`; Metal's quantized device KV keeps one type for both and refuses a pair that differs; the startup banner names what each backend keeps |
| LoRA | `--lora` / `--lora-scaled` load a `convert_lora_to_gguf.py` adapter on the CLI and server, applied as llama.cpp's `build_lora_mm` (KL under 5e-13 on the fixture, 5.2e-4 on Llama-3.2-1B Q8_0 rank 8). The server rescales through `GET`/`POST /lora-adapters` and the `lora` field. Routed-expert adapters, activated LoRAs and the dedicated engines refuse; on Metal an adapted model takes the per-matrix path. See [`CLI.md`](CLI.md#lora-adapters), [`API.md`](API.md#lora-adapters) |
| Speculative decoding | `-md` takes an autoregressive draft of the same family or a DFlash, DFlash2 or DSpark block draft (`--spec-type draft-dflash`, picked from the file), which reads the target's residual stream and proposes a block per pass. A draft is kept when it equals the sampler's own draw, so `-md` runs with a grammar or a logit bias. The drafts of all three and the scores they were chosen on match libllama on the fixtures (`tests/dflash_graphs.rs`), and greedy output on them is unchanged by it on CPU and Metal. Where a backend uses another kernel for a batch than for a single step, drafting can turn a near tie, as in llama.cpp ([`API.md`](API.md#speculative-decoding)). `--spec-type ngram-*` drafts with no second model, alone or before the `-md` one, and `--spec-type draft-mtp` drafts with the head in the model's own file, whose drafts match libllama on the fixtures of every family it runs for, on CPU and Metal ([`MODELS.md`](MODELS.md)). Qwen4, on its own engine, drafts with its head and the n-gram types only, and Gemma 4, off Metal and on `frink run`, with its assistant and the n-gram types. `--spec-type draft-eagle3` with `-md` drafts with an EAGLE-3 model, held to libllama the same way ([`CLI.md`](CLI.md#completion-flags)). The server takes them all but Gemma 4's |
| `frink perplexity` | llama.cpp's method; within a fifth of one standard error of `llama-perplexity` on five checkpoints, with remaining gaps in the sign the `vec_dot_type` difference predicts |
| `frink quantize` | `Q8_0`, `Q4_0`, `Q4_K_S`, `Q4_K_M`, `Q5_K_S`, `Q5_K_M`, `Q6_K` as `llama_model_quantize()` writes them, with or without `--imatrix`: 311 of 311 tensors byte-identical to b7650's on a BF16 Qwen3-0.6B for all five targets tried, every tensor the type the pin's `llama-quantize` picks on a synthetic Qwen3.5 (split and fused `attn_qkv_gate`, #714) and on one synthetic checkpoint per architecture-specific rule (#750), Q4_0 blocks byte-identical to the pin's `llama-quantize`, a shared-KV checkpoint (Gemma 3n, Gemma 4) with its unused `attn_k` / `attn_v` in Q4_0 under every target as llama.cpp writes them (#768), and K-quant blocks byte-identical to Homebrew's `llama-quantize` 0.9.0, which other builds of the same source differ from (see [CLI.md](CLI.md#quantize-frink-quantize)); other targets, and `Q4_0` with an imatrix where llama.cpp writes Q4_1, refuse |
| `frink imatrix` | `llama-imatrix`'s file format both ways, so either matrix feeds either quantizer |
| `frink bench` | llama-bench's `pp512` / `tg128`, mean and sample stddev; `--compare` runs `llama-bench` beside it; `--suite` runs [`suite.json`](../benchmarks/suite.json) and regenerates [`RESULTS.md`](../benchmarks/RESULTS.md). See [`benchmarks/README.md`](../benchmarks/README.md) |

Sampler defaults match llama.cpp on `--temp` (0.8), `--top-k` (40),
`--top-p` (0.95), `--min-p` (0.05), `--repeat-penalty` (1.0, off) and
`--repeat-last-n` (64). `-e`/`--escape` is on by default, and a partial
`-ngl N` is refused rather than offloading every layer.

A penalty costs Metal decode: the decode stack always runs
`final_norm + lm_head` on the device, but at `--temp 0` it can also
run the argmax there and return one token id instead of the
vocabulary, and not while any of `--repeat-penalty`,
`--presence-penalty` or `--frequency-penalty` is live. None is by
default, and `--repeat-last-n 0` turns them all off.

## Server

`frink serve` (the `serve` feature, on by default and in the prebuilt;
`--no-default-features` leaves it out) and `frink-server` are the same
server, parsing identical arguments through identical code. Routes and
fields are in [`API.md`](API.md), switches in [`CONFIG.md`](CONFIG.md).

### APIs

| Surface | Notes |
|---|---|
| Chat completions, completions, tokenize / detokenize | SSE, optionally resumable (`id:` + `retry:` + `Last-Event-ID` replay, JSON polling fallback). `POST /v1/cancel` stops a generation by request id, since closing a resumable stream's socket does not |
| Anthropic Messages | `POST /v1/messages` streaming and buffered (thinking and tool blocks, `ping` keepalive), images in a turn or a `tool_result`, plus `/v1/messages/count_tokens` |
| Responses | `POST /v1/responses`, the surface `codex` speaks. No responses are stored, so the two lookups by id answer 404 |
| Embeddings | A `bert`-tokenizer encoder (BGE / E5 / GTE class) or a `llama-embed`, `gemma-embedding`, `gemma-embedding2` or `t5encoder` model can be the loaded model; the six generating routes then answer 501 naming the model. Pooling follows the file's `pooling_type` (MEAN / CLS / LAST; NONE needs the request to name a pooling, and RANK refuses and belongs on `/v1/rerank`). A decoder GGUF pools mean/last. `FRINK_EMBEDDING_MODEL_PATH` runs an encoder beside a generative model |
| Reranking | A `bert` or `modern-bert` checkpoint with a rank head (`cls`, `cls.output`, `cls.norm`, `classifier.output_labels`) serves `POST /v1/rerank` through the head, never a cosine. Order matches a HuggingFace reference on `ms-marco-MiniLM-L6-v2` (the document is segment 1). llama.cpp's converter drops `bert.pooler.dense`, so scores land near ±0.2 instead of ±11 (#82); `frink splice-pooler` restores it (every score within 0.051 of HuggingFace on four query sets). A file without the pooler still serves, tagged `frink_score_head: classifier(cls)` |
| Scoring | `POST /v1/score` and `/score`: a cross-encoder answers with its head, a bi-encoder with a cosine, and `frink_score_kind` says which |
| llama-server routes | `/props`, `GET /slots`, slot erase, `/infill`, `/apply-template`, `/metrics`, slot save/restore (`POST /slots/{id}?action=save\|restore` to `--slot-save-path`, fingerprinted so another model or quantisation is refused; see [`API.md`](API.md#slot-save-and-restore)) |
| Sleep and wake | `POST /sleep`, `POST /wake_up`, `GET /is_sleeping`: an unload that remembers the model, freeing the KV pool, paged store, repack and expert caches and device buffers. One level, since weights are mmapped |
| Telemetry and elastic cache | `GET /v1/stats`, `GET /v1/requests`, `GET /v1/cache/status`, `POST /v1/cache/rebuild`. A request that arrives mid-rebuild is turned away, not queued |

Frink Studio ([`ui/`](../ui)) is a separate app over HTTP;
`frink-server` does not serve it, and `GET /` is a 404. It loads any
model in the inventory, with its projector when one lies beside it, sends
images and text files with a message, and keeps chats on the server. It can
ask a separate image server (any with OpenAI's `/v1/images/generations`,
such as stable-diffusion.cpp's) for a picture; frink itself generates none
([ADR 0012](adr/0012-generation-outside-llama-cpp.md)). Its chat can run
a JavaScript or Python code block, or preview an HTML block, from an
answer on an explicit click, in a sandbox in the browser (Python
through Pyodide, with matplotlib figures shown; DOM code and HTML in a
sandboxed frame that is the output), never on the server; [`ui/README.md`](../ui/README.md#running-code-from-an-answer)
has the isolation model and its limits.

### Sampling and output control

| Feature | Behaviour |
|---|---|
| Sampler chain | llama.cpp's nine steps in upstream order: `penalties`, `dry`, `top_n_sigma`, `top_k`, `typ_p`, `top_p`, `min_p`, `xtc`, `temperature` (`common/common.h:259-269`). The repetition penalty applies once per candidate. DRY's breakers are tokenised against the loaded vocabulary; none means DRY refuses. `temperature` is llama.cpp's `temp_ext`, so `dynatemp_range` and `dynatemp_exponent` are served. `mirostat`, `infill` and `adaptive_p` refuse by name. One `SamplingKnobs::resolve` serves every route, over the defaults the sampling flags set, laid over the GGUF's own `general.sampling.*` as llama-server does |
| Request defaults | llama-server's `-s`, `--ignore-eos`, `--special`, `-l` and grammar flags (`--grammar`, `--grammar-file`, `-j`, `-jf`) set what a request that leaves the field out is served with, on every generation route, with upstream's rules for what replaces them (`frink-server`'s `request_defaults`). `ignore_eos` bans the end-of-generation tokens with a `-inf` bias, as upstream |
| `n`, `best_of` | The prompt is prefilled once and the KV forked per choice (copy-on-write on the paged store). Choice `i` uses `seed + i`, so choice 0 equals the single answer. Streamed choices interleave a token at a time, each with its own parser state. Under continuous batching each choice is a row and takes a seat of `-np`. 501 on a dedicated engine; a streamed `best_of` above `n` is a 501 too |
| `logit_bias`, `allowed_token_ids`, `bad_words` | `logit_bias` is added before the penalties, as in llama.cpp's chain, by the code `frink run -l` uses; the other two are one mask shared with the reasoning budget, after the penalties and before the draw. `logit_bias` takes llama.cpp's object and `[token, bias]` array forms, text keys and `false` (a ban); a numeric bias outside `-100..100` is a 400. A bias cannot lift a `-inf` mask |
| Logprobs | On completions (parallel arrays with `text_offset`) and chat (`content[]`): the model's own distribution, or with `post_sampling_probs` the one sampled from, without the removed candidates. `prompt_logprobs` uses the plain softmax; it is a 501 under continuous batching and on a dedicated engine, as `logprobs` is on a chat stream. `return_tokens_as_token_ids` spells tokens by id |
| `skip_special_tokens: false` | Keeps the end-of-generation token in text and `usage`, and writes the control tokens a raw completion hides ([`API.md`](API.md#special-tokens-in-the-text)); a `stop_token_ids` entry is excluded as a stop string is |
| `echo`, `truncate_prompt_tokens`, `cache_salt` | On `/v1/completions`, `echo` returns prompt plus completion with logprobs over both; on the chat routes, a stream that continues a message sends that message too. Truncation keeps the last `k` tokens before prefill. `cache_salt` namespaces the contiguous cache, the response cache and the radix tree |
| Grammar | llama.cpp's `grammar`, OpenAI's `response_format: json_schema`, the bare `json_schema` on `/completion`, a forced `tool_choice`, a tool call under `auto` on Hermes/Qwen, Ministral 3, Qwen3-Coder, gpt-oss and Gemma 4 templates, and `response_format: json_object` (the schema `{"type": "object"}`, as llama.cpp does) all compile to one GBNF stack machine, on chat and completions and all three decode paths. A token is drawn first and checked; the vocabulary is masked, and the token drawn again, only when the grammar refuses it, as in llama.cpp. Two constraints in one request are refused |
| Reasoning | `reasoning_content` streams separately. `reasoning_budget_tokens` / `thinking_budget_tokens` (`thinking.budget_tokens`, `--reasoning-budget N`) force the closing tag after N tokens (after `reasoning_budget_message` when one is sent); matches llama.cpp token for token on DeepSeek-R1-Distill at temperature 0. `reasoning_format: "none"` keeps the thought in `content` |
| `continue_final_message` | A trailing assistant message is continued, its thought re-opened, also from inside a tool call. The finished reply is the whole message; a stream sends what is new. On by default as in llama.cpp; `false` or `--no-prefill-assistant` turns it off |
| Tool calls | Each family's own wire format, then the prompt-engineered one, every call in a response; [`API.md`](API.md#tool-call-formats) lists them and which stream arguments as deltas. Ministral 3, Mistral 5, gpt-oss and Gemma 4 replies are held to llama.cpp's own parse |
| Chat templates | The checkpoint's `tokenizer.chat_template` is evaluated, with `chat_template_kwargs` and `reasoning_effort` (passed to the template as sent, as llama-server) |

### Scheduling and KV

| Feature | Behaviour |
|---|---|
| Private loop | The default: one client at a time. On Metal it attends on the device and is the faster path for one client |
| Continuous batching | Opt-in on every backend (`-cb`, `-np` / `--parallel N`, `FRINK_CONTINUOUS_BATCHING=1`): clients share one batched decode worker, llama.cpp's slots model. Throughput per concurrency is in [`RESULTS.md`](../benchmarks/RESULTS.md#serving-features-measured) |
| Request `priority` | Signed 32-bit integer on all three generation wires (`-2147483648..=2147483647`; outside or non-integer is 400 naming `priority`). Primary axis in batcher admission (ahead of cache depth, inside the eight-job window and four-skip anti-starvation bound) and preemption (lowest-priority eligible row first; never evicts a row strictly above the waiter). Never changes the answer. Client-chosen, up to the limit `FRINK_API_KEY_MAX_PRIORITY` sets per API key |
| Chunked prefill | `-b` / `-ub` set the chunk on both paths. Each tick has one token budget for prefill and decode (`FRINK_CB_MAX_BATCH_TOKENS`, default 256) with a 16-token prefill floor. Latency effect not yet measured |
| Cache-aware admission | With a radix cache, a waiting job whose prompt is computed may go first. Only the first eight waiters are considered and none is passed over more than four times; ties keep arrival order, and a picked job that does not fit stops the line |
| Prefix cache | `FRINK_PREFIX_CACHE_ENTRIES`, private loop: LRU KV snapshots, so a follow-up turn prefills only the new message, and encodes only images it has not seen (by file). Stores greedy Metal requests too; refuses a recurrent model's state |
| Paged KV | `FRINK_PAGED_KV_BLOCKS`: shared pages through block tables, with a radix tree over reference-counted page groups so conversations sharing a system prompt, or an image, share its KV; a page serves only the model and LoRA scales that computed it. A model whose layers all slide by one window slides here, and admission prices prompt plus window; a tool call anchors the slide where the next turn rejoins. Alternating-SWA models (gpt-oss, Gemma-3) do not slide on this store |
| Per-layer eviction | On the contiguous host store, on by default: each layer keeps `window` rows plus slack from `attention.sliding_window` / `sliding_window_pattern` or the per-layer array (Gemma-3-4B at 32k keeps under a fifth of its KV). Speculation, the prefix cache and `n > 1` forks still work. `FRINK_KV_WINDOW=0` keeps every row; off under Metal attention (`FRINK_METAL_ATTN`, on by default on Metal) and on a draft model. On the KV pool a windowed layer reserves its window (or the prompt, when longer) instead of the whole sequence; the paged store does not evict per layer. Token-identical on or off. `--ctx-size auto` and admission price the same residency |
| Speculative decoding | Prompt lookup, `--spec-type`'s n-gram drafters, the model's MTP head, or the `-md` draft (autoregressive, DFlash, DSpark or EAGLE-3), verified in one batched forward; a token is kept only if it equals the sampler's draw. Runs on the private loop, the paged store and the continuous batch. A request with a grammar speculates too, as in llama.cpp; a paged lease under a sliding window does not. Recurrent targets speculate on contiguous KV only, with state checkpointed and replayed. DFlash, DSpark, EAGLE-3 and MTP are refused beside the prefix cache and paged store. `usage` reports the fields only when it ran |
| `frink serve-bench` | Concurrency, TTFT, TPOT and queueing for a live server; `--shared-prefix` reports reuse from `cached_tokens` (`--cache-salt` isolates the run). Receipts: [`benchmarks/receipts/serving/`](../benchmarks/receipts/serving/) |

## Edge-native MoE serving: what is real here

Frink ports FreeToken's host-side policy (Apache-2.0, see
[THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES.md)): the expert residency
stack lives in `frink-core` beside `expert_store`, the serving policy in
`frink-server::policy`. The table compares FreeToken's description with
what frink does; the gaps are the roadmap. Its structural claims are
pinned by `crates/frink-server/tests/documented_capabilities.rs`.

| Capability | In frink today |
|---|---|
| Bandwidth-adaptive CPU/GPU co-execution (`q*`) | **Partial.** `qstar::BandwidthProfile` is in `frink-core` and used by `frink bench-bw`, a measurement tool. The serving path does not consult it. |
| Full-layer double-buffered prefill streaming | **Built, not wired.** Kept for the out-of-core work, which names it. |
| Global LRU expert caching | **Yes, singular, and ranked by routing counts.** `expert_store` is wired into both decode paths; for a GGUF model its entries live in the slots of a `SlotDevice` (host RAM, or on Metal one Shared buffer the GPU reads in place), eviction ranks by the decoder's activation counts, recent tokens weighing most, misses are read past the OS file cache, the counts are kept between runs so that a restart reads the most used experts first, the next layer's experts can be read ahead on a prediction (`FRINK_EXPERT_GATE_AHEAD=1`, CPU and Metal decode), and decode is proven identical to resident at half, a quarter and one slot of the expert bytes. |
| Graph-compatible execution | **Off by default.** Execution is eager. `FRINK_CUDA_GRAPH=1` replays a CUDA decode token of the resident stack from a captured graph; it has not run on a GPU. |
| FTW fast weight format | **No.** GGUF only. |
| Semantic anchor checkpoints for KV | **Yes.** `anchor::decode_slide` and `WindowPolicy` are wired into `generate/` and the batch scheduler. |
| Agentic context edits without recompute | **Partial.** The radix prefix cache shares pages and reports `cached_tokens` on the private and batched paths. `acquire_paged_caches` calls `evict` when a request cannot find pages, freeing what no live lease has locked, and retries at once. A changed middle still forces a recompute from that point, because the cache is a prefix tree. |
| Elastic VRAM re-allocation without restart | **Partial.** `POST /v1/cache/rebuild` re-splits KV pool geometry at runtime. Moving bytes between an expert cache and KV is not implemented. |
| MXFP4 / BF16 | **Yes**, executable. GGUF-block MXFP4 has Metal and CUDA matvec and GEMM kernels; the safetensors two-buffer form is CPU-only. |
| NVFP4 / FP8 | **NVFP4 runs** on the CPU and on Metal, with the `.scale` its files hold beside every projection, one value an expert on a routed layer (#1093); one without its `.scale`, or on a token embedding, is refused by name as llama.cpp refuses it. A scale beside a weight of another kind is applied too (older BitNet exports, Talkie), and one with a value per output channel is refused. Streamed experts with scales run on the CPU or one launch an expert on Metal, not in the fused routed kernels. **FP8 weights are refused**; FP8 is only a KV cache wire (`--ctk fp8`). |
| Qwen4-35B-A3B | One real file (Q4_K_M) run [beside llama.cpp](plans/qwen4exp.md#a-real-file) on 26 prompts: near it, not equal to it. Not run: its MTP block and its projector |
| Gemma 3n, DeepSeek-V3.2, V4-Flash, V4.1-Flash, dots3-note, Mistral Large 4, GLM-5.2, GLM-5.3-Flash, GLM-5.4, Kimi Linear, Kimi K3, Kimi K3.1, Ling 3.0, Raon-1 mini, Xing 4.0, Hy4, Hy4 Flash, MiniMax-M3, ZAYA1, Metis 1.6, RWKV-6, RWKV-7 | **Not run on a real checkpoint**, but for [two prompts of DeepSeek-V4-Flash](plans/deepseek4.md#on-a-real-file), up to 624 tokens, which agreed with llama.cpp but for one word of a 160-token answer, a near-tie. GLM-5.2, GLM-5.3-Flash, GLM-5.4, Kimi Linear, Kimi K3 (GGUF), Kimi K3.1, Ling 3.0, Raon-1 mini, Xing 4.0, Hy4, Hy4 Flash, MiniMax-M3, Qwen4, ZAYA1, Metis 1.6, RWKV-6, RWKV-7, dots3-note, Mistral Large 4, DeepSeek-V3.2, V4 and V4.1 match libllama on converter-shaped synthetic files. |
| OpenAI + Anthropic compatible APIs | **Yes**, both, plus Responses. Tool calls parsed in each family's own wire format. |
| NVIDIA RTX 30/40/50 | **Runs, correct, behind, and the published receipts are stale.** Receipts on an RTX 3060 and an RTX 3090 (0.17.1 and 0.21.0) and an L40S (0.59.0); correct by `frink verify` and `frink parity`. The RTX receipts read 22x to 43x on prefill and predate the resident prefill and the tensor-core GEMM; the ledger marks every CUDA row stale. The last RTX 3090 prefill number measured after those landed is 4.2x (1932 tok/s against ~8,200), not a receipt. No GPU in CI, and no receipt on this build. |

Frink also runs on Apple Metal, where it is fastest. The largest gap is
out-of-core: with `FRINK_EXPERT_CACHE_BYTES` below the expert bytes the
residency policy runs and has been checked on models that fit, but no
model that really exceeds RAM has run, and streamed layers decoded
several times slower than resident ones even with every expert cached,
measured before they ran on the packed kernels and not since. Metal maps
only the tensors the GPU reads resident, so streamed experts stay out of
core there as on the CPU, checked by page count on a small model
([`plans/out-of-core-moe.md`](plans/out-of-core-moe.md)).

## Serving policy

A Rust port of the host-side decision logic in
[FreeToken](https://github.com/FlashML-org/FreeToken)
([arXiv:2608.16157](https://arxiv.org/abs/2608.16157)): tensor-free
modules that take measured numbers and return a decision, testable
without a GPU. `expert_store` is the single holder of the expert byte
budget.

### Driving something today

| Module | Decides | Where it runs |
|---|---|---|
| `parser` | where reasoning ends and the answer begins, and which tool was called in which format | `/v1/chat/completions`, `/v1/messages`, `/v1/responses`, streaming and buffered |
| `detokenize` | what text is safe to stream after one more token | the stop-string withhold rule, which `frink-server`'s `StopMatcher` delegates to so there is one implementation |
| `radix` | which prefix of a new prompt is already computed, page-keyed and node-sharing | the paged-KV serving path, where it shares KV pages between prompts by reference count; its occupancy is `pools.prefix_cache` on `/v1/stats` |
| `anchor` | how far a window may slide, and where a tool call pins it so the next agentic turn rejoins rather than recomputes | the paged-KV serving path, on both the private generate loop and the continuous batcher |
| `effort` | which effort levels (llama.cpp's `reasoning_effort_levels` rule) and thinking states a checkpoint's template renders distinctly | probed once per checkpoint at load and advertised on `/v1/models`; a request naming a state gear (`on`, `adaptive`) gets that gear's kwargs |
| `stats` | what a server may honestly claim about its own throughput and latency | `/v1/stats`, `/v1/requests`, `/admin/stats`. Both decode paths feed the `/v1/stats` rates and request counts |
| `maintenance` | whether a request, a cache rebuild or a stop may proceed right now | `POST /v1/cache/rebuild` and `POST /v1/admin/prepare-stop` |
| `pool_budget` | whether a live re-split fits its floors and byte budget, before anything is freed | `POST /v1/cache/rebuild`, which refuses a KV target over `FRINK_KV_BYTE_BUDGET` |
| `rebuild` · `outbox` · `footprint` | whether a re-split rolls back, what a stop receipt is worth, what this process really occupies | the same two admin endpoints |
| `bench_profile` · `bench_client` | when a measured bandwidth profile may be trusted, and what a serving benchmark may report | `frink bench-bw` and `frink serve-bench` |

### Complete, tested, and waiting for a consumer

`qstar` (the `q*` bandwidth split), `expert_cache`, `expert_budget`,
`placement` and `residency`, all in `frink-core`, are unit-tested and on
no serving path, so no benchmark is evidence for them. They wait on
[`plans/out-of-core-moe.md`](plans/out-of-core-moe.md).

`expert_slots` is on the decode path: with `FRINK_EXPERT_CACHE_BYTES`
set, the expert store keeps entries in a `SlotDevice`
(`frink-core/src/expert_slab.rs`), an anonymous host mapping on CPU or
one Metal Shared buffer the kernels read in place, built by
`frink-models/src/loader/expert_store_build.rs`. `CudaExpertPool`
implements the same trait under `--features cuda`, compile-verified
with its hardware test `#[ignore]`d.

In `frink-server::policy`, each module with an unwired half names the
roadmap item that closes it at its declaration;
`grep -n "allow(dead_code)" crates/frink-server/src/policy/mod.rs` lists
what still owes a caller.

See [`API.md`](API.md) and [`AGENTS_COOKBOOK.md`](AGENTS_COOKBOOK.md).
