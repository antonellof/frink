# Environment in depth

Every variable, those for tuning and tests included. The ones most people need are
in the [reference](reference/environment.md).

Prefer CLI flags ([CLI.md](CLI.md)); a flag overrides its variable.
Environment variables are for server deployments and advanced tuning.

Everything Frink reads from the environment is listed here, in three
namespaces:

- `FRINK_*`: operator configuration. Sections
  [Server](#server) through [Kernel-lookup registry](#kernel-lookup-registry).
- `FRINK_METAL_*_TIMING` / `_BARRIER_LOG`: Metal instrumentation that
  prints numbers and changes nothing else. See
  [Metal instrumentation](#metal-instrumentation).
- `FRINK_TEST_*`: fixtures for `#[ignore]`d tests. See
  [Test and development fixtures](#test-and-development-fixtures).

llama-server's own `LLAMA_ARG_*` variables are read as the flags they
are declared on; see [CLI.md](CLI.md#server-flags).

## Server

| Variable | Purpose |
|---|---|
| `FRINK_MODEL_PATH` | GGUF path, a Hugging Face directory of an architecture [`MODELS.md`](MODELS.md#hugging-face-directories) lists, or a Kimi dir; same as `-m`. An embedding model (a WordPiece encoder, `llama-embed`, `gemma-embedding`, `gemma-embedding2`) serves `/v1/embeddings`, and the generating routes answer 501 naming the model |
| `FRINK_EMBEDDING_MODEL_PATH` | An embedding model served alongside a generative model in one process. Wins over an active one |
| `FRINK_MODEL_DIR` | Extra directory `GET /admin/models` scans, `POST /admin/download` writes into and `POST /admin/models/delete` deletes from. Default: the directory holding `FRINK_MODEL_PATH`; with neither, downloads are refused (`412`) |
| `FRINK_MMPROJ_PATH` | The multimodal projector for the model, what `-mm` / `--mmproj` sets. For the startup model; `/admin/models/load` names its own. Checked at startup and refused by name where it cannot serve ([API.md](API.md#image-input)) |
| `FRINK_MEDIA_PATH` | The directory a `file://` image URL is read from, what `--media-path` sets. Unset, `file://` is refused |
| `LLAMA_MEDIA_MARKER` | llama-server's own variable, read the same way: the marker a `/completion` `prompt_string` holds where each `multimodal_data` image goes. Unset or empty, one is drawn per process; `/props` reports it as `media_marker` ([API.md](API.md#image-input)) |
| `FRINK_MODEL_NAME` | The model name in `/v1/models` and every response's `model` field. Same as `--alias` |
| `FRINK_ADDR` | Bind address, e.g. `127.0.0.1:8383`. `--host` / `--port` win over it |
| `FRINK_LORA` | Comma-separated `path:scale` LoRA specs, what `--lora` / `--lora-scaled` set. Applied at every model load, hot-swaps included, or the checkpoint is refused by name |
| `FRINK_LORA_INIT_WITHOUT_APPLY` | `1`, load the adapters at scale 0 until `POST /lora-adapters` sets them (`--lora-init-without-apply`) |
| `FRINK_ENDPOINT_SLOTS` | `0` refuses `GET /slots`. Default on. `--slots` / `--no-slots` set it |
| `FRINK_SPM_INFILL` | `1` assembles `/infill` prompts suffix first (`--spm-infill`) |
| `FRINK_LOGICAL_BATCH` | The `n_batch` `/infill` budgets its prompt with. Set by `-b`; default 2048 |
| `FRINK_EXIT_ON_STDIN_CLOSE` | `1`, exit on stdin EOF (`--exit-on-stdin-close`). Off by default so a `/dev/null` stdin does not stop the server |
| `FRINK_TOKIO_WORKERS` | `frink-server` async worker threads (default `2`). `--threads-http` sets it |
| `FRINK_CACHE` | Where `-hf` puts downloads. Default `$XDG_CACHE_HOME/frink`, else `~/.cache/frink`; models go under `hub/<owner>__<repo>/`. `frink start` keeps its servers' logs and state under `start/<port>/`, and a server with `--agent-dir` its [agent sessions](reference/agent-sessions.md) under `agents/<id>/`. llama.cpp spells this `LLAMA_CACHE` |

## Hugging Face

Read by `-hf`, `frink download`, `frink pull` and `POST /admin/download`
(see [API.md](API.md)).

| Variable | Purpose |
|---|---|
| `HF_TOKEN` · `HUGGING_FACE_HUB_TOKEN` | Bearer token for gated or private repos. First one set wins. `-hft` / `--hf-token` sets `HF_TOKEN` |
| `HF_ENDPOINT` | Hub base URL for a mirror or an air-gapped cache. Default `https://huggingface.co` |

## Backends

Usually set by `-dev` / `-ngl`. Set these when embedding Frink as a
library or overriding the CLI. The `FRINK_CUDA_*` A/B levers are read
once per process, and any value other than the ones listed is the
default.

| Variable | Purpose |
|---|---|
| `FRINK_METAL` | `1` / `0` / `auto`, Metal offload |
| `FRINK_METAL_ATTN` | `1` / `0`, fused Metal attention with the KV cache on the device. On wherever Metal is, in every command, unless set to `0`: the unfused Metal path, where Gemma 4 and layers with a sliding window attend on the host in decode steps and the other layers still attend on the GPU, one launch each. A program that drives `Decoder` itself rolls back with `Decoder::truncate_kv` and copies a sequence with `Decoder::fork_kv`: `KvCache::truncate` and a clone refuse rows that are only on the device; `-dev cpu`, `-dev cuda` and `-dev vulkan` set it to `0` |
| `FRINK_CTK` | K cache type, what `-ctk` / `--ctk` sets (`--ctk` wins), `f16` when unset. K only, as llama.cpp's `-ctk`: it used to set V too, and V is now `FRINK_CTV`. Values per backend under [`--ctk` and `--ctv` on each backend](CLI.md#completion-flags). `frink parity`, `frink bench`, `frink-server` and the reference dumper (`tools/llama_logits.c`) read it too |
| `FRINK_ROPE_SCALING`, `FRINK_ROPE_FREQ_BASE`, `FRINK_ROPE_FREQ_SCALE`, `FRINK_YARN_ORIG_CTX`, `FRINK_YARN_EXT_FACTOR`, `FRINK_YARN_ATTN_FACTOR`, `FRINK_YARN_BETA_SLOW`, `FRINK_YARN_BETA_FAST` | `frink run`'s `--rope-scaling`, `--rope-freq-base`, `--rope-freq-scale`, `--yarn-orig-ctx` and `--yarn-*` for `frink parity`, read by its logits comparison and by the reference dumper (`tools/llama_logits.c`) so both sides run one context ([`frink parity`](CLI.md#the-logit-half)). `frink run` reads the flags, not these |
| `FRINK_CTV` | V cache type, what `-ctv` / `--ctv` sets (`--ctv` wins), `f16` when unset, read by the same programs as `FRINK_CTK`. On `frink-server`, `LLAMA_ARG_CACHE_TYPE_V` is `--ctv` as `LLAMA_ARG_CACHE_TYPE_K` is `--ctk` |
| `FRINK_FLASH_ATTN` | What `-fa` / `--flash-attn` sets: `auto` (the default), `on` or `off`. `off` is llama.cpp's attention without flash attention, on the CPU over an f32 cache (`FRINK_CTK=f32 FRINK_CTV=f32`), and is refused by name anywhere else. `frink parity` reads `LLAMA_LOGITS_FLASH_ATTN=0` instead |
| `FRINK_LOAD_MODE` | What `-lm` / `--load-mode` sets: `auto` (the default) or `mmap`, `none`, `mlock`, `mmap+mlock`. A lock the OS refuses is a warning, as in llama.cpp. `mmap` and `none` also turn off the lock on [streamed experts](#expert-streaming) |
| `LLAMA_ATTN_ROT_DISABLE` | llama.cpp's own switch, read the same way: a nonzero integer turns off the Walsh-Hadamard rotation a `q8_0` host K/V cache stores its rows under (`frink_core::kv_q8`). Read once per process |
| `FRINK_CUDA` | `1` / `0` / `auto` (build with `--features cuda`, or `--features rocm`, where the same backend drives an AMD GPU and `--device rocm` sets it) |
| `FRINK_CUDA_MUL_MM` | Batched prefill GEMM body. On a `rocm` build every kind takes the generic SIMT body (the int8 and tensor-core bodies are NVIDIA PTX). Default on `sm_80`+: Q8_0 and Q4_K take the int8 GEMM (llama.cpp's MMQ), other kinds the f16 tensor-core body. `tc` keeps every kind on the tensor-core body, `simt` on the f32 SIMT one |
| `FRINK_CUDA_PREFILL_ATTN` | `simt` keeps prefill attention on the f32 SIMT kernel where an `sm_80`+ device would take the tensor-core kernel (head widths 64, 128, 256) |
| `FRINK_CUDA_MOE_MMQ` | `1` runs routed prefill expert projections on the int8 grouped GEMM (Q8_0, Q4_K, MXFP4; `sm_80`+) instead of the f16 tensor-core grouped GEMM. Off by default (slower on an A100) |
| `FRINK_CUDA_MMQ_COLS` | `64` or `128` holds every dense int8 prefill GEMM at that token tile. Default: Q8_0 takes 128 where those tiles fill every multiprocessor, else 64; other kinds 64 |
| `FRINK_CUDA_MATVEC` | CUDA decode matvecs. Unset (or `dp4a`): Q4_K, Q6_K, Q8_0 and MXFP4 decode as llama.cpp's `mmvq` does (activation quantized once to q8_1, `dp4a` dots, llama.cpp's launch geometry), putting decode on llama.cpp CUDA's rounding (ADR 0009); other kinds run f32 coalesced matvecs. `wide` keeps every kind on the f32 kernels, `narrow` too at one block per warp per loop trip |
| `FRINK_CUDA_MATVEC_WPR` | `1`, `2`, `4` or `8` warps per output row for every coalesced decode matvec. Unset: one warp per trip of a row's blocks up to 4, and 8 for a long row of a matrix of at most 8192 rows (`matvec_kinds::coalesced::wpr_for`) |
| `FRINK_CUDA_DECODE` | `host` keeps every CUDA decode token on the per-op path (each projection a synchronous round trip, the rest on the host). Default: dense layers run through the resident stack at one row, with one download per run of layers. `off` / `0` mean the default |
| `FRINK_CUDA_DEVICE_ROUTE` | `0` routes every CUDA decode token's MoE layers on the host. Default: on the device when gating is plain softmax top-k (optionally renormalised) or gpt-oss's, the experts share one matvec kind, and there are at most 256 experts and 16 active. Prefill routes on the host either way |
| `FRINK_CUDA_GQA` | `1` serves the per-token GQA reduction from the CUDA `gqa_decode` kernel, falling back to the host on a launch error. The kernel reads an f32 cache (`FRINK_CTK=f32 FRINK_CTV=f32`) and applies the attention logit softcap; a layer with a window, sinks, ALiBi, a head wider than 256 or a V width unlike its K width, and a model whose layers differ in cache geometry, take the host kernel. Off by default because it is slower than the host kernel: 6.85 against 11.88 tok/s when measured, as its resident cache is uploaded again on every token |
| `FRINK_CUDA_GRAPH` | `1` replays a CUDA decode token of the resident stack from a captured CUDA graph (position and input written to fixed buffers before each replay). A run of layers captures after one eager token with every routed layer on the device, and again when its KV mirror grows (from 256 rows, doubling). Prefill, a run with a host-routed layer, and a device below `sm_70` or without stream-ordered allocation run eagerly; a failed capture says why once on stderr. Unset or `0` is eager; any other value is refused by name, and `1` on a `rocm` build too (graph capture is not wired over HIP). Off by default until its hardware test (`prefill::decode_graph`) runs on a GPU |
| `FRINK_CUDA_COUNT` | `1` prints to stderr the host waits and the H2D, D2H and D2D copies each CUDA decode token and prefill step made, when first seen and whenever the count changes. Counting is always on (`frink_cuda::xfer`), so a counted run measures the same binary. Process-wide |
| `FRINK_CUDA_TIME` | `1` prints where each CUDA prefill step's host wall time went (describing, enqueueing, waiting for the download, pushing K/V to the host, logits), and the same means per decode token every 64 tokens |
| `FRINK_VULKAN` | `1` / `0` / `auto` (build with `--features vulkan`). `--device vulkan` sets `1`; `--device cpu`, `none` and `-ngl 0` set `0`. **Unset is off**: the Vulkan path (kinds in `docs/KERNELS.md`) is correct but not yet measured against the CPU |
| `GGML_VK_VISIBLE_DEVICES` | llama.cpp's variable, read the same way: comma- or space-separated indices into the loader's device list. Unset is every discrete and integrated GPU; frink runs on the first. The `-dev` row of [CLI.md](CLI.md#deliberate-differences-from-llamacpp) lists the checks it does not make |
| `FRINK_VULKAN_LOADER` | Path to a `libvulkan`, when the platform default is not found (the error names this variable) |
| `FRINK_HIP_LIB` · `FRINK_HIPRTC_LIB` | Paths to `libamdhip64` and `libhiprtc` for a `--features rocm` build, when the default names (`libamdhip64.so.6`, `/opt/rocm/lib/...`) do not find them |
| `HIP_VISIBLE_DEVICES` | The HIP runtime's own variable, as in llama.cpp: which AMD GPUs a `rocm` build sees. frink runs on the first visible one (`ROCm0`) |
| `FRINK_KV_WINDOW` | On by default: a sliding-window layer's host KV keeps its last `window` rows plus slack, as llama.cpp's `swa_full = false`. `0` keeps every row. See [`FRINK_KV_WINDOW`](#frink_kv_window) |
| `FRINK_CPU_THREADS` | Worker threads; same as `-t`. Default: performance cores (`hw.perflevel0.physicalcpu` on macOS), as llama.cpp |
| `FRINK_CPU_POOL` | A/B override of the CPU scheduler. Unset: a single-token decode step uses a persistent spin-then-park pool (as llama.cpp's `ggml_threadpool`) when its widest layer matvec (LM head excluded) is at least `par::policy::SPIN_MIN_OP_MACS` multiply-accumulates, else rayon fork-join; other operations choose per operation by the same constant. `spin` / `persistent` / `1` / `on` pins the pool, `rayon` / `0` / `off` pins fork-join. Output is token-identical on all settings |
| `FRINK_CPU_POOL_SPIN_US` | Microseconds a `spin` worker spins before parking (default 100) |
| `FRINK_CPU_INT_DOT` | Activations quantized to each kind's ggml `vec_dot_type` and an int8×int8 dot, with repacked GEMV/GEMM, for decode and prefill alike on every host: ggml's CPU arithmetic (ADR 0009). On by default in `frink` / `frink-server`, off in the library so golden cross-validation against the NumPy reference stays exact. `0` selects frink's f32-activation path, a reference to compare against rather than llama.cpp's arithmetic. On x86_64 with AVX2+FMA a decode matvec over Q8_0, Q4_0, Q4_K, Q5_K or Q6_K runs the batched GEMM's AVX2 kernel on one activation, so it has the bits of the same token in a prefill (#721). Repacked copies are bounded by `FRINK_REPACK_CACHE_BYTES` |
| `FRINK_METAL_FA_VEC` | `0` disables FA-vec attention for decode and prefill, falling back to the online-softmax GQA kernel. Default on for `head_dim` in {64, 96, 128, 256, 512}, and for 32 in a prefill. Prefill of fewer than 20 new tokens takes ggml-metal's vector kernel, with its table of sizes for a cache of 1024 cells or more, unless each query has keys of its own. Prefill at 64 / 128 / 256 with at least 20 new tokens takes the simdgroup-MMA `flash_attn_ext` kernel, or on an M5 (64 / 128 / 256 / 512) the tensor-API `flash_attn_ext_tensor` where llama.cpp picks it (at least 20 new tokens, 32 for a quantized cache, and `ceil(n/q) * n_heads * head_dim >= 8192`, `q` = 32 queries per tile, 16 at 512); `FRINK_METAL_TENSOR=0` turns that off with the tensor GEMM. Every prefill kernel takes the layer's sliding window, so a prompt past the window stays batched |
| `FRINK_METAL_TENSOR` | The Metal 4 tensor API (`mpp::tensor_ops::matmul2d`) for the prefill GEMMs (dense `mul_mm`, MoE `mul_mm_id`) and prefill flash attention, llama.cpp's `GGML_METAL_HAS_TENSOR` kernels. Unset: on where llama.cpp turns it on (a Metal 4 GPU named M5, M6, A19 or A20) and a probe kernel compiles. `0` turns it off (llama.cpp's `GGML_METAL_TENSOR_DISABLE`), `1` turns it on for an older Metal 4 chip (`GGML_METAL_TENSOR_ENABLE`) |
| `FRINK_METAL_BF16` | `0` treats the GPU as one without bfloat, llama.cpp's `GGML_METAL_BF16_DISABLE`: BF16 matrices and experts take the f32 kernels at every batch size, a projector with BF16 weights is encoded on the CPU, and MXFP4 and NVFP4 experts multiply on half tiles. For tests; CI's Mac has such a GPU. Unset: what the GPU reports |
| `FRINK_METAL_EARLY_COMMIT` | Where a Metal decode stack (dense and MoE) commits the layers it has encoded and keeps encoding the rest into a second command buffer, so the GPU starts while the CPU encodes, as llama.cpp does. Unset: either stack splits after the first sixth of its layers (at least one). `N`: before layer `N`, either stack. `0`: one command buffer. Off under `FRINK_METAL_KERNEL_TIMING` |
| `FRINK_METAL_SCRATCH_BUDGET_BYTES` | Ceiling on pooled Metal scratch buffers (default 768 MiB); past it a returned buffer is dropped |
| `FRINK_METAL_WEIGHT_CACHE_BYTES` | Ceiling on the resident Metal weight-buffer cache. Default (and any unparseable value) is unlimited; cap it on a small machine |
| `FRINK_CPU_KV_OFFLOAD` | `1`, sync Metal KV to host after each decode step |

## Tuning

| Variable | Purpose |
|---|---|
| `FRINK_CONTINUOUS_BATCHING` | `1` turns on the batched decode worker, `0` keeps the private decode loop; unset is off. `-cb` / `--cont-batching` and `--parallel N` set `1`, `--no-cont-batching` `0`. Beside a KV pool or `FRINK_PREFIX_CACHE_ENTRIES` (without paged KV), or on a dedicated engine (Kimi, MLA, Gemma-4, GLM-5.2, GLM-5.4, Kimi Linear, Kimi K3 (GGUF), Kimi K3.1, Ling 3.0, Raon-1 mini, Xing 4.0, Hy4, Hy4 Flash, MiniMax-M3, DeepSeek-V3.2, dots3-note, Mistral Large 4, Inkling 2), the server refuses to start, naming the conflict; paged KV composes with it |
| `FRINK_CB_MAX_SEQS` | Cap on in-flight sequences (`-np N` / `--parallel N`). Each of a request's `n` (or `best_of`) answers is one, and a request for more of them than this is a `400`. Default unlimited. Reported as `frink_scheduler_max_seqs` on `/metrics` |
| `FRINK_CB_PREFILL_CHUNK`, `FRINK_CHUNKED_PREFILL` | Prompt tokens per forward pass, on the batch scheduler and the private loop respectively. On the scheduler it is the granularity at which a long prompt yields to decodes; an image whose rows attend to each other (Gemma 3) runs whole, in steps of `-b`. `-b` / `-ub` set both (the smaller of the two). Defaults: 128 on the scheduler, unchunked on the private loop |
| `FRINK_CB_MAX_QUEUE` | Requests allowed to wait for admission, one whose images are still being encoded included (default `512`); past it, `503` + `Retry-After` |
| `FRINK_CB_MAX_BATCH_TOKENS` | Tokens one tick may run, prompt and generated together (default `256`). The prefill chunk shrinks by the rows decoding in the same tick, never below 16 prompt tokens |
| `FRINK_CB_OVERLAP` | `0` decodes, checks and sends each token's text before the model step that feeds the token, not beside it, and on Metal waits for each step's tokens before launching the next ([which batches do not](API.md#continuous-batching)). The answers are the same. Default on |
| `FRINK_CB_KV_BLOCKS` | Total KV blocks the scheduler may hand out. Unset: derived at load alongside `FRINK_CB_MAX_CONTEXT`, or absent when the model cannot be priced. A request reserves `ceil((prompt + max_tokens) / block_size)` blocks for its lifetime, or with `FRINK_CB_PREEMPT_AFTER_TICKS` set the blocks its prompt fills, taking the rest as it decodes. One with `n` or `best_of` above 1 always reserves the whole length of every answer, so pages of the prompt that the answers share in the paged store are counted once for each |
| `FRINK_CB_KV_BLOCK_SIZE` | Token positions per KV block (default `256`). A request bigger than the whole budget gets `400` (`code: device_memory_budget_exceeded`), not `503` |
| `FRINK_CB_PREEMPT_AFTER_TICKS` | Admission passes the next job may wait before eligible decoding rows are preempted for it (unset: never; `0`: as soon as it does not fit). Eviction prefers the lowest-priority eligible row (ties newest-first, matching the pre-priority newest-first order when no request sets `priority`) and never evicts a row whose priority is strictly higher than the waiting request's. Set, it also makes KV grow lazily: a request reserves the blocks (and paged-store pages) its prompt fills, takes one more as each decode step needs it, and a step that cannot get one preempts in the same priority-then-newest order, itself included. An evicted row keeps its output and sampler state and is re-prefilled from prompt plus generated tokens, so its stream is unbroken. Each row is preempted at most 4 times, after which it reserves its whole answer. Rows on a sliding-window paged lease, and rows whose prompt holds an image, are never evicted and always reserve their whole answer. A request with several answers is admitted with all of them whole, and each is then evicted alone. Counted as `frink_scheduler_preempted_total` on `/metrics` |
| `FRINK_CB_MAX_CONTEXT` | Token positions (prompt + `max_tokens`) one request may ask for, on both decode paths; `-c` sets it. Over it, `400` with `code: context_length_exceeded`, `estimated_bytes` and `limit_bytes`. Unset: derived at load from weights + per-token KV against the device budget, capped at the trained context; no ceiling when the model cannot be priced. A model on an engine of its own (DeepSeek-V4, Qwen4, GLM-5.3-Flash, GLM-5.2 and others) is not priced: unset, its ceiling is the trained context, and a refusal gives zero bytes |
| `FRINK_MODEL_DRAFT` | Draft GGUF for speculative decoding, what `-md` / `--model-draft` sets; see [Server flags](CLI.md#server-flags) |
| `FRINK_SPEC_TYPE` | Drafters for speculative decoding, comma-separated, what `--spec-type` sets; see [the types](CLI.md#completion-flags). `draft-mtp` is the model's own MTP head, and `draft-eagle3` an EAGLE-3 `FRINK_MODEL_DRAFT`. Unset: prompt lookup, or the `FRINK_MODEL_DRAFT` model |
| `FRINK_SPEC_NGRAM` | Sizes of the n-gram drafters, as `mod-n-max=32,simple-size-n=8`: the `--spec-ngram-*` flags without that prefix |
| `FRINK_DRAFT_MAX` | Tokens drafted per verification step (`--draft-max`). Default `3` |
| `FRINK_DRAFT_P_MIN` | Stop a draft block at a token below this probability (`--draft-p-min`). Default `0` |
| `FRINK_SLOT_SAVE_PATH` | Directory for slot files (`POST /slots/{id}?action=save\|restore`), what `--slot-save-path DIR` sets. Unset, the route answers 501. Requires `FRINK_PREFIX_CACHE_ENTRIES` |
| `FRINK_CHAT_TEMPLATE` | A chat template in place of the checkpoint's: Jinja source, or `chatml`. Set by `--chat-template` / `--chat-template-file` |
| `FRINK_CHAT_TEMPLATE_KWARGS` | JSON object of template variables for every render, under a request's own. Set by `--chat-template-kwargs`, `-rea`, `--reasoning-effort`, `--reasoning-preserve`. Default `{"preserve_reasoning": true}` |
| `FRINK_PROMPT_HINTS` | `off` stops the server from telling the model about a `tool_choice` of `none` or a named function. Set by `--prompt-hints`. A request's `prompt_hints` wins. Default on |
| `FRINK_REASONING_BUDGET` | Default `reasoning_budget_tokens`: `-1` unrestricted (default), `0` end the thought at once, `N` tokens. `--reasoning-budget N` |
| `FRINK_SAMPLING_DEFAULTS` | Server-wide sampling defaults, a JSON object in llama.cpp's request field names (`temperature`, `top_k`, `top_p`, `min_p`, `top_n_sigma`, `xtc_probability`, `xtc_threshold`, `typical_p`, `repeat_last_n`, `repeat_penalty`, `presence_penalty`, `frequency_penalty`, `dry_multiplier`, `dry_base`, `dry_allowed_length`, `dry_penalty_last_n`, `dry_sequence_breakers`, `dynatemp_range`, `dynatemp_exponent`, `samplers` as a `;`-separated string, `sampler_seq` as `--sampler-seq`'s characters, `mirostat`), and the request defaults `seed`, `ignore_eos`, `special`, `logit_bias` (a list of `TOKEN_ID(+/-)BIAS` strings), and one of `grammar`, `grammar_file`, `json_schema` (the schema's text) or `json_schema_file`. Laid over the GGUF's own `general.sampling.*` on every load; a request's own field wins. An unknown key or a value the flags would refuse stops startup. Set by the sampling flags, laid over its current value ([CLI.md](CLI.md#sampling-defaults)) |
| `FRINK_PREFILL_ASSISTANT` | Continue a trailing assistant message by default. `0`/`false` off. `--prefill-assistant` / `--no-prefill-assistant`. Default on |
| `FRINK_SSE_ORPHAN_TIMEOUT_MS` | How long a streaming send waits for a stalled client before the generation is cancelled (default `30000`; `0` disables) |
| `FRINK_KV_POOL_BLOCKS` | KV block-pool size (blocks). Bounds the KV all requests may hold; each request still owns a private buffer. A sliding-window layer reserves its window, a dense one the whole sequence (see [`FRINK_KV_WINDOW`](#frink_kv_window)) |
| `FRINK_KV_POOL_BLOCK_SIZE` | Tokens per KV pool block |
| `FRINK_KV_POOL_QUEUE_TIMEOUT_MS` | How long a request waits for free KV before rejection (default `0`). Applies to the pool and paged KV |
| `FRINK_KV_BYTE_BUDGET` | Byte ceiling for the KV block pool, and for a live re-split of it through `POST /v1/cache/rebuild`. Exclusive with `FRINK_KV_POOL_BLOCKS` |
| `FRINK_PAGED_KV_BLOCKS` | Blocks per layer of paged KV: shared pages read through a block table. `frink-server` only. Exclusive with `FRINK_KV_POOL_BLOCKS`/`FRINK_KV_BYTE_BUDGET` and `FRINK_PREFIX_CACHE_ENTRIES` (the server stops naming both). Turns on [prefix sharing](#sharing-pages-between-prompts) |
| `FRINK_PAGED_KV_BLOCK_SIZE` | Positions per paged-KV block. Required with `FRINK_PAGED_KV_BLOCKS`. A request that could not fit the whole store (blocks times this) is a 400, not a 503 to retry |
| `FRINK_PAGED_KV_SLIDE_INTERVAL` | Decode steps between window slides on a paged store (default 128). Applies only when *every* layer slides by the same window |
| `FRINK_PREFIX_CACHE_ENTRIES` | Prefix-cache capacity for the private decode loop: whole KV snapshots in an LRU, reported under `GET /cache/stats`. Each entry is a full copy (Qwen3-8B: about 1 GiB per 7k tokens), so a single agent client wants 1 or 2. A follow-up turn reuses the last one, greedy Metal requests included, and does not encode the images in it again; unset, an image chat encodes every image each turn (#940). An entry serves only the model and LoRA scales that computed it, and a model swap empties the cache. Keeps the private loop and is refused beside paged KV. On a dedicated engine (Kimi, MLA, Gemma-4, GLM-5.2, GLM-5.4, Kimi Linear, Kimi K3 (GGUF), Kimi K3.1, Ling 3.0, Raon-1 mini, Xing 4.0, Hy4, Hy4 Flash, MiniMax-M3, DeepSeek-V3.2, dots3-note, Mistral Large 4, Inkling 2), which builds its own state per request, it and `FRINK_KV_POOL_BLOCKS` are refused at startup |
| `FRINK_EXPERT_CACHE_BYTES` | MoE expert-streaming cache budget; see [Expert streaming](#expert-streaming) |
| `FRINK_SSD_STREAMING` | `1`, stream MoE experts from disk; `0`, never. Unset decides at load; see [Expert streaming](#expert-streaming) |
| `FRINK_EXPERT_READERS` | Threads that read streamed MoE experts from disk, 1 to 64 (default `8`). Any other value stops the load. See [Expert streaming](#expert-streaming) |
| `FRINK_EXPERT_IO` | How streamed MoE experts are read: `direct` (default), past the OS file cache, or `cached`, through it. Any other value stops the load. See [Expert streaming](#expert-streaming) |
| `FRINK_EXPERT_GATE_AHEAD` | `1`, guess the next layer's experts and start reading them a layer early (default `0`). CPU and Metal decode of a streamed GGUF model only: refused at load with another GPU backend on, for Kimi, for DeepSeek-V4 and V4.1, for Mistral 5, for Qwen4, for GLM-5.3-Flash, for ZAYA1 or for Metis 1.6. Any other value stops the load. See [Expert streaming](#expert-streaming) |
| `FRINK_EXPERT_PROFILE` | `1` (the default), remember which experts of a streamed model were used, for its next load; `0`, neither read nor write that file; `reset`, delete each loaded model's file first. Any other value stops the start. See [Between runs](#between-runs) |
| `FRINK_REPACK_CACHE_BYTES` | Bytes the interleaved-weight (`repack`) cache may retain, evicting least-recently-used. `0` disables it (every CPU matvec repacks per call). Unset: a quarter of available memory less the fit headroom and `FRINK_EXPERT_CACHE_BYTES` |
| `FRINK_GPU_VRAM_BUDGET_BYTES` | Cap GPU-resident MoE experts (`0` = CPU experts on Metal). Refused at startup on Inkling 2, which places its own matvecs (`-ngl all` on Metal) and reads no budget, on Qwen4, GLM-5.3-Flash, ZAYA1, Metis 1.6, RWKV-7 and DeepSeek-V4, which run whole on Metal or on the CPU, and on DeepSeek-V4.1, Mistral 5 and RWKV-6, which run on the CPU only |
| `FRINK_DEVICE_BUDGET_BYTES` | Override the probed memory budget the pre-load KV check plans against (Metal `recommendedMaxWorkingSetSize` / free VRAM / host RAM minus a reserve). For container limits and shared GPUs |
| `FRINK_PIN_BUDGET_GB` | Override the page-locking budget for expert-bank placement. Unset: no cap on plain Linux; 40% of physical RAM on WSL |
| `FRINK_BENCHBW_PATH` | Path to this host's bandwidth profile (`frink bench-bw`). Otherwise one file per GPU uuid under `$XDG_CACHE_HOME/frink/benchbw/`, then the legacy `benchbw.json`. A file that does not parse yields no profile |
| `FRINK_DECODE_LOG_INTERVAL` | Decode forwards between batch status lines (default 40; `0` logs every one; unparseable takes the default) |
| `FRINK_ACCOUNTING_OUTBOX` | Directory accounting receipts are written to, atomically and idempotently by receipt id, before `POST /v1/admin/prepare-stop` answers. Unset: no outbox |
| `FRINK_INSTANCE_ID` | Names this engine generation for the receipt id. Unset: the pid plus the process's start time |
| `FRINK_QOS_LOG` | `1`, log each rayon worker's macOS QoS class at pool start |
| `NO_COLOR` | Any value turns off ANSI colour in `frink run` / `frink cli`. Colour is also off whenever stderr is not a terminal |
| `FRINK_COLOR` | `1`, force ANSI colour on even when stderr is not a terminal |
| `FRINK_QUIET` | Any value drops the `loaded in ...` line `frink run` prints to stderr |

### Expert streaming

Off by default; `frink` and `frink-server` turn it on only when the
weights will not fit (every shard's tensors against available memory,
less 4 GiB for KV and activations, or less the model's own size when
that is smaller), and print both figures and the cache size they chose:
what is left beside the tensors that stay resident and a reserve for
everything else, at least 2 GiB. The reserve is 4 GiB, or an eighth of the
machine's memory where that is more, the same as the lock's. For
DeepSeek-V4 the history of a sequence at the run's context counts too, and on
Metal what the GPU can hold. It is
slower than running resident. `FRINK_SSD_STREAMING=1` streams through
2 GiB whatever fits, `0` forces resident loading, and
`FRINK_EXPERT_CACHE_BYTES` sets the budget and wins over both; a value
that does not parse stops the load. A host whose available memory is
unknown resolves to resident. A model with no quantized routed experts
has nothing to stream: it loads from the mapped file with a warning, as
llama.cpp loads it. So does a Kimi safetensors checkpoint, whose experts
are not counted. GLM-5.2, GLM-5.4, Kimi Linear, Kimi K3 (GGUF), Kimi K3.1, Ling 3.0, Raon-1 mini, Xing 4.0, Hy4, Hy4 Flash, MiniMax-M3, DeepSeek-V3.2, dots3-note and Mistral Large 4 always keep their experts resident, and say that
`FRINK_EXPERT_CACHE_BYTES` has no effect.

The budget buys whole slots of the largest expert's size. Before
anything runs, the load prints one line (`frink: expert store: N of M
routed experts resident`) with how many, how much of the model that puts
in memory, how much is read from disk, and that it is slower than a model
held in memory. How much slower has not been measured. On Metal the slots
are one buffer, so there are never more than the device's largest buffer
holds, nor than its recommended working set leaves beside the resident
tensors and the headroom; the line says when that cut the budget. The experts picked most in recent tokens stay resident (a
pick's weight halves in about 83 tokens), and a miss colder than every
resident expert is used once and not kept. On Metal the slots are one
Shared buffer, not counted again by `FRINK_METAL_WEIGHT_CACHE_BYTES`,
and the packed MoE kernels read it in place. A streamed layer decodes
through the per-layer launch with host routing (the whole-model decode
stack routes on the GPU, before anything could be pinned) and prefills
through the fused prefill stack while the slab can hold every expert of
the run's streamed layers at once, through the host-routed batch launch,
in chunks of tokens whose experts fit, when it cannot, and on the host
when one token's top-k alone needs more slots than there are.

Missed experts are read on `FRINK_EXPERT_READERS` threads, so the misses
of one token's top-k are read at once. On the host, a layer's top-k
starts reading as soon as the router has chosen it, and the shared
experts run while it reads; a host prefill reads the next expert ahead
of the one computing. The reads change when bytes arrive, never which
experts are resident or what is computed.

Expert reads bypass the OS file cache (`O_DIRECT` on Linux, `F_NOCACHE`
on macOS), so a read expert is in RAM once, in the store. A filesystem
that refuses is read through the cache instead, with a line saying so,
and on Linux the pages of each read are dropped after it; other systems
always read through it. `FRINK_EXPERT_IO=cached` asks for the file
cache, which can pay when the checkpoint does fit in RAM. On Metal the
streamed experts are left out of the buffers that map the checkpoint, so
they stay out of the file cache there too, but for the pages they share
with a resident tensor; the line `frink: Metal maps N of the file's M
bytes` counts both
([`plans/out-of-core-moe.md`](plans/out-of-core-moe.md)).

`FRINK_EXPERT_GATE_AHEAD=1` runs each streamed layer's router once more,
a layer early, and starts reading the experts it names behind every read
a step is waiting on. The layer's own router still decides; a wrong
guess costs its read. The guessed reads hold at most a quarter of
`FRINK_EXPERT_CACHE_BYTES` beside the cache, or one expert if that is
more.

Filled slots are locked in physical memory, so that the system does not
swap or compress what was kept to save a read. A thread locks them as
they fill, at most 256 MiB at a time, never on a decode step. Before each
piece it checks that 4 GiB, or an eighth of the machine's memory if that
is more, is still available (for a model smaller than that, the model's
own size), and it never locks what the resident tensors still need. What
is not locked can be swapped out, and the load line says how much that
is. If the system refuses (on Linux the limit is `ulimit -l`), one
warning says so and the model runs without the lock. `-lm mmap` and
`-lm none` turn it off. A host whose available memory is unknown locks
nothing.

#### Between runs

`frink run` and `frink-server` keep one small file for each streamed GGUF
model, `expert-profiles/<hash>.json` in the cache directory
(`FRINK_CACHE`, else `$XDG_CACHE_HOME/frink`, else `~/.cache/frink`),
never beside the model. It holds, for each streamed layer, how many
tokens were routed and how many of them chose each expert:

```json
{"version":1,"model":"9c1f0a7be2d4c655","layers":[{"layer":3,"tokens":5120,"selections":[17,0,402]}]}
```

No text, prompt, token or path is in it. The next load ranks the experts
by it and reads the most used ones into the empty slots in the
background: one at a time, only while no other expert is being read, on a
thread of its own, evicting nothing. The first token does not wait for
it. The counts fade from there as in one long run.

The file name is a hash of the model's path. `model` is a hash of every
tensor's name, type, shape and offset and of the size and modification
time of every file the model is split into; the weights are not read for
it. If it does not match, or the file is damaged, one line says so and a
new profile is started. A model that was moved or copied starts without
one.

It is written when the model is unloaded, when the program ends (Ctrl-C
and SIGTERM included), and every five minutes in between. A write that
fails is said once and fails no request. Several processes may share a
file: each adds its own counts, and each write replaces the file whole. Two writes at the
same instant can lose the counts of one. A file is at most 4 MiB, at most
64 are kept, and counts are halved as they grow, so old use fades.

`FRINK_EXPERT_PROFILE=0` turns this off, `reset` deletes the profile of
each model as it is loaded, and deleting the `expert-profiles` folder
deletes them all. There is none for a model whose experts are all in
memory, since nothing of it is read from disk, for a Kimi safetensors
checkpoint, or for a program that uses Frink as a library, unless it
calls `frink_models::expert_profile::keep`.

Which experts are in memory never changes which ones run. On the CPU the
logits are those of the resident model bit for bit. On Metal it can decide
which kernel runs a layer, and so the last digits of its logits, as it
already did within one run.

### Sharing pages between prompts

Paged KV also turns on a radix prefix cache over the same pages; there
is no separate switch. Each prompt is matched against a tree of
computed prefixes keyed by page; the matched pages are locked and
reference-counted, so many conversations off one system prompt hold one
copy of its KV. Reuse shows as `usage.cached_tokens`. There is no
aggregate hit rate on `/v1/stats` or `/metrics` and no eviction knob:
back pressure is the page store running out plus
`FRINK_KV_POOL_QUEUE_TIMEOUT_MS`.

A request that sends `cache_salt` gets its own tree (same page pool),
and so does every model and set of LoRA scales, since a page answers
only for the weights that computed it. Eviction takes from each tree in
turn. An image's rows are in the tree too, known by the image's file, so
a later turn neither decodes nor encodes them again. A page that ends
inside an image is reused only by a prompt that goes on past that image:
a request starts from the last page that cuts none, so small blocks reuse
more of a prompt with images. A model swap frees the old model's pages at once, or, for a page a
request is still reading, when that request ends. The store keeps the
shape of the model the server started with, so `/admin/models/load`
refuses a model that keeps KV rows of another width or type, or has more
layers; its pages could not hold them. This is a different
mechanism from `FRINK_PREFIX_CACHE_ENTRIES` (whole copied snapshots);
the two cannot be on at once.

## Containers

Tagged releases publish Linux x86-64 server images to
`ghcr.io/antonellof/frink`: `vX.Y.Z` for the CPU and `vX.Y.Z-cuda` for
CUDA. Set `TAG` to a release and `FRINK_API_KEY` to a bearer token:

```bash
docker run --rm -p 127.0.0.1:8383:8383 \
  --mount "type=bind,src=$PWD/models,dst=/models,readonly" \
  -e FRINK_MODEL_PATH=/models/model.gguf -e FRINK_API_KEY \
  "ghcr.io/antonellof/frink:$TAG"
```

For CUDA, add `--gpus all` and use `${TAG}-cuda`. The host needs the
NVIDIA Container Toolkit and a driver compatible with CUDA 12.9.

- The container runs as UID 10001, which must be able to read the model.
- Requests to `/v1/*` need `Authorization: Bearer <token>`.
- A volume at `/var/lib/frink` keeps conversations when the container is
  replaced.
- To build an image from this repository, Linux AArch64 included, run
  `docker build --target cpu -t frink:cpu .`, or `--target cuda`.

## Security and transport

Everything except `/health` sits behind `FRINK_API_KEY` when it is
set, including `/admin/*`, `/metrics` and `/cache/stats`.

| Var | Effect |
|---|---|
| `FRINK_API_KEY` | Bearer token (`Authorization: Bearer <key>`) required by every route except `/health`, the `/admin` control surface included. Several keys are a comma-separated list, split as llama-server splits `--api-key` (a key holding a comma goes in double quotes). Set but holding no key is a startup error. `--api-key` / `--api-key-file` set it |
| `FRINK_API_KEY_MAX_PRIORITY` | The highest request `priority` each key may ask for: comma-separated integers, one per key in the order of `FRINK_API_KEY`, an empty entry for no limit (`FRINK_API_KEY=a,b` with `10,` limits `a` only). Any other number of entries is a startup error. `--api-key-max-priority` sets it |
| `FRINK_ALLOW_UNAUTHENTICATED_REMOTE` | `1`, permit binding a non-loopback address with no API key. Without it the server refuses to start that way |
| `FRINK_TLS_CERT` / `FRINK_TLS_KEY` | PEM cert and key; both or neither (one alone is a startup error). Unset is plain HTTP. `--ssl-cert-file` / `--ssl-key-file` set them |
| `FRINK_CORS_ORIGINS` | Comma-separated exact origins; `*` is rejected. Needed to serve Frink Studio (`ui/`) from another origin; `ui/`'s dev server (`npm run dev`) proxies the API instead |
| `FRINK_RATE_LIMIT_PER_MINUTE` | Global request cap. A non-integer value is a startup error |
| `FRINK_JOURNAL_PATH` | Where the process-lifecycle journal is written |
| `FRINK_CONVERSATIONS_DIR` | Where server-side conversations are stored, one JSON file each (default `./frink-conversations`). Nothing is evicted; the caps refuse with a reason |

## Kernel-lookup registry

Every kernel lookup is resolved once at load and recorded; the registry
is then sealed, and a later miss that takes a fallback warns once with
its call site (`frink_core::kernel_registry`).

| Variable | Purpose |
|---|---|
| `FRINK_KERNEL_REGISTRY` | `1`, print the whole load-time kernel table (backend × op × quant kind, with tensor role and fallback). `0`, record nothing. Default: print only misses that run off the selected accelerator |
| `FRINK_ALLOW_UNKNOWN_TENSORS` | `1`, load a checkpoint carrying tensors this build never reads, with a warning. Default is refusal, since an unread tensor is a missing term of the graph |
| `FRINK_ALLOW_MULTIPLE_INSTANCES` | `1`, start even though another frink process holds a model. See [One model at a time](CLI.md#one-model-at-a-time); `--allow-multiple-instances` does the same for one run |
| `FRINK_INSTANCE_DIR` | Where the running-instance registry lives (default `$XDG_CACHE_HOME/frink/instances`, else `~/.cache/frink/instances`) |
| `FRINK_STRICT_KERNELS` | `1`, refuse a model whose weights have no kernel on the selected accelerator instead of running a slower path. Set it in CI and benchmark harnesses |
| `FRINK_ALLOW_UNAUDITED_ARCH` | Run an architecture never verified against llama.cpp on the shared generic-GQA path. Off by default (refused); set it to compare against llama.cpp yourself |

## Metal instrumentation

These print numbers and change nothing else.

| Variable | Purpose |
|---|---|
| `FRINK_METAL_MM_TIMING` | `1`, total the host's wall-clock setup / GPU-wait / readback microseconds across the prefill GEMM paths |
| `FRINK_METAL_GPU_TIMING` | `1`, running mean of GPU-clock milliseconds per tagged submission (`moe-decode/tok`, `dense-decode/tok`, `prefill-dense-stack`, `gdn-prefill`), excluding host stalls |
| `FRINK_METAL_KERNEL_TIMING` | `1`, attribute the GPU time of the dense and MoE decode stacks, the dense prefill stack and the recurrent prefill run (`gdn-prefill`) to dispatch kinds (matvec or GEMM, attention, norm, RoPE, ...; prefill rows are prefixed `pf_`, and a MoE layer's prefill FFN is split into its parts, `moe_router` to `moe_wsum`). Each op group gets its own sampled encoder while on, so compare ratios between runs measured the same way |
| `FRINK_METAL_BARRIER_LOG` | `1`, log the running barriers-per-op ratio from `MemRanges` (`1.00` is fully serialised) |

## Test and development fixtures

`FRINK_TEST_*` points an `#[ignore]`d test at a local checkpoint too
large to commit. `cargo test --workspace` passes with none set; the
tests that read them skip.

| Variable | Purpose |
|---|---|
| `FRINK_TEST_MODELS_DIR` | Root the real-GGUF sweeps scan (default `models`), for `bos_policy`, `chat_template_real_gguf`, `paged_metal_parity` and `model_swap_isolation`; useful in a worktree. Unrelated to `FRINK_MODEL_DIR` |
| `FRINK_TEST_GEMMA2_GGUF` | Gemma-2 GGUF for the Metal quality gate |
| `FRINK_TEST_QWEN2MOE_GGUF` | Qwen2-MoE GGUF for the "capital of France" check |
| `FRINK_TEST_SMOLLM2_GGUF` | SmolLM2 GGUF for the same check on Metal |
| `FRINK_TEST_PAGED_PARITY_GGUF` | GGUF for the paged-vs-contiguous KV parity test |
| `FRINK_TEST_RECEIPT_CHECKPOINT` | The pinned Llama-3.1 Q4_K_M GGUF the checkpoint-receipt test hashes |
| `FRINK_TEST_KIMI_SHARD_DIR` · `FRINK_TEST_KIMI_MOE_SHARD_DIR` · `FRINK_TEST_KIMI_TOKENIZER_PATH` | Kimi shards and tokenizer for the real-data tests |
| `FRINK_TEST_INSPECT_PATH` | A real `.gguf` for the tensor-table dump in `frink-gguf` |
| `FRINK_TEST_CHAT_TEMPLATE_NOW` | Pins the clock chat templates read (`strftime_now`, `date_string`, `datetime`) to these Unix seconds, as UTC. Unset, local time. The only one read from library code |
| `FRINK_REQUIRE_VULKAN` | `1` turns a Vulkan test's "no device, skipped" into a failure (CI's lavapipe job) |

Development tools:

| Variable | Purpose |
|---|---|
| `FRINK_LLAMA_LOGITS` | Path to a `llama_logits` reference dumper for `frink parity` (`--dumper`). Otherwise `target/llama_logits`, then `.local-scripts/llama_logits` |
| `FRINK_PRESET` | With `FRINK_MODEL_PATH` unset only: the architecture sketch `frink-server` builds random weights for (default `glm-5.2`), with a warning |

## Removed

Setting these does nothing; the default they chose between is now the
only path.

`FRINK_METAL_MATMUL` · `FRINK_METAL_MUL_MM` · `FRINK_METAL_LOGITS` ·
`FRINK_METAL_GREEDY_GPU` · `FRINK_METAL_WEIGHT_COPY` ·
`FRINK_METAL_PREFILL_FUSE_O` · `FRINK_METAL_FA_EXT` ·
`FRINK_METAL_FA_MMA` · `FRINK_METAL_FA_NQ` ·
`FRINK_METAL_MOE_RESIDENT` · `FRINK_METAL_MOE_STACK` ·
`FRINK_METAL_MOE_ABLATE` · `FRINK_METAL_MOE_FUSED_GATE_UP` ·
`FRINK_METAL_MOE_GATE_THEN_SILU` · `FRINK_METAL_MOE_BARRIER_LOG` ·
`FRINK_GEMV_DEDICATED` · `FRINK_GEMV_THREADS` ·
`FRINK_MIN_TASK_MACS`

## `FRINK_KV_WINDOW`

A sliding-window layer only attends over its last `window` positions,
so the contiguous host store drops older rows per layer: an alternating
model (Gemma-2/3, gpt-oss) evicts in its windowed layers (those
`attention.sliding_window_pattern` or the per-layer array names) and
keeps everything in its full-attention ones. On Gemma-3-4B at 32768
tokens of host f32 KV:

| | bytes |
|---|---|
| `FRINK_KV_WINDOW=0` (every layer holds everything) | 9,126,805,504 |
| Default, at rest | 1,678,098,432 |
| Default, admission ceiling (prefill peak) | 1,962,934,272 |

A windowed layer's rows cycle between `window + reserve` and
`window + slack` (half a window of slack, half of it a rollback
reserve). Admission and `--ctx-size auto` price each windowed layer at
the top of that cycle (`KvWindow::max_rows`, via `KvBudget`), so a run
with the switch on is offered the context it can really carry. Output
is token-identical with it on or off.

How state that moves backwards is handled:

- **Speculative decoding.** Every drafter (prompt lookup, `--spec-type`,
  `--model-draft`) has its draft cut to `KvCache::rollback_limit`, so a
  small window shortens the drafts.
- **The prefix cache** stores windowed caches and reuses one only for a
  match it can still truncate to; a request diverging further back than
  the reserve is a miss, counted as `refused_windowed`.
- **`n > 1`** forks clone the caches, window included.
- **Slot files** hold a whole history, so a slot save keeps every row.
- **Context shift** is refused before any of this matters.

It turns itself off under `FRINK_METAL_ATTN` (on by default on Metal;
`FRINK_METAL_ATTN=0` attends for a windowed layer on the host and evicts as the CPU does),
and on a draft model's decoder.

The KV pool (`FRINK_KV_POOL_BLOCKS`) holds the same evicting caches,
and a windowed layer reserves its window from it rather than the whole
sequence: `KvWindow::peak_rows`, the larger of the prompt (forwarded as
one batch before the layer first evicts) and `window + slack` plus one
speculative block (`KvWindow::max_rollback`), as llama.cpp sizes its
SWA cache at the window plus one batch. A dense layer still reserves
every position. Gemma-3-4B at host f32 with 16-position blocks, per
request:

| Prompt + `max_tokens` | Every layer reserves the sequence | Windowed layers reserve their window | Saved |
|---|---|---|---|
| 512 + 8192 | 2,424,307,712 | 786,038,784 | 1,638,268,928 |
| 512 + 32256 | 9,126,805,504 | 1,771,700,224 | 7,355,105,280 |
| 4096 + 4096 | 2,281,701,376 | 1,308,622,848 | 973,078,528 |

A prompt longer than the window is still reserved whole, because the
layer holds all of it while the prompt is attended over (#61's prompt
region). The pool's immovable refusal names this same reservation.

The paged store (`FRINK_PAGED_KV_BLOCKS`) does not evict per layer
(a page group holds one block in every layer, so only a model whose
every layer slides by one window slides there), and the server's own
pre-load ceiling is still priced at the full number
([#61](https://github.com/antonellof/frink/issues/61)) because it is
computed before the store is chosen. The byte figures in a
context-length refusal (`ContextCeiling::bytes_for`) are the unwindowed
ones; the decision itself uses the windowed ceiling.
