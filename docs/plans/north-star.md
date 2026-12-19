# Roadmap

> **One goal.** Frink replaces llama.cpp on the hardware people own (a
> Mac, one consumer NVIDIA card, a CPU box): the same models, the same
> commands, the same tokens, at least the same speed, and a server that
> holds up under load.

This page is the goal and the only ranking of the work. Each item is a
GitHub issue; the decisions are [ADRs](../adr/README.md); a plan file
in this directory is the design of one item in flight, never a second
ranking. What has shipped is in [`CHANGELOG.md`](../../CHANGELOG.md),
with its evidence.

## Done means

For a GGUF that llama.cpp runs at the pinned commit
([ADR 0001](../adr/0001-llama-cpp-is-the-reference.md)):

1. **It loads**, or refuses in one sentence naming what is missing
   ([ADR 0002](../adr/0002-refuse-rather-than-approximate.md)).
2. **Same tokens** at temperature 0, checked by `frink parity` against
   libllama, including a multi-step greedy decode, and the same prompt
   for the same chat request
   ([ADR 0011](../adr/0011-the-oracle-runs-in-ci.md)).
3. **It runs on the backend asked for**: every quant kind has a kernel
   there, or the receipt says it fell back to the host
   ([ADR 0010](../adr/0010-coverage-before-speed.md)).
4. **Not slower** on the same host, file and backend
   ([ADR 0006](../adr/0006-measurement.md)).
5. **Same command**: a llama.cpp command line works unchanged, or the
   difference is listed ([ADR 0005](../adr/0005-same-commands-as-llama-cpp.md)).

## Where it stands

Each row names what decides it, so this page holds no figure of its
own. Checked 2026-11-13, at 0.63.0.

| Point | Decided by | State |
|---|---|---|
| 1. Loads | `frink archs`, `tests/arch_coverage.rs`, the triage in [`MODELS.md`](../MODELS.md) | Every text-generation architecture llama.cpp names runs or refuses by name. A few refuse as unaudited and need new code (#538). |
| 2. Same tokens | `frink parity` and CI's oracle job (`scripts/oracle.sh`); the render census for prompts | Every served architecture matches on its fixtures on the CPU. The Metal decode agrees with the CPU within rounding on every graph fixture; `hrm_text` amplifies that rounding past the line and is listed (`KNOWN_METAL_DIVERGENCES`). Every `tokenizer.ggml.pre` splits as libllama does or is refused by name (#629). The chat-prompt differences left are listed deviations |
| 3. Backend | [`KERNELS.md`](../KERNELS.md), generated and drift-tested | Every kind has a kernel on CPU, Metal and CUDA. Some CUDA kinds have never run on a GPU (#405). Vulkan serves a decode and prefill stack for its kinds, opt-in (#651) |
| 4. Not slower | `frink bench --render`, [`RESULTS.md`](../../benchmarks/RESULTS.md) | On an M5 Max, Metal is level with or ahead of llama.cpp on prefill and decode for every family measured (dense 135M to 12B, Gemma-2/3/4, gpt-oss, OLMoE, Qwen3-30B-A3B), in best-of interleaved runs on a shared host (#631). The recurrent families (Mamba-1.4B, FalconMamba-7B, Granite-4.0-H, Falcon-H1, LFM2) are ahead on decode and on prefill except LFM2, whose prefill is at 98%: its GEMMs run at llama.cpp's rate, and most of the rest is the host copying the conv history (every row, 40 MB for 512 tokens) into the layers' caches; a quiet-host run by a person is still owed (ADR 0006). CPU is close on decode and behind on some prefill. CUDA is behind on both (#133, #259). Many published rows predate the current code (#542) |
| 5. Same command | `crates/frink-cli/src/llama_flags.rs`, which pins the gap | The common flags work. A tail of `llama-cli` / `llama-server` flags and `LLAMA_ARG_*` variables is still unaccepted (#404) |

## Priorities

One list, in order. The order is: wrong answers against llama.cpp
first, then the reference itself, then Metal (the backend at parity,
verifiable on our own hardware), then architectures, then the backends
that need a rental, then the command and serving surface. Code that
needs hardware is finished with its ignored tests first; the checks are
batched, and a rental is asked for before it is booked.

### A. Correctness against llama.cpp (urgent)

A wrong token is the one failure the goal cannot tolerate, and the
oracle makes each of these cheap to verify.

1. ~~**Pre-tokenizer arms still missing** (#629)~~ **DONE**: every
   `tokenizer.ggml.pre` splits as libllama does or is refused by name
   (#636).
2. **The listed numeric deviations** ([ADR 0009](../adr/0009-numerics-follow-ggml.md)),
   largest first: the dot products that do not reduce in ggml's order
   yet. On ARM with i8mm, pure Q2_K to Q6_K, Q4_1 and Q8_0
   Llama-3.2-1B match libllama bit for bit on the CPU (#584, #838),
   and on x86 every Q2_K to Q6_K, Q4_1 and Q5_1 product is libggml's
   in an AVX2 build without AVX-512 and in an SSE4.2 one (#895). On
   ARM, with i8mm or DotProd alone, so is every Q2_K to Q6_K, Q4_1 and
   Q5_1 product, whatever the row count and for routed experts too
   (#899). Left are Q2_K on AVX-512, x86 hosts with AVX and no AVX2,
   and Q5_0 on ARM. A MoE router's F32 product and softmax are ggml's
   too (#918).
   On Metal, the vision tower's batches of up to 16 rows still take a
   half-staged GEMM where ggml-metal runs f32 kernels; every other
   matmul follows ggml's rules (`frink_metal::few_row`, #902, #909), but
   for Inkling's routed experts, which run token by token.

### B. The reference

3. **Keep the oracle on llama.cpp's head.** Move `tools/llama_cpp_pin`
   when upstream adds architectures or changes served behaviour, run
   `scripts/oracle.sh`, and replace
   [`parity-audit-2026-12-18.md`](parity-audit-2026-12-18.md) with the
   new pin's audit (its title is held to the pin by
   `tests/oracle_manifest.rs`). The scheduled `--report-only` run
   against master says when.
4. **Every quant kind on every backend, and a test that says which do
   not** (#405). The generated matrix and `frink inspect-plan` report
   static coverage. Benchmark receipts record the kernel registry's host
   projection fallbacks. A CUDA MoE layer that
   falls out of the resident stack runs its routed experts on the
   device through the stack's own launches: `launch_routed`, the
   resident stack's routed matvec and grouped GEMM with the caller's
   host routing, for a decode token and a prefill batch alike
   (`frink_cuda::prefill::launch_routed`; #619 was closed for that
   reason, its branch `feat/cuda-moe-id` kept).

### C. Metal

The backend at parity. Everything here can be checked on our own Mac,
without a rental.

5. ~~**Verify what landed untested on Metal**~~ **DONE**: `frink-metal`'s
   ignored tests and `frink-models`' Metal graph suites pass on an M5
   Max, and CI runs both. `frink-server` with a DFlash draft on Metal,
   on the private loop and with `--cont-batching`, returns the same
   temperature-0 text as without the draft and reports accepted draft
   tokens. An autoregressive draft is refused on Metal (its KV would
   live on the device) and was verified the same way with `--device cpu`
   (#600, #533). The CUDA checks are item 12.
6. **Re-measure the stale Metal rows** (#542), on a quiet host, by a
   person (ADR 0006).
7. **MoE larger than memory** (#406,
   [`out-of-core-moe.md`](out-of-core-moe.md)): streamed layers run the
   packed `mul_mv_id` decode and both Metal prefill MoE paths over the
   expert store's slot slab, and misses are read asynchronously on a
   reader pool past the OS file cache, prefetched after the router on
   the host bodies and, opt-in, a layer ahead of it on the host and on
   Metal. Metal maps only the tensors the GPU reads resident, in buffers
   within the device's limit, so streamed experts stay out of core there
   too. Streaming turns itself on when the weights do not fit. Next: a
   run that really exceeds memory, and its measurement.
   DeepSeek-V4 and V4.1 and Mistral 5 (`nemochonk`) stream their experts
   through the same store on the CPU, and V4.1 reads its Engram table from
   disk by the row. Of the three, only Mistral 5 Nano has run on a real file.

### D. Architectures

8. ~~**One file per architecture** (#403)~~ **DONE**: Each `ModelDef` now carries its `ArchProfile`, `architecture_catalog` is a compile-time `static`, and the old `catalog_dedicated.rs` / `catalog_neox.rs` are deleted.
9. **The architectures that refuse as unaudited** (#538), each as one
    file with a libllama golden and a greedy decode, or a refusal with
    its reason in [`MODELS.md`](../MODELS.md). `deepseek4` and
    `deepseek41` run on the CPU ([`deepseek4.md`](deepseek4.md)); neither
    has run a real checkpoint. `nemochonk` runs on the CPU
    ([`nemochonk.md`](nemochonk.md), #885) and matches libllama on the real Nano file (f16 cache);
    device kernels are open.
10. **Multimodal** (#407): the Qwen-family projector first (`--mmproj`,
    image input on chat completions, Responses and Messages), every
    other projector type refused by name. The largest group of models
    llama.cpp serves and frink does not. Plan:
    [`multimodal.md`](multimodal.md). Steps 1 to 3 (the Qwen2-VL,
    Qwen2.5-VL and Qwen3-VL vision towers held to libmtmd's embeddings)
    and step 4 (their text towers, `qwen2vl` and `qwen3vl`, served as
    text models, then decoding through an image from the library on
    the host CPU, held to libmtmd + libllama) are in, and so is step
    5: PNG and JPEG decoded to libmtmd's (Wuffs') bytes, `--mmproj` /
    `--image` on `frink run` (5a), and `--mmproj` on the server with
    `image_url`, `input_image` and Messages `image` blocks as `data:`
    URIs or `file://` under `--media-path` (5b). Step 6a decodes
    through an image on Metal's device bodies, and 6b runs the vision
    encoder on Metal (`--mmproj-offload`, on by default); step 8 takes
    any number of images per prompt, on the CPU and Metal. Step 7's
    first projector after Qwen is Gemma 3 (`gemma3`: rows at text
    positions, decoded with causal attention off), then Pixtral
    (`pixtral`: Mistral Small 3.1 and 3.2, Pixtral 12B), then LLaVA 1.5
    (`mlp`, Yi-VL's normed form included), then Idefics3 (`idefics3`:
    SmolVLM, SmolVLM2), InternVL (`internvl`: 2.5 and 3 over `qwen2`),
    LLaVA 1.6 (`mlp` with pinpoints) and MiniCPM-V (`resampler`: 2.5 to
    4.5), whose images are cut into tiles, all on the CPU and Metal.
    CUDA, ROCm and Vulkan decoding, then a CUDA encoder, are the rest of
    step 6.

10b. **Audio** (#855): speech input and text-to-speech, both through
    `libmtmd` as llama.cpp serves them (`llama-tts`, `/tts`,
    `/v1/audio/speech`). It comes after item 10 and reuses its mmproj
    loader, oracle dumper and media path. Audio input first, on one
    projector held to libmtmd's embeddings. Then Qwen3-TTS, whose
    audio must match `llama-tts` at the pin. Every other audio model
    stays refused by name until its own step.

### E. CUDA and other GPUs (one batched rental)

11. **CUDA to parity**: decode (#133), prefill (#259), and the kinds
    that have never run on a GPU (#405). The largest speed gap, on the
    hardware most people own.
12. **Run the queued CUDA hardware tests**: the commands in the bodies
    of #606, #613, #615 and #578. CUDA graph decode replay
    (`FRINK_CUDA_GRAPH=1`, #537) stays off until its test passes and
    the replay is measured.
13. **Vulkan beyond its current stack** (#651), and **AMD**: ROCm on
    RDNA and CDNA, the Ryzen AI NPU spike (#494, [`amd.md`](amd.md)).
    The decode gate has run on an NVIDIA GB10 in addition to MoltenVK
    and lavapipe. Still queued for RADV, AMDVLK, or an Intel iGPU:
    `cargo test -p frink-vulkan --features vulkan` and
    `FRINK_VULKAN=1 cargo test -p frink-core --features vulkan vulkan -- --test-threads 1`,
    then any tok/s figure and the default flip, then zero-copy weights
    (`VK_EXT_external_memory_host`) and subgroup and cooperative-matrix
    tuning.

### F. Same commands, same API

14. **The flag and `LLAMA_ARG_*` tail** (#404): RoPE and YaRN overrides now accepted on `frink run`. Still open: automatic memory planning (`--fit` and family, pricing target, draft and every slot) and `--cache-reuse`: implement, or refuse by name.

### G. A server that holds up under load

Speculation inside the continuous batch has landed (#614, #615) and
DFlash drafts with it (#606, #608).

15. **Drafters still missing**: multi-token-prediction heads as a
    drafter (#533), recurrent targets drafting in the batch (needs a
    batched checkpoint), and per-token recurrent snapshots so a partial
    accept does not replay.
16. **Scheduling**: request priority landed (#541), with a limit per
    API key (#880). Preemption with lazy
    KV growth was measured and stays opt-in (#761): it thrashes at the
    per-row cap and stalls ticks on re-prefill (serving-parity-audit).
17. **Memory**: per-layer sliding-window eviction in the paged store,
    and the prompt region on every store (#61; the pool reserves a
    windowed layer's window since #61's pool step); KV quantization on the CUDA store and `q4_0` on the host
    (#535: the CPU `q8_0` store has landed); continuous batching on by
    default off Metal once a receipt exists.

### H. Reach

18. **Quantized safetensors** (FP8 blockwise, GPTQ, AWQ) and
    quantizing a BF16 checkpoint while loading it (#539). The generic
    loader it builds on reads BF16/F16 Qwen2, Qwen3 and Llama (and
    Mistral) directories as the converter's GGUF; more architectures come a row at a time, each
    with the byte-identity check ([`MODELS.md`](../MODELS.md#hugging-face-directories)).
19. **CPU decode scheduling** (#27): a persistent worker pool in place
    of a fork-join per operation, and the quiet-host receipt.
20. ~~**Container images** for CPU and CUDA (#544)~~ **DONE**: CPU and CUDA server images ship, tagged on upstream releases.

**Not now:** image generation (Qwen-Image, FLUX, Stable Diffusion):
llama.cpp has none, so there is no oracle, and taking it on needs a
second one ([ADR 0012](../adr/0012-generation-outside-llama-cpp.md)).
Tensor, pipeline and multi-node parallelism,
prefill/decode disaggregation, MCP tool invocation, an embedded chat
page or desktop shell, and the 2023 architecture tail beyond what the
generic path covers. Each comes back when the items above are done, or
when someone argues it ahead of one.

## Where frink should win

Parity makes frink a substitute. These make it the better choice, and
each is a claim that can be measured:

- **Serving under load.** Continuous batching, paged KV, a prefix
  cache, preemption and speculation inside the batch give higher
  aggregate tok/s at 16 concurrent requests than `llama-server` on the
  same host (items 15 to 17).
- **Models larger than memory.** A MoE whose weights exceed RAM decodes
  at a stated tok/s on a 32 GB machine (item 7).
- **Never silently wrong.** An unaudited model refuses where llama.cpp
  often runs it approximately, and a request field frink does not
  implement is refused by name.
- **A Rust library, not only a binary.** `frink-inference` embeds in a
  Rust program with no C toolchain.

## Picking the next task

Take the highest item whose issue nobody is working on and whose files
no open branch is editing. If the change needs hardware, finish the
code and its ignored tests, and list the verification commands in the
PR. When an item lands, delete it here in the same PR; when a plan file
finishes, its lasting decisions become ADRs and the file is deleted
(git keeps it).
