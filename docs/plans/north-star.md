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
own. Checked 2026-12-26 against the code, the issues and CI at 0.80.0;
the speeds in row 4 are older measurements, not repeated then.

| Point | Decided by | State |
|---|---|---|
| 1. Loads | `frink archs`, `tests/arch_coverage.rs`, the triage in [`MODELS.md`](../MODELS.md) | Every text-generation architecture llama.cpp names runs or refuses by name. A few refuse as unaudited and need new code (#538). |
| 2. Same tokens | `frink parity` and CI's oracle job (`scripts/oracle.sh`); the render census for prompts | Every served decoder matches on its fixtures on the CPU, within the residuals of item 1, and so do the BERT-family embeddings (#974). The Metal decode agrees with the CPU within rounding on every graph fixture. Every `tokenizer.ggml.pre` splits as libllama does or is refused by name (#629). The chat-prompt differences left are listed deviations |
| 3. Backend | [`KERNELS.md`](../KERNELS.md), generated and drift-tested | Every kind has a kernel on CPU and Metal, and all but `Q1_0`, `Q2_0`, `TQ2_0` and `NVFP4` on CUDA (#405). Some CUDA kinds have never run on a GPU (#405). Vulkan serves a decode and prefill stack for its kinds, opt-in (#651) |
| 4. Not slower | `frink bench --render`, [`RESULTS.md`](../../benchmarks/RESULTS.md) | On an M5 Max, Metal is level with or ahead of llama.cpp on prefill and decode for every family measured (dense 135M to 12B, Gemma-2/3/4, gpt-oss, OLMoE, Qwen3-30B-A3B), in best-of interleaved runs on a shared host (#631). The recurrent families (Mamba-1.4B, FalconMamba-7B, Granite-4.0-H, Falcon-H1, LFM2) are ahead on decode and on prefill except LFM2, whose prefill is at 98%: its GEMMs run at llama.cpp's rate, and most of the rest is the host copying the conv history (every row, 40 MB for 512 tokens) into the layers' caches; a quiet-host run by a person is still owed (ADR 0006). CPU is close on decode and behind on some prefill. CUDA is behind on both (#133, #259). Many published rows predate the current code (#542) |
| 5. Same command | `crates/frink-cli/src/llama_flags.rs`, which pins the gap | The common flags work. A tail of `llama-cli` / `llama-server` flags and `LLAMA_ARG_*` variables is still unaccepted (item 15) |

## Priorities

One list, in order. The order is: wrong answers against llama.cpp
first, then the reference itself, then Metal (the backend at parity,
verifiable on our own hardware), then architectures, then the backends
that need a rental, then the command and serving surface, then reach and the health of the
code. Code that
needs hardware is finished with its ignored tests first; the checks are
batched, and a rental is asked for before it is booked.

### A. Correctness against llama.cpp (urgent)

A wrong token is the one failure the goal cannot tolerate, and the
oracle makes each of these cheap to verify.

1. **The listed numeric deviations**
   ([ADR 0009](../adr/0009-numerics-follow-ggml.md) holds the list and
   what already matches), largest first: the CPU decode residual (#901), and FFNs of 2 or 3 tokens and of a continuous
   batch that run row by row (#928). Then the dot products not yet in
   ggml's order: Q2_K on AVX-512, x86 hosts with AVX and no AVX2, and
   Q5_0 on ARM. On Metal, the vision tower's batches of up to 16 rows.
2. **Responses that differ from llama-server's**: tool calls left
   unconstrained under `tool_choice: "auto"` (#898).

### B. The reference

3. **Keep the oracle on llama.cpp's head.** Move `tools/llama_cpp_pin`
   when upstream adds architectures or changes served behaviour, run
   `scripts/oracle.sh`, and replace
   [`parity-audit-2026-12-29.md`](parity-audit-2026-12-29.md) with the
   new pin's audit (its title is held to the pin by
   `tests/oracle_manifest.rs`). The scheduled `--report-only` run
   against master says when.
4. **Every quant kind on every backend, and a test that says which do
   not** (#405). [`KERNELS.md`](../KERNELS.md) and `frink inspect-plan`
   report static coverage, and benchmark receipts record the fallbacks
   to the host. What is left is the kinds that have never run on a GPU
   (item 12), and `Q1_0`, `Q2_0`, `TQ2_0` and `NVFP4` on CUDA and Vulkan.

### C. Metal

The backend at parity. Everything here can be checked on our own Mac,
without a rental.

5. **Say what runs where.** Done: `-ngl` names a model whose attention
   stays on the CPU (#980), and the Metal golden mode holds each KL line
   to what an f16 cache costs llama.cpp itself (#978).
6. **Re-measure the stale Metal rows** (#542) and publish the M5's
   tensor-API paths (#692), on a quiet host, by a person (ADR 0006).
7. **MoE larger than memory** (#406,
   [`out-of-core-moe.md`](out-of-core-moe.md)): a run that really
   exceeds memory, and its measurement.

### D. Architectures

8. **The architectures that refuse as unaudited** (#538), each as one
   file with a libllama golden and a greedy decode, or a refusal with
   its reason in [`MODELS.md`](../MODELS.md).
9. **Real checkpoints for the dedicated engines**: `deepseek4`
   has run two prompts and `deepseek41` none
   ([`deepseek4.md`](deepseek4.md)); Mistral
   5 has run Nano on the CPU and still needs Flash and device kernels
   (#885, [`nemochonk.md`](nemochonk.md)); `qwen4exp`, on the CPU and
   Metal, has run none (#1086, [`qwen4exp.md`](qwen4exp.md)), nor has
   `glm5-next` (#1100, [`glm5-next.md`](glm5-next.md)), `zaya1` (#1212), `metis16` (#1212), `rwkv6`, `rwkv6qwen2`, `rwkv7` and `arwkv7` (#1242) or `glm-dsa`, `glm-loop`, `kimi-linear`, `kimi-k3`, `kimi-k31`, `bailingmoe3`, `raon1`, `xing4_0`, `hy_v4`, `hy_v4_flash`, `minimax-m3`, `deepseek32`, `dots3note` and `mistral-large4` (#1152,
   [`mla-dsa.md`](mla-dsa.md)), on the same two; Inkling 2 has numeric and
   speed gaps on its reference checkpoint (#845).
10. **Multimodal** (#407, [`multimodal.md`](multimodal.md)): the
    projectors served today run on the CPU and Metal. Left are decoding
    through an image on CUDA, ROCm and Vulkan, a CUDA encoder, and the
    projector types still refused by name.
11. **Audio** (#855): speech input and text-to-speech, both through
    `libmtmd` as llama.cpp serves them (`llama-tts`, `/tts`,
    `/v1/audio/speech`). It comes after item 10 and reuses its mmproj
    loader, oracle dumper and media path. Audio input first, on one
    projector held to libmtmd's embeddings. Then Qwen3-TTS, whose
    audio must match `llama-tts` at the pin. Every other audio model
    stays refused by name until its own step.

### E. CUDA and other GPUs (one batched rental)

12. **CUDA to parity**: decode (#133), prefill (#259), and the kinds
    that have never run on a GPU (#405). The largest speed gap, on the
    hardware most people own.
13. **Run the queued CUDA hardware tests**: the commands in the bodies
    of #606, #613, #615 and #578, and
    `cargo test -p frink-cuda --features cuda -- --ignored` for the
    prefill stack's move to `LayerSpec` (#807). CUDA graph decode replay
    (`FRINK_CUDA_GRAPH=1`, #537) stays off until its test passes and
    the replay is measured. The unmerged branch `feat/cuda-moe-id`
    (#619) is kept until then.
14. **Vulkan beyond its current stack** (#651), and **AMD**: ROCm on
    RDNA and CDNA, the Ryzen AI NPU spike (#494, [`amd.md`](amd.md)).
    Still queued for RADV, AMDVLK, or an Intel iGPU:
    `cargo test -p frink-vulkan --features vulkan` and
    `FRINK_VULKAN=1 cargo test -p frink-core --features vulkan vulkan -- --test-threads 1`,
    then any tok/s figure and the default flip, then zero-copy weights
    (`VK_EXT_external_memory_host`) and subgroup and cooperative-matrix
    tuning.

### F. Same commands, same API

15. **The flag and `LLAMA_ARG_*` tail**: `llama_flags.rs` pins how many
    are still not accepted. #404 is closed, so the tail needs an issue of
    its own. First: automatic memory planning (`--fit` and family) and
    `--cache-reuse`, implemented or refused by name.

### G. A server that holds up under load

16. **Reuse the previous prompt by default** (#940), as llama-server
    does.
17. **Drafters still missing**
    ([`faster-serving.md`](faster-serving.md)): DSpark on the
    DeepSeek-V4 and Mistral Large 4 backbones, the MTP heads of the other
    families (chained ones included), DFlash, DSpark, EAGLE-3 and MTP drafts
    verified on CUDA (#600), and per-token recurrent snapshots so a partial
    accept does not replay.
18. **Memory**: per-layer sliding-window eviction in the paged store,
    and the prompt region on every store (#61); KV quantization on the
    CUDA store and `q4_0` on the host (#535); continuous batching on by
    default off Metal once a receipt exists. Preemption with lazy KV
    growth stays opt-in
    ([measured](serving-parity-audit.md), #761).

### H. Faster, with the same tokens

The design is [`faster-serving.md`](faster-serving.md). Metal and the CPU
first; the CUDA side waits for section E.

22. **Overlapped scheduling**: the next step is prepared while the device
    runs the current one. The batch has a device step on Metal (#1081) and
    does each token's text work beside it, and greedy rows that do not draft
    have the next step launched before the last one is read (#1083). A person
    still has to measure the batch before it becomes a default on Metal.
23. **Kernels that serve many requests at once**: attention over paged and
    latent KV, grouped expert products, sampling on the device, #928, #27.
24. **New models**: Qwen3.8-27B with images and its prediction head, then
    GLM-5.3-Flash, Qwen3.8-Flash-Next, GLM-5.3 and DeepSeek V4.1 Flash on
    Metal.
25. **Several GPUs**: tensor, expert and attention parallelism on one node,
    its logic tested on the CPU before any rental.

### I. Reach

19. **Quantized safetensors** (FP8 blockwise, GPTQ, AWQ) and
    quantizing a BF16 checkpoint while loading it (#539); then more
    architectures from a Hugging Face directory, a row at a time, each
    with the byte-identity check
    ([`MODELS.md`](../MODELS.md#hugging-face-directories)).
20. **CPU speed**: the persistent worker pool in place of a fork-join
    per operation, with its quiet-host receipt (#27), then the prefill
    rows that are behind.

### J. The health of the code

21. **The review of 2026-12-26**
    ([`repo-review.md`](repo-review.md)): the per-token sampler sort,
    the release profile, fuzzing, `unsafe` comments, file sizes, the
    library facade and the doc drift tests. It ranks below everything
    above, except that a file is split before its next feature
    ([ADR 0008](../adr/0008-small-files-few-crates.md)).

**Not now:** image generation (Qwen-Image, FLUX, Stable Diffusion):
llama.cpp has none, so there is no oracle, and taking it on needs a
second one ([ADR 0012](../adr/0012-generation-outside-llama-cpp.md)).
Pipeline and multi-node parallelism,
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
  same host (items 16 to 18).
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
