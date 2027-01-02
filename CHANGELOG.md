# Changelog

All notable changes to this project are documented here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

Every crate in the workspace shares one version and is published
together, so a version number describes the whole engine, not a
single crate. `frink` is pre-1.0: minor versions may change
behaviour, and a refusal that becomes a supported path counts as a
feature rather than a break.

Entries name what changed and, where it matters, what was wrong
before. A fix that closed a silent-wrong-answer class says so — those
are the ones worth reading twice.

Older releases: [0.50 to 0.69](docs/changelog/0.50-0.69.md),
[0.20 to 0.49](docs/changelog/0.20-0.49.md),
[0.1 to 0.19](docs/changelog/0.1-0.19.md).

## [Unreleased]

### Added

- The text halves of PaddleOCR-VL (`paddleocr`), DeepSeek-OCR (`deepseek2-ocr`) and CogVLM
  (`cogvlm`) run on the CPU and on Metal. Held to libllama on synthetic files; no real checkpoint
  has been run. Their projectors are not in Frink: `--mmproj` is refused by name (#1254).
- `frink diffusion`, llama.cpp's `llama-diffusion-cli`, runs Dream (`dream`) and LLaDA (`llada`), text
  models that fill in an answer of masks, on the CPU. Both schedules and all five algorithms give
  `diffusion.cpp`'s tokens for the same seed on small synthetic files. `--diffusion-alg-temp` and
  `--diffusion-cfg-scale` are refused, since llama-diffusion-cli never uses them. `frink run` and
  `frink-server` refuse these files and name the command (#1261).

### Changed

- On Metal the prompt of an F32, F16 or BF16 model on the generic decoder runs on the same stack as
  a quantized one's, where its layers went to the device a matrix at a time, and its requests in a
  server batch decode together on the device. Last digits move, so a token can change where two are
  nearly tied. The speed was not measured (#1260).

### Fixed

- On Metal the last layer's feed-forward of a prompt runs on the output row alone, as in llama.cpp,
  and as on the CPU since #838. It ran on the whole prompt, which put the first logits a few
  thousandths from llama.cpp's own Metal. This concerns every model on the generic decoder: last
  digits move, so a token can change where two are nearly tied. The speed was not measured (#1260).
- On Metal a prompt's chunk of one row runs on the same stack as a longer one. It ran on the host's
  norms and sums, so the last digits depended on where the prompt was cut, and a prompt with a
  cached prefix could differ from the same one without, where llama.cpp's own Metal does not (#1260).

## [0.99.1] - 2027-01-02

### Fixed

- On Metal a model whose Q and K have both a bias and a norm could answer the same prompt
  differently from run to run, and with wrong tokens: the norm did not wait for the bias it reads.
  GLM-4.5 is built that way, and any other model that norms Q and K may be where its file has the
  biases. In every version since 0.3.0; the CPU was right (#1262).
- On Metal, the prompt of a quantized model with biases in its gated FFN (`ffn_gate.bias`,
  `ffn_up.bias`, `ffn_down.bias`) was computed without them: a wrong answer, and no message.
  Those layers now run one at a time, with their biases. In every version since 0.22.0; the CPU
  was right (#1257).
- On Metal a prompt batch of fewer than 20 tokens attends in the steps of ggml-metal's vector kernel,
  for heads 32, 64, 96, 128, 256 or 512 wide, with its table of sizes for a cache of 1024 cells
  or more. It took the tiled kernel from 8 tokens on, and below that one that adds up in another
  order. A token by itself and a batch in which each query has keys of its own are as before (#1239).
- On Metal the residual streams of DeepSeek-V4, GLM-5.3-Flash, Xing 4.0, Hy4 and Hy4 Flash, and
  the kernels of Gemma 3n and Qwen4 around theirs, round and sum as ggml-metal's do, where some took
  a product and a sum in one rounding. On the small files they are tested with, Hy4, DeepSeek-V4,
  Hy4 Flash, GLM-5.3-Flash and Gemma 3n answer closer to llama.cpp on average, Xing 4.0 and Qwen4
  slightly farther, and all within the limits of their goldens (#1245).

## [0.99.0] - 2027-01-01

### Added

- RWKV-7 (`rwkv7`, `arwkv7`) runs whole on Metal, where the host waits once for a prompt batch or a
  token. Held to libllama's own Metal on synthetic files; no real checkpoint has been run. `-ngl`
  above 0 is refused for a head size other than 64, the one that ggml-metal has (#1242).
- RWKV-6 (`rwkv6`, `rwkv6qwen2`) runs on the CPU and whole on Metal, on RWKV-7's engine with the
  time mix of its own, files from before the converter fused the mixes included. Held to libllama
  on synthetic files; no real checkpoint has been run. The gated linear attention of `rwkv6qwen2` runs on Metal too,
  where llama.cpp takes that step to the CPU, and a head size other than 64 is refused there (#1242).

## [0.98.0] - 2027-01-01

### Added

- Gemma 3n (`gemma3n`) runs, text only, on the CPU and whole on Metal: Gemma 4's layers
  between four residual streams. Held to libllama on synthetic files; no real checkpoint has
  been run. Images and audio are refused by name, and so is a draft on Metal (#1212).
- MiniMax-M3 (`minimax-m3`) runs, text only, on the CPU and whole on Metal: each K/V head reads
  the blocks of the history that it chooses. Held to libllama on synthetic files; no real checkpoint has been
  run. Without flash attention it reads everything, as in llama.cpp, and says so. Images and a
  file that keeps fewer blocks than it has local ones are refused by name (#1212).
- ZAYA1 (`zaya1`) runs, text only, on the CPU and whole on Metal, on an engine of its own: queries
  and keys through two causal convolutions, a value head that reads the token before, and a router
  that may skip the experts. Held to libllama on synthetic files; no real checkpoint has been run.
  Its experts stream under `FRINK_EXPERT_CACHE_BYTES` on the CPU only (#1212).
- Metis 1.6 (`metis16`) runs, text only, on the CPU and whole on Metal, on an engine of its own: Mamba-2 and
  attention layers that run for several passes over the same weights, between several residual
  streams, with a memory of the token's way through the layers that the router of the experts
  reads too. Held to libllama on synthetic files; no real checkpoint has been run. Its experts
  stream under `FRINK_EXPERT_CACHE_BYTES` on the CPU only (#1212).
- RWKV-7 (`rwkv7`, `arwkv7`) runs on the CPU, on an engine of its own, with RWKV's tokenizer: no
  attention, and a state that does not grow with the history. Held to libllama on synthetic files;
  no real checkpoint has been run. Nothing shares, saves or takes back its state, and any `-ngl`
  above 0 is refused. RWKV-6 is still refused by name (#1242).
- Quark (`quark`) runs, text only, on the CPU and whole on Metal, where the host waits once for a
  prompt batch or a token; several sequences in one batch run on the host. Held to libllama on
  synthetic files; no real checkpoint has been run. It gets no prefix-cache reuse,
  no shared pages and no slots, as every model with a recurrent state (#1212).

### Removed

- `frink_core::block_sparse` and `frink_models::minimax_engine`, which nothing used (#1212).

### Fixed

- On Metal the state-space scan, a Mamba block's convolution, skip and group norm, and a product
  with an f32 or f16 matrix narrower than 32 round and sum as ggml-metal's kernels do. Metis 1.6
  answers closer to llama.cpp for it; small files of Mamba, Falcon-H1 and Granite 4 hybrid are
  as close as they were (#1212).
- `frink parity --tokens` with an id outside the model's vocabulary names the id and the
  vocabulary's size, as `frink` does. It panicked (#1231).
- **With `FRINK_PAGED_KV_BLOCKS`, a second request that shared a prefix with an earlier one took
  its K and V rows and not its recurrent state** on Falcon-H1, Granite 4 hybrid, Qwen3.5 and the
  other models that have one. On a small Granite hybrid file it stopped the request with a
  panic; where it does not, the answer goes on from an empty state. These models now compute
  the whole prompt (#1212).
- Saving or restoring a slot of a model with a recurrent state is refused by name. The file
  never held that state, and a Falcon-H1 slot was written and restored without it (#1212).
- A `gemma4` file without `attention.layer_norm_rms_epsilon`, or whose layers without K and V
  of their own would read a layer of the other kind, is refused by name. llama.cpp loads
  neither; Frink took 1e-6 for the first and failed on the second while decoding, or answered
  from the wrong layer (#1212).
- **A Gemma 4 file with F32, F16 or BF16 matrices runs its prompt on Metal in batches of up
  to 512 tokens, as llama.cpp does, and is no longer drafted for there** (#1192). Frink ran
  such a prompt one token at a time, without the rounding of ggml-metal's batched product,
  and was up to three times further from llama.cpp's Metal than llama.cpp is from itself on
  small files; the tokens were right. **Drafting for such a file on Metal
  (`--spec-type draft-mtp` or the n-gram types) worked before and is refused now**, as it
  already was for quantized files: the prompt's K/V stays on the device, where the drafter
  does not reach it. Run without the draft, or on the CPU with `-ngl 0`. No real checkpoint
  has been compared.
- **A Gemma 4 file without `attn_v` on its full-attention layers runs whole on Metal, its prompt
  in batches, as in llama.cpp** (#1198). It ran on the host, one token at a time, and was further
  from llama.cpp's Metal than llama.cpp is from itself; the tokens were right. **Drafting for
  such a file on Metal (`--spec-type draft-mtp` or the n-gram types) worked before and is refused
  now**, by name, as for every other Gemma 4 there: run it with `-ngl 0`, or without the draft.
  No real checkpoint has been compared.
- In every Gemma 4 on Metal, the layers that reuse another layer's K/V run on the last token
  of a prompt only, as in llama.cpp (#1192). The last bits of a prompt's logits move.
- **On Macs with tensor units (M5) the logits of prompts of more than 16 tokens change on
  Metal, and an answer's tokens may change with them** (#1199). Frink rounded the activations
  between two products to half, where ggml-metal's tensor kernels cut them to 11 bits. The
  vision tower rounded them too: with the fix 45 of 54 small test images are nearer
  llama.cpp's Metal, 7 are farther (#1200) and 2, in BF16, are unchanged. On
  Llama-3.2-1B-Instruct Q4_K_M the distance to llama.cpp's Metal gets smaller at some prompt
  lengths and larger at others, so this is not what separates the two there. Other GPUs are
  as they were. A step that halved the size of the activations is gone on an M5; what that
  does to its speed has not been measured.
- **Images on Metal: a vision tower's small products are no longer rounded** (#1200). Up to
  16 rows, as in the projector of a small image or a resampler with few queries, and over
  matrices narrower than 32, ggml-metal multiplies in f32. Frink rounded both sides to half
  there. What a model is given for such an image changes, and its answer may change with it.
  Of 54 small test images 37 are nearer llama.cpp's Metal on an M5 and 3 farther, by 3% at
  most; without tensor units 33 are nearer and none farther. No real checkpoint has been
  compared.
- **On Metal the experts of some mixture-of-experts models, and so their tokens, may change where
  two router scores are equal** (#1193). Frink always took the lower expert; ggml-metal does so
  only where it fuses the router, and elsewhere its sort picks another. Frink now follows it.
  This can change SmallThinker, Cohere 2 MoE, ERNIE 4.5 MoE, gpt-oss, Llama 4, GroveMoE,
  K2-Horizon, NemoChonk, BienenElfe 1, Kolibri 1, DeepSeek-V2 and other files with expert
  groups; files of DeepSeek-V3.2 and GLM-Loop without a selection bias; and softmax routers
  with one: Ling 3, GLM-DSA, Hy3, Kimi K3, Kimi Linear, MiniCPM5 MoE, Muse Spark and Raon 1.
  No real file was checked for such equal scores.
- **On Metal the blocks that Qwen4, GLM-5.3-Flash, Hy4 Flash and DeepSeek-V4.1 read, and so their
  tokens, may change where two blocks score the same** (#1220). Up to 128 blocks ggml-metal sorts
  them, and its sort does not keep the earlier of two equal ones, as Frink did; Frink now follows
  it. More than 128 are ranked as before. No run has shown such a tie in a model.
- gpt-oss on Metal ranks its router's logits, as llama.cpp does, and not their softmax, where
  two logits that differ can round to one number (#1193).
- **Llama 4 and GroveMoE may pick other experts, on the CPU as on Metal**, where two router
  scores round to one number (#1193). llama.cpp ranks Llama 4's logits and a sigmoid for
  GroveMoE; Frink ranked the sigmoid and the softmax.
- **A sigmoid router's weights change, on the CPU as on Metal, where the chosen scores add up to
  less than 6.1e-5** (#1193). llama.cpp divides by no less than that, and Frink divided by the
  sum itself, so the experts counted for too much. This was so for routers without a selection
  bias, such as SmallThinker's, and for Kimi K3 read from safetensors.

### Changed

- For users of the `frink-models` crate: `Engine::prefill` has no default body any more, so an
  engine says how it is fed a prompt, and `Decoder`'s runs the prompt as one batch, where it
  ran a token at a time. `prefill_by_token` is the old default. `frink` and the server already
  called the batch themselves (#1222).

## [0.97.0] - 2027-01-01

### Added

- Xing 4.0 (`xing4_0`) runs, on the CPU and whole on Metal: DeepSeek-V3's layers over four
  residual streams. Held to libllama on synthetic files; no real checkpoint has been run.
  Drafting with the MTP block of its own file is not there yet (#1159).
- Hy4 (`hy_v4`) runs, on the CPU and whole on Metal: latent attention with an indexer and
  attention sinks, on residual streams that never mix. Held to libllama on synthetic files;
  no real checkpoint has been run (#1159).
- Hy4 Flash (`hy_v4_flash`) runs, on the CPU and whole on Metal: Hy4 with layers that read a
  sliding window beside layers that choose blocks of positions. Held to libllama on synthetic
  files; no real checkpoint has been run. Images are refused by name (#1159).
- Hy4 Flash files with the Engram n-gram memory run, on the CPU and whole on Metal. The table
  stays on disk and is read row by row, as DeepSeek-V4.1's is (#1159).

### Fixed

- A model whose numbers leave their range (a NaN or +infinity among its scores, or none
  finite) ends the request with an error that names the position, the token and the backend
  (#1205). `frink run` printed text drawn from such scores and exited with 0, and the
  server answered 200. In a batch only that request ends, and what was already sent stays
  sent. The same error names a draft model whose own scores are unusable. llama.cpp goes on.
- A NaN that reaches the router of a mixture of experts no longer panics on the CPU,
  which under continuous batching ended every request. On Metal it no longer picks one
  expert several times for a token (#1205).
- `/v1/embeddings`, `/v1/rerank` and `/v1/score` answer 500 where a vector or a score is
  not finite (#1205). They answered 200 with `null` in its place.
- On Metal an F32, F16 or BF16 matrix in a layer that no fused stack takes multiplies on
  the GPU in batches of 9 tokens or more, on half tiles (bfloat for BF16), as ggml-metal
  does (#1181). Frink multiplied it on the host in f32. This moves the logits of a prompt
  in 112 architectures whose files hold such matrices, and it was a silent wrong answer:
  small Bloom, Clover MoE, GroveMoE, Nemotron, Spark 2.5 and T5 files gave other tokens
  than llama.cpp's Metal. Quantized matrices ran on the GPU already. With Metal on, a
  BF16 matrix no longer has its activations rounded to bf16 in short batches, which only
  ggml's CPU does. Runs without Metal are unchanged.
- MiniMax-Text-01 (`minimax-01`) gives llama.cpp's tokens on Metal (#1184). Its lightning
  layers multiplied a prompt one token at a time, in f32, where ggml-metal multiplies the
  batch on half tiles: a silent wrong answer on small files. The products inside the
  attention follow the same rule, which the real model's 128 wide heads reach at 17
  tokens. The CPU multiplies the batch too, with the answers it had. No real checkpoint
  has been run.
- On a Mac whose CPU has no i8mm (an M1), with Metal on, a short batch of an F32, F16 or
  BF16 matrix multiplied on the host gives each token the answer it has alone, as
  ggml-metal's kernels do (#1184). From 4 tokens on it was summed in another order, that
  of ggml's CPU. Only the last bits move, in every architecture with such matrices.
- Inkling 2 (`inkling2`, `inkling2_loop`) runs a prompt on Metal in batches of up to 512
  tokens, with the kernels ggml-metal uses for a batch, the attention's included (#1191).
  It ran the prompt one token at a time, in f32 throughout, and could give other tokens
  than llama.cpp's Metal: a silent wrong answer. A batch from 17 tokens on needs more
  memory while it runs, in step with the keys in use. A file that routes a number of
  experts per token other than 2, 4, 6, 8 or 10 runs on the CPU, and says so. No real
  checkpoint has been run in batches.
- On Metal with tensor units (M5) the matrices a head has to itself (`attn_k_b`, `attn_v_b`,
  DeepSeek-V4's `attn_output_a`) multiply in batches of 9 tokens or more as ggml-metal's
  plain product does: activations in f32, relaxed precision. Frink rounded the activations
  to half, as for routed experts. This moves the logits of a prompt in the models with
  latent attention, by up to 1.4e-1 on a small file (#1159). Other GPUs change only for
  MXFP4 and NVFP4 matrices, whose tiles are half there.
- `frink parity` names the assert or the load error of a reference that fails, where it
  printed the last line of a backtrace (#1181).
- `frink parity` says which side answered NaN or infinity, and at which position, where it
  panicked. For Nemochonk and DeepSeek-V4.1, which have no Metal path, it no longer says
  that Frink ran on Metal (#1184).

## [0.96.0] - 2026-12-31

### Added

- Kimi Linear (`kimi-linear`) runs, on the CPU and whole on Metal: Kimi's delta attention
  on most layers and latent attention on the others. Held to libllama on synthetic
  files, all of whose layers ran on the GPU in libllama's Metal build; no real
  checkpoint has been run (#1159).
- Kimi K3 (`kimi-k3`) runs from a GGUF, on the CPU and whole on Metal: Kimi Linear's
  layers with attention over the residual, routed experts in a latent of their own and
  SiTU activations, and the MXFP4 and BF16 its converter writes. Held to libllama on
  synthetic files; no real checkpoint has been run. A Hugging Face directory still goes
  to `frink run-kimi`'s older loader (#1159).
- Kimi K3.1 (`kimi-k31`) runs from a GGUF, on the CPU and whole on Metal: Kimi K3 with an
  indexer on its latent attention. Held to libllama on synthetic files; no real checkpoint
  has been run (#1159).
- Ling 3.0 (`bailingmoe3`, text) runs, on the CPU and whole on Metal. Held to libllama on
  synthetic files; no real checkpoint has been run. The vision variant and drafting with
  the MTP blocks are refused by name (#1159).
- Raon-1 mini (`raon1`) runs, on the CPU and whole on Metal: Kimi K3's layers over several
  residual streams. Held to libllama on synthetic files; no real checkpoint has been run
  (#1159).
- Latent attention whose `attn_k_b` and `attn_v_b` are BF16 runs whole on Metal. Such a
  file ran on the CPU with single products on the device (#1159).

### Changed

- Studio's search is a window over the page (⌘K, or Search in the sidebar). It finds chats
  by name and by their messages, the server's models, settings and pages, and works from
  the keyboard. It replaces the box in the sidebar.
- Studio asks in a window before it deletes: a chat, several or all, a message with what
  follows it, a model's file, an agent session, a tool server. These took a second press
  on the same button. Resetting all settings and leaving a changed edit ask too, which they
  did not.
- **Metal attention is on by default wherever Metal is.** `FRINK_METAL_ATTN` unset used to
  mean off, and `run`, the server, `bench` and `verify` each turned it on. What did not,
  `frink parity`, `frink perplexity` and a program that uses the library, now attends on the
  GPU too, as `run -ngl 99` does. The KV cache is then on the device: a program that drives
  the decoder itself rolls back with `Decoder::truncate_kv` and copies a sequence with
  `Decoder::fork_kv` (`KvCache::truncate` and a clone refuse, below), and layers with a
  sliding window keep every row (`FRINK_KV_WINDOW` is off). `FRINK_METAL_ATTN=0` turns it
  off as before (#1163).
- `KvCache`'s fields `k` and `v` are no longer public: with the rows on the device they held
  zeros and nothing said so. `k_rows` and `v_rows` read them and refuse then; `types`,
  `rotations`, `stored_elems` and `capacity_elems` answer the rest (#1163).
- `frink parity` on Metal says where its attention was computed. Its verdicts were in part
  about the CPU's attention: all of Gemma 4, and the decode steps of layers with a sliding
  window (#1163).

### Removed

- `frink_models::kimi_gguf_loader`, an unfinished loader of Kimi K3's GGUF tensors that
  no command or route used. Breaking for code that imported it (#1159).

### Fixed

- On Metal a batch of 4 tokens or more over BF16 matrices, and one of 32 or more over
  BF16, MXFP4 or NVFP4 experts, multiplies on bfloat tiles as ggml-metal does (#1160).
  Frink used half ones. On two small Kimi Linear files its logits are up to 3.2e-2 from
  llama.cpp's Metal; the same kernels on half tiles give up to 0.29. BF16 experts of the
  models that run whole on Metal now run there too.
- **The logits of mixture-of-experts models on Metal change for prompts of more than 8
  tokens, and an answer's tokens may change with them.** The router is multiplied as
  ggml-metal does it: on half tiles in such a batch, on bfloat ones where it is BF16.
  Frink kept it in f32, so two experts close to level could fall the other way than in
  llama.cpp. Layers whose experts the host chooses are as they were. F32 and BF16
  matrices whose width is over 32 and not a multiple of it now take the same kernel as
  the others; they went row by row. On a small Kimi K3 file in MXFP4 the worst KL of 32
  steps after a batch of 12 tokens goes from 3.4e-3 to 2.0e-5 on three prompts of four;
  the fourth is a near tie in llama.cpp itself (#1177).
- Images through a BF16 projector on Metal use bfloat tiles too, and on chips with tensor
  units a patch embedding's F32 kernel is rounded as llama.cpp's is (#1160). On a small
  Qwen2-VL projector the worst value was 0.17 from llama.cpp's Metal on such a chip, now
  2.4e-2.
- On a Mac GPU without bfloat, where ggml-metal takes no BF16 weights, BF16 matrices and
  experts multiply in f32 on Metal, and a projector with BF16 weights is encoded on the
  CPU, with a line that says so (#1160). `FRINK_METAL_BF16=0` treats any GPU that way.
- A program that drives `Decoder` itself with Metal attention could get a wrong answer with
  no error: from `KvCache::truncate` or a cloned cache after a prefill, and from a batch
  after decode steps (a second turn). The batch now goes on from the device's rows, and
  `Decoder::truncate_kv` cuts among decode steps too. `KvCache::truncate`, a clone's next
  forward, and `k_rows` / `v_rows` panic with the call to use instead when a row is only on
  the device. No answer of `frink run` or the server was affected (#1163).
- The server's MTP drafting (`--spec-type draft-mtp`) on Metal drafted as if the prompt
  were zeros: every answer's drafter, or in a batch each one after a request's first, was
  a copy whose rows had stayed on the device. The answers were right, since the model
  checks each drafted token, but the drafts were not the head's. 0.94.0 and 0.95.0 do
  this. `HeadDrafter` and `TappedDrafter` have `fork` in place of `Clone` (#1172).
- A Kimi K3 directory (`frink run-kimi`, and on the server) also stops at the
  `eos_token_id` of `config.json`, the end of a turn, as llama.cpp's converter has it.
  `run-kimi` stopped at `[EOS]` only and wrote on past its answer (#1159).
- The server refuses a Hugging Face directory it cannot read by the name of its
  architecture, as the command line does. It handed every such directory to the Kimi K3
  loader, whose error was about a missing Kimi file (#1159).

## [0.95.0] - 2026-12-31

### Added

- GLM-5.4 (`glm-loop`) runs, on the CPU and whole on Metal, with its range of layers
  run twice. Held to libllama on synthetic files; no real checkpoint has been run
  (#1152).
- Mistral Large 4 (`mistral-large4`) runs, on the CPU and whole on Metal. Held to
  libllama on synthetic files; no real checkpoint has been run (#1152).
- A router that is a softmax now runs on Metal in the models that run whole there
  (GLM-5.2's family, GLM-5.3-Flash, DeepSeek-V4), which refused it or ran it on the
  CPU (#1152).
- dots3-note (`dots3note`) runs as a text model, on the CPU and whole on Metal. Its
  images and audio, which llama.cpp runs, are still refused. Held to
  libllama on synthetic files; no real checkpoint has been run (#1152).

### Fixed

- Attention on Metal rounds the query to half where ggml-metal does, before the score's
  scale and after a scale the graph puts on the query, and computes RoPE's angle in
  ggml-metal's order (#1157). Head widths ggml-metal has no kernel for keep the query in
  f32, as ggml's CPU does. The kernels used to read it in f32 always, which on small
  DeepSeek-V4 files gave logits up to 1.6 from llama.cpp's on Metal. On four real files
  the distance from llama.cpp's Metal is what it was.
- The lightning indexer on Metal rounds its query to half where the index keys are 128
  wide, as ggml-metal's does (#1157). On a small DeepSeek-V4 file with such keys it kept
  another block on 4 of 24 prompts, and the logits were 5.9e-2 to 1.6 from llama.cpp's.
  It changes DeepSeek V3.2 and V4, dots3-note, GLM-5.2, GLM-5.3-Flash, Mistral Large 4
  and Qwen4-Exp on Metal, for files with such keys.
- GLM-5.2, DeepSeek V3.2, dots3-note and Mistral Large 4 on Metal rotate the index queries
  and keys by the matrix product llama.cpp uses there, whose rounding above 16 index heads
  chose other positions, and mix YaRN into the angle as ggml-metal does (#1164). On 29
  small files at real widths, 13 were more than 1e-2 from llama.cpp's Metal. 6 are now, all
  of them files on which one last bit of the weights changes llama.cpp's own tokens.

## [0.94.0] - 2026-12-31

### Added

- Coding-agent sessions (`--agent-dir`) run Claude Code (2.1.358) as well as pi. It asks
  this server before every tool, and the same calls wait for the page's answer. Neither
  your own nor the project's Claude Code settings, hooks, MCP servers, plug-ins or
  memory files are loaded, and commands get the listed variables only. It needs a
  context of more than 24,000 tokens (#1113).
- A coding-agent session with `codex` is refused with the reason: Codex types into an open
  terminal without asking first. `frink start codex` runs it in a terminal (#1113).
- EmbeddingGemma (`gemma-embedding`) and EmbeddingGemma 2 (`gemma-embedding2`, text)
  are served on `/v1/embeddings`, on the CPU and Metal, with the pooling the file names
  and its dense layers. On Metal the second one's attention stays on the CPU. Held to
  libllama on synthetic files; no real checkpoint has been run (#1144).
- T5 and Flan-T5 (`t5`) run with `frink -m`: the prompt goes through the encoder and the
  answer starts from the file's start token, as in llama-completion. The server refuses
  them by name, because llama-server never runs the encoder over text. Held to libllama
  on synthetic files; no published file has run (#1144).
- `t5encoder` files on `/v1/embeddings`. As in llama.cpp, a token does not see the ones
  after it unless the file says so, which the converter does not write (#1144).
- `modern-bert` (ModernBERT, mmBERT) and `nomic-bert-moe`
  (nomic-embed-text-v2-moe) on `/v1/embeddings`, and `modern-bert` files with a head on
  `/v1/rerank`. The vocabularies of mmBERT and of Granite's 311m embedding model load
  with them (#1144).
- The BERT family takes any tokenizer frink has and not only WordPiece, so `bert` and
  `jina-bert-v3` files over XLM-RoBERTa's vocabulary load. A rerank pair is then
  built from the file's flags as llama-server does it (#1144).
- DeepSeek-V3.2 (`deepseek32`) runs, on the CPU and whole on Metal, with its sparse
  attention and YaRN. Held to libllama on synthetic files; no real checkpoint has been
  run (#1152).
- GLM-5.2 (`glm-dsa`) runs whole on Metal with `-ngl all`: a prompt batch or a token in
  one command buffer. Held to libllama on synthetic files, whose narrow attention
  libllama's Metal build runs on the CPU; no real checkpoint has been run. What cannot
  run whole keeps its earlier split, larger matrix products on the device, and says why
  on stderr (#1152).

### Changed

- GLM-5.2's cache is now f16 and holds one compressed row a position, as in llama.cpp. It
  was f32 with every head's K and V written out (#1152).
- `-ctk` and `-ctv` had no effect on GLM-5.2. `f16` and `f32` now work, for both alike;
  `q8_0`, and K and V of two types, are refused. `-fa off` works on the CPU over an f32
  cache (#1152).
- GLM-5.2 says that `FRINK_EXPERT_CACHE_BYTES` has no effect on it, which was so before
  (#1152).
- Studio lists **Coding agents** right under New chat (#1145).

### Fixed

- **Another answer than llama.cpp's** from `frink run --ignore-eos`, for every model: once
  the model wanted to stop, its end token was hidden and still fed back. It is now banned
  and the next best token taken, as in llama.cpp and in frink's server. The flag is
  refused beside a grammar or a JSON schema, as there (#1144).
- A question's card on Studio's Coding agents page keeps its buttons in reach in a low
  window. Yes locks again when folded lines are opened or the width changes, until the
  new end has been in view (#1145).
- **Wrong answers from some Gemma 4 files.** A file with a number of K/V heads for each
  layer, as the converter writes it for a checkpoint with `num_global_key_value_heads`,
  was read as having as many K/V heads as query heads (#1144).
- **A prompt without its BOS on some Gemma 4 files.** With Gemma 4's vocabulary a prompt
  now starts with the BOS also when `add_bos_token` is false or absent, as in llama.cpp.
  The answers of such a file change (#1144).
- **Wrong vectors** on a quantized `neo-bert` file: its fused Q, K and V were widened
  to f32, so their activations were not quantized as llama.cpp's are, and none of the
  three ran on the GPU (#1144).
- The mask token of the vocabularies that llama.cpp gives an `lstrip` takes the
  spaces before it, in every model that has one (#1144).
- A reranker file with a chat template of its own for the query and the document
  (`tokenizer.chat_template.rerank`) is refused by name. The template was ignored, so the
  scores were others than llama-server's (#1149).
- An encoder file whose rotation is scaled (`rope.scaling`) is refused by name. The
  scaling was not applied (#1144).
- A piece that a GPT-2 vocabulary has no token for is spelled by its ASCII letters and
  the rest is dropped, as in llama.cpp. It was token 0 (#1144).

## [0.93.0] - 2026-12-30

### Added

- `--agent-dir DIR` on the server: it can run pi in a project's folder for a web page,
  and each command, change to a file and read outside the folder waits for the page's
  answer. Off by default, on loopback only, and behind a secret that is new at each
  start (#1113).
- Studio has a page for these sessions, **Coding agents**: start one in a folder the
  server names, follow it, answer its questions with the whole command or change in
  view, stop it, and go on with an earlier one. `GET /admin/agents/sessions` says how
  long a question waits (#1113).
- HY V3 (`hy_v3`) runs, on the CPU and Metal. Frink had it down as an image
  model; it is a text one. Held to libllama on synthetic files; no real
  checkpoint has been run (#1121).
- MiniCPM3 (`minicpm3`) runs on the MLA engine, with LongRoPE's factors picked
  by the context. On Metal its attention stays on the CPU. Held to libllama on
  synthetic files; no real checkpoint has been run (#1121).
- `-sp` / `--special` on `frink-server` and `frink run`, llama.cpp's flag: writes the
  control tokens, and the token that ends the answer (#1135).
- GroveMoE (`grovemoe`) runs, on the CPU and Metal, with its second bank of
  experts. Frink refused it because llama.cpp's graph was not the original
  model's; llama.cpp has since fixed both places. Held to libllama on synthetic
  files; no real checkpoint has been run (#1121).
- `llama-embed`, Llama's layers as an embedding model, is served on
  `/v1/embeddings` and `/v1/score`, on the CPU and Metal: masked as the file's
  `attention.causal` says, pooled as its `pooling_type` says. Held to libllama's
  vectors on synthetic files; no real checkpoint has been run (#1121).
- Qwen3-VL's mixture-of-experts text model (`qwen3vlmoe`) runs, on the CPU and
  Metal, through text and, with the same `qwen3vl_merger` mmproj as the dense
  one, through images, from the CLI and the server. Held to libllama and
  libmtmd on synthetic files; no real checkpoint has been run (#1121).
- Gemma 4 drafts with its assistant (`gemma4-assistant`): `frink run -m gemma4.gguf
  -md assistant.gguf --spec-type draft-mtp`, on the CPU, and with the n-gram types.
  The drafts are libllama's on synthetic files; no real checkpoint has been run. It
  saves no time yet, because the engine verifies a block one token at a time. On
  Metal and on the server a Gemma 4 is not drafted for, by name (#1121).

### Fixed

- A Gemma 4 file without `rope.freq_base` or `attention.head_count_kv` reads
  llama.cpp's defaults, 10000 and the number of heads. Frink took 1000000 and 1.
- A `gemma4-assistant` file given as `-m` is refused by name. Frink took it for a
  whole Gemma 4.
- The MLA engine (`deepseek2`, `mistral4`, `plm`) refuses by name a file without
  `attn_q_a_norm` or `attn_kv_a_norm`, which libllama refuses too and which ran
  with norms of one, and a `rope.scaling.factor` with no `rope.scaling.type`,
  which llama.cpp scales by and frink ignored. A file with no
  `attention.value_length` takes `embedding_length / head_count` for it, as
  llama.cpp does, where the width of the unrotated key part was used (#1121).
- `-c` was ignored for models on an engine of their own (DeepSeek-V4, Qwen4,
  GLM-5.3-Flash, Mistral 5, Gemma 4 and others): a sequence had no limit. It holds for
  every model now, and without it the limit is the context the model was trained on, as
  in llama.cpp. `/props` reports it, so `frink start` tells the agent (#1129).
- `frink-server` picked LongRoPE's factors for the context a model was trained on,
  whatever `-c` said, so Phi-3, Phi-4 and others could answer with other tokens than
  llama-server's. It picks by `-c` now, as `frink run` did (#1131).
- `/v1/completions`, `/completion`, `/infill` and `frink run` wrote control tokens such as
  `<think>` or `<|im_start|>` into the text, where llama.cpp leaves them out without
  `--special`. They leave them out now; `skip_special_tokens: false` writes them for one
  request. Chat answers are unchanged (#1135).

## [0.92.0] - 2026-12-30

### Added

- `frink start claude`, and the same for `pi`, `opencode` and `codex`: opens a coding
  agent on a local model. It joins the running server or starts one that stops with
  the last agent, tells the agent for this session only, and passes no cloud key on.
  Studio's Connect screen shows the commands (#1111).
- **`GET /admin/experts`**: which experts of a mixture-of-experts model are used,
  how often, and which of them are in memory when they are streamed from disk.
  `?stream=true` goes on with what changes. Every engine with routed experts
  answers, on the CPU and Metal ([docs/API.md](docs/API.md#experts), #1109).
- **Studio shows a model's experts at work**, in a panel beside the chat and on a
  page of its own: which ones each layer uses while it answers, how often, and
  what is on disk, in memory, on the CPU and on the GPU
  ([guide](docs/guide/studio.md#experts-at-work), #1109).
- GLM-5.3-Flash (`glm5-next`) runs whole on Metal with `-ngl all`, prefill and
  decode, held to libllama's CPU and Metal answers on synthetic files. No real
  checkpoint has been run ([docs/plans/glm5-next.md](docs/plans/glm5-next.md),
  #1100).
- DeepSeek-V4 (`deepseek4`) runs on Metal with `-ngl all`, its experts in memory
  or streamed from disk with the GPU and the CPU sharing one cache, held to
  libllama's own Metal build on synthetic files. A real 155 GB file has run on
  the CPU and on Metal
  ([docs/plans/deepseek4.md](docs/plans/deepseek4.md), #1110).
- `frink inspect --all` lists every tensor of a file (#1110).
- A mixture-of-experts model streamed from disk remembers which experts were
  used most, and the next start reads those first, in the background and behind
  every read a token waits for. The file holds counts, never text;
  `FRINK_EXPERT_PROFILE=0` turns it off and `reset` deletes it (#406).
- The memory that holds streamed experts is locked, as far as the machine can
  spare it, so it is not swapped out. `-lm mmap` turns that off (#406).
- Before a streamed model runs, the load says how much of it is in memory, how
  much is read from disk and how many experts fit (#406).
- The automatic expert cache of DeepSeek-V4 leaves room for the sequence's history
  and for what the GPU can hold, and the start says what runs where (#1110).

### Changed

- Studio: the experts' grid icon is at the top right of the chat; **Create an image**
  is in the `+` menu alone; the message box shows a model by name and size. The model
  window stays open while a model loads and says for how long, and an answer that is
  slow to start says how many tokens are being read (#1124).
- `frink run`'s `--repeat-penalty` is 1.0 (off) by default, as in llama.cpp. It
  was 1.1, which gave other tokens than llama.cpp for the same command. Pass
  `--repeat-penalty 1.1` for the old behaviour.
- The automatic expert cache of every streamed model leaves an eighth of the
  machine's memory to other programs, where that is more than 4 GiB, as the lock
  does, so it is smaller on machines with more than 32 GiB. A size set with
  `FRINK_EXPERT_CACHE_BYTES` stays as given (#1110).

### Fixed

- DeepSeek-V4's tool calls came out as text. A token a file marks as user-defined or
  control lost the characters GPT-2's byte map lacks when it was generated: the
  `｜` around `DSML`, and the runs of spaces GPT-NeoX and MPT indent with. It is now
  its own text, as in llama.cpp (#1125).
- On Metal, an expert cache larger than the device's largest buffer was put in
  host memory, from which the GPU copied every expert. It is now cut to what the
  device holds, and the load says so (#406).

## [0.91.0] - 2026-12-30

### Added

- Images for Qwen4 with its mmproj (`--mmproj`, `--image`, and the server's
  image parts), on the CPU and Metal, held to libmtmd on synthetic files (#1086).
- `--mtp` drafts for Qwen4 with its MTP block, on the CPU and Metal, in
  `frink run` and the server. `-md` takes the block in a file of its own, and the
  n-gram types of `--spec-type` work too. The answer is the one without a
  drafter, and the drafts are held to libllama's (#1086).
- GLM-5.3-Flash (`glm5-next`) runs on the CPU as a text model, on an engine of
  its own held to libllama on synthetic files. No real checkpoint has been run
  ([docs/plans/glm5-next.md](docs/plans/glm5-next.md), #1100).
- `NVFP4` models run on the CPU and on Metal, with the scale their files hold
  beside every projection, one an expert on a routed layer (#1093).
- A `.scale` beside a weight of any other kind is applied as well, so older
  BitNet exports, which were refused, run (#1093).

### Fixed

- A split model with files missing was listed as ready to load. It is now marked
  as incomplete in `GET /admin/models` and in Studio, is not offered in the chat's
  menu, a load of it is refused before the serving model is touched, and deleting
  it removes the pieces that a stopped download left.

## [0.90.0] - 2026-12-30

### Added

- Qwen4 (`qwen4exp`, Qwen4-35B-A3B and Qwen3.8-Flash-Next) runs on the CPU and,
  with `-ngl all`, whole on Metal, as a text model on an engine of its own held
  to libllama on synthetic files. No real checkpoint has been run
  ([docs/plans/qwen4exp.md](docs/plans/qwen4exp.md), #1086).
- Studio's Explore offers the models that are published in several files, or in a
  folder for each quantisation, which it used to leave out. `POST /admin/download`
  brings all the parts of one as one task, with one progress, one cancel and a
  resume, and the model is listed only when all of it is there (#1095).
- `POST /admin/models/delete`, and a Delete button in a model's details in
  Studio, remove a model with all its parts. A model in use is refused (#1095).
- `-hf`, `frink download` and `frink pull` bring models that are split into parts
  or kept in a folder of the repo, whole or not at all, and `--offline` finds
  them again (#1098).
- Studio can have several chats open in tabs, as llama.cpp's web UI can: they
  show once there are two, an answer goes on in a tab that is not shown, and a
  reload keeps them (#1068).
- Studio offers the prompts of a tool server (MCP) under `/` and in the `+` menu,
  and finds its resources with `@`, which adds the one picked as a file. Only
  servers that say they have them are asked, and one with no tools at all can be
  connected (#1068).
- `Q1_0`, `Q2_0` and `TQ2_0` models run on the CPU and on Metal, where they were
  refused by name, and Studio's Explore offers those builds. The CPU products add
  in the order of each host's ggml, and Metal has the matvec, few-row, GEMM,
  expert and embedding kernels. On CUDA, ROCm and Vulkan their products run on
  the host. `NVFP4` and PrismML's `PQ2_0` are still refused (#1093).

### Changed

- `-hf` picks a repo's model as llama.cpp does. The tag is a whole word (`:F16`
  no longer takes a `BF16` file, nor `:Q4` a `Q4_K_M` one), no tag means
  `Q4_K_M`, `Q4_K`, `Q8_0` and then the first model, and projectors and drafts
  are never picked (#1098).
- A `*` pattern in `frink download`, `POST /admin/download` and Studio looks in
  folders too, and one that matches several models is refused with their names.
  It used to take the first (#1098).

### Fixed

- The IQ kinds and `TQ1_0` on x86 close an AVX2 row's eight sums in ggml's order
  (`hsum_float_8`); they paired the lanes differently, a last-bit difference in a
  product (#1093).
- Studio's Explore no longer calls Qwen4, DeepSeek-V4, DeepSeek-V4.1 and
  Mistral 5 unsupported: `GET /admin/host` left their engines out (#1095).
- A file whose name has an accented letter or another script near its end no
  longer stops the server from listing its models (#1095).

## [0.89.0] - 2026-12-29

### Added

- A DFlash2 draft beside a Muse Glimmer target is held to libllama's rounds on
  the CPU and on Metal, and greedy output is the same with it and without (#600).

### Changed

- **The continuous batch sends text while the model runs** (#1083). Decoding a
  token's text, matching stop strings and sending it used to happen before each
  step, with the device idle. The answers are the same; `FRINK_CB_OVERLAP=0`
  puts it back.
- **On Metal the batch launches a step before it has read the last one's
  tokens** (#1083). The final norm, the head and the greedy choice now run in
  the batch's own command buffer. This holds when every request in the batch is
  greedy with nothing that reads or changes the logits, and nothing drafts, so
  it needs `--spec-type none`; other steps run as before. A command buffer that
  fails is reported by name and its step is run again. The answers are the
  same, `FRINK_CB_OVERLAP=0` turns it off, and speed is not measured yet.
- **The continuous batch decodes on the GPU on a Mac** (#1081). With `-np` or
  `-cb`, a step is one Metal command buffer for all the requests in it, each
  over its own KV on the device. It used to bring every request's KV to the
  host and attend there. This holds for a model whose every layer runs on the
  Metal prefill stack; others, and paged KV, attend on the host as before.
  Speed is not measured yet and batching stays off unless asked for.
- Studio has the layout of llama.cpp's web UI: a floating sidebar that closes
  to the logo, a greeting over the message box, and the model, the context, the
  think level and the `+` menu inside that box. The model is chosen in a window.
  Settings is one too (`/ui/settings` still opens it), and a change there
  applies to the open chat at once. Both themes are plain greys, and code is coloured (#1068).
- Studio shows how fast the prompt was read, under the message that sent it:
  tokens, time and speed, without the tokens the server still held (#1068).
- In Studio, the ring beside the model opens what fills the context: tokens read,
  reused and written, over the chat and in the last answer, and the average speeds.
  A model that thinks has levels by token limit where its template only knows on
  and off, and the light bulb is greyed for one that does not think. Every icon
  has a label under the pointer (#1068).
- In Studio, the right mouse button opens the commands of a message or a chat,
  ticked chats can be pinned, archived and grouped together, an answer being
  written in another chat can be stopped from the sidebar, and keys rename or
  delete the open chat and open the models (#1068).
- Studio's settings mark what was changed, and add the words that ask for a title
  and for a summary, the sharpness of PDF pages sent as images, and a time limit
  for tool servers: a call now ends after 300 seconds, and 0 waits for ever (#1068).
- Studio's Explore shows the description of a model, without its pictures (#1068).
- In Studio's Explore, a press anywhere on a model shows its builds (#1068).
- Studio shows the icon of a model's maker, from Hugging Face, which is told the
  maker and not the model. "Icons of model makers" in Settings turns it off (#1068).
- In Studio, images and diagrams can be zoomed and moved, an attached text file
  opens to be read, and a file of chats can be dropped on the sidebar, which
  shows what is in it before anything is added (#1068).
- Studio's Explore no longer calls a model unsupported because its repo has a
  DFlash draft beside it, does not offer the draft as a build, and names the
  builds in formats Frink cannot run instead of offering them (#1068).

### Fixed

- **`-ctk q4_0` on Metal gave wrong answers for some models.** With attention
  heads that are not a multiple of 32 wide, the 4-bit KV was packed from memory
  nobody had written, so the same prompt could answer differently each time
  (#1081).
- Studio's chat menus no longer offer a model that only makes embeddings, and
  Models shows no writing speed for one (#1068).

## [0.88.0] - 2026-12-29

### Added

- **Muse Glimmer images** (#407, multimodal step 7): the `muse-glimmer` and
  `muse-glimmer-1.5` mmprojs are served on the CPU and on Metal, from
  `--image` and from the server, held to libmtmd on synthetic files. The
  mmproj may be in Q4_1. Muse Glimmer's text model still runs its attention
  on the CPU. Video is not taken.
- **Muse Glimmer 1.5's chat format** (#898), which Muse Glimmer 1.0 and Muse
  Spark share: thoughts, text before a call, calls and answers are read as
  llama.cpp reads them, calls run under its grammar, `tool_choice` can force
  one, and an assistant turn can be continued. Muse Spark's calls came back as
  text, and forcing a call was a 501.
- K2 Horizon's tokenizer (`k2-horizon`) is served; llama.cpp has its patterns
  now.
- **Studio's chat reads better** (#1068): highlighted code, line breaks where the
  model wrote them, right-to-left text, a copy button on your own messages, long
  pastes added as a file, a draft kept per chat, and typing anywhere writes in
  the message box.
- **A settings screen in Studio** (#1068): every sampler, the order they run in,
  custom request fields, sending with Ctrl or ⌘ and Enter, your own CSS, and
  export and import. An answer can be shown as the model wrote it, and earlier
  thoughts can be sent back.
- **Studio shows how full the context is** (#1068), and which model wrote each
  answer. An answer can be written again with another model, a chat can have a
  system prompt of its own, `/` lists the commands, and `/ui/chat?q=text` fills
  the message box.
- **Studio exports and imports chats** (#1068), all or the ones you tick, in the
  file format of llama-server's web UI. A chat can be forked at any answer, and
  several can be deleted at once.
- **Studio edits answers** (#1068), saves an edit without asking the model again,
  and continues any last answer, not only one that was cut off.
- **Studio reads PDF and SVG files** (#1068), takes photos with the camera, and
  goes from one image of a chat to the next.
- **Studio draws Mermaid diagrams and SVG** (#1068) that an answer contains. No
  script in one runs.
- **Chats can be pinned, archived, grouped and searched** (#1068), and a message
  deleted, in Studio and through `/v1/conversations`: `pinned`, `archived`,
  `group`, `?q=` and `/messages/{message_id}/delete`.
- **Models can be starred or hidden** (#1068) in Studio's model menu, which also
  lists the last ones used. A model's name on the Models screen opens its
  details, with the chat template of the loaded one.
- **Write the next message while an answer is running** (#1068): it waits above
  the box and goes out when the answer is done. Stop holds what waits.
- **`/compact` summarises a chat** (#1068) to free its context: the model goes on
  from the summary and the last exchanges, and deleting the summary undoes it.
  A setting does it by itself when the context is nearly full.
- **Titles written by the model** (#1068), off by default, in Settings.
- **An answer goes on when you open another chat or screen** (#1068). It is
  saved in its chat, or picked up where it is when you come back.
- **Studio finds models** (#1068): Explore, on the Models page, searches Hugging
  Face or takes a link, and shows what fits in the machine's memory, the best
  build for it and a speed judged by the answers it has given.
- **A model can use tools in Studio** (#1068): the date and time, JavaScript and
  Python in the browser's sandbox, and tools you describe yourself and answer by
  hand. They are off until you turn them on, and code is shown to you before it
  runs.
- **MCP tool servers in Studio** (#1068): added on the Connect page, over HTTP, with
  a key if they need one. Each call asks first and names its server.
- **Studio has a new look** (#1068), blue in the light theme, and Connect has the
  settings for Claude Code, Codex, OpenCode and other tools.
- **`GET /admin/host`** (#1068): the machine's processor, memory and free disk, and
  the model families the build serves.
- **`return_progress` and `timings_per_token` on a chat stream** (#1068), in
  llama.cpp's shape. Studio shows how far a long prompt is and the speed of an
  answer while it is written.
- **`reasoning_control` and `POST /v1/chat/completions/control`** (#1068),
  llama.cpp's way to end the thinking of a running answer. Studio has it as
  "Answer now".
- **Studio can be installed as an app** (#1068) from an address on this computer
  or over HTTPS, and opens while its host is away. On a phone, a swipe opens and
  closes the sidebar.

### Changed

- **The llama.cpp reference is `447c7e64`** (2026-12-28). GLM-5.4 (`glm-loop`)
  and `quark` are refused by name. What moved and why is in
  `docs/plans/parity-audit-2026-12-29.md`.
- GPT-NeoX and Pythia use the exact GELU, as llama.cpp does now. The 20B, and a
  file whose `hidden_activation` says so, keep the tanh one.
- gpt-oss, LLM-jp, Olala and Muse Glimmer list the reasoning levels they were
  trained on, and refuse the others with a 400, as llama.cpp does now. `max` and
  `minimal` used to be printed into the prompt.
- Text outside ASCII can split into tokens differently under a BPE model:
  llama.cpp now matches its patterns against the text itself, and so does frink.
- `frink quantize` keeps PLaMo 2's `ssm_out.weight` at source precision.
- **The sentence llama.cpp adds for `tool_choice`** (#898): with tools offered,
  `none` or a named function is said at the end of the last user message.
  `--prompt-hints off`, or `prompt_hints: false` in a request, turns it off.
  `/v1/responses` now shows the model its tools under `none`, as chat does.

### Fixed

- **A streaming request that is refused says so**: `/v1/chat/completions` and
  `/completion` answer with the HTTP status while nothing was generated yet, as
  llama.cpp does, and a later failure is an `{"error": …}` event. The chat stream
  wrote the error into the answer's text under a 200, where it read as an answer.
- A quantized PLaMo 2 file could overflow in its state-space output. The product
  is scaled per token, as in llama.cpp.
- A Unigram vocabulary with byte pieces spells a character it does not know in
  bytes instead of returning the unknown token.
- A rank head runs the activation its file names (tanh, GELU, ReLU or SiLU). It
  was always tanh.

## [0.87.0] - 2026-12-29

### Added

- **Drafting with the model's own head** (#533): `--spec-type draft-mtp`, or
  `--mtp`, uses the MTP block of `cohere2moe`, `glm4moe`, `mellum`, `qwen35`,
  `qwen35moe` and `qwen3next` files, on `frink run` and on the server. The drafts
  are llama.cpp's, on the CPU and on Metal. A `-md` file whose last block is
  such a head drafts with it, as in llama.cpp.
- **EAGLE-3 drafts** (#533): `--spec-type draft-eagle3 -md FILE`, on
  `frink run` and on the server. The drafts are llama.cpp's, on the CPU and on
  Metal.
- **DSpark drafts** (#600): a DFlash-family file with a Markov head drafts with
  `-md`, and `--spec-draft-p-min` is held against its confidence head.
  `--spec-type` takes `draft-dspark` and `draft-dflash2`, which refuse a draft
  of another kind. Drafts with a reduced vocabulary (`d2t`) or a norm on the
  token embeddings run too. The drafts are llama.cpp's.
- Models with recurrent layers (Qwen3.5, Qwen3-Next, LFM2 and others) draft in
  the server's continuous batch when `--spec-type`, `--mtp` or `-md` names a
  drafter. They drafted on the private loop only.

### Fixed

- A DFlash draft trained on the target's attention input
  (`dflash.target_feature_tap`) is refused. It loaded, and drafted from the
  layer input instead: the answer was right, and few of its drafts were kept.

## [0.86.0] - 2026-12-29

### Added

- **A reference to look things up in**: every option, route, common variable and
  supported model on short pages under `docs/reference/`, which tests hold to
  the code. The long documents stay as they were, under "In depth" on the site.
- `frink inspect` prints the model's architecture and trained context.
- **Drafting without a second model** (#533): `--spec-type` takes llama.cpp's
  `ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-mod` and
  `ngram-cache`, with their `--spec-ngram-*` sizes and `--spec-default`, on
  `frink run` and on the server, alone or in front of a draft model. The server
  reads `--spec-type` now, `none` included. It still drafts by prompt lookup
  when it is told nothing.
- **A documentation site** at <https://antonellof.github.io/frink/>: guides from
  installing to serving, and the reference, with search. It is built from `docs/`.
- **Tool calls of Functionary v3.2** (#898): read back from the reply, and held
  to their schema, also under a forced `tool_choice`. llama.cpp at the pin
  returns a call after text as text and fails a reply with two calls; frink
  reads both. The `all` line that begins a text is no longer in `content`.
- **Seed-OSS's thoughts and tool calls** (#898): `<seed:think>` becomes
  `reasoning_content`, a message with a thought can be continued, and calls are
  read back and held to their schema under `tool_choice: "auto"`.
- **Thoughts and tool calls of Cohere's North Mini Code and Command R7B**
  (#898): the thought becomes `reasoning_content`, the markers around the
  answer are no longer in `content`, a message with a thought can be continued,
  and calls are read back with their ids and held to their schema.
- **K2 Horizon's thoughts and tool calls** (#898): the thought becomes
  `reasoning_content` for each `reasoning_effort`, can be continued and has a
  budget, and calls are read back and held to their schema under
  `tool_choice: "auto"`. `tool_call_format: "json"` with tools is a 501.

### Fixed

- **Claude Code works against `/v1/messages`** (#1060). Its `thinking` type
  `adaptive` was a 400 that stopped it at the first request, and its
  `output_config.effort` was dropped. Both are read as llama-server reads them,
  and the stamp it puts in its system prompt, different on every request, no
  longer keeps the prefix cache from matching.
- A speculative draft longer than a sliding window can undo is shortened on the
  server's private loop. It was dropped, so a small window never drafted.
- **`dict()` takes a list of pairs in a chat template**, as Python's and
  llama.cpp's do. K2 Horizon's answered 400 to a tool with a local `$ref`.
- **A closing tag inside a string argument no longer ends the call** on the
  families whose calls are JSON between tags (Hermes, Apriel, Nemotron, Apertus
  and others): `{"text": "</tool_call>"}` is one call, as in llama.cpp. Hermes with one
  call allowed (`"parallel_tool_calls": false`, a forced call) still ends there.
- **A tool without properties renders on every template.** A template that calls
  `items()` on `parameters.properties`, as Seed-OSS's does, answered 400 for a
  tool without them. A method of a missing value is now empty, as in llama.cpp,
  and `"parameters": {}` reaches the template as an object with no properties.
- **A reply cut off inside its opening `<think>` is empty**, as llama.cpp's is.
  The piece of the tag was in `content`.

## [0.85.0] - 2026-12-29

### Added

- **Tool calls of GigaChat 3 and 3.1** (#898): read back from the reply, and
  held to their schema under `tool_choice: "auto"` with llama.cpp's grammar.
- **Tool calls of Apertus 8B and 1.5, and the thoughts of 1.5** (#898): both
  read back and held to their schema as above. A thought of 1.5 arrives as
  `reasoning_content`, and a message that has one can be continued.
- **Olala's thoughts and tool calls** (#898): its three channels are told
  apart, and a turn is held to llama.cpp's grammar, also under a forced
  `tool_choice`.

### Fixed

- **GigaChat 3 and Olala turns no longer stop early.** A marker that closes the
  text or the thought was taken for the end of the turn, so a GigaChat 3 turn
  ended before its call, and an Olala turn before its answer.

## [0.84.0] - 2026-12-29

### Added

- **Tool calls of Apriel 1.5 and 1.6, Nemotron Nano v2 and MiniMax-M1**
  (#898): read back from the reply, and held to their schema under
  `tool_choice: "auto"` with llama.cpp's grammar. Their markup came back as
  text before, and Apriel 1.5 was asked for Hermes calls when one was forced.
- **Tool calls of Functionary v3.1 and Solar Open** (#898), in the same way.
  llama.cpp at the pin fails a Solar call unless its id is `call00001`; frink
  reads any id.
- **Tool calls of MiniCPM5** (#898), in the same way. They came back as text
  in `content`.
- **Apriel 1.6's thought is `reasoning_content`** (#898). It was in `content`,
  with the `[BEGIN FINAL RESPONSE]` that ends it.

### Fixed

- **A streamed call to a tool the request did not offer is dropped**, as it
  was in a whole reply and as `docs/API.md` said. Qwen3-Coder, GLM, Ling 3,
  DeepSeek, MiniMax-M2 and muse-glimmer replies streamed it to the client. In a whole
  reply its markup is no longer in `content`.

## [0.83.0] - 2026-12-28

### Added

- **Ling 3's tool calls under `tool_choice: "auto"` are held to their
  schema** (#898), with llama.cpp's grammar. A call it makes inside its
  thought is a call; it was left in `reasoning_content`.
- **Kimi K2's tool calls** (#898): read back from the reply with the id the
  model wrote, on the three K2 templates, and held to their schema under
  `tool_choice: "auto"` with llama.cpp's grammar. Their markup came back as
  text before.
- **Mistral Small 3.2's tool calls** (#898), in the same way. llama.cpp at
  the pin fails on them when the checkpoint names its end token; frink reads
  what the template writes.
- **LFM2's and LFM2.5's tool calls and thoughts** (#898), in the same way.
  Both came back as text before.
- **`mmproj` on `POST /admin/models/load`** (#407): a model loaded into a
  running server can take images. Only the startup model could.
- **Frink Studio** (#407): images and text files with a message, by button,
  paste or drop, for every model that has a projector beside it; pictures
  from a separate image server; rename, export and search of chats; light and
  dark themes; keyboard shortcuts. Images can be square, wide or tall, with a
  choice of quality where the image server has one, and its model is in the
  model menu.

### Changed

- A reply's `model` is the loaded model's name on `/v1/chat/completions`,
  `/v1/completions`, `/v1/responses` and `/v1/messages`, as in llama-server.
  It repeated the request's.

### Fixed

- **After a model swap, a repeated request could be answered by the model that
  was swapped out.** The response cache was keyed by the name the request gave.
  It is now keyed by the load. It only holds unstreamed chat replies at
  temperature 0 or with a fixed seed.
- `/v1/chat/completions` refused a request without `model`. It is not read, as
  in llama-server.
- **A request over 2 MB was a 413**, so most photos were refused. The limit is
  100 MiB, as in llama-server.
- A model with an mmproj file beside it no longer logs that image input is not
  implemented. The note says how to name the projector.
- In Studio, a high temperature gave noise, and stayed set for the next model.
  `top_k` 40 and `min_p` 0.05 are now sent, as llama.cpp applies them, and the
  sampling settings go back to the defaults when the model changes.
- In Studio, an answer stopped by hand kept no sign of it and offered no
  Continue, and a reply saved after a switch of chats could redirect the next
  message to the wrong one.
- **A tool conversation with Mistral Nemo failed on its second turn.** A
  call was returned with the id `call_0` and not the one the model wrote,
  and the template refuses a replayed call with any other, so the request
  was a 400. The model's id is now returned on every route, as llama.cpp
  returns it.
- The token that ends an assistant turn is a stop string on templates that
  open with a default system block too (Laguna, Apertus 1.5, Apriel 1.5,
  Nemotron Nano v2, Kimi K3). A model that spelled it out had it returned as
  text.

## [0.82.0] - 2026-12-28

### Added

- **A library API.** `frink_inference::Model` loads a GGUF and generates,
  streams or chats. At the same settings it gives the text `frink run`
  gives.
- **Tool calls under `tool_choice: "auto"` are held to their schema on more
  models** (#898), with llama.cpp's grammars: Llama 3.1, 3.2 and 3.3, GLM
  4.6 and 4.7, Laguna, Spark 2.5, MiniMax-M2 and M3, DeepSeek V3.2 and V4,
  and Mistral Nemo.

### Changed

- `frink_core::weight_matrix::default_cpu_int_dot_on` is a safe function
  and no longer writes `FRINK_CPU_INT_DOT` into the environment.
- **A sampled token no longer allocates vocabulary-sized buffers.** The
  sampler keeps its copy of the logits, its candidate list and its
  distribution from one token to the next. The tokens drawn are the same.
- `ModelConfig::name` and `ModelConfig::best_effort_fields` are `Cow`s
  and no longer `&'static`.

### Fixed

- **BERT-family embeddings are llama.cpp's** (#974), for BERT, nomic-bert,
  jina-bert-v2 and v3, NeoBERT and EuroBERT, on `/v1/embeddings` and in the
  rerank heads. They were up to 1.8e-3 off in an element on the F32 fixtures,
  because llama.cpp rounds an encoder's K and V to f16 before attention and
  frink kept them in f32. On an M5 Max they now have a native libllama's
  bits on every fixture and on bge-small-en-v1.5 Q8_0. Vectors stored from
  an earlier version differ in about the third decimal.
- **`frink run` printed a character split across tokens as `�`.**
  Emoji and rarer CJK characters often are. The server was fixed in #124;
  the command and the server now share the code.
- `frink run` gave a grammar the text of each token and not its bytes, so
  half of a split character could never match.
- A forced `tool_choice` on Llama 3 waited for `<|python_tag|>`, which the
  model does not write before a custom tool, so the turn could run to
  `max_tokens`. It now waits for the call itself.
- Llama 3's reader is chosen by the call its template writes, and no longer
  by the served name. So are DeepSeek's, Spark's and Laguna-S's, whose
  calls were returned as text under a name that did not give them away.
- DeepSeek V4's calls open with `<｜DSML｜tool_calls>`; the reader knew V3.2's
  `function_calls` alone, left V4's tags in `content`, and a forced call
  wrote V3.2's.
- On GLM and MiniMax an argument that may be a string is a string: one
  typed `["string", "integer"]` came back as a number.
- MiniMax-M3's arguments are read by the tool's schema at every level. One
  behind a `$ref` or of no stated type came back as a string, and text that
  held a tag came back as an object.
- Mistral Nemo's list is recognised by the template, and text after it is
  returned. A call after text on Llama 3 is a call.
- A stream removed closing tags such as `</parameter>` from an answer that
  made no call.
- Loading a model leaked its name and its list of assumed fields. The
  weekly fuzz run found it.

## [0.81.2] - 2026-12-27

### Fixed

- **A paged server could stop for good under concurrent requests**: sizing
  a request locked the paged store twice, and a request taking pages
  between the two left both waiting on each other.

## [0.81.1] - 2026-12-26

### Added

- **`-lm` / `--load-mode`** on `frink`, `frink-server`
  (`LLAMA_ARG_LOAD_MODE`) and `frink bench`: `auto` and `mmap` keep the
  weights mapped, as before, `none` reads them into memory of their own,
  and `mmap+mlock` and `mlock` lock them in RAM, with the repacked copies
  the CPU computes from. `dio` is refused.

### Fixed

- **A batched CPU matmul no longer trusts the shared activations it is
  given.** `BatchActs` is public, and quads of a longer batch beside one
  position's activations made `apply_batch_with_acts` write past its
  output. They are quantized again now, and every write is checked.
  frink builds the two together, so no model or request reaches this.
- **`frink-cuda`'s matvec and `gqa_decode` launches check their shape.**
  Weights or activations shorter than the launch says, or head counts that
  do not divide, are an error; the kernel read past its buffers.

## [0.81.0] - 2026-12-26

### Added

- **A line at load when Metal leaves a model's attention on the CPU**
  (#980), with the reason, from `frink` and `frink-server`: `attention
  runs on the CPU while decoding: K and V heads differ in width`. `-ngl
  all` gave no sign of it.
- **Images on the KV pool** (#407): `--mmproj` runs beside
  `FRINK_KV_POOL_BLOCKS` and `FRINK_KV_BYTE_BUDGET`. A prompt the pool
  could never hold is refused before its images are encoded.
- **Images on the paged store** (#407): `--mmproj` runs beside
  `FRINK_PAGED_KV_BLOCKS`, on the private loop and under continuous
  batching. The prefix tree holds an image's rows under its file's
  SHA-256, so a later turn neither encodes nor prefills them again. Of
  the things `--mmproj` could not run beside on the CPU and Metal, a draft
  model is left.
- **Gemma 4's tool calls under `tool_choice: "auto"` match the shape of
  their schema** (#898), under llama.cpp's own grammar. The template
  selects the format, so a Gemma 4 file served under any name has its
  thoughts and its calls read. A nested object or array in a call comes
  back as JSON; it came back as a string of Gemma's markup. A string may
  hold `<tool_call|>`. A call made inside an open thought is returned,
  and a thought after text goes to the reasoning.
- **`echo` on the chat routes** (#941), llama.cpp's field: with
  `"echo": true`, a stream that continues an assistant message sends that
  message too. It was a 501 on `/v1/chat/completions` and was ignored on
  `/v1/responses` and `/v1/messages`.

### Changed

- **Sampling with a top-k sorts only the candidates it keeps**, not the
  whole vocabulary, for every token, and draws from them without building
  a vocabulary-sized distribution. The tokens drawn are the same. Not
  measured.
- **`logprobs` are the model's own** (#915), as in llama-server: the
  softmax of its logits, before the penalties, `logit_bias`, a grammar and
  the samplers. They were the distribution after the samplers, where a low
  temperature moved every number and a removed candidate was missing. Send
  `"post_sampling_probs": true` for those; on chat they now come as `prob`
  and `top_probs`, llama-server's names. `best_of` ranks by the reported
  distribution, so it may pick another answer than before.
- **A reply that continues your assistant message is now the whole
  message** (#941), as in llama-server. Without `stream`, the thought,
  text and calls you sent come back together with what the model added.
  If you append the reply to your own text, replace your text with it
  instead. A stream still sends only the new part.
- **A forced Gemma 4 tool call no longer enforces scalar types** (#898).
  `tool_choice: "required"` and a named one now use llama.cpp's grammar,
  as `auto` does. An argument declared `integer` may come back as a
  string, and `enum` and bounds are not enforced: check the values.
  `object` and `array` arguments, which were a 400, now work, and their
  shape is enforced. A schema with an unknown `type` or a `$ref` to
  nothing leaves that tool's arguments free instead of a 400.
- **A request the paged store could never hold is a 400** (#407), of text
  too. With `FRINK_PAGED_KV_BLOCKS` set, one whose prompt and `max_tokens`
  need more blocks than the whole store has was a 503 "retry shortly",
  which no retry could satisfy. Under `FRINK_CB_PREEMPT_AFTER_TICKS` a
  batched text request is refused only when its prompt alone cannot fit.
- **`n` and `best_of` under continuous batching** (#971), on both KV stores
  and for image prompts. The prompt is prefilled once and each answer is a
  row of its own, with the private loop's seeds, so the answers are the
  same on both. A request waits for a seat and the KV of every answer at
  once, and each is cut to the length that lets them all fit. More answers
  than `-np` are a 400 that names it, as on llama-server, and so is a
  prompt that leaves one of them no room. Until now the batch answered with
  one choice and a 200.
- **What continuous batching cannot serve is a 501 that names it** (#911):
  `prompt_logprobs`, and `echo` with `logprobs`. Until now the batch left
  the prompt's scores empty and said 200.
- **Fields no loop honoured are a 501 too** (#911): `logprobs` on a chat
  stream, whose chunks never carried it; `best_of` above `n` on a chat
  stream, which streamed every candidate unranked; `logprobs` on
  `/completion`, llama-server's other name for `n_probs`; and
  `prompt_logprobs` on a dedicated engine. `null` in any option `/completion`
  refuses now reads as absent, as upstream.
- **A request with `logprobs` keeps far less per token** (#911): the chosen
  token and the 20 likeliest, where it kept the whole vocabulary's
  probabilities until the answer was rendered. The answer is the same.
- **`-fa off` runs on the CPU (#908).** With `-ctk f32 -ctv f32` the CLI,
  the server, `frink bench` and `frink batched-bench` take llama.cpp's
  attention without flash attention, on a decode step and a batch alike.
  It used to be refused everywhere. It still is, by name, on a GPU, over
  another cache type, with `--mmproj`, and for the engines whose attention
  is their own. `FRINK_FLASH_ATTN` carries the flag, and `frink parity`
  says whether both sides ran the same graph.

### Fixed

- **A PNG whose palette has a cut colour is refused by name**, as
  llama.cpp refuses it. It panicked in the `png` crate, and the server
  answered 500. Found by the new fuzz targets (`fuzz/`).
- **`frink_api::routes::ALL` lists every fixed route.** It lacked
  `/apply-template`, `/sleep`, `/wake_up` and `/is_sleeping`.
- **A second tool call in one MiniMax-M2 block was lost in a stream.** Its
  `<invoke>` markup went out as text instead. Whole replies had both.
- **Malformed tool calls no longer read differently by how the stream was
  cut**, in the Llama 3, Qwen3-Coder, DeepSeek, MiniMax and muse-glimmer
  formats.
- **`logprobs` at temperature 0 on Metal cover the whole answer** (#915).
  The device returned the chosen id and no vocabulary, so only the first
  token had an entry, and `best_of` ranked by that token alone.
- **Falcon-H1 on Metal keeps its first token's state** (#947, since
  0.80.0): copying the token's K/V rows back to the host dropped the
  Mamba state beside them, so a sequence decoded from its first token
  answered from the wrong state, without an error. CI now runs every Metal
  suite that needs no downloaded model; a test holds the list.
- **A crafted JSON body can no longer abort the server**
  (RUSTSEC-2026-0650): `serde_json` overflowed the stack on 127 KB of
  nested raw values. It is updated and 1.0.157 is now the minimum. `h2`,
  `rustls`, `rustls-webpki`, `webpki-roots`, `tokio` and `url` are updated
  for their advisories, and CI runs `cargo deny`.
- **`frink-core`'s batched attention kernel checks its bounds in
  release.** Called directly with head counts that do not divide, it read
  past the KV slices it was given; it panics now. Model files cannot
  reach this: the loader refuses such head counts.
- **`frink-quant`'s kernels check their inputs in release.** Called
  directly, a dot product or an interleaved GEMV or GEMM whose activations
  or weights were too short read past them, and a caller could name a
  kernel the CPU does not have. Both panic now. frink's own matrix types
  already checked the lengths.
- **`frink-metal` checks every copy to and from a GPU buffer.** A
  `MetalKvBuffers::seq_len` set past the capacity read past the buffer.
  `launch_delta_step` and `launch_decode_attn_block` check their slices'
  lengths, and `launch_gdn_tail_in_place`, which nothing called, is gone.
- **A freed recurrent state takes its Metal buffer with it.** The buffer
  was kept by address, so a new state at an address whose pages had been
  returned to the system could be computed on the old pages. Not seen in a
  running model.
- **`-ctk q8_0` answers as llama.cpp's for Gemma 1 to 3, Phi-2, Phi-3 and
  Phi-MoE** (#970). Those graphs scale Q before attention, and a q8_0 cache
  quantizes the Q it is given; frink scaled the score instead. On a
  synthetic Gemma with 96-wide heads the decode was wrong (KL 4.1e-2) and
  is now llama.cpp's bit for bit. Models with a score scale of their own
  (Jais, Granite, Grok, Limite, Gemma 4, a DFlash draft) hand it to the CPU
  kernel as llama.cpp does. Over the default f16 cache only last bits move.
- **A grammar can no longer ask for unlimited work** (#992).
  `root ::= "(" root "b" | "(" root "c" | "a"` doubled its work with every
  `(`, and fifteen took 8 s. A token's work now has a limit, and a request
  that reaches it ends with an error while the others go on. The rules may
  unroll to 64 MiB, and left recursion behind a rule that is only
  indirectly empty is refused. `docs/API.md` lists the limits.
- **A slow grammar no longer holds up other requests** (#992). A schema, a
  `grammar` or tools were compiled on one of the server's two async workers,
  so two slow ones stopped `/health` and every stream. They compile on the
  blocking pool now, two at a time.
- **A plain GELU is ggml's on the CPU** (#969). ggml looks it up in an f16
  table and frink computed the tanh formula. GPT-2, GPT-NeoX, MPT, Phi-2,
  Falcon, StarCoder, StarCoder2, CodeShell, BLOOM and the BERT encoders now
  take the table's answer, as the vision towers did.
- **A gated GELU is ggml's on the CPU too** (#969): Gemma 1 to 4, with
  Gemma 4's per-layer gate, and Grok. Their fixtures' first-token KL
  against libllama falls from at most 1.6e-6 to at most 1.5e-10.
- **`FRINK_CUDA_GQA=1` sends a head wider than 256 to the host kernel.**
  `gqa_decode` accumulates into 8 values per lane, which is 256 per head.
  The full-upload launcher refused a wider head; the resident one, tried
  first, launched it and wrote past the array.
- **`FRINK_CUDA_GQA=1` applies the attention logit softcap** (#962). The
  CUDA `gqa_decode` kernel went from the scaled score straight to the
  softmax, so a capped model's full-attention layers ran uncapped on
  decode, with nothing to say so. On `grok_tiny.gguf` at its own cap of 30,
  13 of 32 greedy tokens differed from the host kernel. The kernel now caps
  each score as the host and `decode_attn` do, and matches the host to
  within 5e-7 on that fixture on an NVIDIA GB10. A silent wrong answer, off
  by default.
- **A tool call that a continued message had begun is returned as a call**
  (#941). When an assistant message stopped inside a call, the rest came
  back as text in `content`. A stream now sends the rest of the arguments
  under that call's index.
- **Thoughts are recognised whatever the model is called** (#963). The
  reasoning family came from the served name first, so Qwen3, GLM-4.6 and
  MiniMax-M3 under an `--alias` returned their thought in `content`, and
  the reasoning budget and `reasoning_tokens` did not apply. It now comes
  from the chat template, as in llama.cpp, and from the name only where the
  template shows nothing.
- **`reasoning_tokens` covers every answer** (#971). With `n` or `best_of`
  above 1 it counted the first answer's thought only, beside a
  `completion_tokens` that counts them all.
- **An answer can be continued on MiniMax-M2, DeepSeek V3.2 and V4**
  (#963). It was a 501 under the model's own name. With thinking off,
  their whole answer also came back as `reasoning_content`; whether a reply
  starts inside the thought is now read from the prompt.
- **A continued text no longer lands inside a thought** (#964). When an
  assistant message with text and no thought is continued, the prompt now
  closes an empty thought first, or writes the answer's header, as
  llama.cpp does. On Cohere2 MoE, K2 Horizon, Kimi K3, Olala and
  Apriel 1.6 the text stood in an open thought. On Kimi K2, LFM2, LFM2.5,
  Granite 3.3, Seed-OSS, Command R7B, LLM-jp 4.1, Muse Spark,
  Functionary v3.2 and DeepSeek V4 the block or header was missing or
  wrong.
- **A continued thought has the whitespace its template writes** (#956).
  When a message with a thought is continued, the thought now stands in the
  prompt as llama.cpp writes it: Qwen3 gets a newline after `<think>` and
  before `</think>`, and an empty line after it. frink left them out, so
  the model continued from a prompt it was not trained on. A checkpoint
  whose name suggests a thinking model but whose template has no
  `<think>` gets no empty block any more, and a thought to continue there
  is a 501.
- **A schema whose `$ref` leads only to itself is a 400** (#898), as in
  llama-server, in `response_format` as in a tool's `parameters`, where it
  names the tool. It was a 500.
- **`GET /slots` shows an idle server as idle** (#976). Under continuous
  batching the seats of the last request stayed `is_processing` after its
  answer, until the next request came.
- **A forced Gemma 4 call can follow a continued thought** (#898). With a
  thought to continue and a forced `tool_choice`, the model could not go
  on with it: it had to open another or call at once. Where the continued
  message already holds text, a forced call cannot follow, and the request
  is a 400, as llama-server refuses it.
- **`-ctk f32 -ctv f32` gave other tokens than llama.cpp on the CPU
  (#908).** llama.cpp casts an f32 cache to f16 before flash attention,
  its default. frink kept the f32 values and summed them with a kernel of
  its own, two kernels in fact, so a token decoded alone and the same
  token in a batch did not agree either. Both now run ggml's flash
  attention, and an f32 cache answers as the f16 one does. The default
  cache is f16 and was not affected.
- **The paged store no longer answers from other weights (#948).** With
  `FRINK_PAGED_KV_BLOCKS` set, on the private loop and under continuous
  batching, a prompt asked again after `/admin/models/load` swapped the
  model, or with another `lora`, could adopt the pages the old weights had
  computed and answer wrongly with no error. A page now serves only the
  model and LoRA scales that computed it, and a swap gives the old model's
  pages back. A load of a model whose KV rows do not fit the store is
  refused by name; it used to be swapped in, and then every request
  failed.
- **Text parts of one message are no longer run together (#957).** `content`
  sent as several text parts was joined with nothing between them, so the
  last word of one ran into the first of the next. A template that reads a
  list now gets the list and any other gets the parts joined with a newline,
  as in llama-server, on `/v1/chat/completions`, `/v1/responses` and
  `/v1/messages`. A `function_call_output` sent as a list reaches the model
  as its text; it was JSON. `thinking` blocks of one turn are joined with
  nothing, as in llama-server. The JSON-mode hint was lost when the system
  message was a list.
- **A content part of an unknown type is a 400 that names it (#954)** on
  `/v1/chat/completions` and `/v1/responses`. It was dropped and the request
  answered 200 unless the same message held an image. A `tool_reference`, and
  an image in a Responses `system` or `developer` item, were dropped too and
  are a 501.
- **Qwen3.5 and Mamba blocks run ggml's SiLU and key norm** (#927). On
  the CPU the gated delta net, KDA and the three Mamba blocks took libm's
  `exp` for every SiLU, and the delta net kept its epsilon outside the
  root of the query and key norm. Both are the pin's now, the norm on
  Metal and Vulkan too. Small Qwen3.5, Qwen3-Next and Clover MoE files
  are bit-exact against a native libllama on the CPU now.
- **Mamba's state-space scan rounds as ggml's** (#945). On the CPU it was
  up to 2.4e-7 off once it had a state to carry. It now fuses its products
  where the reference's compilers do, on arm64 and x86, and the small
  Mamba and Mamba-2 files are bit-exact against a native libllama.
- **Fields continuous batching accepted and ignored** (#911). `logprobs`
  came back with empty arrays, `truncate_prompt_tokens` ran the whole prompt,
  `skip_special_tokens: false` dropped the end marker, and an answer cut off
  inside a character lost its last bytes instead of ending in U+FFFD. Both
  loops now take each token through the same code.
- **Fields ignored on both loops** (#911). Chat dropped
  `truncate_prompt_tokens`. `/completion` dropped it, `allowed_token_ids`,
  `bad_words`, `cache_salt` and `skip_special_tokens`. A dedicated engine
  dropped `truncate_prompt_tokens` and returned `logprobs` empty. All are
  served now.
- **`logit_bias` is added before the penalties on the server (#953)**, on
  both loops, as in llama.cpp's chain and `frink run -l`. It was added after
  them, so a request with a bias and a repetition, presence or frequency
  penalty could draw other tokens. The scores match libllama's bit for bit on
  the new golden. A `repeat_penalty` of 0 or below, which would undo a ban
  made of a bias, is a 400 on every route and an error in the CLI.
- **`/completion` and `/infill` ignore no field llama-server reads (#955).**
  `max_tokens`, `max_completion_tokens` and `repetition_penalty` are served
  as its other names for `n_predict` and `repeat_penalty`; a request that
  sent one ran to the end of the context, or without the penalty.
  `n_discard`, `backend_sampling`, `grammar_lazy`, `grammar_triggers`,
  `preserved_tokens`, `reasoning_control` and `reasoning_budget_tokens` are a
  501 where they ask for something. A negative `t_max_predict_ms`,
  llama-server's default, is no longer refused.
- **Tokens a checkpoint says never to sample are never sampled (#958).**
  `tokenizer.ggml.suppress_tokens`, which llama.cpp's converter writes for
  Gemma 4 Unified, MiniMax-Text-01 and MiniMax-M1, was not read, so frink
  could answer with one. `frink` and the server now ban them where llama.cpp
  does, with the logit bias. A malformed key refuses the file.
- **A replayed turn with text and a tool call reaches the template as
  llama.cpp sends it (#967).** LFM2.5 lost the thought. gpt-oss and LLM-jp 4.1,
  whose templates refuse the three together, got the text and lost the
  thought; they now get the thought, as in llama-server. After a result that
  answers such a turn, Gemma 4's prompt did not open the model's next turn.
- **StepFun 3.5 gets its messages trimmed (#965).** llama.cpp takes the
  whitespace from around every text, text part and replayed thought before it
  renders this model's template, because left there it drives the model into
  reasoning loops. frink rendered them as they came.

## [0.80.0] - 2026-12-20

### Added

- **Several API keys, and a highest `priority` for each** (#880).
  `--api-key` and `FRINK_API_KEY` take a comma-separated list,
  `--api-key-file` takes one key per line with `#` comments, and they
  add up, as in llama-server. `--api-key-max-priority`
  (`FRINK_API_KEY_MAX_PRIORITY`) limits the `priority` each key may ask
  for; a request above it is a 400. A key that holds a comma now needs
  double quotes, and `FRINK_API_KEY` set to nothing is a startup error.
- **Request `priority` in the continuous batcher (#541).** All three
  generation wires (`/v1/chat/completions`, `/v1/completions`,
  `/completion`) now parse and validate `priority` as a signed 32-bit
  integer (`-2147483648..=2147483647`), rejecting non-integers and
  out-of-range values with a `400` naming `priority` (never clamped,
  ADR 0002). Absent or `null` is `0` (arrival order). In the continuous
  batcher, `priority` is the primary axis for admission ahead of cache
  depth inside the existing eight-job window and four-skip
  anti-starvation bound, and orders preemption via the shared
  `eviction_order` (lowest-priority eligible row first, ties newest
  first; `make_room` never evicts a row with strictly higher priority
  than the waiting request). It never alters the answer and is excluded
  from the response cache key. The value is client-chosen and not yet
  capped per API key; multi-key caps are a follow-up.

- **A MoE larger than memory streams by itself** (#406). `frink` refused
  to load one and the server loaded it resident with an error, both
  saying that streaming gives wrong output. That bug was fixed on
  2026-08-28 (#388) and the refusal outlived it. Now the experts stream
  when the weights do not fit, through a cache sized to what the resident
  tensors leave, and both say so. On OLMoE-1B-7B Q4_0, the model that had
  the bug, 64 greedy tokens streamed at 2 GiB and 512 MiB are the
  resident run's on the CPU and on Metal. A model without experts that
  does not fit loads with a warning, as in llama.cpp, instead of being
  told that streaming would help. `frink` now honours
  `FRINK_SSD_STREAMING=1`, and refuses a `FRINK_EXPERT_CACHE_BYTES` it
  cannot parse; it ignored both. A model of kilobytes is no longer
  refused on a host with under 4 GiB free (#863).
- **Qwen3-Coder's tool calls under `tool_choice: "auto"` match their
  schema** (#898), on Qwen3-Coder, Qwen3.5, Qwen4, Nemotron 3 Nano,
  StepFun 3.5, LFM3 and Raon templates, under llama.cpp's own grammar.
  A call the model writes inside its thought now ends the thought and is
  returned; it used to stay in the reasoning text. A turn returns every
  call it makes, not only the first.
- **Tool calls under `tool_choice: "auto"` match their schema** (#898),
  on Hermes/Qwen and Ministral 3 / Mistral 5 templates. From the call's
  marker on, the reply is held to the offered names and to the tool's
  `parameters`, by the lazy grammar llama-server uses; a turn without a
  call is untouched. These templates now return every call of a turn:
  the server used to stop at the first `</tool_call>`. A `parameters`
  schema with an unknown `type`, or a `$ref` to nothing or to another
  document, is now a 400 there, as in llama-server, and such a request no
  longer drafts. The other families are unchanged and listed in
  `docs/API.md`.
- **gpt-oss's tool calls under `tool_choice: "auto"` match their schema**
  (#898), under llama.cpp's own grammar, which a forced `tool_choice` now
  uses too. The template selects the format, so a gpt-oss file served
  under any name has its thought and its calls read. A call that names
  its function in the role header, or on the `analysis` channel, is now
  read; the first came back without the call and the second as thought.
  Arguments stream as they arrive, spaced as the model wrote them. A turn
  returns one call, and nothing after it or after the final message.
- **Tool calls and reasoning of Ministral 3 and Mistral 5** (#885):
  `[TOOL_CALLS]name[ARGS]{...}` comes back as tool calls and
  `[THINK]...[/THINK]` as reasoning, whole and streamed, on chat
  completions, Responses and Messages; a forced `tool_choice` works too.
  Both used to arrive as text. The template selects the family, and the
  parse is held to llama.cpp's own
  ([`docs/API.md`](docs/API.md#ministral-3-and-mistral-5)).
- **Mistral 5 Nano and Flash on the CPU** (`nemochonk`; #885, #538), on
  its own engine (`frink_models::models::nemochonk`), from `frink run`,
  `frink serve` and `frink parity`: three residual streams, gated
  delta-product layers, attention under a lightning indexer, and latent
  experts. It used to be refused. Held to libllama on four synthetic
  fixtures, first token and 32-step greedy decode, with the router bias
  on the score and on the logit; experts stream bit for bit with
  resident. The `tekken-num3` pre-tokenizer its vocabulary names is
  served too. The real Nano file matches with the default
  f16 cache; Flash has not been run
  ([`docs/plans/nemochonk.md`](docs/plans/nemochonk.md)). Any `-ngl` above 0 is refused, and so is an MTP head on its
  own.
- **DeepSeek-V4 on the CPU** (`deepseek4`; #538, #406), on its own engine
  (`frink_models::models::deepseek4`), from `frink run`, `frink serve`,
  `frink verify` and `frink parity`: hyper-connection streams, the raw
  window with both kinds of compressed block and the lightning indexer,
  hash-routed and scored experts. It used to be refused. Held to libllama
  on four synthetic fixtures, first token and greedy decode, with batches
  ending anywhere inside a block; experts stream under
  `FRINK_EXPERT_CACHE_BYTES` bit for bit with resident. No real
  checkpoint has been run ([`docs/plans/deepseek4.md`](docs/plans/deepseek4.md)
  has the commands). Any `-ngl` above 0 is refused: there is no device
  path yet.
- **DeepSeek-V4.1-Flash on the CPU** (`deepseek41`; #538, #406), on the
  same engine; it used to be refused. Compressed blocks and selections
  shared between layers, the candidate selection, lagged hyper-connection
  gates and the Engram n-gram memory. The Engram table (about 393 GB in a
  converted file) is never loaded: each row a token names is read from
  disk, and the table is not counted as weights that must fit. Held to
  libllama on three synthetic fixtures, first token and greedy decode, with
  the prompt as one batch, token by token and split near its end, which are
  three different answers for this model. `frink-server` passes `-b` to it
  for that reason. No real checkpoint has been run
  ([`docs/plans/deepseek4.md`](docs/plans/deepseek4.md#a-real-file)).
- **Streamed experts stay out of core on Metal** (#406). A Metal run
  wrapped the whole mapped checkpoint in one buffer, and binding it made
  every page resident, the streamed experts' among them. Only the tensors
  the GPU reads are wrapped now: after a streamed run of a small MoE, 6
  of 1716 expert pages are in core, 1716 before. A file longer than
  Metal's `maxBufferLength` is split across buffers; it used to lose the
  mapping without a word, and every tensor was copied. A model with
  nothing streamed that fits one buffer is mapped as before. Tokens and
  logits are unchanged. Not measured, and not yet run on a model larger
  than memory.
- **`FRINK_EXPERT_GATE_AHEAD=1` works on the Metal decode** (#406), where
  it was refused: the reads it guesses run behind this layer's experts
  and the next layer's attention. Still off by default.

- **MiniCPM-V images** (#407, multimodal step 7): the `resampler` mmproj
  (MiniCPM-V 2.5, 2.6, 4.0 and 4.5, and MiniCPM-o's images) is served on
  the CPU and on Metal, from `frink run --mmproj --image`, the server's
  chat routes and the library, through `llama`, `qwen2` and `qwen3` text
  towers; `qwen3` did not decode image rows before. It used to be refused.
  An image is an overview and then slices that keep their own aspect, each
  in the markers its version takes, and every slice is 64 or 96 rows
  whatever its size. Four embedding and six decode goldens from libmtmd,
  on synthetic fixtures, cover all six versions the pin takes. On a
  real MiniCPM-V 4.0 (`Q4_K_M`), the one version run on a published file,
  the CPU gives the 48 tokens of a one-thread, native-built libmtmd on five
  images at KL 0, the encoder bit for bit. Metal parts from it within the
  first three tokens on three of them, with the text llama.cpp's own Metal
  build gives.
  MiniCPM-V 4.6 and 4.7 are other projectors, refused by name.
- **Images on the rest of the server's routes** (#407): in a Messages
  `tool_result` (they were dropped) and in a Responses
  `function_call_output` (the model was shown their JSON), and as
  `multimodal_data` on `/completion` and `/completions`, with the marker
  `/props` now reports as `media_marker` (`LLAMA_MEDIA_MARKER` sets it).
  `/v1/messages/count_tokens` counts an image's rows without encoding
  it. `/v1/completions` refuses `multimodal_data` by name, as it is not
  read there in llama-server. Every golden the chat routes are held to
  runs through these too, on the CPU and on Metal.

- **Images under continuous batching** (#407): `--mmproj` runs beside
  `--parallel` and `-cb`, as in llama-server, with the tokens of the
  private loop. It was refused at startup. The KV pool, the paged store
  and a draft model still are. A full queue refuses an image request
  before its image is encoded.
- **Images in the prefix cache** (#407): with
  `FRINK_PREFIX_CACHE_ENTRIES` set, a follow-up turn neither encodes nor
  prefills again the images the turn before it held. An image is known by
  its file's SHA-256, as in llama-server. Without the setting every turn
  still encodes them (#940). `/slots` refuses a prompt with images.
- **LLaVA 1.6 images** (#407, multimodal step 7): an `mlp` mmproj with
  `clip.vision.image_grid_pinpoints` is served on the CPU and on Metal,
  from `frink run --mmproj --image`, the server's chat routes and the
  library. It used to be refused. An image is cut into the pinpoint that
  fits it best, with an overview after the tiles, or taken whole when it
  is no larger than a tile. As at the pin and unlike the Hugging Face
  model, the overview comes last, nothing is unpadded and
  `image_newline` is not used. Four embedding and three decode goldens
  from libmtmd, on synthetic fixtures. On a real LLaVA 1.6 Mistral 7B
  (`Q3_K_M`) the CPU gives the 48 tokens of a one-thread, native-built
  libmtmd on five images at KL 0, the encoder bit for bit; Metal parts
  from it at near ties, as llama.cpp's own Metal build does.

- **InternVL images** (#407, multimodal step 7): the `internvl` mmproj
  (InternVL 2.5 and 3) is served on the CPU and on Metal, from
  `frink run --mmproj --image`, the server's chat routes and the library,
  through the `qwen2` text tower, which now decodes image rows. It used to
  be refused. An image is cut into the grid of tiles that fits it best,
  with an overview after them, or taken whole when it is no larger than a
  tile. Six embedding and four decode goldens from libmtmd, on synthetic
  fixtures. On a real InternVL3-1B (Q8_0) the CPU gives one-thread
  libllama's 48 tokens on three images, the encoder bit for bit and every
  step within KL 5.4e-12; Metal parts from it at near ties.
  The sizes over InternLM text models refuse an image by name.

- **SmolVLM images** (#407, multimodal step 7): the `idefics3` mmproj
  (SmolVLM, SmolVLM2) is served on the CPU and on Metal, from
  `frink run --mmproj --image`, the server's chat routes and the library,
  through the `llama` text tower. It used to be refused. One image may
  now be several chunks of the prompt: SmolVLM's is cut into a grid of
  tiles and an overview, each encoded alone and placed behind the markers
  libmtmd writes. A prompt whose images do not fit the context is refused
  before any image is encoded, for every projector. Six embedding and
  four decode goldens from libmtmd, on synthetic fixtures, and a real
  SmolVLM-500M run against it: the same 48 tokens on the CPU; on Metal the
  text parts at a near tie, from Q8_0 activation precision.

- **LLaVA 1.5 images** (#407, multimodal step 7): the `mlp` mmproj is
  served on the CPU and on Metal, from `frink run --mmproj --image`, the
  server's chat routes and the library, through the `llama` text tower.
  The tower (`mmproj/llava.rs`: CLIP with its class token, or a
  SigLIP-like one without, the blocks below the file's feature layer,
  the activation it names, the two-layer GELU projector, and Yi-VL's
  normed one when the file has `mm.3`) matches libmtmd's embeddings on
  the CPU (bit for bit on arm64, within 2.6e-3 of CI's x86 goldens), after the preprocessing libmtmd does (the image letterboxed
  into the square on CLIP's mean colour, bicubic). `mlp` used to be
  refused. Several stacked feature layers still are, by name. libmtmd puts the class token
  after the patches and drops the first patch, unlike the Hugging Face
  model; frink follows libmtmd. Six embedding goldens and four decode
  goldens, on synthetic fixtures: no real LLaVA file has been run.

- **Pixtral images** (#407, multimodal step 7): the `pixtral` mmproj
  (Mistral Small 3.1 and 3.2, Pixtral 12B) is served on the CPU and on
  Metal, from `frink run --mmproj --image`, the server's chat routes
  and the library, through the `mistral3` and `llama` text towers. The
  tower (`mmproj/pixtral.rs`: the patch convolution, RMS blocks with
  the SiLU-gated FFN, the 2D RoPE with interleaved frequencies, Mistral
  Small's patch merger when the file has one, the GELU projector and an
  `[IMG_BREAK]` row after each row of the image) matches libmtmd's
  embeddings on the CPU (bit for bit on arm64, within 3.7e-3 of CI's x86
  goldens), after the preprocessing libmtmd
  does (the aspect kept, each side a multiple of the merged patch by
  `std::round`, the image letterboxed into that box, bicubic). The
  decode needed no new rule: the rows at text positions, unscaled,
  causal, `[IMG_END]` after. `pixtral` used to be refused; Ministral 3
  (`mistral3` with an attention temperature) still refuses an image by
  name. Six embedding goldens and five decode goldens from libmtmd +
  libllama, one at `n_batch` 5, one with two images, one without the
  merger.

- **Expert streaming reads past the file cache, by priority, and can
  read a layer ahead** (#406), after ideas in
  [Magnitude](https://github.com/magnitudedev/magnitude). Streamed
  experts are read with `O_DIRECT` (Linux) or `F_NOCACHE` (macOS)
  instead of leaving a second copy in the page cache;
  `FRINK_EXPERT_IO=cached` keeps the old reads, and a filesystem that
  refuses falls back to them. Reads a step waits on go before
  speculative ones, which are cancelled if nobody started them.
  `FRINK_EXPERT_GATE_AHEAD=1` (off by default, CPU decode) runs the next
  streamed layer's router on this layer's residual and starts reading
  the experts it names; the real router still decides. Eviction now
  ranks by recent routing, fading every 16 tokens, where lifetime counts
  kept an early prompt's experts resident. Tokens and logits are
  unchanged at every budget. Not measured. Found on the way: on Metal
  the mapped checkpoint is made resident whole, streamed experts
  included.

- **Gemma 3 images** (#407, multimodal step 7): the `gemma3` mmproj is
  served on the CPU and on Metal, from `frink run --mmproj --image`,
  the server's chat routes and the library. The SigLIP tower
  (`mmproj/gemma3.rs`: one patch convolution, the learned table,
  LayerNorm blocks with no rotation, the 4x4 average pool, the RMS
  norm and the input projection) matches libmtmd's embeddings on the
  CPU (bit for bit on arm64, within 2e-4 of CI's x86 goldens), after
  the letterbox libmtmd draws (bilinear, centred
  on black). Its decode follows libmtmd's two Gemma rules, each a
  parameter of the one decode path rather than a copy: the rows at
  text positions, one per row and unscaled (positions follow the text
  model's rope, `mtmd.cpp:917-933`), and every image batch decoded
  with causal attention off, the sliding window still applied
  (`mtmd_decode_use_non_causal`), on the host and on Metal's
  per-layer arm. `gemma3` used to be refused. Four embedding goldens
  and four decode goldens from libmtmd + libllama, one at `n_batch` 5
  and one with two images.

- **Several images per prompt** (#407, multimodal step 8): `frink run`
  takes `--image` repeated or comma-separated, and the chat routes
  take several `image_url` / `input_image` / `image` parts in one
  request, in one message or across messages, with no limit on the
  count, as upstream. The second image used to be refused. Each image
  is decoded at the running position, which it advances by its
  longer side (`max(nx, ny)`), and the cache's position lag is the sum
  over the images, on the CPU and on Metal. The oracle dumper
  (`tools/oracle/mtmd_decode.cpp`) takes N images and prints each
  image's first position; five new libmtmd goldens (two images with
  text between, two adjacent, two adjacent of one size that libmtmd
  keeps apart, three in batches of 16 and of 5) and a tall fixture
  image, the only one where `nx` alone would place the next image
  wrongly. Metal tests for several images through the per-layer and
  fused prefill arms, the CLI and the server routes are in CI's Metal
  job.
- **Q8_0 and BF16 mmprojs** (#407): a projector written with
  `--outtype q8_0` or `--outtype bf16` loads and encodes instead of
  being refused, on the CPU and on Metal. The CPU follows ggml's forms:
  BF16 activations rounded to bf16 into `frink_core::ggml_bf16`'s
  product, Q8_0 activations quantized to Q8_0 into `dot_q8_0_q8` or,
  from two columns on aarch64, `tinyBLAS_Q0_ARM`'s cell
  (`frink_quant::ggml_q8_0_mul_mat`, new). Four libmtmd goldens over
  two new fixtures; arm64 matches them bit for bit. Metal runs the
  existing Q8_0 GEMM on the file's blocks and a new BF16 GEMM, and an
  F16 weight now stays half on the device instead of being widened to
  f32 (half the memory, the same bits). A BF16 or Q8_0 patch kernel,
  which no converter writes, is refused by name.
- **The vision encoder on Metal** (#407, multimodal step 6b): a Metal
  build encodes an image on the device, the Qwen2-VL, Qwen2.5-VL and
  Qwen3-VL towers in one command buffer, through the CPU encoder's own
  graph (`mmproj::backend::VisionOps`, no second copy). Placement is
  llama.cpp's: `--mmproj-offload` / `--no-mmproj-offload` on `frink
  run` and the server (`LLAMA_ARG_MMPROJ_OFFLOAD`), on by default,
  `-dev cpu` / `-dev none` keeping the encoder on the host and `-ngl`
  not moving it. Existing kernels run the GEMMs (half-staged, any
  width by zero padding), norms, SwiGLU, the vision M-RoPE (per-band
  divisors over 6a's position streams) and attention (`gqa_prefill`
  with a new per-query key range for Qwen2.5-VL's windows); LayerNorm,
  GELU, quick GELU and a padding cast are new. Against the libmtmd
  goldens: worst 8.5e-2 on values up to 27, mean at most 9.6e-3; the
  decode goldens still give libmtmd's tokens (worst logit 2.0e-2).
- **Image decoding on Metal** (#407, multimodal step 6a): a Metal
  build decodes through an image with `-ngl` on the CLI and the server
  instead of refusing it, and on the host with `-ngl 0`. The Metal
  bodies take an image row's four M-RoPE position streams apart from
  its KV row (`RopePositions`; the `rope_pairs` kernel reads the
  streams and the band table), and the text after an image keeps the
  lag between rows and positions (`KvCache::position_lag`). The eight
  libmtmd decode goldens give libmtmd's tokens through the Metal decode
  (worst logit 4.2e-3), and text decoding is unchanged. Qwen3-VL's
  deepstack adds stay on the host between fused runs; the vision
  encoder stays on the CPU. CUDA, ROCm and Vulkan builds still refuse
  an image, by name.
- **Image input on the server** (#407, multimodal step 5b):
  `frink-server --mmproj FILE` decodes an `image_url` part on
  `/v1/chat/completions`, an `input_image` on `/v1/responses` and an
  `image` block on `/v1/messages` through the projector, with
  llama-server's rules: `data:` URIs and raw base64, `file://` under
  `--media-path`, a marker drawn per request, the parts joined as
  `concat_content_parts` joins them. An image sent through each route
  gives libmtmd's tokens on the `qwen3vl_large` golden, and `/props`
  reports `modalities.vision`. Remote `http(s)` URLs are refused with
  the reason (frink does not fetch them), and so are a second image,
  audio, video, an image without a projector, and `--mmproj` beside
  continuous batching, the KV pool, the paged store, a draft model or
  on a GPU build. A Messages `image` block is no longer silently
  dropped: it is decoded, or refused by name.
- **Image input on the CLI** (#407, multimodal step 5a):
  `frink run --mmproj FILE --image FILE` decodes one PNG or JPEG image
  through the Qwen2-VL, Qwen2.5-VL and Qwen3-VL projectors and their
  text towers on the host CPU, with llama.cpp's flag meanings
  (`-mm`, comma-separated `--image`, `<__media__>` put in front when the
  prompt has none). The decoder (`png` and `zune-jpeg`) gives the bytes
  of libmtmd's own (Wuffs) on every fixture, held by new `rgb` goldens
  from `tools/oracle/image_rgb.c`; the CLI gives libmtmd's tokens on
  four step 4 goldens. `--audio`, `--video`, other image formats, more
  than one image and GPU builds are refused by name.

- **The llama.cpp pin moves to `752103e9`** (#841,
  `docs/plans/parity-audit-2026-12-18.md`). `aion` is served: Qwen3's
  graph under a per-layer sliding window, with a libllama golden, a
  32-step greedy decode and its chat markers' `RSTRIP`. `kolibri1` is
  `bienenelfe1` upstream now. frink follows the new name and still
  loads a `kolibri1` file. `nemochonk` is refused by name, and
  `clef2` and `cohere_asr_v2` are deferred. The `bilge` and `qwen4`
  pre-tokenizers are served.
- **`minicpm5_moe` and `ricursive` are served** (#538), each with
  libllama goldens and a 32-step greedy decode. `minicpm5_moe` gates
  the attention output with a per-element sigmoid and routes by
  sigmoid with `exp_probs_b` when the file names no gating function.
  `ricursive` projects each layer's V from a mix of its normed input
  and the scaled token embeddings (`crate::value_residual`), rotates
  only its sliding layers and clamps its SwiGLU per layer. Every throw
  in either loader is a refusal by name.
- **`clover_moe` and `ergo` are served** (#538), each with libllama
  goldens and a 32-step greedy decode. `clover_moe` is `qwen35moe`'s
  hybrid with each layer's experts as wide as its own
  `expert_feed_forward_length` entry (`crate::expert_widths`), the
  recurrent layout from a required interval or the array, and a
  literal `1e-6` on the delta net's l2 norm (`crate::gdn_l2_eps`).
  `ergo` scales the residual stream per channel
  (`ResidualForm::StreamScaled`) and norms each routed expert's output
  with its own weight row before the router weight, and the shared
  expert's with its own norm (`crate::expert_norms`). A routed model's
  ungated dense lead layer is now held to `feed_forward_length`, not to
  the experts' width. `domynedge` stays refused: it needs a second head
  width on its sliding layers, and its refusal now says so.
- **`limite` is served** (#538), with libllama goldens and a 32-step
  greedy decode. A tapped layer mixes earlier layers' inputs into its
  attention input and its residual (`crate::mudd`), gated rows of a
  value-embedding table are added to V (`crate::value_embd`), each head
  loses its projection on its own normalised V (`crate::xsa`), and the
  logits are capped by a scaled sigmoid (`crate::logit_cap`). Q and K
  can now be normed without a weight before RoPE
  (`WeightlessQkNorm::BeforeRope`), and the stream-scaled residual takes
  a `{1}` scale (`ScaleWidth::Scalar`). Every fused device stack refuses
  the model by name, so it runs on the host bodies. `ggml_l2_norm`'s
  squares are now rounded to f32 before the double sum, as ggml rounds
  them.
- **`domynedge` (Domyn Edge 4B) is served** (#538), with libllama
  goldens and a 32-step greedy decode. Its sliding layers run their own
  head width, `attention.key_length_swa` (`crate::swa_head_dims`): every
  host body, the KV caches and the loader's shape checks now read a
  layer's widths from `ModelConfig::layer_head_dims`, which is the
  model's on every other architecture. Q can now be normed without a
  weight before RoPE while K keeps its weighted norm
  (`WeightlessQkNorm::QBeforeRope`). A model whose head widths differ by
  layer stays off every fused device stack, the CUDA resident KV and the
  slot file, and the memory budget prices it at its widest layer. Every
  throw in its loader is a refusal by name.

- **The Qwen-VL text towers are served as text models** (#407,
  multimodal step 4a): `qwen2vl` (Qwen2-VL and Qwen2.5-VL) and
  `qwen3vl` (Qwen3-VL), each with libllama goldens and a 32-step greedy
  decode, text prompts only. On a text prompt llama.cpp's M-RoPE is
  NEOX except for the bands it gives the fourth position stream, which
  stay at position 0 (`crate::mrope`): none for Qwen2-VL, bands 61 and
  62 of 64 for Qwen3-VL's interleaved sections. frink folds those as an
  infinite per-band divisor. A `qwen35` / `qwen35moe` / `glm4moe` file
  whose sections put a band there is now rotated the same way, where it
  used to be rotated as plain NEOX; no real checkpoint's sections do.
  Qwen3-VL's deepstack adds are zero for a token and are not run. Every
  throw and assert upstream reaches in either loader is a refusal by
  name, and so is a `qwen35` file without `rope.dimension_sections`,
  which libllama reads as required.

### Changed

- **A tool call cut off by `max_tokens` is sent as far as it got** (#924),
  as in llama.cpp, in every call format. Its arguments end where the reply
  did, with their JSON open (`{"city":"Ro`); before, they were closed
  without the value being written, or the call was lost. Nothing of the
  call is in `content` any more. Check `finish_reason` for `length` before
  you parse them: a whole chat answer used to say `tool_calls` there, and
  now says `length` like the stream.
- **A GLM or MiniMax-M3 turn may hold several calls** (#924). frink ended
  every turn with tools at `</tool_call>`, which llama.cpp does not, so
  these kept the first call only. `parallel_tool_calls: false` still gives
  one. An argument that holds the text `</tool_call>` is no longer cut
  there in the other formats either.
- **A forced Qwen3-Coder call no longer enforces a string's `enum`**
  (#898), as in llama.cpp: `tool_choice: "required"` or a named tool uses
  the grammar of `auto`, where an argument that may be a string takes any
  text. Required arguments may come in any order, several calls may
  follow with `parallel_tool_calls`, and an argument with no declared
  type is no longer refused.
- **A JSON schema may make a grammar of at most 20,000 schemas and 16 MiB
  of rules per request** (#939). Above that the request is a 400, which
  names the tool where the schema is a tool's `parameters`. A `type` that
  lists several types is converted once for each, so a schema of 1 KB with
  16 such lists nested made 51 MB of grammar, and each further level
  doubled it. Also a 400 now: schemas more than 256 deep with their
  `$ref`s followed, a `pattern` with more than 200 groups in one another,
  and a `grammar` with more than 1,000. A tool whose schema passes the
  GBNF parser's limit of 2,000 repetitions, such as a `maxLength` of 5000,
  was a 500 and is a 400 too.
- **A token under a grammar is drawn first and checked after** (#913),
  as llama-server does it. frink used to mask the whole vocabulary
  before every draw. Now the mask runs, and the token is drawn again,
  only when the grammar refuses the first choice. **A seeded answer above
  temperature 0 can change** under `grammar`, `json_schema`,
  `json_object` or a tool call, because top-k, top-p and the other
  samplers now choose before the grammar. At temperature 0 the answer
  stays the same with the default samplers; XTC or typical-p can change
  it. `logprobs` describe the draw that gave the token, so the grammar's
  mask is in them only after a second draw. The CLI and the server share the code.
- **Slot files saved by earlier versions no longer load** (#407): save
  them again. The file format is now version 2, which names the LoRA
  adapters and scales the slot was computed under, and a restore under
  any others is refused. A version 1 file cannot say whether an adapter
  was applied, so it is refused by its version.
- **`frink -md` takes a grammar and `--logit-bias`** (#912), as
  llama-cli does: `--grammar`, `--grammar-file`, `-j` and `-l` used to be
  refused beside it. A draft is now kept when it equals the sampler's own
  draw, llama.cpp's default rule, instead of by rejection sampling. **A
  seeded `-md` answer above temperature 0 changes**: it is now the answer
  the same seed gives without `-md`. An autoregressive draft proposes its
  likeliest token, in `frink-server` too, where it was sampled before; the
  server's answers do not change. `accept_or_resample`, `DraftDist` and
  `DraftBlock` are gone from `frink-models`, and `Drafter::propose`
  returns the tokens.
- **A request with a grammar drafts** (#904): `grammar`, `json_schema`,
  `json_object`, a forced `tool_choice`, and the calls of `auto` tools, on
  the private loop and in the continuous batch, as in llama.cpp.
- **EXAONE-4 reads its window from the file at every size** (#841).
  This follows llama.cpp `752103e9`. A 64-layer file with no window
  key used to slide at a seeded 4096 and is dense now. A 30-layer
  file that declares one now slides. With a window, only the sliding
  layers rotate, at the model's base and scale (`exaone4.cpp:79-87`);
  a `rope.freq_base_swa` key is dead metadata.
- **Spark-2.5's FFN is the exact (erf) GELU** (#841). llama.cpp
  `752103e9` switched it from the tanh form. `frink_core::erf` ports
  musl's `erff`, so the CPU matches ggml's. Device kernels refuse the
  erf form by name.
- **Command-R and Cohere2 read `output.weight` when the file has one**
  (#841). They no longer refuse it. The embedding is still the
  fallback.
- **A fused `qwen35moe` file loads** (#841), as `qwen35`'s did.
- **`llama4` honours `attention.rope_pattern`, and a window of zero
  loads** (#842), as upstream does now. The attention temperature and
  the Q/K norm follow the layers the file names. A declared zero is full
  attention on every layer, with no temperature. Both were refused.
- **`/v1/messages/count_tokens` counts the BOS** (#407) on a model that
  adds one. It was one token below the `usage.input_tokens` the same
  body reported.
- **A prompt whose media markers and images differ in number is a 400**
  (#407), as in llama-server. It was a 501 on the chat routes, where a
  template that drops or repeats a message's content causes it.
- **A Responses message holding an image and a part that is neither text
  nor an image is a 400** (#407), as in llama-server. The other part
  used to be dropped.
- **A request stops when its client disconnects, whatever it is doing**
  (#407). A stream noticed only when it next sent something, so a prompt
  being prefilled, queued or having its image encoded ran on; a buffered
  request ran to its end. A resumable stream still runs on.
- **One prompt's images are encoded at a time** (#407), as in
  llama-server. Every request used to encode at once.

### Fixed

- **GLM and MiniMax-M2 string arguments keep the whitespace at their
  edges** (#924), as in llama.cpp. A file's last newline was lost.
- **A nested object or list in a Gemma 4 call is one** (#924). It came back
  as a string with Gemma's own quote marks in it.
- **A reply cut off before a tool call names its tool no longer aborts
  the server** (#930). With Qwen3-Coder, GLM-4.6/4.7, MiniMax-M2 and
  DeepSeek-V3.2 calls, a reply that ended between the call's opener and
  the end of the tool's name (`max_tokens` is enough) overflowed the
  stack. It is now no call, as in llama.cpp.
- **The prefix cache no longer answers from other weights** (#407). With
  `FRINK_PREFIX_CACHE_ENTRIES` set, a prompt asked again after
  `/admin/models/load` swapped the model, or with another `lora`, could
  reuse the KV the old weights had computed and answer wrongly with no
  error. An entry now serves only the model and LoRA scales that computed
  it, as in llama-server, and a swap empties the cache. A slot file is
  held to its LoRA adapters too, and a save no longer runs under the
  scales of a request beside it.
- **Routed experts on Metal follow ggml's rule for a short prefill**
  (#909). A prefill of fewer than 32 tokens, or over weight rows under
  64 wide, ran the GEMM that rounds weights and activations to half,
  1.8e-4 to 7.9e-4 off the exact product; it now runs `mul_mv_id` in
  f32, as llama.cpp does, within 2.2e-7. Gate, up and down are judged
  each by its own width, and a streamed layer by its whole batch, not
  by the chunk a launch holds. `Q5_0` experts gain a `mul_mm_id`. The
  speed of short MoE prefills is not measured yet.
- **A Qwen3-Coder argument that holds `</parameter>` or `</tool_call>` is
  no longer cut there** (#898). It ends at a newline, `</parameter>` and
  a newline, as in llama.cpp, and a stream sends nothing of it before. An
  argument whose schema allows a string and another type, or only names
  its values, now gets the type llama.cpp gives it: `{"enum": ["1", "2"]}`
  came back as the number 1.
- **A request of 4 KB can no longer stop the server** (#939). A
  `grammar`, a JSON schema or a tool's `parameters` could overflow the
  stack while it was read, which ends the process and every request in
  it: a property name of 4,000 characters in an object that allows other
  properties, a `pattern` or a `grammar` with 4,000 nested groups, 4,000
  `$ref`s in a chain, or 8,000 optional properties. The search for left
  recursion read a rule again each time it was named, so a `grammar` of
  716 bytes kept a thread busy for more than 40 s. Objects of many
  optional properties also convert faster: 4,000 took 2.3 s and take
  about 10 ms.
- **LFM3's tool calls are read** (#898). Its template lists the tools
  without showing a call, so frink took the format from the model's name.
- **At temperature 0 a tie goes to the first token** (#914), as in
  llama.cpp's greedy sampler and the Metal fold. frink's CPU sampler
  took the last. The server also chose by probability, not by logit, so
  two logits that differ in their last bits could tie and the smaller
  one win.
- **A drafted answer reports all its logprobs, and caches the right
  prediction** (#904). On the private loop a speculative round left out
  the logprobs of every token it committed. And when a round ended the
  answer, the prefix cache stored the logits from before the round as the
  ones after it, so a request that repeated that text exactly could start
  from the wrong token.
- **A MoE router scores and weighs its experts in ggml's order** (#918).
  On the CPU an F32 weight's product now takes the kernel ggml picks for
  its shape, and the softmax is ggml's own. The two were worth up to
  4.2e-7 in the logits of small Mixtral-shaped files; those are
  bit-exact against a native libllama now. A prompt of 2 to 31 tokens
  also runs the shared experts as one batch, as ggml does, and their gate
  is ggml's too, with Qwen2-MoE's own form of the sigmoid. Every
  LayerNorm is now `ggml_norm` to the bit. On x86 with
  AVX but no FMA, F32 and BF16 products round as ggml's do there. The
  speed of these is not measured yet.
- **Q4_K, Q5_K and Q6_K match libggml bit for bit on ARM for every row
  count and for routed experts** (#899). A weight whose rows eight does
  not divide ran frink's own order on its last rows (4 to 7 of 11 rows
  of Q4_K and Q5_K, 3 of 11 of Q6_K, off in the last bits), and a routed
  expert's full quad of tokens ran the GEMM where ggml runs the GEMV. A
  routed Q4_1 batch on an i8mm host took the two-row body, which ggml
  does not. A weight whose rows eight does not divide is no longer
  repacked, as in ggml, so it runs the row dot throughout; that speed is
  not measured yet.
- **gpt-oss and Solar Open replies no longer stop when the thought ends**
  (#934). `<|end|>` closes the thought there, and llama.cpp takes it out
  of its stop set when the vocabulary has the real turn enders. frink kept
  it, in the CLI and the server, and the server also stopped on its text.
  The rest of the stop set is now llama.cpp's too: `</s>` does not stop
  Gemma 4, PLaMo or Beam; `<|eot|>` (Muse Spark), `<|ifm|im_end|>` (K2
  Horizon), FLINT's role markers and the fill-in-the-middle pad,
  repository and file-separator tokens do stop.
- **Short Metal prefills use ggml-metal's few-row kernels** (#902). A
  batch of 4 to 16 tokens ran the GEMM that rounds weights and
  activations to half, 1.7e-4 to 5.5e-4 off the exact product, where
  llama.cpp multiplies in f32. Every kind with a few-row kernel in ggml
  is now within 3.2e-7, under ggml's rule and per-kind minimum rows, and
  a batch of 2 or 3 tokens reaches the fused stacks too. Q4_0, Q4_1 and
  Q4_K batches round the high nibbles' `d / 16` to half, as ggml's
  dequant does. The vision tower keeps its present GEMM (ADR 0009).
  The speed of short prefills is not measured yet.
- **Several calls in one Hermes block were all dropped.** `<tool_call>`
  with `{…}, {…}` inside, which llama.cpp's grammar allows, is now read
  as that many calls.
- **A tool whose `parameters` is `{}` or null takes no arguments**, as in
  llama.cpp, also under a forced `tool_choice`; it took any JSON value.
- **K-quant, Q4_1 and Q5_1 products on x86 add in ggml's order** (#895),
  and Q5_1 on ARM. The integer sums were already exact; the f32 order was
  frink's own, and the last bit it moved could turn a later int8
  activation into another step: a Q4_1 test model read WRONG against
  llama.cpp on x86, and a Q5_1 one DRIFT. Both now match with KL 0, and
  Q2_K to Q6_K are bit-identical on the prompt. x86 hosts without AVX2
  follow ggml's generic order. Not covered: Q2_K on AVX-512 and hosts
  with AVX but no AVX2, where ggml runs other kernels (ADR 0009). Q5_K and Q6_K prompts on AVX2 no longer use
  frink's own eight-row kernel, which ggml has no counterpart for, so they
  are slower than before.
- The text a model writes before its tool calls is returned in `content`
  on a whole chat completion, as llama-server returns it and as the
  stream already did. It was dropped.
- `parallel_tool_calls: false` (`disable_parallel_tool_use` on Messages)
  holds on the Responses and Messages streams. They sent every call; the
  whole answers and the chat stream sent one.
- **Streamed experts stay out of the file cache where `O_DIRECT` is
  refused (#935).** On Linux, a filesystem that refuses direct reads left
  the pages the kernel read ahead of each expert or Engram row in the
  cache, beside the copy in memory. The fallback now reads without
  read-ahead. `FRINK_EXPERT_IO=cached` keeps it.
- **A routed expert answers the same in decode and in a long prefill**
  (#885). From 32 tokens the host groups a batch by expert. There an F32
  expert took ggml's dot and in decode another one, and a token's outputs
  were added in expert-id order, not in the order it ranked them as ggml
  does. Both now follow ggml.
- **Last-bit differences from ggml on the CPU (#885).** Each is an ulp
  that an int8 activation quantizer now and then turned into a whole
  step. On ARM a Q8_0 weight whose rows four does not divide runs ggml's
  plain product, and so does every Q8_0 weight on x86 without AVX2. An
  MXFP4 or IQ4_NL weight that ggml repacks (rows in eights on
  AVX2, in fours on NEON) closes its blocks as that kernel does. Softplus
  is `log1pf(expf(x))`, and normalised expert weights are summed as
  `ggml_sum_rows` does.
- **GGUF files that current llama.cpp writes load** (#891). Its C++
  writer, and so `llama-quantize`, stores every tensor with four
  dimensions, the missing ones as 1. frink took the count literally and
  refused such a file at its first matrix ("expected 2D"). Trailing 1s
  are now dropped as ggml reads them, and more than four dimensions are
  refused by name.
- **DeepSeek-V4 prompts of 64 tokens and more follow llama.cpp's kernels**
  (#538): the tiled flash attention, with its sinks, and the generic matrix
  product for the grouped output projection, which ggml does not repack.
  Each was a last bit, but a Q8_0 or MXFP4 file rounds it to a whole int8
  step: `deepseek4_mxfp4` was 0.1 nats off in a 32-step decode from 64
  tokens. The oracle now runs these fixtures at 100 tokens too, in
  llama.cpp's default configuration.
- **DeepSeek-V4 sums its streams and indexer heads as llama.cpp does on
  x86** (#538): GCC rounds each product of those running sums where Apple
  clang fuses it, and frink fused on both. A last bit on x86 hosts only,
  which an int8 activation could turn into a whole step.
- **`frink parity` honours `FRINK_CTK` and `FRINK_CTV` on DeepSeek-V4**; it
  compared an f16 cache with whatever the reference was told to use.
- **A DFlash draft with `attention.rope_pattern` or
  `selector_softcap_after_correction` runs its own graph** (#843). Both
  keys were ignored, so the draft proposed worse tokens. The output did
  not change: the target checks every token. Drafts with attention
  biases, a per-head gate, `fc_norm`, a GELU or no QK norm were refused
  and load now.
- **Sequences on one Metal model no longer change each other's answer**
  (#875). Silent wrong answers, in four forms:
  - The device KV was one set of buffers per model. A second sequence took
    it, and the first came back to rows uploaded from host placeholders,
    all zero. In `frink serve` at its defaults an `/v1/embeddings` request
    beside a generation reached it (generations already took turns): the
    completion came back as other text, or both requests hung on a mutex
    held across a wait on the CPU pool. Each sequence now owns its
    device KV.
  - `n > 1` without a prefix cache: every choice but the first went on
    from an all-zero prompt, on the server's private loop.
  - With `FRINK_EXPERT_GATE_AHEAD=1`, a streamed MoE decode beside another
    MoE decode could go on from the other one's hidden state.
  - A prompt prefilled in chunks (`-b`, `-ub`, `FRINK_CHUNKED_PREFILL`)
    lost the rows before the chunk that outgrew the device KV. One
    sequence was enough.

  A lone sequence prefilled whole answers bit for bit as before. The
  device KV is allocated per sequence, where one set was reused.
- **`frink layer-divergence --backend metal` reads the K and V Metal
  computed.** On a model whose prefill runs fused, they stay on the
  device, and the tool pulled them into caches of another sequence, which
  receive nothing: it stopped with "holding positions with zero
  magnitude" and compared no layer.
- **Parallel-residual layers add in llama.cpp's order (#932).** Cohere2,
  Command R, GPT-NeoX, Falcon, Phi-2 and PLaMo sum the layer's input,
  attention and FFN in one of two orders, and frink used a third, so
  their last bits differed.
- **`-dev none` and `-ngl 0` run on the CPU in `frink run`** (#872). On a
  build with a GPU backend the process recorded its device before it read
  the flags, and the answer is kept for the life of the process: Q, K and
  V were projected on Metal and the attention ran on the host. Any timing
  of `frink -m ... -ngl 0` on a Metal build was not a CPU timing. `frink
  bench` had the same fault until #126 and is not affected, nor is `frink
  serve`. `quant-sensitivity`, which is CPU-only, had it too. A device
  flag that arrives after the backend was settled on another device is
  now refused by name instead of ignored.
- **`sqrtsoftplus` and hash routing normalise as ggml does**: the
  selected weights are divided by their sum clamped at 6.1e-5, for one
  expert too; they were divided by `sum + 1e-20`, and left alone with one.
  Nothing served used either.
- **Routed F32 experts take `ggml_vec_dot_f32` for every row**, as
  `ggml_mul_mat_id` does; a batch used to take the ordinary matmul's
  kernel, a last-bit difference.
- **`ggml_sum_rows` on macOS is `vDSP_sve` at every length.** Only
  multiples of four were modelled, and only eight elements measured, so
  128 were summed in another order.
- **The expert-streaming decision counts every shard.** A split GGUF was
  weighed by its first file alone, so one larger than memory could load
  resident.

- **Pure Q4_K, Q5_K, Q6_K and Q4_1 match libllama bit for bit on ARM**
  (#838). They read DRIFT under `frink parity` on Llama-3.2-1B (decode
  KL 1.2e-3 to 4.1e-3) and now read KL 0, first token and decode. The
  Kx8 NEON kernels fuse their scale multiply-adds where clang fuses
  ggml's `vmlaq_f32`; a partial quad of a prefill batch takes the GEMV
  as ggml's chunking gives it; Q8_1 activations carry ggml's `s`; Q4_1
  runs ggml's one-row and two-row ARM bodies where ggml does; and a
  prompt whose last logits alone are wanted runs the last layer's FFN
  on that row only, as llama.cpp's `inp_out_ids` gather does.
- **A continued Qwen3-Coder reply that stops inside a tool call goes on
  with that call** (#898). With an assistant message last, the grammar of
  the calls started over instead of reading what the message held, so the
  turn could end with the call half written. It now reads the continued
  text first, as llama.cpp's does.

## [0.79.0] - 2026-12-12

### Added

- **Benchmark receipts record accelerator host fallbacks** (#405). Both
  `bench` and `batched-bench` carry a `kernel_host_fallbacks` field
  sourced from the kernel registry, keeping build predictions distinct
  from dispatch observations, counting repeated lookups together and
  carrying the tensor role when the registry knows it. Intentional host
  projections are marked. Disabling the registry writes `null`, so a
  receipt can tell disabled collection from an empty result.

- **A CUDA MoE layer that falls out of the resident stack runs its
  routed experts on the device.** A routed layer that does not ride
  the stack -- shared experts, a down scale, a dense bias, a router
  that reads anything but the normed FFN input, an expert kind whose
  packing is not contiguous, a streamed expert -- used to run each
  routed expert on the host one at a time (`top_k` round trips per
  token per layer). The experts now run through the stack's own
  launches (`frink_cuda::prefill::launch_routed`): the resident
  stack's routed matvec at a decode token and grouped GEMM at a
  prefill batch, with the caller's host routing. A latent layer or a
  routed weight applied before the FFN keeps the host path, where
  the per-slot outputs are what the latent step reads. The
  `feat/cuda-moe-id` branch (a second kernel family) is closed by
  this; its branch is kept.

- **The Vulkan resident stack now applies an attention output bias
  (`wo` bias) on the device.** Prefill and decode share the existing
  per-position bias add, and the extra dispatch is counted in the
  stack budget. The regression gate requires the biased Pangu
  Embedded fixture to submit once for prefill and once per decode
  token, then compares its logits against the CPU at the same f16 KV
  dtype. On an NVIDIA GB10 (580.178.04) the maximum delta was
  `1.96e-5` across 32 steps; omitting the add failed the gate with a
  `4.63` delta and greedy divergence at the first step.

## [0.78.0] - 2026-12-06

### Added

- **`frink run` takes llama-cli's RoPE and YaRN overrides** (#404):
  `--rope-scaling`, `--rope-scale`, `--rope-freq-base`,
  `--rope-freq-scale`, `--yarn-orig-ctx`, `--yarn-ext-factor`,
  `--yarn-attn-factor`, `--yarn-beta-slow` and `--yarn-beta-fast`, with
  llama.cpp's "not set" defaults and each applied where llama.cpp's
  context applies it (`ModelConfig::from_gguf_with_rope`). Refused by
  name: a model with sliding-window layers, a scaling override over
  LongRoPE factor tensors, a draft model, the dedicated engines, a scale
  above 1, and values with no meaning. `frink parity` and the reference
  dumper read the same overrides from `FRINK_ROPE_*` / `FRINK_YARN_*`.
  Base and linear overrides are KL 0 against libllama at the pin on
  TinyLlama-1.1B and Llama-3.2-1B (BF16, CPU), YaRN ones 1.8e-5 at
  worst at the first token, while each moves libllama's own output by
  KL 3.6e-2 to 3.3 (`docs/CLI.md`, the logit half). The unaccepted llama-cli
  flags drop from 137 to 128.

- **`-m <dir>` reads SentencePiece tokenizers** (#539). A
  `tokenizer.model` becomes the converter's `_set_vocab_sentencepiece`
  vocabulary on Qwen2, Qwen3 and Llama rows: `tokenizer.ggml.model`
  `llama`, pre-tokenizer `default`, each id's piece, score and type from
  the model, `added_tokens.json` and `added_tokens_decoder` on top, and
  gguf-py's `SpecialVocab` with ids past the vocabulary skipped. The
  protobuf is read for those fields only, every length bounded by the
  bytes left, and a model the `sentencepiece` library would not load is
  refused. gguf-py's normalizer and Metaspace flags are now read from
  `tokenizer.json` on every path. On TinyLlama-1.1B-Chat-v1.0 (BF16)
  every metadata key and tensor is identical to the pin converter's
  output (29 keys, 201 tensors), and `frink parity` on it is MATCH at
  KL 0 against libllama (tokenizer, first token, 16-step decode). Still
  refused by name: a Llama byte-fallback `tokenizer.json` with no
  `tokenizer.model` (the converter asks `transformers` for that
  vocabulary, and the pin does not fix its answers) and a Tekken-only
  Mistral tokenizer.

### Changed

- **Each `crate::models` definition carries its catalog row** (#403).
  `ModelDef::profile` is the `ArchProfile` of the definition's first
  name, `ArchProfile` has `const` constructors (`new`, `gqa_norm`,
  `gqa_neox`, `dedicated`, `deferred`, `with_family`, `with_memory`,
  `with_qk_norm`), and `architecture_catalog` is a `static` built at
  compile time from the registry, the triaged generic rows and the rows
  no definition holds yet (`arch/catalog_rows.rs`), in place of the
  `OnceLock` the three section functions filled. The build fails when a
  definition's profile is named for another name or a name has two rows.
  Every row, every `resolve_profile` / `canonical_architecture` answer,
  every triage verdict and refusal text and every `ArchFacts` is
  byte-identical; the catalog lists the registry's rows first, so the
  generated `docs/manifests/architecture_manifest.md` has the same rows
  in a new order.

- **The KV pool reserves a sliding-window layer's window, not the
  whole sequence** (on #61). With `FRINK_KV_POOL_BLOCKS`, each layer
  that evicts behind its window (`FRINK_KV_WINDOW`, on by default)
  reserves `KvWindow::peak_rows`: the larger of the prompt and
  `window + slack` plus one speculative block, as llama.cpp sizes its
  SWA cache at the window plus one batch. Dense layers still reserve
  every position, and the pool's immovable refusal names the same
  reservation. Gemma-3-4B at host f32, 16-position blocks, a 512-token
  prompt and `max_tokens` 32256: 9,126,805,504 bytes reserved per
  request before, 1,771,700,224 now. Tokens are bit-identical to a run
  that keeps every row. A prompt longer than the window is still
  reserved whole, and the paged store still holds an alternating
  model's whole context.

### Fixed

- **`ggml_ssm_conv`'s window dot on x86 without FMA** (#811).
  `frink_core::ggml_f32::scalar_loop_dot` fused the products past the
  last group of four on every host, as clang on arm64 and GCC with
  `-mfma` contract `sumf += s*c`; a build without FMA contracts
  nothing, so on such a host (a Nehalem) Inkling 2's short convolution
  could differ from libggml in the last bits. The tail fuses only where
  the host has FMA, and the same rule now holds for `ggml_vec_dot_f32`'s
  leftovers. The kv_q8 harness also prints `ggml_ssm_conv` at eleven
  tap counts, so the conv is held to libggml on every ISA set, the
  SSE4.2-only one on CI's qemu Nehalem job included.
- **Benchmark receipts name the CPU and count its cores on AArch64
  Linux** (#820, thanks @njetty). `/proc/cpuinfo` there carries
  implementer and part IDs but no `model name`, `physical id` or
  `core id`, so `host_spec()` left both fields empty. When those
  fields are absent the receipt takes the distinct model names from
  `lscpu` (joined, e.g. `Cortex-A725 + Cortex-X925`) and counts
  distinct SMT sibling lists in sysfs (`core_cpus_list`, or
  `thread_siblings_list` on kernels before 5.3). A missing tool or a
  CPU without topology leaves the field unknown.

## [0.77.0] - 2026-12-04

### Added

- **frink-server takes llama-server's remaining sampling flags**
  (#404): `-s` / `--seed`, `--ignore-eos`, `-l` / `--logit-bias`,
  `--grammar`, `--grammar-file`, `-j` / `--json-schema`, `-jf` /
  `--json-schema-file`, `--adaptive-target` and `--adaptive-decay`. Each
  sets what a request that leaves its field out is served with, on every
  generation route, with upstream's rules for what replaces it: a
  request's own `logit_bias` (`null` and `{}` included) replaces the
  `-l` list; a request's grammar, JSON `response_format`, or tools in
  use replace the default grammar; `seed: -1` on `/completion` still
  draws a fresh seed. They lower to `FRINK_SAMPLING_DEFAULTS` and are
  checked at startup. `--adaptive-*` are inert, as upstream's are unless
  a chain names `adaptive_p`, which is now refused by name as an
  unimplemented sampler rather than an unknown one. Not accepted
  llama-server flags: 197 to 188.
- **A GGUF's own sampling defaults** (`general.sampling.*`) are read on
  every load and applied under the flags, as `common_init_sampler_from_model`
  does: file, then flag, then request, each key masked only by its own
  flag (`--samplers` masks the sequence, `--sampler-seq` does not, as
  upstream). Values are read through upstream's text, six decimals. A
  key frink cannot serve (Mirostat, a sequence naming a sampler frink
  lacks) refuses the checkpoint at load by name; `--mirostat 0`, now
  kept in the defaults, masks the file's Mirostat. The unused
  `RecommendedSampling` is gone.
- **`-m <dir>` reads Llama and Mistral checkpoints** (#539). Rows
  `LlamaForCausalLM` and `MistralForCausalLM` (both the converter's
  `LlamaModel`) join Qwen2 and Qwen3. The converter permutes every
  `q_proj` and `k_proj` (bias included) from rotate-half to ggml's
  interleaved RoPE pairs and generates `rope_freqs` for llama3 RoPE;
  those tensors are built once into memory and every other matrix is
  still served from the mmap. Also new, as the converter writes them:
  `llama.vocab_size`, `llama.rope.dimension_count`, `head_dim` defaulted
  to `hidden_size / num_attention_heads` as `LlamaConfig` does, Llama
  3's pre-tokenizer (`llama-bpe`, keyed on the regex and
  `ignore_merges`), gguf-py's `TemplateProcessing` parse (add-BOS,
  add-EOS, add-SEP, the EOS it may rewrite and the EOT/EOM it may add),
  `add_prefix_space`, and the never-add-BOS override for a 49152-token
  vocabulary. On Llama-3.2-1B-Instruct (BF16) every metadata key and
  every tensor is identical to the pin converter's output (31 keys, 147
  tensors), and `frink parity` on that output is MATCH at KL 0 against
  libllama (tokenizer, first token, 16-step decode). Refused by name:
  SentencePiece (`tokenizer.model`) and byte-fallback BPE vocabularies,
  RoPE scaling other than llama3, CodeLlama's 32016-token vocabulary, a
  nested `text_config`, EAGLE-3 drafts, and a `head_dim` that does not
  match `q_proj`'s rows (it would size `rope_freqs` from the config
  alone).
- **`graniteswitch` runs** (#538). `src/models/granite-switch.cpp` is
  Granite's dense body (the four scalar multipliers,
  `rope.scaling.finetuned` as the RoPE switch, a fused `attn_qkv`, the
  tied head) with a per-token LoRA adapter selection
  (`crate::adapter_switch`). An adapter activation token is embedded as
  its substitute. A router attention layer past the last block, one head
  over its own KV cache with `K = +-gain` and `V = slot` in lane 0, picks
  each token's adapter slot, and all seven projections add that slot's
  `B[slot] (A[slot] x)`. The router's cache is one more per-layer cache:
  `ModelConfig::kv_layer_count` is what every cache constructor, the
  paged stores, the KV budget and the server's pool sizing count, and
  every host body (the row body, the batched prefill, the paged bodies
  and the multi-sequence body) routes each row through it before its
  layer loop. The stacked LoRA tensors and `k2-horizon`'s value experts
  are one type, `crate::slot_bank::SlotBank`. `ModelConfig::adapter_switch`
  and `TopologyFacts::adapter_switch` are new. No fused kernel routes a
  token, so the Metal, CUDA and Vulkan stacks and the device embedding
  gathers refuse the model and `-ngl` keeps it on the host bodies; slot
  save and restore refuse it too, as the slot file holds one geometry.
  A file whose adapter token arrays miss an adapter, whose substitutes
  fall outside the vocabulary, whose counts exceed llama.cpp's bounds,
  whose head, value and rotary widths differ, or without one of its
  LoRA tensors, is refused by name. Evidence against libllama at
  `ee467158`: first-token KL 1.3e-12 and 6.0e-13 (a router at the
  default gain that routes the prompt to slots 0, 1 and 2, and a soft
  router at gain 0.5), `frink parity` MATCH with a 32-step decode on
  both, and the decode within 1.2e-5 of libllama on every body.

### Changed

- **What a client gets with no flags now depends on the GGUF.** A
  checkpoint that carries `general.sampling.temp` (Qwen3's conversion
  sets 0.6, top-k 20, top-p 0.95) is sampled at those values, with a
  fresh seed per request, when the request names none; one with no keys
  decodes greedily, as before. The baseline beneath both is unchanged.
- **`ignore_eos` bans the end-of-generation tokens** with a `-inf` bias
  on every route, as llama.cpp's request field does; before, it only
  kept generating past them.
- **`/v1/completions` without a `seed` draws a fresh one** (or takes
  `-s`), as the other routes and llama-server do; it used seed 0.
- **The chat response cache keys on the resolved temperature and the
  fixed seed** (the request's, else `-s`). A request with no
  `temperature` sampled under a default temperature was cached as if it
  were greedy.
- `frink run -l`'s parser moved to `frink_models::sampling::logit_bias_arg`,
  shared with the server, beside C's `strtol` / `strtof` readers.

### Fixed

- **`ggml_vec_dot_f32` on x86 without AVX** (#801). ggml built with
  SSE3 and no AVX runs its SSE3 body (eight registers of four unfused
  lanes over 32-element steps, folded at offsets 4, 2 and 1, two
  `hadd`s, an unfused f32 tail); `frink_core::ggml_f32::vec_dot` took
  the AVX2 form on every x86 host, fused, which an F32 product on such
  a host (Inkling 2's router, depth mix and attention over an f32
  cache) rounds differently. It now probes the host once and takes the
  SSE3 body there. The harness behind the kv_q8 vectors
  (`tools/ggml_kv_q8_vectors.c`) also prints `ggml_vec_dot_f32` at
  seventeen widths, so the dot is held to libggml on every ISA set,
  the SSE4.2-only one on CI's qemu Nehalem job included.

## [0.76.0] - 2026-12-04

### Added

- **`k2-horizon` runs** (#538). `src/models/k2-horizon.cpp` is GQA with
  distinct per-head QK norms over a plain KV cache, leading dense layers
  and routed ones after them, and three pieces no graph here had, each a
  parameter of a shared seam. Every norm, the final one too, divides the
  row into `attention.group_norm_groups` slices, each normed by its own
  RMS before one full-width weight (`NormFunction::RmsGrouped`,
  `crate::norm`); one group is the plain RMSNorm, and a count that does
  not divide `n_embd` is refused. The optional attention gate is a
  base-2 softplus, `log2(1 + 2^x)` (`GateAct::Softplus2`,
  `crate::attn_gate`). On the routed layers of a file that declares
  `attention.value_expert_count`, V is a routed sum of value experts,
  `silu(attn_v_exps[e] · x)`, weighted by `attn_v_gate` with the FFN
  experts' gating, renormalisation and scale (`crate::value_experts`);
  every host body (the row body, the batched prefill and the
  multi-sequence body) takes V through one function, and such a layer
  carries no `attn_v`. `ModelConfig::value_experts` is new. No fused
  kernel has any of the three, so the Metal, CUDA and Vulkan stacks
  refuse a layer that routes V or groups its norms and `-ngl` keeps it
  on the host bodies; a LoRA adapter naming `attn_v` on such a layer is
  refused, as llama.cpp finds no base tensor for it. The rest is rows:
  sigmoid gating from an absent or NONE `expert_gating_func`,
  `expert_weights_norm` (default false) and `expert_weights_scale` read,
  `exp_probs_b` and the gate optional. A file whose value expert counts
  fail llama.cpp's asserts, without a routed layer's value experts or
  expert width, with gating other than softmax or sigmoid, with a
  per-layer expert width that differs between routed layers, or with
  key and value widths that differ, is refused by name. Evidence: two
  fixtures against libllama at the pin (first-token KL 1.8e-13 and
  4.3e-12, max abs 1.2e-6 and 5.7e-6) and a 32-step greedy decode
  (worst 4.5e-6 on every body); `frink parity` MATCH on both, decode
  32/32; decode equals prefill within 2.9e-6. Each of 15 seams dropped
  moves the logits by 0.71 to 3.5, and two refusal fixtures fail in
  both engines.
- **`muse-spark` runs** (#538). `src/models/muse-spark.cpp` is
  `muse-glimmer`'s attention over an iSWA cache with every layer routed
  through a latent MoE, and three pieces no graph here had, each a
  parameter of a shared seam. The residual is a per-channel mix,
  `x * alpha + branch * beta`, with four learned vectors per layer
  (`ResidualForm::PerChannel`, `crate::residual_form`), taken by every
  host body's residual add. The norms around a branch come in two new
  orders and one new place (`crate::post_norm`): each attention head is
  normed with no weight before the sigmoid gate, the attention branch
  is normed with no weight after `wo`, and `post_ffw_norm` multiplies
  the FFN branch BEFORE its RMS; every host post-norm site now applies
  the architecture's form through one function, which is
  `build_norm`'s order everywhere else. The latent experts gain a norm
  on either side (`crate::moe_latent`): `ffn_pre_exp_norm` on their
  operand and `build_moe_ffn`'s `post_exp_norm` (the weight, then RMS)
  on each expert's output before its router weight, in the row and the
  batched prefill bodies alike. `post_norm_epsilon` is read, REQUIRED,
  and runs those three sites. No fused kernel has any of this, so every
  Metal, CUDA and Vulkan stack refuses the model and `-ngl` keeps it on
  the host bodies. The rest is rows: the window array with RoPE on the
  sliding layers only at a REQUIRED `rope.freq_base_swa`, unscaled;
  `expert_gating_func`, `expert_weights_norm` and `expert_weights_scale`
  read and REQUIRED, `exp_probs_b` REQUIRED; `logit_scale` and the final
  softcap REQUIRED. A file without one of the keys the graph reads with
  `get_key`, the QK norms, the gate, `post_ffw_norm`, `exp_probs_b`, the
  residual vectors or an expert norm, with a `post_attention_norm`
  tensor, with gating other than softmax or sigmoid, or with an
  attention softcap or a negative final one, is refused by name; the
  last two checks are one function with `beam` now. Evidence: two
  fixtures against libllama at the pin (first-token KL 2.1e-14 and
  2.1e-14, max abs 1.3e-6) and a 32-step greedy decode; `frink parity`
  MATCH on both, decode worst KL 6.5e-11; each of 23 seams dropped moves
  the logits by 0.13 to 4.5. The output head row now cites
  `muse-spark.cpp:34`, the line that creates it.

### Changed

- **The Vulkan stack and the CUDA prefill stack read `LayerSpec`**
  (#403, #807): the window, whether it is chunked and the RoPE each
  layer hands its launch. The test that keeps the host bodies and the
  Metal launches off the per-layer accessors now scans these files too.
  No tokens change.

- **`ExecutionPlan` is gone** (#403 step 15, #806). It, `FusedOpCaps`,
  `MemoryPlan`, `PlanGeometry`, the `Decoder::execution_plan` and
  `plan_cache` fields and `ExecutionPlan::probe_metal_caps` were built at
  every load and read by nothing, and every field the plan held is
  already on `ModelConfig` or the catalog's `ArchProfile`. Code that
  named them reads those instead. No tokens change; the
  `model_config` snapshots lose their `dec.execution_plan` line.

- **The Metal eligibility and the fused Metal launches read
  `LayerSpec` too** (#403 step 14, #803): the per-layer stack
  decision, the RoPE handed to each launch, the device attention gate
  and the decode, prefill and hybrid windows. A new test destructures
  `ModelConfig` with no `..`, so a field added later does not compile
  until somebody decides what the fused Metal launches do with it. No
  tokens change.

- **The host decode paths read one per-layer value**
  (`frink_models::layer_spec::LayerSpec`, #403 step 13, #800): the
  dense-or-MoE FFN, the sliding window and whether it is chunked, and the
  layer's RoPE, built by `ModelConfig::layer_spec(l)` from the per-layer
  accessors. The RoPE, QK-norm, attention, batched prefill and
  construction bodies read it; a test keeps them from calling the
  accessors one at a time again. No tokens change.
- **The host KV dot and flash-attention tests run on x86**
  (#786), the `q8_0` cases and the mixed `-ctk`/`-ctv` ones (#788).
  They held frink to libggml vectors captured on Apple silicon
  and ran there only. The oracle now writes the vectors itself, one
  set per ISA under `crates/frink-core/src/kv_q8/ggml_vectors/`
  (`tools/oracle/kv_q8_vectors.sh`, run by `scripts/oracle.sh`): CI's
  x86 oracle job from its AVX2 libggml and from a second libggml built
  at SSE4.2 only and run under qemu as a Nehalem, Apple silicon from
  its own build. Each host checks the set whose libggml takes its
  forms: `build + test` the AVX2 one, `test-x86-64-no-avx2` the
  generic one, and the oracle job runs them on its own image. An x86
  host with AVX but not AVX2, FMA and F16C has no oracle build and
  checks the transforms only. The softcapped case is also the C
  library's `tanhf`, which ggml and frink both call per score: the
  first x86 run failed it by 1 to 5 ulp on `build + test`, now on
  ubuntu-26.04, whose glibc has a correctly rounded `tanhf`, against
  vectors from the oracle's ubuntu-24.04 (glibc 2.39). The harness
  now prints each capped score with its libm's `tanhf`, and a host
  whose `tanhf` answers otherwise skips that case and says so; the
  oracle job and the no-AVX job, on the vectors' image, check it.
  The no-AVX set caught a real deviation, fixed under Fixed.

### Fixed

- **The one-chunk flash attention's f16 K dot on x86 without AVX**
  (#786). ggml built with SSE3 and no AVX still defines `GGML_SIMD`, so
  `ggml_vec_dot_f16_f32` widens K in 64-element chunks and dots each
  with the SSE3 `ggml_vec_dot_f32`: eight registers of four unfused
  lanes, folded at offsets 4, 2 and 1, two `hadd`s, an unfused f32
  tail. frink summed f32 products in f64 there, which left 234 of 384
  outputs of the K f16 / V q8_0 case off libggml on such a host (an
  f16 K cache takes this dot whatever the V type)
  (`frink_core::ggml_f32::vec_dot_sse3`).

## [0.75.0] - 2026-12-04

### Added

- **`beam` runs** (#538). `src/models/beam.cpp` brings three things no
  graph here had, each landed as a parameter of a shared seam:
  a residual that scales the stream as well as the branch,
  `h / sqrt(i) + r * sqrt((i - 1) / i)` (`crate::residual_form`; the
  one residual add now takes the add's layer and sublayer, so every host
  body names which add it closes); the power-form attention temperature
  `(1 + (pos + 1) / length) ^ scale` on the NoPE full layers
  (`attn_temperature::TemperatureForm::Power`, keys optional over 0.1
  and 2048); and a per-head bias on the attention gate
  (`attn_gate::GateBias`). Every fused device stack (Metal, CUDA,
  Vulkan) adds an unscaled residual, so `metal_can_serve_scaled_layers`
  keeps beam on the host bodies. A file without the gate bias, the QK
  or sandwich norms or `exp_probs_b`, with a zero temperature scale or
  length, a window array of the wrong length or with no sliding layer,
  or with an attention softcap, is refused by name. Evidence: two
  fixtures against libllama at the pin (first-token KL 1.8e-13 and
  2.7e-13, max abs 2.9e-6) and a 32-step greedy decode; `frink parity`
  MATCH on both; each of the fourteen seams moves the logits by more
  than 0.09 when dropped. The depth-scaled stream is the plain sum
  times `1 / sqrt(n)`, and only RMS norms read it, so the form shows
  only through the norm epsilon (the fixture runs at 0.25).
- **`maion-coder` runs** (#538). `src/models/maion-coder.cpp` runs its
  routed experts in a latent width: the router reads the normed FFN
  input, the experts read `ffn_latent_down` of it and their weighted
  sum goes back through `ffn_latent_up`. That is a parameter of the
  host MoE bodies now (`crate::moe_latent`, `MoeWeights::latent`), the
  row body and the batched prefill body alike, with nothing changed for
  a layer without it; `moe_latent_size` stays refused by name on every
  other architecture. No fused kernel has the projections, so every
  Metal, CUDA and Vulkan stack and the per-layer Metal MoE launches
  refuse the model, and `-ngl` keeps it on the host bodies. The rest is
  rows: the interleave step (`crate::moe_interleave`, a second row
  beside `llama4`, whose refusals now read the row's lines), the window
  array with RoPE on the sliding layers only, sandwich and QK norms,
  softmax routing with `norm_w` whatever `expert_gating_func`,
  `expert_weights_norm`, `expert_weights_scale` and
  `leading_dense_block_count` say. A file without `moe_latent_size`,
  the step, the window keys, the QK or sandwich norms or a latent
  projection, with a zero step, latent size or window, or a window
  array of the wrong length, is refused by name. Evidence: two fixtures
  against libllama at the pin (first-token KL 6.6e-14 and 7.9e-14, max
  abs 4.1e-6) and a 32-step greedy decode; `frink parity` MATCH on both;
  each of the eleven seams moves the logits by more than 0.06 when
  dropped.
- **frink-server takes llama-server's sampling flags as server-wide
  defaults** (#404): `--temp`, `--top-k`, `--top-p`, `--min-p`,
  `--top-nsigma`, `--xtc-probability`, `--xtc-threshold`, `--typical`,
  `--repeat-last-n`, `--repeat-penalty`, `--presence-penalty`,
  `--frequency-penalty`, the five `--dry-*` flags, `--dynatemp-range`,
  `--dynatemp-exp`, `--samplers`, `--sampler-seq`, `--mirostat` (only
  `0`) with `--mirostat-lr` and `--mirostat-ent`, and the seven
  `LLAMA_ARG_*` variables llama.cpp declares on them. Each sets what a
  request that leaves the field out is served with, on every generation
  route, as upstream's `params_base.sampling` does; the request's own
  field wins. They lower to the new `FRINK_SAMPLING_DEFAULTS`, and
  `/props` reports them. What llama.cpp's flags throw on is refused at
  startup, and so are `--dry-base` below 1 (ignored upstream) and a
  positive `--dynatemp-range` without a positive `--temp`. llama-server
  flags frink does not accept: 221 to 197; unread `LLAMA_ARG_*`
  variables: 120 to 113.
- **`dynatemp_range` and `dynatemp_exponent` are served on all three
  generation routes** (#404), through the `temp_ext` step `frink run`
  already runs, and echoed in `/completion`'s `generation_settings` and
  `/props`. They were a 501 on `/completion` and, on the two OpenAI
  routes, dropped without a word. A positive range over a temperature
  of 0 or below is a 501 naming the field: llama.cpp samples there and
  frink decodes greedily.
- **`logit_bias` takes llama.cpp's forms** (#404): an array of
  `[token, bias]` pairs, text keys tokenized without BOS or special
  tokens (in the object and in a pair), and `false` to ban a token.
  Entries apply in request order, one addition each, so a token named
  twice gets both shifts as upstream; before, a repeated id kept only
  its first bias. Entries upstream skips silently (a `true` bias, a
  malformed pair) are a 400.

### Changed

- **Each unaudited architecture's refusal is one line naming what is
  missing and where** (#403 step 12, #798). The `TRIAGE (...)` detail
  of the `UnauditedArchitecture` refusal used to carry the whole
  argument for its verdict, up to twenty lines; it now names the
  missing piece and the llama.cpp file and lines that decide it, with
  the same class. The full arguments, and the history of the verdicts
  that closed, are in `tests/unaudited_triage/arguments.rs`, where a
  test pins each short verdict to the source its argument reads. The
  evidence notes of every audited architecture moved from
  `capability.rs` into its `crate::models` file.

- **The architecture catalog moved to `crate::arch`** (#403 step 11,
  #797): `ArchProfile`, `ArchPath`, `ArchScope`, `DecoderFamily`,
  `MemoryKind`, `QkNormStyle`, `architecture_catalog`, `resolve_profile`,
  `resolve_architecture`, `canonical_architecture` and the triage
  (`TriageClass`, `UnauditedTriage`, `TRIAGE_PENDING`,
  `unaudited_triage`, `unaudited_refusal_detail`), split into files
  under 700 lines. `capability` re-exports every one of them, so no path
  changes for a caller. The catalog is the same rows in the same order:
  a dump of it, every triage verdict, every refusal text and the
  coverage report is byte-identical.

- **`capability::AUDITED_GENERIC_GQA` is derived from the registry**
  (#403 step 10, #794): it is `crate::models::AUDITED`, every name of
  every `crate::models` definition that states its evidence, built at
  compile time, so an architecture is audited in exactly one place. The
  names are the same, so no behaviour changes and no golden moves. The two
  emptied legacy tables are gone (`proj_bias::OUTPUT_BIAS_CREATORS` and
  the crate-private `NO_TOPK_RENORMALIZE_ARCHITECTURES`), and the
  best-effort note a softmax MoE file without `expert_weights_norm`
  gets now names `MoeFacts::no_topk_renormalize` (37 `model_config`
  snapshots regenerated for that one line).

## [0.74.0] - 2026-12-04

### Added

- **`-ctk q8_0 -ctv q8_0` on the CPU** (#535). The host K/V store
  keeps K and V as ggml's `q8_0` blocks, as llama.cpp's does,
  where it used to fall back to f16 with a note: rows rotated by
  llama.cpp's Walsh-Hadamard attention rotation (`n_rot_k` the largest
  power of two from 64 dividing the head, `n_rot_v` 64,
  `LLAMA_ATTN_ROT_DISABLE` honoured) and quantized by the host's
  `quantize_row_q8_0`; the query rotated and rounded to `q8_0`, each
  K·Q dot `ggml_vec_dot_q8_0_q8_0`, V dequantized into
  `ggml_vec_mad_f32`, the output rotated back, at every batch width as
  ggml's one-chunk flash kernel runs it. Evidence: Qwen3-1.7B Q8_0 with
  `FRINK_METAL=0 FRINK_CTK=q8_0 FRINK_CTV=q8_0` is KL 0 against
  libllama at the pin
  (first token and a 16-step decode on a 5-token prompt, first token
  and an 8-step decode on a 300-token one);
  a new 128-wide-head fixture matches libllama's q8_0-cache decode bit
  for bit over 32 steps, and the kernel matches `ggml_flash_attn_ext`
  over `q8_0` K and V. The reference dumper takes `q8_0` in
  `FRINK_CTK` and `FRINK_CTV`. A
  head that is not whole 32-element blocks is refused at load in
  llama.cpp's words; Gemma-4, Inkling 2 and slot files refuse a `q8_0`
  cache by name. CUDA's store and a host `q4_0` remain.
- **`flint` runs** (#538). `src/models/flint.cpp` is five rows on
  seams frink already served, wired in `crate::models::flint`: per-head
  QK RMS and attention sinks over an iSWA cache, the file's per-layer
  RoPE mask (`attention.rope_pattern`), the sliding layers roped with
  the model's base and scale, leading dense layers, and routed experts
  plus a shared expert with gating, `norm_w`, `w_scale` and
  `exp_probs_b` from the file. A file without `attn_sinks`, the QK
  norms or the RoPE mask, or with a scalar mask, a zero shared-expert
  count or unequal layer-0 head and rotary widths, is refused by name.
  Evidence: two fixtures against libllama at the pin (first-token KL
  3.6e-13 and 3.5e-13, max abs 2.0e-6) and a 32-step greedy decode;
  `frink parity` MATCH on both; each of the nine seams moves the
  logits by more than 0.14 when dropped.
- **`-m` takes a Hugging Face checkpoint directory** (#539, step 1 of
  the generic safetensors loader). `config.json`, safetensors weights
  (single file or sharded behind an index) and `tokenizer.json` are
  read as the GGUF the pin's `convert_hf_to_gguf.py` writes from them
  with its defaults: the same metadata, tensor names, dtypes and bytes,
  matrices served straight from the safetensors mmap. Every loader and
  engine runs unchanged, on the CLI and the server (`FRINK_MODEL_PATH`;
  a directory of any other architecture still goes to the Kimi K3
  engine there). Rows: `Qwen2ForCausalLM` and `Qwen3ForCausalLM`, BF16
  or F16. On Qwen2.5-0.5B-Instruct and Qwen3-0.6B every metadata key
  and every tensor is identical to the converter's output
  (`crates/frink-gguf/tests/hf_matches_converter.rs`), and `frink
  parity` on that output is KL 0 against libllama, first token and a
  16-step decode. Anything else (other architectures, quantized
  checkpoints, F32 or mixed matrices, RoPE scaling, SentencePiece or
  unrecognised tokenizers, rerankers, embedding models) is refused by
  name. A hostile `vocab_size` is bounded by the embedding's rows,
  which the safetensors header bounds by the file's bytes.
- **`frink run` takes llama.cpp's `--dynatemp-range`, `--dynatemp-exp`,
  `-l` / `--logit-bias`, `--mirostat`, `--mirostat-lr` and
  `--mirostat-ent`** (#404). Dynamic temperature is llama.cpp's
  `temp_ext` step, held to libllama at the pin on a table that covers
  both exponents, a range wider than the temperature, the greedy
  collapse and a single candidate (`tools/oracle/temp_ext.c`); it is
  refused with `--temp 0`, where upstream samples and frink decodes
  greedily. The logit bias is parsed with upstream's stream grammar and
  added before the penalties, where upstream's chain puts it; `nan`,
  `+inf` and hexadecimal biases are refused, and so is the bias with
  `--model-draft`. `--mirostat 0` and its two parameters are accepted,
  inert as upstream; `--mirostat 1|2` is refused by name. llama-cli
  flags frink does not accept: 144 to 138.

### Changed

- **`-ctk` sets the K cache type only, and `-ctv` / `--cache-type-v`
  the V cache type** (#788), each `f16` by default, as llama.cpp's
  `-ctk` and `-ctv` do (`common/arg.cpp`), on `frink run`,
  `frink-server` and `frink bench`. `-ctk` used to set both, so
  `-ctk q8_0` alone, which llama.cpp runs as q8_0 K over f16 V, ran a
  q8_0 V too; it now runs llama.cpp's pair, and `-ctk q8_0 -ctv q8_0`
  is the old behaviour. `FRINK_CTK` likewise means K only, and the new
  `FRINK_CTV` is `-ctv`'s variable; `frink-server` also reads
  `LLAMA_ARG_CACHE_TYPE_V`. The CPU store keeps any pair of `f32`,
  `f16` and `q8_0`: each half its own buffer, rotated only when it is
  `q8_0` (`n_rot_k`, `n_rot_v` on their own, as upstream), read by
  ggml's one-chunk flash attention at its own type (`kq_vec_dot` from
  K, `v_to_float` from V) at every batch width, and an `f32` half
  beside another type read as the `f16` llama.cpp casts it to before
  flash attention. A `q8_0` half whose heads are not whole blocks is
  refused naming that half's flag. Refused by name: a pair that
  differs on Metal (its device store keeps one type for K and V), on
  the Gemma-4 and Inkling 2 engines, on the MLA engine (in llama.cpp's
  words), and in slot files. The banner names both halves, and
  `--ctx-size auto` prices a mixed pair at its wider half. The
  reference dumper reads `FRINK_CTV`, and `tools/oracle` sets
  `FRINK_CTV=f32` beside `FRINK_CTK=f32`. Evidence: `frink parity` on
  Qwen3-1.7B Q8_0 (`FRINK_METAL=0`) is KL 0 against libllama at the
  pin for q8_0/f16 and f16/q8_0 (first token and a 16-step decode on a
  5-token prompt, first token and an 8-step decode on a 300-token
  one), and so are f32/q8_0 and q8_0/f32; f32/f16 and f16/f32 are KL 0
  at the first token and decode exactly as uniform f16 does (4.6e-7 at
  worst, uniform f16's own figure, on the 300-token prompt); the `qwen3_kv_q8_tiny` fixture matches libllama's
  32-step decode bit for bit with q8_0 K over f16 V and f16 K over
  q8_0 V; the kernel matches `ggml_flash_attn_ext` on four mixed pairs
  bit for bit. llama-cli flags frink does not accept: 138 to 137;
  llama-server's 222 to 221, and its variables 121 to 120.

- **`lfm2`, `lfm2moe`, `minimax-01`, `minimax-m2`, `nemotron_h`,
  `nemotron_h_moe`, `plamo2`, `qwen35`, `qwen35moe` and `qwen3next` each
  state their architecture in one file** (`crate::models`), the last
  audited names outside the registry (#403 step 9j, #792). No tokens
  change: every libllama golden for the ten passes unchanged, and each
  architecture's `ArchFacts`, rules included, is the one the legacy
  tables answered. Eleven tables emptied and are gone from
  `frink-models`: `shortconv::SHORTCONV_ARCHITECTURES`,
  `norm_sites::PRE_FFN_NORM_IS_POST_ATTENTION_NORM`,
  `norm_sites::OUTPUT_NORM_UNDER_EMBEDDING_NAME`,
  `norm_sites::ONE_NORM_PER_LAYER` (with `NormSites::with_function`),
  `qkv_fused::QKV_TENSOR_CREATORS`, `attn_gate::Q_INTERLEAVED_GATE_ARCHS`,
  `proj_bias::ATTN_OUT_BIAS_CREATORS`, `proj_bias::FFN_BIAS_CREATORS`,
  `capability::PER_HEAD_DISTINCT_QK_NORM` and the crate-private gating
  literal, `expert_weights_*` reader and multiplier tables; ask
  `ArchFacts::of(arch)` or the lookup function each fed
  (`shortconv::is_shortconv_architecture`, `NormSites::for_arch`,
  `qkv_fused::qkv_tensors`, `attn_gate::q_gate_interleaved`,
  `proj_bias::attn_out_presence`, `proj_bias::ffn_presence`,
  `capability::uses_per_head_distinct_qk_norm`).

- **`mamba`, `mamba2`, `jamba`, `falcon-h1`, `granitehybrid` and
  `granite-hybrid` each state their architecture in one file**
  (`crate::models`), the first half of the hybrid and recurrent graphs
  (#403 step 9i, #787). `granite-hybrid` is `granitehybrid`'s
  definition with its own reach note (`granite_hybrid::ALIAS_DEF`). No
  tokens change: every libllama golden for the six passes unchanged,
  and each architecture's `ArchFacts`, rules included, is the one the
  legacy tables answered. Four public tables emptied and are gone from
  `frink-models`: `layer_shapes::PURE_RECURRENT`,
  `mamba2::PARALLEL_WITH_ATTENTION`, `unread_tensors::UNREAD_LAYER_TENSORS`
  and `rope_finetuned::ROPE_GATED_ON_FINETUNED`; ask
  `layer_shapes::pure_recurrent_block`, `mamba2::parallel_with_attention`,
  `unread_tensors::unread_layer_tensors`, `rope_finetuned::unrotated` or
  `ArchFacts::of(arch)`.

- **`bitnet`, `gemma`, `glm4`, `glm4moe`, `hrm_text`, `internlm2`,
  `mistral3`, `nanbeige` and `phi3` each state their architecture in
  one file** (`crate::models`), the last audited dense graphs outside
  the registry (#403 step 9h, #783). `phi3`'s dropped window is its
  own `HparamRules::swa_window_override`, `hrm_text`'s gate is
  `attn_gate::HRM_TEXT`, and `nanbeige`'s reach note is
  `layer_shapes::NANBEIGE_SHAPES`. No tokens change: every libllama
  golden for the nine passes unchanged, and each architecture's
  `ArchFacts`, rules included, is the one the legacy tables answered.
  Four public tables emptied and are gone from `frink-models`:
  `sub_norms::SUB_NORM_ARCHS`, `norm_sites::NO_OUTPUT_NORM`,
  `capability::NON_PARAMETRIC_RMS_NORM` and `attn_gate::ATTN_GATE_ARCHS`;
  ask `ArchFacts::of(arch)`, `sub_norms::block_sub_norms`,
  `capability::uses_non_parametric_rms_norm` or
  `attn_gate::attn_gate_spec`.

- **`xverse`, `exaone`, `chatglm`, `openelm`, `deci`, `minicpm` and
  `smollm3` each state their architecture in one file**
  (`crates/frink-models/src/models/`), the fixture-away,
  per-layer-shape, MiniCPM and no-RoPE-layer dense graphs (#403 step
  9g, #780). `smollm3`'s every-fourth-layer RoPE gate is now its own
  `HparamRules::rope_layers`, and the `deci` and `openelm` reach notes
  are `layer_shapes::DECI_SHAPES` and `layer_shapes::OPENELM_SHAPES`.
  No tokens change: every libllama golden for the seven passes
  unchanged, and each architecture's `ArchFacts` is the one the legacy
  tables answered. Their rows are gone from `OUTPUT_HEADS`,
  `ROPE_FACTOR_GRAPHS`, `ATTN_OUT_BIAS_CREATORS`, `FFN_BIAS_CREATORS`,
  `QKV_TENSOR_CREATORS`, `PER_LAYER_SHAPE_ARCHS` and the private
  `MULTIPLIER_ARCHITECTURES`; ask
  `ArchFacts::of(arch)` or the lookup function for each.

- Continuous-batch preemption (`FRINK_CB_PREEMPT_AFTER_TICKS`) stays opt-in after a measurement on an Apple M5 Max: it gave no throughput gain, thrashed at the per-row cap and stalled ticks on re-prefill. The figures are in `docs/plans/serving-parity-audit.md` (#761).

### Fixed

- **The NEON `Q8_0` x `Q8` dot accumulated unfused.** ggml's
  `ggml_vec_dot_q8_0_q8_0` scale-accumulates with `vmlaq_n_f32`, which
  clang and gcc contract to a fused `fmla`; frink's NEON body rounded
  the product first, an ulp off libggml's on four blocks and more. It
  is fused now (#535).
- **`attention.rope_pattern` is read as llama.cpp's `get_arr` reads
  it** (#538). Frink read it as a scalar-or-array of `block_count`
  integers: a bool array (what `add_rope_pattern` writes) was refused,
  a short array was refused where llama.cpp keeps the later layers
  rotating, and a scalar was repeated over every layer where
  `granite-swa.cpp:43` ignores it. The window array and the RoPE mask
  now share one reader, `swa_layers::get_arr_layer_flags`, each with
  its own seed.
- **llama.cpp's negative values parse on `frink run`.** `--seed -1`,
  `--top-nsigma -1` and `--dry-penalty-last-n -1`, upstream's own
  documented values, were refused as an unknown flag `-1`.
- **`frink parity --decode-steps` judges each step the way it judges
  the first token** (#776). The decode half compared against the first
  `--dumper` alone, with the absolute 1e-2 KL line that the first-token
  half refuses to use for a K-quant checkpoint with one reference
  (#111). It reported Qwen3.8-27B-UD-Q4_K_M (`qwen35`) as WRONG after
  prompts of 64 tokens and more, on CPU and Metal. That was the
  instrument, not the engine. On the 5-token loop `--prompt-tokens`
  stretches, the steps that predict the loop's fourth token amplify any
  change in arithmetic. Two builds of the pinned llama.cpp (`GGML_NATIVE`
  off and on, otherwise the same) are KL 1.2e-2 apart there at a
  64-token prompt, 1.2e-1 at 128, and 6.9 at 512, where they disagree
  on the top-1. frink is 6.3e-3 from the native build at that 512 step,
  and moves by 2.0e-1 at the 64-token step between its own int8 and f32
  activations. Every step now goes through the first-token half's band
  and verdict, with every dumper that still shares frink's context. A
  further dumper runs its own greedy decode and stops counting after
  its first argmax that differs from the first dumper's. F32 and Q8_0
  checkpoints keep the 1e-2 line, so the oracle's fixture runs read as
  before. `docs/CLI.md` and `tools/build_llama_logits.sh` say how to
  build a second reference at the pin (`GGML_NATIVE=ON`). With both
  builds as references, one CPU step at a 64-token prompt still reads
  WRONG (KL 4.4e-2 against a measured 2.2e-2). Per-layer dumps of that
  row put frink closer to the oracle than the other build is through
  layer 24, and its top-1/top-2 logit gap between the two builds' gaps.
  `docs/CLI.md` records it.

## [0.73.0] - 2026-12-03

### Added

- **`frink quantize --type q4_0`, and shared-KV checkpoints quantize
  again** (#768). A Q4_0 encoder byte for byte with ggml's
  `quantize_row_q4_0_ref` (and `quantize_row_q4_0_impl` with
  `--imatrix`), and the Q4_0 mix: a Q6_K output head, Q4_0 elsewhere.
  Gemma 3n and Gemma 4 files, which 0.72.0 refused, are written as
  `llama-quantize` writes them, the unused `attn_k` / `attn_v` of the
  sharing layers in Q4_0 under every target, `--pure` included.
  Evidence: on synthetic shared-KV llama, Gemma 3n and Gemma 4
  checkpoints, every tensor's type under all seven targets matches the
  pin's `llama-quantize --dry-run` (`quantize/goldens/`), and every
  Q4_0 block matches the pin's `llama-quantize` output. `--type q4_0`
  with an imatrix on 8 or more layers refuses by name: llama.cpp writes
  the first eighth of `ffn_down` as Q4_1.

## [0.72.0] - 2026-12-03

### Added

- **The Vulkan stack runs gated delta-net layers** (#720). A dense
  Qwen3.5 layer's projections, gates, causal conv, delta rule
  (with the l2 norms of q and k), gated norm and `ssm_out` are
  dispatches of the run's one submission, on four new shaders
  (`gdn_conv`, `gdn_gates`, `gdn_delta`, `q_gate`) held to scalar
  twins and to `frink_core::gdn` on lavapipe. The recurrent state goes
  back to the host cache after each run, as the K and V rows do. The
  attention layers between them take Qwen3.5's output gate in `wq`,
  and the stack now serves a model whose layers differ in shape when
  every layer attends at the model's head counts or is a gated delta
  net. A Qwen3.5 Q8_0 fixture decodes a token in one submission where
  it took about 18, within 1.0e-4 of the CPU; the kernel registry
  records `ssm_conv`, `gated_delta_net` and `attn_q_gate` as Vulkan
  hits. Qwen3.5 MoE and Qwen3-Next stay on the host body, as every
  layer with routed experts does.

- **Preview for `html` blocks** in Studio's chat: the block renders in
  the same sandboxed frame, at most 480 px tall, with its console
  output and errors under it.

- **Studio's runnable code blocks are one card with the run bar under
  the code.** Run, Preview, Stop and Run again moved from the header to
  a bar right above the output, with a status line: a spinner while
  running, "Finished in N ms", and failures and the time limit in red.
  A block whose output is a page (HTML, or JavaScript that uses the
  DOM) gets Code / Preview tabs once it has run and switches to
  Preview. Long code folds behind Show code when the run drew a figure.
  An Expand button lifts the output (frame or figures) over the window
  without reloading the frame, so it keeps its sandbox and its state;
  Esc or Close puts it back, and Run again redraws a canvas at the new
  size. HTML has no "open in a new tab": that cannot keep the sandbox.

### Changed

- **The K-quant byte claim names its build** (#750). Q4_K, Q5_K and
  Q6_K blocks are byte-identical to Homebrew's `llama-quantize` 0.9.0
  (`ggml` 0.29.0) on a synthetic Qwen3.5. Against the pin built with
  Apple clang 21 they differ in 184, 32 and 81 of 20576 super-blocks,
  and builds of the pin differ from each other by as much: ggml's fits
  fuse `a*b + c` or not as the vectorizer decides, so the bytes are a
  property of the build. Every differing block is a near tie, within
  0.26% of the block's RMS in reconstruction error. Recorded in ADR
  0009's table and `docs/CLI.md`; `tools/oracle/kquant_block_diff.py`
  counts the blocks.

- **Studio's code runner draws.** JavaScript that used the DOM failed
  with `document is not defined`, because every run was in a Web
  Worker. JavaScript that names a page global (`document`, `window`,
  ...) now runs in a visible `sandbox="allow-scripts"` frame of its
  own under the block, with no network, and the frame is the output;
  Stop and the timeout remove it. Other JavaScript stays in the worker.

- **`plt.show()` works in Python.** Pyodide's matplotlib backend needs a
  DOM and failed with `window is not defined` in the worker. The worker
  now uses an Agg backend whose `show` sends each figure to the page as
  a PNG, shown in the output; figures left open at the end of a cell
  are shown too, and `savefig` to a buffer works.

### Fixed

- **Inkling 2 over an f32 cache follows ggml's non-flash attention**
  (#759). With `--ctk f32` the host body took frink's f32 online
  kernel, which is not what llama.cpp computes with flash attention
  off: `inkling2_loop_metal_tiny` (128-wide heads, looped) decoded
  WRONG against libllama on x86 and at KL 1.6e-5 on Apple silicon.
  The attention is now `frink_core::attention::ggml_kq`:
  `ggml_vec_dot_f32` over the cache's `n_kv` cells (padded to 256, as
  `get_n_kv` pads them, which moves where the fused body ends),
  `soft_max_ext` with the bias as the mask and the sink in its max,
  then the V product by the kernel the ubatch selects. The fixture is
  KL 0 on the first token and 32 decode steps, and its oracle row is
  `match` again. `ggml_f32::soft_max` takes groups of eight on x86
  (AVX2), as ggml does, and `v_expf` its scaled path past the normal
  range.

- **x86 Q8_0 dots and F32 leftovers follow CI's libllama** (#759). A
  Q8_0 row against Q8_0 activations on AVX2 is now
  `ggml_vec_dot_q8_0_q8_0`'s eight fused lanes closed by
  `hsum_float_8` (`frink_quant::ggml_x86_q8_0`), in the decode dot and
  the x4 GEMM alike; it used to sum each block to one integer first.
  `ggml_vec_dot_f32`'s leftovers and ggml's other scalar loops round
  as GCC builds them on the x86 oracle (groups of four unfused, the
  last `n % 4` fused), not at clang's x86 width of eight. Every oracle
  fixture is as `tools/oracle/fixtures.tsv` expects on x86 (AVX2).

- **`frink quantize` chooses the pin's type for every tensor, with
  the architecture rules `llama-quant.cpp` gained since b7650** (#750).
  The keep-list now has the pin's per-architecture blocks (`glm5-next`,
  `raon1`, `limite`, `inkling2`, `inkling2_loop`, `zaya1`,
  `hy_v4_flash`, `metis16`, `kimi-k31`, `xing4_0`, `vllm-decision2`)
  and its new entries (the Engram gate, depthwise and audio encoder
  convs), and the BERT position and token-type tables are exact names
  as upstream, not substrings. The mix gained GLM5-Next's Q8_0 floor,
  RAON1-mini's floors and source-precision MLA latents, Muse-Spark's
  Q8_0 bump, the `ffn_latent` and `attn_gate` categories, `dec.blk.N`
  layers, and `n_layer_all` as the FFN denominator (widened by
  `graniteswitch`, `nanbeige` and `inkling2_loop`). `LLM_TYPE_70B` now
  covers `apertus` (80 layers) and `jais2` (68), counts layers without
  the MTP ones, and no longer fires on an 8-expert llama. Before, each
  of these wrote a file under the mix's name with some tensors in a
  different type from `llama-quantize`'s. Evidence: the pin's
  `llama-quantize --dry-run` on 23 synthetic checkpoints, every tensor
  under all six targets (`quantize/goldens/`,
  `scripts/quant_recipe_goldens.py`).

- **Refusals where `llama-quantize` writes what frink cannot, or stops**
  (#750). A checkpoint with `attention.shared_kv_layers` (Gemma 3n,
  Gemma 4) stops by name: llama.cpp writes the unused `attn_k` /
  `attn_v` as Q4_0 under every target, `--pure` included, and frink has
  no Q4_0 encoder. A mixture-of-experts FFN tensor whose layer is past
  the block count or cannot be read from its name stops as it does
  upstream, where frink used to fall back to a counter.

## [0.71.0] - 2026-12-03

### Added

- **`frink parity` against a Metal libllama** (#714). The reference
  dumper takes `LLAMA_LOGITS_NGL`, and the report names where the
  references ran. With a CPU and a Metal dumper the WRONG line becomes
  the two llama.cpp backends' own distance, so a Metal run is judged
  against what ggml-metal computes. `docs/CLI.md` has the commands.

### Changed

- **`/v1/models` says whether thinking can be turned off** (#745). A new
  `thinking_off_switch` is `false` when the template has no switch whose
  off renders differently (Inkling 2), where `none` is only the lowest
  effort and the model may still think. A gear's
  `reasoning_effort_kwargs` no longer lists an `enable_thinking` the
  template does not read: Inkling's `none` is `reasoning_effort: "none"`
  alone, MiniMax-M3's `off` is `thinking_mode: "disabled"` alone. The
  prompts are unchanged; they already matched libllama's at the pin for
  every effort, and Frink Studio now labels such a `none` as the lowest
  effort.

- **With preemption on, a batched row's KV grows as it decodes**
  (#690). `FRINK_CB_PREEMPT_AFTER_TICKS` used to evict only for a job
  that had waited, because every row reserved `prompt + max_tokens` up
  front and never asked for another block. Now a row reserves what its
  prompt fills, on the block budget and in its paged lease, and takes a
  block as each decode step needs one; a step that cannot get one
  preempts the most recently admitted decoding rows, itself included.
  So the server runs as many rows as their KV so far fits rather than
  as many worst cases, and a fresh request on a paged store needs
  pages for its prompt, not its whole answer, before it is admitted.
  Speculative blocks take room only when it is free. A row preempted 4
  times, or on a sliding-window lease, still reserves its whole answer,
  which is what bounds the evictions. Unset, nothing changes.

- **Inkling 2 on Metal runs a request whole on the device** (#746).
  `-ngl all` used to keep only the quantized projections and the
  attention on the GPU: each matvec was its own command buffer and wait,
  each layer's attention uploaded the slot's whole f16 K/V, and the short
  convolutions, depth mix, routing, experts' dispatch and loop
  controllers ran on the host between them. An Inkling-2-Mini decode
  token waited 1169 times and uploaded `196 KiB x seq_len` of K/V. Now
  the request's state lives on the device (`frink_metal::inkling`): every
  cache slot's K/V is an f16 mirror appended in place, its four conv
  histories are device buffers, and a token, prompt tokens included, is
  one command buffer with one wait and no K/V upload. New kernels for the
  ops only this graph has (depth mix, short convolution with dynamic
  taps, clip, relative-bias table, sigmoid top-k with `exp_probs_b`,
  `situ`, controller combine); the experts run `mul_mv_id` on the merged
  gate/up plane as ggml does; the FA-vec decode kernel reads the bias as
  the relative table `[n_heads, extent + 1]` by key distance instead of
  a dense `[n_heads, seq_len]` row. The layer walk (slots, residual
  blocks, the loop's passes and banks) is one body for the host and the
  device. A token the device cannot encode hands the request's state
  back to the host body, which continues from the same cache.
  `frink verify --backend metal -n 64` matches the CPU on Inkling-2-Mini
  Q8_0 with a 5- and a 40-token prompt. Tokens per second are the
  owner's to measure (ADR 0006).
- `frink_metal::metal_waits` counts every host wait on a command buffer;
  a source scan fails on a wait that bypasses it, as for dispatches.

### Fixed

- **UNUSED and UNDEFINED tokens spell nothing** (#743). llama.cpp's
  `token_to_piece` copies text only for NORMAL, BYTE and special
  entries, so an entry typed UNUSED (or UNDEFINED, or any type its
  loader does not know) renders as empty text, with `special` on or
  off. Frink wrote the entry's text in the `/completion` and `/infill`
  prompt echo, in `/detokenize` and in generated text. The SPM, BPE,
  Unigram and WordPiece decoders now skip such ids in one place, the
  special-token table that already reads the types; an UNUSED entry
  that upstream makes special (an end-of-generation text, or Gemma-4's
  `</s>` reset to NORMAL) keeps its text. PLaMo-2 is unchanged, because
  its upstream piece ignores the type. New vocab-only fixtures
  `spm-unused-test-vocab`, `bpe-unused-test-vocab` and
  `unigram-unused-test-vocab`, with libllama goldens.

- **Unigram (T5-family) tokenization matches libllama** (#748). This was a
  silent wrong answer for every `tokenizer.ggml.model = "t5"` file: frink
  always put a `▁` in front of the input, always merged whitespace runs,
  ignored `tokenizer.ggml.precompiled_charsmap`, and matched CONTROL,
  UNKNOWN, UNDEFINED and BYTE entries. The tokenizer now follows
  `llm_tokenizer_ugm` at the pin. `add_space_prefix` and
  `remove_extra_whitespaces` come from the file (both default to off for
  UGM), each raw-text fragment is normalized on its own, and the charsmap
  is walked as upstream walks it, including the user-defined pass-through.
  Only NORMAL, USER_DEFINED and UNUSED entries are matched, by the file's
  own types. The unknown-token penalty folds NORMAL scores only, the
  unknown token is a candidate only where no entry covers the code point,
  and a run of unknown ids folds into one. The default unknown id is 2.
  A file with `tokenizer.ggml.normalizer.nfc = true`, one with no
  unknown token, or one whose charsmap indexes out of bounds is refused
  at load. Tokenization ids are now checked against libllama on
  `unigram-test-vocab`, `unigram-unused-test-vocab` and two new
  vocab-only fixtures, `unigram-prefix-test-vocab` and
  `unigram-flags-test-vocab` (flags, a charsmap and every entry type).
  The old expectations came from the `sentencepiece` library on the
  model the fixture was cut from, not from libllama on the fixture.

- **Metal answered from another request's keys when two sequences had
  the same length** (#691). The decoder's Metal KV arena is one set of
  device buffers for every sequence a model serves, and a forward
  trusted it for the caches in hand when its row count matched theirs.
  Under continuous batching equal lengths are routine: two prompts
  longer than one prefill chunk interleave their chunks round-robin,
  and the second chunk of one attended over the other's prompt; a paged
  prefix as long as the last prompt did the same. Every `KvCache` now
  has an identity, the arena records whose rows it holds, and a forward
  re-uploads it for any other sequence. `Decoder::forget_device_kv`,
  the prefix cache's workaround for the same mistake, is gone with it.
  `metal_arena_sequences` holds a prefill chunk and a decode step to
  the logits they give alone, on a GPU.

- **A preempted row recomputed by one batched prefill is checked
  against an unpreempted run on the CPU and on Metal** (#691). The
  existing preemption tests prefilled one token per chunk, so a
  recompute ran the per-token path the row's KV was written by;
  `serving/batch/tests/recompute.rs` runs each recompute as one chunk,
  on contiguous, paged and prefix-shared KV, and the Metal half is
  bit-identical with the fused attention on.

- **`reasoning_tokens` no longer charges an Inkling answer to thinking**
  (#753). Serving Inkling-2-Mini, `completion_tokens_details.reasoning_tokens`
  equalled `completion_tokens` (42 of 42) although `content` held a
  separate answer. The count located the answer by length, assuming
  the parsed content was a suffix of the raw output. Inkling's text
  block sits between markers and ends with `<|end_message|>`, so the
  suffix started inside the answer's closing marker. The count now
  replays the ids through the reasoning parser one piece at a time and
  charges each token by the parser's own state: inside a reasoning
  block (its header and closer included) or not. That works for every
  format, counts every block of a turn that thinks more than once, and
  covers the private loop, continuous batching and the dedicated
  engines through the one `reasoning_tokens::count`. llama-server
  reports no such field at the pin, so the rule is frink's own and
  `docs/API.md` states it. New fixture `inkling2_chat_tiny` (`inkling2`
  with the block markers in its vocabulary, parity MATCH against
  libllama) holds the count through `/v1/chat/completions`.

- **A CPU prefill could panic in the chunked quantized GEMM** (#714).
  When the per-thread chunk grid did not divide the activation tiles
  (9 tiles on 6 threads gives chunks of 2, the last one starting at 10),
  the kernel sliced `tiles[10..9]`. It showed up as a 35-token Q8_0
  prefill on `qwen35_q8_tiny` on an 18-thread host. Out-of-range chunks
  are now skipped, as ggml's `mul_mat` chunk loop skips them.

- **`frink quantize` picks the pin's type for `attn_qkv`, the fused
  `attn_qkv_gate` and `attn_kv_b`** (#714). At `ee467158`, llama.cpp
  files all three under the `attn_v` arm and its counter. frink still
  had b7650's flat Q5_K / Q6_K for `attn_qkv` and gave `attn_qkv_gate`
  the target's own type, so under `Q4_K_M` a Qwen3.5 file came out with
  7 tensors (split) or 3 (fused) typed differently from `llama-quantize`.
  A golden read from the pin's `llama-quantize` on a synthetic Qwen3.5,
  both layouts, now pins every tensor's type.

- **The paged-decode tests under `FRINK_GOLDEN_BACKEND=metal`** (#714).
  Six suites asserted the CPU's bit identity between paged and
  contiguous decode on every backend. On Metal the contiguous decode
  takes the device stack and the paged one the host, so all six failed
  in that mode. The comparison is now bit for bit on the CPU and at the
  backend's tolerance on a device (measured 9.5e-7 to 5.8e-3).

- **The Metal Q8_0 `qwen35` drift is ggml's own** (#714), so no kernel
  changed. llama.cpp's Metal build is as far from its CPU build on
  `qwen35_q8_tiny` (KL 7.2e-2) as frink's Metal path is, and frink's
  Metal path is KL 1.8e-6 from llama.cpp's Metal build: ggml-cpu
  quantizes a Q8_0 matmul's activations and ggml-metal does not.

## [0.70.0] - 2026-12-03

### Fixed

- **GeGLU and SwiGLU on x86_64 without AVX2** (#733). A CPU without AVX2
  and FMA (pre-Haswell, or Rosetta on Apple silicon) fell back to the libm
  forms, so its GeGLU was the tanh GELU that loses every significant bit
  for large negative gates: 5047 of 240001 samples off by more than 0.1%,
  which the vector arms exist to prevent. Such a host now runs an SSE2 arm,
  ggml's `ggml_v_expf(__m128)` with separate multiply and add, whose scalar
  tail rounds the same way, and it measures the same worst-case error as
  the NEON and AVX2 arms. The gated-activation kernels moved to
  `frink_core::matmul::gated`.
- **The Q6_Kx8 GEMM test held the generic kernel to the wrong bound**
  (#733). It allowed `1e-4` of the result against the per-block integer
  dot, which cancellation defeats: at interleave 4, the layout a host
  without AVX2 or NEON packs, one output is `-12.76` out of terms summing
  to `2.2e5` in magnitude. It now checks both layouts on every host: the
  GEMM bit for bit against ggml's generic GEMV, and against the dot within
  the `f32` summation bound derived from that magnitude sum. The kernel was
  already ggml's generic one.
- CI runs the `frink-quant` and `frink-core` unit tests on an x86_64
  without AVX2, under `qemu-x86_64 -cpu Nehalem`, since the kernels pick
  their arm at run time and `-Ctarget-cpu=x86-64` alone does not reach it.
- **CPU matmuls over BF16 weights round the activations to bf16, as
  ggml does** (#726). At the pin the BF16 type's `vec_dot_type` is
  BF16, so llama.cpp's CPU rounds a BF16 matmul's f32 activations to
  bf16 (round to nearest even) and dots them with `ggml_vec_dot_bf16`.
  Frink widened a BF16 weight to an F32 one at load and multiplied it
  against the unrounded activations, in decode and prefill, on every
  host: an unlisted numerics deviation, WRONG on a BF16 fixture
  (first-token KL 5.5e-2). A BF16 weight now loads as
  `WeightMatrix::Bf16`, whose CPU product rounds the activations and
  reduces in the host ggml's order (`frink_core::ggml_bf16`: an
  in-order f64 sum on NEON, the AVX2 body or the `tinyBLAS` cell on
  x86, never `tinyBLAS` for a routed expert). New fixture
  `inkling2_bf16_tiny`: KL 0 in `frink parity`, and bit for bit against
  libllama on Apple silicon over a 32-step decode
  (`tests/inkling2_f16_exact.rs`). F16 weights are unchanged (their
  `vec_dot_type` is F32), and so are the GPU paths.
- **`/completion` echoes the prompt llama-server echoes** (#731). The
  response's `prompt` was the request's text verbatim; upstream returns
  the prompt's ids detokenized with the specials written out. Now
  frink does too: the route tokenizes once, prefills those ids, and
  renders them through a port of `llama_detokenize(remove_special =
  false, unparse_special = true)` with the vocabulary's leading-space
  and `clean_spaces` rules (`Hello , world` on a Llama 3 vocabulary
  echoes as `<|begin_of_text|>Hello, world`). `/infill`'s echo goes
  through the same rendering, so a special written with `▁` or
  non-Latin-1 characters is no longer mangled there.
- **Gemma-4 requires `rope_freqs.weight`** (#729). llama.cpp creates it
  with flag `0` on the first full-attention layer (`gemma4.cpp:73,101-104`,
  `gemma4-assistant.cpp:45,67-69`), so libllama refuses a file with such
  a layer and no `rope_freqs.weight`. Frink loaded it and rotated the full
  layers by no factors; it now refuses it by name, through the same check
  lfm3 uses (#712). Fixture `gemma4_norope_freqs_tiny`, both-fail.
