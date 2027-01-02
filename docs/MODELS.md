# Model notes

What is special about each family Frink runs, and why others stop with an error. To
see whether a model runs, use the [list](reference/models.md).

`frink archs` prints the live list;
[`manifests/architecture_manifest.md`](manifests/architecture_manifest.md)
is the generated copy. Speed is
[`benchmarks/RESULTS.md`](../benchmarks/RESULTS.md); what the engine
can do is [`FEATURES.md`](FEATURES.md).

## What runs

"`-ngl` keeps it on the host bodies" in a row below means the attention
decodes on the CPU whatever `-ngl` says. The rows do not all say it: it
also holds for, among others, MiMo-V2, Step-3.5, BitNet, Arcee, Talkie,
Nanbeige, HRM-Text, Muse Glimmer, AFMoE, Laguna, DBRX, Deci, Granite 3,
MiniCPM, Falcon, GPT-NeoX, GPT-2, Phi-2, StarCoder and Command-R. On a
Metal build the line printed at load decides, and gives the reason
([CLI.md](CLI.md)).

| Family | Notes |
|---|---|
| Llama 3.x, TinyLlama, Mistral, Mixtral, Yi, SmolLM2, MiroThinker (`llama`); Ministral 3 (`mistral3`) | Mistral Small 3.1 and 3.2 (`mistral3`) and Pixtral 12B (`llama`) also through an image with their `pixtral` mmproj, from the CLI, the server and the library, on CPU and Metal builds: the image's rows at text positions, one each, unscaled, decoded causally as libmtmd decodes them. A `mistral3` file with `attention.temperature_scale` (Ministral 3) refuses an image by name. LLaVA 1.5 and Yi-VL (`llama`) through an image with their `mlp` mmproj, the same way, and LLaVA 1.6 (`image_grid_pinpoints`) with its image cut into tiles. SmolVLM and SmolVLM2 (`llama`) through an image, cut into tiles, with their `idefics3` mmproj, the same way; no video. MiniCPM-Llama3-V 2.5 and MiniCPM-V 4.0 (`llama`) through an image, cut into slices, with their `resampler` mmproj, the same way |
| Llama 4 Scout, Llama 4 Maverick (`llama4`) | Which layers rotate is the file's `attention.rope_pattern`, or llama.cpp's default without one. No fused device stack runs the chunked window, the attention temperature or the weightless Q/K norm, so `-ngl` keeps Scout and Maverick on the host bodies. A file that declares a window of zero has full attention on every layer and no temperature. An `attention.rope_pattern` with the wrong number of entries, or a scalar that is not a `uint32`, is refused by name |
| Qwen-1 (`qwen`), Qwen2.5 (`qwen2`), Qwen3 (`qwen3`), Qwen1.5-MoE / Qwen2-MoE (`qwen2moe`), Qwen3-MoE (`qwen3moe`) | InternVL 2.5 and 3 over Qwen2.5 (`qwen2`) through an image, cut into tiles, with their `internvl` mmproj, from the CLI, the server and the library, on CPU and Metal builds. The sizes over InternLM (`internlm2`) refuse an image by name. MiniCPM-V 2.6 and MiniCPM-o 2.6 (`qwen2`), MiniCPM-V 4.5 and MiniCPM-o 4.5 (`qwen3`) through an image, cut into slices, with their `resampler` mmproj, held on synthetic fixtures only; no audio. MiniCPM-o 4.0's mmproj is served, but its published text model was not checked |
| Qwen2-VL and Qwen2.5-VL text (`qwen2vl`), Qwen3-VL text (`qwen3vl`, and with routed experts `qwen3vlmoe`) | Text prompts from the CLI and server; through an image from the CLI (`--mmproj`, `--image`), the server (`--mmproj`, an `image_url` part) and the library (below), on CPU and Metal builds (on Metal the text tower runs on the device with `-ngl`). M-RoPE on text positions is NEOX with the bands llama.cpp gives the fourth position stream left unrotated, as libllama does (Qwen3-VL's bands 61 and 62 of 64), and Qwen3-VL's deepstack adds are zero for a token. A file without `rope.dimension_sections`, with sections ggml asserts on, rotating less than the whole head, with `n_deepstack_layers` at least the layer count, or with an `output.weight` whose rows are not the vocabulary, is refused by name, and so is a `rope.section_order` other than `tyxz`. A `qwen3vlmoe` file without experts, a router or the QK norms is refused by name |
| Qwen3.5 and Qwen3.8 dense, Qwen3.5 MoE (`qwen35`, `qwen35moe`), Qwen3-Next (`qwen3next`) | Recurrent: no prefix-cache reuse; speculates on the private loop only |
| Gemma-1, Gemma-2, Gemma-3 (`gemma`, `gemma2`, `gemma3`) | Gemma-3 also through an image with its `gemma3` mmproj, from the CLI, the server and the library, on CPU and Metal builds: the image's rows at text positions, one each, unscaled, decoded with causal attention off as libmtmd decodes them |
| Gemma-4-E2B | Dedicated engine, `gemma4` BPE tokenizer. Three fixtures hold it to libllama past its sliding window, one with a layer that reads K as V and one rotating a RoPE width narrower than its heads (`rope.dimension_count`). On Metal a prompt runs in batches of up to 512 tokens whatever the matrices are stored as, with the layers that reuse another's K/V on its last token only, and two fixtures, F32 and Q8_0, give the tokens of libllama's own Metal on prompts of 12 to 600 tokens (#1192), as does a third, in F32, whose full layers read K as V (#1198). Drafted for by its assistant, off Metal ([CLI](CLI.md#completion-flags)) |
| Gemma 3n (`gemma3n`), text only | On Gemma 4's engine, with what its graph has beside Gemma 4's: four residual streams that each layer mixes with learned weights (AltUp), a low-rank branch beside the attention (Laurel), and in the first 10 layers a feed-forward gate that is zero below a cutoff of its own. On Metal the layers run whole on Gemma 4's stacks, a prompt in batches of up to 512 tokens; unlike Gemma 4, every layer runs on every token of a batch, as in llama.cpp. Held to libllama on synthetic files: on the CPU one of 22 layers in F16, which holds K/V sharing and where the sparse gate ends, and one of 4 layers in Q8_0, which holds the integer kernels; on Metal one of 22 layers in Q8_0 and one of 4 in F16, on prompts of 12 to 600 tokens. Nothing has run on a real checkpoint. The gate has no jump at its cutoff (it is what a value exceeds the cutoff by), so a value next to it moves the answer by no more than that distance. What `gemma3n.cpp` fixes is not read from the file, as in llama.cpp: K and V in the first 20 layers alone, a logit cap of 30, and the widths of the per-layer embedding (256) and of Laurel (64). Refused by name: images and audio (`gemma3nv`, `gemma3na`), a drafter other than the n-gram types, any draft on Metal, and a file whose layers 18 and 19 are not a sliding one and a full one, on which llama.cpp aborts |
| Phi-2 / Phi-1.5 (`phi2`), Phi-3 / Phi-4-mini (`phi3`), Phi-3.5-MoE (`phimoe`) | |
| OLMo (`olmo`), OLMo-2 / Olmo-3 (`olmo2`), OLMoE (`olmoe`), SmolLM3 (`smollm3`) | |
| ChatGLM (`chatglm`), GLM-4-0414 / Z1 / OCR (`glm4`), GLM-4.5 / 4.5-Air / 4.6 (`glm4moe`) | A vision tower's `rope.dimension_sections` is refused by name on `glm4`, served on `glm4moe` |
| DeepSeek-V2 / V3, Mistral-Large-3, PLM (`deepseek2`, `mistral4`, `plm`) | MLA engine, both tensor forms, YaRN as real exports declare it. Any other scaling type is refused by name. MoE routing is llama.cpp's `build_moe_ffn`: `exp_probs_b` on the gated scores, group-limited selection when the file declares `expert_group_count` (DeepSeek-V3 / R1: 8 groups, 4 kept), and renormalisation only when `expert_weights_norm` is true (absent is false, as on a DeepSeek-V2 export) |
| MiniCPM3 (`minicpm3`) | The MLA engine again: Q is always low-rank, the embedding, each branch and the stream before the head are scaled by literals (12, `1.4 / sqrt(n_layer)`, `256 / n_embd`), RoPE pairs channels the NEOX way, and LongRoPE's factor pair is picked by the run's context. Held to libllama for 32 greedy steps with the short and the long factors, on synthetic files. Under Metal the products of a quantized file run on the device one at a time; the attention, the norms and the cache stay on the CPU, as for every model of this engine. A file without `attention.q_lora_rank`, with fewer KV heads than heads, with experts or with a RoPE scaling that rescales is refused by name |
| Baichuan 7B and 13B (`baichuan`), InternLM2 (`internlm2`), XVERSE (`xverse`), Orion-14B (`orion`), MiniCPM (`minicpm`), Hunyuan dense (`hunyuan-dense`), ERNIE-4.5 (`ernie4_5`), Seed-OSS (`seed_oss`), EXAONE-3 (`exaone`), openPangu-Embedded (`pangu-embedded`) | openPangu-Embedded is a decoder, not an embedding model; its `rope_freqs.weight` is loaded and not applied, as llama.cpp does. Baichuan-13B runs on ALiBi, picked by its 40-layer depth. An ERNIE-4.5 `attn_output.bias` is loaded and not added, as llama.cpp does |
| DeepSeek-V1 (`deepseek`), dots.llm1 (`dots1`), Ling (`bailingmoe`, `bailingmoe2`), Hunyuan-MoE (`hunyuan-moe`), ERNIE-4.5-MoE (`ernie4_5-moe`), DBRX (`dbrx`), Arctic (`arctic`), Grok-1 / Grok-2 (`grok`) | An ERNIE-4.5-MoE file whose experts interleave with dense layers is refused by name, as llama.cpp's own loader cannot load one; its `attn_output.bias` is loaded and not added, as llama.cpp does. A Ling or DeepSeek-V1 file without `expert_shared_count`, a Ling-2.0 one without `expert_gating_func`, or one routing to zero experts is refused by name, as llama.cpp refuses it |
| AFMoE (`afmoe`), Laguna (`laguna`), SmallThinker (`smallthinker`), MiMo-V2 (`mimo2`), Step-3.5 (`step35`), MiniMax-M2 (`minimax-m2`), MiniMax-Text-01 (`minimax-01`) | |
| Command-R, Aya-23 (`command-r`), Command-R7B / Command-A (`cohere2`), Cohere2 MoE (`cohere2moe`) | Command-R+ (64 layers) is refused: it needs a per-head QK LayerNorm |
| EXAONE-4 (`exaone4`), EXAONE-MoE (`exaone-moe`) | |
| Granite 3 (`granite`, `granitemoe`, `granite-moe`), Granite 4.1 (`granite_swa`), Granite 4.0 hybrid (`granitehybrid`, `granite-hybrid`) | Granite 4.0 hybrid is recurrent: no prefix-cache reuse; speculates on the private loop only |
| Nemotron-4 (`nemotron`), Nemotron-H and Nemotron-3 Nano dense (`nemotron_h`), Nemotron-3 Nano 30B-A3B (`nemotron_h_moe`) | The hybrids are recurrent. Nemotron-3 Super's `moe_latent_size` is refused by name, and so is the `domyn-small` pre-tokenizer |
| Jamba (`jamba`), Mamba and FalconMamba (`mamba`), Mamba-2 (`mamba2`), Falcon-H1 (`falcon-h1`), PLaMo-2 (`plamo2`) | Recurrent. A Falcon-H1 `rope_freqs.weight` is loaded and not applied, as llama.cpp does |
| PLaMo (`plamo`), PLaMo-3 (`plamo3`) | |
| LFM2 (`lfm2`), LFM2-MoE (`lfm2moe`) | A file declaring `attention.sliding_window` is refused by name, and so is an LFM2-d1 decision head (`decision.block_count`) |
| gpt-oss (`gpt-oss`) | Runs in CUDA's resident stack and in Metal's MoE decode stack and prefill stack, with its sinks, biases, sliding window and clamped SwiGLU on the device (#627) |
| GPT-2 (`gpt2`), GPT-NeoX / Pythia (`gptneox`), StarCoder (`starcoder`), StarCoder2 (`starcoder2`), CodeShell (`codeshell`), Jais-2 (`jais2`), Falcon (`falcon`), StableLM (`stablelm`) | StableLM-2-12B is refused: it needs a per-head QK LayerNorm. A CodeShell file without `output.weight` is refused by name; one without `token_embd.weight` embeds through `output.weight`, as llama.cpp does. A GPT-2 `output.bias` is optional and added to the logits when present, as llama.cpp adds it |
| BLOOM (`bloom`), MPT (`mpt`), Refact (`refact`), Jais (`jais`) | ALiBi in place of RoPE |
| BitNet (`bitnet`), Apertus (`apertus`), Mellum (`mellum`), Nanbeige (`nanbeige`), Talkie (`talkie`), Arcee (`arcee`), Deci (`deci`), OpenELM (`openelm`), Maincoder (`maincoder`) | An Apertus file without `output.weight`, `attn_q_norm.weight` or `attn_k_norm.weight` is refused by name, as llama.cpp refuses it. An Apertus `apertus.vocab_size_out` narrower than the vocabulary sizes `output.weight` and pads the logits back to the vocabulary with `-FLT_MAX`, as llama.cpp does; a wider one, or a head of any other row count, is refused by name |
| Spark-2.5 (`spark2_5`), Maple-20B (`maple`), `muse-glimmer`, DFM Mimir (`hrm_text`) | |
| Inkling 2, Inkling-2-Mini (`inkling2`, `inkling2_loop`) | Dedicated engine on the CPU and Metal: relative attention with no RoPE, a short convolution on K, V and both sublayer outputs, attention over depth for the residual, `situ` experts, and for the loop a core run `loop.count` times under low-rank controllers. Three fixtures match libllama on the first token and a 32-step decode, the Q8_0 one bit for bit with an f16 cache and a binding window. The device run's fixture (`inkling2_loop_metal_tiny`, 128-wide heads, looped) is KL 0 on the first token and a 32-step decode both with the default f16 cache and in the oracle's f32-cache, flash-attention-off configuration, where the attention is ggml's non-flash graph over the cache's padded `n_kv` ([#759](https://github.com/antonellof/frink/issues/759)). Inkling-2-Mini Q8_0 is bit for bit against libllama on the CPU (first token and a 16-step decode at KL 0, Apple silicon, [#693](https://github.com/antonellof/frink/issues/693)). On Metal (`-ngl all`) a request runs whole on the device ([#746](https://github.com/antonellof/frink/issues/746)): its K/V (f16) and conv state stay resident and every batch, a decode token or up to 512 tokens of a prompt, is one command buffer with one wait, the projections, short convolutions, depth mix, relative-bias attention, routing, `situ` experts (`mul_mv_id`, or `mul_mm_id` from 32 tokens on), loop controllers and the head all on the GPU; before, a decode token of Inkling-2-Mini waited 1169 times and uploaded every slot's K/V. A prompt's products take the kernels ggml-metal gives that batch, the attention's included, and `inkling2_loop_wide_tiny` gives the tokens of libllama's own Metal on prompts of 12 to 600 tokens ([#1191](https://github.com/antonellof/frink/issues/1191)). From 17 tokens on, a batch also needs a transposed copy of the widest layer's V and the scores of 32 queries, both sized by the keys in use; the next decode token gives them back. A file the device run cannot take (a head width other than 128, 256 or 512, an f32 `--ctk`, experts not in one mapped plane, other than 2, 4, 6, 8 or 10 experts a token where the routed GEMM would run) runs on the host body, and the kernel registry names why. `frink serve` loads it too, one request at a time from a fresh state as the other dedicated engines. A build without Metal refuses `-ngl` other than 0, in `frink run` and `frink serve` alike, and `-dev` naming CUDA, ROCm or Vulkan is refused everywhere |
| DeepSeek-V4 (`deepseek4`) | Dedicated engine on the CPU and Metal: four hyper-connection residual streams, a sliding window plus compressed blocks of the history (all of the 128-token blocks, or the top-k of the 4-token ones by a lightning indexer), hash-routed first layers. F32, Q8_0 and MXFP4 fixtures match libllama on the first token and the greedy decode, past both kinds of block. Experts stream under `FRINK_EXPERT_CACHE_BYTES`, bit for bit with resident, on the CPU. On Metal (`-ngl all`) a request runs on the device, with its experts resident or streamed through a slab the CPU shares, and gives the tokens of libllama's Metal build on the fixtures in batches of up to 8; a wider batch rounds as that build does. An f32 `--ctk`, or an expert cache below one expert, with `-ngl` is refused. One real file (155 GB, MXFP4 and Q8_0) has run with streamed experts: 48 greedy tokens from a 10-token prompt were llama.cpp's on the CPU and on Metal, and on Metal the most likely token was too at 18 lengths of a 624-token prompt; 160 tokens written after it differ in one word, a near-tie ([`plans/deepseek4.md`](plans/deepseek4.md#on-a-real-file)). Text only, MTP blocks skipped, one request at a time |
| DeepSeek-V4.1 (`deepseek41`) | The DeepSeek-V4 engine, on the CPU: blocks of one or two tokens shared between layers, a candidate selection, and the Engram n-gram memory, whose table stays on disk and is read row by row. F32, Q8_0 and MXFP4 fixtures match libllama on the first token and the greedy decode. Experts stream under `FRINK_EXPERT_CACHE_BYTES`, bit for bit with resident. **No real checkpoint has been run**; what one needs and the commands are in [`plans/deepseek4.md`](plans/deepseek4.md#a-real-file). Any `-ngl` above 0 is refused; the other limits are DeepSeek-V4's |
| Mistral 5 Nano and Flash (`nemochonk`) | Dedicated engine on the CPU: three residual streams, gated delta-product recurrent layers beside multi-query attention under a lightning indexer, latent experts with a soft-bounded squared ReLU. F32 and MXFP4 fixtures match libllama on the first token and a 32-step greedy decode, below and far past the indexer's top-k, with the router bias on the score and on the logit. Experts stream under `FRINK_EXPERT_CACHE_BYTES`, bit for bit with resident. The real Nano MXFP4 file matches libllama with the default f16 cache, at KL 0 on a short prompt; past the indexer's top-k it is 1.1e-4 nats off, from tied choices, and with an f32 cache it drifts (both ADR 0009). Flash has not been run ([`plans/nemochonk.md`](plans/nemochonk.md#on-the-real-nano-file)). Text only, the MTP block skipped, any `-ngl` above 0 refused, one request at a time |
| Qwen4-35B-A3B, Qwen3.8-Flash-Next (`qwen4exp`) | Dedicated engine on the CPU and Metal: Qwen3.5's gated delta net and full attention under gated residual streams, block-sparse attention (QSA), an n-gram table that stays on disk and is read row by row, and routed experts. F32 and Q8_0 fixtures match libllama on the first token and a 32-step greedy decode, below and far past the indexer's budget. Experts stream under `FRINK_EXPERT_CACHE_BYTES`, bit for bit with resident, on the CPU. On Metal (`-ngl all`) a request runs whole on the device, a prompt batch or a token in one command buffer with one wait, and gives libllama's tokens on the F32 fixtures; an f32 `--ctk` or streamed experts with `-ngl` is refused. The Q4_K_M file of Qwen4-35B-A3B runs, as near to llama.cpp as its own backends are to each other on Metal and a little further on the CPU ([numbers](plans/qwen4exp.md#a-real-file)); FP8 weights are refused ([`plans/qwen4exp.md`](plans/qwen4exp.md)). `--mtp` drafts with its MTP block, on the CPU and Metal. Images through its `qwen3vl_merger` mmproj, from the CLI and the server, on both, held to libmtmd on fixtures. One request at a time |
| GLM-5.3-Flash (`glm5-next`) | Dedicated engine on the CPU and Metal: Kimi's delta attention and latent attention without a rotation over the blocks an indexer keeps, on DeepSeek-V4's four residual streams and routed experts. F32 and Q8_0 fixtures match libllama on the first token and a 32-step greedy decode, below and far past the indexer's budget. Experts stream under `FRINK_EXPERT_CACHE_BYTES`, bit for bit with resident, on the CPU. On Metal (`-ngl all`) a request runs whole on the device, a prompt batch or a token in one command buffer with one wait, and gives libllama's tokens on the fixtures in batches of up to 8; a wider batch rounds as libllama's Metal build does. An f32 `--ctk` or streamed experts with `-ngl` is refused. **No real checkpoint has been run** ([`plans/glm5-next.md`](plans/glm5-next.md)). Text only, the MTP block skipped, one request at a time |
| LFM3 (`lfm3`), Bienenelfe-1 (`bienenelfe1`, formerly `kolibri1`) | Bienenelfe-1's router ranks `logits + exp_probs_b` before the sigmoid (`bienenelfe1.cpp:138`); under Metal its biased routing runs on the host. llama.cpp `752103e9` renamed the architecture and still loads a `kolibri1` file (`llama-arch.cpp:194-195`); so does frink |
| Aion (`aion`) | Qwen3's graph with a per-layer sliding window: the window, one flag per layer and the sliding layers' RoPE base are all required, and the sliding layers rotate with YaRN off, so a file declaring a RoPE scaling is refused by name. Its ten chat markers drop the whitespace after them (`RSTRIP`), as libllama's do |
| Flint (`flint`) | Which layers rotate is the file's `attention.rope_pattern`, read as llama.cpp's `get_arr` reads it. A file without `attn_sinks`, the QK norms or `attention.rope_pattern`, or with `expert_shared_count = 0` (llama.cpp runs the shared expert anyway), is refused by name |
| Beam (`beam`) | Every branch rejoins the stream as `h / sqrt(i) + r * sqrt((i - 1) / i)` (`crate::residual_form`), the NoPE full layers take the power-form attention temperature `(1 + (pos + 1) / length) ^ scale`, and the attention gate carries a per-head bias. The fused Metal, CUDA and Vulkan stacks add an unscaled residual, so `-ngl` keeps it on the host bodies. A file without the gate bias, the QK or sandwich norms or `exp_probs_b`, with a zero temperature scale or length, a window array of the wrong length or with no sliding layer, or with an attention softcap, is refused by name |
| ZAYA1 (`zaya1`) | Dedicated engine on the CPU and whole on Metal, text only; nothing has run on a real checkpoint. Queries and keys pass two causal convolutions, one of the two value heads is the token before's, and a router with a state from layer to layer gives each token one expert, or none where its skip class is strictly above the best (the selection bias counts for that class too). It matches libllama on synthetic files, a first token and a 32-step decode over an f32 and an f16 cache, whole, in pieces and one token at a time, and bit for bit on the Q8_0 one. On Metal (`-ngl all`) a prompt batch or a token is one launch through every layer that the host waits for once. Held to libllama's own Metal on an F16 file and a Q8_0 one, with tensor units and without, prompts of 12, 20, 40 and 600 tokens. Its router's sort, which ggml-metal does not fuse after a softmax and a bias, keeps equal scores in the order of ggml-metal's argsort. Experts stream under `FRINK_EXPERT_CACHE_BYTES` on the CPU, answering as resident ones do. What cannot run whole on Metal, streamed experts or a cache that is not f16, is refused with `-ngl` above 0, and without the flag runs on the CPU and says why; CUDA and Vulkan are refused by name. A sequence carries convolution rows that no row cache holds, so it is never shared, saved or taken back: the server refuses `n` > 1, slots, the prefix cache, the KV pool, paged KV, the batcher and drafts by name. Any count but 2 K/V heads of one width, 1 expert a token and 2 convolution taps is refused as in llama.cpp, and so is a declared RoPE scaling. llama.cpp has no built-in chat template for it, so the file's own Jinja one is used ([#1212](https://github.com/antonellof/frink/issues/1212)) |
| Metis 1.6 (`metis16`) | Dedicated engine on the CPU and whole on Metal, text only; nothing has run on a real checkpoint. The stored layers, Mamba-2 or attention without positions, run for several passes over the same weights, mixed between residual streams by a table a pass. Each token writes what its attention layers and the end of each pass left into a memory of its own, every layer reads that memory, and the router takes features of it beside its input. It matches libllama on synthetic files, a first token and a 32-step decode over an f32 and an f16 cache, whole, in pieces and one token at a time, and bit for bit on the Q8_0 one. On Metal (`-ngl all`) a prompt batch or a token is one launch through every pass that the host waits for once. Held to libllama's own Metal on an F16 file and a Q8_0 one, with tensor units and without, prompts of 12, 20, 40 and 600 tokens. Its experts are the best of the logits plus a bias, equal ones in the order of ggml-metal's argsort. Experts stream under `FRINK_EXPERT_CACHE_BYTES` on the CPU, answering as resident ones do. What cannot run whole on Metal, streamed experts or a cache that is not f16, is refused with `-ngl` above 0, and without the flag runs on the CPU and says why; CUDA and Vulkan are refused by name. A sequence has K and V rows or Mamba-2's two states for every layer of every pass, so it is never shared, saved or taken back: the server refuses `n` > 1, slots, the prefix cache, the KV pool, paged KV, the batcher and drafts by name. A layer count the passes do not divide, a layout that differs from pass to pass and a file without an attention layer are refused as in llama.cpp; so are, here only, a used-expert count that varies by layer, keys and values of two widths, a stream, pass or memory table that is not F32, and folded weights (`prism.hadamard`) ([#1212](https://github.com/antonellof/frink/issues/1212)) |
| RWKV-7 (`rwkv7`, `arwkv7`) | Dedicated engine on the CPU and whole on Metal; nothing has run on a real checkpoint. No attention and no K/V cache: a layer keeps a matrix a head and the last token's normed row (`rwkv7` keeps two), a state that does not grow with the history. `arwkv7` has the same time mix between RMS norms and a SiLU-gated FFN, and may come without its gate, its group norm or both. Both match libllama on synthetic files, a first token and a 32-step decode, whole, in pieces and one token at a time, and on a Q8_0 one. RWKV's own tokenizer (`tokenizer.ggml.model` = `rwkv`, the longest token of bytes) gives `llama_tokenize`'s ids over a list of texts. The state is never shared, saved or taken back: the server refuses `n` > 1, slots, the prefix cache, the KV pool, paged KV, the batcher and drafts by name. On Metal (`-ngl all`) a prompt batch or a token is one launch through every layer that the host waits for once, and the state stays on the device. Held to libllama's own Metal on an F16 file and a Q8_0 one of each, with tensor units and without, prompts of 12, 20, 40 and 600 tokens and two of them in pieces. A head size other than 64, which ggml-metal's kernel has built in and does not check, is refused with `-ngl` above 0, and without the flag runs on the CPU and says why; CUDA and Vulkan are refused by name. Refused at load, here only: a head size that is not a multiple of 64, where llama.cpp's kernel reads past the head; a file without its norm epsilon; a gate with five mixes; folded weights (`prism.hadamard`); a vocabulary where a byte starts a token and is none itself, on which llama.cpp loops for ever; and one where a byte starts no token and no unknown token is named. |
| RWKV-6 (`rwkv6`, `rwkv6qwen2`) | RWKV-7's engine with the time mix of its own, on the CPU and whole on Metal; nothing has run on a real checkpoint. Each of five mixes with the token before has a low-rank term of the token itself. `rwkv6` has a receptance in its channel mix and may halve the stream every few layers, and a file whose five mixes are still five tensors runs too. `rwkv6qwen2` has a gated linear attention in the place of the recurrence, between `arwkv7`'s norms and FFN, and may have fewer heads of keys and values than heads, biases on the two and the receptance, and one on the last norm. Both match libllama on synthetic files, a first token and a 32-step decode, whole, in pieces and one token at a time, and on a Q8_0 one. The state is as closed as RWKV-7's. On Metal (`-ngl all`) a prompt batch or a token is one launch through every layer that the host waits for once. Held to libllama's own Metal as RWKV-7 is, but for `rwkv6qwen2` that is a mixed run: ggml-metal has no kernel for the gated linear attention, so llama.cpp computes that one step of each layer on the CPU and the rest on the GPU, and Frink computes it on the GPU too. A head size other than 64, the one that ggml-metal's `rwkv6` kernel and Frink's gated linear attention have, is refused with `-ngl` above 0, and without the flag runs on the CPU and says why; CUDA and Vulkan are refused by name ([#1242](https://github.com/antonellof/frink/issues/1242)). Refused at load: a file without its norm epsilon, for which llama.cpp has no default; heads of keys and values that do not divide the heads, or any but one a head on `rwkv6`; an `rwkv6qwen2` layer with `time_mix_first`, on which llama.cpp reads a norm it has not loaded; a `time_mix_w2` that is not F32, which the converter and `llama-quantize` never write; and folded weights (`prism.hadamard`) |
| Quark (`quark`) | Runs on the CPU and whole on Metal, text only; nothing has run on a real checkpoint. The sliding layers mix a short convolution with their attention per channel, every layer after the first adds the first layer's values of the same token through a gate (`crate::value_anchor`), and the feed-forward is `relu(gate)^2 * up`. It matches libllama on synthetic files, a first token and a 32-step decode over an f32 and an f16 cache, whole, in pieces and one token at a time, past the window. On Metal a prompt batch of two rows or more, or a token, is one launch through every layer that the host waits for once, or it stays on the host: the first layer's values live as long as one launch, so a layer the device cannot take, or a head in a batch, keeps the whole of it there. Held to libllama's own Metal on an F16 file and a Q8_0 one, with tensor units and without, prompts of 12, 20, 40 and 600 tokens. Open: several sequences in one batch run on the host, and so does a prompt over a cache that is not f16. The CUDA and Vulkan stacks have none of its parts and keep it on the host bodies. The convolution's state is a recurrent one: no prefix cache, no shared pages and no slots. A file without the QK norms, with attention sinks on a global layer or without them on a sliding one, with `rope_freqs.weight` and no global layer, or with a declared RoPE scaling type is refused by name |
| PaddleOCR-VL (`paddleocr`), DeepSeek-OCR (`deepseek2-ocr`) and CogVLM (`cogvlm`), text only | On the CPU and on Metal; nothing has run on a real checkpoint, and `--mmproj` is refused by the projector's name until the image halves are here (#1254). PaddleOCR-VL is ERNIE 4.5 under M-RoPE. DeepSeek-OCR is DeepSeek V1's attention and experts, rotated as NEOX at 10000; a file with another base is refused. On Metal its routed layers choose and sum their experts on the CPU, as every layer with a shared expert does. CogVLM rotates at 10000 too and reads neither the base nor the factors in its file; every layer must carry the second set of projections for image rows, which a text leaves unread. libllama answers a CogVLM prompt with its first row's logits unless every row is asked for; Frink answers with the last ([ADR 0009](adr/0009-numerics-follow-ggml.md)). Held to libllama on synthetic files (`tests/ocr_text_graphs.rs`, `tests/ocr_text_int_dot.rs`, `tests/ocr_text_metal.rs`) |
| Maion-Coder (`maion-coder`) | The routed experts run in `moe_latent_size` between `ffn_latent_down` and `ffn_latent_up` while the router reads the full width (`crate::moe_latent`), on every `interleave_moe_layer_step`-th layer; routing is softmax with `norm_w` whatever the file's routing keys say. No fused kernel has the two projections, so `-ngl` keeps it on the host bodies. A file without `moe_latent_size`, the interleave step, the QK or sandwich norms or a latent projection, with a zero step, latent size or window, or with a window array of the wrong length, is refused by name |
| Muse-Spark (`muse-spark`) | Every branch rejoins the stream as `x * alpha + branch * beta`, two learned vectors per site (`crate::residual_form`). Each attention head is normed with no weight before the sigmoid gate, the attention branch is normed with no weight after `wo`, and the FFN branch is multiplied by `post_ffw_norm` before its norm (`crate::post_norm`), those two at the file's `post_norm_epsilon`. Every layer routes through a latent MoE (`crate::moe_latent`) whose operand is normed by `ffn_pre_exp_norm` and whose every expert output is multiplied by `ffn_post_exp_norm` and normed before its router weight. No fused kernel has any of these, so `-ngl` keeps it on the host bodies. A file without one of the keys `muse-spark.cpp:4-17` reads with `get_key`, the QK norms, the gate, `post_ffw_norm`, `exp_probs_b`, the residual vectors or the expert norms, with a `post_attention_norm` tensor, with gating other than softmax or sigmoid, or with an attention softcap, is refused by name |
| K2 Horizon (`k2-horizon`) | Every norm, the final one too, divides the row into `attention.group_norm_groups` slices, each normed by its own RMS (`crate::norm`). The optional attention gate is a base-2 softplus, `log2(1 + 2^x)` (`crate::attn_gate`). On the routed layers of a file that declares `attention.value_expert_count`, V is a routed sum of value experts, `silu(attn_v_exps[e] · x)` weighted by a router that shares the FFN experts' gating, renormalisation and scale (`crate::value_experts`). No fused kernel has any of these, so `-ngl` keeps a model that groups its norms or routes V on the host bodies. A file whose group count does not divide `n_embd`, whose value expert counts fail llama.cpp's asserts, without a routed layer's value experts or expert width, with gating other than softmax or sigmoid, or with a per-layer expert width that differs between routed layers, is refused by name |
| Granite Switch (`graniteswitch`) | An adapter activation token is embedded as its substitute. A router attention layer past the last block, with its own KV cache, picks each token's adapter slot, and every one of the seven projections adds that slot's LoRA delta `B[slot] (A[slot] x)` (`crate::adapter_switch`). The router's cache is one more per-layer cache, one head wide, in every KV store; slot save and restore refuse the model, since the slot file holds one geometry. No fused kernel routes a token, so `-ngl` keeps the model on the host bodies. A file whose adapter token arrays miss an adapter, whose substitutes fall outside the vocabulary, whose head, value and rotary widths differ, or without one of its LoRA tensors, is refused by name |
| HY V3 (`hy_v3`) | A text model. No key says which layers are dense: a layer is when the file has no `ffn_gate_inp` for it, as for Jamba, so any set of them may be. The router's bias is `blk.N.exp_probs_b`, with no `.bias` suffix; the suffixed name is refused, as libllama refuses it. Routing is sigmoid when the file has no `expert_gating_func`, and the shared expert has its own width. A NextN block at the end of the file is skipped, and refused as a drafter |
| GroveMoE (`grovemoe`) | Two banks of experts behind one router. Every group of `experts_per_group` ordinary experts shares one chunk expert, of its own width, which reads the same input under the same weight; the chunk sum is scaled by `expert_group_scale` and added (`crate::chunk_experts`). On Metal both banks run on the GPU and the CPU routes between them: the fused stacks hold one bank, so they decline the model, on Metal, CUDA and Vulkan alike. The chunk experts stay in memory when the others are streamed. llama.cpp's CPU at the pin gives other answers where it repacks the experts (seen with Q8_0 on ARM): its repacked product has room for one row per token and expert, and two experts of a group send two to their chunk expert. With repacking off it agrees with frink exactly. A file without `experts_per_group`, `expert_group_scale` or the QK norms, or whose groups do not divide the experts, is refused by name |
| MiniCPM5 MoE (`minicpm5_moe`) | A per-element sigmoid gate, projected from the normed attention input by its own `attn_gate` tensor, multiplies the attention output before `wo`. Routing is sigmoid when the file has no `expert_gating_func` (the converter writes none), with `exp_probs_b`, `expert_weights_norm` and `expert_weights_scale`, after `leading_dense_block_count` dense layers and with a shared expert. A file without one of the keys `minicpm5-moe.cpp:8-13` reads with `get_key`, without the gate, or without a routed layer's `exp_probs_b` or shared expert, or whose key and value widths differ, is refused by name |
| Ricursive (`ricursive`) | Each layer's V is projected from `x0 + (attn_norm(h) - x0) * sigmoid(lambda)`, `x0` the scaled token embeddings and `lambda` the layer's `attn_vres_lambda` (`crate::value_residual`); Q, K and the optional sigmoid gate read the normed input. RoPE runs on the sliding layers only, at `rope.freq_base_swa` when the file has it; the full layers are NoPE. The per-layer `swiglu_clamp` clamps the gate before the SiLU where it is above zero. No fused kernel reads the embeddings into V, so `-ngl` keeps a file with the lambdas on the host bodies. A file without the window or with a zero one, without the QK or sandwich norms, with a window array of the wrong length or no sliding layer, a `rope_pattern` that is not the sliding layers, a gate or lambda on some layers only, a negative, non-finite or positive but at most `1e-6` clamp, or unequal key and value widths, is refused by name |
| Clover MoE (`clover_moe`) | `qwen35moe`'s gated-delta-net hybrid with each layer's experts as wide as its own `expert_feed_forward_length` entry (`crate::expert_widths`). The recurrent layers come from `attention.recurrent_layers`, else from `full_attention_interval`, which is required then. The shared expert is optional, and the l2 norm on Q and K takes a literal `1e-6` (`crate::gdn_l2_eps`); the device delta-net bodies take the model's epsilon, so they decline such a layer. No fused device stack takes an expert width per layer, so `-ngl` keeps a file whose widths differ off the fused stacks; a per-layer launch reads its own layer's matrices. A file with neither layout key, a layout with no full or no recurrent layer, unequal key and value widths, an expert tensor at another width than its layer's entry, or a recurrent layer without its four split projections, is refused by name |
| Ergo (`ergo`) | Every branch rejoins the stream as `branch + x * scale`, one learned vector per site (`crate::residual_form`). Each routed expert's output is normed and then multiplied by its own row of `ffn_post_exp_norm` before its router weight, and the shared expert's output by `ffn_post_shexp_norm` (`crate::expert_norms`). The FFN is ungated ReLU-squared everywhere, the expert width is per layer, routing is sigmoid when the file names no gating function, with `exp_probs_b`, and the full layers are NoPE. Exactly one shared expert runs on every routed layer whatever `expert_shared_count` says, as upstream. No fused device kernel has the scaled stream or the expert norms, so `-ngl` keeps it on the host bodies. A file without the window, `leading_dense_block_count` or any other key `ergo.cpp:4-20` reads as required, with a dense lead longer than the model, or without a routed layer's `exp_probs_b`, shared expert or either expert norm, is refused by name |
| Limite (`limite`) | On a layer `mudd.tap_indices` taps, the attention input and the residual are each a per-token mix of earlier layers' inputs, weighted by a small GELU MLP of the layer's own input (`crate::mudd`; `ggml_dsv4_hc_pre` for four taps, `ggml_mul` and `ggml_sum_rows` otherwise). A second token table, `value_embd`, adds its row to V on a layer with `attn_ve_gate`, each KV head's slice scaled by its own sigmoid gate (`crate::value_embd`). On a layer with `attn_xsa_alpha`, each head's output loses `alpha` times its projection on the token's own normalised V (`crate::xsa`). The logits are capped as `a * sigmoid((x + b) / c)` from `final_logit_sigmoid_capping` (`crate::logit_cap`). Every norm is weightless RMS, the embedding's and the per-head QK norm before RoPE included; both residual adds scale the stream by a learned `{1}` tensor; the optional per-head sigmoid gate multiplies the attention output before `wo`; RoPE runs on the sliding layers only. No fused device stack keeps the earlier layers' inputs or spells the cap, so `-ngl` keeps it on the host bodies. A file without the window, `attention.scale` or the RMS epsilon, with a zero window or `attention.scale`, a negative `attention.xsa_epsilon`, unequal key and value widths, a tap past its own layer, more taps than the 512-entry table, a malformed cap array, or a tapped layer without its MUDD tensors, is refused by name |
| Domyn Edge 4B (`domynedge`) | The sliding layers run their own head width, `attention.key_length_swa`, while the full layers run `attention.key_length` (`crate::swa_head_dims`): the Q/K/V and `wo` shapes, the K norm, RoPE's head, `1/sqrt(head)` and each layer's KV cache rows are the layer's own, and `head_count_kv` may differ by layer. Q is normed per head with no weight and K with its `attn_k_norm`, both before RoPE; the post-attention and post-FFN norms sit before each residual add. RoPE (NEOX) runs on the layers `attention.rope_pattern` marks, `rope.dimension_count_swa` wide on a sliding layer and `rope.dimension_count` on a full one, every layer at the model's base. Every fused device stack, the CUDA resident KV and the slot file hold one head width, so `-ngl` keeps a file whose widths differ on the host bodies, and `--fit` prices every layer at the widest layer's width. A file without the window, `rope.dimension_count_swa`, the RMS epsilon or either pattern array, with a pattern that is not an array, a zero window, a sliding rotary wider than the sliding head, a rotating full layer whose rotary is wider than its head, unequal key and value widths on either kind of layer, a `head_count` or `feed_forward_length` that differs by layer, a zero `head_count_kv` entry, an `attn_q_norm` tensor, or without a layer's `attn_k_norm` or post norms, is refused by name |
| Ternary-Bonsai-2-27B (PrismML) | Verified on the real checkpoint on CPU and Metal. `PTQ1_0` has kernels on every backend and `Q2_0` on the CPU and Metal ([`KERNELS.md`](KERNELS.md)); `PQ2_0`, which llama.cpp does not have, is recognised, not executed |
| BERT (`bert`), nomic-bert (`nomic-bert`), nomic-embed-text-v2-moe (`nomic-bert-moe`), ModernBERT (`modern-bert`), jina-bert-v2 (`jina-bert-v2`), jina-bert-v3 (`jina-bert-v3`), NeoBERT (`neo-bert`), EuroBERT (`eurobert`) | Encoders, for `/v1/embeddings`. A cross-encoder with a rank head answers `/v1/rerank`; `/v1/score` takes either. The vocabulary may be WordPiece, Unigram (XLM-RoBERTa) or BPE. On Metal the products of the weight matrices run on the GPU, and the attention on the CPU. `modern-bert` and `nomic-bert-moe` are held to libllama on synthetic files; no real checkpoint has been run |
| Llama as an embedding model (`llama-embed`, llama-embed-nemotron) | Llama's layers with no output head, for `/v1/embeddings`; it generates nothing, in llama.cpp either. Each token sees the whole text or only what is before it, as `attention.causal` says, and the rows are pooled by the file's `pooling_type`. It keeps no cache, so `-ctk` and `-ctv` do not apply. On Metal its matrix products and attention run on the GPU, the layers one at a time |
| EmbeddingGemma (`gemma-embedding`) | Gemma 3's layers with no output head, for `/v1/embeddings`. Every token sees the whole text, and on a sliding layer the tokens within half the window on either side. The rows are pooled by the file's `pooling_type` and then go through `dense_2` and `dense_3` where the file has them; a file whose dense layers end at another width than the model's is refused. On Metal its matrix products and attention run on the GPU, the layers one at a time. Held to libllama on synthetic files; no real checkpoint has been run |
| EmbeddingGemma 2 (`gemma-embedding2`), text only | Gemma 4's layers under the same mask, with per-layer inputs made from the token embedding alone, and an output matrix that gives each row `embedding_length_out` values before the pooling. On Metal the products of the weight matrices run on the GPU and the attention on the CPU. Held to libllama on synthetic files; no real checkpoint has been run |
| Dream (`dream`) and LLaDA (`llada`), masked diffusion | Qwen2's and Llama's layers where every token sees the whole text, and no next token to give: only [`frink diffusion`](CLI.md#masked-diffusion-frink-diffusion) runs them, on the CPU. The tensors llama.cpp loads and never reads (`output.bias` of a Dream file; `rope_freqs` and the output and FFN biases of a LLaDA one) are left out here too. Every row of a pass is within libllama's own spread, and whole runs give `diffusion.cpp`'s tokens, on synthetic files; no real checkpoint was compared. `llada-moe` and `rnd1` are refused by name (#1261) |
| T5 and Flan-T5 (`t5`) | An encoder and a decoder with cross-attention, on `frink -m`: the prompt goes to the encoder and the answer starts from the file's `decoder_start_token_id`, or its BOS. The server refuses it, since llama-server never runs the encoder over text. The attentions, the norms and the activations are computed on the CPU; on Metal only the products of the weight matrices go to the GPU. A file with more decoder than encoder layers is refused, as libllama cannot make a context for it. Held to libllama on synthetic files (`tests/t5_graphs.rs`); no published file has run |
| T5's encoder alone (`t5encoder`) | For `/v1/embeddings`. As in llama.cpp, a token does not see the ones after it unless the file sets `t5encoder.attention.causal` to false, which the converter does not do: the vectors of a converted file are llama-server's and not the original model's |

Every architecture in `capability::AUDITED_GENERIC_GQA` runs on the
shared decoder, each backed by a benchmark row, a pinned logit
comparison against real `libllama`, or a fixture. The list is derived
from the `crate::models` definitions that state that evidence. The GGUF architecture
string of each is in brackets above, and every one of them appears
there. Gemma-4, Gemma 3n,
Inkling 2, DeepSeek-V4 and V4.1, Mistral 5, Qwen4, GLM-5.3-Flash, ZAYA1, Metis 1.6, RWKV-6 and RWKV-7, GLM-5.2, GLM-5.4, Kimi Linear, Kimi K3 (GGUF), Kimi K3.1, Ling 3.0, Raon-1 mini, Xing 4.0, Hy4, Hy4 Flash, MiniMax-M3, DeepSeek-V3.2, dots3-note, Mistral Large 4, the MLA rows and the encoders run on engines of their own and are
counted separately. `frink archs` is the authoritative list.

## What does not run

| | |
|---|---|
| MiniMax-M3 (`minimax-m3`), text only | Runs on the CPU and whole on Metal. Nothing has run on a real checkpoint. Each K/V head of a layer chooses the blocks of the history it reads (MiniMax Sparse Attention), and every feed-forward has gpt-oss's activation. F32 files, and a Q8_0 one, match libllama on the first token and a 32-step greedy decode, with prompts far past the blocks it keeps. As in llama.cpp the choice needs flash attention: with `--flash-attn off` every layer reads the whole history, and a line says so (that run is the CPU's alone, over an f32 cache, as for every model). The experts stay memory-mapped, without the expert cache, as for the other models of this engine. The cache is f16 or f32 ([`plans/mla-dsa.md`](plans/mla-dsa.md#minimax-m3)). Refused by name: images (`minimax_m3`), a draft model, and a file whose `indexer.top_k` is below its `indexer.local_blocks` ([#1212](https://github.com/antonellof/frink/issues/1212)) |
| Kimi K3 (`kimi-k3`) | A GGUF runs on the CPU and whole on Metal (`-ngl all`), but nothing has run on a real checkpoint. It is Kimi Linear with attention over the residual, routed experts in a latent of their own and SiTU activations. F32 files, and one with the MXFP4 and BF16 the converter writes, match libllama on the first token and a 32-step greedy decode. The cache is f16 or f32 ([`plans/mla-dsa.md`](plans/mla-dsa.md#kimi-k3)). A Hugging Face directory goes another way: `frink run-kimi` and the server read it with an older loader that is not held to llama.cpp ([#1159](https://github.com/antonellof/frink/issues/1159)) |
| Kimi K3.1 (`kimi-k31`) | Runs on the CPU and whole on Metal (`-ngl all`), but nothing has run on a real checkpoint. It is Kimi K3 with an indexer on the latent attention, so a token reads only the positions that score highest. F32 files, and one with the MXFP4 and BF16 the converter writes, match libllama on the first token and a 32-step greedy decode. The cache is f16 or f32 ([`plans/mla-dsa.md`](plans/mla-dsa.md#kimi-k31)). A Hugging Face directory is refused by name: convert it to a GGUF first |
| Ling 3.0 (`bailingmoe3`, text) | Runs on the CPU and whole on Metal (`-ngl all`), but nothing has run on a real checkpoint. Most layers are Kimi's delta attention, the others latent attention with a rotation. F32 files, and a Q8_0 one, match libllama on the first token and a 32-step greedy decode. The cache is f16 or f32 ([`plans/mla-dsa.md`](plans/mla-dsa.md#ling-30)). Refused by name: the vision variant, and drafting with the file's MTP blocks |
| Raon-1 mini (`raon1`) | Runs on the CPU and whole on Metal (`-ngl all`), but nothing has run on a real checkpoint. It is Kimi K3 without attention over the residual, with several residual streams mixed around every block instead. F32 files, and a Q8_0 one, match libllama on the first token and a 32-step greedy decode. The cache is f16 or f32 ([`plans/mla-dsa.md`](plans/mla-dsa.md#raon-1-mini)) |
| Xing 4.0 (`xing4_0`) | Runs on the CPU and whole on Metal (`-ngl all`), but nothing has run on a real checkpoint. It is DeepSeek-V3's latent attention and experts over DeepSeek-V4's four residual streams, whose mix it reads the other way round. F32 files, and a Q8_0 one, match libllama on the first token and a 32-step greedy decode. The MTP block is skipped, and drafting with it is not there yet ([#1159](https://github.com/antonellof/frink/issues/1159)). The cache is f16 or f32 ([`plans/mla-dsa.md`](plans/mla-dsa.md#xing-40)) |
| Hy4 (`hy_v4`) | Runs on the CPU and whole on Metal (`-ngl all`), but nothing has run on a real checkpoint. It is GLM-5.2's latent attention with an indexer, with attention sinks and a sigmoid a channel, on residual streams that never mix. F32 files, and a Q8_0 one, match libllama on the first token and a 32-step greedy decode, with prompts far past the indexer's top-k. The MTP block is skipped: the converter does not write it. The cache is f16 or f32 ([`plans/mla-dsa.md`](plans/mla-dsa.md#hy4)) |
| Hy4 Flash (`hy_v4_flash`) | Text only: an image, which llama.cpp runs, is refused by name ([#1159](https://github.com/antonellof/frink/issues/1159)). On the CPU and whole on Metal (`-ngl all`), but nothing has run on a real checkpoint. The Engram n-gram memory runs in both places; its table stays on disk and is read row by row. It is Hy4 with two kinds of layer: one reads a sliding window, the other an indexer that chooses blocks of positions. F32 files, and a Q8_0 one, match libllama on the first token and a 32-step greedy decode, with prompts far past the window and the indexer's top-k. A file converted from a checkpoint with images answers the same for text. The MTP block is skipped. The cache is f16 or f32 ([`plans/mla-dsa.md`](plans/mla-dsa.md#hy4-flash)) |
| DeepSeek-V3.2 (`deepseek32`) | Runs on the CPU and whole on Metal (`-ngl all`), but nothing has run on a real checkpoint (685B). The engine is GLM-5.2's, with YaRN and an indexer on every layer. It matches libllama on converter-shaped synthetic files, a first token and a 32-step decode on both, with prompts far past the indexer's top-k. The MTP block is skipped. The cache is f16 or f32 ([`plans/mla-dsa.md`](plans/mla-dsa.md)) |
| dots3-note (`dots3note`) | Text only: llama.cpp also runs its images and audio, and Frink does not yet ([#1152](https://github.com/antonellof/frink/issues/1152)). On the CPU and whole on Metal (`-ngl all`), but nothing has run on a real checkpoint (288B). The engine is GLM-5.2's, with layers that read a sliding window beside those with an indexer. It matches libllama on converter-shaped synthetic files, a first token and a 32-step decode on both, with prompts far past the window and the indexer's top-k. The MTP block is skipped. The cache is f16 or f32 ([`plans/mla-dsa.md`](plans/mla-dsa.md)) |
| Mistral Large 4 (`mistral-large4`) | Runs on the CPU and whole on Metal (`-ngl all`), but nothing has run on a real checkpoint. The engine is GLM-5.2's, with layers that rotate nothing or read an earlier layer's rows, a gain a head that grows with the position, and learned rotation divisors. It matches libllama on converter-shaped synthetic files, a first token and a 32-step decode on both, with prompts far past the indexer's top-k. Its DSpark draft is refused. The cache is f16 or f32 ([`plans/mla-dsa.md`](plans/mla-dsa.md)) |
| GLM-5.2 (`glm-dsa`) | Runs on the CPU and whole on Metal (`-ngl all`), but nothing has run on a real checkpoint (744B). Its attention is shared with GLM-5.3-Flash ([`plans/mla-dsa.md`](plans/mla-dsa.md)). It matches libllama on converter-shaped synthetic files, a first token and a 32-step decode on both, with prompts far past the indexer's top-k. The cache is f16 or f32; `q8_0`, which llama.cpp takes, is refused. A file without the `_mla` head widths, with YaRN, or whose first layer is a shared indexer layer is refused by name |
| Kimi Linear (`kimi-linear`) | Runs on the CPU and whole on Metal (`-ngl all`), but nothing has run on a real checkpoint (48B). Most layers are Kimi's delta attention, with a state that does not grow; the others are GLM-5.2's latent attention without an indexer or a rotation. F32 and Q8_0 files shaped like the converter's match libllama on the first token and a 32-step greedy decode. The cache is f16 or f32. A file with `attn_qkv`, `attn_kv_b` or a query latent is refused by name ([`plans/mla-dsa.md`](plans/mla-dsa.md)) |
| GLM-5.4 (`glm-loop`) | Runs on the CPU and whole on Metal (`-ngl all`), but nothing has run on a real checkpoint. The engine is GLM-5.2's, with a range of layers run twice: the second time each reads its own rows through a window beside what it read the first time, and a learned gate says how far each pass counts. On the CPU it matches libllama on converter-shaped synthetic files, a first token and a 32-step decode, with prompts far past the window and the indexer's top-k. The cache is f16 or f32 ([`plans/mla-dsa.md`](plans/mla-dsa.md)) |
| `phi4` | Unaudited; see below |
| `kokoro`, `tiny-voca`, `zonos3`, `moshi`, `cohere_asr_v2` | Speech models; deferred with the audio scope |
| `clef2` | A decision head that scores, not a language model; deferred with the encoder and embedding scope |
| `dflash` | A speculative draft, not a model: load it with `-md` beside its target. Held to libllama beside a Qwen3 and a Muse Glimmer target |
| `eagle3` | A speculative draft, not a model: load it with `-md` beside its target and `--spec-type draft-eagle3` |
| Vision | The Qwen2-VL, Qwen2.5-VL and Qwen3-VL vision towers (`qwen2vl_merger`, `qwen2.5vl_merger`, `qwen3vl_merger`, deepstack rows included) are implemented and held to libmtmd's embeddings in F32, F16, BF16 and Q8_0 mmprojs, and so are Gemma 3's (`gemma3`), Pixtral's (`pixtral`, with or without Mistral Small's patch merger), LLaVA's (`mlp`: 1.5, with or without Yi-VL's norms, and 1.6 with its tiles), Idefics3's (`idefics3`: SmolVLM, with its tiles), InternVL's (`internvl`, with its tiles) in F32 and F16, MiniCPM-V's (`resampler`, 2.5 to 4.5, with its slices) in F16, and Muse Glimmer's (`muse-glimmer` and `muse-glimmer-1.5`) in F32 and the released file's Q4_1, Q8_0 and BF16, and `frink run --mmproj --image` decodes PNG and JPEG images (to libmtmd's bytes) through their text towers on the host CPU, or on Metal with `-ngl`, held to libmtmd + libllama ([CLI](CLI.md#image-input)), and `frink-server --mmproj` does the same for an image in a chat, Responses or Messages request ([API](API.md#image-input)). The vision encoder runs on Metal on a Metal build (`--mmproj-offload`, the default; `--no-mmproj-offload` or `-dev cpu` keep it on the CPU) and on the CPU otherwise. A CUDA, ROCm or Vulkan build refuses an image. Every other projector is refused by name ([`plans/multimodal.md`](plans/multimodal.md), #407) |
| `gemma4-assistant` | A speculative draft, not a model: load it with `-md` beside its Gemma 4 and `--spec-type draft-mtp`. On `frink run`, on the CPU |
| MTP draft heads | `--mtp` drafts with the head of `cohere2moe`, `glm4moe`, `mellum`, `qwen35`, `qwen35moe`, `qwen3next` and `qwen4exp` files ([CLI](CLI.md#completion-flags)). Every other family's is refused as a drafter, and its model runs without it |

## Hugging Face directories

`-m` (and `FRINK_MODEL_PATH`) also take a Hugging Face checkpoint
directory: `config.json`, `model.safetensors` or shards behind
`model.safetensors.index.json`, `tokenizer.json` or a SentencePiece
`tokenizer.model` (or both), and optionally `tokenizer_config.json`,
`added_tokens.json`, `generation_config.json` and
`chat_template.jinja`. `frink-gguf` reads it as the GGUF the pin's
`convert_hf_to_gguf.py` writes from it with its defaults
(`--outtype auto`), so every loader and engine runs unchanged
(`crates/frink-gguf/src/hf/`). Matrices are served straight from the
safetensors mmap; 1-D tensors and norms are widened to F32 once, as the
converter widens them. On a Llama-class row the converter also reorders
the rows of every `q_proj` and `k_proj` (Hugging Face's rotate-half RoPE
layout to ggml's interleaved pairs) and, for llama3 RoPE, generates a
`rope_freqs` tensor; those two are built once into memory, everything
else stays zero copy.

A `tokenizer.model` wins over `tokenizer.json`, as in the converter
(`_set_vocab_sentencepiece`): the vocabulary is `tokenizer.ggml.model`
`llama` with pre-tokenizer `default`, and each id's piece, score and type
(unknown, control, unused, byte, else normal) come from the SentencePiece
model; `added_tokens.json` and `tokenizer_config.json`'s
`added_tokens_decoder` then overwrite theirs with score -1000, and ids
the model does not fill are `[PAD{id}]`. The model file is a protobuf,
and only the fields the converter asks the `sentencepiece` library for
are read (`crates/frink-gguf/src/hf/sentencepiece.rs`), every length
bounded by the bytes left. A model the library would refuse to load is
refused too (an empty or repeated piece, no unknown piece or two, a
malformed or missing byte piece), and so is a piece type the schema
does not define, a known field in the wrong wire type, a group, or a
piece that is not UTF-8. The library's normalizer
(`normalizer_spec`) is not read: no key the converter writes comes from
it, so a malformed precompiled character map, which the library would
reject, is not caught. gguf-py's normalizer and Metaspace flags
(`tokenizer.ggml.normalizer.*`, `tokenizer.ggml.metaspace.prepend_scheme`)
are read from `tokenizer.json` on every path.

| `architectures[0]` | Runs as | Evidence |
|---|---|---|
| `Qwen2ForCausalLM` | `qwen2` | Qwen2.5-0.5B-Instruct (BF16): 29 metadata keys and 290 tensors identical to the pin's conversion; `frink parity` on that conversion MATCH at KL 0, first token and a 16-step decode |
| `Qwen3ForCausalLM` | `qwen3` | Qwen3-0.6B (BF16): 30 metadata keys and 311 tensors identical; `frink parity` MATCH at KL 0, first token and a 16-step decode |
| `LlamaForCausalLM` | `llama` | Llama-3.2-1B-Instruct (BF16, llama3 RoPE, Llama 3 tokenizer): 31 metadata keys and 147 tensors identical, the permuted Q/K and the generated `rope_freqs` included; `frink parity` MATCH at KL 0, tokenizer (pre `llama-bpe`, 23 cases), first token and a 16-step decode. TinyLlama-1.1B-Chat-v1.0 (BF16, SentencePiece `tokenizer.model`): 29 metadata keys and 201 tensors identical, every `tokenizer.ggml.*` key (tokens, scores, types) included; `frink parity` MATCH at KL 0, tokenizer (pre `default`, 23 cases), first token and a 16-step decode |
| `MistralForCausalLM` | `llama` | The converter's same `LlamaModel` class, read by the same code; synthetic fixture only (Mistral's published checkpoints are 7B and up; their `tokenizer.model` takes the SentencePiece path TinyLlama checks, and a Tekken-only tokenizer is refused below) |

An F16 checkpoint is read the same way (`general.file_type` 1, the
matrices verbatim), checked on a synthetic fixture only.

"Identical" is `crates/frink-gguf/tests/hf_matches_converter.rs`: every
metadata key the converter writes except the descriptive `general.*`
ones (name, size label, licence), and every tensor's name, dtype, shape
and bytes. A new row needs that test green on a real checkpoint.

The llama3 `rope_freqs` values repeat the converter's `torch.float32`
arithmetic operation for operation (torch divides a scalar by a tensor
as a reciprocal and a multiply, and that rounding is kept). The one
step not repeated bit for bit is `base ** x`: torch's vectorised `pow`
is accurate to one ulp, and the reader takes the correctly rounded
value. The two agree on base 500000 with head widths 64 and 128 (every
Llama 3.x shape); a configuration where they differ moves one factor
by one ulp, and the identity test would report it.

Refused by name, as the converter would write something this reader
does not: any other architecture; a quantized checkpoint
(`quantization_config`: FP8, GPTQ, AWQ); F32 or mixed-dtype matrices
(the converter rounds them); RoPE scaling other than llama3 on a Llama
row (linear, YaRN, LongRoPE); expert counts; a nested `text_config`; an
EAGLE-3 draft; on Llama, a byte-fallback BPE `tokenizer.json` with no
`tokenizer.model` (the converter builds that vocabulary through
`transformers.AutoTokenizer`, whose answers the pin does not fix) and a
`tekken.json` with no `tokenizer.json` (Mistral's Tekken vocabulary); a
`vocab_size_per_layer_input`; an `added_tokens.json` or
`added_tokens_decoder` id that is not a plain non-negative integer; a
`tokenizer.json`-only pre-tokenizer other than
Qwen2's or Llama 3's byte-level BPE; a normalizer other than NFC there; a
post-processor other than `ByteLevel` and `TemplateProcessing`; a Llama
vocabulary of 32016 (CodeLlama's infill tokens); a Qwen3 reranker; a
sentence-transformers `modules.json`; a list of named chat templates.
Each config key the converter fills from a `transformers` default when
it is absent (`head_dim` on Qwen3, `vocab_size` on Llama, the head
counts, the RMSNorm epsilon, the RoPE base) is required; Llama's
`head_dim` is the exception, because `LlamaConfig`'s default
(`hidden_size / num_attention_heads`) is reproduced. Quantized checkpoints and quantizing a BF16 checkpoint
while loading it are the rest of
[#539](https://github.com/antonellof/frink/issues/539).

## Why a model stops

A model whose graph Frink only partly implements would load, run fast,
and return fluent text computed by the wrong maths, with nothing in the
output to tell you. The loader refuses such a model with an error
instead. The message names the reason, which is one of these seven.

1. **The architecture is unknown.** It is not in the capability registry.

2. **Known, not implemented.** The refusal names the missing feature.

3. **The file carries weights Frink never reads.** The loader records
   every tensor name it looks up and stops if any are left over. This
   catches a missing graph feature automatically instead of one at a
   time by hand, which is how
   `attn_sinks` and `exp_probs_b` were both found.
   Tensors for parts Frink does not claim to run (`mm.`, `v.`,
   `mmproj.`, `resampler.`, `audio.`) are ignored.

4. **The file declares a scale factor Frink does not apply.**
   `{arch}.logit_scale`, `{arch}.residual_scale`,
   `{arch}.embedding_scale` and `{arch}.attention.scale` are
   hyperparameters, not weights, so check 3 cannot see them. Without
   this check, a file declaring one would load and compute a graph
   scaled differently from the one it was trained as.

5. **Position is encoded some other way than RoPE.** ALiBi, a learned
   absolute position table, or no rotation at all. All of these run.
   The check stays because the generic path assumes "plain GQA with
   RoPE", and that assumption was wrong for this group five times.

6. **Nobody has verified this architecture against llama.cpp.** The
   shared generic-GQA decoder is a guess, so it is opt-in.
   `FRINK_ALLOW_UNAUDITED_ARCH=1` runs one anyway; compare the output
   against llama.cpp yourself before trusting it.

7. **The file's expert counts are ones llama.cpp's loader asserts
   against.** For every architecture, and in every engine, a file with
   experts but no `expert_used_count` (or one of 0), a used count above
   `expert_count`, more than 1024 experts, or expert groups that do not
   fit (`expert_group_count` not below and dividing `expert_count`,
   `expert_group_used_count` not between 1 and the group count less
   one, groups on a file with no experts) is refused by name with the
   `llama-model.cpp` line that aborts on it. Frink used to default a
   missing used count (to 2, to 6 in the MLA engine, to 8 in GLM-5.2)
   and route the file to a width nobody declared.

## RoPE factor tensors

`rope_freqs.weight` (Llama 3's per-band divisors) and LongRoPE's
`rope_factors_long.weight` / `rope_factors_short.weight` are read only
where llama.cpp's graph reads them (#667). Each graph's own tensor
loader decides whether the tensors exist, and its graph decides whether
`ggml_rope_ext` receives them, so there are three answers, one per
architecture (`frink_models::rope_factors`):

| llama.cpp at the pin | Architectures | Frink |
|---|---|---|
| creates them and passes them to `ggml_rope_ext` | `apertus`, `arcee`, `deci`, `exaone`, `exaone4`, `exaone-moe`, `granite`, `granitemoe`, `granite_swa`, `granitehybrid`, `llama`, `llama4`, `lfm3` (full layers), `minicpm`, `minicpm3`, `mistral3`, `nanbeige`, `phi3`, `phimoe`, `quark` (global layers), `step35` (full layers) | applies them |
| creates them and passes `nullptr` | `pangu-embedded`, `falcon-h1`, `refact` (ALiBi, no RoPE at all) | checks their shape, loads them, does not apply them |
| never creates them | every other architecture, including the eight graphs that call `get_rope_factors` with nothing for it to return (`bailingmoe`, `cohere2`, `cohere2moe`, `deepseek`, `granite-switch`, `hunyuan-moe`, `hunyuan-vl`, `hy-v3`) | refuses a file carrying one by name; libllama fails its tensor count on it |

Frink used to read the tensors for every architecture and rotate by
them, so a `pangu-embedded` or `falcon-h1` file carrying them was
rotated differently from libllama, and a file of any other architecture
carrying them ran where libllama refuses it. Real checkpoints of the
third row cannot carry them, so no file libllama loads changes answer.
Fixtures with nonzero factors hold each row to libllama:
`pangu_embedded_rope_tiny` and `falcon_h1_rope_tiny` (byte-identical
logits to the files without them) and `cohere2_rope_tiny` (refused by
both).

The graphs of the first two rows do not create all three tensors
either (#669). Each creates one kind, and a file carrying the other
fails libllama's tensor count the same way, so Frink refuses it by name:

| Created | Architectures |
|---|---|
| the LongRoPE pair when `rope.scaling.type` is exactly `longrope`, else `rope_freqs` (an absent key reads as `linear`) | `apertus`, `deci`, `granite`, `granitemoe`, `granite_swa`, `llama`, `minicpm`, `mistral3`, `step35`, `pangu-embedded`, `refact` |
| `rope_freqs` only, whatever the key says | `arcee`, `exaone`, `exaone4`, `exaone-moe`, `granitehybrid`, `llama4`, `lfm3`, `nanbeige`, `quark`, `falcon-h1` |
| the LongRoPE pair only | `minicpm3`, `phi3`, `phimoe` |

Frink read whichever the file carried, `rope_freqs` first, so a
`phimoe` file with a stray `rope_freqs` was rotated by it where libllama
refuses the file. One both-fail fixture per branch:
`mistral3_longrope_pair_tiny` (pair, no key), `mistral3_longrope_freqs_tiny`
(`rope_freqs` under `longrope`), `exaone_longrope_pair_tiny` and
`phimoe_rope_freqs_tiny`. `lfm3` creates `rope_freqs` REQUIRED on its
first full-attention layer (`lfm3.cpp:43,79-82`), so a file with such a
layer and no `rope_freqs.weight` is refused by name, as libllama refuses
it (`lfm3_norope_freqs_tiny`, #712). The Gemma-4 engine holds the same
rule through the same check (`required_tensors::missing_first_full_rope_freqs`):
`gemma4.cpp:73,101-104` and `gemma4-assistant.cpp:45,67-69` create
`rope_freqs` REQUIRED on the first full-attention layer, so a `gemma4`
or `gemma4-assistant` file with such a layer and no `rope_freqs.weight`
is refused by name (`gemma4_norope_freqs_tiny`, #729). A file with no
full-attention layer creates none; no such checkpoint exists, and Frink
would apply the factors on none of its layers.

Which LongRoPE set a run rotates by is llama.cpp's
`get_rope_factors` (#712): the long set when the run's context, padded
to a multiple of 256 as libllama pads it, exceeds the original context,
else the short set, and no factors at all when the chosen set is not in
the file. The original context is `rope.scaling.original_context_length`,
or `context_length` when the file does not declare it. Frink used to
read the key alone (a file without it rotated by no factors) and to fall
back from a missing set to the other one. The `llama_longrope_*`
fixtures hold all four cases to libllama (`tests/rope_scaling_graphs.rs`),
and `minicpm3` both sets on the MLA engine. `frink-server` picks by
`--ctx-size`, or without it by the context it serves (#1131).

## YaRN keys

llama.cpp's loader reads four YaRN keys for every architecture
(`rope.scaling.yarn_ext_factor`, `yarn_attn_factor`, `yarn_beta_fast`,
`yarn_beta_slow`), and so does Frink (#699). Only that `yarn_` spelling
of the betas is a key; an unprefixed `rope.scaling.beta_fast` is
ignored, as llama.cpp ignores it. `yarn_ext_factor` scales how much of
each band's extrapolated angle is mixed back in (1 under YaRN when
absent, so a value of 0 is plain linear interpolation).
`yarn_attn_factor` matters only where that factor is 0, and there it
replaces YaRN's magnitude term. A non-zero `yarn_ext_factor` on a
`linear` or `longrope` file with a factor is refused by name, and the
MLA engine refuses a `yarn_ext_factor` of 0 under YaRN and a
`yarn_attn_factor` it would have to apply.

`olmo2` follows llama.cpp's legacy OLMo 3 rule (#700): under YaRN, a
`rope.scaling.attn_factor` other than 1 is the whole magnitude, with no
YaRN term on top. The `qwen3_yarn_*` and `olmo2_yarn_*` fixtures hold
each case to libllama (`tests/yarn_keys_graphs.rs`).

The YaRN ramp is measured against `rope.scaling.original_context_length`,
or `context_length` when the file does not declare it or declares 0, as
llama.cpp does (#712); Frink used to run such a file unscaled
(`qwen3_yarn_noorig_tiny`, `tests/rope_scaling_graphs.rs`). A YaRN file
with neither key is refused by name; libllama requires `context_length`.
An absent `rope.scaling.type` is `linear`, and the legacy
`rope.scale_linear` key is the factor when `rope.scaling.factor` is
absent. A linear factor below 1 (a compression) or a non-finite one is
refused by name.

The Gemma-4 engine applies no RoPE scaling, so a `gemma4` file whose
`rope.scaling.*` keys would move llama.cpp's rotation (a factor other
than 1 under any type but `none`, or a magnitude other than 1 from
`rope.scaling.attn_factor` or `yarn_attn_factor`) is refused by name
(#712). The Kimi engines (`kimi-linear`, Kimi K3's and `kimi-k31`) read none of the keys and need not refuse
them: llama.cpp's Kimi graphs build no RoPE at all (`kimi-k3.cpp:465`,
`kimi-k31.cpp:539`, `kimi-linear.cpp`), so the keys are dead there too.

## How each graph creates its LM head

llama.cpp's tensor loader creates `output.weight` in one of four ways,
per graph, and every Frink loader (the shared decoder, the MLA, GLM-5.2
and Gemma-4 engines) reads the same per-architecture fact
(`frink_models::required_tensors::OutputHead`, #670):

* **tied fallback**: `TENSOR_NOT_REQUIRED`, then `token_embd`
  duplicated when the file has none. The common case.
* **REQUIRED**: flag `0`. libllama refuses a file without it
  (`check_tensor_dims: tensor 'output.weight' not found`).
* **reverse tied**: `codeshell` alone. The head is REQUIRED and the
  embedding falls back to it.
* **tied only**: the graph never creates `output.weight`. A file
  carrying one fails libllama's tensor count
  (`llama-model-loader.cpp:1406-1408`, "wrong number of tensors").

Frink used to fall back to the embedding for every graph, so a file
without the head of a REQUIRED graph ran with an LM head nobody
declared, and a file carrying a head a tied-only graph never reads ran
with that head instead of the embedding. Both are refused by name now,
as libllama refuses them. Every checkpoint libllama loads answers as
before. Fixtures refused by both: `apertus_nooutput_tiny`,
`codeshell_nooutput_tiny` and `phi2_nooutput_tiny` (REQUIRED),
`plm_decoy_output_tiny` (tied only). `command_r_decoy_output_tiny` was
one too until llama.cpp `752103e9` made `command-r`'s and `cohere2`'s
head optional; libllama and frink both read its head now.
A test (`required_tensors_tests.rs`) holds the table below to the code,
row for row, and fails on a catalog name without a row.

<!-- output-head-audit:start -->
| Graph | Head | llama.cpp at the pin | Frink |
|---|---|---|---|
| `apertus` | REQUIRED | `apertus.cpp:24`, flag `0` | refuses a file without it, by name |
| `baichuan` | REQUIRED | `baichuan.cpp:23`, flag `0` | refuses a file without it, by name |
| `bailingmoe` | REQUIRED | `bailingmoe.cpp:28`, flag `0` | refuses a file without it, by name |
| `bailingmoe2` | REQUIRED | `bailingmoe2.cpp:30`, flag `0` | refuses a file without it, by name |
| `dbrx` | REQUIRED | `dbrx.cpp:24`, flag `0` | refuses a file without it, by name |
| `dots1` | REQUIRED | `dots1.cpp:27`, flag `0` | refuses a file without it, by name |
| `ergo` | REQUIRED | `ergo.cpp:36`, flag `0` | refuses a file without it, by name |
| `exaone-moe` | REQUIRED | `exaone-moe.cpp:41`, flag `0` (the fallback at `:43-45` is dead: the create throws first) | refuses a file without it, by name |
| `flint` | REQUIRED | `flint.cpp:28`, flag `0` | refuses a file without it, by name |
| `gpt-oss` | REQUIRED | `openai-moe.cpp:31`, flag `0` | refuses a file without it, by name |
| `gptneox` | REQUIRED | `gptneox.cpp:58`, flag `0` | refuses a file without it, by name |
| `internlm2` | REQUIRED | `internlm2.cpp:20`, flag `0` | refuses a file without it, by name |
| `jais` | REQUIRED | `jais.cpp:23`, flag `0` | refuses a file without it, by name |
| `bienenelfe1`, `kolibri1` | REQUIRED | `bienenelfe1.cpp:36`, flag `0` | refuses a file without it, by name |
| `maion-coder` | REQUIRED | `maion-coder.cpp:35`, flag `0` | refuses a file without it, by name |
| `maple` | REQUIRED | `maple.cpp:33`, flag `0` | refuses a file without it, by name |
| `mellum` | REQUIRED | `mellum.cpp:43`, flag `0` | refuses a file without it, by name |
| `mimo2` | REQUIRED | `mimo2.cpp:36`, flag `0` | refuses a file without it, by name |
| `minimax-m2` | REQUIRED | `minimax-m2.cpp:21`, flag `0` | refuses a file without it, by name |
| `muse-glimmer` | REQUIRED | `muse-glimmer.cpp:26`, flag `0` | refuses a file without it, by name |
| `muse-spark` | REQUIRED | `muse-spark.cpp:34`, flag `0` | refuses a file without it, by name |
| `nemotron` | REQUIRED | `nemotron.cpp:20`, flag `0` | refuses a file without it, by name |
| `olmo2` | REQUIRED | `olmo2.cpp:36`, flag `0` | refuses a file without it, by name |
| `olmoe` | REQUIRED | `olmoe.cpp:19`, flag `0` | refuses a file without it, by name |
| `orion` | REQUIRED | `orion.cpp:19`, flag `0` | refuses a file without it, by name |
| `phi2` | REQUIRED | `phi2.cpp:21`, flag `0` | refuses a file without it, by name |
| `phimoe` | REQUIRED | `phimoe.cpp:22`, flag `0` | refuses a file without it, by name |
| `plamo` | REQUIRED | `plamo.cpp:19`, flag `0` | refuses a file without it, by name |
| `qwen` | REQUIRED | `qwen.cpp:20`, flag `0` | refuses a file without it, by name |
| `qwen2moe` | REQUIRED | `qwen2moe.cpp:23`, flag `0` | refuses a file without it, by name |
| `stablelm` | REQUIRED | `stablelm.cpp:22`, flag `0` | refuses a file without it, by name |
| `step35` | REQUIRED | `step35.cpp:48`, flag `0` (`trunk_flags`: `0` for any file with a trunk) | refuses a file without it, by name |
| `talkie` | REQUIRED | `talkie.cpp:17`, flag `0` | refuses a file without it, by name |
| `xverse` | REQUIRED | `xverse.cpp:20`, flag `0` | refuses a file without it, by name |
| `arwkv7` | REQUIRED | `arwkv7.cpp:53`, flag `0` | required by its own engine |
| `deepseek4` | REQUIRED | `deepseek4.cpp:95`, flag `0` | the DeepSeek-V4 engine refuses a file without it, by name |
| `deepseek41` | REQUIRED | `deepseek41.cpp:147`, flag `0` | the DeepSeek-V4 engine refuses a file without it, by name |
| `gemma-embedding2` | REQUIRED | `gemma-embedding2.cpp:41`, flag `0` | an embedding model; refuses a file without it, by name |
| `glm5-next` | REQUIRED | `glm5-next.cpp:74`, flag `0` | required by its own engine |
| `hy_v4` | REQUIRED | `hy-v4.cpp:87`, flag `0` | required by its own engine |
| `kimi-k3` | REQUIRED | `kimi-k3.cpp:61`, flag `0` | required by its own engine |
| `kimi-linear` | REQUIRED | `kimi-linear.cpp:41`, flag `0` | required by its own engine |
| `llada-moe` | REQUIRED | `llada-moe.cpp:23`, flag `0` | refused for another reason; the row is stated for the day it runs |
| `minimax-m3` | REQUIRED | `minimax-m3.cpp:50`, flag `0` | required by its own engine |
| `rwkv6` | REQUIRED | `rwkv6.cpp:38`, flag `0` | required by its own engine |
| `rwkv6qwen2` | REQUIRED | `rwkv6qwen2.cpp:33`, flag `0` | required by its own engine |
| `rwkv7` | REQUIRED | `rwkv7.cpp:58`, flag `0` | required by its own engine |
| `wavtokenizer-dec` | REQUIRED | `wavtokenizer-dec.cpp:110`, flag `0` | refused for another reason; the row is stated for the day it runs |
| `hy_v4_flash` | REQUIRED | `hy-v4-flash.cpp:221`, flag `0` | required by its own engine |
| `inkling2` | REQUIRED | `inkling2.cpp:99`, flag `0` | the Inkling 2 engine refuses a file without it, by name |
| `inkling2_loop` | REQUIRED | `inkling2.cpp:99`, flag `0` (through `inkling2`'s loader, `inkling2-loop.cpp:44`) | the Inkling 2 engine refuses a file without it, by name |
| `kimi-k31` | REQUIRED | `kimi-k31.cpp:75`, flag `0` | required by its own engine |
| `mistral-large4` | REQUIRED | `mistral-large4.cpp:80`, flag `0` | required by its own engine |
| `moshi` | REQUIRED | `moshi.cpp:33`, flag `0` | refused for another reason; the row is stated for the day it runs |
| `raon1` | REQUIRED | `raon1-mini.cpp:85`, flag `0` | required by its own engine |
| `nemochonk` | REQUIRED | `nemochonk.cpp:90`, flag `0` | the NemoChonk engine refuses a file without it, by name |
| `codeshell` | reverse tied | `codeshell.cpp:25` REQUIRED; `codeshell.cpp:15-20` create the embedding from it when `token_embd.weight` is absent | refuses a file without `output.weight`; embeds through it when the file has no `token_embd.weight` |
| `bitnet` | tied only | `bitnet.cpp:15,164`: never creates `output`; the graph multiplies by `tok_embd` | reads the embedding; refuses a file carrying `output.weight`, by name, as libllama fails its tensor count on it |
| `gemma` | tied only | `gemma.cpp:20`: never creates `output.weight`; the head is `token_embd` `TENSOR_DUPLICATED` | reads the embedding; refuses a file carrying `output.weight`, by name, as libllama fails its tensor count on it |
| `gemma2` | tied only | `gemma2.cpp:37`: never creates `output.weight`; the head is `token_embd` `TENSOR_DUPLICATED` | reads the embedding; refuses a file carrying `output.weight`, by name, as libllama fails its tensor count on it |
| `gemma4-assistant` | tied only | `gemma4-assistant.cpp:35`: never creates `output.weight`; the head is `token_embd` `TENSOR_DUPLICATED` | reads the embedding; refuses a file carrying `output.weight`, by name, as libllama fails its tensor count on it |
| `openelm` | tied only | `openelm.cpp:23`: never creates `output.weight`; the head is `token_embd` `TENSOR_DUPLICATED` | reads the embedding; refuses a file carrying `output.weight`, by name, as libllama fails its tensor count on it |
| `plm` | tied only | `plm.cpp:24-25`: the create is commented out (`:24`); the head is `token_embd` `TENSOR_DUPLICATED` (`:25`) | reads the embedding; refuses a file carrying `output.weight`, by name, as libllama fails its tensor count on it |
| `pockettts` | tied only | `pockettts.cpp:24`: never creates `output.weight`; the head is `token_embd` `TENSOR_DUPLICATED` | refused for another reason; the row is stated for the day it runs |
| `kokoro` | tied only | `kokoro.cpp:33`: never creates `output.weight`; the head is `token_embd` `TENSOR_DUPLICATED` | refused for another reason; the row is stated for the day it runs |
| `tiny-voca` | tied only | `tiny-voca.cpp:26`: never creates `output.weight`; the head is `token_embd` `TENSOR_DUPLICATED` | refused for another reason; the row is stated for the day it runs |
| `zonos3` | tied only | `zonos3.cpp:48`: never creates `output.weight`; the head is `token_embd` `TENSOR_DUPLICATED` | refused for another reason; the row is stated for the day it runs |
| `cohere_asr_v2` | tied only | `cohere-asr-v2.cpp:25`: never creates `output.weight`; the head is `token_embd` `TENSOR_DUPLICATED` | refused for another reason; the row is stated for the day it runs |
| `afmoe`, `aion`, `arcee`, `arctic`, `bailingmoe3`, `beam`, `bloom`, `chameleon`, `chatglm`, `clef`, `clef-omni`, `clef2`, `clover_moe`, `cogvlm`, `cohere2`, `cohere2moe`, `command-r`, `deci`, `deepseek`, `deepseek2`, `deepseek2-ocr`, `deepseek32`, `domynedge`, `dots3note`, `dream`, `ernie4_5`, `ernie4_5-moe`, `exaone`, `exaone4`, `falcon`, `falcon-h1`, `ferroxtest`, `ferroxtestmixed`, `ferroxtestmoe`, `gemma-embedding`, `gemma3`, `gemma3n`, `gemma4`, `glm-dsa`, `glm-loop`, `glm4`, `glm4moe`, `gpt2`, `granite`, `granite-hybrid`, `granite-moe`, `granite_swa`, `granitehybrid`, `granitemoe`, `graniteswitch`, `grok`, `grovemoe`, `hrm_text`, `hunyuan-dense`, `hunyuan-moe`, `hunyuan_vl`, `hy_v3`, `jais2`, `jamba`, `k2-horizon`, `laguna`, `lfm2`, `lfm2moe`, `lfm3`, `limite`, `llada`, `llama`, `llama-embed`, `llama4`, `maincoder`, `mamba`, `mamba2`, `metis16`, `minicpm`, `minicpm3`, `minicpm5_moe`, `minimax-01`, `mistral3`, `mistral4`, `mpt`, `nanbeige`, `nemotron_h`, `nemotron_h_moe`, `olmo`, `paddleocr`, `pangu-embedded`, `phi3`, `phi4`, `plamo2`, `plamo3`, `quark`, `qwen2`, `qwen2vl`, `qwen3`, `qwen35`, `qwen35moe`, `qwen3moe`, `qwen3next`, `qwen3tts`, `qwen3vl`, `quark`, `qwen3vlmoe`, `qwen4exp`, `refact`, `ricursive`, `rnd1`, `seed_oss`, `sensenova_u1`, `smallthinker`, `smollm3`, `spark2_5`, `starcoder`, `starcoder2`, `t5`, `t5encoder`, `vllm-decision2`, `xing4_0`, `zaya1` | tied fallback | each graph's own `load_arch_tensors`: `TENSOR_NOT_REQUIRED`, then `token_embd` `TENSOR_DUPLICATED` when absent (`clef`, `clef-omni`, `vllm-decision2`, `llama-embed`, `mistral4`, `ernie4_5-moe`, `paddleocr`, `hunyuan-dense`, `nemotron_h_moe` and `qwen3tts` through the graph they inherit; the frink aliases and test graphs as their target) | reads `output.weight` when present, else the embedding |
| `bert`, `eurobert`, `jina-bert-v2`, `jina-bert-v3`, `modern-bert`, `neo-bert`, `nomic-bert`, `nomic-bert-moe` | no head | encoders: no `output` at all | an encoder, not a language model: no head is built or read |
| `eagle3` | draft head | `eagle3.cpp:67`: `TENSOR_NOT_REQUIRED` with no tied fallback; a draft without its own head uses its target's | the EAGLE-3 draft loader reads its own head when present, else its target's |
| `dflash` | draft head | `dflash.cpp:251-253`: `TENSOR_NOT_REQUIRED` with no tied fallback; a draft without its own head uses its target's | the DFlash draft loader reads its own head when present, else its target's |
| `mistral`, `mixtral`, `yi`, `yi-vl`, `clip`, `gptj`, `(unknown)` | no graph | `gptj` and `(unknown)` have no graph at the pin, `clip.cpp:12` aborts, `mistral`, `mixtral`, `yi` and `yi-vl` are frink names | refused |
<!-- output-head-audit:end -->

## The unaudited architectures

Unaudited architectures left: 1. It needs a real file nobody has
shown yet. Its refusal prints its own blocker with the `llama.cpp/src/models/*.cpp`
line that decides it, so trust `frink -m <file>` over this table.

| Class | Count |
|---|---|
| fixture-away | 0 |
| one match arm | 0 |
| new code | 0 |
| unknown | 1 |

Upstream keeps adding architectures, so this count rises whenever the
llama.cpp pin moves
([`plans/parity-audit-2026-12-29.md`](plans/parity-audit-2026-12-29.md)
is the last move's audit).

| Architecture | What is missing |
|---|---|
| `phi4` | Not in llama.cpp's `LLM_ARCH_NAMES`, so there is no reference graph to diff against. Frink would admit it as `phi3`'s graph on the assumption that a file spelling it means the same thing, and refuses until a real file settles that |

The counts here are pinned against the catalog by
`crates/frink-models/tests/documented_counts.rs`.

## `mistral`, `mixtral` and `yi` are not architectures

None is in llama.cpp's `LLM_ARCH_NAMES` or gguf-py's
`MODEL_ARCH_NAMES`, and libllama refuses a file declaring one. Every
real checkpoint of all three declares `general.architecture = llama`,
which is audited and runs. Frink refuses the three strings by name and
tells you to re-convert with `convert_hf_to_gguf.py`, after which the
file loads as `llama`.
