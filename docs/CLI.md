# Commands in depth

The rules, exceptions and measurements behind the commands. To look up an option,
use the [reference](reference/commands.md).

`frink` takes [llama.cpp](https://github.com/ggml-org/llama.cpp)'s
command lines (ADR 0005): `frink run` is `llama-cli`, `frink serve` /
`frink-server` is `llama-server`, `frink bench` is `llama-bench`, with
the same flag names and meanings. Top-level `-m` / `-p` work without
typing `run`. This page lists where frink differs, and frink's own
features; it does not restate what a llama.cpp flag means.

`crates/frink-cli/tests/llama_cpp_flags.txt` is every flag of the three
tools at the llama.cpp pin. `crates/frink-cli/src/llama_flags.rs`
classifies each as accepted, deliberately different (the table below),
or not accepted, and pins the not-accepted count per tool so it only
goes down. `cargo test -p frink-cli llama_flags -- --nocapture` prints
the list.

Two rules hold for every flag:

- A single-dash name is ONE flag, as in llama.cpp: `-ngl`, `-hff`,
  `-ctk`, `-np` are read whole. One that names no flag is an error, not
  a cluster of short options.
- A flag frink accepts and cannot honour is an error, never ignored.

Of llama.cpp's media flags, `frink run` takes `-mm`/`--mmproj`,
`--image` and `--mmproj-offload`/`--no-mmproj-offload`
([Image input](#image-input)), and the server `-mm`/`--mmproj`,
`--mmproj-offload`/`--no-mmproj-offload` and `--media-path`
([`API.md`](API.md#image-input)). The rest of the `mtmd` group
(`--audio`, `--video`, `--mmproj-url`, `-mmdev`/`--mmproj-device`,
`--image-min-tokens`, ...) does not parse, and the error names
[`plans/multimodal.md`](plans/multimodal.md) (#407; audio is #855).

```bash
cargo build --release -p frink-cli --features metal   # macOS Metal + CPU
cargo build --release -p frink-cli --features rocm    # AMD RDNA and CDNA GPUs (never run on one yet)
cargo build --release -p frink-cli                    # CPU only
```

Binary: `./target/release/frink`. One executable covers every backend
compiled into it; pick one at runtime with `-dev` / `-ngl`.

## Deliberate differences from llama.cpp

Each row is a llama.cpp flag frink accepts with a different value
grammar, default or reach. A test requires every row to name a real
flag of its tool.

| Tool | Flag | frink | Why |
|---|---|---|---|
| cli | `--image` | PNG and JPEG only, decoded to libmtmd's bytes; decoded on the host, or on the device with `-ngl` on a Metal build; refused on a CUDA, ROCm or Vulkan build; also honoured with `--no-cnv` (the prompt then taken raw). llama.cpp's `--audio` and `--video`, the same option upstream, do not parse. See [Image input](#image-input) | Each refusal is a later step of [`plans/multimodal.md`](plans/multimodal.md); audio is #855 |
| server | `--mmproj` | CPU and Metal builds only; refused at startup beside `-md`, and on a dedicated engine other than Qwen4; serves the model the server started with; one that `/admin/models/load` swaps in has the projector named in that request. An `http(s)` image URL is refused rather than fetched (`--media-allow-private-urls` does not parse). See [`API.md`](API.md#image-input) | Decoding an image on CUDA, ROCm and Vulkan is step 6 of [`plans/multimodal.md`](plans/multimodal.md); fetching what a request names is a server-side request forgery surface frink does not open |
| cli, server | `-m` | Also takes a Hugging Face checkpoint directory (`config.json`, safetensors, `tokenizer.json` or `tokenizer.model`) of an architecture [`MODELS.md`](MODELS.md#hugging-face-directories) lists, read as the GGUF the pin's `convert_hf_to_gguf.py` writes from it; any other directory is refused by its architecture's name (but the server loads a `KimiK3ForConditionalGeneration` one with `run-kimi`'s loader) | Skips the conversion step without changing what runs: the directory is byte-identical to the converter's GGUF |
| cli | `-n` | Default `128`; llama.cpp's is `-1` (to EOS) | A bare `frink -m x -p hi` should end. `-n -1` is accepted and fills the context |
| cli, server | `-dev` | One of `auto`, `none`, `cpu`, `metal`, `cuda`, `rocm`, `vulkan`; llama.cpp takes a device list (`CUDA0,ROCm0,Vulkan1`) | frink places a model on one backend. `rocm` runs on `ROCm0`, the first device `HIP_VISIBLE_DEVICES` leaves visible, as llama.cpp's HIP build does; an RDNA2-4 or CDNA2-4 device is served and any other `gfx` is refused by name. `vulkan` runs on `Vulkan0`; pick another with `GGML_VK_VISIBLE_DEVICES`, read as llama.cpp reads it (unset is every discrete and integrated GPU, so a CPU driver such as lavapipe must be named). Unlike llama.cpp, a token that is not an index is an error, a device without 16-bit storage buffers is not dropped, and one GPU exposed by two drivers (RADV and AMDVLK) is not merged |
| cli, server | `-ngl` | `0`, `auto`, `all`, or a count at or above the layer count. A PARTIAL count is refused | frink has no partial layer placement. Use `-ngl 0` for CPU or `-ngl all` for the whole model |
| bench | `-ngl` | A count: `0` (the default) is CPU, the layer count or more offloads every layer, a partial count is refused | Same |
| cli, server | `-ctk` | Sets K only, as llama.cpp's. llama.cpp's types are accepted; `f16`, `q8_0`, `q4_0` and frink's `fp8` are served, the rest fall back and the banner says so. See [`--ctk` and `--ctv` on each backend](#completion-flags) | `q8_0` has a CPU store; `q4_0` only Metal's device store; CUDA's store is f32 |
| cli, server | `-ctv` | Sets V only, under `-ctk`'s rules. The CPU store keeps any pair; Metal's device store keeps one type for K and V, so a `-ctv` that differs from `-ctk` is refused there | One device wire holds K and V |
| server | `-c` | `0` is refused. Unset derives the ceiling from the device budget, capped at the trained context | llama.cpp's `-c 0` means the trained context, which may not fit; omit the flag instead |
| server | `-np` | The cap on concurrent sequences under continuous batching; implies `-cb`. `-1` (auto) is refused, omit it | frink has no fixed slots |
| server | `-b` | `-b` and `-ub` resolve to ONE prefill chunk (the smaller named). `/infill` sizes its prefix and suffix by `-b` alone, as llama.cpp does | No logical/physical batch split |
| server | `-a` | One name; a comma-separated list is refused | `/v1/models` serves one model name |
| cli, server | `--jinja` | Always on; `--no-jinja` is refused | frink has no template-free mode |
| cli, server | `--chat-template` | Jinja source, or `chatml`. Any other bare name is refused, and `--chat-template-file` follows the same rule | Under `--jinja` a name like `llama3` compiles as plain text; llama.cpp's named templates need `--no-jinja` |
| cli, server | `--chat-template-kwargs` | A JSON object, repeatable. On the server the flag replaces `LLAMA_ARG_CHAT_TEMPLATE_KWARGS` rather than merging with it | A variable stands in for its flag only when the flag is absent |
| cli, server | `-rea` | Refused beside a `--chat-template-kwargs` that sets `enable_thinking` to the other value | frink does not keep the order across two flags |
| cli, server | `--reasoning-effort` | Refused beside a `--chat-template-kwargs` that sets `reasoning_effort` to another value | Same |
| cli, server | `--reasoning-preserve` | Refused beside a `--chat-template-kwargs` that sets `preserve_reasoning` to the other value. `--no-reasoning-preserve` likewise | Same |
| cli, server | `-fa` | `on` / `auto` accepted; `off` runs on the CPU with `-ctk f32 -ctv f32` and is refused elsewhere, with `--mmproj`, and for the engines whose attention is their own (MLA, Kimi, the encoders). A bare `-fa` means `auto` | llama.cpp's graph without flash attention is written for an f32 cache on the CPU |
| cli, server | `-lm` | `dio` is refused; `auto` is `mmap`. Locking also covers the packings and widened matrices the CPU computes from, and streamed experts are locked in the cache that holds them under `auto` too ([Expert streaming](CONFIG.md#expert-streaming)). 1-D tensors such as norms are not locked | Direct I/O is used for streamed experts only |
| bench | `-lm` | As on the CLI; one mode per run | Run the command once per value |
| bench | `-p` | One value per run; lists and ranges are refused | Run the command once per value |
| bench | `-n` | One value per run, as `-p` | Same |
| bench | `-d` | One value per run, as `-p` | Same |
| bench | `-b` | One value per run. Leaving both `-b` and `-ub` out means the whole prompt in one pass, not llama-bench's 2048 / 512 | Keeps the rows every published receipt measured |
| bench | `-ub` | One value per run; see `-b` | Same |
| bench | `-pg` | One pair per run; refused on the Gemma-4 engine, which has no combined row yet | Same |
| bench | `-m` | One model per run | `frink bench --suite` runs several, each in its own process |
| bench | `-fa` | One value per run: `on` / `auto` accepted, `off` as in the cli, comma-separated sweeps refused | One run measures one configuration |
| bench | `-ctk` | `f16` (the default) or `f32` on CPU and Metal, and `q8_0` on the CPU; a type the KV store would fall back from (`q4_0`, `q8_0` on Metal, ...) is refused, as is a sweep | A row labelled with a type it did not measure is not a measurement |
| bench | `-ctv` | As `-ctk`, for V. A pair that differs runs on the CPU and is refused on Metal | Metal's device store holds K and V in one type |
| bench | `-o` | `csv`, `json`, `jsonl` and `sql` carry llama-bench's field names and statistics (`avg_ts` the mean, `stddev_ts` the sample stddev), but llama.cpp-only fields (`cpu_mask`, `poll`, `split_mode`, `tensor_split`, `n_batch`, `n_ubatch`, `build_number`, ...) are absent rather than defaulted. `md` is frink's own table | A defaulted field would read as a measurement |
| cli | `-co` | Colours the prompt echo and the timing lines on stderr; stdout is never coloured. A bare `-co` means `on` | stdout stays plain so it pipes; `NO_COLOR` still wins under `auto` |
| server | `--temp` | Unset, and with no `general.sampling.temp` in the GGUF, a request with no `temperature` is greedy (0); llama-server's default is 0.8. Likewise `--top-k` (0), `--top-p` (1.0) and `--min-p` (0.0) when neither sets them. A flag given, or a key the file carries, sets the default as upstream. See [Sampling defaults](#sampling-defaults) | frink-server's request baseline is "do nothing the caller did not ask for" |
| server | `--dynatemp-range` | A positive range needs a positive `--temp`, or it is refused at startup | Unset, frink-server's default temperature is 0, where frink decodes greedily and llama.cpp would sample |
| server | `--dry-base` | Below 1 is refused at startup; llama.cpp keeps 1.75 and says nothing | A flag that silently does not take is not honoured |
| server | `-s` | A value below `-1` or above `4294967295` is refused at startup, where llama.cpp wraps it into 32 bits. A seed reproduces frink's own draws: the generator is not llama.cpp's | A wrapped seed is a seed nobody typed |
| cli, server | `--ignore-eos` | Applied to a model with no EOS token too, banning the end-of-generation tokens it has; llama.cpp drops the flag there with a warning | A flag given is a flag honoured |
| cli, server | `--grammar` | `--grammar`, `--grammar-file`, `-j` and `-jf` are mutually exclusive: two of them refuse, where llama.cpp keeps the last | One constraint, stated once |
| server | `--metrics` | Accepted and changes nothing: `/metrics` is always served | No switch to turn the endpoint off |
| server | `--cors-origins` | Exact origins only. llama.cpp's default `*` and its special value `localhost` are refused | No wildcard; without the flag CORS is off |

## Completion (`run`)

### Quick examples

```bash
# Greedy completion (raw prompt)
./target/release/frink -m models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf \
  -p "The capital of France is" -n 32 --temp 0 --no-cnv

# Chat-tuned wrap (default when GGUF has tokenizer.chat_template)
./target/release/frink -m models/hf_test/SmolLM2-135M-Instruct-Q8_0.gguf \
  -p "What is 2+2?" -n 64 --temp 0 --system "Answer briefly."

# Prompt from file + escapes; sampling; threads + context
./target/release/frink -m model.gguf -f prompt.txt -e -n 128
./target/release/frink -m model.gguf -p "Once upon a time" \
  -n 256 --temp 0.8 --top-k 40 --top-p 0.95 --repeat-penalty 1.1 -s 42
./target/release/frink -m model.gguf -p "Hi" -n 64 -t 8 -c 4096
./target/release/frink -m model.gguf -p "Hi" -n 64 -c auto   # largest context that fits

# A Hugging Face checkpoint directory, no conversion step (see MODELS.md)
./target/release/frink -m /path/to/Qwen3-0.6B -p "Hi" -n 32 --temp 0

# List devices, then select Metal (requires a --features metal build)
./target/release/frink --list-devices
./target/release/frink -m models/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
  -p "Hello" -n 64 --temp 0 -dev metal -ngl all

# Force CPU with the same Metal-capable executable
./target/release/frink -m model.gguf -p "Hello" -n 64 -dev none -ngl 0
```

Same via explicit subcommand: `frink run -m …`.

### Completion flags

These have llama.cpp's meaning (differences above): `-m` / `--model`,
`-hf` / `-hfr` / `--hf-repo`, `-hff` / `--hf-file`, `-p` / `--prompt`,
`-f` / `--file`, `-n` / `--n-predict` / `--predict`, `-c` / `--ctx-size`,
`-t` / `--threads`, `--temp` / `--temperature`, `--dynatemp-range`,
`--dynatemp-exp`, `--mirostat` (only `0`, see below), `--mirostat-lr`,
`--mirostat-ent`, `-l` / `--logit-bias`, `--top-k`, `--top-p`,
`--min-p`, `--repeat-penalty`, `--repeat-last-n`, `--presence-penalty`,
`--frequency-penalty`, `--typical` / `--typical-p`, `--top-nsigma` /
`--top-n-sigma`, `--xtc-probability`, `--xtc-threshold`,
`--dry-multiplier`, `--dry-base`, `--dry-allowed-length`,
`--dry-penalty-last-n`, `--dry-sequence-breaker`, `--samplers`,
`--sampler-seq` / `--sampling-seq`, `-s` / `--seed`, `--grammar`,
`--grammar-file`, `-j` / `--json-schema`, `-dev` / `--device`,
`--list-devices`, `-ngl` / `--gpu-layers` / `--n-gpu-layers`, `-ctk` /
`--ctk` / `--cache-type-k` (K only, `FRINK_CTK`), `-ctv` / `--ctv` /
`--cache-type-v` (V only, `FRINK_CTV`), `-md` / `-d` / `--model-draft` /
`--spec-draft-model`, `--spec-draft-n-max` (old spellings `--draft-max` /
`--draft` / `--draft-n` kept), `--spec-draft-n-min`, `--spec-type`,
`--spec-draft-p-min` / `--draft-p-min`, `--lora`, `--lora-scaled`,
`-sys` / `--system` / `--system-prompt`, `-sysf` /
`--system-prompt-file` (one trailing newline dropped, as upstream),
`-jf` / `--json-schema-file`, `-hft` / `--hf-token` (sets `HF_TOKEN`),
`--offline` (`-hf` resolves from the cache only, no network),
`--warmup` / `--no-warmup`, `--show-timings` / `--no-show-timings`,
`-co` / `--color`, `--jinja`, `--chat-template`, `--chat-template-file`,
`--chat-template-kwargs`, `-rea` / `--reasoning`, `--reasoning-effort`,
`--reasoning-preserve` / `--no-reasoning-preserve`,
`-fa` / `--flash-attn`, `-lm` / `--load-mode`, `-st` /
`--single-turn`, `-e` / `--escape`, `--no-escape`, `--ignore-eos`,
`-sp` / `--special`,
`--verbose-prompt`, `--rope-scaling`, `--rope-scale`,
`--rope-freq-base`, `--rope-freq-scale`, `--yarn-orig-ctx`,
`--yarn-ext-factor`, `--yarn-attn-factor`, `--yarn-beta-slow`,
`--yarn-beta-fast` (see below), and `--usage` (llama.cpp's third
spelling of help) and `--version` on every subcommand.

frink's own:

| Flag | Notes |
|---|---|
| `-c auto` | The largest context that fits the device memory budget, decided before the weights load; the arithmetic is printed to stderr |
| `--strict-budget` | Stop with an error when the pre-load budget says the context will not fit (default: warn and continue, since mmapped weights can page) |
| `--no-cnv` | Raw prompt, no chat template (llama-completion's spelling). Refused together with `--system`, which only the template can place |
| `--ctk fp8`, `--ctv fp8` | The Q8_0 wire under another name |

The dedicated engines (MLA, Gemma-4, Gemma 3n, GLM-5.2, GLM-5.4, Kimi Linear, Kimi K3 (GGUF), Kimi K3.1, Ling 3.0, Raon-1 mini, Xing 4.0, Hy4, Hy4 Flash, MiniMax-M3, DeepSeek-V3.2, dots3-note, Mistral Large 4, Inkling 2,
DeepSeek-V4 and V4.1, Mistral 5, Qwen4, GLM-5.3-Flash, ZAYA1, Metis 1.6, RWKV-6 and RWKV-7) refuse `--lora`, `--model-draft`,
`--spec-type` and the RoPE overrides by name. Two of them draft: Qwen4 with its MTP head (`--mtp`, or
`-md` with a file that holds one), and Gemma-4, off Metal, with its assistant (`-md` and
`--spec-type draft-mtp`). Both take the n-gram types, and so does Gemma 3n (neither Gemma on Metal); the other drafts are refused by name.
DeepSeek-V4.1 and Mistral 5 run on the CPU only: `-ngl` above 0 and `-dev` naming
a device are refused on every build. Inkling 2, Qwen4, GLM-5.3-Flash, ZAYA1, Metis 1.6, RWKV-6, RWKV-7 and DeepSeek-V4 run on the CPU or
whole on Metal, and another device is refused. Qwen4, GLM-5.3-Flash, ZAYA1, Metis 1.6, RWKV-6, RWKV-7 and DeepSeek-V4 also refuse `-ngl` above 0 when the
run cannot be on Metal, as with `--ctk f32`, and without the flag run on the CPU and say why. RWKV has no
cache for that flag to choose; its case is a head size other than 64. For Qwen4, ZAYA1, Metis 1.6 and
GLM-5.3-Flash streamed experts are such a case; DeepSeek-V4 streams them on Metal.
GLM-5.2, GLM-5.4, Kimi Linear, Kimi K3 (GGUF), Kimi K3.1, Ling 3.0, Raon-1 mini, Xing 4.0, Hy4, Hy4 Flash, MiniMax-M3, DeepSeek-V3.2, dots3-note and Mistral Large 4 run whole on Metal, or, as with `--ctk f32 --ctv f32`, on the CPU with the
products of quantized matrices on the device, and say so. With
`--flash-attn off`, which runs on the CPU only, MiniMax-M3 reads the whole history in place of the blocks it
chooses, as llama.cpp does, and says so.

A `CONTROL` or `UNKNOWN` token is not printed, as in llama-completion.
`--special` prints it, and the token that ends the answer. A
`USER_DEFINED` token is always printed.

Generated text goes to stdout; load and throughput timings go to stderr
(`--no-show-timings` drops the timing lines, the speculative summary
included). `--no-warmup` skips the throwaway forward pass before the
timed prompt, so the prompt rate then includes first-dispatch cost.

**RoPE and YaRN overrides.** `--rope-scaling {none,linear,yarn}`,
`--rope-freq-base N`, `--rope-freq-scale N` (`--rope-scale N` is
`--rope-freq-scale 1/N`, and the later of the two wins),
`--yarn-orig-ctx N`, `--yarn-ext-factor N`, `--yarn-attn-factor N`,
`--yarn-beta-slow N` and `--yarn-beta-fast N` are llama.cpp's context
parameters, with llama.cpp's "not set" values as defaults (`0` for the
base, the scale and the original context, `-1` for the four YaRN
floats). Each replaces the model's value where llama.cpp's context
does: the type decides the YaRN ext factor's default and `none` turns a
declared scaling off; the base and the scale are what every layer
rotates at; `--yarn-orig-ctx` moves only the YaRN ramp (the LongRoPE
pick and Mistral-3's temperature floor keep the model's); the YaRN
floats replace the `rope.scaling.yarn_*` keys, and the YaRN magnitude is
recomputed from the new scale. Refused by name: a model with
sliding-window layers (llama.cpp gives a sliding layer the override or
the model's own sliding-layer values depending on the graph), a scaling
override on a model with LongRoPE factor tensors, `--rope-scaling` that
differs from the file's type on OLMo-2, a scale above 1 (a position
compression frink does not build), a YaRN ext factor mixed into linear
scaling, a draft model, the dedicated engines, and a value with no
meaning (non-finite, a negative base, scale or context, a beta of 0).

**Structured output.** `--grammar`, `--grammar-file` and `-j` all end
at one stack machine that masks every token that cannot continue a
valid string; a schema is compiled to GBNF first. There is no retry or
repair pass. The same machine serves `response_format` and
`tool_choice` on the HTTP API ([docs/API.md](API.md)).

**`--ctk` and `--ctv` on each backend.** `--ctk` sets the K cache type
and `--ctv` the V cache type, each `f16` by default, as llama.cpp's
`-ctk` and `-ctv` do; `FRINK_CTK` and `FRINK_CTV` stand in for them
when the flag is absent. The host KV cache (CPU, and the host side of
Metal) keeps a half at `f16` by default and `f32` when its flag says
`f32`, as llama.cpp does. On the CPU `q8_0` (and `fp8`, its other name)
keeps that half as ggml's `q8_0` blocks: each row rotated by llama.cpp's
Walsh-Hadamard attention rotation and quantized as it is written (K by
`n_rot_k`, V by `n_rot_v`, each only when that half is `q8_0`, as
upstream), Q rotated and rounded to `q8_0` to meet a `q8_0` K, the
output rotated back after a `q8_0` V, and ggml's flash attention over
the blocks at every batch width (`frink_core::kv_q8`).
`LLAMA_ATTN_ROT_DISABLE=1` turns the rotation off on both engines.

The CPU store keeps any pair of `f32`, `f16` and `q8_0`, each half a
buffer of its own: `-ctk q8_0` alone is `q8_0` K over `f16` V, as in
llama.cpp, and a pair that differs runs ggml's one-chunk flash
attention with each half read at its own type, at every batch width, as
llama.cpp's CPU does (its tiled and split-KV paths take only K and V of
one type). A `q8_0` half whose heads are not a whole number of
32-element blocks is refused at load, in llama.cpp's words and naming
the flag; the dedicated engines (Gemma-4, Gemma 3n, Inkling 2,
DeepSeek-V4 and V4.1, Mistral 5, Qwen4, GLM-5.3-Flash, ZAYA1, Metis 1.6, RWKV-6 and RWKV-7, GLM-5.2, GLM-5.4, Kimi Linear, Kimi K3 (GGUF), Kimi K3.1, Ling 3.0, Raon-1 mini, Xing 4.0, Hy4, Hy4 Flash, MiniMax-M3, DeepSeek-V3.2, dots3-note, Mistral Large 4) refuse `q8_0` and
a pair that differs by name (llama.cpp runs `q8_0` for GLM-5.2 and those named after it:
[a gap](plans/mla-dsa.md#the-attention); RWKV has no K and V, and its state is F32 whatever the types say, as in
llama.cpp), the MLA engine refuses a pair that differs
as llama.cpp does, and slot files refuse a `q8_0` cache and a pair that
differs. `q4_0` exists only in the Metal device store; on the CPU it
falls back to `f16` and the startup banner says so. On Metal the
block-quantized types name the device store and the host side keeps
`f16`; the device store keeps one type for K and V, so a pair that
differs there is refused at startup. CUDA keeps an `f32` host store for
both halves, and the banner says that too. The banner names both
halves (`ctk=q8_0 ctv=f16`). `--ctx-size auto` prices the store the run
really builds, a pair that differs at its wider half.

**Sampler order.** llama.cpp's chain in llama.cpp's order: penalties,
DRY, top-n-sigma, top-k, typical-p, top-p, min-p, XTC, temperature
(`crates/frink-models/src/sampling.rs`). All nine run by default; the
four with no OpenAI equivalent sit at neutral values that make them
no-ops. The repetition penalty is applied once per candidate, not once
per occurrence.

`--samplers` sets the order as a semicolon-separated list; the default
is `--samplers "penalties;dry;top_n_sigma;top_k;typ_p;top_p;min_p;xtc;temperature"`.
llama.cpp's aliases parse (`top-k`, `nucleus`, `temp`, `typical`).
`--sampler-seq` gives the chain in llama.cpp's characters
(`edskypmxt`); an unknown character is refused where llama.cpp warns
and drops it. `penalties` must come first and `temperature` must be
present. A sampler frink does not implement is refused by name, never
skipped: `mirostat` (upstream runs it in place of the chain) and
`infill` (needs the model's FIM tokens).

**Dynamic temperature.** `--dynatemp-range N` turns the temperature step
into llama.cpp's `temp_ext`: each token's temperature is
`lo + (hi - lo) * (H / ln n)^exp` with `lo = max(0, temp - N)` and
`hi = temp + N`, where `H` is the entropy of the candidates that reached
the step and `n` how many there are; `--dynatemp-exp` is `exp`
(default 1). The
step is checked against libllama at the pin
(`tools/oracle/temp_ext.c`). A range of 0 or below is off. With
`--temp 0` or below it is refused: llama.cpp samples there and frink
decodes greedily.

**Mirostat.** `--mirostat 0` (the default) is accepted, and so are
`--mirostat-lr` and `--mirostat-ent`, which upstream reads only under
Mirostat and which therefore change nothing at `0` there either.
`--mirostat 1` and `2` are refused by name: upstream replaces the whole
chain with a stateful sampler frink does not have.

**Logit bias.** `-l` / `--logit-bias TOKEN_ID(+/-)BIAS` (repeatable,
`15043+1`, `15043-1`, `15043-inf`) is parsed as llama.cpp's stream
parser reads it, so `15043 + 1.5` and trailing text after the number
parse too, and is added to the logits before the penalties, where
upstream's chain puts it. Biases on one id add; an id outside the
vocabulary moves nothing, as upstream. A `nan` or `+inf` bias and a
hexadecimal number are refused, where upstream accepts them.

A checkpoint can name tokens it must never sample, in
`tokenizer.ggml.suppress_tokens` (Gemma 4 Unified, MiniMax-Text-01 and
MiniMax-M1 from llama.cpp's converter). They are banned with the biases,
as upstream, on `frink` and on every generation route of the server, and no
bias brings one back. A key that is not an array of INT32 refuses the file.
With such a file the greedy choice is made on the host, not on the GPU.

llama.cpp's negative values parse: `--seed -1`, `--top-nsigma -1`,
`--dry-penalty-last-n -1`, `--dynatemp-range -1`. They were refused as
an unknown flag `-1` before.

**Speculative decoding.** `-md` / `-d` / `--model-draft FILE` loads a
smaller GGUF of the same family and tokenizer that proposes tokens; the
target verifies them in one batched pass. A proposal is kept only when
it is the token the target's own sampler draws there, as in llama.cpp, so
a seed gives the text it gives without `-md`, at every temperature and
under `--grammar`, `--grammar-file`, `-j` and `--logit-bias`. A near tie
can still turn, as on the server
([`API.md`](API.md#speculative-decoding)). An autoregressive draft
proposes its likeliest token. llama.cpp's other mode, which samples the
draft and verifies it by rejection, is not implemented.

`--spec-draft-n-max` (default 3, as upstream) sets tokens proposed per
verification step, `--spec-draft-n-min` (default 0) drops a shorter
draft, and `--spec-draft-p-min` (default 0, never) stops a draft once
its own confidence drops below it. The pre-rename spellings
(`--draft-max`, `--draft`, `--draft-n`, `--draft-p-min`) still work.

A DFlash, DFlash2 or DSpark draft (`general.architecture` = `dflash`, as
llama.cpp's converter writes them) is detected from the file, and its
tensors say which of the three it is. `--spec-type draft-dflash` runs any of
them, `draft-dflash2` and `draft-dspark` refuse a draft of another kind, and
`draft-simple` asks for an autoregressive draft. The draft reads the target's
residual stream and drafts a whole block in one pass; `--spec-draft-n-max` is
clamped to its trained block minus one, or to the whole block for a DSpark
draft that samples from its anchor. A DSpark draft biases each token by the one
before it, and holds `--spec-draft-p-min` against its confidence head; without
one, a value above 0 is refused, as in llama.cpp. Refused:
a draft whose widths, token table or target layers do not fit the target or
that reads the target's attention input, DSpark on a DeepSeek-V4 or Mistral
Large 4 backbone or with a recurrent Markov head, and LiLiCorr. The
optional parts of a draft are read when the file has them: attention
biases, a per-head attention gate, `fc_norm`, either GELU,
`attention.rope_pattern`, a reduced vocabulary (`d2t`), a norm on the token
embeddings, an embedding per mask, and no QK norm. The draft works on the
target's token ids, so the tokenizers named in the two files are not compared,
as in llama.cpp. A target that evicts behind a sliding window drafts no more
than its caches can take back.

A target with recurrent (Mamba) layers is served (its caches are
checkpointed around each verify batch). `-md` is refused without a
prompt, when the draft
has recurrent layers, and when an autoregressive drafter's KV would
live on the device (a Metal or CUDA drafter; `--device cpu` runs it).
`frink-server` takes `-md` too, and drafts by prompt lookup without it
(see [Server flags](#server-flags)).

**Drafting without a second model.** `--spec-type` takes llama.cpp's
comma-separated list, on `frink run` and on the server:

| Type | Drafts | Sizes (default) |
|---|---|---|
| `ngram-simple` | what followed the newest tokens the last time they came up | `--spec-ngram-simple-size-n` (12), `--spec-ngram-simple-size-m` (48) |
| `ngram-map-k` | the same, through an index, and never more than was kept of the key's last draft | `--spec-ngram-map-k-size-n` (12), `--spec-ngram-map-k-size-m` (48) |
| `ngram-map-k4v` | the most frequent of up to four continuations, if it is at least twice as frequent as the others together | `--spec-ngram-map-k4v-size-n` (12), `--spec-ngram-map-k4v-size-m` (48), `--spec-ngram-map-k4v-min-hits` (1) |
| `ngram-mod` | from one hash table that all requests of a server share | `--spec-ngram-mod-n-match` (24), `--spec-ngram-mod-n-min` (48), `--spec-ngram-mod-n-max` (64) |
| `ngram-cache` | up to 8 tokens, from counts of what followed each run of 1 to 4 tokens | none |

`size-n` and `n-match` are the tokens looked up, `size-m` and `n-max` the
most drafted. `--spec-default` is `--spec-type ngram-mod`. Several types may
be given, among them `draft-mtp`, or with `-md` one of `draft-simple`,
`draft-dflash`, `draft-dflash2`, `draft-dspark` and `draft-eagle3`: in each
round the first with a draft wins, in the order of this table whatever the
order given, and the draft model last. `none` drafts nothing. The drafts are
llama.cpp's, held to it by a recorded test, but for three things that cannot
change an answer: maps and counts start anew with each request, where
llama-server keeps a slot's; equally frequent continuations in `ngram-cache`
go to the one seen first; and the lookup files (`-lcs`, `-lcd`) are not read.

**Drafting with the model's own head.** `--spec-type draft-mtp`, or
`--mtp`, drafts with the multi-token-prediction (MTP) block some files carry
after their layers, on `frink run` and on the server. The head reads the
target's last hidden row and drafts one token at a time from its own.
`--spec-draft-n-max` and `--spec-draft-p-min` apply. It needs no `-md`; a
`-md` file whose last block is a head is used as one, and may hold the head
alone. It runs for `cohere2moe`, `glm4moe`, `mellum`, `qwen35`, `qwen35moe`,
`qwen3next` and `qwen4exp`, with the drafts held to libllama's
(`tests/mtp_graphs.rs`, `tests/qwen4exp_mtp.rs`).
Refused by name: another family's head, a file with more than one MTP block,
and a head with a reduced vocabulary (`d2t`). `--mtp` does not download a head
that a `-hf` repository keeps in a separate file; give it with `-md`.

**Drafting for Gemma 4.** `--spec-type draft-mtp -md FILE` drafts with the
target's assistant (`gemma4-assistant`), on `frink run`. It is a small model
with no cache: it reads the target's token table, its last hidden row and the
K/V of its last two layers. The type has to be named, as for EAGLE-3. The
drafts are held to libllama's (`tests/gemma4_assistant_graphs.rs`).
`--spec-draft-n-max` and `--spec-draft-p-min` apply. It changes no answer and
saves no time yet: the engine has no batched forward on the CPU, so a block is
verified one token at a time. Refused by name: a target on Metal, whatever its
matrices are stored as and with or without `attn_v`, since its K/V and hidden
rows stay on the device (`-ngl 0` runs it on the CPU); an assistant made for
another target; and the server.

**Drafting with EAGLE-3.** `--spec-type draft-eagle3 -md FILE` drafts with a
one-layer model trained for one target. It reads the input of three of the
target's layers and drafts one token at a time from its own row, in a single
line as llama.cpp's does and not a tree. The type has to be named: llama.cpp does not tell such a file apart, and
`-md` alone is refused with the option to add. `--spec-draft-n-max` and
`--spec-draft-p-min` apply. The file's own token table, output head, reduced
vocabulary (`d2t`), Llama 3 rope factors and both norm options are read, with
the drafts held to libllama's (`tests/eagle3_graphs.rs`). Its layer runs on the
CPU's KV whatever the target's device. Refused by name: a draft of more than one
layer, other rope scaling, and one that reads the stream after the target's last
layer. frink does not convert a safetensors EAGLE-3 checkpoint; use llama.cpp's
converter.

Refused by name: the type frink does not have (`draft-lilicorr`), a size whose
type is not asked for, a type that drafts with a model of its own without `-md`,
and `-md` beside types that do not
use it. `--spec-ngram-simple-min-hits` and `--spec-ngram-map-k-min-hits` are
read and change nothing, as in llama.cpp.

`frink speculative` is a demo on synthetic random weights that drafts
by n-gram lookup; its hit rate says nothing about a real drafter.
`--ngram-size` (default 4) is the n-gram length and `--max-draft-len`
(default 8) caps tokens drafted per step.

**Devices.** `--device none` (or `cpu`) and `-ngl 0` force CPU, Vulkan
included. `--device vulkan` runs on Vulkan (a build with cargo's
`vulkan` feature). `--device rocm` runs on an AMD RDNA or CDNA GPU (a build with
`--features rocm`, which excludes `cuda`); `--list-devices` names each
visible one `ROCm<i>` with its `gfx` target. A `cuda` build refuses
`-dev rocm` and a `rocm` build refuses `-dev cuda`, by name. The default is `--device auto -ngl auto`, under which
Vulkan stays opt-in (`FRINK_VULKAN=1`). `auto`, `all`, or a count at or
above the layer count enable all supported ops on the selected backend;
a partial count is refused.

On Metal, a model whose attention the GPU stacks do not run decodes it on
the CPU. The answers are the same and it is slower, so `frink` and
`frink-server` say so once at load, with the reason:
`attention runs on the CPU while decoding: K and V heads differ in width`.
The line is about decoding only: the prompt's attention and the matrix
products may still run on the GPU. CUDA, ROCm and Vulkan builds do not
print it, and neither do the architectures with an engine of their own.

### Chat vs completion

- Default: the prompt is rendered through the GGUF's own
  `tokenizer.chat_template` by the same Jinja2 evaluator `frink-server`
  uses, so the CLI and `/v1/chat/completions` frame a conversation
  identically. No template falls back to ChatML (as llama.cpp
  `--jinja`), or to role-labeled lines for a byte tokenizer. A template
  that does not compile is an error.
- `trim_blocks` and `lstrip_blocks` are on, as in llama.cpp. Real
  templates are pinned against jinja2 goldens
  (`python3 scripts/chat_template_goldens.py` regenerates them), and
  CI's oracle job renders every template llama.cpp bundles; refusals
  there are listed in `EXPECTED_REFUSALS`.
- Every render carries what llama.cpp's do, under the request's own
  kwargs: `enable_thinking`, `date_string` and `datetime` (local time,
  as is `strftime_now`), `reasoning_strength` from `reasoning_effort`,
  and the four spellings of `preserve_reasoning`. `enable_thinking` is
  `true` where the template supports thinking, on `frink run` and
  `frink-server` alike; `-rea off` turns it off.
- One deviation: whether a template supports thinking is decided by
  asking whether turning thinking on changes what follows the user's
  turn, a simpler test than llama.cpp's template analysis. A family
  whose llama.cpp handler says so outright is thinking-capable as there:
  Apertus 1.5, whose switch only rewrites its system block. On every
  template llama.cpp bundles the answers agree wherever it reaches the
  prompt (`llama_renders::census` checks this in CI). A template outside
  that set can get the other default.
- Maps keep their key order, as in llama.cpp. `{{ x }}` and
  `x | string` print a list or map in Python literal syntax
  (`{'type': 'function'}`); `x ~ y` joins minijinja's JSON-like text.
- A conversation is reshaped where llama.cpp reshapes it
  (`frink_models::chat_template::reshape`): a system turn the template
  does not show folds into the next message; a replayed call's
  `arguments` stay a JSON string unless the template reads them as an
  object; Apertus 1.5, Ministral 3, Devstral, K2 Horizon, Gemma 4's
  older template and TranslateGemma get their llama.cpp handler's shape
  (Apertus 1.5's assistant turns become `thoughts` / `response` /
  `tool_calls` blocks, so kept reasoning is rendered). frink learns
  both properties at load by checking what a render prints, where
  llama.cpp checks what it reads.
- One deviation: a string plus an undefined value, or plus `none`, is
  an error, as in jinja2, where llama.cpp reads the missing side as
  empty. frink refuses the request with a 400 naming the template line.
  Two bundled templates reach it: Firefunction v2 on every request, and
  Command R+ (tool use) when a tool parameter has no description. The
  render census lists them under `deviation:string-plus-undefined`
  (#522).
- An unimplemented Python method is an error, as is mutating a list
  outside a `namespace(...)`. `.format()` takes bare `{}` placeholders
  and `.replace()` takes no count, as in llama.cpp.
- `-st` / `--single-turn`: accepted so a llama.cpp command line runs
  unchanged; a no-op, since `frink run` generates once and exits. It
  keeps the chat template; it is not `--no-cnv`.
- `--no-cnv`: raw prompt (classic completion). BOS is still added under
  the same rule.

### Who adds BOS

The chat template owns BOS when it prints one (most upstream templates
open with `{{ bos_token }}`, which encodes to the BOS *id* because
special-token markers are parsed, as llama.cpp's `parse_special = true`);
otherwise the loader does (Unsloth exports strip it, as does
TinyLlama's template). frink adds the id *idempotently*
(`frink_models::tokenizer::prepend_bos`), since this varies per
checkpoint. Whether BOS is added at all is llama.cpp's `add_bos` rule
(`tokenizer.ggml.add_bos_token` if present, else SPM → yes / BPE → no).
Qwen2's `bos_token_id` is never prepended.
`cargo test -p frink-models --test bos_policy -- --ignored --nocapture`
asserts at most one leading BOS id on every local checkpoint.

### When generation stops

On the whole end-of-generation set: the `eos`/`eot`/`eom` metadata ids
plus every vocabulary entry on llama.cpp's literal EOG list
(`<|eot_id|>`, `<end_of_turn>`, `<|im_end|>`, `<turn|>`, …) and the
fill-in-the-middle separators, less the two texts llama.cpp takes out
([API.md](API.md#where-a-completion-stops)), not
`tokenizer.ggml.eos_token_id` alone (a Llama-3 checkpoint's is
`<|end_of_text|>` while its turns end with `<|eot_id|>`).
`--ignore-eos` bans the whole set, so the next best token is taken in its
place, and is refused beside a grammar or a JSON schema, as in llama.cpp.
`frink-server` uses the same set.

A run also ends, with an error and a failure as its exit status, where the
model's scores hold a NaN or +infinity, or nothing finite: the model's
numbers left their range on that backend, and there is no token to draw.
The error names the position. What was printed stays. llama.cpp goes on
there (ADR 0009, #1205).

### T5

An encoder-decoder file (`t5`) runs on `frink -m`. The prompt goes to the
encoder, so it does not take room from the answer: that ends where the
decoder has filled `-c`. The prompt has to be shorter than `-c` too, and
goes through in one pass. llama-completion needs `-ub` raised for one of
more than 512 tokens; frink does not. A prompt with no tokens is an error.

`frink parity` compares such a file. `bench`, `batched-bench`, `verify`,
`layer-divergence`, `perplexity`, `imatrix`, `quant-sensitivity`, a drafter
(`-md`, `--mtp`, `--spec-type`), `--lora`, `--mmproj`, the server and the
`frink-inference` crate refuse it by name.

### Image input

```bash
./target/release/frink -m Qwen2-VL-2B-Instruct-Q8_0.gguf \
  --mmproj mmproj-Qwen2-VL-2B-Instruct-f16.gguf --image cat.jpg \
  -p "What is in this picture?" -n 64 --temp 0
```

`--mmproj FILE` (`-mm`) loads a multimodal projector: `qwen2vl_merger`,
`qwen2.5vl_merger`, `qwen3vl_merger`, `gemma3`, `pixtral`, `mlp`
(LLaVA 1.5 and 1.6, Yi-VL), `idefics3` (SmolVLM,
SmolVLM2), `internvl` (InternVL 2.5 and 3), `resampler` (MiniCPM-V 2.5
to 4.5, and MiniCPM-o's images), and `muse-glimmer` and
`muse-glimmer-1.5` are served, every other
projector is refused by name. `--image FILE` is repeatable and each
value is split at commas as llama.cpp splits it (`"a,b.png"` quoted
keeps its comma). As in `llama-mtmd-cli`, a prompt without
`<__media__>` gets one in front per image; a prompt that holds the
markers places the images there, in the order given (a marker count
that is not the image count is refused). Any number of images, as
upstream: `--image a.png --image b.png,c.png` is three. Each image is
encoded on its own and decoded at the running position, which it
advances by its longer side (Qwen, M-RoPE) or by its row count
(Gemma 3, whose image rows are also decoded with causal attention
off, as libmtmd decodes them; Pixtral, whose rows include an
`[IMG_BREAK]` after each row of the image, and `[IMG_END]` after it;
LLaVA, one row per patch and no marker on either side; Muse Glimmer, one
row per two by two patches). `idefics3` cuts
each image into a grid of tiles and an overview, each encoded and
decoded on its own behind the text that names its row and column;
`internvl`, and `mlp` for a LLaVA 1.6, do the same with no text between
them, and leave an image no larger than a tile whole; `resampler` has the
overview first, slices that keep their own aspect, and each in the markers
its version takes. A
prompt whose images do not fit `-c` is refused before any is encoded. The prompt then goes through the chat
template (or is taken raw under `--no-cnv`), is split at the markers,
and its text is tokenized with special tokens parsed and BOS added as
`mtmd_tokenize` adds it: in front, even when the template printed one,
as llama.cpp does. Under M-RoPE an image's rows fill the cache but
advance the position by its longer side only, and the timing line's
prompt count is cache rows.

Images are PNG or JPEG, decoded to the bytes llama.cpp's decoder
(Wuffs) gives. Refused by name: GIF, BMP, Netpbm, TGA, WebP, video,
audio, CMYK JPEGs, an image over 8192 x 8192 pixels, `--image`
without `--mmproj`, an image with a draft model or on
a dedicated engine other than Qwen4, a projector whose rows are not the model's width,
and any image on a CUDA, ROCm or Vulkan build until their part of step
6 of [`plans/multimodal.md`](plans/multimodal.md). A Metal build
decodes the text tower through the image on the device with `-ngl`
(on the host with `-ngl 0` or `-dev none`).

Where the vision encoder runs is llama.cpp's `--mmproj-offload`, on by
default: on a Metal build it runs on Metal, and `--no-mmproj-offload`,
`-dev cpu` or `-dev none` keep it on the CPU. `-ngl` does not move it,
as upstream: `-ngl 0` decodes the text on the host and still encodes
the image on the GPU. A CPU build encodes on the CPU. The run prints
`frink: vision encoder on Metal` (or `CPU`) when it encodes an image.
The Metal encoder's embeddings are the CPU's within the device's
rounding ([`plans/multimodal.md`](plans/multimodal.md), step 6b).
Given no `--mmproj`, the run is text only. An mmproj file beside the
model is named on stderr, by the server too.

## Matching llama.cpp's launcher

llama.cpp's 0.4 launcher is `llama <command>`; the same command lines
work here:

| `llama` | `frink` |
|---|---|
| `llama cli -m model.gguf -p "Hi" -st` | `frink cli -m model.gguf -p "Hi" -st` |
| `llama serve -m model.gguf` | `frink serve -m model.gguf` |
| `llama download …` | `frink download …` |
| `llama version` | `frink version` |
| `llama licenses` | `frink licenses` |
| `llama help` | `frink help` |

`cli` is an alias of `run`. `version` and `licenses` exist as
subcommands as well as `--version`.

`frink serve` logs to stderr in llama.cpp's shape
(`0.00.910.529 I srv  frink_server: model loaded`); the
`frink.server.ready` JSON line stays on stdout (see
[Running under a supervisor](#running-under-a-supervisor)).

The run output carries llama.cpp's block (`build`, `model`, `ftype`,
`modalities`), plus a `device` row, and closes with
`[ Prompt: X t/s | Generation: Y t/s ]`. The prompt rate is timed after
the warm-up pass, as llama.cpp's is.

## Other commands

```bash
./target/release/frink version
./target/release/frink licenses
./target/release/frink inspect models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf
./target/release/frink inspect-plan models/olmoe-1b-7b-0924-q4_0.gguf --strict
# Plan against a backend's real memory budget; reports the largest context that fits
./target/release/frink inspect-plan model.gguf --backend metal --ctk f16
./target/release/frink caps
./target/release/frink caps --kernels      # kernel coverage per kind and backend
./target/release/frink archs
./target/release/frink presets
./target/release/frink smoke glm-5.2

# Kimi K3 safetensors directory (large checkpoint, see MODELS.md)
./target/release/frink run-kimi /path/to/kimi --prompt "Hi" --max-new-tokens 32
```

- `inspect-plan --context N` sizes each request's KV cache for `N`
  tokens (default: the model's `{arch}.context_length`).
  `--concurrency N` (default 1) budgets that many caches.
  `--expert-cache-bytes N` streams routed experts through a bounded
  cache of `N` bytes. The output ends with the kernel coverage of the
  file's quantized tensors on `--backend`: one line per kind and op
  that falls back to the host (or, on CPU, has no integer `vec_dot`).
- `caps --kernels` prints the kernel coverage matrix (every quant kind,
  backend and op) from the dispatch tables, so it is the same on every
  machine. `caps --kernels --write PATH` regenerates `docs/KERNELS.md`.
- `archs --write PATH` regenerates
  `docs/manifests/architecture_manifest.md`.
- `smoke --steps N` sets the smoke test's decode steps (default 8).
- `run-kimi` samples with `--temperature` (default `0.0`, greedy),
  `--top-p` (default `1.0`), `--top-k` (default `0`, off),
  `--repetition-penalty` (default `1.0`, off; looks back 64 tokens) and
  `--seed` (default `0`); `--max-new-tokens` defaults to 64. It stops
  at the end tokens `tokenizer_config.json` names and at `config.json`'s
  `eos_token_id`.
- `run-real PATH --fixture dense|moe --token N --pos N` prints one
  decode step's logits for the synthetic test fixtures.

## Serving benchmark (`serve-bench`)

`frink bench` measures kernels with no HTTP; `frink serve-bench`
measures a running `frink-server` under concurrency.

```bash
# Start the server first.
FRINK_MODEL_PATH=model.gguf ./target/release/frink-server &

./target/release/frink serve-bench --requests 64 --concurrency 8 --output-len 128
./target/release/frink serve-bench --concurrency 16 --json

# What the prefix cache saves: one system prompt, many questions.
./target/release/frink serve-bench --shared-prefix 4000 --requests 32
./target/release/frink serve-bench --shared-prefix 4000 --cache-salt tenant-a
```

Every request runs at temperature 0, top-k 1, `ignore_eos` and an exact
output length. The first token-bearing chunk is TTFT, later ones are
inter-token samples (keepalives and the `finish_reason` frame
excluded). Percentiles are nearest-rank over samples pooled across
requests; throughput is total tokens over the run's span. Token counts
and prefix reuse come from the server's `usage.completion_tokens` and
`usage.cached_tokens`; a buffered stream reports no TPOT, and a server
with no prefix cache says so. The rules live in
`frink_cli::bench_client`, unit-tested.

`--shared-prefix N` puts an identical `system` message of N characters
ahead of every request; without it each request gets its own filler.
`--cache-salt` puts the run in its own cache namespace.
`--prompt-chars N` (default 512) sets each prompt's length in
characters; the report gives the prompt-token count the server saw.

## Bandwidth profile (`bench-bw`)

Measures the CPU and PCIe bandwidth `frink-core`'s `qstar` uses to split
a MoE layer between fetching and computing on the CPU. Without a
profile it falls back to one fetch per layer per step.

```bash
cargo build --release -p frink-cli --features cuda
./target/release/frink bench-bw --format q4_k
./target/release/frink bench-bw --dry-run          # measure, write nothing
```

`--bytes` (default 536870912, 512 MiB, must exceed the last-level
cache) is moved per timed pass; `--reps` (default 5) passes, best kept;
`--threshold` (default `1.0`): compute on the CPU when
`cpu_bw > threshold * pcie_bw`. It writes `$XDG_CACHE_HOME/frink/benchbw/<gpu-uuid>.json`, which the
loader finds on its own; a profile whose recorded GPU name disagrees is
ignored. It refuses to write when only one side was measured (the PCIe
half needs a CUDA build), and from an unoptimized build unless
`--allow-debug-build` is given. The device-side measurement is a stub
pending a benchmark host.

## Correctness (`verify`, `parity`)

```bash
# Do frink's own backends agree? (CPU reference vs Metal, CUDA, ROCm or Vulkan)
./target/release/frink verify -m models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf \
  --backend metal --prompt-tokens 64

# Does frink agree with llama.cpp? (first-token distribution, CPU vs CPU)
./target/release/frink parity -m models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf \
  --prompt-tokens 64
```

`verify` greedy-decodes the same prompt on two frink backends and diffs
the token ids; it cannot catch a bug both share. `--backend` is `metal`
(the default), `cuda`, `rocm` or `vulkan`; one this build lacks or this
machine cannot open is refused. The CPU child turns every GPU backend
off and the candidate turns on only the named one, and a candidate
whose matvecs selected another backend is refused. `-n` /
`--n-predict` (default 24) sets how many tokens are compared; at the
first divergent token both backends' top-1 and top-2 logits and their
margin are printed, which tells a near tie from a wrong kernel. `parity` compares
against llama.cpp on the same GGUF: the tokenizer first, then the graph.

### The tokenizer half

Frink's token ids against llama.cpp's for a fixed 23-case corpus built
from what pre-tokenizer regexes differ on (digit runs, space runs,
indents, tabs, CRLF, contractions, CJK, emoji and ZWJ, Unicode
whitespace, control bytes, punctuation runs, version strings, non-Latin
scripts and non-ASCII digits, special-token markers, and words that are
vocabulary entries the merges do not reach, for `ignore_merges`). Each
diverging case prints the token index, the byte offset, the input
around it and both engines' ids and pieces. Ids are compared with `add_special = false`; the add-BOS decision and
the vocab sizes are compared separately. Both halves are always
reported, and either diverging exits non-zero.

### The logit half

`parity` feeds the same token ids to both engines and compares the
logit distribution at the last prompt position: KL both ways, total
variation, max |delta p|, top-k overlap, and where llama's top-1 ranks
for frink. Verdicts:

| Verdict | Meaning |
|---|---|
| `MATCH` | same distribution to within f32 accumulation-order noise |
| `DRIFT` | same top-1, distributions moved further than reordering explains |
| `TIE-FLIP` | top-1 differs, but llama's own top-2 margin is under the observed noise, so a tie swapped rather than the graph being wrong |
| `WRONG` | the graphs disagree, and the command exits non-zero |

On a quantized file, `WRONG` does not say which side moved; the
dequantized file arbitrates:

```bash
PYTHONPATH=$LLAMA/gguf-py python3 scripts/dequantize_gguf.py model-Q8_0.gguf /tmp/model-f32.gguf
./target/release/frink parity -m /tmp/model-f32.gguf   --dumper target/llama_logits --dump-logits /tmp/f32
./target/release/frink parity -m model-Q8_0.gguf       --dumper target/llama_logits --dump-logits /tmp/q8
# KL(f32.llama || q8.llama) is the reference's own quantization loss;
# KL(f32.llama || q8.frink) is frink's; KL(f32.llama || f32.frink) is the graph.
```

Two dumpers do not settle it either when both libllama builds run the
same 8-bit activation quantizers: their spread then misses what a
flipped quant step does. Gemma-4-E2B Q4_K_M on a 1343-token prose
prompt (#634) read `WRONG` at KL 1.2e-1 against two references 1.1e-3
apart, and its decode steps up to 1.3e-1. On the dequantized file the
same prompt is KL 2.8e-6, and 8.2e-5 over 16 decode steps; llama.cpp's
own quantization loss there is 3.7e-2 and frink's 2.8e-2. The graph
was right; `attention_scale = 1` amplifies each engine's flips.

`LLAMA_LOGITS_FLASH_ATTN=0` turns flash attention off on BOTH sides when
the cache is f32. Over another cache frink keeps it on, and the engines
with a softmax of their own (MLA) follow neither setting; the
report's `attention:` line says whether the two sides ran the same
graph. llama.cpp turns flash attention off for Grok by itself.
`FRINK_CTK` sets the K cache type and `FRINK_CTV` the V cache
type on BOTH sides, each `f16` when unset: `FRINK_CTK=f32 FRINK_CTV=f32`
runs an f32 K/V cache, `FRINK_CTK=q8_0 FRINK_CTV=q8_0` a q8_0 one, and
the pair may differ; the dumper reads the same two variables.
`FRINK_ROPE_SCALING`, `FRINK_ROPE_FREQ_BASE`, `FRINK_ROPE_FREQ_SCALE`,
`FRINK_YARN_ORIG_CTX`, `FRINK_YARN_EXT_FACTOR`, `FRINK_YARN_ATTN_FACTOR`,
`FRINK_YARN_BETA_SLOW` and `FRINK_YARN_BETA_FAST` are `frink run`'s RoPE
overrides on both sides the same way (`--rope-scale N` is
`FRINK_ROPE_FREQ_SCALE=1/N`); `frink parity`'s logits comparison is the
only frink command that reads them, and the others that load a model
through the same path refuse them.
With `FRINK_METAL=0` on a 119-token prose prompt and an 8-step decode
(#404): TinyLlama-1.1B BF16 under `FRINK_ROPE_FREQ_BASE=50000` and under
`FRINK_ROPE_FREQ_SCALE=0.25` is KL 0 at the first token and every step,
as is Llama-3.2-1B BF16 (its `rope_freqs.weight` composed with the
override) under `FRINK_ROPE_FREQ_SCALE=0.5 FRINK_ROPE_FREQ_BASE=200000`.
Three YaRN settings on TinyLlama (`FRINK_ROPE_SCALING=yarn` with
`FRINK_ROPE_FREQ_SCALE=0.125 FRINK_YARN_ORIG_CTX=256`; with every YaRN
float set; with `FRINK_YARN_EXT_FACTOR=0 FRINK_YARN_ATTN_FACTOR=0.8`)
are KL 1.3e-5 to 1.8e-5 at the first token and 1.2e-4 at worst over the
decode: frink folds the ramp into per-band divisors where ggml computes
it in the kernel. Each override moves libllama's own first-token
distribution by KL 3.6e-2 to 3.3 from the unoverridden run, so none of
those numbers is a comparison of two unchanged models;
`FRINK_ROPE_SCALING=none FRINK_ROPE_FREQ_SCALE=0.5` moves it by 0, as
`none` forces the scale to 1.
Qwen3-1.7B Q8_0 with `FRINK_METAL=0 FRINK_CTK=q8_0 FRINK_CTV=q8_0` is
KL 0 against libllama at the pin: first token and a 16-step decode on a
5-token prompt, first token and an 8-step decode on a 300-token one
(#535). The pairs that differ are the same (#788): `q8_0`/`f16`,
`f16`/`q8_0`, `f32`/`q8_0` and `q8_0`/`f32` are KL 0 on both prompts,
first token and decode; `f32`/`f16` and `f16`/`f32` are KL 0 at the
first token and match uniform `f16` to the bit on the decode steps,
where uniform `f16` is itself 4.6e-7 at worst on the 300-token prompt,
since llama.cpp casts the `f32` half to `f16` before flash attention.

`LLAMA_LOGITS_THREADS=1` runs the reference on one thread. Where a decode
step attends over 512 cells or more, llama.cpp's answer follows its thread
count (ADR 0009, split-KV), and on a quantized file that can read as WRONG.

A Metal run is judged against a Metal reference. ggml-metal multiplies
a quantized weight by f32 activations where ggml-cpu first quantizes
them to the kind's `vec_dot_type`, so frink's Metal path (which does
what ggml-metal does) is a different computation from llama.cpp's CPU,
and a recurrent model can amplify that past the WRONG line. Build a
second dumper against a libllama with Metal and set
`LLAMA_LOGITS_NGL=99`: each dumper offloads that many layers where its
libllama has a GPU backend and stays on the CPU where it has none, so
the two references measure the backends' own distance and the verdict
says which one frink sits at.

```bash
cmake -B /tmp/llama-metal -DGGML_METAL=ON -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF $LLAMA
cmake --build /tmp/llama-metal --target llama -j8
LLAMA_CPP_PREFIX=/tmp/llama-metal LLAMA_CPP_SOURCE=$LLAMA \
  LLAMA_LOGITS_OUT=target/llama_logits_metal bash tools/build_llama_logits.sh
LLAMA_LOGITS_NGL=99 FRINK_METAL=1 ./target/release/frink parity -m model.gguf \
  --dumper target/llama_logits_metal --dumper target/llama_logits
```

`parity` runs Metal as `run -ngl 99` does, attention included (#1163),
and says where frink's attention was computed, as the kernels noted it:
`on the GPU`, `on the CPU`, or `on the GPU, and in part on the CPU` for
a model with layers the Metal stacks refuse. There is one line for the
prompt and one for the decode half. `FRINK_METAL_ATTN=0` gives the
unfused path ([`CONFIG.md`](CONFIG.md)).
For an engine without a Metal path, which `run -ngl 99` refuses, the
backend it names is the CPU.

An answer with a NaN or an infinity has no distribution. `parity` then
stops with an error that names the side, the position and the first such
token, instead of a verdict.

On `qwen35_q8_tiny` (#714) the two llama.cpp backends are KL 7.2e-2
apart on the oracle's 6-token prompt, and frink's Metal path is
KL 1.1e-12 from llama.cpp's Metal one (32 greedy steps, worst 6.3e-10,
on an M5), where against the CPU reference it reads WRONG. The `qwen35_tiny` F32
twin is MATCH against the CPU reference from Metal too: the gap is the
activation precision of the quantized matmuls, nothing in the delta
net.

`parity` takes the integer-dot tier as `frink run` and the server do,
so frink quantizes prefill and decode activations to each kind's
`vec_dot_type` (`Q8_0` / `Q8_K`) the way llama.cpp's CPU backend does,
on every host, and prints which activations they used (`frink
activations prefill int8, decode int8`). `FRINK_CPU_INT_DOT=0` compares
frink's f32 path instead, which is not llama.cpp's arithmetic.

### Per layer (`--dump-tensors`)

`--dump-tensors DIR` makes both engines write the prompt's
intermediates under llama.cpp's tensor names (`attn_norm-N`, `Qcur-N`,
`kqv_out-N`, `attn_out-N`, `ffn_inp-N`, `ffn_norm-N`, `ffn_out-N`,
`l_out-N`, `result_norm`) and prints, per tensor, the relative L2
distance of frink's from llama.cpp's: over all rows, for the worst row,
and for the output row. The dumper writes through llama.cpp's eval
callback (`LLAMA_LOGITS_DUMP_TENSORS`, `tools/llama_logits.c`), and
`parity` checks its logits are unchanged by it. Generic decoder only,
on the CPU.

An op whose distance jumps from its input's is where the difference
enters. On int8-activation paths it grows layer by layer after the
first rounding flip; compare the second dumper's library the same way
to see the spread between two llama.cpp builds.

### The decode half, and token ids

`--decode-steps N` adds a greedy decode of N steps: llama.cpp feeds back
its own argmax and frink is fed the same tokens, so every step compares
two distributions over one context. The worst step is the verdict.

Each step is judged by the logit half's rule, with every `--dumper`:
the WRONG line is the spread the references measure between themselves
at that step, never under 1e-2. With one reference, a K-quant checkpoint
has no KL line, and only a top-1 flip that is not a tie is `WRONG`.
frink follows the first dumper's tokens. Each further dumper runs its
own greedy decode, so it counts at a step only while its argmax at
every earlier step was the first dumper's. Each non-MATCH step line
prints its WRONG line and how many references it rests on.

The second reference matters most here. A greedy decode can reach a
step where any change in arithmetic moves the distribution a lot. On
Qwen3.8-27B-UD-Q4_K_M with `--prompt-tokens 512` (#776), two builds of
the same pinned llama.cpp, `GGML_NATIVE` off and on, are KL 6.9 apart
at decode step 5 and disagree on its top-1. frink is 6.3e-3 from the
native build there. One such step at a 64-token prompt moves frink by
KL 2.0e-1 between its int8 and f32 activations, and llama.cpp by
6.4e-3 with flash attention on or off. A second build of the same
commit is enough:

```bash
cmake -B /tmp/llama-native -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
  -DGGML_METAL=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF \
  target/oracle/$(cat tools/llama_cpp_pin)/src
cmake --build /tmp/llama-native --target llama -j8
LLAMA_CPP_PREFIX=/tmp/llama-native \
  LLAMA_CPP_SOURCE=target/oracle/$(cat tools/llama_cpp_pin)/src \
  LLAMA_LOGITS_OUT=target/llama_logits_native bash tools/build_llama_logits.sh
./target/release/frink parity -m model.gguf --decode-steps 8 \
  --dumper target/oracle/$(cat tools/llama_cpp_pin)/llama_logits \
  --dumper target/llama_logits_native
```

Two builds still do not bound every step. Like the logit half, their
spread misses what a flipped activation-quant step does (see above).
On that file with a 64-token prompt, decode step 4 reads `WRONG` against
both builds: KL 4.4e-2, line 2.2e-2. The same context prefilled as 68
tokens shows why. At the output row frink is closer to the oracle build
than the other build is up to layer 24 (relative L2 at `l_out-0`:
5.7e-6 against 7.4e-4; at `l_out-24`: 2.2e-2 against 4.1e-2). From
there the row amplifies every difference. At `result_norm` the two
builds are 48% apart and frink is 68% from the oracle. Metal frink,
with f32 activations, reads DRIFT there at KL 1.1e-2. On the decisive
top-1/top-2 pair, frink's
logit gap of 4.53 sits between the builds' 5.19 and 3.79. The
dequantized file is the arbiter there, and at 27B it does not fit this
host.

`--tokens 3,7,11` compares on those ids and skips the tokenizer half,
for synthetic fixtures whose vocabularies libllama cannot load.
An id outside the model's vocabulary is refused by name, as `frink` does.

### The oracle over every fixture

`scripts/oracle.sh` is CI's `oracle` job, and runs on a laptop (CPU
only, a few minutes once libllama is built):

```bash
scripts/oracle.sh                       # llama.cpp at tools/llama_cpp_pin
scripts/oracle.sh --llama-ref master    # drift report; add --report-only to exit 0
scripts/oracle.sh --golden-tol 1e-3     # on a laptop: ignore the ISA spread
```

It builds libllama at the pin under `target/oracle/<sha>/` (from a
local `.scratch/llama.cpp*` clone holding the commit, else GitHub),
regenerates every fixture and golden, then runs `parity --tokens
--decode-steps 32` on every fixture. It fails when a regenerated file
differs from the committed one, or an outcome differs from
`tools/oracle/fixtures.tsv`. `tools/oracle/goldens.tsv` names each
golden's dumper invocation; `tests/oracle_manifest.rs` fails one with
no row. The committed goldens are CI's answer (`GGML_NATIVE=OFF`);
another host differs by up to about 4e-4, so commit goldens only from
CI's `oracle-rewritten-goldens` artifact.

### The reference dumper

Both halves need it. It is C, outside the cargo workspace, linked
against llama.cpp's own library:

```bash
./tools/build_llama_logits.sh          # -> target/llama_logits
LLAMA_CPP_PREFIX=/path/to/llama.cpp ./tools/build_llama_logits.sh
```

`cargo clean` removes it. Point `--dumper` or `FRINK_LLAMA_LOGITS` at a
build elsewhere. A dumper with no `--tokenize` mode is too old, and
`parity` says so. `cargo test -p frink-cli -- --ignored
frink_and_llama_cpp_tokenize_the_corpus_identically --nocapture` sweeps
the tokenizer half over every checkpoint under `models/`, skipping by
name those missing or that `libllama` cannot load.

## Diagnostics (`layer-divergence`, `quant-sensitivity`)

`verify` says *which token* two backends stopped agreeing on;
`layer-divergence` says *which layer*.

```bash
./target/release/frink layer-divergence -m models/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
  --backend metal --prompt-tokens 16
```

It runs one prefill per backend (a child process each), reads every
layer's KV back and prints the spread and mean of the per-head
magnitude ratios. A first divergence at layer L puts the fault in layer
L's norm/QKV projection or in its input. `--tol` defaults to `1e-3`.
`--at all` (default) scores every prompt position, `--at last` only the
final one. MoE checkpoints also get the total-variation distance between
the backends' expert-selection histograms (`no counts`: one side
recorded none). Its children are routed as `verify`'s are, and
`--backend` takes the same names plus `cpu`, the self-test, where every
ratio must be exactly 1.

```bash
./target/release/frink quant-sensitivity -m models/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
  --candidate q4_0 --prompt-tokens 16 --top 10
```

`quant-sensitivity` round-trips one tensor at a time through a
candidate format, scores `relative_mse` per block, swaps it into the
loaded model and reports the next-token KL (nats), with a rollup of each
tensor family's share. It runs on CPU, one forward pass per tensor, and
refuses to start with `FRINK_CPU_INT_DOT=1`. `--layers 0:4` restricts
the sweep; on a MoE checkpoint `--experts N` (default 1) probes the
first `N` routed experts of each layer.

## Perplexity (`frink perplexity`)

llama.cpp's `perplexity` tool: corpus evaluation, and the acceptance
test for the quantizer.

```bash
frink perplexity -m model.gguf -f corpus.txt --ctx-size 512
```

On CPU it lands within a fifth of one standard error of
`llama-perplexity` on the same corpus and checkpoint (SmolLM2-135M,
Qwen3-0.6B, TinyLlama-1.1B). frink reads slightly lower on quantized
files because it keeps activations in f32.

The method is `tools/perplexity/perplexity.cpp`'s (non-overlapping
windows of `--ctx-size`, the second half of each scored). Deviations: one `forward_batch` per window rather than
an `n_batch` split, and the output head runs at every position.
`--ppl-stride`, HellaSwag, WinoGrande, multiple-choice and
KL-divergence are not implemented. Metal and CUDA perplexity is
unevidenced.

## Masked diffusion (`frink diffusion`)

llama.cpp's `llama-diffusion-cli`, for the text models that start from
an answer of masks and fill it in: Dream (`dream`) and LLaDA (`llada`).

```bash
frink diffusion -m dream.gguf -p "Write a haiku" -ub 512 \
    --diffusion-eps 0.001 --diffusion-steps 256 --diffusion-visual
frink diffusion -m llada.gguf -p "Write a haiku" -ub 512 \
    --diffusion-block-length 32 --diffusion-steps 256
```

- `-ub N` is the length of prompt and answer together (default 512).
  Every step reads all of it. `-b` must be at least as large.
- Exactly one of `--diffusion-eps F`, which fills in the whole answer at
  once, and `--diffusion-block-length N`, which goes block by block.
  With blocks, `-ub` must be a multiple of `N`, and the steps a multiple
  of the number of blocks.
- `--diffusion-steps N` (default 128), `--diffusion-algorithm 0..4`
  (origin, entropy, margin, random, confidence; default 4),
  `--diffusion-add-gumbel-noise F` (on unless 0), `--temp` (0.8),
  `--top-k` (40), `--top-p` (0.95), `-s`/`--seed`, `-c`, `-t`, `-f`,
  `--no-escape` and `-sys` are llama-diffusion-cli's. `--diffusion-visual`
  shows the answer as it fills in. The answer goes to stdout, the
  progress to stderr.
- `--no-cnv` takes the prompt without the chat template. It is Frink's:
  llama-diffusion-cli always applies one.

Same arguments and seed, same answer as llama-diffusion-cli built on
Ubuntu 24.04 for x86-64, which the tests hold on small synthetic files;
no real checkpoint was compared. Two things differ between builds of
llama.cpp itself:

- With `--diffusion-eps`, how many masks a step fills in is a truncated
  product, and a compiler that fuses its multiplication and subtraction
  gets another number now and then. llama.cpp's README runs Dream with
  `--diffusion-eps 0.001 --diffusion-steps 256`, and there one count
  differs. So a run with the same seed can differ on a Mac from a
  llama-diffusion-cli built on that Mac.
- One random number in 2^25 rounds up to 1 with a Mac's C++ library and
  stays below it on Linux. Frink does as Linux.

What differs on purpose:

- `--diffusion-alg-temp` and `--diffusion-cfg-scale` are refused for any
  value but 0. llama-diffusion-cli reads both and never uses them.
- Where llama-diffusion-cli aborts (both schedules or none, lengths or
  steps that do not divide, a file without a mask token), Frink gives an
  error. So it does for a NaN among the logits it draws from, where
  llama-diffusion-cli goes on.
- `frink run` and `frink-server` refuse these files and name this
  command. llama-completion runs them, one token at a time and each
  without sight of the others, and writes text that means nothing.

These models run on the CPU, on every build, and the command says so as
it starts. As in `frink run`, an offload asked for by name is refused:
`-ngl` with a number over 0 or `all`, or `-dev` with a GPU. The logits of
every position are kept for the whole run in one buffer, `-ub` times the
vocabulary in `f32`: some 300 MB for 512 positions and 150 000 tokens.

LLaDA-MoE (`llada-moe`) and RND1 (`rnd1`) are not run yet (#1261).

## Quantize (`frink quantize`)

Writes a `Q8_0`, `Q4_0`, `Q4_K_S`, `Q4_K_M`, `Q5_K_S`, `Q5_K_M` or
`Q6_K` GGUF from an F32/F16/BF16 one as `llama-quantize` writes it
(below), and refuses every other target by name (Q2_K/Q3_K, the IQ
tiers, MXFP4, Q4_1, Q5_0 and Q5_1 each need their own encoder).

```bash
frink quantize model-f16.gguf model-q4_k_m.gguf --type q4_k_m
frink quantize model-f16.gguf model-q4_k_m.gguf --type q4_k_m --imatrix imatrix.gguf
frink quantize model-f16.gguf model-q4_k.gguf   --type q4_k_m --pure   # no per-tensor mix
```

An existing output file is not overwritten without `--force`.

Which tensors are quantized follows llama.cpp's
`tensor_allows_quantization` at the pin (`447c7e64`): everything 2-D
ending in `weight`, except norms, router gates, position and
token-type embeddings, SSM, shortconv and depthwise conv kernels, the
Engram gate, PLaMo 2's `ssm_out`, RWKV time-mix, T5 position bias, multimodal patch tables,
audio encoder convs and codebooks, and the per-architecture lists of
`glm5-next`, `raon1`, `limite`, `inkling2`, `inkling2_loop`, `zaya1`,
`hy_v4_flash`, `metis16`, `xing4_0` and `vllm-decision2`.
The per-tensor mix is llama.cpp's too (a `Q4_K_M` file has a Q6_K
output head and Q6_K `ffn_down` on a quarter of its layers), with its
architecture rules: `glm5-next`'s q latents and MTP projection at Q8_0,
`raon1`'s floors (and its MLA latents left at source precision under
`Q6_K` and `Q8_0`), `muse-spark`'s `ffn_latent` and `attn_gate` at
Q8_0, Falcon's arms, and the layer count the FFN fractions divide by
(`graniteswitch`, `nanbeige` and `inkling2_loop` widen it). A
`Q4_0` file has a Q6_K output head (Q8_0 on Falcon) and Q4_0
everywhere else. A checkpoint with `attention.shared_kv_layers`
(Gemma 3n, Gemma 4) has the unused `attn_k` / `attn_v` of its sharing
layers written as Q4_0 under every target, `--pure` included, as
`llama-quantize` writes them (#768).
`--pure` is `llama-quantize --pure`, which skips the mix and not the
keep-list.

Three inputs stop the run where `llama-quantize` would write something
frink cannot, or stops itself. `--type Q4_0` with `--imatrix` on a
checkpoint of 8 or more layers: llama-quantize writes the first eighth
of the `ffn_down` layers as Q4_1, which frink has no encoder for. An
unused shared-KV `attn_k` / `attn_v` whose row is not a multiple of 32,
which llama-quantize writes as F16. And, as in `llama-quantize`, a
mixture-of-experts FFN tensor whose layer cannot be read from its name
or is past the block count.

Every tensor of every target matched `llama-quantize` b7650 byte for
byte on a BF16 Qwen3-0.6B, with and without an imatrix; only the header
key order differs (frink writes it sorted). The tensor categories are
the pin's: `attn_qkv`, Qwen3.5's fused `attn_qkv_gate` and `attn_kv_b`
take the `attn_v` arm, so under `Q4_K_M` they are Q6_K on the
`use_more_bits` layers and Q4_K elsewhere where b7650 gave `attn_qkv` a
flat Q5_K (#714). The type of every tensor is checked against the pin's
`llama-quantize --dry-run` on a synthetic Qwen3.5 (split and fused,
`quantize/recipe_golden_qwen35.rs`) and, under all seven targets, on one
synthetic checkpoint per architecture rule above and on synthetic
shared-KV llama, Gemma 3n and Gemma 4 checkpoints (`quantize/goldens/`,
written by `scripts/quant_recipe_goldens.py`, #750, #768). The planner
itself, shared-KV override included, writes each golden's types.

Q8_0 and Q4_0 bytes are the same as every `llama-quantize` build's:
on the shared-KV llama, Gemma 3n and Gemma 4 checkpoints above, every
Q4_0 block of all seven targets, mixed and `--pure`, matches the pin's
`llama-quantize` (0 of 1024 to 11776 per file differ). Q4_0 with an
imatrix runs `make_qx_quants` and depends on the build like the K-quants
below. K-quant bytes
depend on the build of ggml, not only its source: the fits in
`ggml-quants.c` have `a*b + c` expressions that clang may or may not
fuse into one multiply-add, and the vectorizer decides per loop. frink
follows the contraction of Homebrew's `ggml` 0.29.0 bottle, which
`llama-quantize` 0.9.0 from Homebrew links. On the synthetic Qwen3.5,
over 20576 super-blocks per format:

| `llama-quantize` build | Q4_K | Q5_K | Q6_K blocks that differ from frink |
|---|---|---|---|
| Homebrew 0.9.0 (`ggml` 0.29.0) | 0 | 0 | 0 |
| the pin, Apple clang 21, `-O3 -DNDEBUG` (release) | 184 | 32 | 81 |
| the pin, the same without `-DNDEBUG` | 42 | 11 | 0 |
| the pin, `-ffp-contract=off` | 205 | 33 | 353 |

The pin's release and `-ffp-contract=off` builds differ from each other
in 309 Q6_K blocks. Every differing block is a near tie between two
neighbouring codes: its reconstruction error is within 0.26% of the
block's RMS of the other build's, and neither side is consistently
better (frink's error is the lower one in 75 of 165 `Q4_K_M` blocks, 11
of 32 `Q5_K_S` and 43 of 81 `Q6_K` against the pin's release build).
The fitting functions are textually the same at b7650 and at the pin.
`tools/oracle/kquant_block_diff.py` counts the blocks.

### `--imatrix`

The weighted fit is llama.cpp's `quantize_row_q{4,5,6}_K_impl` at
b7650, implemented as a parameter on the same super-block fit
(`frink-quant`'s `encode/fit.rs` and `encode/qp_quants.rs`), and
`quantize_row_q4_0_impl` for Q4_0 (`encode/q4_0.rs`, the same
`make_qx_quants`). Q8_0 ignores the imatrix. Q4_0's weighted fit
follows the Homebrew bottle's contraction too: on 4096 f16-rounded
rows of 256, 0 of 32768 blocks differ from the bottle and 34 from the
pin's release build, which rounds the products in `sum_x2` and in
`make_qx_quants`' sums (with those rounded, the counts swap).

Each tensor looks up its own name. A tensor with no entry is quantized
unweighted with a printed notice (usually `output.weight` and
`token_embd.weight`, which `llama-imatrix` collects only with
`--process-output`). An entry of the wrong width is refused except on
`token_embd.weight`. Both the GGUF format and the legacy `.dat` binary
are accepted.

A tensor whose row width is not a multiple of 256 stops the run:
llama.cpp switches such a tensor to Q5_0 or F16, and frink has neither
encoder. Under `Q4_0`, a row that is not a multiple of 32 stops it the
same way (llama.cpp writes F16). SmolLM2-135M (embedding 576 wide) cannot be Q4_K quantized
here.

## Importance matrix (`frink imatrix`)

llama.cpp's `llama-imatrix`: runs calibration text through the model
and writes, per weight, the per-column sum of squared activations the
quantizer weights its fit by. Same flags where both have them, same
file format both ways: a frink file feeds `llama-quantize --imatrix`
and a `llama-imatrix` file feeds `frink quantize --imatrix`.

```bash
frink imatrix -m model-bf16.gguf -f calibration.txt -o imatrix.gguf
frink imatrix -m model-bf16.gguf -f calibration.txt -o imatrix.dat --output-format dat
frink imatrix -m model-bf16.gguf -f calibration.txt --chunks 64 -c 512 --process-output
frink imatrix -m model-bf16.gguf -f calibration.txt -o mine.gguf --compare theirs.gguf
```

The method is `tools/imatrix/imatrix.cpp` at b7650 (cited in the module
doc): the input of every matmul whose weight is under `blk.`, plus
`output.weight` with `--process-output`, experts per expert;
non-overlapping chunks of `--ctx-size` with BOS over each chunk's first
token, at least two chunks of tokens required. It runs on the CPU, and
a weight whose row count disagrees with the token count is a refusal.
An expert never routed to is reported as partial data.

Deviations: one chunk per forward pass (same sums); no perplexity
printed (use `frink perplexity`); no `--in-file` combining of earlier
matrices; expert streaming is refused.

Names, counts and shapes match llama.cpp's, so the files are
interchangeable; the sums differ slightly because the forward passes
do. `--compare` prints the gap per entry. For a fair comparison the
text must tokenize identically on both engines (`frink imatrix` leaves
special-token markers as text, as `llama-imatrix` does) and run the
same number of chunks.

## Split and merge GGUF (`frink gguf-split`)

llama.cpp's `llama-gguf-split`: same flags, shard names and metadata
keys. Splitting is the default; `--merge` is the other direction.

```bash
frink gguf-split --split-max-tensors 128 model.gguf out/model   # by tensor count
frink gguf-split --split-max-size 4G model.gguf out/model       # by size; 4G is 4,000,000,000
frink gguf-split --split-max-size 4G --no-tensor-first-split model.gguf out/model  # metadata-only first shard
frink gguf-split --split-max-size 4G --dry-run model.gguf out/model  # plan only, nothing written
frink gguf-split --merge out/model-00001-of-00003.gguf model.gguf   # input is the FIRST shard
```

Shards are `<prefix>-NNNNN-of-MMMMM.gguf`, 1-based, with `split.no`
(u16, 0-based), `split.count` (u16) and `split.tensors.count` (i32, the
whole set's total). The first shard holds the full source metadata.
`frink run -m out/model-00001-of-00003.gguf` runs the set, and
llama.cpp reads it too. Tensor bytes are copied straight from the mmap,
so a split needs no more memory than a header.

Refusals llama.cpp's tool does not make:

* Splitting a file that is already a shard.
* A first tensor larger than `--split-max-size` (named, with both
  numbers).
* `--merge` with any `--split-*` option.
* A missing shard, named at plan time, before the output is opened.

Byte-level differences: metadata keys are written sorted, and shards
are padded with the source's alignment rather than always 32. Sets
split by either tool merge in the other.

## Put a reranker's pooler back (`frink splice-pooler`)

`BertForSequenceClassification` reranker GGUFs lack their pooler
(llama.cpp's converter deletes `bert.pooler.dense`), so the head runs
as `classifier(cls)` instead of `classifier(tanh(pooler(cls)))` and its
scores are about fifty times narrower than the model card's (issue
#82). This writes a GGUF that carries it.

```bash
frink download cross-encoder/ms-marco-MiniLM-L6-v2 model.safetensors --local-dir models/ms-marco-MiniLM-L6-v2
frink splice-pooler -m models/ms-marco-MiniLM-L6-v2-Q8_0.gguf \
    --safetensors models/ms-marco-MiniLM-L6-v2/model.safetensors \
    -o models/ms-marco-MiniLM-L6-v2-Q8_0-pooled.gguf
```

The output is the input byte for byte plus `cls.weight` / `cls.bias`
(F32, llama.cpp's names) and one provenance key,
`frink.rerank.pooler_source`. frink's `/v1/rerank` then reports
`frink_score_head: classifier(tanh(pooler(cls)))`; llama.cpp's
`build_pooling` RANK arm runs the pooler too.

The safetensors is matched by its classifier, not by name or metadata:
`cls.output.*` in the GGUF and `classifier.*` in the safetensors must
agree element-wise to within 1/128 of the tensor's largest magnitude,
or nothing is written and the refusal names the element and both
values. Also refused: a GGUF that is not `bert`, one that already
carries `cls.weight`, one with no `cls.output`, a split file (merge it
first), and a pooler of another width. The written file is reopened
through the rerank head loader before the command returns.

## Hugging Face Hub (`download`, `pull`)

Fetches a GGUF over HTTPS with no Python. The token and mirror
variables are in [CONFIG.md](CONFIG.md#hugging-face).

### `-hf`, llama.cpp's one-command form

`-hf user/repo[:QUANT]` fetches on first use and serves or runs
straight away:

```bash
frink serve -hf unsloth/Qwen3.8-27B-GGUF:Q4_K_M
frink -hf Qwen/Qwen3-1.7B-GGUF:Q8_0 -p "Hi" -n 64
```

The tag after the colon is a quant label, not a git revision. The model is
picked as `common/download.cpp` picks it:

- The tag is a whole word of the file's path, in any case: `:F16` does not
  take a `BF16` file, nor `:Q4_K` a `Q4_K_M` one. Without a tag it is
  `Q4_K_M`, `Q4_K`, `Q8_0`, then the first model.
- Files in folders count, and a model split into parts is one: all of them
  are fetched and the first is loaded.
- Projectors (`mmproj`), drafts (`mtp-`, `dflash-`, `eagle3-`, `dspark-`)
  and `imatrix` files are never the model.

A tag the repo does not publish is refused with the list it does publish.
`--hf-repo` / `-hfr` is the same flag; `-hff` / `--hf-file` names an exact
file by its path in the repo, and any part of a split model stands for it.

Downloads land in the frink cache under `hub/<owner>__<repo>/` (root:
[`FRINK_CACHE`](CONFIG.md#server)), not in `./models`. A second run says
`using cached`. `--offline` picks among the whole models there, and so does
a run that cannot reach the Hub. A part of a split model that frink 0.89 or
older fetched alone is taken over by the next download of that model.

What differs from llama.cpp: the cache is frink's own, not
`~/.cache/huggingface/hub`; files come from the `main` branch and not from
a pinned commit; the projector, and the draft a `--spec-type` asks for, are
not fetched beside the model (`--mmproj`, `-md`); there is no `-hfd` and no
`-dr`; and a `preset.ini` in the repo is not read.

### `download` and `pull`

`frink download` takes `hf download`'s arguments, and also the
`repo:QUANT` shape. The model goes to `--local-dir` (default `models/`). A
model in several files, or in a folder of the repo, gets a folder of its own
there, as [the server's downloads](API.md#download) do, so a server on that
directory lists it:

```bash
frink download unsloth/Qwen3.8-27B-GGUF \
  Qwen3.8-27B-UD-Q4_K_M.gguf --local-dir models
```

`pull` is the older spelling and prints the local path. It stores under
`~/.cache/frink/hf/<org--model>/`, or `--dir DIR`:

```bash
frink pull org/model --file '*.gguf'
frink -m org/model      # downloads when the path is missing
```

Downloads resume by byte range into `<name>.part`, or in a folder that ends
in `.part` until all of it is there; a server that ignores the range gets the
file rewritten, not appended. A model already present is left alone. A
pattern runs over folders too, and one that matches more than one model is
refused with their names. `frink -m org/model` picks as `-hf` does.

## Interactive chat (`chat`)

Multi-turn REPL against a running `frink-server`:

```bash
FRINK_MODEL_PATH=model.gguf FRINK_ADDR=127.0.0.1:8383 ./target/release/frink-server
./target/release/frink chat --url http://127.0.0.1:8383 --system "Be brief."
# Commands: /quit  /clear
```

| Flag | Notes |
|---|---|
| `--url` | Server base URL (default `http://127.0.0.1:8383`) |
| `--model` | The request's `model` field (default `default`) |
| `--system` | Optional system message |
| `--max-tokens` / `--temperature` / `--top-p` | Sampling (defaults 256, 0.7, 0.95) |
| `--stream` / `--no-stream` | The reply streams over SSE by default; `--no-stream` waits for the full JSON |

## A coding agent (`start`)

```bash
frink start claude -m model.gguf          # or pi, opencode, codex
frink start codex -- exec "Fix the test"  # after `--`, the agent's own arguments
frink start pi --join --port 8401         # only a server that is there
```

Joins the Frink server on `--port` (8383), or starts `frink serve` with the
options given, on `127.0.0.1`. The options are parsed by the server's own
parser, so a flag means what it means there, `LLAMA_ARG_*` included. An option
that a running server was not started with is an error and not ignored.

A started server runs with `--exit-on-stdin-close`, and its standard input is a
named pipe that every session holds open. It stops when the last one closes,
which the kernel also does for a session that crashed. `--keep` starts it
without. The log, the pipe and a note of the server's process and options are in
`start/<port>/` in the cache (`FRINK_CACHE`).

Which program is run, with which arguments, environment and temporary files, is
a table and pure functions in `frink_server::agents`: an agent is one entry.
[The reference page](reference/start.md) says what each is told.

## Server

`frink serve` (built in by default, the `serve` feature) and the
standalone `frink-server` are the same server and parse identical
arguments.

### Agent sessions

`--agent-dir DIR`, repeatable, lets a page run coding agents in that folder and
below it. It is frink's own flag: llama.cpp has `--agent`, which is something
else. Without it the routes are a 404. With it the server listens on loopback
only and prints a link with a secret to its terminal.
[The reference page](reference/agent-sessions.md) has the rules and the limits.

The code is `frink_server::agent_sessions`. An agent is one implementation of
its `Protocol` trait, in its own file, that turns lines into events and holds no
process and no clock; which calls need an answer, the deadlines and the bounds
are the same for all. One that asks over HTTP, as Claude Code does, comes in by
`agent_sessions::mcp`.

### LoRA adapters

`--lora adapter.gguf` and `--lora-scaled adapter.gguf:0.5` load the
file llama.cpp's `convert_lora_to_gguf.py` writes and apply it as
`build_lora_mm` does: every projection the adapter names computes
`W x + scale * alpha / rank * B (A x)`, `token_embd` and `output`
included, and two adapters on one weight are two terms of the sum.
Checked against libllama with the same adapter.

Refused by name: an adapter for another architecture, one naming a
tensor the base does not carry or of a shape it does not fit, a
routed-expert (`*_exps`) target, an activated LoRA
(`adapter.alora.invocation_tokens`), the embedding pair on a model
whose output head is tied to its embedding, and the flag on the MLA,
Gemma-4, GLM-5.2 and Kimi engines.

On Metal an adapted model runs on the slower per-matrix path, with the
same tokens as CPU. CUDA and CPU serve the adapter on every path.

### Server flags

`llama-server` command lines run unchanged where the flag is accepted
(differences in the table at the top). Accepted with llama.cpp's
meaning: `-m` / `--model` (a GGUF, a Hugging Face directory of a
converted architecture, or a Kimi directory), `-hf` / `-hfr`
/ `--hf-repo`, `-hff` / `--hf-file`, `-c` / `--ctx-size` (sets
`FRINK_CB_MAX_CONTEXT`), `--api-key`, `--api-key-file`, `-a` /
`--alias`, `-ctk` / `--ctk` / `--cache-type-k`, `-ctv` / `--ctv` /
`--cache-type-v`, `--host`, `--port`,
`-mm` / `--mmproj`, `--mmproj-offload` / `--no-mmproj-offload`,
`--media-path`, `-t` / `--threads`, `-dev` / `--device`, `--list-devices`, `-ngl` /
`--n-gpu-layers`, `-cb` / `--cont-batching`, `-nocb` /
`--no-cont-batching`, `-np` / `--parallel`, `-b` / `--batch-size`,
`-ub` / `--ubatch-size`, `--slot-save-path DIR`, `--lora`,
`--lora-scaled`, `--lora-init-without-apply`, `-md` / `--model-draft` /
`--spec-draft-model`, `--draft-max` / `--draft` / `--draft-n`,
`--draft-p-min` / `--spec-draft-p-min`, `--spec-type`, `--spec-default`
and its sizes, `--reasoning-budget N`,
`--prefill-assistant` / `--no-prefill-assistant`, `--jinja`,
`--chat-template`, `--chat-template-file`, `--chat-template-kwargs`,
`--prompt-hints on|off`, `-rea` / `--reasoning`, `--reasoning-effort`,
`--reasoning-preserve` / `--no-reasoning-preserve`,
`--no-warmup` (there is no warm-up pass), `-fa` / `--flash-attn`,
`-lm` / `--load-mode`,
`-hft` / `--hf-token` (sets `HF_TOKEN` before `-hf` downloads),
`--offline` / `LLAMA_ARG_OFFLINE` (`-hf` resolves from the cache only),
`--ssl-key-file` / `--ssl-cert-file` (set `FRINK_TLS_KEY` /
`FRINK_TLS_CERT`; one without the other is refused), `--cors-origins`
(sets `FRINK_CORS_ORIGINS`), `--threads-http N` (sets
`FRINK_TOKIO_WORKERS`; below 1 keeps the default, as upstream),
`--metrics`, `--slots` / `--no-slots` (sets `FRINK_ENDPOINT_SLOTS`;
`GET /slots` is on by default, as upstream), `--spm-infill` (sets
`FRINK_SPM_INFILL`; `/infill` puts the suffix first), `--usage` and
`--version`, and the sampling flags under
[Sampling defaults](#sampling-defaults).

frink's own behaviour:

- `--port 0` asks the kernel for a free port and announces it on stdout
  ([Running under a supervisor](#running-under-a-supervisor)).
- `--api-key` also gates `/admin`. It takes a comma-separated list and
  repeats, and `--api-key-file` (one key per line, `#` for comments)
  adds to it, as in llama-server. A file with no key is refused.
- `--api-key-max-priority` limits the request `priority` of each key
  (`FRINK_API_KEY_MAX_PRIORITY` in [CONFIG.md](CONFIG.md)).
- `--slot-save-path` is refused at startup when it is not a directory.
  Slots restore into the prefix cache, so `FRINK_PREFIX_CACHE_ENTRIES`
  must be set too.
- `--lora` sets `FRINK_LORA`; every model load, `/admin/models/load`
  included, attaches the same adapters or refuses the checkpoint by
  name ([`API.md`](API.md#lora-adapters)).
- `-cb`/`-np` read back as `frink_scheduler_max_seqs`, and `-b`/`-ub` as
  `frink_scheduler_prefill_chunk`, on `GET /metrics`. `-np N` is also
  the N slots `GET /slots` lists and `/props` reports as `total_slots`;
  without it `GET /slots` says there is no slot count.
- `-b` also sets `FRINK_LOGICAL_BATCH`, the `n_batch` `/infill` budgets
  its prompt with and an image prompt is evaluated at (default 2048,
  llama.cpp's).
- `--mmproj` sets `FRINK_MMPROJ_PATH` and is checked against the model
  at startup; `--mmproj-offload` (`LLAMA_ARG_MMPROJ_OFFLOAD`) places
  its encoder as `frink run` does, logged at startup; `--media-path` sets `FRINK_MEDIA_PATH` and is refused when
  it is not a directory. What an image request may hold is in
  [`API.md`](API.md#image-input).
- `--chat-template` and `--chat-template-file` set
  `FRINK_CHAT_TEMPLATE`, used on every load path. The template is
  checked at startup by rendering one user turn, as llama.cpp does.
- `--chat-template-kwargs`, `-rea`, `--reasoning-effort` and
  `--reasoning-preserve` set `FRINK_CHAT_TEMPLATE_KWARGS`. A request's
  `chat_template_kwargs` and its top-level `reasoning_effort` or
  `thinking` win over them; `reasoning_effort: "none"` clears a default
  effort, or replaces it with `none` where the template lists that
  level.
- `preserve_reasoning` is on unless `--no-reasoning-preserve` or a
  kwarg turns it off, as in llama.cpp. Templates read it as
  `preserve_thinking`, `clear_thinking`, `truncate_history_thinking` or
  `drop_thinking` (GLM-4.7, LFM2.5, LFM3, Nemotron-3, Laguna,
  DeepSeek-V4).
- `--reasoning-budget` sets `FRINK_REASONING_BUDGET`, the default for a
  request's `reasoning_budget_tokens`.
- Without `-md` and `--spec-type` the server drafts by prompt lookup;
  `usage` reports what it bought
  ([`API.md`](API.md#usage-timings)). `-md` (sets `FRINK_MODEL_DRAFT`)
  loads one draft model (autoregressive, DFlash, DSpark or EAGLE-3) for every
  request, on both decode paths and also for models swapped in through
  `/admin/models/load`. `--spec-type` (sets `FRINK_SPEC_TYPE`) and its
  sizes (`FRINK_SPEC_NGRAM`) name the drafters instead, as
  [above](#completion-flags); `none` turns speculation off. Refused at
  startup: a dedicated-engine model other than Qwen4, a recurrent
  draft, a drafter of another vocabulary size, an autoregressive
  drafter whose KV lands on the device (`--device cpu`), and a DFlash,
  DSpark or EAGLE-3 draft or an MTP head beside `FRINK_PREFIX_CACHE_ENTRIES` or paged KV. With
  `--spec-type draft-mtp` a model swapped in drafts with its own head, and one
  without a head refuses the swap. `--draft-max`
  (default 3) and `--draft-p-min` (default 0) are llama.cpp's.

### Sampling defaults

llama-server's sampling flags set the value a request that leaves the
field out is served with; a request's own field still wins, on every
generation route (`/v1/chat/completions`, `/v1/completions`,
`/completion`). Accepted with llama.cpp's meaning: `--temp` /
`--temperature` (below 0 is 0), `--top-k` (0 or below is off),
`--top-p`, `--min-p`, `--top-nsigma` / `--top-n-sigma`,
`--xtc-probability`, `--xtc-threshold`, `--typical` / `--typical-p`,
`--repeat-last-n`, `--repeat-penalty`, `--presence-penalty`,
`--frequency-penalty`, `--dry-multiplier`, `--dry-base`,
`--dry-allowed-length`, `--dry-penalty-last-n`,
`--dry-sequence-breaker` (repeatable; the first replaces the four
defaults and `none` clears the list), `--dynatemp-range`,
`--dynatemp-exp`, `--samplers`, `--sampler-seq` / `--sampling-seq`,
`--mirostat` (only `0`; `1` and `2` are refused by name, as on
`frink run`), `--mirostat-lr` and `--mirostat-ent` (inert with
Mirostat off, as upstream). Their variables `LLAMA_ARG_TEMPERATURE`,
`LLAMA_ARG_TOP_K`, `LLAMA_ARG_TOP_P`, `LLAMA_ARG_MIN_P`,
`LLAMA_ARG_REPEAT_PENALTY`, `LLAMA_ARG_PRESENCE_PENALTY` and
`LLAMA_ARG_FREQUENCY_PENALTY` are read too.

The flags lower to `FRINK_SAMPLING_DEFAULTS` ([CONFIG.md](CONFIG.md)),
laid over whatever that variable already holds. Refused at startup, as
llama.cpp's flags throw: `--repeat-penalty` that is not finite and
above 0, a non-finite `--presence-penalty` or `--frequency-penalty`, a
negative `--repeat-last-n` or `--dry-penalty-last-n`. Refused where
llama.cpp would not: `--dry-base` below 1, a NaN, a `--samplers` chain
naming a sampler frink lacks, and a positive `--dynatemp-range` without
a positive `--temp`. `GET /props` reports the defaults in
`default_generation_settings.params`.

The request defaults that are not sampler knobs, each with llama.cpp's
meaning and with no `LLAMA_ARG_*` variable, as upstream declares none:

- `-s` / `--seed`: the seed a request with no `seed` runs under. `-1`
  (the default) or `4294967295` is a fresh seed per request; another
  negative value or one above `4294967295` is refused. A request's
  `seed: -1` on `/completion` still draws a fresh one. frink's
  generator is not llama.cpp's, so a seed reproduces frink's draws.
- `--ignore-eos`: a request with no `ignore_eos` runs past the
  end-of-generation tokens, which are biased to `-inf`. As upstream,
  those biases sit in the `-l` list, so a request carrying its own
  `logit_bias` (`null` and `{}` included) replaces them while still
  running past the tokens, and a request `ignore_eos: true` adds them
  again.
- `-sp` / `--special`: control tokens are written on the raw completion
  routes, and the token that ends the answer on every route, chat
  included. A request's `skip_special_tokens` wins
  ([API.md](API.md#special-tokens-in-the-text)).
- `-l` / `--logit-bias TOKEN_ID(+/-)BIAS`, repeatable: the bias list of
  a request with no `logit_bias`, parsed by the same parser as `frink
  run -l` ([Completion flags](#completion-flags)), so a `nan` or `+inf`
  bias and a hexadecimal number are refused where upstream accepts
  them. A request's `logit_bias` replaces the whole list.
- `--grammar`, `--grammar-file`, `-j` / `--json-schema`, `-jf` /
  `--json-schema-file`: the constraint of a request that states none.
  On `/completion` and `/v1/completions` a non-empty `grammar` or a
  `json_schema` replaces it; on the chat routes a `grammar`, a JSON
  `response_format`, or tools in use (upstream builds their grammar in
  its place). `-j '{}'` is any JSON value on the completion routes and
  any object on the chat routes, as upstream's two paths read it. A
  schema binds after a reasoning block closes, a `--grammar` from the
  first token. Checked at startup: a grammar that does not compile, a
  schema with no grammar, or a file that cannot be read stops the
  server.
- `--adaptive-target`, `--adaptive-decay`: accepted and inert. Upstream
  reads them only when the chain names `adaptive_p`, and a chain naming
  it is refused by name here.

**The GGUF's own defaults.** A checkpoint converted from a
`generation_config.json` carries `general.sampling.*` (`sequence`,
`top_k`, `top_p`, `min_p`, `xtc_probability`, `xtc_threshold`, `temp`,
`penalty_last_n`, `penalty_repeat`, `mirostat`). As llama-server does
(`common_init_sampler_from_model`), each key becomes the default for
its field unless the flag for that field was given (`--samplers`, not
`--sampler-seq`, masks `sequence`, as upstream), and a request's own
field wins over both: file, then flag, then request. Values are read
as upstream reads them, through six decimals. Read again on every
load, `/admin/models/load` included. A key frink cannot serve refuses
the checkpoint at load, naming it: `mirostat` 1 or 2 (pass `--mirostat
0` to serve the file anyway), a `sequence` naming a sampler frink
lacks, and a value the flag itself would refuse.

A knob neither a flag nor the file sets keeps frink-server's own
baseline, which is not llama-server's: greedy, with every filter off.
`--temp 0.8 --top-k 40 --top-p 0.95 --min-p 0.05` gives llama-server's
out-of-the-box sampler. **What a client gets with no flags** therefore
depends on the file: a GGUF that carries `general.sampling.temp` (the
converter at the pin writes it from a `generation_config.json` that
sets `temperature`; Qwen3's sets 0.6 with top-k 20 and top-p 0.95) is
sampled at that temperature, with a fresh seed per request; one that
carries no keys decodes greedily, as before.

**Environment.** llama-server's own variables (`LLAMA_ARG_MODEL`,
`LLAMA_ARG_CTX_SIZE`, `LLAMA_ARG_N_GPU_LAYERS`, `LLAMA_API_KEY`, ...)
are read as the flags they are declared on
(`frink_server::llama_env::LLAMA_ENV_FLAGS`): a set variable becomes
its flag unless the command line gave that flag. Switches take `on/off`,
`true/false`, `1/0`, `enabled/disabled`, and `LLAMA_ARG_NO_*` means
off. frink's `FRINK_*` variables ([CONFIG.md](CONFIG.md)) still work; a
flag or its `LLAMA_ARG_*` variable wins over them. Keep secrets such as
`FRINK_API_KEY` in the environment, not on the command line.

```bash
cargo build --release -p frink-cli --features "serve metal"

./target/release/frink serve \
  -m models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf \
  --host 127.0.0.1 --port 8383 -dev metal -ngl all -cb -np 4
```

Continuous batching is off on every backend unless `-cb` /
`--cont-batching` or `-np` / `--parallel N` asks for it; `-nocb` keeps
it off even with `-np`. Without it requests run one at a time on the
private decode loop. On Metal the batch decodes on the device too, one
command buffer for all its requests, when the model's whole stack runs
there and KV is not paged; otherwise it attends on the host, slower at
long context. With `--spec-type none`, greedy requests also have their next
step launched before the last one's tokens are read
([API.md](API.md#continuous-batching)). `-cb` beside
`FRINK_PREFIX_CACHE_ENTRIES` or the KV pool (without paged KV) is
refused at startup ([CONFIG.md](CONFIG.md#tuning)).

Built without the `serve` feature, `frink serve` exists and says so.

The standalone binary takes the same flags:

```bash
./target/release/frink-server \
  -m models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf \
  --host 127.0.0.1 --port 8383 -dev metal -ngl all

# MCP config (metadata under GET /v1/models, invocation is not wired up)
./target/release/frink-server -m model.gguf --mcp-config mcp.json

curl -s -X POST http://127.0.0.1:8383/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"m","messages":[{"role":"user","content":"Hi"}],"max_tokens":32,"temperature":0}'
```

### Running under a supervisor

```bash
# The kernel picks the port. The bound address is announced on stdout.
./target/release/frink-server -m model.gguf --port 0 --exit-on-stdin-close
{"event":"frink.server.ready","addr":"127.0.0.1:52091","port":52091,"scheme":"http","pid":4242,"version":"0.63.0"}
```

Read stdout line by line and ignore anything that is not the ready
event; the tracing subscriber shares the stream.

`--exit-on-stdin-close` (or `FRINK_EXIT_ON_STDIN_CLOSE=1`) exits when
stdin reaches EOF, which works the same on macOS, Windows and Linux. It
is opt-in, because a server started with stdin from `/dev/null`
(systemd, cron, `nohup`) sees EOF at once.

The web UI is a separate app: see [`ui/`](../ui) and
[`crates/frink-server/README.md`](../crates/frink-server/README.md).
`GET /` on this server is a 404.

## Benchmark (`frink bench`)

With `-m`, `bench` works like [`llama-bench`](https://github.com/ggerganov/llama.cpp/tree/master/tools/llama-bench):
same workload names (`pp<N>` batched prefill, `tg<N>` decode), mean ±
sample stddev over `-r` reps (llama-bench's `avg_ts` and `stdev_ts`),
one warmup discarded, same flag names. (Receipts before schema 4 hold
the median and population stddev; each keeps its raw `frink_samples`.)

```bash
# one GGUF (CPU). Prints the exact llama-bench command to compare against.
./target/release/frink bench -m model.gguf -p 512 -n 128 -r 3 --compare

# Metal
./target/release/frink bench -m model.gguf --n-gpu-layers 99 -p 512 -n 128 --compare

# multi-model suite (same models list as benchmarks/suite.json)
./target/release/frink bench --suite --fit-host --skip-missing
./target/release/frink bench --suite --id tinyllama_q8 --backend metal
./target/release/frink bench --render
```

| Flag | Meaning |
|---|---|
| `-m/--model` | GGUF to benchmark. Without it, `bench` runs the synthetic matvec microbenchmark |
| `-p/--n-prompt` | Prefill tokens (default 512, `0` skips the `pp` row) |
| `-n/--n-gen` | Decode steps (default 128, `0` skips the `tg` row) |
| `-b/--batch-size`, `-ub/--ubatch-size` | Submit the prompt in pieces of the smaller of the two (either alone stands for both), as llama-bench does. Neither given is the whole prompt in one pass. One value each per run |
| `-pg PP,TG` | Also run one combined test, named `pp512+tg128` as llama-bench names it. One pair per run |
| `-d/--n-depth` | Context tokens put in the KV, untimed, before every repetition; rows are named `pp512 @ d4096`. One value per run |
| `-r/--repetitions` | Timed reps (default 3), plus one discarded warmup |
| `-t/--threads` | CPU threads (`0` = performance-core default) |
| `-ngl/--n-gpu-layers` | `0` (the default) forces CPU; the layer count or more offloads every layer; a partial count is refused |
| `-c/--ctx-size` | Context size (`0`, the default, is the GGUF's own) |
| `-fa/--flash-attn` | `auto` (the default), `on`, or `off` on the CPU with `-ctk f32 -ctv f32`; sweeps are refused |
| `-lm/--load-mode` | `auto` (the default) and `mmap` map the file, `none` reads the weights into memory of their own, `mmap+mlock` and `mlock` also lock them in RAM. `dio` and sweeps are refused |
| `--list-devices` | Print the devices this build can run on and exit; with the `vulkan` feature, one `Vulkan<i>` row per visible device (frink uses `Vulkan0`), or why there is none |
| `--no-warmup` | Time every repetition, with no discarded warmup. Refused with `--receipt` |
| `--delay` | Seconds to sleep before each test |
| `--prio` | Process priority: `-1` low, `0` normal, `1` medium, `2` high, `3` realtime (`nice` 5, 0, -5, -10, -20, as llama.cpp sets it). A priority the OS refuses is an error |
| `--progress` | Print each test's progress to stderr, in llama-bench's words |
| `-v/--verbose` | Print GGUF load diagnostics to stderr. Forwarded by `--suite` and passed to the reference under `--compare` |
| `-hf/--hf-repo`, `-hff/--hf-file`, `-hft/--hf-token` | Benchmark a Hugging Face repo (`user/repo[:QUANT]`), fetched into the frink cache first |
| `--offline` | Resolve `-hf` from the frink cache alone, no network |
| `-ctk`, `-ctv` | K and V cache types, each on its own; only types the active backend's store holds, and on Metal one type for both |
| `-o/--output` | `md` (the default), `csv`, `json`, `jsonl` or `sql` on stdout, in llama-bench's field names. Under anything but `md`, every other line goes to stderr |
| `-oe/--output-err` | The same formats (or `none`, the default) on stderr |
| `--compare` | Also run `llama-bench -o json` on the same GGUF, print the gap, and record the llama.cpp build it reports |
| `--suite` | Run every [`benchmarks/suite.json`](../benchmarks/suite.json) entry in its own process, write a timing file per run, re-render [`RESULTS.md`](../benchmarks/RESULTS.md) |
| `--render` | Re-render the RESULTS table from the timing files on disk, measuring nothing |
| `--id` / `--backend` | Restrict `--suite` to one entry / backend |
| `--fit-host` / `--skip-missing` | Skip entries too large for the host / with no GGUF present |
| `--max-load` | The 1-minute load average a timed run needs to be under (default `2.0`, raw, not per core). `0` waives this and the thermal and free-memory checks. `--suite` checks once up front, forwards the bar to every child, and waits between entries for the load to decay |
| `--bench-dir` | Where `suite.json`, `RESULTS.md` and `receipts/` live (default `benchmarks`) |
| `--receipt` | Write a single run's raw timings to this path |
| `--suite-id` / `--backend-label` | Internal: what a `--suite` child records in its receipt |
| `--hidden` / `--ffn-dim` | Synthetic microbenchmark only (no `-m`): the weight matrix is `[ffn-dim x hidden]`. Defaults 4096 and 14336 |
| `--iters` | Synthetic microbenchmark only: timed iterations per variant (default 20) |

With `--compare --receipt`, the receipt records the llama.cpp build
under `llama_cpp` (`build_commit`, `build_number`, `backends`,
`cpu_info`, `gpu_info`, the command); one missing its commit or
backends is refused at write time. `--render` gives each (machine,
llama.cpp build) pair its own section; older receipts render under
**unknown**.

A run stops before the timer starts on a busy, hot or memory-short host
([`benchmarks/README.md`](../benchmarks/README.md) lists the checks).
Suite entries in `benchmarks/suite.json` carry `id`, `name`, `gguf`,
`backends`, `estimated_ram_gb`.

## Batched benchmark (`frink batched-bench`)

Throughput as a function of batch size, like
[`llama-batched-bench`](https://github.com/ggerganov/llama.cpp/tree/master/tools/batched-bench):
one row per combination of prompt length (`-npp`), generation length
(`-ntg`) and parallel sequences (`-npl`). Same ten columns and widths,
so the tables paste side by side; `--output-format jsonl` prints one
object per row with upstream's keys.

```bash
./target/release/frink batched-bench -m model.gguf -c 2048 -npp 128,256,512 -ntg 128,256 -npl 1,2,4,8,16,32
./target/release/frink batched-bench -m model.gguf -c 2048 -npp 512 -ntg 128 -npl 1,4,16 -pps      # shared prompt
./target/release/frink batched-bench -m model.gguf -ngl 99 -npp 128 -ntg 128 -npl 8 --output-format jsonl
# the llama.cpp line to put beside it
llama-batched-bench -m model.gguf -c 2048 -npp 128,256,512 -ntg 128,256 -npl 1,2,4,8,16,32
```

```
|    PP |     TG |    B |   N_KV |   T_PP s | S_PP t/s |   T_TG s | S_TG t/s |      T s |    S t/s |
|-------|--------|------|--------|----------|----------|----------|----------|----------|----------|
|   128 |    128 |    1 |    256 |    0.108 |  1186.64 |    3.079 |    41.57 |    3.187 |    80.32 |
```

`PP`/`TG` are per sequence, `B` is the sequence count, `N_KV = B*(PP+TG)`,
`S_PP` is `B*PP/T_PP` (or `PP/T_PP` with `-pps`), `S_TG` is
`B*TG/T_TG`, `S` is all tokens over `T_PP + T_TG`, as upstream.

It drives the engine calls `frink-server` makes under
`FRINK_CONTINUOUS_BATCHING=1`, without the server. Differences from
upstream: `B` prompts are `B` prefill calls, and the batched decode
attends on the host on every backend, so `-ngl` offloads the
projections only.

| Flag | Meaning |
|---|---|
| `-m/--model` | GGUF to benchmark (generic decoder architectures only; the dedicated engines are refused by name) |
| `-npp`, `-ntg`, `-npl` | Comma-separated sweeps; all three required, every value > 0 (`0` is refused) |
| `-pps` | One prompt shared by every sequence: prefilled once, its KV copied to the others between the two timers |
| `-tgs` / `--tg-separate` | Decode each sequence to completion in turn instead of one step across all of them per call |
| `-c` | `n_kv_max`; a combination needing more is skipped, and the skip is printed. `0` = the GGUF's `{arch}.context_length` |
| `-ub` | Prompt tokens per forward call (default 512, upstream's `n_ubatch`) |
| `-t`, `-ngl`, `-fa` | As `frink bench`; the cache types come from `FRINK_CTK` and `FRINK_CTV` |
| `--output-format` | `md` (default) or `jsonl` |
| `--receipt`, `--backend-label` | Write a JSON receipt; the label must name the backend that ran or the receipt is refused, before the sweep and again at write time |
| `--max-load` | The same quiet-host bar as `frink bench`; `0` waives it and the thermal and free-memory checks. The free-memory check counts the largest row's KV on top of the weights |

Refused by name, accepted only so a llama.cpp command line fails with a
reason (and hidden from the short `-h`): `-b` (no logical batch
distinct from `-ub`), `-kvu` / `--kv-unified` (every sequence has its
own cache) and `-tb` / `--threads-batch`. JSONL rows omit
`n_batch`, `flash_attn` and `n_threads_batch`.

Every row runs a discarded warmup pass and a timed pass, which must
produce the same greedy picks; `bench_guard`'s other checks (cold
caches, lengths re-read from the KV, finite rates) refuse a bad row.

## One model at a time

Every command that loads weights (`run`, `bench -m`, `batched-bench`,
`perplexity`, `diffusion`, `quant-sensitivity`, `smoke`, `run-kimi`, the per-backend
children of `verify` and `layer-divergence`, and `frink-server`)
registers itself, and stops when another frink process already holds a
model, since two instances fight over the same cores;
the error names each running instance and points at
`--allow-multiple-instances` (or `FRINK_ALLOW_MULTIPLE_INSTANCES=1`).

Exempt: header-only commands (`inspect`, `inspect-plan`, `presets`,
`archs`, `caps`), the HTTP clients (`chat`, `serve-bench`), the
downloaders and `bench --suite` / `--render`. `--suite`, `verify` and
`layer-divergence` are supervisors whose children register on their
own.

The registry is a directory of one small file per live process
(`$FRINK_INSTANCE_DIR`, default `~/.cache/frink/instances`); a dead
process's entry is pruned by the next run. It is advisory, not a lock:
two processes starting in the same instant both stop.

See also: [`FEATURES.md`](FEATURES.md) · [`MODELS.md`](MODELS.md) · [`API.md`](API.md).
