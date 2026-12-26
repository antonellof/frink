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

## [Unreleased]

### Added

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

- **`logprobs` at temperature 0 on Metal cover the whole answer** (#915).
  The device returned the chosen id and no vocabulary, so only the first
  token had an entry, and `best_of` ranked by that token alone.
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

## [0.69.0] - 2026-12-03

### Added

- **Inkling 2 on Metal** (#693 step 4). `-ngl all` runs Inkling-2-Mini's
  quantized projections on the GPU and its relative attention through the
  FA-vec decode kernel, which now takes an additive bias per head and key
  (`frink_metal::attn::launch_gqa_decode_host_biased`, head widths 128,
  256 and 512). The short convolutions, the depth mix, the routing and the
  small F32 products stay on the host by design and are recorded so in the
  kernel registry. `frink verify --backend metal -n 64` gives the same 64
  tokens as the CPU on Inkling-2-Mini Q8_0, with a 5-token prompt and with
  `--prompt-tokens 40`. `frink verify` now drives the Inkling engine.

- **`frink serve` loads Inkling 2** (`inkling2`, `inkling2_loop`, #693).
  The server used to refuse the GGUF ("cannot use the generic Decoder");
  it now runs it on the Inkling 2 engine, on the CPU or (`-ngl all` on a
  Metal build) on Metal, through
  `/v1/models`, `/v1/completions` and `/v1/chat/completions`, streamed
  and whole, with thinking split into `reasoning_content` and the
  `reasoning_effort` gears the template defines. `-ngl` other than 0
  on a build without Metal, `-dev` naming CUDA, ROCm or Vulkan, and
  `FRINK_GPU_VRAM_BUDGET_BYTES` are refused on it by name, as `frink run`
  refuses them. The four dedicated GGUF engines
  now share one server-side struct and one loader body.

### Changed

- **`FRINK_KV_POOL_BLOCKS` and `FRINK_PREFIX_CACHE_ENTRIES` on a
  dedicated engine are refused at startup.** Kimi, MLA and GLM-5.2 used
  to log a warning and serve without them, and Gemma-4 said nothing;
  none of those engines consults either (ADR 0005).

### Fixed

- **YaRN keys are read for every architecture, as llama.cpp's loader
  does** (#699, #700). The two betas, `yarn_ext_factor` and
  `yarn_attn_factor` were read only where the previous pin's census
  found them, so a YaRN file that declared betas (any `qwen3`, `llama`,
  `gpt-oss`, ...) rotated differently from libllama with no refusal.
  The ramp now mixes `ext_factor` and divides by `max(0.001, high -
  low)` as ggml's `rope_yarn` does, `yarn_attn_factor` is the magnitude
  at ext factor 0, and `olmo2` under YaRN takes a non-unit
  `rope.scaling.attn_factor` alone. The unprefixed
  `rope.scaling.beta_fast` spelling, never named upstream, is no longer
  read. Combinations ggml would compute differently (a non-zero ext
  factor on `linear` or `longrope`, ext factor 0 or a reachable
  `yarn_attn_factor` on the MLA engine) are refused by name.
- **RoPE scaling resolves as llama.cpp does** (#712). A missing
  `original_context_length` falls back to `context_length` for both the
  YaRN ramp and the LongRoPE threshold; before, such a YaRN file ran
  unscaled and such a LongRoPE file applied no factors. The LongRoPE
  set is chosen by `get_rope_factors`' rule (the run's context padded
  to 256 against the threshold), and a missing chosen set means no
  factors instead of the other set. An absent `rope.scaling.type` is
  `linear` and the legacy `rope.scale_linear` key is read, so a file
  declaring a factor with no type is no longer run unscaled. lfm3's
  `rope_freqs.weight` is required, and Gemma-4 refuses scaling keys
  that would move llama.cpp's rotation.

- **Inkling replies no longer end after the thinking block.** The
  end-of-turn probe took `<|end_message|>`, which closes every Inkling
  block, as the turn's stop string, so a chat reply stopped before its
  answer was generated. llama.cpp adds no stop string for the family;
  neither does frink now.

- **Apertus 1.5's chat template renders as llama.cpp's handler does**
  (#698). llama.cpp `ee467158` gives the template a dedicated handler
  (`common/parsers/apertus.cpp`): it is thinking-capable, so
  `enable_thinking` defaults on and the system block says
  `Deliberation: enabled`, and each assistant turn's reasoning, text and
  calls become `thoughts` / `response` / `tool_calls` blocks, so kept
  reasoning reaches the prompt as `<|inner_prefix|>...<|inner_suffix|>`.
  frink called the template non-thinking and dropped the reasoning; every
  census request now renders byte for byte as libllama's.

- **CPU attention over the f16 KV cache follows ggml at the pin**
  (#722). At `ee467158` ggml's one-chunk flash attention keeps Q in f32
  (the F16 type's `vec_dot_type` is now F32, so the K·Q dot is
  `ggml_vec_dot_f16_f32`) and accumulates V in f32 (`VKQ32`); frink
  still rounded Q to f16 and kept an f16 accumulator. Every f16-cache
  decode was off by 1e-8 to 1e-7 KL on the tiny fixtures and
  Qwen3-1.7B Q8_0 read WRONG over a 32-step decode (KL 6.8e-3); it now
  matches libllama at KL 0, with `kqv_out-0` bit for bit.
- **Inkling 2 is bit for bit against libllama on the CPU** (#693).
  Inkling-2-Mini Q8_0 read MATCH on the first token but WRONG over a
  16-step decode (KL 1.1e-2) with an f16 cache. Tensor dumps of
  libllama at the failing step found four rounding orders frink did not
  follow, now in `frink_core::ggml_f32`: which kernel a small F32
  `ggml_mul_mat` takes for its shape (`tinyBLAS` or
  `ggml_vec_dot_f32`, so the router's differs between a prompt ubatch
  and a decode token), `ggml_soft_max` through `ggml_v_expf`,
  `ggml_sum_rows` through `vDSP_sve` on macOS, and clang's compile of
  ggml's plain C loops: whole groups of four products rounded and added
  in order, the last `n % 4` fused. That rule also corrects the
  one-chunk flash attention's dot for heads whose width is not a
  multiple of 16 (#727 had fused every leftover). Inkling-2-Mini Q8_0
  now reads KL 0 on the first token and every step of a 16-step decode.
- **Apertus: `apertus.vocab_size_out` narrows the LM head** (#701).
  llama.cpp `ee467158` creates `output.weight` with that many rows and
  pads the logits back to the vocabulary with `-FLT_MAX`
  (`apertus.cpp:22-31,168-173`); frink never read the key, so such a
  file failed or read the wrong rows. It now pads the same way, on
  every head path, and refuses a value wider than the vocabulary by
  name, as libllama does.
- **GPT-2: an optional `output.bias` is added to the logits** (#702),
  as `gpt2.cpp:25,144-145` adds it. frink refused such a file.
- **Qwen3.5 exports from the current converter load** (#705). The
  converter at llama.cpp `ee467158` writes each delta-net layer's
  `attn_qkv` and `attn_gate` as one `attn_qkv_gate`, and `ssm_beta`
  and `ssm_alpha` as one `ssm_beta_alpha`, by default; `qwen35.cpp`
  reads either spelling. frink read only the pairs, so a new `qwen35`
  export was refused. The fused weights are now cut by row at load
  (zero-copy for a quantized, mapped weight) into the pairs every CPU
  and Metal body already runs, so the logits are the split file's, bit
  for bit. `qwen35moe` and `qwen3next` create only the pairs upstream,
  and a file of either with the fused tensors is still refused, by name.
- **x86_64 CPU decode quantizes its activations as ggml does** (#721).
  The integer tier used to be split by workload on x86: prefill batches
  quantized activations to each kind's `vec_dot_type` while a decode
  token multiplied the quantized rows by f32 activations, because the
  integer GEMV measured slower there. A silent-wrong-answer class: a
  Q8_0 gated delta net (`qwen35_q8_tiny`, `qwen35_fused_q8_tiny`)
  read `prefill=MATCH,decode=WRONG` on the x86 oracle and is `match`
  again. Now `FRINK_CPU_INT_DOT` covers decode and prefill on every
  host, both binaries turn it on everywhere, and on AVX2 a Q8_0, Q4_0,
  Q4_K, Q5_K or Q6_K decode matvec runs the prefill GEMM's AVX2 kernel
  on one activation, so a token's projection has the same bits in
  decode as in prefill. x86 CPU decode speed has not been re-measured.

## [0.68.0] - 2026-12-03

### Added

- **Frink Studio: a think level for thinking models** (#675). The Chat
  header shows one segment per gear the server advertises on
  `/v1/models` (`supported_reasoning_efforts`, `default_reasoning_effort`,
  `reasoning_effort_kwargs`) and sends the picked gear's advertised
  `chat_template_kwargs`. The default gear sends nothing. The advertised
  default now follows the server's own `-rea`, `--reasoning-effort` and
  `--chat-template-kwargs` flags.
- **Frink Studio: LaTeX math in answers** (#676), rendered with KaTeX
  (bundled, no CDN, `trust: false`). `$$...$$`, `$...$`, `\[...\]` and
  `\(...\)` are read; code and prose dollar amounts are left alone, and
  a formula still streaming shows as typed.
- **Frink Studio: run JavaScript and Python code blocks** (#683). A Run
  button on `js` / `py` fences runs the code in the browser only: a
  sandboxed, opaque-origin iframe with no network, one worker per run, a
  10 s timeout, a Stop button and a 64K-character output cap. Python is
  Pyodide 314.0.8, fetched on first use from a pinned URL with integrity
  hashes (`VITE_FRINK_PYODIDE_URL` points it at a self-hosted copy).
- **`frink bench -v` / `--verbose`** (#404) shows the GGUF path, size,
  architecture and active backend on stderr. Suite runs pass it to each
  child, and `--compare` shows llama-bench's verbose diagnostics while
  still reading its JSON output.

- **The `inkling2` pre-tokenizer** (#693 step 2): llama.cpp's GPT4O
  regex with `ignore_merges`, so an Inkling 2 vocabulary tokenizes as
  libllama does (0 differences over the split census's 3074 texts).
  It was refused by name since the pin move.

- **The Inkling chat output format** (#693 step 2, server half).
  frink-server reads Inkling 1 and 2's blocks as llama.cpp's
  `common/parsers/inkling.cpp` does, chosen by the chat template's text
  whatever the served name: thinking blocks to `reasoning_content`, text
  blocks to `content`, call blocks to `tool_calls` (name from the JSON,
  `args` as written), streamed and whole alike, and output past the
  grammar dropped as upstream drops it. `reasoning_format: "none"`
  keeps the thinking block in `content`. A forced `tool_choice` writes
  the call block; `response_format`, a reasoning budget and
  `continue_final_message` are 501 by name. Both Inkling templates
  joined the checked-in render set.

- **Inkling 2 on the CPU** (`inkling2`, `inkling2_loop`; #693 step 3),
  on its own engine (`frink_models::models::inkling2`, one file per
  upstream graph): relative attention with no RoPE (a clipped relative
  query against a learned bias table, sinks folded into the bias, a log
  position scale on full layers), short convolutions with dynamic taps,
  attention over depth for the residual, `situ` experts with sigmoid
  routing, a final softcap over a padded vocabulary, and the looped core
  with its controllers. `frink run`, `frink -hf` and `frink parity`
  load it; `-ngl` other than 0 and the server refuse it by name for
  now. Three synthetic fixtures match libllama at `ee467158` on the
  first token and a 32-step decode; Inkling-2-Mini Q8_0 matches on the
  first token. `frink_core::attention::causal_gqa_attention_biased` is
  the attention kernel with a per-head, per-key bias table.

### Changed

- **A forced `tool_choice` is written in the format the reply is read
  in**, the template's when it names one, rather than the served
  name's. Under `--alias` the two could differ, and the grammar then
  forced a call the parser read back as text.
- **The llama.cpp reference moved to `ee467158` (2026-12-02)**, 985
  commits past `604cc430` (#693 step 1). Every census was re-run
  (`docs/plans/parity-audit-2026-12-02.md`). The 20 new architecture
  names each refuse or defer by name, except Inkling 2 (`inkling2`,
  `inkling2_loop`), which runs (above). `domyn-edge`
  joins the QWEN2 pre-tokenizer arm; `raon`, `tekken-num3` and
  `zonos3` are refused by name (`inkling2` is served, above). The chat template filter
  `tojson(sort_keys=true)` now sorts keys as llama.cpp does, so the
  Inkling templates render tools. Of the divergences the move found in
  served paths, #703 and #704 are fixed below; #698 to #702, #705 and
  #715 are open.

### Removed

- **The unwired disk KV tier** (#536). `frink_core::kv_disk`,
  `frink_core::kv_block` and `frink_core::kv_signature` had no caller:
  nothing in serving spilled to or read from them, so a long conversation
  evicted from the prefix cache was always prefilled again. They are
  deleted rather than wired. Breaking for code that imported them
  through `frink_core` or `frink_inference::core`: `DiskKvStore`,
  `DiskConfig`, `DiskStats`, `ReadHandle`, `ReadOutcome`, `StoreError`,
  `encode_block`, `decode_block`, `encoded_len`, `BlockFormatError`,
  `BlockHash`, `BlockHasher`, `full_blocks`, `CacheSignature`, `KvBlock`,
  `UnverifiedBlock`, `SignatureError`, `BLOCK_FORMAT_VERSION` and
  `READABLE_FORMAT_VERSIONS` are gone, and so are the block-layout
  helpers only they used (`kv_swa::BlockLayout`, `BlockLayoutError`,
  `aligned_block_size`, `ModelConfig::kv_block_layout`). `KvDtype` is
  still exported, from `frink_core::kv_store`. The manual slot save and
  restore (`POST /slots/{id}?action=save|restore`) is unchanged and is
  the only KV that reaches disk, as before.

### Fixed

- **A host gated delta-net prefill steps the delta rule per row** (#674),
  as ggml's CPU kernel does, instead of the chunked rule. Prefill and
  decode of the same sequence now agree to 7.2e-7 for `qwen3next` and
  `qwen35` on macOS and Linux arm64 (it was 3.3e-5 on AArch64 Linux, past
  the 3e-5 line). The Metal kernel still takes the chunked rule. CI gains
  an `ubuntu-24.04-arm` job for `decode_step_graphs`.
- **Thinking: the advertised effort levels are the ones the template
  renders** (#677). A level is listed only when its render differs from
  an unknown level's, as llama.cpp's probe decides, and requested
  efforts reach the template unchanged instead of being rounded to the
  nearest listed one: DeepSeek-V4's `max` and Cohere2MoE's `none` now
  take effect. `on` and `adaptive` work when sent as `reasoning_effort`.
  `frink run` and the server read `--reasoning-effort` the same way.
- **Thinking: request fields behave as llama.cpp's** (#678). A string
  `enable_thinking` is a 400; per-request `reasoning_format`
  (`none` / `auto` / `deepseek` / `deepseek-legacy`) and
  `reasoning_budget_message` are honoured; a top-level `reasoning_effort`
  wins over the one in `chat_template_kwargs`.
- **Thinking: `<think>` is read only where the template opens it**
  (#679). Whether the block is open comes from the generation prompt the
  template appended, never from user or system text, and reasoning is
  recognised only at the start of the output, so a literal `<think>` in
  an answer stays content. Streamed and buffered splits are identical,
  whitespace included.
- **Thinking: constraints wait for the reasoning block to close** (#680).
  `response_format` (schema and `json_object`) and forced tool-call
  grammars apply after the thought, as llama.cpp's grammar gating does;
  a user `grammar` still applies from the first token, as upstream.
- **Thinking: `reasoning_tokens` on every path, sessions keep the split,
  one tool-format resolver** (#681). Continuous batching and the
  dedicated engines report `reasoning_tokens`; `session_id` stores the
  turn as content / reasoning / tool calls; `/v1/responses` and
  `/v1/messages` take the tool-call format from the template, as chat
  completions does. Studio keeps an answer cut off mid-thought in the
  history, so roles still alternate.
- **`frink verify --backend vulkan` compares the CPU with Vulkan** (#651).
  The verify children set only `FRINK_METAL` and `FRINK_CUDA`: the
  Vulkan child got `FRINK_METAL=1` and no `FRINK_VULKAN`, and the CPU
  child inherited the shell's `FRINK_VULKAN`. So the run compared the
  CPU with itself, Vulkan with itself, or Metal with the CPU, never the
  CPU with Vulkan, and the 0.67.0 entry "Vulkan meets #409" rests on
  that void evidence. Each child now gets every backend switch from
  `-dev`'s table, reports the backend its matvecs selected, and a
  mismatch is refused. `--backend` takes only `metal`, `cuda`, `rocm` or
  `vulkan`, and refuses one this build lacks or this machine cannot
  open. `-n` / `--n-predict` (default 24) sets how many tokens are
  compared, and a divergence prints both backends' top-2 logits and
  margin at the first divergent token. Re-taken on MoltenVK (Apple M5
  Max): Qwen3-1.7B Q8_0 is token-identical to the CPU for 128 tokens
  after a 5-token and a 300-token prompt. `frink layer-divergence`
  carried a copy of the same routing and now shares verify's.
- **`response_format: json_object` stops when the object closes** (#682).
  It was a mask over characters that allowed letters and forbade `<`,
  which is how every chat model's end-of-generation token renders, so a
  finished `{"a": 5}` ran on to `max_tokens` and the request ended in a
  400. It is now the grammar llama.cpp builds for the schema
  `{"type": "object"}`: end-of-generation is legal once the object
  closes, and the turn ends with `finish_reason: "stop"`. A `grammar`
  beside `json_object` is now a 400 (two constraints), as one beside a
  `json_schema` already was.
- **The regex split tells upper- from lower-case letters** (#703). At
  the `ee467158` pin llama.cpp collapses letters into three classes
  (`\p{Lu}`, `\p{Ll}`, and every other letter) where it had one, so the
  arms that spell `\p{Lu}`/`\p{Ll}` (`flint`, `youtu`, `tiny_aya` and the
  served `cohere2moe`) cut `HelloWorld` into `Hello` and `World`; frink
  kept it whole. The case bits come from upstream's own table
  (`tokenizer/unicode_case_data.rs`), the split goldens of those arms
  were re-dumped from libllama at the new pin with a case-boundary text
  added, and `tools/oracle/regex_split.py` reads the new pin's `\u`
  escapes.
- **`tokenizer.ggml.metaspace.prepend_scheme` is read** (#704). It was
  ignored. An SPM file declaring `first` (Mistral and Llama
  tokenizer.json conversions write it) now gets the `▁` prefix on its
  opening text only, and not when that text already starts with a
  space, as llama.cpp does at `ee467158`; before, every text run after a
  special token got one, so a prompt with a special token mid-text
  tokenized differently. A BPE file declaring `first` gets the `▁` on
  its first fragment, as upstream has done since before the pin. A BPE
  file declaring `always` is refused by name (upstream runs a metaspace
  word splitter frink does not port), and a value llama.cpp does not
  know is refused for every tokenizer type, as llama.cpp refuses it.
  Detokenizing still keeps the leading space, as frink's decode always
  has for SPM.
- **The LM head is created the way each graph creates it** (#670).
  Every loader fell back to the tied embedding when a file had no
  `output.weight`, and preferred a present one. These served graphs create
  the head REQUIRED (`baichuan`, `bailingmoe`, `bailingmoe2`, `dbrx`,
  `dots1`, `exaone-moe`, `flint`, `gpt-oss`, `gptneox`, `internlm2`,
  `jais`, `kolibri1`, `maion-coder`, `maple`, `mellum`, `mimo2`,
  `minimax-m2`, `muse-glimmer`, `muse-spark`, `nemotron`, `olmo2`,
  `olmoe`, `orion`, `phi2`, `phimoe`, `plamo`, `qwen`, `qwen2moe`,
  `stablelm`, `step35`, `talkie`, `xverse`, with `apertus` from #667),
  so a file without it ran with a head nobody declared where libllama
  refuses it. These never create it (`bitnet`, `cohere2`,
  `command-r`, `gemma`, `gemma2`, `gemma4-assistant`, `openelm`), so a
  file carrying one ran with that head instead of the embedding where
  libllama fails its tensor count; `plm` already refused it. Both are
  refused by name now. One fact, `TensorFacts::output_head`
  (`required_tensors::OutputHead`), states the audit of every
  `src/models/*.cpp` at the pin and is read by the shared decoder and the
  MLA, GLM-5.2 and Gemma-4 engines; it replaces `embedding_from_output`
  and the MLA engine's own head rule. A present `output.weight` that
  fails to load is now that error, not a silent fall back to the
  embedding. No existing fixture relied on the fallback. `docs/MODELS.md`
  has the table, which a test holds to the code.
- **RoPE factor tensors are applied only where llama.cpp's graph
  applies them** (#667). `ModelConfig::from_gguf` read
  `rope_freqs.weight` and the LongRoPE pair for every architecture and
  rotated by them. `pangu-embedded`, `falcon-h1` and `refact` create the
  tensors and pass `nullptr` to `ggml_rope_ext`, so a file carrying them
  was a silent wrong answer: they are loaded and not applied now. Every
  architecture whose tensor loader never creates them refuses a file
  carrying one by name, as libllama does (wrong number of tensors). A
  per-architecture fact (`ArchFacts::scaling.rope_factors`) states the
  audit of every `src/models/*.cpp` at the pin; `docs/MODELS.md` has the
  table.
- **A RoPE factor tensor the graph does not create is refused** (#669).
  The graphs that create RoPE factor tensors create one kind: the
  LongRoPE pair or `rope_freqs.weight`, chosen by `rope.scaling.type`
  (`llama`, `mistral3`, `granite`, ...), or always the same one
  (`rope_freqs` for `arcee`, `exaone`, `llama4`, ...; the pair for
  `phi3` and `phimoe`). Frink read whichever the file carried, so a
  `phimoe` file with a stray `rope_freqs.weight` was rotated by it,
  and other mismatched files loaded, where libllama fails its tensor
  count. `ArchFacts::scaling.rope_factors` now states which tensors each
  graph creates, and a file carrying any other is refused by name.
- **Apertus and CodeShell files missing a REQUIRED tensor are refused by
  name** (#667). An Apertus file without `output.weight`
  (`apertus.cpp:24`), `attn_q_norm.weight` (`:49`) or
  `attn_k_norm.weight` (`:51`), and a CodeShell file without
  `output.weight` (`codeshell.cpp:25`), loaded with the head tied to the
  embedding or the norm skipped; libllama refuses each.
- **A CodeShell file without `token_embd.weight` loads** (#667), embedding
  through `output.weight` as `codeshell.cpp:15-20` do, and matches
  libllama. Frink required the embedding.

## [0.67.1] - 2026-11-29

### Fixed

- **A converter-written GLM-5.2 (`glm-dsa`) file loads, and matches
  libllama** (#660). The loader required `attention.qk_nope_head_dim`
  and `attention.qk_rope_head_dim`, which are HF `config.json` names no
  converter writes, so no converter-written file loaded. It now reads
  what llama.cpp reads (`glm-dsa.cpp:31-70`): the head widths from
  `attention.key_length_mla`, `value_length_mla` and
  `rope.dimension_count`; the indexer from `attention.indexer.head_count`,
  `key_length`, `top_k` and `types` (spelled `indexer_n_heads` etc.
  before, and defaulted to 4 / 128 / 2048); routing from
  `expert_weights_norm` (absent: false), `expert_weights_scale` (absent:
  0, no scaling) and `expert_gating_func` (absent: sigmoid), where it
  read `expert_norm_topk_prob`, `expert_routing_scale` (absent: 2.5) and
  hardcoded sigmoid. Full and shared indexer layers come from
  `indexer.types` (or GLM-5 / 5.2's default by `context_length`) and
  dense layers from `leading_dense_block_count`, not from which tensors
  are present; `exp_probs_b` is optional; the indexer key's LayerNorm
  takes llama.cpp's `f_norm_eps`, 0 for this architecture, not the RMS
  epsilon; `rope.freq_base` defaults to 10000, not 1e6. A file without
  the `_mla` keys, with YaRN, with a gating function of 3, or whose
  first layer is shared is refused by name. `frink parity` now runs the
  GLM-5.2 engine; four synthetic fixtures (`make_glm_dsa_fixture.py`,
  one with the indexer's top-k binding) say MATCH on first-token logits
  and a 32-step greedy decode, and their libllama goldens are in
  `tests/glm_dsa_graphs.rs`. Nothing has run on a real GLM-5.2
  checkpoint.

## [0.67.0] - 2026-11-29

### Added

- **AMD GPUs through ROCm** (#494 R2, #657). `--features rocm` builds
  `frink-cuda`'s whole stack (resident decode, prefill, attention, MoE)
  over HIP: the same kernel text, compiled by `hiprtc` behind a HIP
  prelude, as llama.cpp's `ggml-hip` compiles `ggml-cuda`. `libamdhip64`
  and `libhiprtc` are opened at run time (`FRINK_HIP_LIB`,
  `FRINK_HIPRTC_LIB`), so the build needs no ROCm install. `-dev rocm`
  and `-ngl` select it, `--list-devices` names `ROCm<i>` with its `gfx`
  target, `HIP_VISIBLE_DEVICES` is HIP's own, `/health` reports a
  `rocm` capability, and `frink verify --backend rocm` checks it against
  the CPU. `cuda` and `rocm` in one build is a compile error; a `cuda`
  build refuses `-dev rocm` and a `rocm` build `-dev cuda`. The
  tensor-core and int8 GEMM bodies and the tensor-core prefill
  attention are NVIDIA-only and never selected on AMD
  (`capability::nvidia_only_body_runs`); `FRINK_CUDA_GRAPH=1` is
  refused on ROCm. **Compile-verified only**: CI builds and lints the
  stack, compiles every kernel for every served target in a ROCm 6.4
  container, and checks the seam's HIP constants against ROCm's
  headers, but nothing has run on an AMD GPU yet. The hardware commands
  are in `docs/plans/amd.md`.
- **CDNA (MI210, MI300X, MI355X; gfx90a, gfx942, gfx950) is served by
  the same kernel text** (#494 R3, #662). Every kernel reduces over a
  32-lane logical warp (`FRINK_WARP_SIZE`, llama.cpp's `WARP_SIZE`) and
  passes that width to each shuffle, so a 64-lane wavefront holds two
  logical warps. The audit found two width-less broadcasts that read
  the wrong lane on wave64 (`gqa_decode`, the SIMT prefill attention),
  now fixed; the census refuses any raw `__shfl`. The host checks run
  the matvec, quantizer and decode-attention kernels on a 32- and a
  64-lane wavefront, bit for bit against their twins. Compile-verified
  only, like RDNA.

### Changed

- **`frink_cuda::drv` is the only module that names `cudarc`** (#494 R2
  step 1, #653): it re-exports cudarc's types and wraps every raw driver
  call, and `frink-core` no longer depends on `cudarc`. A test fails if
  any other source or manifest names it. No CUDA numerics or launch
  changed.
- **The `frink-rocm` beachhead crate is folded into `frink-cuda`**
  (`src/rocm/`: prelude, target table, census) and deleted. It was never
  published.
- **The CUDA kernel text changed for the warp-width helpers** (#662):
  the xor reductions are the same loops, and the shuffle-down trees are
  now xor butterflies whose lane 0 is the same bits. The CUDA hardware
  tests should be rerun on a GPU
  (`cargo test -p frink-cuda --features cuda -- --ignored`).
- **Vulkan meets #409**: `frink verify --backend vulkan` is
  token-identical to the CPU on Llama-3.2-1B Q8_0 and Q4_K_M, decode
  and a 300-token prefill, on MoltenVK. What is left is #651.

### Fixed

- **Pure Q2_K and Q3_K checkpoints match libllama bit for bit on the
  CPU** (#584). `frink parity` called a pure Q2_K Llama-3.2-1B WRONG
  (decode KL 1.8e-2) and a pure Q3_K one WRONG (2.3e-2); both now read
  KL 0 against the pin's libllama, every per-layer tensor identical, at
  6 and at 80 prompt tokens, and pure Q8_0 with them. The Q2_K and
  Q3_K kernels were correct. The cause was CPU attention: frink kept Q
  and both accumulators in f32 over the f16 cache, where llama.cpp's
  CPU flash attention rounds Q to f16 and keeps the V accumulator in
  f16 (`vfmaq_f16` on ARM), 5.5e-4 relative at `kqv_out-0`, which a
  2-bit file amplifies through every Q8_K rounding it flips. Over an
  f16 cache the CPU now runs ggml's one-chunk kernel under 64 query
  rows and its tiled f32 kernel from 64 (`frink_core::attention::ggml_fa`).
  With attention matched, two smaller differences were each still
  enough to keep Q2_K over the line, and follow ggml too: RoPE's angles
  (`ggml_rope_cache_init`'s running product, `__sincosf_stret` on Apple,
  fused rotation), and the f32 close of each Q2_K and Q3_K block in the
  NEON dot. This changes CPU tokens for every model on an f16 cache (the
  default), toward llama.cpp's; the remaining deviations are listed in
  ADR 0009.
- **The MLA engine (`deepseek2`, `mistral4`) and the GLM-5.2 engine
  (`glm-dsa`) apply group-limited expert routing** (#658). llama.cpp's
  `build_moe_ffn` splits the experts into `expert_group_count` groups,
  scores each by the sum of its top two selection scores, masks every
  group outside the best `expert_group_used_count` to `-inf`, and only
  then takes the top-k (`llama-graph.cpp:2294-2316`). Neither engine
  read the two keys, so a DeepSeek-V3 / R1 file (8 groups, 4 kept) was
  routed over all experts: a silent wrong answer on every token whose
  ungrouped top-k reaches outside the surviving groups. Both engines
  now route through `frink_moe::route_top_k_grouped_biased`, the router
  the generic decoder's grouped arm already used, so the group filter,
  the selection bias, the renormalisation and the scale are one
  function across all three. On the MLA engine that also fixes three
  routing deviations the old per-gating branches had: a softmax file's
  `exp_probs_b` was dropped, a sigmoid file without one was always
  renormalised, and `expert_weights_norm` was read through an integer
  accessor that never matches a GGUF bool and so defaulted to true on
  every file. It now defaults to false, as `deepseek2.cpp:21` does, and
  a DeepSeek-V2 export (which carries no key, `conversion/deepseek.py:
  371-372`) is no longer renormalised. A `deepseek2_groups` fixture
  whose grouped and ungrouped answers differ by 0.135 matches libllama
  on first-token logits and a 32-step greedy decode.
- **`ernie4_5` no longer adds an `attn_output.bias` llama.cpp never
  adds** (#650). `ernie4-5.cpp:45` creates the tensor optional and both
  ERNIE-4.5 graphs pass `NULL` for it to `build_attn`
  (`ernie4-5.cpp:118-119`, `ernie4-5-moe.cpp:50-51`). frink added it on
  `ernie4_5`, a silent wrong answer on any file that carries one, and
  refused it as unread on `ernie4_5-moe`. Both now load it and leave it
  unread (`frink_models::unread_tensors`); a fixture with a nonzero bias
  on each row matches libllama, whose logits for it are byte-identical
  to the file without it.
- **`bailingmoe`, `bailingmoe2` and `deepseek` refuse what llama.cpp
  refuses** (#650): a file without `expert_shared_count`
  (`bailingmoe.cpp:7`, `bailingmoe2.cpp:8`, `deepseek.cpp:7`), a
  `bailingmoe2` file without `expert_gating_func` (`bailingmoe2.cpp:11`),
  or one with `expert_count` or `expert_used_count` zero or absent
  (`bailingmoe.cpp:41-46`, `bailingmoe2.cpp:32-33`, `deepseek.cpp:50-55`;
  `deepseek` only when some layer is past its dense prefix) is refused
  by name, where frink used to default the key or run the file. Each
  has a refusal fixture libllama refuses too.
- **A MoE file with no `expert_used_count` is refused, not routed to a
  guessed width** (#655). llama.cpp's common loader asserts on the
  expert counts of every architecture (`llama-model.cpp:1443-1455`):
  at most `LLAMA_MAX_EXPERTS` (1024) experts, a used count (the maximum
  over the layers when it is an array) above 0 and at most
  `expert_count` wherever there are experts, and expert groups that
  fit. frink defaulted a missing used count to 2 in the shared loader,
  6 in the MLA engine and 8 in the GLM-5.2 engine, a silent wrong
  answer on such a file, and checked none of the rest. Every GGUF
  loader now reads the four keys through one check
  (`frink_models::expert_counts`) and refuses by name the file
  libllama aborts on, with the line. One refusal fixture per assert
  (`granitemoe_*`, `deepseek2_noused`) is held `both-fail`, the dumper
  aborting on each at the line frink names.

## [0.66.1] - 2026-11-29

### Changed

- **`arctic`, `bailingmoe`, `bailingmoe2`, `deepseek`, `ernie4_5`,
  `ernie4_5-moe` and `seed_oss` each state their architecture in one
  file** (`crates/frink-models/src/models/`), the remaining
  one-match-arm and parallel-dense MoE graphs (#403 step 9e, #649,
  contributed by @njetty). The new `MoeFacts::interleave_step_required`
  carries `ernie4_5-moe`'s REQUIRED `interleave_moe_layer_step`
  (`ernie4-5.cpp:11`). No tokens change: every libllama golden for the
  seven passes unchanged. The public tables
  `PARALLEL_DENSE_FFN_ARCHITECTURES`, `ROUTER_INPUT_TABLE` and
  `INTERLEAVE_STEP_IS_REQUIRED` are gone from `frink-models` (Arctic's
  row is the new `parallel_dense_ffn::ARCTIC`), and
  `moe_interleave::interleave_step_refusal_for` takes the new flag as
  a third argument; ask `ArchFacts::of(arch)` or the lookup function
  that replaced each. Two divergences from the pin found during the
  move are kept as they were and tracked in #650.

## [0.66.0] - 2026-11-27

### Changed

- **`hunyuan-dense`, `hunyuan-moe`, `maincoder` and `talkie` each state
  their architecture in one file** (`crates/frink-models/src/models/`),
  the four graphs that norm Q and K after RoPE (#403 step 9d, #648,
  contributed by @njetty). `hunyuan-dense` mirrors `hunyuan-vl.cpp`,
  which `models.h:1830-1834` derives it from, and the new
  `ScalingFacts::rope_ntk_alpha` carries its NTK-alpha RoPE base
  rescale. No tokens change: every libllama golden for the four passes
  unchanged. The public tables `QK_NORM_AFTER_ROPE_ARCHITECTURES`,
  `SKIP_STREAM_ARCHS` and `PER_HEAD_SCALAR_QK_GAIN` are gone from
  `frink-models`, `NON_PARAMETRIC_RMS_NORM` keeps only `hrm_text`, and
  `NTK_ALPHA_RESCALED_ROPE_BASE` only `hunyuan-vl`; ask
  `ArchFacts::of(arch)` or the lookup function that replaced each.

## [0.65.0] - 2026-11-27

### Changed

- **`step35`, `mimo2` and `lfm3` each state their architecture in one
  file** (`crates/frink-models/src/models/`), mirroring its
  `src/models/<arch>.cpp` at the pin, which closes the last SWA batch
  of the registry migration (#403 step 9c, #647, contributed by
  @njetty). Four `ArchFacts` fields carry what the emptied tables did:
  `ScalingFacts::reads_attn_value_scale`,
  `TopologyFacts::split_kv_head_dims`, `TopologyFacts::shortconv` and
  `TensorFacts::conv_output_post_normed`. No tokens change: every
  libllama golden for the three passes unchanged. The public tables
  `SWIGLU_CLAMP_READERS`, `VALUE_SCALE_READERS`,
  `SPLIT_KV_HEAD_DIM_ARCHS`, `CONV_OUTPUT_POST_NORMED` and
  `POST_NORMS_BOTH_OR_NEITHER` are gone from `frink-models`; ask
  `ArchFacts::of(arch)` or the lookup function that replaced each.

## [0.64.0] - 2026-11-25

### Added

- **A CUDA decode token can replay from a CUDA graph
  (`FRINK_CUDA_GRAPH=1`, off by default).** Before, the variable was
  read and changed nothing: nothing was ever captured, and the stream
  every launch went to, the legacy NULL stream, cannot be captured at
  all. Now a decode token of the resident stack is recorded once on a
  stream of its own and replayed at every position, as llama.cpp's
  CUDA backend replays its decode graph: the position the RoPE, KV
  append and attention kernels read is a device word, the hidden row or
  token id a fixed device buffer, both written before each replay, and
  the token's scratch is the graph's own memory, at addresses fixed for
  the graph's life. A replay is two small uploads, one graph launch and
  the stack's one download, where an eager Qwen3-30B-A3B token is about
  a thousand launches from the host. A run captures after one eager
  token with every routed layer on the device and again when its KV
  mirror grows; everything else runs eagerly, as before. A hardware test
  holds a replayed run of 84 tokens to the eager one bit for bit, dense
  and device-routed MoE, across a mirror growth and an attention chunk
  boundary; it has not run on a GPU yet, which is why the switch is off
  (#537, #133).

- **The Vulkan stack serves sliding windows** (#409). Attention takes
  a window: each query attends over its own position and the `window -
  1` before it. The device KV is indexed by position and keeps every
  row, so a host cache that evicts behind its window is still mirrored:
  a rebuild places the rows the host kept at their positions. A chunked
  window keeps the host body. 36 graph fixtures reach the stack, and a
  model that mixes windowed and full layers is one submission per 26
  layers again. The decode gate's bound against the CPU is now per
  fixture: 1e-3, or twice the fixture's own sensitivity (the distance
  between two CPU decodes that differ only in f16 against f32 KV
  rounding). The 64-layer `exaone4_32b` is 8.8e-3 from the CPU on the
  device and 1.8e-2 between those two CPU runs.

- **The Vulkan stack serves GeGLU** (#409). The gated-combine shader
  takes a GELU mode, the tanh approximation in the cancellation-free
  form the CPU uses (`x / (1 + exp(-2u))`), so a Gemma-style FFN runs
  on the device. 33 graph fixtures reach the stack.

- **The Vulkan stack serves every pre-norm kind** (#409). The norm
  shader gains a LayerNorm mode (the mean subtracted, the divisor the
  variance, as `ggml_norm`) and a weightless mode, and a norm's bias is
  the broadcast add after it. So LayerNorm with or without weight and
  bias (`orion`, `stablelm`, `olmo`), the weightless RMSNorm and the
  biased RMSNorm run on the device, where only a weighted RMSNorm did.
  The graph fixtures the stack serves go from 28 to 32.

- **The Vulkan stack serves post-norms and layers with no pre-norm**
  (#409). A norm on a block's output, before the residual add, is the
  RMSNorm op at `post_norm_eps`; a layer whose pre-norm is absent reads
  the residual stream directly (GLM-4, EXAONE-4, OLMo-2 shapes). A
  pre-norm that is not RMS still keeps the host body. A model that mixes
  windowed and plain layers now has its plain runs on the device, one
  submission a run. The graph fixtures the stack serves go from 21 to
  28. The gate's bound against the CPU became per fixture with the sliding
  windows, above.

- **`/v1/stats` reports what paged KV's prefix tree holds**
  (`pools.prefix_cache`: tokens, locked, evictable, page size), `null`
  without `FRINK_PAGED_KV_BLOCKS` (#632).

### Changed

- **Every f32 plane a Metal stack binds is found by address, and an
  LFM2 prompt's output head rides its prefill run.** Norms, biases, QK
  norms, sinks, RoPE divisors, conv taps and the gated delta-net and
  Mamba planes are `Arc<[f32]>` from the loader to the launch, and the
  resident cache proves a hit by the allocation it holds. A borrowed
  slice could only be proven by comparing every byte, on every lookup:
  per decode token 1.1 MB on Llama-3.1-8B, 2.1 MB on gpt-oss-20b, 4.3 MB
  on Qwen3.5-9B, 5.9 MB on Qwen3-Next-80B and 10.6 MB on Bonsai-2-27B
  (most of it the conv taps), read twice and slower while the previous command
  buffer streams weights. The slice entry point is gone, so a caller
  holding a `Vec` does not compile; f32 router and gate matrices go
  through the weight cache's sampled fingerprint instead. An entry
  whose plane only the cache still holds is dropped on the next miss.
  The Metal decode gate and the hybrid suites hold every steady-state
  decode token to zero plane uploads (`resident_f32_counts`). LFM2's
  prefill run hands each conv layer's new history rows straight to the
  layer's cache (one 40 MB copy for a 512-token prompt instead of two),
  and when the run ends the stack it norms the last row and runs
  `lm_head` in its own command buffer, returning the logits instead of
  the batch; `forward_batch_last` norms only the last row on the host.
  With the compares gone the dense decode stack's early commit
  (`FRINK_METAL_EARLY_COMMIT`) gains at a sixth of its layers, as the
  MoE stack's does, where it split at a third: LFM2-1.2B tg128 533 to
  538, Llama-3.2-1B 461 to 465, level on the 8B and Gemma-4-E2B. M5 Max, interleaved best-of on a shared host, before, after,
  llama.cpp: LFM2-1.2B pp512 15301, 15813, 16137; tg128 within noise
  on every model measured (Llama-3.1-8B 109.0, 109.2, 102.2;
  Qwen3.5-9B 89.4, 89.6, 86.4; gpt-oss-20b 168.2, 168.5, 156.1;
  Gemma-4-E2B 184.1, 185.7, 176.7; Qwen3-Next-80B 107.6, 108.5, 101.4;
  Bonsai-2-27B 47.3, 47.4, PrismML fork 44.1). Greedy text unchanged.
- **A Mamba, short-conv or Granite-4.0-H prompt is one Metal command
  buffer, and Granite-4.0-H and FalconMamba decode on the device.** The
  prefill run the gated delta-net models use now takes LFM2's short
  convolution, Mamba-1 (FalconMamba's dt/B/C norms included), Mamba-2
  and Falcon-H1's attention beside its Mamba-2 block, with the attention
  layers between them whole; the blocks are the decode stack's own over
  a GEMM instead of a matvec. Each prompt used to take two to five
  submissions a layer. The Mamba conv runs over (row, channel) and the
  Mamba-2 scan batches its rows as `kernel_ssm_scan_f32` does, four
  channels a threadgroup. Granite's `residual_scale` and
  `attention.scale` are uniforms of both launches, so Granite-4.0-H no
  longer decodes on the host. M5 Max Q4_K_M, interleaved best-of on a
  shared host, pp512 / tg128 before, after, llama.cpp: LFM2-1.2B
  4996 / 509, 14565 / 508, 16160 / 394; granite-4.0-h-micro 1224 / 41,
  4120 / 183, 3696 / 130; Falcon-H1-0.5B 2130 / 376, 12250 / 374,
  7663 / 259; mamba-1.4b 1216 / 170, 7295 / 267, 4800 / 226;
  FalconMamba-7B 441 / 19, 1936 / 79, 1411 / 84. Greedy text and
  parity unchanged.
- **A gated delta-net decode token waits once on Metal** (#540). The
  attention layers between the recurrent runs ride the run whole (the
  projections, the Q gate, QK norms, RoPE, the append to the f16 KV
  mirror, the attention), and so does the output head when the run
  reaches the last layer, where the token used to return to the host
  once per attention layer and again for the head. The scratch pool
  keeps a run's worth of small buffers instead of eight per width, which
  had sent ~300 Metal buffers back and forth every Bonsai token. M5 Max,
  interleaved best-of on a shared host: Bonsai-2-27B tg32 38.7 to 43.0
  (PrismML fork 45.8).
- **The PTQ1_0 decode matvec is the fork's loop again, and Bonsai
  decodes past the fork on Metal** (#540). Each row's base pointer is
  computed once before the block loop, where the kernel recomputed
  `row * row_bytes + ib * 28` with a clamp for every row on every block
  and staged the four rows' bytes in a struct first; the kernel is
  ALU-bound, so the integer address math cost 9% of it (Bonsai's five
  matvec shapes 220 us to 200, `kernel_bench::decode_matvec_rates`;
  4096 x 14336 38.4 us to 34.8 against the fork's `test-backend-ops`
  35.9). M5 Max, interleaved best-of on a shared host: Bonsai-2-27B
  tg32 43.7 to 47.6 (PrismML fork 44.6). Greedy text and parity
  unchanged.
- **Qwen3-Next and `qwen35moe` run on the Metal device runs** (#540).
  A routed FFN with one shared expert rides the decode run (router,
  softmax top-k, `mul_mv_id` experts, the shared expert's sigmoid gate)
  and the prefill run (`mul_mm_id`, top-k 10 of up to 1024 experts),
  and `ssm_ba` is split by row into beta and alpha at load, bit for bit
  the same logits on the CPU. Qwen3-Next-80B-A3B Q4_K_M: tg 8.6 to 106,
  pp512 11 to 2027 (llama.cpp 94 and 2177).

### Fixed

- **`AlignedF32::zeros` sized its allocation with wrapping arithmetic**
  (GHSA-xj2w-fm6g-f5pj, reported by @ydongyeon; `frink-core` 0.26.0-0.63.0). `len * size_of(f32)`
  wraps from `len = 2**62`, and the page rounding `div_ceil(PAGE) * PAGE`
  wraps on its own just under a `usize`'s maximum (`2**62 - 1` needs
  `2**64 - 4` bytes), so `zeros` allocated one 16 KiB page, stored the
  `len` it was handed, and `Deref` handed out a `&[f32]` of that `len` over
  it: every index past 4096 was outside the allocation, from safe code, in
  every build without overflow checks. `Debug` built on the multiply and
  panicked, which is why it survived review. Both multiplications are now
  `checked_*` behind `page_rounded_bytes`, a `len` with no representable
  byte size is refused by name, and the boundary is tested on both sides.
  Nothing reachable from a model file was affected: the `len`s come from
  `state_floats`, and the tensors those hyperparams size are checked against
  the file before any state is allocated.
- **`SlotMemory` and `SlabRegion` promised their contract in prose only**
  (GHSA-94v8-9f79-j8qf, reported by @ydongyeon; `frink-core` 0.51.0-0.63.0). `SlotMemory::slot_ptr`
  is documented as valid for `geometry().row_bytes[0]` bytes and
  `SlabRegion::base` for `len()` bytes, and `SlotPool::new`,
  `ExpertBytes::as_slice`, `SlotSlab::write_slot` and `SlotSlab::copy_slot`
  all execute that promise under `unsafe`. Both traits were safe, so an
  implementation written without a line of `unsafe` could return a pointer
  into a shorter buffer and the store read past it. A runtime check is not
  available (nothing portable can ask an allocation how big it is), so the
  promise became what ADR 0004 prefers: an `unsafe trait` invariant, refused
  at compile time for an implementation that has not stated it. The three
  in-tree implementations (`SlotSlab<R>`, `HostRegion`, `MetalSlab`) are
  marked `unsafe impl`; off-tree implementors are a source break, which is
  the point.

- **A K-quant Qwen3.5 decoded and prefilled layer by layer on Metal**
  (#540). The loader built packed MoE planes for a dense layer's one
  expert, and every fused FFN refuses a layer with planes, so a Q4_K_M
  Qwen3.5-9B took a submission per matrix (tg 25 tok/s); and its Q8_0
  gate projections had no kernel in the prefill run (pp512 415). Planes
  are now built for routed layers only and the prefill run takes
  quantized gates as GEMMs: tg128 88.6, pp512 2335 (llama.cpp 86.2 and
  2502).

- **Gemma-4 reads `rope.dimension_count` and its `_swa` twin** (#635).
  The loader ignored both and rotated every head whole, so a file whose
  RoPE width is narrower than its head ran without error and answered
  as a different model. Each layer now rotates llama.cpp's `n_rot(il)`
  channels, with the sliding width defaulting to the full one as
  `load_hparams` does, and the first `n_rot/2` bands of `rope_freqs`.
  A width ggml aborts on (wider than the head, or odd) or zero is
  refused at load by key. The Metal stacks take one rotary width per
  run, so a file whose full and sliding widths differ stays on the host
  body. Released Gemma-4 files rotate whole heads and are unchanged.

- **`/v1/stats` throughput and request counts are true.** Nothing fed
  them: `throughput.decode_tps` and `prefill_tps` read `0.0` on every
  reply, and `requests.active` counted only streamed requests. Both
  decode paths now count prompt tokens as they are computed and
  completion tokens as they are committed, and every generation,
  streamed or not, is counted in flight, then `completed` or, after a
  cancel, the new `aborted`. `completed` used to count every row the
  request ring recorded, errors and embeddings included.

- **`POST /v1/cache/rebuild` holds a re-split to `FRINK_KV_BYTE_BUDGET`**
  (#632). A pool sized from a byte budget could be grown past it: the
  endpoint never consulted the pre-check that exists to refuse a split
  before the pool moves. It answers 400 with both byte figures now. The
  price of a split saturates, so a target large enough to overflow it
  is refused rather than wrapped into one that fits.

### Removed

- **Server groundwork with no caller** (#632): chunk-duration admission
  for the window and recurrent memory models (`serving::admission`,
  which the continuous batcher never served), the "last known value"
  stats type, the rebuild transitions for an out-of-process scheduler
  (timeout, never dispatched) and the gate's loading state, which the
  server never entered, and the prefix tree's sliding-window and
  recurrent-state fields left from caches already deleted.

## [0.63.0] - 2026-11-13

### Added

- **DFlash and DFlash2 drafts for speculative decoding** (#600).
  `frink run -m target.gguf -md draft.gguf` now takes a draft GGUF of
  llama.cpp's `dflash` architecture: a small stack that reads the
  target's residual stream at the layers it names, injects it into its
  own KV, and drafts a whole block from `[anchor, mask, ...]` in one
  non-causal pass. DFlash2's two-tap grouped convolution and candidate
  selector are both built. The draft's tokens and the scores they were
  chosen on match libllama's over four drafting rounds on three
  fixtures (`tests/dflash_graphs.rs`, goldens from
  `scripts/dflash_reference.cpp`). The DSpark, LiLiCorr and
  reduced-vocabulary variants refuse by name. The target exposes the
  inputs of chosen layers through `Decoder::forward_batch_with_taps`.
- `--spec-type` (`draft-simple`, `draft-dflash`, `none`; the other
  upstream types refuse by name), `--spec-draft-n-max` and
  `--spec-draft-n-min`, llama.cpp's spellings at the pin.

### Changed

- **`--spec-draft-n-max` defaults to 3 and `--spec-draft-p-min` to 0**,
  llama.cpp's defaults at the pin; they were 5 and 0.75. The old
  spellings `--draft-max` and `--draft-p-min` still work. Output does
  not change, only how much is drafted.
- **Continuous batching is opt-in on Metal too.** It was on by default
  on a Metal build, and its decode attends on the host: Qwen3-8B
  Q4_K_M with 7.4k tokens of context decoded at 2.5 tok/s on an M2 Pro,
  where the private loop, attending on the device, does 24.6 (llama.cpp
  does the same). `-cb`, `-np N` or `FRINK_CONTINUOUS_BATCHING=1` turn
  it on for many clients; without them concurrent requests serialize.
- **A Qwen3.5 / Bonsai prompt batch prefills as ONE Metal command
  buffer** (#540). The attention layers between the recurrent runs now
  run on the device too: Q/K/V GEMMs, the interleaved Q gate, the
  per-head QK norms, RoPE, the append to the sequence's f16 KV mirror
  (the host cache gets the same rows back), the attention and the gate.
  The device recurrence steps tokens one at a time as llama.cpp's
  `kernel_gated_delta_net` does, eight lanes a state row, where it
  chunked 16 tokens on a threadgroup a head (2.05 to 0.50 ms a layer);
  the Hadamard fold keeps its butterflies in registers, bit for bit the
  same (351 to 80 us at 512 x 17408); the f32 gate projections tile 8
  rows by 8 outputs. Bonsai-2-27B pp512 on an M5 Max, interleaved on a
  quiet GPU: 503 to 769 tok/s, the PrismML fork 718. Parity KL 1.18e-6.
- **Host GQA decode attention reads each K/V row once per head group**,
  not once per query head, and the contiguous kernel spreads its head
  groups over the cores. Bit-identical; the batched decode above goes
  from 2.52 to 3.65 tok/s.

### Fixed

- **Every `tokenizer.ggml.pre` llama.cpp knows now splits as libllama
  does, or is refused by name** (#629). Before, any `pre` without an
  arm here was tokenized with the GPT-2 pattern, fluently and wrongly:
  `falcon`, `jais-2`, `chameleon`, `kimi-k2`, `spark2_5`, `youtu`,
  `tekken` (Mistral's), `dbrx`, `smaug-bpe`, `grok-2`, `bailingmoe`,
  `seed-coder`, `ufakzeka`, `afmoe`, `laguna`, `exaone-moe`,
  `minicpm5`, `granite-embed-multi-97m`, and a file with no `pre` at
  all, which upstream gives its own four-regex `DEFAULT` list.
  `pixtral` was on the llama3 arm; upstream sends it to tekken's. The
  GPT-4o pattern now admits combining marks in its lookahead, as the
  pin does, and runs on the engine upstream runs it on. `ignore_merges`
  is honoured for the vocabularies that set it (llama3 and its arm,
  glm4/glm5, tekken/pixtral, youtu, minicpm5, granite-embed-multi-97m):
  a word that is a vocabulary entry the merges do not reach is now that
  one token, as in llama.cpp, where frink split it. `flint` is served.
  A `pre` llama.cpp does not know is refused, as llama.cpp refuses it;
  `soprano`, `whitespace`, `sarvam-moe` and the SPM-style values under
  `tokenizer.ggml.model = gpt2` stay refused, each with its reason.
  `tools/oracle/regex_split.py` checks every served `pre` against
  libllama's `unicode_regex_split`.

- **The prefix cache stored nothing for a greedy request on Metal**,
  and greedy is the server's default. The Metal decode folds the last
  projection into an argmax and keeps one id, and the store refused any
  request without a full logit row, so `FRINK_PREFIX_CACHE_ENTRIES`
  never hit for a client that sends no temperature. The KV is now
  stored without the row; an exact repeat recomputes its last position.
  A restored prefix also rebuilds the Metal arena, which a length check
  alone could mistake for another conversation's, and prefills its
  suffix in one batch rather than token by token. Qwen3-8B Q4_K_M,
  7.4k-token agent prompt on an M2 Pro: follow-up turns 38 s -> 2.3 s,
  greedy output identical to an uncached run.
- **The Metal private decode loop answered 500 to every request whose
  prompt-lookup draft was rejected.** Its KV lives on the device and the
  host caches stop at the prompt, but the speculative gate only asked
  whether the store could roll back, so the rollback hit the `truncate`
  assert. A store whose host rows do not reach the position now steps
  one token at a time.

- **Speculative decoding on Metal answered from zeroed keys after a
  rejected draft.** A rollback shortened the host KV cache but not the
  Metal arena, whose host rows Metal prefill leaves as placeholders, so
  the next verify rebuilt the arena from those placeholders. Greedy
  output with a draft model left the plain greedy path two tokens in.
  `Decoder::truncate_kv` now rewinds the arena with the host rows, for
  `frink run -md` and for the server's prompt-lookup speculation;
  `metal_speculation_rewinds_the_device_kv` holds it on a GPU.
- **Llama 3 tool calls written as bare JSON are tool calls.** Llama
  3.1/3.2 answer a custom tool with `{"name": …, "parameters": {…}}`
  and no `<|python_tag|>`. The non-streaming path only parsed text
  holding a known marker, and the streaming parser released the JSON
  as text before it could be read, so every such call reached the
  client as `content` with `finish_reason: "stop"` -- on
  `/v1/chat/completions`, streamed or not, and on `/v1/responses`. A
  Llama 3 turn that opens with `{` is now parsed as a call (held to the
  end of the stream when streaming); one naming no offered tool is
  returned as the text it was.
- **A Hermes/Qwen tool call ending a turn is a tool call.** With tools
  active the server stops on `</tool_call>` and cuts the stop string,
  and the parser then required that same closer, so the last call of
  every Hermes/Qwen turn reached the client as text, streamed or not. An
  unclosed block holding one complete call is now that call; one cut
  mid-JSON stays text.

## [0.62.0] - 2026-11-12

### Added

- **The Vulkan stack serves QKV bias and QK-norm** (#409). A bias is
  one broadcast add after its projection (Qwen2 and the GLM family); a
  QK-norm is the RMSNorm op per head or over the whole projection,
  after the bias and before RoPE (Qwen3, OLMoE). The graph fixtures the
  stack serves go from 12 to 21, each held to the CPU within 1e-3 (worst
  3.2e-4, a QK-norm, whose sum of squares is an f32 tree on the device).
  A layer with either records up to five more dispatches, so a
  submission holds a few fewer than 26 of them.

- **A Vulkan embedding gather, from the matvec shaders** (#409,
  #405). Every matvec shader is compiled a second time with a one-hot
  activation (`-DGATHER`): a row of the table against `e_c` is that
  row's value at column `c`, exactly, so each kind's decode is still
  written once and a gather cannot disagree with its matvec. The decode
  stack's first op gathers the token's row on the device when the
  embedding row is the first hidden state (no embedding scale, norm or
  position table). It costs a square matvec a token, left to tune on
  hardware. The Vulkan row of `docs/KERNELS.md` is now 0 host fallbacks
  in all three columns.

- **A Vulkan prefill stack: the layers of a prompt batch in one
  submission** (#409, step 6). The decode stack takes a batch of
  positions: the same ops recorded over the batch
  (`Batch::for_positions`), each buffer holding a row per position.
  RoPE and attention read their batch position from the dispatch grid;
  position `b` attends over the prefix and the batch up to itself. So a
  prefill of a plain llama-family dense model waits once per 26 layers
  instead of running norms, RoPE and attention on the host between
  batched matmuls. A batch of several positions is each position alone,
  bit for bit, and a prompt prefilled in two batches is the prompt
  prefilled in one. A batch whose score scratch would pass 256 MiB
  stays on the host. On Llama-3.2-3B Q4_K_M, `frink parity` is MATCH at
  a 300-token prompt (first-token KL 2.886e-5, the CPU's 2.875e-5) and
  over 48 decode steps, and the greedy tokens are the CPU's.

- **Vulkan shaders for the codebook kinds: IQ1_S, IQ1_M, IQ2_XXS,
  IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S** (#409, #405). One unit per
  16-value sub-block, the cut ggml's dequants use. The grids and sign
  table are not typed again in GLSL: they are one buffer at a fourth
  binding, filled from `frink_quant::iq_tables` when the runtime opens.
  Each kind is held to its `frink_quant` scalar twin as a matvec and
  as a GEMM, on MoltenVK and on lavapipe. Every weight kind now has a
  Vulkan matvec and GEMM: those two columns of `docs/KERNELS.md` fall
  from 7 host fallbacks to 0.

- **Vulkan shaders for the trit formats, TQ1_0 and PTQ1_0** (#409,
  #405). One GLSL body (`trit_common.glsl`) for both block geometries,
  a unit per packed byte, held to `frink_quant::ternary::dot_trits_f32`
  as a matvec and as a GEMM. The Vulkan matvec and GEMM columns of
  `docs/KERNELS.md` each fall from 9 host fallbacks to 7: the codebook
  kinds (IQ1_S to IQ3_S).

- **A Vulkan GEMM: a prefill batch is one dispatch** (#409, step 6;
  #405). The matvec shaders read a batch position from the dispatch
  grid's depth, so one shader per kind serves decode and prefill and
  each position of a batch is its matvec bit for bit
  (`frink_vulkan::runtime::Runtime::gemm`). `apply_batch` reaches it
  under `--device vulkan` for every kind with a shader, and the Vulkan
  GEMM column of `docs/KERNELS.md` falls from 22 host fallbacks to 9.
  Every (row, position) decodes its row again; decoding once per batch
  is left to tune on real hardware. On Llama-3.2-3B Q4_K_M with the
  prefill on Vulkan, `frink parity` is MATCH at a 300-token prompt
  (first-token KL 2.892e-5, the CPU's 2.875e-5) and over 48 decode
  steps, and the greedy tokens are the CPU's.

- **A Vulkan decode stack: every layer of a token in one submission**
  (#409, step 5). For a plain llama-family dense model the device runs
  norm, Q/K/V, RoPE, the KV append, attention, `wo`, the residual, norm,
  the SwiGLU FFN and the residual for every layer, and the token waits
  once (once per 26 layers on a deeper model: a submission holds 512
  dispatches). The host cache stays the authority. Each layer's K and V rows
  come back after that wait and are pushed to it, and the device KV is
  a mirror (`frink_core::vulkan_kv`) that is checked against the host
  rows by row count and newest K row, and rebuilt when they disagree.
  Which layers it serves is `fused_view`'s shared decision; it declines
  QKV bias, QK-norm, post-norms, windows, softcaps, RoPE `mscale`,
  routed experts and GeGLU, which keep the host body, and so does a
  run with `--ctk f32`: the device KV is f16, llama.cpp's default. F32 projections
  ride it through an F32 matvec shader the offload paths do not use.
  `decode_step_graphs::vulkan_decode_matches_cpu_and_llama_cpp` holds
  it to the CPU, f16 KV against f16 KV, within 1e-3 (4.2e-5 measured
  through MoltenVK), and to llama.cpp's decode goldens, over every
  graph fixture. It also fails on more than one submission per 26
  layers, and it runs in CI on lavapipe. On Llama-3.2-3B Q4_K_M (28
  layers, so two submissions a token) `frink parity` is MATCH with it
  at a 300-token prompt over 48 decode steps (worst KL 4.938e-4
  against the CPU's 4.941e-4), and the greedy tokens are the CPU's.

- **`--device vulkan`, and Vulkan devices numbered as llama.cpp numbers
  them.** `frink` and `frink-server` take `-dev vulkan` (a `--features
  vulkan` build). It runs on `Vulkan0`, chosen by llama.cpp's rule:
  every discrete and integrated GPU in loader order, or exactly the
  indices in `GGML_VK_VISIBLE_DEVICES`. `--list-devices` prints one
  `Vulkan<i>` row per visible device. frink used to take the first
  device with a compute queue, which on a machine with lavapipe
  installed could be the CPU driver (#409).

- **Vulkan decode matvecs for Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, IQ4_NL,
  IQ4_XS and MXFP4** (#409, #405). Each is a GLSL shader held to its
  `frink_quant` scalar twin on MoltenVK and on lavapipe, at shapes
  with unaligned row strides, idle invocations and several workgroups,
  through both upload paths. The Vulkan matvec column of
  `docs/KERNELS.md` falls from 17 host fallbacks to 9: the codebook
  kinds (IQ1_S to IQ3_S), TQ1_0 and PTQ1_0.

- **Vulkan layer ops, each one submission-chainable**: RMSNorm (whole
  row or per head), the residual add, RoPE (Norm and NeoX pairing,
  partial rotary width), an f16 KV append that rounds to nearest even
  as llama.cpp's f16 KV does, and GQA decode attention over that cache
  (#409, step 5a). `frink_vulkan::runtime::ops::Batch` records them,
  and any matvec between them, as one submission. RoPE's angles come
  from `frink_core::rope_table::rope_cos_sin`, whose table is held to
  every CPU rotation bit for bit, because a GPU's `sin` is not the
  CPU's. Each op is held to its CPU function in
  `frink-core`'s `vulkan_ops_seam` tests. No model uses them yet; the
  decoder wiring is the next step.

- **llama-server's `/props`, `GET /slots` and `/infill`, and slot
  erase.** A client written for llama-server no longer gets a 404 on
  them (#534).
  - `GET /props` answers in llama.cpp's shape with every field frink can
    state: `/completion`'s defaults, the context ceiling, the `-np`
    slots, the served name, path and file type, the template and its
    BOS and EOS, and the endpoint switches. Asleep it answers from the
    snapshot the sleep took. A field frink has no value for (`seed`,
    the knobs of samplers it does not have, llama.cpp's template caps)
    is left out, and `docs/API.md` lists each. `POST /props` is
    llama.cpp's 501 without `--props`.
  - `GET /slots` lists the continuous batcher's `-np` seats, the busy
    ones first, with llama.cpp's four always-present fields, and
    honours `?fail_on_no_slot`. `--slots` / `--no-slots` and
    `LLAMA_ARG_ENDPOINT_SLOTS` gate it as upstream. A deployment
    without seats says so by name.
  - `POST /infill` reads the vocabulary's FIM tokens as llama.cpp does
    (the GGUF keys, then the token texts), refuses a model without them
    in llama.cpp's words, validates the body with its messages,
    assembles the prompt as `format_prompt_infill` does (the repo-level
    `input_extra` pattern, the `-b` budgets, `--spm-infill`) and serves
    it through `/completion`'s path, prefilling the assembled ids as
    they are.
  - `POST /slots/{id}?action=erase` empties one slot and answers
    `n_erased`, dropping the prefix cache entry the slot's save or
    restore stored unless another slot holds the same prompt.

- **`frink parity --dump-tensors DIR`.** Both engines write the
  prompt's per-layer intermediates under llama.cpp's tensor names (the
  dumper through llama.cpp's own eval callback,
  `LLAMA_LOGITS_DUMP_TENSORS`), and `parity` prints each tensor's
  relative L2 distance over all rows, for the worst row and for the
  output row. It says at which layer and op two engines part, which a
  first-token KL cannot.

### Changed

- **A dense SwiGLU FFN is one Vulkan submission** (#409). Gate and up,
  a SwiGLU shader, and down are recorded in one command buffer with the
  intermediate left on the device, the Vulkan twin of CUDA's and
  Metal's `launch_dense_ffn_swiglu`, reached through
  `WeightMatrix::apply_gpu_dense_ffn_swiglu` from every dense decode
  layer. A layer's decode drops from four queue round trips to three.
  On Llama-3.2-1B Q4_K_M and Q8_0, `frink parity` and the greedy tokens
  are unchanged with `FRINK_VULKAN=1`.

- **CPU activation quantization and the RMS norm are ggml's, bit for
  bit (#476).** The `Q8_K` quantizer in front of every K-quant integer
  dot now takes ggml's `iscale = 127/amax`, `d = 1/iscale` and rounds
  half to even; the `Q8_0` one (Q8_0, Q4_0, IQ4_NL, MXFP4) stores its
  scale as f16 and follows the host ISA's `quantize_row_q8_0` (NEON
  `1/d`, AVX `127/amax`, both half to even). The RMS norm sums its
  squares in order in f64, as `ggml_compute_forward_rms_norm_f32` does,
  where it summed in f32 lanes. Fed llama.cpp's own dumped inputs,
  frink's Q8_0 and MXFP4-model matmuls were up to 2e-3 and 3e-3 off
  libllama's per op; they are now identical, and on Llama-3.2-1B Q8_0
  and gpt-oss-20b everything before layer 0's attention is
  bit-identical. This changes tokens on every CPU int-dot path.
  gpt-oss-20b's first-token KL against llama.cpp on a 64-token prompt
  goes from 3.4e-3 to 4.6e-4, below the 3.4e-3 between two llama.cpp
  builds.

- **The CUDA decode matvecs run as llama.cpp's do, by default.** The
  dp4a matvecs of 0.61.0 (the activation quantized once to q8_1, Q4_K,
  Q6_K, Q8_0 and MXFP4 rows dotted against it with `dp4a`, llama.cpp's
  `mmvq`) are now what CUDA decode runs, which moves the decode default
  to llama.cpp CUDA's rounding (ADR 0009). On an A100 they are
  token-identical to the CPU under `frink verify` on Llama-3.1-8B
  Q4_K_M and Q8_0, gpt-oss-20b and Qwen3-30B-A3B, and `tg128` goes from
  83.2 to 128.4 tokens/s on Llama-3.1-8B Q4_K_M (llama.cpp at the pin:
  161.3), 83.7 to 100.7 on its Q8_0, 104.1 to 146.5 on gpt-oss-20b and
  83.7 to 90.1 on Qwen3-30B-A3B. `FRINK_CUDA_MATVEC=wide` (or `narrow`)
  keeps every kind on the f32 kernels for an A/B; the other kinds stay
  on them either way. The decode tests' references now dot what the
  matvec reads, the activation's q8_1 rounding by default and its f32
  values under `wide` and `narrow`, by the same once-read switch
  (#133).

### Fixed

- **`-ngl 0` and `-dev cpu` turn Vulkan off.** Each binary set
  `FRINK_METAL` and `FRINK_CUDA` from its own copy of the device match,
  and none set `FRINK_VULKAN`. A run with `FRINK_VULKAN=1` and `-dev
  cpu` did its decode matvecs on the GPU while saying `device=cpu`, and
  a `frink bench -ngl 0` row could be labelled `cpu` for a Vulkan run.
  The three copies are now one, `frink_models::offload` (#409).

- **DRY's scan window defaults to llama.cpp's 64 tokens.** frink
  defaulted `dry_penalty_last_n` to `-1`, the whole context, from an
  older `common.h`. At the pin it is 64 (`common/common.h:251`), so a
  request that set `dry_multiplier` alone scanned a different window
  from llama-server's.

- **A crafted GGUF refuses at load instead of exhausting memory or
  panicking.** `block_count` or `nanbeige.num_loops` of 2^31 made the
  loader allocate until the OS killed it, and 55 other hostile values
  panicked: zero layers indexing an empty per-layer array, a one-layer
  minimax-01, and `rope_freqs` lengths that did not match the rotary
  width. The layer count is now capped at llama.cpp's
  `LLAMA_MAX_LAYERS` (512), as its loader refuses, and each of the
  others is a named refusal. `tests/hostile_metadata.rs` sets every
  integer key of every graph fixture to a hostile value (#577).

- **`frink bench` reports llama-bench's statistics.** It printed the
  median ± the population stddev and said that is what llama-bench
  prints. llama-bench prints the mean ± the sample stddev
  (`llama-bench.cpp:102-118`), and frink's own `-o json` already did.
  So the `--compare` gap divided llama.cpp's mean by frink's median.
  The table, the gap and the receipt (schema 4, `frink_stat`) now take
  the mean and the sample stddev, and `--render` takes the mean of every
  receipt's samples, so the published rows moved by under 2% (#481).

## [0.61.0] - 2026-11-09

### Fixed

- **The CUDA device probe no longer swaps the process's panic hook.**
  It installed a silent hook around its cudarc call, so a panic on any
  other thread in that window lost its message and its server journal
  record (seen as the journal's panic-hook test failing under
  `cargo test --workspace`). The probe now opens the driver library
  itself first, under cudarc's names, and returns no device when it
  will not open. A test fails if any frink-cuda source swaps the hook.

### Changed

- **The CUDA int8 prefill GEMM is tuned per card.** On an A100 it
  converts each `mma` result to f32 with an exact integer add instead
  of `cvt`, which runs at a quarter of the f32 rate there: the Q4_K
  14336 x 4096 x 512 GEMM went from 1.16 to 0.84 ms and Llama-3.1-8B
  Q4_K_M `pp512` from 2141 to 2402 tokens/s. On an A10G the same change
  measured 15% slower, so other cards keep `cvt`. Q8_0 GEMMs whose
  128-token tiles still fill the device take them, halving the weight
  reads: on an A10G its 4096 x 14336 x 512 GEMM went from 1.73 to
  1.24 ms. `FRINK_CUDA_MMQ_COLS` holds the tile for an A/B (#259).

- **CUDA prefill multiplies Q8_0 and Q4_K weights on the int8 tensor
  cores.** The prefill GEMM converted its activations to f16 and ran
  `mma.m16n8k16` in f16. llama.cpp's CUDA prefill quantizes them to q8_1
  instead and multiplies on the int8 tensor cores (MMQ), which Ada and
  Ampere run at twice the f16 rate, so frink was both slower and off the
  oracle's arithmetic. The activations are now quantized once per GEMM
  input exactly as `quantize_mmq_q8_1` quantizes them, and a new int8
  GEMM (`mmq`) scales each 32-value run's exact int32 dot in ggml's
  order, Q4_K's half-rounded scales and min term included. On an A10G a
  Q4_K 14336 x 4096 x 512 GEMM went from 1.65 to 0.89 ms, and
  `pp512` from 2748 to 4080 tokens/s on Llama-3.2-3B Q4_K_M, 1614 to
  2232 on Llama-3.1-8B Q4_K_M and 1449 to 1889 on its Q8_0, each
  token-identical to the CPU. On an A100, whose f16 tensor cores
  accumulate in f32 at full rate, the gain is smaller: Llama-3.1-8B
  Q4_K_M `pp512` from 2058 to 2168. Q6_K has a loader but measured
  slower, so it keeps the f16 body. `FRINK_CUDA_MUL_MM=tc` keeps every
  kind there. A routed batch's experts have the int8 grouped form too,
  MXFP4 included, behind `FRINK_CUDA_MOE_MMQ=1`: on an A100 it measured
  6 to 8% slower than the f16 grouped GEMM on Qwen3-30B-A3B and
  gpt-oss-20b, so it is off by default (#259).

- **A CUDA decode token routes its MoE layers on the device.** Each
  routed layer downloaded its router's logits and waited for the host
  to pick the experts, 48 waits a Qwen3-30B-A3B token while the GPU sat
  idle. A kernel now takes the top-k and the weights by the host's own
  rule for plain softmax routing (optionally renormalised) and for
  gpt-oss's, each chosen expert's weights are gathered from a per-layer
  table of all of them, and the routed matvecs read those; the chosen
  ids come back with the stack's one download for the activation
  counts. Other gating rules and prefill batches route on the host, and
  `FRINK_CUDA_DEVICE_ROUTE=0` keeps every token there. On an L40S a
  Qwen3-30B-A3B token went from 9.0 to 7.8 ms and a gpt-oss-20b token
  from 7.3 to 6.3 ms, token-identical to the CPU (#133).
- **A CUDA prefill batch routes and groups its MoE tokens on the
  device.** A routed layer in a prompt downloaded its router's logits,
  routed every token on the host, built the expert groups there and
  uploaded them, about 6 ms a layer with the GPU idle. The routing
  kernel now takes the whole batch, three small kernels group the pairs
  by expert (counts, offsets, a scatter), and each projection is one
  grouped GEMM over every expert of the layer, reading the offsets and
  the gather from the device. On an A10G a Qwen3-30B-A3B `pp512` step
  went from about 532 to 330 ms and a gpt-oss-20b one from about 345 to
  293 ms, token-identical to the CPU (#259).
- **A CUDA prefill batch's attention runs on the tensor cores.** The
  SIMT kernel did every product as an f32 FMA, about 4.6 TFLOPS on an
  L40S and 15 ms of a 165 ms Llama-3.1-8B pp512 step. On `sm_80` and
  up, at head widths 64, 128 and 256, a new kernel computes Q K^T and
  P V with `mma.sync.m16n8k16` (f16 operands, f32 accumulation) and
  the online softmax between them in f32. The query heads of one KV
  head share a block, and so its K/V tiles. The causal and window
  bounds are computed, so a block reads only the keys its rows can
  see. Windows, the logit softcap and gpt-oss's sinks are all served.
  Q, K, V and the probabilities round to f16 as llama.cpp's flash
  attention rounds them, and the hardware test holds the output to the
  error that rounding can cause. The kernel text matches a host twin
  bit for bit on a CPU
  (`crates/frink-cuda/tools/prefill_attn_tc_host_check`). On an A100,
  `frink verify` over a 512-token prompt is token-identical to the CPU
  on Llama-3.1-8B, Qwen2.5-7B (GQA 7), gpt-oss-20b (sinks, head width
  64), Gemma-3-12B (head width 256, windows) and Gemma-2-9B (softcap),
  and `pp512` went from 2056 to 2297 tokens/s on Llama-3.1-8B Q4_K_M,
  2394 to 2624 on Qwen2.5-7B, 2021 to 2161 on gpt-oss-20b, 1221 to 1344
  on Gemma-3-12B and 1386 to 1597 on Gemma-2-9B.
  `FRINK_CUDA_PREFILL_ATTN=simt` keeps the SIMT kernel (#259).

- **`FRINK_CUDA_MATVEC=dp4a` runs the CUDA decode matvecs as llama.cpp
  does.** frink's decode matvecs read the activation as f32 and
  multiply each weight in float, which on an L40S left a
  Llama-3.1-8B token GPU-bound at 8.9 ms against llama.cpp's 7.35. The
  switch quantizes the activation once to q8_1 on the device
  (`quantize.cu`'s arithmetic: `d = amax / 127`, `roundf`, the f16 of
  the f32 block sum) and dots Q4_K, Q6_K, Q8_0 and MXFP4 rows against it
  with `dp4a`, following `vecdotq.cuh`'s `vec_dot_*_q8_1` and `mmvq`'s
  launch geometry (four warps a row, two for the K-quants on
  Volta/Turing, several rows a threadblock for a short row), in the
  routed-expert form too. One quantization serves every matvec that
  reads the vector: Q, K and V, gate and up, a routed layer's router
  and its experts. That is 3.6x fewer activation bytes per row and
  three to four times fewer instructions per weight, and it moves
  decode's rounding to llama.cpp CUDA's (ADR 0009). On an A100,
  `frink verify` is token-identical to the CPU under it on
  Llama-3.1-8B Q4_K_M and Q8_0, gpt-oss-20b and Qwen3-30B-A3B, and
  `tg128` went from 83.2 to 128.4 tokens/s on Llama-3.1-8B Q4_K_M, 83.7
  to 100.7 on its Q8_0, 104.1 to 146.5 on gpt-oss-20b and 83.7 to 90.1
  on Qwen3-30B-A3B. Off by default for now: the older decode tests hold
  the matvec to an f32 reference at bounds q8_1 activations cannot
  meet (#133).

## [0.60.0] - 2026-11-09

### Added

- **gpt-oss runs in the resident CUDA stack.** Every gpt-oss layer took
  the host path, 2017 host waits a prefill step and 385 a decode token.
  The stack now applies its attention sinks (one logit per head in both
  attention kernels' softmax, folded in as the host folds it), the bias
  on `wo`, each routed expert's three biases (through a pointer table
  over a prefill batch) and the clamped SwiGLU, and routes its biased
  router logits by the host's own rule. On an A10G gpt-oss-20b MXFP4
  takes 27 host waits a step or a token, `pp512` went from 24 to 1485
  tokens/s and `tg128` from 19.5 to 31.0, token-identical to the CPU.
  Metal keeps the host path (#133, #259).

### Changed

- **MXFP4 decode matvecs are coalesced, and biased experts take the
  five-launch decode.** The MXFP4 matvec gave each thread a whole
  17-byte block and looked every E2M1 code up in a `__constant__`
  table, whose reads serialise across a warp. It now splits a block's
  elements across lanes as the Q8_0 one does and builds each code's
  value from its bits, and its routed form runs a token's experts in
  one launch per projection, gpt-oss's expert biases added between
  them. On an A10G gpt-oss-20b MXFP4 `tg128` went from 31.0 to 85.7
  tokens/s (#133).

## [0.59.0] - 2026-11-09

### Added

- **Routed MoE layers run in the resident CUDA decode stack.** An MoE
  layer ran every decode token on the per-op path, 577 host waits a
  Qwen3-30B-A3B token. The stack now takes a routed layer at one token:
  the attention as for a dense layer, the router on the device, its
  logits back to the host's own routing (`route_for_layer`, so every
  gating function routes as it does on the CPU), and the chosen experts
  on the device in five launches: gate, up and down each indexed by
  expert through a pointer table, the gated activation, and a combine
  that sums the experts from zero in the routing's order. A
  Qwen3-30B-A3B token now waits on the host 51 times. Shared
  experts, the gpt-oss FFN and a few rarer shapes keep the host path
  (#133).
- **Routed MoE layers run in a CUDA prefill batch.** A routed layer in
  a prompt took the host path. The router now runs over the whole batch,
  its logits come back once for the host to route every token, and each
  projection of every chosen expert is one grouped tensor-core GEMM over
  the tokens routed to it, then each token's experts are summed in its
  routing's order. On an A10G Qwen3-30B-A3B Q4_K_M `pp512` went from
  about 77 to 962 tokens/s. It needs `sm_80` and up, and older cards
  keep the host path (#259).
- **CUDA rows in `benchmarks/RESULTS.md`**: ten models on an L40S at
  0.58.0 against llama.cpp at the pin, the job that measured them
  (`tools/hf_jobs/cuda_bench.sh`), and a Performance section in the
  README (#542).

### Changed

- **Gemma's layers stay on the GPU under CUDA.** The resident CUDA stack
  refused a GeGLU feed-forward, so Gemma 2 and 3 ran every decode token
  and prefill step on the per-op path, 337 host waits a Gemma-3-12B
  token. The stack now runs GeGLU in ggml-cuda's tanh form beside
  SwiGLU. On an L40S, Gemma-3-12B Q4_K_M `pp512` went from 82 to 727
  tokens/s and `tg128` from 33 to 55 (#133, #259).
- **The CUDA prefill GEMM stages its weight rows before dequantizing.**
  The tensor-core GEMM dequantized each weight sub-block straight from
  global memory a byte at a time, the warp's lanes on 32 different
  rows. It now stages each row's raw blocks with coalesced word loads
  and loads its fragments with `ldmatrix`: 1.5x on the Q4_K 14336 x
  4096 projection on an L40S (63 to 107 TFLOPS), and Llama-3.1-8B
  Q4_K_M `pp512` from 1346 to 1648 tokens/s. `mul_mm_bench` times
  the GEMM alone (#259).
- **A CUDA prefill step's K/V comes back through page-locked memory, in
  parallel, and stays on the GPU.** The stack's one download (143 MB
  for Llama-3.1-8B `pp512`) went to pageable memory at 1.9 GB/s, then
  was copied twice more on one host thread: 208 of the step's 383 ms
  on an L40S. It now lands in a reused page-locked buffer (11 ms) and
  is pushed into the layers' caches in parallel straight from there.
  The prompt's rows are also written into the device mirrors a decode
  token attends over, so the first token does not upload the prompt
  again (#259).
- **CUDA prefill attention is tiled over the keys.** One warp per query
  row read every key from global memory, about 4 GB of L2 traffic a
  Llama-3.1-8B layer at `pp512`. A block of query rows now stages each
  tile of keys in shared memory once (#259).
- **CUDA decode matvecs give a row several warps.** A row gets as many
  warps as it has trips of its blocks, up to 8, as llama.cpp's decode
  matvec does: on an A10G Llama-3.1-8B Q4_K_M `tg128` from 65.0 to
  71.3 tokens/s. `FRINK_CUDA_MATVEC_WPR` overrides the choice for an
  A/B, and `matvec_bench` times the decode shapes (#133).
- **CUDA kernel outputs are no longer zeroed before the kernel writes
  them.** An L40S profile shows 1 286 memsets where it showed 100 682
  (#133).
- **The CUDA row RMSNorm reduces by warp shuffles**, and one long row
  gets up to 1024 threads (#133).

## [0.58.0] - 2026-11-08

### Added

- **`POST /apply-template`**, llama-server's prompt preview: a chat
  completions body in, the rendered prompt out as `{"prompt": ...}`,
  nothing generated. It renders through the chat route's own path, so
  the prompt is the one that request would be served (#534).
- **Latency histograms and prefix reuse on `/metrics`**, on every
  deployment: time to first token, decode time per output token and
  whole-request duration as Prometheus histograms, and the prompt
  tokens the prefix cache served beside all prompt tokens, so the
  cache's hit rate is one division. `/v1/requests` carries
  `cached_tokens` per request.
- **`-md` / `--model-draft` on `frink-server`**, with `--draft-max` and
  `--draft-p-min` and their `LLAMA_ARG_*` variables, as llama-server
  takes them. The draft model loads once and every request on the
  private decode loop drafts with it, KV of its own, in place of prompt
  lookup. The output is the output without it: a drafted token is kept
  only when it is the target's own draw. A deployment that would accept
  the flag and not draft (continuous batching, the paged store, a
  recurrent or dedicated-engine model, a drafter of another vocabulary
  or one whose KV lands on the device) is refused at startup by name,
  and a model swapped in later is held to the same drafter.
  `frink run -md` loads through the same function.

### Fixed

- **`--list-devices` did not list Vulkan** on either binary, though
  `--features vulkan` builds a Vulkan backend. A Vulkan build now asks
  the loader and prints the device it found, or why there is none, and
  `frink-server` takes the `vulkan` feature too (#543).

- **Three request fields were accepted and ignored.**
  `max_completion_tokens`, OpenAI's current name for the output budget,
  was dropped, so a request that set it ran to the 32768-token default.
  It is now the budget, as llama-server reads it, and a request whose
  `max_tokens` disagrees is refused naming both. `parallel_tool_calls:
  false` returned every call. It now returns the first, on chat and on
  `/v1/responses`. `stream: true` on `/v1/completions` was answered in
  one JSON body, and is now refused by name, pointing at the two
  endpoints that stream.


## [0.57.0] - 2026-11-08

### Fixed

- **A replayed tool call failed on Functionary v3.2.** frink parsed
  every call's `arguments` into an object, and Functionary v3.2 adds
  them to a string, so a tool round trip raised "string and map".
  llama.cpp parses them only for a template that reads an object
  (`supports_object_arguments`), and so does frink now, on a probe it
  runs at load. A call whose `arguments` are not JSON is refused for
  such a template, as llama.cpp refuses it. 14 of 525 census prompts
  differ now (#509).
- **Gemma 2, TranslateGemma and K2 Horizon refused conversations that
  llama-server renders, and Ministral 3, Devstral and Gemma 4 rendered
  them differently.** llama.cpp reshapes the messages for these
  templates before rendering, and frink did not. Both `frink run` and
  `frink-server` now do. A system turn the template will not show
  folds into the next message (`system_message_not_supported`), so
  Gemma 2 no longer fails with
  "System role not supported". Ministral 3 and Devstral get their
  reasoning and text as typed content blocks, so Ministral's earlier
  thoughts reach the prompt. K2 Horizon gets an empty reasoning field on
  each assistant turn without one. An older Gemma 4 template gets a
  call and its results as one turn with `tool_responses`, and
  TranslateGemma gets each user turn as one item with its language
  codes (`en-GB` unless `chat_template_kwargs` names them). 20 more
  prompts of the libllama render census match: 15 of 525 differ now
  (#514). Firefunction v2 and Command R+ still fail where llama.cpp's
  engine reads a missing value as empty in `+`. minijinja has no hook
  for that, so `docs/CLI.md` lists it as a difference from llama.cpp
  (#522).

## [0.56.0] - 2026-11-08

### Added

- **`--chat-template`, `--chat-template-file`, `--chat-template-kwargs`,
  `-rea` / `--reasoning` and `--reasoning-effort`** on `frink run` and
  `frink-server`, with their `LLAMA_ARG_*` variables (#404). A template
  is checked at startup, as llama.cpp checks it. A bare name other than
  `chatml` is refused: under `--jinja`, llama.cpp's default, `llama3`
  compiles as plain text and every prompt becomes that word. Server
  defaults sit under anything a request says. `-rea`,
  `--reasoning-effort` or `--reasoning-preserve` beside a
  `--chat-template-kwargs` that sets the same key to another value is
  refused: llama.cpp keeps the later of the two, an order frink does not
  keep.
- **`--reasoning-preserve` and `--no-reasoning-preserve`**, with
  `LLAMA_ARG_REASONING_PRESERVE`, on `frink run` and `frink-server`
  (#508).
- **A libllama chat-render oracle.** `tools/oracle/chat_render.cpp`
  prints the prompt llama-server builds for a request, through
  llama.cpp's own flag parser and chat code at the pin. CI's oracle job
  renders every template llama.cpp bundles through it and through
  frink-server, and fails on a difference that
  `crates/frink-server/tests/llama_renders/known_differences.txt` does
  not list with its issue. It found 161 of 525 prompts that differ,
  filed as #512, #513, #514, #515 and #509. 35 differ now.

### Fixed

- **Offering tools turned thinking on, and a request's
  `enable_thinking: true` also sent `thinking_mode: "enabled"`.**
  llama-server does neither, so Apertus said "Deliberation: enabled"
  and MiniMax-M3 "Current thinking mode: enabled" where llama.cpp's
  prompt says "disabled" and "adaptive". Thinking now follows the
  template's default, `-rea` and the request, as in llama-server
  (#515). The text preamble frink writes for a template that ignores
  `tools` stays, and `docs/API.md` lists it as a difference from
  llama-server.
- **Every tool request rendered another prompt from llama.cpp's** on
  the templates that print their tools: Qwen 2.5, QwQ, Qwen3 and 3.5,
  GLM, Kimi K2, MiniMax, DeepSeek V3.2 and V4, Llama 3.1 to 3.3,
  Granite, Mistral, Hermes, LFM, Laguna and others. A map reached the
  template with its keys sorted (`{"function": ..., "type": "function"}`)
  where llama.cpp keeps the request's order, and `{{ tool }}` printed
  JSON where llama.cpp prints Python's literal syntax, which Apriel 1.5
  and 1.6 use. `serde_json` and minijinja keep insertion order now, and
  a replayed call and a message reach the template in llama.cpp's key
  order. All 51 of those census rows match libllama (#513). A
  `json_schema` or forced tool call also enforces `required` members in
  the schema's order now, as llama.cpp does, not alphabetically.
- **Thinking models did not think by default, and Llama 3.1 and 3.3
  dated every prompt 26 Jul 2024.** llama.cpp passes `enable_thinking`
  to every render, `true` where the template supports thinking, and
  `date_string` and `datetime` with today's date. frink passed none of
  them. So DeepSeek V3.1, V3.2, V4 and V4-Flash, QwQ, R1-Distill-Qwen,
  Gemma 4, Laguna-XS, MiniCPM5, Reka-Edge, Bielik v3 and Command R7B
  rendered with thinking closed where llama-server and llama-cli open
  it, and Llama 3.1 and 3.3 printed their template's fallback date.
  Dates, `strftime_now`'s included, are now local time, as llama.cpp's
  are. 72 prompts of the libllama render census now match (#512).
- **Multi-turn reasoning rendered a different prompt from llama.cpp's**
  on GLM-4.7-Flash, LFM3, LFM2.5 and Nemotron-3-Nano, on Laguna-S-2.1
  with thinking off, and on DeepSeek-V4 with thinking on. llama.cpp sets
  `preserve_reasoning` by default and passes it to templates as four
  variables (`preserve_thinking`, `clear_thinking`,
  `truncate_history_thinking`, `drop_thinking`). frink set none, so
  those templates dropped every earlier turn's reasoning where
  llama.cpp keeps it, and the same conversation gave different tokens.
  Their reasoning conversations now render libllama's bytes (#508).
  Their tool requests still differ (#513), and so does DeepSeek-V4 with
  thinking left at its default (#512).
- **A `LLAMA_ARG_*` variable could beat an explicit flag.** Variables
  were added after the command line, so between two flags where the
  last wins, the variable won. llama.cpp applies them first.
- **Tool calling used frink's own prompt on most models, without saying
  so.** At load, frink renders a template with a probe tool to learn
  whether it handles tools, and read an error as "no". `tojson` took no
  arguments and maps had no `.items()`, so that probe failed on Llama
  3.1/3.2/3.3, GLM, Kimi K3, MiniMax, DeepSeek R1/V3.2/V4, GPT-OSS,
  Gigachat and others. Those models were sent a generic text preamble
  instead of the tool format they were trained on, and a call often came
  back as plain text with `tool_calls` empty. On Llama 3.2 the same
  request now returns `finish_reason: tool_calls` and a parsed call.
- **Chat templates that llama.cpp renders and frink refused.** Plain chat
  failed with a render error on Qwen3-Coder and Nemotron-3 (`is iterable`
  accepted `none`, then `length` failed on it). LFM3, LFM2.5, Laguna and
  IFM-K2 did not compile (`{% generation %}`). Kimi K2 failed on a tool
  round trip (no `.append` or `.pop`), and `.replace()` and `.format()`
  are new too. The sweep over local GGUFs missed all of this because it
  renders one plain conversation. `upstream_template_census` now runs
  every template llama.cpp bundles through four conversation shapes in
  CI's oracle job, and nine of them are pinned to real jinja2's bytes on
  every PR.
- **Booleans and `none` printed as `true` and `none` in a template**,
  where jinja2 and llama.cpp print `True` and `None`. A template that
  prints one got a different prompt, silently. minijinja 2.24 fixes it
  and also parses an inline `if` in a keyword argument, which MUSE's
  templates need.

## [0.55.0] - 2026-11-07

### Changed

- **Vulkan runs Q/K/V and gate/up as one submission each** (#409).
  `Runtime::matvec_many` records several matvecs of one activation into
  one command buffer, with one upload and one wait, and the outputs
  packed at aligned offsets. It is the Vulkan arm of
  `WeightMatrix::apply_gpu_multi`, so `apply_three` and `apply_pair`
  reach it as they reach Metal's and CUDA's. A layer goes from seven
  queue round trips to four. Llama-3.2-1B Q4_K_M on MoltenVK still gives
  the CPU's greedy tokens, at about 30 tok/s, up from 25. Still opt-in.

- **Vulkan matvecs keep their weights on the device and their pipelines
  built** (#409). A new `frink_vulkan::runtime::Runtime` uploads each
  weight once and keeps it resident, keyed by host address and checked
  against the same 192-byte fingerprint `frink-cuda`'s cache uses (now
  shared, `frink_quant::fingerprint`). It also builds each pipeline once
  and reuses one command buffer. Weights go to `DEVICE_LOCAL` memory:
  through a mapping when it is host-visible (unified memory, resizable
  BAR), otherwise through a staging copy, the path a discrete Radeon
  takes, and both paths are tested against the scalar twins. The
  shaders now give each row a whole workgroup and reduce in shared
  memory, as llama.cpp's matvec does, and Q8_0 joins them in GLSL. That
  deletes the hand-emitted SPIR-V emitter, about 1,280 lines.
  Llama-3.2-1B Q4_K_M on Vulkan (MoltenVK, M2 Pro) still gives the CPU's
  greedy tokens and went from 0.9 to 25 tok/s against the CPU's 111.
  Vulkan is still opt-in.

### Fixed

- **The Vulkan seam tests compared Vulkan with itself.** Since
  `WeightMatrix::apply` gained its Vulkan gate (#497), the "CPU" side of
  both seam tests was `apply`, which under `FRINK_VULKAN=1` is the
  Vulkan path. They now compare against `apply_cpu`.

## [0.54.0] - 2026-11-07

### Added

- **Vulkan decode matvecs for Q4_0, Q4_K, Q5_K and Q6_K** (#409), so a
  Q4_K_M or Q5_K_M model's matvecs can run on any Vulkan GPU, including
  every Radeon ROCm does not support. The shaders are GLSL
  (`crates/frink-vulkan/shaders`), compiled by `glslangValidator` and
  committed as SPIR-V, so a build needs no shader compiler; a test
  recompiles them and fails on drift when the pinned compiler version is
  present. Each runs against its `frink_quant` scalar twin on MoltenVK,
  and Llama-3.2-1B Q4_K_M decodes on them to the CPU's greedy tokens.
  `frink-cli --features vulkan` builds it. **Opt-in** (`FRINK_VULKAN=1`)
  because it is still the beachhead's per-call pipeline: 0.9 tok/s
  against the CPU's 99 here.

- **`frink-rocm`, the ROCm beachhead** (`docs/plans/amd.md`, #494).
  frink's CUDA kernels are runtime-compiled text, so this crate compiles
  that same text for AMD GPUs through ROCm's `hiprtc` behind a small HIP
  prelude, as llama.cpp's `ggml-hip` builds `ggml-cuda`. **Every**
  kernel frink would run on AMD (83 of them: decode matvecs, GEMMs,
  gathers, attention, prefill, elementwise) compiles for all eight
  served RDNA targets (gfx1030 through gfx1201, Strix Halo's gfx1151
  included), 664 compiles, gated in CI in a stock runner with ROCm 6.4
  and no GPU. CDNA (MI-series) is refused by name: it runs wave64 and
  the kernels still assume 32 lanes. A Q8_0 matvec launch through the
  `dlopen`ed HIP runtime is written against its scalar twin and has
  **never run on an AMD GPU**; no frink model runs on ROCm yet (phase
  R2). Not published.
- **`--list-devices` names an AMD Ryzen AI NPU** (#494). On Linux it
  reads sysfs for the PCI IDs the `amdxdna` driver binds (`0x1502`,
  XDNA; `0x17f0` and kin, XDNA2: Strix, Strix Halo, Kraken) and prints
  the generation, the bound driver, and that frink does not use it yet:
  there are no NPU kernels (`docs/plans/amd.md`, phase N). No XRT is
  needed to detect it.

### Fixed

- **`FRINK_VULKAN=1` reached no model matvec.** `WeightMatrix::apply`
  tried CUDA and Metal only, so the Vulkan seam answered its own tests
  and nothing else, and a Vulkan run printed the CPU's tokens at the
  CPU's speed. It now has the third gate. Also fixed on the way: the
  seam's shape check compared every kind against Q8_0's 32-value block,
  which would have refused any K-quant into a silent CPU fallback.

## [0.53.0] - 2026-11-07

### Added

- **`frink bench -b N` / `-ub N`**, llama-bench's logical and physical
  batch (#404). They resolve to one size as llama.cpp resolves them
  (the smaller; either alone stands for both), now one shared function
  (`frink_core::argv::effective_ubatch`) for `frink bench` and
  `frink-server`, and the `pp` and `pp+tg` rows submit their prompt in
  pieces of that size, as `test_prompt` does. Neither given keeps the
  whole prompt in one pass. The `llama-bench` not-accepted count falls
  to 21.
- **`frink bench -pg PP,TG`**, llama-bench's combined test (#404): a
  batched prompt and then a generation continuing from it, timed as one
  test at `(pp + tg) / time` and named `pp512+tg128`, as llama-bench
  does. `--compare` passes it on, `-d` applies, and `-o` reports it with
  both `n_prompt` and `n_gen`. Refused on the Gemma-4 engine, which has
  no batched prefill. The `llama-bench` not-accepted count falls to 23.
- **`--offline` on `frink run`, `frink bench` and `frink-server`**
  (and `LLAMA_ARG_OFFLINE` on the server), llama.cpp's "forces use of
  cache, prevents network access" (#404). A `-hf` reference resolves
  its file or quant tag against the frink cache directory alone; one the
  cache does not hold is refused naming the directory. The not-accepted
  counts fall to 152 (cli), 226 (server) and 24 (bench), and the
  server's unread `LLAMA_ARG_*` count to 126.

## [0.52.0] - 2026-11-07

### Changed

- **Every weight kind has an integer dot on the CPU.** IQ1_S, IQ1_M and
  TQ1_0 join `frink_quant::iq_q8k` (`ggml_vec_dot_{iq1_s,iq1_m,tq1_0}_q8_K`);
  the IQ1 delta rides in the same int8 lane as `8 * grid + delta` with a
  factor of 1/8, which is ggml's `sumi + IQ1S_DELTA * sumi1` exactly.
  PrismML's PTQ1_0 (Bonsai) gets SDOT and AVX2 arms over Q8_0
  activations, its fork's `vec_dot_type`, with the existing
  `dot_trits_q8` as the scalar twin. The CPU `f32` cells in
  `docs/KERNELS.md` go from 5 to 1, and that one is `Q8_1`, an
  activation format. `frink parity` at the pin: TQ1_0 first-token KL
  8.4e-2 to 3.1e-2; IQ1_S and IQ1_M move slightly the other way inside
  the drift these files show on the f32 path (#476).

### Added

- **`frink bench -d N`**, llama-bench's `--n-depth` (#404): each test runs
  with N context tokens already in the KV cache, filled untimed before
  every repetition as llama-bench's depth run does, and the row is named
  `pp512 @ d4096` as llama-bench names it. `--compare` passes `-d` on,
  the structured `-o` formats carry `n_depth`, and the depth context is
  part of the workload digest (a depth-0 row's digest is unchanged).
  The `llama-bench` not-accepted count falls to 25.
- **`frink bench` takes llama-bench's `-hf` / `-hff` / `-hft` and `-ctk` /
  `-ctv`** (#404). `-hf` resolves through the same Hub cache as `frink
  run -hf`, before the backend is set up. `-ctk` takes one value the
  active backend's KV store actually holds (`f16` or `f32` on CPU and
  Metal): a type the store would fall back from is refused, since the
  row would measure a different one, and `-ctv` must equal `-ctk`
  because K and V share one type. The `llama-bench` not-accepted count
  falls from 31 to 26.
- **`frink bench` takes llama-bench's `--no-warmup`, `--delay`, `--prio`
  and `--progress`** with llama-bench's meanings (#404): no warmup
  repetition (refused with `--receipt`, whose contract requires one), a
  sleep before each test, the process `nice` llama.cpp's
  `set_process_priority` sets (an OS refusal is an error), and
  llama-bench's progress lines on stderr. `bench_model.rs` was split into
  `measure` and `report` first. The not-accepted count for `llama-bench`
  falls from 37 to 33.
- **`frink bench -o csv|json|jsonl|sql` and `-oe`**, with llama-bench's
  field names, types, printers and statistics (`avg_ts` is the mean,
  `stddev_ts` the sample stddev, as llama-bench computes them; #481 is
  about the table), so a script that parses `llama-bench -o json` parses
  frink's. Only the fields frink can state are written; llama.cpp-only
  knobs are absent rather than defaulted. `model_n_params` counts the
  GGUF's tensors exactly. Under a structured `-o`, every other line goes
  to stderr. The `llama-bench` not-accepted count falls to 31.

### Fixed

- **Four sliding-window rows read their keys as the pin does** (#470).
  `maple`, `spark2_5` and `granite_swa` read `attention.sliding_window`
  REQUIRED (`maple.cpp:7`, `spark2-5.cpp:5`, `granite-swa.cpp:18`): a
  file without it is now refused by name, as libllama refuses it, where
  frink loaded it with no window. `spark2_5` seeds its sliding layers'
  RoPE base and scale from the model's (`:10-11`), which a
  converter-produced file (no `rope.freq_base_swa`) reaches whenever its
  base is not 10000; frink rotated those layers at 10000. `gemma2`
  seeds a 4096 window before the optional key (`:5`), as `exaone4`
  does. New fixtures and oracle rows for each, and a libllama golden
  for the Spark-2.5 base.
- **A preempted request is no longer failed partway through its
  stream.** When it was re-admitted and the paged store could not seat
  it (the block budget said yes, the store said no), it was finished
  with `KvPoolExhausted` after its client had already received part of
  the answer. It now waits at the head of the queue, with everything it
  produced intact and without blocking the worker for `queue_wait`; a
  fresh request still gets the retryable error (#408).
- **`llama-embed` refuses by name instead of generating** (#421).
  llama.cpp builds no output head for it (`llama-embed.cpp:3-5`,
  `llama.cpp:238-244`) and attends with the mask its `attention.causal`
  key sets, so libllama has no logits for it; frink generated from it,
  computing something llama.cpp never does. It is a deferred embedding
  row now (`embedding_model::NOT_YET`), its oracle row is `refused`
  rather than `skip`, and the audited count falls from 102 to 101.

## [0.51.0] - 2026-11-06

### Changed

- **IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S on the CPU dot against
  Q8_K activations.** `frink_quant::iq_q8k` is llama.cpp's
  `ggml_vec_dot_iq*_q8_K`: one dot body (scalar twin, SDOT, AVX2) with a
  decoder per kind to `grid * sign` integers and per-16 odd scales,
  checked element for element against the dequantizers. They join
  `q8k_row_dot`, so the CPU matvec and batched matmul take them, and the
  CPU `f32` cells in `docs/KERNELS.md` go from 10 to 5. Before this the
  five ran a scalar f32 dequant-dot. `frink parity` against libllama at
  the pin (BLAS off) on Llama-3.2-1B IQ quants moves both ways and stays
  inside the drift these low-bit files show on the f32 path (#476).
- **GGUF MXFP4 on the CPU dots against Q8 activations.** The block form
  gpt-oss ships in had only a scalar f32 dequant-dot. It now takes
  `frink_quant::legacy_q8`'s body with ggml's doubled `kvalues_mxfp4`
  and `ggml_e8m0_to_fp32_half` (`ggml_vec_dot_mxfp4_q8_0`), SDOT and AVX2
  included, in the CPU matvec and batched matmul. CPU `f32` cells 11 to
  10. `frink parity` (`FRINK_CPU_INT_DOT=1`) on Llama-3.2-1B requantized
  `MXFP4_MOE --pure`: prefill MATCH at KL 8.9e-4 (the f32 path 5.9e-4,
  the two references 4.9e-4 apart), 32-step decode TIE-FLIP.
- **Q4_1, Q5_0, Q5_1 and IQ4_NL on the CPU dot against Q8 activations.**
  `frink_quant::legacy_q8` is llama.cpp's `ggml_vec_dot_q4_1_q8_1`,
  `ggml_vec_dot_q5_0_q8_0`, `ggml_vec_dot_q5_1_q8_1` and
  `ggml_vec_dot_iq4_nl_q8_0`: one dot body (scalar twin, SDOT, AVX2)
  with a decoder per kind, the `_1` kinds' offset applied from the
  activation block's int8 sum. The CPU matvec and batched matmul take
  them through `q8_row_dot` for a 32-multiple width, and the CPU `f32`
  cells in `docs/KERNELS.md` go from 15 to 11. `frink parity`
  (`FRINK_CPU_INT_DOT=1`) on Llama-3.2-1B requantized `--pure` matches on
  all four, first-token KL 3.5e-4 to 5.5e-4 against two libllama builds
  that disagree with each other by 8.6e-4.
- **Q2_K and Q3_K on the CPU dot against Q8_K activations.**
  `frink_quant::q2_q3_k_q8` is llama.cpp's `ggml_vec_dot_q2_K_q8_K` and
  `ggml_vec_dot_q3_K_q8_K`, each with a scalar twin, an SDOT arm and an
  AVX2 arm. The single-vector and batched CPU matmuls take them for a
  256-multiple width through one list (`q8k_row_dot`) shared with
  IQ4_XS and the kernel table, so the CPU `f32` cells in
  `docs/KERNELS.md` go from 17 to 15. Before this both kinds ran the
  fused f32 dequant-dot, once per (row, activation) in a batch. This is
  the arithmetic ggml declares for them (`vec_dot_type = Q8_K`), and
  `frink parity` with `FRINK_CPU_INT_DOT=1` moves toward libllama on
  Llama-3.2-1B requantized `--pure`: Q3_K first-token KL 1.9e-3 to
  5.1e-4, Q2_K 2.1e-2 to 1.7e-2. Speed is not measured (ADR 0006).

- **A sliding-window layer's KV stops growing at its window, by
  default.** The contiguous host store has been able to drop rows behind
  a layer's window since 0.17.0, behind `FRINK_KV_WINDOW=1`. It is now on
  unless `FRINK_KV_WINDOW=0`, which is what llama.cpp's
  `llama_kv_cache_iswa` does with its default `swa_full = false`.
  Gemma-3-4B at 32768 tokens holds 1.68 GiB of host f32 KV instead of
  9.13 GiB, and `--ctx-size auto` and `inspect-plan` price that. Output
  is token-identical either way. Eviction is per layer, so an
  alternating model keeps every position in its full-attention layers.
  It stays off under `FRINK_METAL_ATTN` and on a draft model, and the
  paged store and the KV pool still hold the whole context (#61).
- **The prefix cache stores windowed caches.** It used to refuse them,
  so turning eviction on turned the prefix cache off. A windowed entry
  is now reused for any match it can still truncate to, which covers
  the next turn of a chat. A deeper match is a miss, counted as
  `refused_windowed` in the prefix-cache stats.

### Fixed

- **A rejected speculative draft on an evicting cache could leave a hole
  in the window.** A cache that had just drained to `window` rows let a
  truncate roll it back further than the next query could afford, and
  the next token was answered across the missing rows with nothing to
  say so. A drain now keeps a rollback reserve of a quarter window inside
  its slack, `KvCache::can_truncate_to` refuses a rollback that would
  leave the window short, and both speculative paths bound the draft by
  `KvCache::rollback_limit` before writing it.
- **A release-build server never rolled back a rejected draft.** The
  rollback was the argument of a `debug_assert!`, which a release build
  does not evaluate, so every rejected prompt-lookup draft left its rows
  in the contiguous cache and the rest of the answer was computed over a
  history that never happened. The rollback now runs in every build.
  The same gate also asked a recurrent model's cache whether it could
  roll back to where it already was, which every cache can; it now asks
  how far a rollback may go, which is zero for a recurrent state.
- **The paged prefill with eviction on panicked on its first windowed
  layer.** It gathers the paged history into a scratch contiguous copy,
  runs the forward, and scatters rows back by offset; the forward
  evicted the scratch and the scatter found fewer rows than it wrote.
  The scratch copy, and a slot save's prefill, now keep every row.
- **`-md draft.gguf` replaced the model path with `d`.** clap read the
  token as the short cluster `-m d`. Single-dash names are now read
  whole, from the clap command's own aliases, and an unknown one is an
  error. The same change fixed `frink serve -np 4`, `-cb` and `-b`,
  which only the standalone `frink-server` had rewritten.
- **`frink-server -ngl 10` offloaded every layer.** A partial count is
  now refused against the model's layer count, as `frink run` refused
  it, from one shared `GpuLayers` type; `frink bench` and
  `batched-bench` refuse it too, and so do the MLA, Gemma-4 and GLM-5.2
  engine paths of `frink run`.
- Accepted and not honoured, now errors or honoured: `--sampler-seq`
  read llama.cpp's characters as one sampler name; `--model-draft` was
  ignored on the dedicated engines; `--verbose-prompt` printed nothing
  there; `--system` was dropped under `--no-cnv`; `--alias a,b` served
  the name `a,b`.

### Added

- **The gap to llama.cpp's flags is a pinned number.**
  `crates/frink-cli/tests/llama_cpp_flags.txt` lists every flag of
  `llama-cli`, `llama-server` and `llama-bench` at the pin
  (`scripts/llama_cpp_flags.py`), and a test classifies each against
  frink's clap commands as accepted, deliberately different (one table
  in `docs/CLI.md`) or not accepted, pinning the not-accepted count per
  tool. Before this change: cli 171, server 239, bench 40 of 208, 261
  and 46. Now 163, 235 and 40.
- llama.cpp spellings `-hfr`, `--temperature`, `-sys` /
  `--system-prompt`, `-md` / `--spec-draft-model`, `--draft-n`,
  `--spec-draft-p-min`, `--sampler-seq` / `--sampling-seq` (the
  character form) on `frink run`; `-a`, `-hfr`, `-hff`, `-nocb` on the
  server.
- `frink-server` reads llama-server's environment variables
  (`LLAMA_ARG_MODEL`, `LLAMA_ARG_CTX_SIZE`, `LLAMA_ARG_N_GPU_LAYERS`,
  ...) as the flags they are declared on, from one table.


## [0.50.0] - 2026-10-28

### Added

- **One token budget per serving tick, shared by prefill and decode.**
  A worker tick runs one prefill chunk and then one decode step over
  every in-flight row. The chunk was a constant, so a tick cost
  `chunk + rows` and grew with the batch, and every decoding row
  waited out the whole chunk before its next token. The chunk now
  takes what is left of `FRINK_CB_MAX_BATCH_TOKENS` (default 256) after
  the decode width. It can only make a chunk smaller than
  `FRINK_CB_PREFILL_CHUNK`, and a floor of 16 prompt tokens per tick
  keeps a saturated batch from deadlocking. The latency benefit is not
  measured yet; the tests establish the bounds, not the speedup.

- **`frink` starts and talks like `llama`.** `frink cli` is an alias of
  `run`, and `-st` / `--single-turn` runs one templated turn, which is
  NOT the same as `--no-cnv` (that skips the chat template, and the
  two produce different text; a test pins it). `serve` prints
  llama.cpp's startup line shape (`0.00.910.553 I srv  frink_server:
  listening on ...`, elapsed as minutes.seconds.millis.micros) on
  stderr; the `frink.server.ready` JSON line on stdout is unchanged.
  The prompt echo is green and the timing line magenta, as upstream,
  under a pure-ASCII wordmark. Colour is off whenever stderr is not a
  terminal, `NO_COLOR` turns it off and `FRINK_COLOR=1` forces it on.

- **Decode is checked against llama.cpp at every step.** Every golden
  had been the last-position logits of a six-token prompt, and `frink
  parity` reads one token, so a decode-side defect past position 5 was
  invisible. `tests/decode_step_graphs.rs` runs a greedy 32-step
  generation on six fixtures against libllama's distribution at each
  step, on four decode bodies (row, row-only, paged, multi-sequence).

- **Architecture coverage is pinned to llama.cpp's own name table.**
  Every name upstream defines has a catalog row and resolves: run it,
  refuse it by name, or defer it with a reason. A name upstream adds
  and frink has never heard of now fails a test instead of loading as
  "unknown architecture". The published manifest is compared to the
  generator row by row, which found two wrong rows (`llama-embed`
  listed as not served, `minimax-01` listed as plain GQA).

### Changed

- **The llama.cpp reference moved to `604cc430` (2026-10-28)**, 913
  commits on from `5b59b83`: 169 graphs where there were 155, and 13
  new architecture names, each with a catalog row and the upstream line
  that decides it. Seven are generic-path candidates and triaged,
  `deepseek41` and `glm5-next` need dedicated engines, four are
  deferred. Every census the capability tables derive from was re-run;
  `docs/plans/parity-audit-2026-10-28.md` has each count with its
  command.

- **The host KV cache keeps f16, as llama.cpp's does.** It was
  `Vec<f32>` on every backend, so a CPU run held twice the reference's
  bytes per token and reached half its context on the same memory
  (`docs/plans/parity-audit-2026-09-19.md` §2.4). `--ctk f16` (the
  default) and `--ctk f32` now select the host store on CPU, and on the
  host side of Metal. The quantized wires stay Metal's device store and
  fall back to f16 on the host, which the banner says. CUDA keeps f32,
  because its decode kernel reads f32 rows. Arithmetic stays f32: a row
  is rounded once when written and widened when read
  (`frink_core::kv_store`).

  One function, `frink_models::host_kv_dtype`, decides the width, and
  `ModelConfig::kv_dtype` carries it, so the caches, the `-c auto`
  budget, the server's context ceilings, the slot file and the KV block
  file cannot disagree about it. The server had priced the host store
  at a literal `KvElem::F32` in eight places, and `kv_signature` kept a
  second, f32-only `KvDtype` beside the cache. Both are gone.

  Measured: on Llama-3.2-3B Q4_K_M, `-c auto` prices 114688 bytes per
  token where it priced 229376, and derives 131072 tokens where it
  derived 87040. `frink parity` now runs frink at f16, like the libllama
  default it compares against; on Llama-3.2-1B Q4_K_M it reads KL
  1.768e-4 at f16 and 1.770e-4 at f32. CPU decode after a 3000-token
  prompt runs at 31.2 to 34.5 tok/s against 26.7 to 29.7 at f32
  (interleaved, three runs each, on a laptop and so relative only).
  Prefill is about 1% slower, from one widening copy per layer.

  The library default (`ModelConfig::from_gguf`) stays f32, because
  every libllama golden in `tests/` was made with
  `type_k = GGML_TYPE_F32`. `tests/f16_host_kv.rs` holds the f16 store
  to one answer across prefill, decode, multi-seq and paged, on a dense,
  a windowed, a short-convolution and a Mamba fixture.

### Fixed

- **A streamed MoE layer now runs the same kernels as a resident one.**
  The expert backing picked the ARITHMETIC as well as where the bytes
  came from. `combine_ffn_outputs_for_position` sent a resident layer
  to the parallel top-k body (gate/up through `dot_pair_cpu_q8`, a
  2-row SDOT) and a streamed one to the serial body (`apply_cpu_q8`, the
  repacked x4 GEMV). `moe_ffn_batch` was resident-only, so a streamed
  prefill of 32 or more tokens ran per-position matvecs. With
  `FRINK_CPU_INT_DOT` on, which is the binaries' default, the two
  backings disagreed in the last bits of the logits. `MoeWeights::
  with_experts` now lends all of top-k from either backing, and both
  bodies take that slice, so the backing decides where the bytes come
  from and nothing else.

  The fixture test could not see this. The library leaves int-dot OFF
  so goldens stay reference-exact, so `store_backed_experts_produce_
  bit_identical_logits_to_resident` had been comparing the f32
  dequant-dot path, which has no repack and no top-k kernel split. The
  same blind spot hid the original OLMoE garbage (" amongst amongst,
  and of" for " Paris."), whose cause was the repack cache keying a
  recycled expert-store buffer by address. That was fixed on
  2026-08-28 and nothing had pinned it. `tests/streaming_int_dot.rs`
  runs the one shared body (`common::assert_store_backed_matches_
  resident`) with int-dot on, over a short prompt, a 40-token prompt
  and decode, at a budget that caches everything and at a 1-byte one.
  Three sabotages each turn it red while the int-dot-off arm stays
  green: the old resident-only top-k routing, the old resident-only
  batch gate, and an address-keyed repack of `Shared` bytes (the
  original bug). On OLMoE-1B-7B Q4_0 (CPU), resident and streamed at
  128 MiB both answer " Paris.\n\nParis is the capital of France."

- **Three served architectures follow upstream's new behaviour.**
  `mellum` now reads `expert_weights_norm` upstream (seeded true), so a
  file declaring `false` is no longer renormalised here alone.
  `nemotron` gained the `domyn-small` pre-tokenizer: frink sent an
  unknown pre-tokenizer to the GPT-2 regex where llama.cpp throws, and
  now refuses the six it has no arm for by name (`glm5` joins `glm4`'s,
  whose pattern is byte-identical). `lfm2`'s new non-causal decision
  head (`decision.block_count`) is refused by name. Measuring
  `laguna`'s YaRN reads found frink reading the two YaRN betas for
  every architecture while four graphs read them upstream; it reads
  them for those four now.

- **The reported prompt rate included backend warmup.** The prompt
  timer started before the first forward pass, so Metal pipeline
  construction and first dispatch were divided by the prompt length:
  a 5-token prompt read 6 to 12 tok/s against llama.cpp's ~198. frink
  warms up at load now, as llama.cpp does, on scratch caches so the
  warmup leaves no token in the real sequence. The same prompt reads
  ~143 tok/s.

## [0.49.0] - 2026-09-23

### Added

- **`llama-embed` runs.** It was deferred as an "embedding variant",
  which was read off the NAME rather than the graph -- the mistake
  `pangu-embedded` already cost this project once.

  llama.cpp's `llama_model_llama_embed` INHERITS `llama_model_llama`
  (`models.h:175-182`): the same hparam loader, the same tensor
  loader, and a graph that is `llama`'s with the `embed` template
  argument set, which skips the output head and changes nothing in the
  decoder body. So it belongs on the decoder path, not the encoder
  loader, and `/v1/embeddings` pools its hidden states as it already
  does for any GGUF decoder.

  `capability::canonical_architecture` is the alias, resolved ONCE
  where the loader reads `general.architecture`. The first attempt
  added a catalog row and nothing else, and the unread-tensor gate
  caught it immediately: a dozen tables in this crate are keyed by the
  architecture string, and adding a row to each is a dozen places that
  have to agree about one fact. The gate catches the first one you
  forget and nothing catches the rest.

  Evidence is `llama_biases_tiny.gguf`'s weights written under the
  other architecture string, held to `llama`'s own libllama golden and
  asserted bit-identical to the `llama` spelling -- not to frink's own
  output, which would be a tautology.


- **Cache-aware admission.** The radix prefix cache already knew how
  much of an incoming prompt was computed; nothing read it at
  admission, so a job whose whole system prompt sat in the page store
  waited behind one that had to prefill every token of its own.

  Admission was strict FIFO for a stated reason -- a queue that
  reorders by SIZE starves large requests -- with the bar for changing
  it set at "a measured reason". This does not reorder by size, and
  the measurement is in PREFILL TOKENS rather than seconds.

  Two hard bounds make starvation impossible rather than unlikely:
  only the first eight waiting jobs are considered, and no job may be
  passed over more than four times, after which nothing overtakes it
  and the scan stops at it. `a_job_cannot_be_passed_over_forever`
  drives the queue rather than reading the constant.

  **Where the saving is, and is not.** With cache depths held fixed, a
  reordering saves nothing -- same jobs, same hits, different order --
  and a test says so, because the first draft asserted a saving the
  arithmetic did not support. The saving is under page pressure, the
  state a busy server is in: cached pages are evictable, so a job
  whose prefix is cached now loses it waiting behind enough uncached
  work to turn the pool over. Admitting it first converts a hit that
  would have been lost into one that is taken: 3000 prefill tokens
  against 1200 on the modelled three-job case.

  The peek is read-only, so ranking a job that is not admitted neither
  splits a radix node nor stamps the LRU clock -- asking through the
  ordinary lookup would make the cache's recency reflect what was
  considered rather than what was served.

- **`frink serve-bench --shared-prefix` measures what the prefix cache
  saves.** An identical system message ahead of every request -- one
  agent prompt, many questions -- with `--cache-salt` to put the run
  in its own namespace. The figure is the server's own
  `usage.cached_tokens`, read as a PAIR with `prompt_tokens` from one
  terminal frame, so a fraction cannot be built from two different
  requests, and a server with no prefix cache says so rather than
  reporting zero.

  Reuse is a share of the run's TOTAL prompt tokens rather than the
  mean of per-request shares: one long cold prompt beside nine short
  warm ones is mostly cold work, and averaging fractions would call it
  90% reused.

### Fixed

- **Continuous batching reported `cached_tokens: 0` for every
  request.** The prefix cache was working -- the same 757-token prompt
  cost 894 ms cold and 409 ms warm, measured -- and only the number was
  wrong: the field is set on the private decode path in
  `request_tail`, and a batched row never reaches it. On Metal, where
  batching is the default, it was always zero.

  The durable half is that `cached_tokens` is now an ARGUMENT to
  `RowClock::usage` rather than a field somebody sets. That type
  already owned the only path from a finished row to a `Usage`, for
  exactly this reason -- it was introduced when the throughput rates
  went missing the same way -- so a caller that forgets it no longer
  compiles. The count is read off the lease where the lease is taken,
  not when the row finishes: by then the row has published its own
  prefix, and the lease would report that back as its own reuse.

- **`serve-bench` was flattering itself with reuse it was written to
  avoid.** Its filler prompt was deliberately varied WITHIN a prompt
  and identical ACROSS requests, so the second half of a run found the
  first half's pages: eight requests at concurrency four reused 43.5%
  of their prompt tokens with nothing shared asked for. Every
  throughput the command has printed was that much too high, and
  nothing could see it until the command started asking the server
  what it had reused. The filler now takes the work item's index and
  diverges at the FRONT, because a distinguishing suffix would leave
  the whole head shareable and change nothing.

- **Every row in the benchmark ledger now says which build measured
  it.** `docs/FEATURES.md` said CUDA prefill was "about 4x" off while
  `benchmarks/RESULTS.md` published 22x to 43x for the same backend.
  Both were true when taken -- the receipts predate the resident
  prefill and the tensor-core GEMM -- but the rendered table carried
  no version, so neither document could tell a reader they describe
  different builds. `frink bench --render` carries `frink_version` off
  each receipt into a "Measured at" column and marks a row whose build
  is not the current one, derived from the same receipts as the gap
  cells. Every published row is currently stale: CPU and CUDA at
  0.17.1 and 0.21.0, Metal at 0.20.0.


## [0.48.0] - 2026-09-23

### Added

- **`POST /v1/score` and `POST /score`**: sentence-pair scoring, one
  number per pair.

  It admits BOTH kinds of encoder and says which one answered. A
  cross-encoder reports its classification head; a bi-encoder reports
  the cosine of two embeddings. `/v1/rerank` refuses to substitute a
  cosine and is right to -- a rerank promises the model's own ranking
  -- but a SCORE is exactly what a bi-encoder computes, so serving it
  is the honest answer rather than a stand-in for one. The two are not
  on the same scale, so `frink_score_kind` travels with the numbers
  for the same reason `/v1/rerank` carries `frink_score_head`.

  Two lists of different lengths are a **400** naming both counts,
  rather than a zip that silently drops the tail -- the one mistake in
  this route shape that returns a plausible shorter answer.

  Embeddings are memoised per TEXT rather than per pair, because the
  common shape is one query against many candidates and embedding it
  once per pair would run the encoder `n` times for one vector.

### Changed

- **The docs were audited against the shipped surface, and the counts
  are pinned.** Three numbers were wrong, all flattering: MODELS.md
  printed the unaudited triage distribution as `new code 1 / unknown
  1` where the catalog holds three and one; its cause-6 paragraph gave
  three different architecture counts in one breath; and ROADMAP still
  ranked the work as "close the 41 unaudited architectures" and called
  six closed issues open. `documented_counts.rs` derives the
  distribution from the catalog and fails with the file and line.

- **MODELS.md 1352 lines to 359, FEATURES.md's model list 675 to 37,
  ROADMAP 405 to 284.** What came out of each was a changelog that had
  grown inside a reference. What stays is what a reader came for:
  which models run on which backend, what stops the rest, and what the
  decoder can express.

- `docs/CLI.md` documented `--sampler-seq` in two places and the CLI
  rejected it. It is an alias now, and `documented_flags.rs` checks
  both directions: a documented flag that does not exist is worse than
  an undocumented one that does.

- `cache_salt` and sleep/wake reached AGENTS_COOKBOOK and CONFIG,
  beside the features they qualify rather than in a field table.


## [0.47.0] - 2026-09-23

### Added

- **`logit_bias`.** The last sampler knob this server refused, and the
  refusal named three blockers that are all closed now:

  - the whole-response cache keys on the sampler settings, and a bias
    outside that key would let two requests differing only in their
    bias share one answer. `GenerationKey` carries it;
  - the continuous-batching worker sampled through its own call site,
    so a bias wired into the private decode loop alone would be
    honoured or ignored depending on `FRINK_CONTINUOUS_BATCHING`. Both
    loops go through one `sample_next` now;
  - on Metal at `temperature <= 0` the decoder folds `lm_head` and
    argmax onto the device and returns a one-element vector with no
    vocabulary left to bias. `needs_vocab_logits` answers true for a
    biased request, which refuses the fold.

  Outside `-100` to `100` is a **400** rather than a clamp, because
  clamping answers a question the caller did not ask. `{}` and `null`
  are accepted: several clients send them as a default and there is no
  token they would move.

  A bias cannot lift a token a grammar, JSON mode, `allowed_token_ids`
  or `bad_words` forbade -- a bias is finite and a mask is `-inf`, so
  the intersection holds **whichever runs first**. The first draft of
  the module claimed the ORDER was what made that true; a sabotage
  that reversed the order left every test green, and the claim was
  wrong. It is recorded where it was made.


## [0.46.0] - 2026-09-23

### Added

- **`skip_special_tokens: false` and `return_tokens_as_token_ids`.**
  Both are rendering, so they landed together.

  `skip_special_tokens: false` keeps the model's end-of-generation
  token in the returned text and counts it in `usage`. It still ENDS
  the answer: the field is about what comes back, not about when to
  stop. A caller-supplied `stop_token_ids` entry is deliberately NOT
  affected -- they asked to stop ON it, which means before it, exactly
  as a stop STRING is excluded from the text it ends.

  `return_tokens_as_token_ids` spells a REPORTED token by its id
  everywhere one is reported on its own: the `tokens` array, the
  `top_logprobs` keys, and the chat wire's `content[].token`. It does
  not change the completion's `text`. It exists because a piece is not
  a unique name -- two ids can detokenize to the same string, and a
  `top_logprobs` map keyed by text silently loses one of them.

  **Only `use_beam_search` and `prompt_embeds` are still refused on
  the generation wires**, and both on their merits rather than for
  want of work: beam search is not what this server does, and
  `prompt_embeds` is a different input path rather than a knob on this
  one.

  The end-marker test MEASURES which id the fixture emits second
  rather than hard-coding one, because a constant tuned on one route
  silently stops firing on another and a test whose EOS never fires
  passes for the wrong reason. It reads the id through
  `return_tokens_as_token_ids`, which is the other field here.


## [0.45.0] - 2026-09-23

### Added

- **`echo` and `truncate_prompt_tokens`.** Both are prompt-boundary
  work, so they landed together.

  `truncate_prompt_tokens` keeps the prompt's LAST `k` tokens, applied
  after the BOS is prepended and before anything is prefilled, so the
  truncated sequence is the only one that ever exists: the KV,
  `usage.prompt_tokens`, the prefix cache and `echo` all see the
  prompt that was ANSWERED. It was the most dangerous refusal in the
  table because IGNORING it answers a different prompt with no error,
  and serving it has the mirror risk -- echoing the caller's full
  string after truncating would report a prompt the model never saw.
  Both are pinned by one test.

  `echo` returns the prompt and the completion as one `text`, and with
  `logprobs` the parallel arrays cover BOTH. The half that is easy to
  get wrong is `text_offset`: a client slices `text` with it, so an
  offset computed over the completion alone points into the middle of
  the echoed prompt. The test slices the returned text at every offset
  and compares it against the token it names.

  Below 1, `truncate_prompt_tokens` is a **400** rather than a 501:
  the field is implemented, and keeping none of the prompt is not a
  request any server can serve.

### Fixed

- **`/v1/completions` carried TWO `echo` fields** -- one on the route's
  own request struct with a hand-written refusal, one on the shared
  table every route reads from -- so the shared table could never
  serve it however it answered. Two structures that had to agree about
  one field with nothing enforcing it, which is this repo's dominant
  bug shape. The route's copy is gone.


## [0.44.0] - 2026-09-22

### Added

- **`allowed_token_ids` and `bad_words`.** Two fields, one mask,
  applied in the closure the grammar, JSON mode and the reasoning
  budget already share. No mask there ever clears another's `-inf`, so
  the result is the intersection whichever runs first.

  Both steer the draw rather than ending it, which is what separates
  them from `stop`: a stop string ENDS a generation once it has been
  produced, and these make sure it never is. A test pins exactly that
  difference -- the forbidden token does not appear AND the generation
  still runs to its budget.

  **`bad_words` is tokenized, not a string filter.** What is forbidden
  is a word's LAST token, and only when the tokens before it are
  exactly what has just been generated, which is upstream's rule.
  Masking every token of the word would forbid every word that merely
  starts the same way. The rule is about tokens, so it is exact only
  for the tokenization the model would have produced, and the module
  says so rather than implying a guarantee the mechanism cannot give.

  An empty `allowed_token_ids` is a **400**, not a 501: it asks for a
  draw from nothing, and honouring it would return a token that is an
  artefact of argmax over negative infinity.

  The strings are resolved where `stop_token_ids` already is, and a
  mask that reaches the sampler unresolved STOPS the generation rather
  than answering unfiltered -- the same refusal shape an unresolved
  reasoning budget has.


## [0.43.0] - 2026-09-22

### Added

- **`prompt_logprobs` on the paged KV store.** The last field-level
  refusal on the completion wires.

  The refusal was right about the cause: a paged prefill SKIPS
  whatever the radix tree already holds, so it has no rows for those
  positions. The answer is not to report holes. A request that scores
  its prompt now declines the tree at admission and runs every
  position of its own prompt, which is what it is paying for anyway.

  `PrefixIntent` carries the two facts that must travel together --
  WHOSE pages may be matched, and whether any may be -- and its
  `Default` is written out rather than derived, because
  `bool::default()` is false and a default that declined the tree
  would quietly turn prefix sharing off for every caller that took it.

  The scoring prefill is the same function as the ordinary one with
  one parameter: the gather into contiguous scratch, the up-front
  reservation and the scatter back into the pages are identical, and
  only the lm_head projection differs. A request that did not ask
  still pays for ONE projection rather than one per position.


## [0.42.0] - 2026-09-22

### Added

- **`cache_salt` on the paged KV store.** The last place the field was
  refused. A namespace is a whole radix tree there, not a synthetic
  prefix inside one: the tree matches whole PAGES, so prepending
  anything shifts every page boundary and the indices it stores stop
  lining up with the positions a request adopts.

  The pages stay **one pool**. A namespace does not get its own
  memory, and eviction reaches every one of them, or an idle tenant
  would hold pages a busy one needs. It takes from each namespace in
  turn rather than by a global LRU, for two reasons: each tree's clock
  ticks only on walks of that tree, so comparing two of them orders by
  how busy a tenant is rather than by age; and a global LRU lets one
  busy caller evict every quiet caller's prefix, which is the
  noisy-neighbour problem the field exists to bound.

  A `Handle` names the namespace with the node, because a node id from
  one tree used against another names a different node and the error
  is silent: the lock would land on a stranger's prefix.


## [0.41.0] - 2026-09-22

### Added

- **`n` > 1 with `stream`, interleaved.** The choices are decoded a
  token at a time and each chunk carries its own `choices[].index`,
  rather than choice 0's whole answer arriving before choice 1 says
  anything. That ORDER was the whole of the refusal.

  ```
  data: {"choices":[{"index":0,"delta":{"role":"assistant",...}}]}
  data: {"choices":[{"index":1,"delta":{"role":"assistant",...}}]}
  data: {"choices":[{"index":2,"delta":{"role":"assistant",...}}]}
  data: {"choices":[{"index":0,"delta":{"content":"..."}}]}
  ```

  A `role` on the first chunk of each choice, one terminal chunk per
  choice, one `usage` block on the last. Each choice keeps its own
  reasoning split and tool-call parser, because two choices can be
  mid-marker in different places.

### Changed

- **The decode loop is a value, not a `for` loop.** One completion's
  state -- the two stop layers, the UTF-8 stream, the sampler, the
  ids -- was eight locals inside `sample_until_stop`, which made "run
  this completion to its end" the only thing the sampler could do. It
  is `ChoiceStream` now, and the SCHEDULE is the caller's: the
  sequential order steps one to its end, the round-robin order steps
  several a token at a time. One implementation of the per-token
  rules, so a stop rule cannot fire on one order and not the other.

- The interleaved schedule turns the prompt-lookup drafter off for
  that request. A speculative round commits a block, and bursts of
  five tokens per choice are what interleaving exists to avoid; a
  buffered `n` keeps the sequential order and keeps speculation with
  it, because the order it collects in cannot be observed.


## [0.40.0] - 2026-09-22

### Added

- **`n` and `best_of` on the paged KV store, by copy-on-write.** The
  fork SHARES every page whose positions are all written and COPIES
  only the part-written tail, which is the single page two forks would
  both append to. A 6000-token prompt forked four ways prefills once
  and copies four pages, not four prompts.

  Sharing the tail as well would put one choice's token in another's
  context: a wrong answer served with a 200, which no text comparison
  here could see. That is measured rather than asserted -- with the
  copy removed, four choices still agreed on every token, so the test
  that pins it compares the original's and the fork's LOGITS and
  demands they are bit-identical.

  The fork takes its generation pages up front, as admission does for
  the first choice, because the decode loop has nowhere to report a
  store that ran dry at token 300 of 400. Two refusals, named apart
  because they send an operator to different places: a checkpoint that
  slides a window over its KV cannot fork (a slid page is recycled
  privately, and two sequences recycling out of one set would read
  each other's later positions), and a store with no free pages is
  retryable.


## [0.39.0] - 2026-09-22

### Added

- **Sleep mode: `POST /sleep`, `POST /wake_up`, `GET /is_sleeping`.**
  An unload that REMEMBERS. `/admin/models/unload` leaves the server
  with nothing to serve and no record of what it served, so only a
  client that already knows the id can bring it back. A sleeping
  server can wake itself, which is what makes the pair usable from a
  scheduler that does not know the deployment.

  What it frees is the allocations around the weights: the KV pool,
  the paged store, the repack and expert caches, and any device
  buffers.

  ```
  POST /sleep        {"ok": true, "is_sleeping": true}
  GET  /v1/models    503 server_sleeping
  POST /wake_up      {"ok": true, "is_sleeping": false}
  ```

  **One level, and it says so.** frink mmaps its weights, so
  discarding them is what dropping the handle already does and the
  page cache decides how much of a reload touches disk. A `level`
  parameter would be a knob with one position.

  Three refusals rather than three silences: a model with no
  checkpoint path on record is `409 not_reloadable`, because sleeping
  it would be a one-way door dressed as a round trip; a second
  `/sleep` is idempotent and does not lose the first one's record; and
  a route needing a model while asleep answers `503 server_sleeping`
  rather than `model_not_loaded`, so a caller can tell "put away, ask
  again" from "nothing here".

## [0.38.0] - 2026-09-22

### Added

- **`cache_salt`: per-caller isolation for the shared caches.** Named
  the caller's namespace; both shared caches key on it.

  ```
  tenant-a (warm)          cache: miss
  tenant-a (again)         cache: hit
  tenant-b (same prompt)   cache: miss
  no salt  (same prompt)   cache: miss
  ```

  This was refused by name until now, and the refusal said why: a
  prefix cache is shared state keyed by token ids, so without a salt
  one caller's prompt can be answered from another caller's cached
  prefix -- and the shared leading tokens are usually the system
  prompt, the part a caller most expects to be theirs. That is an
  isolation property, not a performance knob.

  Both caches, not one: the contiguous prefix cache scopes its lookup
  (`find_longest_prefix_salted`) and the response cache keys on it.
  Doing only one would leave the isolation half-built, which is worse
  than not offering it. A partial overlap across salts is **no** match
  rather than a shorter one, because a partial overlap is exactly what
  would leak.

  The caller's string is **hashed** and only the hash is kept, so a
  heap dump of the cache does not carry whatever they namespaced by --
  which may be a tenant id or an account. An absent, empty or
  whitespace salt is the shared namespace, not a private one keyed on
  emptiness, which would silently stop such a caller sharing with
  themselves.

  **501 on a paged request.** The radix tree walks one tree keyed by
  token ids and its nodes hold block indices the whole deployment
  shares; there is no namespace to scope a lookup to. Serving it would
  be the worst of three options: a caller who asked for isolation, was
  told they got it, and shared anyway.

## [0.37.0] - 2026-09-22

### Added

- **`prompt_logprobs` on `/v1/completions`.** Scores the PROMPT rather
  than the completion: one entry per prompt token, the first `null`
  because nothing predicted it, each later one giving the
  log-probability the model assigned the token that actually followed,
  with its 1-based rank.

  ```
  0: null (nothing predicted it)
  2: ' ' logp=-4.96 rank=1, ' following' logp=-5.43 rank=2,
     ' capital' logp=-8.29 rank=501
  6: ' Paris' logp=-0.35 rank=1, ' located' logp=-2.85 rank=2
  ```

  `' capital'` at **rank 501** is the field working: a token the
  caller supplied that no sampler would ever have picked, still
  scored. That is the case it exists for.

  Scored from the **plain softmax** of the model's own logits, not the
  sampler's filtered chain. A prompt token was supplied, not drawn, so
  reporting a penalised and top-p-truncated distribution for it would
  answer "how likely was this token" with "how likely would the
  sampler have been to pick it", which is a different question.

  A separate prefill entry point, because the costs differ: scoring
  projects the lm_head at every prompt position rather than once, so a
  request that did not ask keeps the cheap path exactly as it was.

  **501 on the paged store**, whose prefill skips the positions the
  prefix tree already holds and so has no rows to score them with --
  refused by name rather than reported with holes.

## [0.36.0] - 2026-09-22

### Added

- **`best_of` on both OpenAI routes.** Generates `best_of` completions
  from one shared prefill and returns the `n` best by **summed
  log-probability**.

  ```
  best_of: 5  ->  choices: 1
                  prompt_tokens 4, completion_tokens 20
  ```

  That pair is the whole contract: five were generated and billed,
  one came back, and the prompt was still prefilled once.

  The row waited on a scoring rule, and the rule is upstream's:
  the sum of `ln p` over the generated tokens, under the distribution
  each was actually drawn from. It became available when the sampler
  learned to publish that distribution (0.34.0); before it there was
  nothing to rank by except length.

  **The sum is length-sensitive and favours short answers**, and the
  module says so rather than implying otherwise. A per-token mean
  ranks differently -- one token at `p = 0.5` sums to `-0.69` while ten
  at `p = 0.9` sum to `-1.05`, so the sum picks the single token and a
  mean picks the ten -- and is deliberately not used, because giving a
  different answer from every other engine for the same request is
  worse than a rule with a known bias. Ties keep generation order, so
  a seeded `best_of` returns the same completion every run.

  `best_of` below `n` is a **400** naming both numbers: the field is
  implemented, and asking for the best 3 of 2 is not a request any
  server can serve.

## [0.35.0] - 2026-09-22

### Added

- **`logprobs` on `/v1/chat/completions`** too, in OpenAI's chat shape.
  On a real model:

  ```
  'Blue'  logp=-0.0545  p=0.947  bytes=[66,108,117,101]
          top: 'Blue':-0.05, 'Red':-3.26, 'Purple':-4.80
  ```

  `choices[].logprobs.content[]` of `{token, logprob, bytes,
  top_logprobs[]}` -- a different object from the completions wire's
  four parallel arrays, and rendered by its own function rather than
  translated from the other, because a translation layer would have to
  agree with two upstream shapes at once.

  **Such a request is uncacheable and always misses.**
  `CachedCompletion` stores text and finish reasons, never
  distributions, so replaying an entry for a logprobs request would
  return a completion with no logprobs and a 200. Sabotage confirms
  it: letting the cache serve one produces exactly
  `"logprobs":{"content":[]}` beside `"frink_cache":"hit"`.

  `top_logprobs` without `logprobs: true` is a **400**, not an implied
  `true`: guessing which of two fields the caller meant is how a
  server answers a question nobody asked. Above the cap of 20 is a
  400 on the value rather than a 501 on the field.

## [0.34.0] - 2026-09-22

### Added

- **`logprobs` on `/v1/completions`.** Per-token log-probabilities with
  up to five alternatives per position, over the distribution the
  sampler **actually drew from** -- penalties applied over the
  `penalty_last_n` window, llama.cpp's chain run in
  `sampler_order`, a grammar's mask included.

  ```
  ' Paris'    logp=-0.3489  p=0.705   top: ' Paris':-0.35, ' located':-2.85, ' a':-3.44
  '.'         logp=-0.8410  p=0.431   top: '.':-0.84, ',':-1.06, '.\n':-2.08
  ```

  The reason every logprobs field was refused until now was written in
  the refusal: *"the sampler does not publish the candidate
  distribution"*. `Sampler::sample_reporting` does, and it returns the
  very vector the draw came off rather than a second opinion computed
  beside it -- one pipeline, parameterised, so the report and the draw
  cannot disagree.

  A candidate the chain REMOVED is **omitted**, not reported as `null`
  or as a large negative stand-in: `ln(0)` is not a number JSON can
  carry, and it was not a candidate. The sampled token can never be one
  of these, so `token_logprobs` always holds a real number.

  `text_offset` is computed from the same pieces `tokens` reports
  rather than by re-tokenizing the finished string, because a
  detokenize-then-retokenize round trip is not the identity for every
  vocabulary. The synthetic-weights demo clears the distributions along
  with the text it replaces, at the one site that replaces it.

  `logprobs: N` above 5 is a **400** naming the field, as upstream caps
  it. Still **refused on `/v1/chat/completions`**, which caches one
  answer per key: replaying stored text for a request that asked for
  the distributions would return a completion with no logprobs and a
  200.

## [0.33.0] - 2026-09-22

### Added

- **`n` > 1 on `/v1/chat/completions`** as well, from one prefill.
  Verified on a real model: `n: 3` returns three choices and bills
  `prompt_tokens: 39`, the same as `n: 1`.

  Each choice is parsed for tool calls and reasoning **in its own
  right**: a tool call in choice 2 is a tool call, and reading only
  choice 0 would have returned the others as raw marker text.

  `CachedCompletion` holds every choice rather than one, which is what
  the `n` already in the cache key was promising -- keying `n` and then
  storing the first of three would have been a key stricter than the
  cache actually is. `cacheable()` now requires EVERY choice to be
  complete, not just the first, so a run with one cancelled choice is
  not stored under a key that promises three whole ones.

  **`n` > 1 with `stream` is refused by name.** Round-robin
  interleaving of `choices[].index` needs a sampler that can be stepped
  one token at a time per choice; emitting choice 0 to its end and then
  choice 1 would be sequential delivery wearing an `index` field, and a
  client reading those indices would be misled.

## [0.32.0] - 2026-09-22

### Added

- **`n` > 1 on `/v1/completions`**: several completions of one prompt,
  with the prompt **prefilled once**. Verified on a real model --
  `n: 3` returns three distinct completions and bills
  `prompt_tokens: 6`, not 18.

  That billing is the acceptance test, not the wall clock. A caller who
  wanted `k` independent generations could already send `k` requests;
  the only thing the field buys is the shared prefill, so a version
  that re-prefilled per choice would be the feature in name only with
  nothing in the response saying so. The forks are taken from the
  post-prefill KV state, before choice 0 decodes into it.

  Choice `i` samples from `seed + i`, derived rather than drawn, so a
  seeded request stays reproducible and choice 0 is byte-identical to
  the single answer at the same seed. `completion_tokens` sums over
  choices; the prefix cache still stores choice 0's continuation,
  which is the one a later `n = 1` reproduces.

  **Refused by name where it has no home**, rather than collapsed to
  one: llama.cpp's native `/completion` returns a single `content`,
  and neither the Anthropic nor the Responses wire has a `choices`
  array. `/v1/chat/completions` is the remaining row -- its
  non-streaming path goes through a response cache that stores one
  answer per key, and its streaming path needs interleaved
  `choices[].index`. Also refused by name: the paged KV store, whose
  block lists have no copy-on-write, and the Kimi/MLA engines, whose
  recurrent state has no cache to clone.

## [0.31.0] - 2026-09-22

### Fixed

- **A hybrid model's recurrent layers were charged for a KV cache they
  do not keep**, so every hybrid was priced at up to four times its real
  per-token cost and refused prompts the box could serve.

  Found on a real deployment: Ternary-Bonsai-2-27B is a `qwen35` graph
  with `full_attention_interval 4` over 64 blocks, so **16 layers cache
  and 48 run a gated delta net** whose state is fixed-size rather than
  one K and one V per position. The budget multiplied by `n_layers` and
  priced it at **524288 bytes/token instead of 131072**. A CPU-only host
  refused a 6415-token prompt at a derived ceiling of **4096** that
  should have been four times that. On an M2 Pro the same checkpoint's
  `ctx auto` goes from **30464 to 122368** tokens with no other change.

  The repo's dominant defect shape once more: two structures that must
  agree about how wide a layer's cache is.
  `ModelConfig::new_kv_caches` asks `AttnShape::cache_geometry` per
  layer and builds an EMPTY cache for a recurrent one; `kv_budget`
  multiplied by a scalar. Nothing compared them, and every
  pure-attention model made the two agree, which is why it went
  unnoticed.

  `KvShape` now carries `kv_layers` beside `n_layers` and prices the
  former, read through the same per-layer question the cache
  constructors ask. The plan line says so rather than printing a
  true-sounding total: `16 of 64 layers x [...]`. Reaches every hybrid
  frink serves -- the Qwen3.5 family, `minimax-01`, Granite 4.0, LFM2,
  Jamba, Mamba, PLaMo-2, Nemotron-H, Falcon-H1 -- and is largest for the
  pure recurrent rows, which were charged a full attention cache for
  layers that keep no rows at all.

## [0.30.0] - 2026-09-22

### Fixed

- **Eleven request fields that change the answer were accepted and
  ignored.** `n`, `best_of`, `prompt_logprobs`, `echo`,
  `use_beam_search`, `truncate_prompt_tokens`, `prompt_embeds`,
  `allowed_token_ids`, `bad_words`, `skip_special_tokens: false` and
  `return_tokens_as_token_ids` each returned **200** with an answer
  computed under different rules than the caller asked for. They now
  return **501 naming the field**, on all three generation routes.

  Two of them were worse than absent. `n: 3` was a **501 on
  `/v1/chat/completions` and a 200 on `/v1/completions`**, because the
  chat route hand-wrote its own check and the other two never learned
  it -- the same split `logit_bias` had, and the same one
  `sampling_knobs::ExtraSamplerFields` was built to close for the knobs
  that ARE implemented. `truncate_prompt_tokens` was the most
  dangerous: ignoring it answers a **different prompt** than the caller
  believes they sent, silently.

  The decision is one flattened struct shared by
  `/v1/chat/completions`, `/v1/completions` and llama.cpp's native
  `/completion`, destructured exhaustively with no `..`, so a field
  added to the wire and not answered **fails the build** rather than
  returning a 200. A test drives every field against every route;
  removing the refusal from one route turns it red, confirmed.

  A default a caller may legitimately spell out (`n: 1`, `echo: false`,
  `skip_special_tokens: true`) is **served**, not refused: it describes
  what this server already does.

  `cache_salt` is deliberately NOT in the table and is recorded as a
  row of its own: it selects which cached prefixes a request may reuse,
  so a server that ignores it can serve one caller from another's
  cached prefix. That names an isolation property, not a missing knob.

## [0.29.0] - 2026-09-20

### Added

- **MiniMax-Text-01 runs (`minimax-01`)**, the sixth of the eight rows
  the moved llama.cpp pin brought in, and the ninety-ninth architecture
  with a logit comparison behind it. Its recurrent layers run lightning
  attention: a linear attention whose state is one `head_dim x
  head_dim` KV per head, decayed by `exp(-c s_h)` per token, with the
  per-head slopes a geometric ladder and `c` falling with the layer
  index. Which layers those are comes from the same two keys Qwen3.5
  reads (`attention.recurrent_layers`, else
  `full_attention_interval`, seeded 8 instead of 4); the rest are
  ordinary GQA with partial NEOX RoPE, and every layer carries a
  four-expert softmax MoE.

  **Two facts the tensor shapes do not show**, both from
  `src/models/minimax-01.cpp:303-309`, and both wrong here for a day
  before a libllama golden said so: the fused `attn_qkv` runs through
  SiLU BEFORE it is split, and it is HEAD-major -- head `h` owns the
  contiguous run `[q | k | v]` -- rather than three
  `n_head * head_dim` blocks. Reading it the other way is a
  permutation of the rows, which is the identity at one head, so the
  fixture has four.

  **Its residual is not the layer input.** Each sublayer's own pre-norm
  output, times a REQUIRED `{arch}.residual_scale`, REPLACES the stream
  its branch joins (`:249,428-431,440,455-458`); the layer input is
  bound, sliced by `inp_out_ids`, and never added to anything. That is
  ONE graph of the 155 -- measured by reading the `ggml_scale` argument
  in each of the five files that read the key, where the four Granite
  rows scale a branch OUTPUT under the same key name -- so one column
  answers both meanings and an architecture cannot be given the key
  twice. A scale of exactly `1.0` is still this topology, so the value
  is NOT dropped as an identity the way every other multiplier here
  is, and a fixture declaring `1.0` pins that against libllama.

  Every host body now takes its sublayer pre-norm through one
  function, because a site that normed the stream by hand would read
  the right vector and keep the wrong topology -- a difference no shape
  check can see. A test greps the four bodies for that, with the
  whitespace stripped so a formatter cannot silence it.

  Five fixtures against libllama (the interval, the array spelling, a
  fused QKV on the attention layers, a separate `output.weight`, the
  unit scale), KL 1.3e-11 to 1.3e-9; four sabotages each move the
  logits by more than 3. Every fused Metal launch refuses the model:
  each bakes `x + branch` into its kernel, and here the residual never
  leaves the pre-norm.

  Four triaged refusals are left, and both cheap classes stay empty:
  nothing is a fixture or a match arm away.

## [0.28.0] - 2026-09-20

### Added

- **`frink-server` speculates.** A request whose sampling the
  verification can reproduce now drafts tokens with prompt-lookup (an
  n-gram match over its own history, no second checkpoint, so no
  memory and no load time) and verifies them in one batched forward.
  The `usage` block reports what it bought, filling four fields that
  had carried a wire contract and no producer since they were written.

  **The answer does not change.** Verification draws with the server's
  own sampler at every position and accepts a drafted token only if it
  EQUALS that draw, so the emitted token is always the sampler's and a
  drafter can only ever save a forward pass. That is lossless by
  construction rather than by proof: there is no `p(x)`/`q(x)`
  bookkeeping to get wrong, and no rollback, because state advances
  only over committed tokens and the walk stops at the first
  disagreement.

  Refused rather than silently skipped, each for a reason: a
  grammar-constrained request (verification draws through the same
  grammar machine, and a rejected block would leave it advanced over
  tokens that were never emitted), a paged or recurrent KV store
  (a rejected draft must be rolled back and neither can), and a
  request with no room. The `usage` fields stay ABSENT in those cases
  rather than reporting zeros, because an absent field reads as "this
  request did not speculate" where a zero reads as "the drafter was
  useless".

  Measured on a scripted engine: identical ids and text with 2 forward
  passes against 6 when drafts are right, and 6 against 6 when they
  are all wrong.

### Changed

- **`acceptance_length` counts forward passes, not speculative
  rounds.** It is tokens per forward now, so 1.0 means speculation
  bought nothing and 2.0 means half the forwards. The first
  implementation divided by speculative rounds alone and reported 8.0
  for a run that had taken 19 forwards to write 24 tokens -- a number
  that flatters the drafter. The field had never been populated, so
  nothing can have depended on the old reading.


## [0.27.0] - 2026-09-20

### Added

- **`--ctk q4_0`: 4-bit KV with a Hadamard rotation on K.** The 4-bit KV
  store rotates K before quantizing it (a deterministic per-head,
  per-channel sign flip, then a normalized Walsh-Hadamard transform
  over the head vector) and puts the query through the same matrix at
  read time, so `q . k` is unchanged and the rotation only spreads the
  outlier channels that make 4 bits lossy. V is left alone, measured:
  the rotation is worth 39% of the error on K and 12% on V.

  `frink-quant`'s `kv_rotation` module is the host definition the Metal
  kernel is checked against. The wire is unchanged: an f16 scale per 32
  elements and 16 nibble bytes, 18 bytes a block.

  Measured as next-token agreement with an f16 store across sixty
  long-context windows, 2,000 to 20,172 characters of the corpus, on
  Llama-3.2-3B-Instruct Q4_K_M: **52/60** for the shipped build,
  against 45/60 for the same wire without the rotation. It costs about
  5% of 4-bit decode (37.8 to 35.8 tok/s at a 5,110-token context on an
  M2 Pro, against f16's 51.8).

  **How much of that is noise, measured rather than argued.** An
  earlier build of the same scheme, differing only in the arbitrary
  per-channel sign pattern, scored 48/60. Nothing about the algorithm
  changed between them, so four windows in sixty is the spread of the
  metric itself, not a difference between schemes. That is worth more
  than either number: it says a comparison of two KV schemes at this
  sample size can only be believed when it is wider than about four
  windows. The rotation against no rotation (52 against 45) is; the
  scale-granularity question that looked settled at 48 against 52 is
  NOT, and is recorded as open rather than acted on.

  Two metrics were discarded before that one: a free-running greedy
  generation is chaotic, so one flipped token makes the rest unrelated
  and six prompts scored anywhere from 0 to 134 characters for the same
  build; and `frink perplexity` returns byte-identical numbers for
  every KV dtype, because that path never touches the Metal store.

  Two host paths had to learn the rotation with it, and neither would
  have failed loudly: `MetalKvBuffers::upload_from_host` seeds the
  device store after a CPU prefill, and `tokens_host` fills the host
  cache when the dense stack runs ahead of it. A rotated row handed to
  a host kernel whose query is not rotated is a different model, so the
  round trip has a test of its own, bounded in per-head L2 because an
  orthogonal transform preserves the norm and not the element.

  A head width the butterfly cannot serve (not a power of two, or not
  a multiple of 32) keeps the unrotated wire rather than being
  refused. `MetalKvBuffers::k_rotated` is the one field that answers
  the question, set once at construction.

### Changed

- **`--ctk` / `FRINK_CTK` take llama.cpp's value set, and refuse what
  it refuses.** The accepted spellings are llama.cpp's nine (`f32`,
  `f16`, `bf16`, `q8_0`, `q4_0`, `q4_1`, `iq4_nl`, `q5_0`, `q5_1`,
  `common/arg.cpp:304`) plus frink's own `fp8` / `e4m3`, so a command
  line carries over unchanged. Served are `f16`, `q8_0`, `fp8` (the
  Q8_0 wire) and `q4_0`; the rest resolve to the nearest store that
  exists and the banner SAYS so rather than printing a substitution
  silently. A value outside the set is now refused with the list, where
  it used to become `f16` without a word, so a typo asked for a smaller
  KV cache and got the largest one.

  The previous `turbo8` / `turbo4` / `turbo3` spellings are gone, and
  two of the three carried no information: `turbo8` was a second name
  for `q8_0`'s identical 34-byte store, and `turbo3` had no
  implementation at all and fell back to f16.

- **The banner stopped calling honoured flags ignored.** It compared
  the resolved dtype name to the typed string, so every alias printed
  `(--ctk fp8 ignored: ...)` while doing exactly what was asked.

- **`frink-server --ctk` validates what `frink run --ctk` validates.**
  Both set `FRINK_CTK`, and the server accepted any string and passed
  it through, so `frink-server --ctk nonsense` served f16 without a
  word while `frink run --ctk nonsense` refused. One vocabulary
  (`frink_models::ctk`), one parser, and a test that holds them
  together.

- **The documented architecture count is checked against the table.**
  `README.md` said 47 architectures run with a logit comparison,
  `CLAUDE.md` said 98 and `capability::AUDITED_GENERIC_GQA` holds 98:
  three numbers for one fact, drifting further apart with every row
  that closed. README is corrected, and
  `crates/frink-models/tests/documented_counts.rs` fails when the prose
  and the table disagree again. The same test found
  `docs/manifests/architecture_manifest.md` stale by five architectures
  (`spark2_5`, `maple`, `granite_swa`, `muse-glimmer`, `hrm_text`),
  which is regenerated.

- **Three byte-identical functions collapsed onto one each**, found by
  hashing every function body in the workspace and comparing across
  files:
  - `print_available_devices` existed twice, once per binary, printing
    the user-visible `--list-devices` text. A backend added to one copy
    would have been missing from the other. It is
    `frink_models::devices` now, and the audit that found it also found
    that NEITHER copy lists Vulkan although frink has a Vulkan backend
    (recorded in `docs/ROADMAP.md`).
  - `process_stamp` was duplicated between `frink-api::request_id` and
    `frink-server`'s conversation ids, with a doc comment on the copy
    saying it mirrored the original. A copy that says it is a copy is
    still a copy; the original is `pub` now.
  - The `--ctk` value parser, which this release introduced, was
    written into both front ends before being collapsed into
    `frink_models::ctk::parse_value`.

- **`cargo test` optimises the numeric crates, and the suite got 64x
  faster where it mattered.** `kv_window_real_checkpoint` ran for
  **1,266 seconds** and failed twice under the parallel workspace
  suite while passing alone. The checkpoint was not the problem: the
  test profile compiled the quantized matmul kernels at opt-level 0.
  The same test is **19.9 seconds** with `opt-level = 3` for
  `frink-core`, `frink-quant`, `frink-moe`, `frink-gguf`,
  `frink-models` and `frink-metal` in the `dev` and `test` profiles
  (20.9s in `--release`, so this is the whole gap), and the entire
  `cargo test --workspace` now finishes in **3m52s** green.

  `debug-assertions` stays on: this repo relies on `debug_assert!`, and
  raising the optimiser does not disable it. The test crates themselves
  are left unoptimised so they stay cheap to compile.

  The first fix attempted was `#[ignore]` on the slow test, matching
  its sibling against the same checkpoint. That was treating the
  symptom, and it is reverted: at 20 seconds the test belongs in the
  default suite.

- **The KV wire left `attn.rs` for `frink-metal/src/kv_wire.rs`.** The
  dtype table, the append and dequant kernels and the store geometry
  are one concept and the attention kernels are another; the split came
  first, as the contribution rules ask, and `attn.rs` re-exports the
  names `frink-models` and the tests read. The prefill warmup used to
  restate the dtype-to-kernel mapping that the append table already
  held, which is the two-structures-that-must-agree shape; it is
  derived from that table now.

### Fixed

- **`FRINK_CTK` from the environment works through `frink run`.** It is
  documented in `docs/CONFIG.md` as "same as `--ctk`" and could not be:
  the resolution writes `args.ctk` into the variable unconditionally
  and that field's default is `f16`, so an environment saying `q4`
  was overwritten before `frink_metal::attn::metal_kv_dtype` looked.
  clap reads the variable as the argument's default now, so the flag
  wins when given and the environment when it is not, and the
  write-back is idempotent rather than destructive. Nothing had ever
  checked it; there is a test. (#297)

## [0.26.0] - 2026-09-19

### Changed

- **The project is Frink.** Every crate is `frink-*`, the binaries are
  `frink` and `frink-server`, the environment variables are `FRINK_*`,
  and the repository is `antonellof/frink`. 722 files and about 11,000
  occurrences; the crate directories, the six `frink_real_*.gguf`
  fixtures, the logo assets and the on-hold plan file were renamed on
  disk with `git mv` so history follows them.

  Two things did NOT change, and both are recorded where they live:

  - **The `ferroxtest*` architecture strings.** They are
    `general.architecture` VALUES inside committed binary GGUF
    fixtures, and a GGUF string is length-prefixed, so renaming them
    means regenerating the fixtures and the goldens that go with them.
    A wire value is data, not branding (`capability.rs`).
  - **Nothing on crates.io under the old name.** The `ferrox-*` crates
    stay published at 0.25.0; `frink-*` starts fresh at the same
    version rather than claiming continuity it does not have.

  One thing changed that a rename normally must not: `HASH_DOMAIN` in
  `frink-core/src/kv_block.rs` went from `ferrox-kv-block-v1` to
  `frink-kv-block-v1`, which changes every KV-block content address.
  That is the bump the test's own comment asks for -- blocks written by
  an older build become unreachable rather than read under a name that
  no longer describes them -- and the three pinned digests were
  re-derived in Python against the same length-prefixed encoding, not
  copied from the failing assertion.

- The README logo is the new Frink mark (`docs/assets/frink-logo.webp`,
  with the PNG beside it). The Studio UI keeps its own inline-SVG mark:
  it is monochrome `currentColor` geometry that serves the sidebar, the
  avatar and a 16px favicon in both themes, which a raster wordmark
  cannot do.

### Changed

- **The llama.cpp pin moved from 2026-08-04 to `5b59b83`** -- 792
  commits, fifteen new graphs -- and every census that is a grep over
  `src/models/*.cpp` was re-run against the new tree rather than having
  its denominator edited. Most answers are unchanged and now say 155
  where they said 140. Four changed, and each is corrected where it is
  claimed: the attention gate is FIFTEEN graphs, not six
  (`crate::attn_gate`); `attn_kv_a_mqa` is ten, not six
  (`crate::mla_q_proj`); the SwiGLU clamp arrays are read by six, not
  three (`crate::act_layers`); and the weightless RMSNorm is three
  architectures, not `talkie` alone (`capability::
  NON_PARAMETRIC_RMS_NORM`).

- **The count of triaged refusals went UP, 2 to 10**, because twelve of
  the fifteen new graphs are text generation. Eight are generic-path
  candidates and are triaged with the llama.cpp line that decides each
  (`granite_swa`, `graniteswitch`, `muse-glimmer`, `maple`, `spark2_5`,
  `hrm_text`, `minimax-01`, `qwen4exp`); four need an attention this
  engine does not have and are refused by name (`bailingmoe3`,
  `dots3note`, `hy_v4`, `kimi-k3`); two are text-to-speech and are
  deferred with the audio scope. **Two of the eight are ONE MATCH ARM**
  -- `maple` needs one `rope_layers` row and `spark2_5` one `attn_gate`
  row -- so that class is not empty for the first time since
  2026-09-12.

### Added

- **`spark2_5` runs (Spark-2.5 1.7B)**, the first architecture closed
  against the moved pin and the whole point of triaging the new rows
  the same day they arrive: its verdict said ONE `attn_gate` table row,
  and that is exactly what it cost. `src/models/spark2-5.cpp:41,97-105`
  projects a per-head gate from the normed attention input, sigmoids it
  and multiplies it into the attention output before `wo` --
  `step35`'s corner of the seam's two axes with the tensor REQUIRED
  rather than optional. Everything else in the graph was served and
  each existing table gained one name: the window ARRAY read with no
  scalar attempt (`crate::swa_layers`), per-layer head counts that SIZE
  the gate (`crate::layer_shapes`), and a gated GELU FFN
  (`capability::uses_geglu`, which the family rule would have given
  SwiGLU). KL 7.70e-7 against libllama, and 3.34e-12 with frink's GELU
  made to emulate ggml's f16 table -- so the residual is the
  reference's own approximation, measured rather than assumed
  (`tests/gated_attention_graphs.rs`).

- **`neo-bert` and `eurobert` embed**, together, because they are ONE
  topology: `neo-bert.cpp:59-118` and `eurobert.cpp:55-114` are RMSNorm
  BEFORE each block, a bare residual after it, and one final norm --
  where every other row on this loader is LayerNorm AFTER each add.
  `bert_encoder::BertTopology` is the two shapes and
  `bert_gguf_loader::EncoderSpec` the three columns they differ in: the
  QKV spelling (fused for `neo-bert`, split for `eurobert`), the FFN's
  (a `2 * n_ff`-wide `ffn_up` against a separate `ffn_gate`), the
  rotation (NORM against NEOX) and the tensor the final norm is stored
  under (`enc.output_norm` against `output_norm`). They read the RMS
  epsilon key where the post-norm rows read the LayerNorm one, which is
  the same fact said twice and is why the key is chosen by topology.

- **`jina-bert-v2` embeds (jina-embeddings-v2 base / small)**, the row
  on `bert.cpp`'s graph whose position is neither a table nor a
  rotation: `jina-bert-v2.cpp:5` sets `f_max_alibi_bias = 8.0f` as a
  LITERAL and `bert.cpp:78-80` builds no positions for it at all. The
  bias is SYMMETRIC on an encoder -- `llama-graph.cpp:442` fills a
  non-causal model's mask with `-|p0 - p1|` where the decoder's is
  `p_key - p_query` -- so the encoder computes its own rather than
  calling the decoder's row helper, over the slopes
  `frink_core::alibi` already builds. With it: GEGLU in BOTH
  spellings (a separate `ffn_gate`, or one fused into a
  `2 * n_ff`-wide `ffn_up` whose first half is the gate, decided per
  FILE at `bert.cpp:189`), the whole-projection QK LayerNorm
  (`:109-123`, not per head) and the second attention norm
  (`:156-159`), both optional and both carried by the fixture.

- **`jina-bert-v3` embeds (jina-embeddings-v3)**, one line of
  `bert_gguf_loader::ENCODER_ARCHS` after `nomic-bert`: it reuses
  `llama_model_bert::graph` verbatim (`models.h:314-322`) and is the
  OTHER combination of the two facts that table holds -- RoPE on Q/K
  with `bert`'s ungated GELU FFN. Its refusal had named "RoPE and
  per-projection QK norm", and the second half was wrong:
  `jina-bert-v3.cpp:25-43` creates no `attn_q_norm` at all, so that
  branch of the shared graph is dead for it. A verdict read from the
  graph's branches rather than from the architecture's own tensor
  loader named a blocker it does not have.

- **`nomic-bert` embeds (nomic-embed-text v1 / v1.5)**, on the SAME
  encoder `bert` has used since it landed. It shares
  `src/models/bert.cpp`'s graph and differs in two lines of it: NEOX
  RoPE on Q and K (`:126-133`) where `bert` adds a learned position
  table instead (`:90`, gated on the architecture), and a gated SiLU
  FFN with no biases (`:195-201`) where `bert`'s is an ungated GELU
  with both. `bert_encoder::BertFfn` and `BertHparams::rope_theta`
  are those two facts and `bert_gguf_loader::ENCODER_ARCHS` is the
  table that decides them -- by ARCHITECTURE, because a `bert` file
  that happens to carry a gate tensor would otherwise run gated here
  and ungated in llama.cpp. A rotating file carries no
  `position_embd` (measured: libllama never asks for one) and a
  rotating file that does carry one is refused rather than ignored.
  Checked against llama.cpp's own MEAN-pooled embedding on a
  committed fixture (`tests/nomic_bert_graphs.rs`), so it runs in CI
  rather than behind `--ignored` like the real-checkpoint BERT test.

- **`hrm_text` runs (DFM Mimir 1B)**, the fifth row closed against the
  moved pin and the first decoder here that is not a walk down ONE
  residual stream. `src/models/hrm-text.cpp:183-196` runs `h_cycles`
  cycles of `l_cycles` LOW stacks and one HIGH stack, every stack
  reading `zH + zL` and replacing one of the two; `zH` starts as the
  embeddings, `zL` as the learned `hrm.z_l_init` row, and the lm_head
  reads `zH` with no final norm because every stack ends with its own
  weightless RMS (`norm_sites::NO_OUTPUT_NORM`). The stacks are
  ALIASES: the file holds `2 * layers_per_stack` blocks while
  `block_count` is the expanded slot count (`:22-23` asserts it), and
  each slot keeps its own KV.

  `layer_loops::LayerLoops` is an enum now -- `Repeat` (nanbeige's one
  stream) and `Hrm` -- so the physical mapping, the pass norm and the
  stream schedule are one value the four host bodies ask, and
  `frink_models::hrm` is the two-stream state: one type with two
  methods rather than four copies of "hold two vectors and add them
  here". Two fixtures, because the alternating schedule (LOW HIGH LOW
  HIGH) never reaches the case where the LOW stack runs twice in a
  row: the first matches EXACTLY and the deep one at 1.6e-4, which
  three measured depths show is weightless renormalisations amplifying
  f32 reduction order and not a structural difference: two stacks are
  exact, three measure 3.5e-5 and six 1.6e-4 on arm64, and the
  six-stack file measured 1.1e-3 on x86_64 CI -- which is why the deep
  fixture is the THREE-stack schedule, the shallowest one that runs
  the LOW stack twice in a row (`tests/hrm_text_graphs.rs`).

- **`muse-glimmer` runs**, the fourth row closed against the moved pin
  and two norm facts nothing else upstream has.
  `src/models/muse-glimmer.cpp:69` norms the EMBEDDINGS with a
  weightless RMS (`bloom`'s embedding norm, the only other one of the
  155 graphs, has a weight; every other weightless RMS is a layer
  slot), and `:63` runs the post-attention and post-FFN norms at a
  LITERAL eps of 1e-8 where the pre-norms use the model's key.
  `norm_sites::WEIGHTLESS_EMBEDDING_NORM` and
  `norm::POST_NORM_EPS_LITERAL` are the tables,
  `ModelConfig::post_norm_eps()` the one accessor the three host
  post-norm sites read, and every fused Metal launch and the CUDA
  prefill refuse a model whose two epsilons differ because each bakes
  one epsilon into its kernel. The fixture declares the model epsilon
  four orders larger than the literal, so the two cannot be swapped
  without moving the logits (`tests/muse_glimmer_graphs.rs`).

- **`granite_swa` runs (Granite 4.1)**, the third row closed against
  the moved pin and the first architecture anywhere that lets the FILE
  say which layers rotate. `src/models/granite-swa.cpp:43` reads
  `{arch}.attention.rope_pattern`, one entry per layer, and
  `llama_hparams::has_rope` (`llama-hparams.cpp:333-343`) is what the
  graph asks at `:212`; `frink_models::rope_layers::RopeLayers::
  FileMask` is that mask and `ROPE_PATTERN_READERS` is the census (one
  line of 155, so the key stays dead metadata everywhere else, exactly
  as `llama-model.cpp:1314` leaves it). Everything else it needed was
  served and each table gained one name: Granite's four multipliers,
  the window ARRAY, the REQUIRED per-layer attention sinks, all four
  optional projection biases, and the `attention.scale` override. The
  fixture's window array and rope pattern DISAGREE about which layer is
  special, so a loader that read one into the other is caught
  (`tests/granite_swa_graphs.rs`).

- **`maple` runs (Maple-20B)**, the second row closed against the moved
  pin, and the one that says what a verdict read from a single graph
  file can miss. The row itself was one `crate::rope_layers` entry --
  `src/models/maple.cpp:88` rotates the sliding layers and not the full
  ones, `RopeLayers::SlidingOnly` -- and with the clamp arrays zeroed
  the fixture matched libllama on the first run. With them nonzero it
  was 0.12 off, because `llama-graph.cpp:2228` sends four architectures
  (`maple`, `deepseek4`, `hy_v4`, `dflash` with hyper-connections) to
  `ggml_swiglu_clamp`, whose kernel clamps the gate BEFORE the SiLU
  where every other graph clamps the SiLU's output. `frink_moe::
  ClampForm` is the two forms, carried ON `SwigluClamps` so a limit
  cannot be read without the form that says what it means, and
  `act_layers::CLAMP_BEFORE_SILU` is the list with the line. The two
  agree wherever `silu(x) <= limit`, so a fixture whose clamp never
  binds cannot tell them apart -- this one binds on two layers of four
  (`tests/no_rope_layer_graphs.rs`).

### Fixed

- **`expert_feed_forward_length` is scalar OR an array too**, and the
  array spelling silently sized every expert at `feed_forward_length /
  n_experts_used`. Same key shape and same converter as
  `expert_used_count` below (`conversion/nemotron.py:573` writes a list
  for Nemotron-H Puzzle), found because the `maple` fixture declares
  the array and frink built its experts 24 wide where the file said
  16. A uniform array is honoured; a varying one stops by name.

- **`expert_used_count` is scalar OR an array, and the array spelling
  silently became 2.** `llama-model.cpp:1266` reads the key with
  `get_key_or_arr` in llama.cpp's COMMON loader, for every
  architecture, and `conversion/nemotron.py:574` writes a list for
  Nemotron-H Puzzle -- whose architecture, `nemotron_h`, frink serves.
  frink read a scalar, got `None` for an array, and fell into a
  default of top-2 on every layer whatever the file said. A uniform
  array is now that value; a varying one stops by name, because the MoE
  layer carries one top-k for the model and routing every layer to the
  first entry would answer something else.

- **`kimi_k3` in the architecture catalog was spelled with an
  underscore** while `llama-arch.cpp:155` writes `kimi-k3`, so the
  refusal naming the Kimi loader could not fire on any real file and a
  Kimi-K3 export got the unknown-architecture message instead. frink's
  own preset and Kimi loader had the hyphen all along.

### Documentation

- `docs/plans/parity-audit-2026-09-19.md`: a re-measurement against
  BOTH reference engines. Against the moved llama.cpp pin the
  text-generation gap is the twelve new rows above; the remaining
  scopes are encoder/embedding (11), multimodal (10), diffusion (4) and
  audio (3). On the serving side an architecture count is the wrong
  comparison (HF class names map several-to-one onto a GGUF
  architecture) and the gap is in features, where the finding is that **speculative
  decoding is built, lossless, tested and unreachable from the
  server** -- `frink_models::speculative` has one caller,
  `frink-cli`, while `frink-server` carries an acceptance-rate metric
  with no producer.

- `crate::mtp_blocks` records that upstream now reads
  `nextn_predict_layers` centrally for every architecture (commit
  9d81721), which makes frink's seventeen-reader gate an
  over-refusal, and says what closing it needs: a libllama golden built
  from the moved pin on an architecture outside the seventeen.

## [0.25.0] - 2026-09-19

### Added

- **`plamo2` runs (PLaMo-2 1B / 2B / 8B).** PLaMo-2's own state-space
  block (`frink_models::plamo2_ssm`: Mamba-1's dt / B / C path in
  the order B, C, dt with REQUIRED norms, feeding Mamba-2's per-head
  scan; z and x interleaved per head; no conv bias) where the KV count
  is zero, attention with a per-head QK RMSNorm carrying a distinct
  weight row per head (`QkNormStyle::PerHeadDistinct`) elsewhere, and
  the `plamo2` tokenizer (a port of llama.cpp's suffix-table
  segmenter, byte-identical on the parity corpus). KL 3.0e-12 against
  libllama on the fixture where libllama rotates. Finding: llama.cpp
  seeds `n_rot` from layer 0's head count and so runs every current
  PLaMo-2 export unrotated (`print_info: n_rot = 0`); frink rotates,
  as the model does, and the deviation is pinned as a number in
  `tests/plamo2_graphs.rs`.

- **A decode token that does not come back to the host.** On a hybrid,
  a four-layer group -- one attention layer and three recurrent -- is
  now ONE Metal submission, and nothing inside it returns to the CPU.
  It arrived in five steps, each measured against the one before:

  | | waits/token | tg32 |
  |---|---|---|
  | 0.24.0 | 69 | 10.12 |
  | the attention layer's TAIL fused (`wo` + residual + norm + FFN) | 51 | 10.59 |
  | the decode attention parallel over heads | 51 | 10.59 (and 9.44 to 10.19 at 300 tokens) |
  | the tail riding in the NEXT recurrent run | 36 | 10.6 - 10.8 |
  | the layer's projections riding in the PREVIOUS one | 20 | 11.06 - 11.17 |
  | the attention itself on the device | 20 | **11.17** |

- **`KvCache::metal_attn`**, a sequence's own device KV mirror. It lives
  on the CACHE and not on the model because it is per-sequence state:
  two requests in flight have two histories, and a mirror hung off a
  shared `Decoder` would hand one sequence the other's keys. It is a
  mirror and not the authority -- the host `k`/`v` stay complete, so
  truncation, the prefix cache, slot files and every host reader are
  untouched -- and it is trusted only while its own `seq_len` equals
  the cache's `rows()`, re-uploading from the authority whenever
  anything has moved the cache backwards.

### Changed

- **Decode is FLAT with context, which it was not.** 11.17 / 11.19 /
  11.16 tok/s at 32 / 300 / 600 tokens on Bonsai-2-27B, against the
  PrismML fork's 11.46 / 11.50. Before this release it sloped -- 11.1
  at 32 tokens and 10.95 at 300 -- and the slope was exactly a host
  attention whose work grows with `seq_len`.
- The decode attention runs its heads in parallel. They share nothing,
  and the loop was serial on a six-core machine.
- `frink-metal/src/scratch_pool.rs` reuses shared-storage buffers
  across launches.

### Fixed

- **The TEMPLATE decides the tool-call grammar, not the served name.**
  A checkpoint served under `--alias bonsai-2-27b` is a Qwen3.5 file
  whose template prints `<tool_call><function=…><parameter=…>`, and
  `ToolCallFormat::infer` reads the NAME, finds no "qwen" in it and
  falls through to the Llama 3 fallback, which reads none of those
  calls. Measured against the running server before the fix:
  `finish_reason: stop`, `tool_calls: null`, and the whole call
  delivered as raw markup in `content`. **Tool calling was broken over
  the OpenAI API for that model**, which is what a coding agent
  pointed at it uses. `probe_implied_tool_format` renders the template
  with a tool in hand at load and reads the grammar out of what it
  prints; `PromptTemplate::tool_call_format` prefers that over the
  name.
- **The PTQ1_0 bandwidth probe reported roughly a third of the truth**,
  measuring wall time around a whole command buffer. It subtracts its
  own launch cost now -- which reversed a conclusion that had already
  been committed, and put the matvec back to four rows a threadgroup.

### Documentation

- `docs/plans/gdn-resident-state.md` records the bug that would have
  shipped: the device attention was first encoded on a CONCURRENT
  encoder while its tail expects a serial one, and the model generated
  fluent nonsense while `frink parity` stayed MATCH -- parity reads
  the FIRST token, which is prefill, and that path is decode. Nothing
  in the suite covers a decode step against a reference. A greedy
  100-token generation compared against the same build with the device
  path off is what proves the fix, and the plan says that comparison
  should be a test.

## [0.24.0] - 2026-09-19

### Added

- **A recurrent decoder layer end to end in ONE Metal submission**
  (`frink-metal/src/gdn_branch.rs`, `gdn_head.rs`,
  `frink-models/src/fused_layer.rs`,
  `decoder/fused_recurrent.rs`): `attn_norm`, the four projections, the
  two gates, the causal convolution with its SiLU, the per-head l2
  norms, the delta rule, the gated output norm, the folded rotation,
  `ssm_out`, the residual add, `ffn_norm`, the SwiGLU FFN and the
  second residual add. Nothing returns to the host inside a layer.

  And then a RUN of layers: consecutive recurrent layers hand each
  other a residual stream the host never looks at, and one Metal queue
  is ordered, so they commit back to back against one device buffer and
  wait ONCE (`GdnRun`). Qwen3.5 puts a full-attention layer every
  fourth, so the runs are three layers long.

  Bonsai-2-27B decode, `tg32`, interleaved on one M2 Pro:

  | | tok/s | command buffers waited on, per token |
  |---|---|---|
  | branch on the host | 7.10 | 192 |
  | branch fused | 7.27 | 192 |
  | whole layer fused | 7.95 | 144 |
  | head fused too | 8.93 | 97 |
  | runs of three | **10.12** | **69** |

  Which layers this serves is answered in two halves, because they
  fail for different reasons. `LayerFfnParts::for_layer` answers for
  the WEIGHTS and destructures `MoeWeights` with no `..`, so a field
  added to that struct does not compile until somebody says whether
  this path serves it -- which caught two fields on its first build.
  `Decoder::fused_layer_parts` answers for the MODEL: a residual
  scale, a skip stream, a gpt-oss block, an FFN-free block or a
  non-SwiGLU activation each take the host bodies.

- **The chunked gated delta rule on the device**
  (`frink-metal/src/gdn_chunk.rs`), which a prefill batch takes above
  32 rows. Three earlier attempts to put this recurrence on the GPU
  lost, and they share a cause that is not "the GPU is bad at this":
  every one moved the 3.1 MB state once per ROW, which is 38 GB for a
  128-token prefill whatever it computes. Chunking removes that, and
  only then is there anything for a GPU to be good at.

  | rows | 8 | 32 | 64 | 128 | 512 | 1201 |
  |---|---|---|---|---|---|---|
  | host | 1.24 | 3.43 | 5.48 | 10.43 | 43.38 | 96.10 ms |
  | device | 1.13 | 2.49 | 2.48 | 5.41 | 13.86 | 32.15 ms |

  The first version read 1.05x at 512 rows: `m[t]` and `n[t]` are
  per-thread arrays indexed by a loop bounded by the RUNTIME chunk
  length, so the compiler could not unroll it and spilled both into
  device memory. Padding the tiles to the compile-time `CHUNK` and
  running every hot loop to that constant is 50 GFLOP/s to 160.

- **The blocked prefill attention on the GPU for layers the fused
  attention block cannot take** (`Decoder::prefill_attention_blocked`).
  `launch_gqa_prefill_host_ex` had existed with no caller outside its
  own tests, while the layers that want it -- Bonsai's sixteen, whose Q
  is gated -- fell all the way back to the Rayon kernel.

- **`frink-metal/src/scratch_pool.rs`**, shared-storage buffers reused
  across launches. A launch that allocates its own scratch pays Metal
  for it every time, and the `FRINK_METAL_GPU_TIMING` ledger cannot
  see that because it times `commit` to completion.

- **`QuantKind::metal_kind_name`**, exhaustive with no `_` arm, and
  `frink-models/src/metal_launch.rs`, which asks the BACKEND's own
  table by that name.

### Changed

- **Prefill on Bonsai: 36.5 to 43.1 tok/s** on a 2420-token prompt
  (interleaved: 36.49, 36.60 base; 41.27, 41.66 with the device
  recurrence; 43.04, 43.12 with the device attention). Prefill's host
  side is finished -- a `sample` of it has nothing above the noise, and
  what remains is the GEMM.
- **Four keys per read of a state row** in the host chunked rule.
  Chunking traded 1.5x the multiply-adds for a 32nd of the traffic, so
  the step became compute-bound and a row dotted against one vector at
  a time left the pipeline waiting on the load: 18.1 ms sequential and
  13.0 chunked becomes 10.6.
- **The device delta step reads the state COALESCED.** It gave each
  thread a whole state ROW and walked it, so adjacent threads touched
  addresses `head_dim` floats apart and every 128-byte transaction
  carried 4 useful bytes. That is why the three earlier device attempts
  measured no better than six CPU cores. A head width that is not a
  power of two is refused, since the reduction halves its stride from
  it.
- **`RecurrentState::conv` is page-aligned**, as `ssm` already was, so
  a kernel wraps the host's bytes instead of copying 11.8 MB a token.
- **The PTQ1_0 matvec** requests four rows' bytes before decoding any,
  takes one aligned 16-bit load for the two adjacent bytes a lane owns,
  and is back to four rows a threadgroup -- the reference's own
  geometry, and what its FFN shapes measure fastest at.
- **The prefill GEMM submission is timed** like every other, so a
  batch's GPU time no longer reads as host time in the ledger.

### Fixed

- **`Q5_0` and `PTQ1_0` were unreachable from every fused Metal path in
  `frink-models`.** `frink_metal::gpu::MATVEC_KINDS` served both
  while a hand-written match in `decoder.rs` listed six kinds and
  neither, so the fused recurrent branch silently refused the very
  model it was written for. Two tables that had to agree with nothing
  enforcing it -- this repo's dominant bug shape, for the fifth
  recorded time.
- **The PTQ1_0 bandwidth probe reported roughly a third of the truth.**
  It measured wall time around an entire command buffer, so on small
  shapes most of the number was host cost. It now measures that cost on
  a shape whose kernel is negligible and reports the rest net of it --
  which reversed a conclusion that had already been committed. Even
  net, it is only good for comparing kernel variants: nine experiments
  were run against it and it has never predicted production.

### Documentation

- `docs/plans/gdn-resident-state.md` carries the floor this work ran
  into and every dead end with its number. **A decode token's GPU time
  is 88.8 ms and the reference's WHOLE token is 86.7 to 87.3**, so
  removing every remaining submission and every host microsecond
  converges to 11.26 tok/s against the reference's 11.45 to 11.54.
  Scheduling cannot reach parity from here; the ~3% that is left is in
  the PTQ1_0 matvec's inner loop. Recorded against it: three
  measured-neutral memory hypotheses, two concurrency schemes (a
  scope-Buffers encoder at 10.10 against 10.20, and a resource-scoped
  one that is correct and FLAT), and the reason -- one matvec already
  dispatches 4352 threadgroups and fills the part, so a second finds no
  idle capacity. The per-stage breakdown is there too: per recurrent
  layer the head is 0.286 ms, the branch 0.251 and the FFN 0.762.

### Added

- **The chunked gated delta rule** (`frink_core::gdn_chunk`), which a
  prefill batch takes: the same recurrence with the state read once per
  CHUNK of rows instead of once per row. The sequential step is
  bandwidth-bound (36 GB/s of state, measured by its own probe) and a
  128-token Bonsai prefill moves 38 GB through it, so trading 1.5x the
  multiply-adds for a 32nd of the traffic is **2.1x on the step** and
  ~7% end to end (interleaved A/B on a 1201-token prompt: branch 33.45,
  35.49, base 33.19, 33.00, branch 35.63). Chunk size swept: 16 gives
  1.96x, 32 gives 2.09x, 64 gives 1.66x.

  Correctness rests on the sequential step as an oracle, since that one
  is already verified against libllama: the two are compared row by row
  across five shapes, three chunk-boundary positions and decays from
  "barely forgets" to "forgets at once". Every decay ratio in the
  unrolled form is a PRODUCT, never a quotient, so a chunk of tiny
  decays underflows to zero instead of dividing by it; a test pins the
  `exp(-90)` case that the textbook `d_u / A_u` form cannot take
  without renormalising.

### Changed

- **A folded pair rotates its batch once, not twice.**
  `WeightMatrix::apply_batch_pair_with_acts` is the entry `gate`/`up`
  and a delta-net's `qkv`/`z` take: they read the same batch and
  carried the same fold, so each was rotating the same
  `[rows][n_embd]` block for itself. Bonsai `pp128` 32.2 to 33.2 tok/s,
  parity unmoved. `transform_rows` also stopped allocating a `Vec` per
  ROW inside its parallel region (`transform_into` writes into the
  caller's slice), which on a 128-token prefill was some fifty thousand
  multi-kilobyte allocations.

### Added

- **A page-aligned recurrent state**
  (`frink_core::recurrent_state::AlignedF32`), so Metal can wrap the
  host's own bytes for a kernel instead of copying them. It is what
  turned the second and third measurements below into measurements
  rather than guesses.
- **The gated delta-net recurrence and its gated output norm as Metal
  kernels** (`frink-metal/src/gdn.rs`), pinned against
  `frink_core::gdn::delta_step` on three shapes including Bonsai's;
  swapping the head map in the kernel turns the test red. They are NOT
  wired, and the reason is measured three ways against a 7.3 tok/s host
  baseline: 6.0 with the state copied both ways (3.1 MB a layer, 300 MB
  a token, more traffic than the whole weight read), 6.6 wrapped in
  place with no copy at all, and 6.9 with the wrapper cached so the
  host pages are mapped once. With every copy gone it is still behind,
  so the difference is the kernel, and the answer is the chunked delta
  rule rather than this loop on the GPU. `docs/plans/gdn-resident-state.md` carries the per-token
  ledger the next attempt has to beat (159 submissions, 66 ms GPU,
  34 ms submission overhead, 41 ms host) and four measured
  non-results, so none of them is tried twice.

## [0.23.1] - 2026-09-18

A packaging release: 0.22.0 and 0.23.0 shipped binaries but never
reached crates.io, because `frink-models` packaged 22 MB of golden
GGUF fixtures and the registry refuses an upload over 10 MB. Every
crate downstream of it then had no registry version to build against,
so `cargo install frink-cli` still installed 0.21.0. The fixtures are
`cargo test` inputs and are excluded from the package.

### Fixed

- **The fused dense FFN's command buffer is timed.** It carries a whole
  feed-forward block and was the largest submission the GPU ledger could
  not see, so its GPU time read as host time (the confusion issue #149
  was about). With it, a Bonsai decode token accounts for itself: 159
  submissions, 66 ms of GPU, 34 ms of submission overhead beyond it and
  41 ms of host compute, against a 141 ms token.

### Changed

- Two more measured non-results, recorded where the next attempt will
  look: `commandBufferWithUnretainedReferences` on the matvec path
  (7.00 tok/s against 7.1, for an `unsafe`), and sending a delta-net
  layer's gate projections in the same fused launch as `qkv`/`z`
  (neutral, and it made the launch all-or-nothing across two folds).

## [0.23.0] - 2026-09-18

### Added

- **PrismML's `PTQ1_0` ternary format and the folded Hadamard rotation
  behind Ternary-Bonsai-2-27B.** `frink_quant::ternary` is one trit
  codec for `PTQ1_0` (ggml 143) and `TQ1_0`; `frink-metal/src/
  ternary.rs` is the Metal matvec (the fork's byte-owning, float-pipe
  shape) and the simdgroup GEMM functor; `frink_models::hadamard_fold`
  reads `prism.hadamard.*` and `WeightMatrix::Folded` applies the
  rotation to the activation before every launch and undoes it on the
  embedding row. Verified on the real 27B checkpoint against PrismML's
  llama.cpp fork: first-token KL 2.1e-5 (CPU), 2.3e-5 (Metal decode),
  2.2e-6 (Metal GEMM), tokenizer MATCH with the new `qwen35`
  pre-tokenizer pattern. M2 Pro: pp128 34.0 / tg32 7.0 tok/s (fork
  66.6 / 11.5). `PQ2_0` (142) is recognised and refused.
- **PrismML's Hadamard rotation runs on the GPU** for a decode token
  (`frink-metal/src/hadamard.rs`): `perm -> signs -> FWHT` encoded into
  the SAME command buffer as the matvecs it feeds, so the host neither
  runs the butterfly nor ships a second vector. With it, a folded FFN
  can take the fused `gate -> SwiGLU -> down` launch, which halves a
  Bonsai layer's submissions. Interleaved A/B on an M2 Pro, three reps
  each, raw sequence `base 6.69, branch 7.30, base 6.68, branch 7.25`:
  **tg32 +9%**, `pp128` unchanged. A batch keeps the HOST rotation and
  the module says why: the same prologue cost prefill 6% there, because
  `transform_rows` is already parallel across cores while the kernel
  serialises into the GEMM's command buffer.
- `WeightMatrix::apply_pair`, `apply_many`, and a GPU arm in
  `apply_three`: every projection of ONE activation goes into one
  command buffer through `apply_gpu_multi` instead of a round trip
  each. A gated delta-net layer now sends `qkv`, `z` and its gate
  logits together, which is one submission per layer rather than two
  or three; on Bonsai that was NEUTRAL (tg32 7.2 either way, those
  buffers are small), and it is kept for collapsing the split and
  fused gate spellings onto one call rather than for speed.

### Fixed

- **Four hand-written copies of the Metal kind table, each lagging
  it.** `rows_per_threadgroup` walked its own list of matvec kinds, so
  a kernel absent from the copy dispatched at one row per threadgroup
  and returned zeros for most rows (the PTQ1_0 matvec, on its first
  run); `apply_gpu_multi`'s Metal arm and `apply_gpu_batch`'s GEMM
  dispatch each matched kinds by hand and lacked Q5_0 and PTQ1_0, so a
  Q5_0 gate/up pair ran as two launches and a Q5_0 prefill as N
  matvecs while `gemm_supported` claimed, and the kernel registry
  recorded, a GEMM; and `apply_gpu_dense_ffn_swiglu`'s own six-row
  match kept both kinds off the fused FFN entirely. All four read the
  one table now
  (`MATVEC_KINDS`, `Metal::matvec_kernel`, `launch_mul_mm_sg` off
  `mul_mm_sg_meta`), with tests holding each to it.
- **`frink bench` refused every hybrid model** (`layer 0 consumed 0
  of 128 prompt tokens`): the cache probe read KV rows, which a
  recurrent layer never has; it reads the position counter there.
- `Hadamard` fold memo was thread-local, so gate and up loaded on
  different threads carried different `Arc`s and never fused.
- `delta_step` (the gated delta-net recurrence) runs its heads in
  parallel with vectorisable reductions; `matmul_f32` dots through the
  resolved SIMD kernel attention already used; `HadamardFold::
  transform_rows` is parallel over rows with a vectorised butterfly.
  Together 2.4 to 7.0 tok/s decode and 2.9 to 34 prefill on Bonsai.

- **Chat templates that call `str.startswith` / `str.endswith` render.**
  Qwen3.5's template tests a user turn for `<tool_response>` wrapping
  with both (`chat:72`), and the Python-method shim had neither, so
  every chat request against a Qwen3.5 GGUF failed with `unknown
  method: string has no method named startswith`. Both take a string
  or a tuple of strings, as in Python.

## [0.22.0] - 2026-09-18

The largest span between two tags this repo has had: 28 architecture
closures (92 architectures on the audited generic path, the Mamba-1,
Mamba-2 and gated-delta-net engines, Llama 4), the CUDA GEMM verified
on hardware, CUDA prefill kept on the device and moved to the tensor
cores (pp512 305 to 1932 tok/s on an RTX 3090), the IQ4_XS and Q5_K
CPU paths fixed, and x86 and CUDA re-measured on rented hardware.

Where this leaves the north star, measured: Metal at parity with
llama.cpp on every ledger row; x86 CPU 1.0x to 1.4x behind; CUDA
prefill 4.3x and decode 2.75x behind on the RTX 3090 row, from 25.5x
and 3.4x when that card was first measured on 2026-09-15. `docs/plans/cpu-cuda-parity.md` has the order of
the remaining work.

### Added

- **CUDA `mul_mm` runs on the tensor cores.** `frink_cuda::mul_mm_tc`
  is the same per-kind dequantization as the SIMT body (the kind's own
  `frink_dequant_sub`, through one shared preamble) with the product
  on `mma.sync.m16n8k16`: weight tiles dequantized into shared memory
  as f16, activations converted on the way in, f32 accumulation.
  Selected on `sm_80` and up, the SIMT body below that or under
  `FRINK_CUDA_MUL_MM=simt`. Held against the scalar twin exactly, on
  fixtures whose every value is representable in f16, and on every
  kind within the f16 bound of the products' L1 norm. On an RTX 3090
  pp512 went 975 to 1932 tok/s on Llama-3.2-3B Q4_K_M and 2368 to 4577
  on Llama-3.2-1B, three interleaves, `frink verify` token-identical
  on both and on Qwen3-0.6B; the `q4_k` GEMM fell from 1.88 to 0.70 ms
  a call. The prefill attention kernel reads `float4` slices with four
  query rows per block, 2.5 to 0.96 ms a layer.

### Fixed

- **CUDA resident weights were trusted by host address.** The device
  copy of a weight matrix was cached on `(pointer, len)`, and a buffer
  freed and reallocated at the same address with the same length was
  served the previous tensor's weights; the tensor-core twin test
  caught it multiplying one fixture by another. Latent in production
  (a GGUF's weights are one mmap for the process), live for any
  short-lived matrix. Entries carry a byte sample of what they were
  uploaded from and a mismatching hit re-uploads.
- **CUDA prefill keeps the dense layer on the device.**
  `frink_cuda::prefill` runs a run of dense layers resident: the
  hidden batch goes up once, the norms, QKV biases, QK norms, RoPE, the
  causal GQA, SwiGLU and the residual adds are kernels between GEMMs
  that take device pointers, and what comes back is the hidden batch
  after the last layer plus each layer's K/V rows for the host cache.
  Before, every one of a layer's seven matmuls was a synchronous round
  trip with everything else on the host: 111 MB over PCIe per
  Llama-3.2-3B layer at pp512, 3.1 GB and 196 syncs per step, measured
  with `nsys` as two thirds of the step (#259). On an RTX 3090, pp512
  on Llama-3.2-3B Q4_K_M went 305 to 912 tok/s, `frink verify` is
  token-identical on Llama-3.2-3B, Llama-3.2-1B and Qwen3-0.6B, and
  every kernel has a hardware test against a host twin. Which layers
  the stack may take is decided once for Metal and CUDA in
  `decoder/fused_view.rs` (the exhaustive `AttnWeights` destructure,
  the model-wide fence, the dense-layer rule), so the two backends
  cannot admit different sets.
- **IQ4_XS on the CPU dots against Q8_K activations.**
  `frink_quant::iq4_xs_q8` is llama.cpp's `ggml_vec_dot_iq4_xs_q8_K`
  (a scalar twin, an SDOT arm, an AVX2 arm), and both the single-vector
  and the batched matmul take it for a 256-multiple width, quantizing
  the activations once per matmul as the K-quants do; the batched path
  had been the generic fallback, an f32 dot per (row, activation) that
  re-decoded each row's nibbles `batch` times, measured 4.45x behind
  llama.cpp on a Ryzen 9 3900X. On the M2 Pro, interleaved twice,
  Llama-3.2-1B IQ4_XS prefill 53 to 170 tok/s and decode 40 to 85;
  `frink parity` MATCH at KL 3.8e-5 against libllama.
- **x86 CPU and CUDA re-measured on rented hardware; the Q5_K batch
  gate asks the kernels.** `benchmarks/RESULTS.md` has a Ryzen 9 3900X
  section (CPU and RTX 3090 CUDA, 26 receipts), the first x86 rows
  since #159's AVX2 GEMMs: K-quant prefill 1.04x to 1.36x, decode
  1.04x to 1.17x. The first run found Q5_K_M prefill at 8.56x: the
  Q5_K batched matmul gated its Kx8 path on `cfg!(target_arch =
  "aarch64")` where the Q4_K and Q6_K arms asked the kernels, so x86
  ran the per-row GEMM (`weight_matrix::q5k_batch_takes_kx8` now;
  0.91x on a 5950X, 1.04x on the 3900X; Phi-4-mini 3.24x to 1.18x).
  On CUDA the K-quant GEMM ran on a GPU for the first time: all 13
  hardware tests pass and `frink verify --backend cuda` is
  token-identical on five quant kinds; `launch_mul_mm_matches_the_
  scalar_twin`'s tolerance gained the absolute floor FMA drift over
  256 columns needs (measured 4.8e-4 worst). Utilization sampled
  during the runs: prefill 30% to 39% at 175 W, decode 45% to 75%,
  which reframes the 25x to 43x CUDA prefill gap as launch- or
  host-bound before it is arithmetic (`docs/plans/cpu-cuda-parity.md`,
  `benchmarks/HISTORY.md`). Still open on x86: IQ4_XS prefill 4.45x
  (no batch kernel) and the small-model per-op constant (SmolLM2 2.08x).
- **`cohere2moe` runs: Cohere2 MoE 30B-A3B.** `rope_layers::
  RopeLayers::SlidingOrLeadingDense`, `parallel_dense_ffn::
  SHARED_EXPERT_SUM_SCALE`, `norm::NORM_BY_RMS_EPS_KEY` (`ModelConfig::
  norm_function`), `swa_layers::ARRAY_AT_TRUNK_LENGTH`. KL 1.7e-14
  (`tests/cohere2moe_graphs.rs`, `make_cohere2moe_fixture.py`). 92
  audited; no parallel-residual row refuses.
- **`llama4` runs: Llama 4 Scout 17B-16E and Maverick 17B-128E.**
  `chunked_swa` (the 8192-position chunk, per-query windows,
  `BatchWindow`), `attn_temperature::LITERAL_ATTN_TEMPERATURE` with
  `unrotated_layers_only`, `weightless_qk_norm`, `routed_weight_site`
  (the sigmoid weight on the expert's input, `llama-graph.cpp:1947`),
  `moe_interleave::INTERLEAVE_STEP_HONOURED_BY_LOADER`. KL 1.1e-12
  (`tests/llama4_graphs.rs`, `make_llama4_fixture.py`), the chunk
  boundary measured at position 8199. `route_top_k_sigmoid` honours
  `norm_topk_prob` (it renormalised unconditionally). 91 audited.
- **`qwen3next` runs: Qwen3-Next-80B-A3B.** `gdn::GROUPED_HEAD_
  ARCHITECTURES` / `GdnHparams::map` (`HeadMap::Grouped`) and
  `gdn::BetaAlpha::Fused` (the `ssm_ba` projection); catalog and
  `norm_sites` rows. KL 8.7e-12 (`tests/qwen35_graphs.rs`,
  `make_qwen35_fixture.py --next`). 90 audited.
- **`qwen35moe` runs: Qwen3.5-35B-A3B, 122B-A10B, 397B-A17B.** No
  code: `qwen2moe`'s FFN under Qwen3.5's layers; catalog, `norm_sites`
  and `mrope` rows. KL 2.9e-11 (`tests/qwen35_graphs.rs`,
  `make_qwen35_fixture.py --moe`). 89 audited.
- **`qwen35` runs: Qwen3.5 dense 0.8B to 27B.** `frink_core::gdn` is
  the autoregressive delta rule (`delta_step`, `l2_normalize`,
  `HeadMap::{Tiled, Grouped}`); `frink_models::gdn` the block
  (`Gdn`, `GdnHparams`, `recurrent_layers` from
  `attention.recurrent_layers` / `full_attention_interval`);
  `AttnShape::Gdn`, `SsmBlock::Gdn`; `LayerShapes::resolve` takes the
  recurrent mask; `AttnWeights::q_gate_interleaved` with
  `attn_gate::split_interleaved_q_gate` / `apply_interleaved_gate` in
  the three host bodies; `qwen35` rows in `norm_sites::
  PRE_FFN_NORM_IS_POST_ATTENTION_NORM` and `mrope::MROPE_READERS`.
  KL 4.1e-13 (`tests/qwen35_graphs.rs`, `scripts/make_qwen35_fixture.py`).
  88 audited.
- **Removed:** `frink-models/src/gdn.rs` (the FreeToken GDN port) and
  `hybrid_gguf_loader.rs`, 1.8k lines that never met libllama;
  `hybrid_engine.rs` is the refusal for the hybrid rows still off the
  generic path (`plamo2`, `qwen3next`, `qwen35moe`) and nothing else.
- **`jamba`, `mamba` and `mamba2` run: Jamba, Mamba / FalconMamba,
  Mamba-Codestral.** `frink_models::mamba1` is `build_mamba_layer`
  (`frink_core::mamba2::Decay::PerState` is the scan's per-state
  decay arm; `DtBcNorm` the three norm spellings); `ssm_block::
  SsmBlock` holds either generation on `AttnWeights::ssm`;
  `layer_shapes::PURE_RECURRENT` makes a model with no heads every
  layer the block (head_dim 0); `moe_interleave::
  DENSE_LAYER_BY_ROUTER_ABSENCE` makes Jamba's FFN dense or MoE per
  layer by the file; `rope_layers` answers `Never` for all three.
  KL 7.3e-12 / 2.3e-12 / 1.8e-12 / 3.6e-13 (`tests/mamba_graphs.rs`,
  `scripts/make_mamba_fixture.py`). 87 audited.
- **`falcon-h1` runs: Falcon-H1 0.5B to 34B.** The Mamba-2 block in
  parallel with attention on every layer (`falcon-h1.cpp:137-161`):
  `mamba2::PARALLEL_WITH_ATTENTION`, `ModelConfig::parallel_ssm`,
  `AttnWeights::mamba2` on a GQA layer, `KvStep::recurrent_slot`,
  `Decoder::mamba2_state_step` / `parallel_ssm_rows` /
  `add_parallel_ssm` for the three host bodies; the fused Metal
  launches refuse the model; `attn_output.bias` recorded as unread
  (`:76,154`). KL 1.3e-13 / 6.2e-13 / 3.2e-13
  (`tests/falcon_h1_graphs.rs`, `scripts/make_falcon_h1_fixture.py`).
  84 audited.
- **`nemotron_h_moe` runs: Nemotron-3 Nano 30B-A3B.** The routed and
  shared experts of an ungated architecture alias their gate to `up`
  as the dense loader does (`GluAct::ReluSqr` never reads it); a layer
  with `ffn_dim 0` takes the dense arm (`absent_ffn`) whatever the
  model's MoE says; `nemotron_h_moe` joins `GATING_LITERAL_
  ARCHITECTURES` (sigmoid), `EXPERT_WEIGHTS_SCALE_READERS` and
  `EXPERT_WEIGHTS_NORM_READERS`; `moe_latent_size` is refused by name
  (`capability::unsupported_feature_keys`). KL 3.6e-13
  (`tests/nemotron_h_graphs.rs`, `make_nemotron_h_fixture.py --moe`).
  83 audited.
- **`nemotron_h` runs: Nemotron-H 8B / 47B / 56B, Nemotron-3 Nano
  dense.** One block per layer on the Mamba-2 seam:
  `layer_shapes::ZeroKvLayer::Mamba2UnlessFfn` reads both per-layer
  arrays, `BLOCK_WITHOUT_FFN_KEEPS_ITS_OUTPUT` admits a block with no
  FFN (deci's is discarded and stays refused), `norm_sites::
  ONE_NORM_PER_LAYER` norms the FFN-only layer with `attn_norm`,
  `rope_layers` answers `Never` (no `ggml_rope_ext` in the graph),
  optional `attn_output.bias` / FFN biases, ungated ReLU-squared FFN.
  KL 2.0e-13 / 1.4e-12 / 7.5e-14 (`tests/nemotron_h_graphs.rs`,
  `scripts/make_nemotron_h_fixture.py`). 82 audited.
- **`granitehybrid` runs: Granite 4.0 (H-Micro, H-Tiny, H-Small), the
  first Mamba-2 row, on the generic path.** `frink_core::mamba2` is
  ggml's `ssm_conv` and `ssm_scan` steps; `frink_models::mamba2` is
  `build_mamba2_layer` once (the `ssm.*` hparams, the eight tensors,
  the block); `layer_shapes::AttnShape::Mamba2` / `ZeroKvLayer::Mamba2`
  put it where attention stands; `Decoder::recurrent_block` dispatches
  the conv and the Mamba-2 block on the three cache backings.
  `frink_core::recurrent_state::RecurrentState` rides on `KvCache` /
  `PagedKvCache` (`recurrent`), cloned and cleared with the cache;
  `KvCache::truncate` refuses a middle position on it
  (`can_truncate_to`), the prefix cache refuses to store such a cache,
  `--model-draft` refuses such a model. `ssm_conv1d.bias` is required
  (libllama segfaults without it, measured). Granite's
  `rope.scaling.finetuned = false` is SERVED as `RopeLayers::Never`
  (`rope_finetuned::unrotated`), on `granite` / `granitemoe` too; the
  fixture that evidenced the refusal has its golden. KL 1.9e-13 /
  7.9e-13 / 1.0e-13 (`tests/granite_hybrid_graphs.rs`,
  `scripts/make_granite_hybrid_fixture.py`). 81 audited.
- **`pangu-embedded` runs: openPangu-Embedded-1B / 7B.** A decoder LLM
  (`PanguEmbeddedForCausalLM`) that had been filed as "embedding
  variant; deferred" in the catalog and in `embedding_model::NOT_YET`
  from its name. `pangu-embed.cpp` is `llama.cpp`'s graph with a
  REQUIRED `attn_output.bias` (`:37`): one `proj_bias::
  ATTN_OUT_BIAS_CREATORS` row, NEOX RoPE. KL 1.5e-13 on three fixtures
  (`tests/pangu_embedded_graphs.rs`, `scripts/make_pangu_fixture.py`).
  79 audited.
- **`lfm2` and `lfm2moe` run: LFM2-350M / 700M / 1.2B / 2.6B and
  LFM2-8B-A1B, the first hybrid rows, on the generic path.** `lfm2.cpp:192-208` is the generic layer with a
  short convolution where attention would be on the layers whose
  `head_count_kv` is 0, so it is a third `layer_shapes::AttnShape`
  (`ShortConv`) served by `frink_models::shortconv` and
  `Decoder::shortconv_block`, with the conv state kept as the layer's
  KV history (one `n_embd` row per token, no V; `AttnShape::
  cache_geometry`) on the contiguous, paged and multi-seq backings.
  `layer_shapes::ZeroKvLayer` says what a zero-KV layer IS per
  architecture (deci's `wo`-only block, LFM2's conv, or a Mamba-2 /
  KDA block refused by name), where every architecture had been read
  as deci. `norm_sites::OUTPUT_NORM_UNDER_EMBEDDING_NAME`: LFM2's
  output norm is stored as `token_embd_norm` (llama-arch.cpp:384).
  `MultiSeqKv::step` is the one place the batched path picks a
  sequence's cache. KL 3.2e-12 on three fixtures
  (`tests/lfm2_graphs.rs`, `scripts/make_lfm2_fixture.py`); a window
  is refused by name (`lfm2.cpp:24-29` windows the attention layers
  alone). `lfm2moe` is the same graph (`models.h:1899`) with leading
  dense layers and a sigmoid MoE with `exp_probs_b` required, KL
  6.0e-13. 78 audited.
- **`minimax-m2` runs: MiniMax-M2.** No code: the row's refusal had
  said "unaudited, not unimplemented, a fixture away" while
  `tests/fixtures/minimax_m2_tiny.gguf` sat in the tree; its libllama
  golden matches at KL 3.44e-15 (`tests/minimax_m2_graphs.rs`). Plain
  GQA, whole-vector Q/K norm, partial NEOX RoPE, a sigmoid MoE with
  `exp_probs_b` on every layer. `minimax_engine.rs` refuses `minimax-m3`
  alone now. 76 audited.
- **ALiBi; `refact`, `bloom`, `mpt`, `jais` and Baichuan-13B run.**
  `frink_core::alibi::slopes` is llama.cpp's per-head slope formula
  (`ggml-cpu/ops.cpp:5489-5508`), and the row, paged and batched
  prefill kernels take the slopes as one additive `slope_h * (p_key -
  p_query)` on every score after the scale and the softcap
  (`online_attn_accumulate`'s visitor carries the bias); a kernel test
  pins the three against a naive reference. `frink_models::alibi` is
  the table of the five generic-path graphs that set
  `f_max_alibi_bias` (measured over all 140: the literal 8 for
  `bloom` / `refact`, the literal at 40 layers only for `baichuan`,
  `attention.max_alibi_bias` for `mpt` / `jais`), and
  `rope_layers::RopeLayers::Never` is derived from it, so the bias and
  the absence of rotation cannot disagree about a layer count.
  `ModelConfig::alibi_max_bias` fences every fused Metal launch and the
  CUDA resident attention; `Decoder::alibi_slopes` is derived from it
  in one place. Also: `norm_sites::EMBEDDING_NORM_ARCHITECTURES` and
  `Decoder::embedding_norm` for `bloom`'s `token_embd_norm`; `jais`'s
  `kq_scale = 1/d` (`jais.cpp:83`) in `attention_scale_override`;
  `mpt` in `CLAMPED_QKV_ARCHITECTURES` and its optional `position_embd`
  served; `mpt`'s whole-vector LayerNorm QK norm refused by name. The
  Baichuan-13B layer-count refusal is gone. `tests/alibi_graphs.rs`:
  KL 6.4e-13 (refact), 8.3e-8 (bloom), 3.6e-7 (mpt, `clamp_kqv 4`),
  1.6e-7 (mpt with a position table), 7.4e-13 (jais), 1.1e-12
  (Baichuan-13B); dropping the slopes, rotating, or the wrong slope
  table each diverge. 75 audited.
- **`gpt2` and `starcoder` run: the learned position table.**
  `frink_models::position_embd` adds `position_embd.weight`'s row
  `pos` to the token embedding at the one embedding site
  (`Decoder::embed_token` takes the position now; `gpt2.cpp:19,74-77`,
  `starcoder.cpp:19,75-78`), and `rope_layers::RopeLayers::Never` is
  the rule that rotates nothing, the `LLAMA_ROPE_TYPE_NONE` group as a
  value rather than a refusal. Three graphs of 140 create the tensor on
  the generic path (`gpt2`, `starcoder` REQUIRED; `mpt` optional,
  still refused for its ALiBi). The two graphs are one: the biased
  LayerNorm, a fused `attn_qkv` with bias, REQUIRED `attn_output` / FFN
  biases with the ungated GELU, `output` tied when absent; StarCoder
  is multi-query. Every fused Metal launch is fenced off a
  learned-position model (the GPU gather has no add), and a position
  past the table is refused rather than clamped.
  `tests/position_embd_graphs.rs`: KL 1.85e-7 (gpt2) and 1.89e-7
  (starcoder) at the f16 GELU-table line; dropping the table or
  rotating the layers diverges by more than 1. The bias group of
  `tests/attn_bias.rs` is empty. 71 audited.
- **`phimoe` runs: Phi-3.5-MoE.** `phi3`'s graph (`models.h:632`) on
  `phimoe.cpp`'s tensors, which differ from a Phi-3 file in biases
  only: an RMSNorm WITH a bias at every norm site (`phi3.cpp:99-102,
  137-139,174-177` under `LLM_NORM_RMS`; `NormOp::RmsBias`,
  `NormFunction::RmsBias`, `capability::BIASED_RMS_NORM`, one graph of
  140 on the generic path, measured) plus `attn_output.bias` and
  `output.bias`, slots that already existed. The old refusal had
  called the norm biases LayerNorm biases. `capability::
  swa_window_override` drops its window key as `phi3`'s
  (`phimoe.cpp:3-10` never read it; libllama `n_swa = 0` on a file
  declaring one, measured) where a test had asserted the opposite. The
  loader's norm-function census covers all five function lists now
  (it listed two). `tests/phimoe_graphs.rs`: KL 1.91e-11 with the
  LongRoPE long pair in use (`attn_factor 1.0955`), 1.86e-12 plain, at
  the `orion` tolerance; zeroing the norm bias, reading it as a
  LayerNorm bias, or dropping the output bias each diverge. 69 audited.
- **`cohere2` runs: Command-R7B and Command-A.** `command-r`'s graph
  with a REQUIRED sliding window whose SLIDING layers alone are rotated
  (`cohere2.cpp:72,91`, `if (is_swa)` around `ggml_rope_ext`): that is
  `rope_layers::RopeLayers::SlidingOnly`, the `exaone-moe` rule, which
  the module's census had missed by grepping for `use_rope`; the
  census is eight graphs now (`cohere2moe`'s `|| il <
  n_layer_dense_lead` variant recorded, no arm yet). Also: the third
  `WEIGHTED_LAYER_NORM` row, `MultiplierSupport::COHERE2` (`logit_scale`
  REQUIRED, multiplied), and `swa_geometry::window_required`: a
  `cohere2` or `exaone-moe` file without `attention.sliding_window` is
  refused by name, as libllama refuses it (`key not found`, measured),
  where it would have run with no layer rotated.
  `tests/cohere2_graphs.rs`: KL 1.03e-14 (seeded period 4, window 3
  inside the prompt), 8.95e-14 with `sliding_window_pattern = 2`
  (libllama's goldens differ by 0.36, so the scalar key is live);
  rotating the full layer diverges. 68 audited.
- **`phi2` runs: Phi-2 and Phi-1.5; the LM head has a bias slot.**
  `output.bias` (`phi2.cpp:22,136`, REQUIRED) is `Decoder::output_bias`,
  read by `proj_bias::load_output_bias` for the three graphs of 140
  that create it (`phi2`, `phimoe` required; `qwen2` optional, whose
  files with the tensor used to be refused as unread) and added in
  `decoder::lm_head::Logits::from_output_head`, per row, before the
  multiplier and the cap. `FoldedLmHead::permit` refuses a head with a
  bias: no fused Metal stack adds it, and a bias moves the argmax where
  the cap and the multiplier cannot. The rest of the graph was already
  served: the shared-norm parallel residual, the biased LayerNorm, Q/K/V
  biases split or fused, the required `attn_output` / FFN biases with
  the ungated GELU, a partial NEOX rotary. `tests/phi2_graphs.rs`: KL
  2.95e-7 (max delta 2.5e-3, the f16 GELU-table class), the fused and
  split spellings on one golden (libllama byte-identical); dropping
  the bias moves the logits by more than 1. 67 audited.
- **`falcon` runs: Falcon-7B, 40B and 180B, both shapes.** Every
  Falcon layer is the parallel residual
  (`frink_models::parallel_residual`); the OPTIONAL `attn_norm_2`
  (`falcon.cpp:35-36`) picks the arm, not whether. 7B: the shared norm
  over the biased LayerNorm, a fused multi-query `attn_qkv` with no
  bias, the ungated GELU (`capability::uses_gelu_ungated`), NEOX over
  the whole head. 40B / 180B: `:79-85` norm the layer input with
  `attn_norm_2` FOR ATTENTION and `:124` keeps the FFN on
  `attn_norm(x)`, the two-norm arm with the names crossed relative to
  `gptneox`; `norm_sites::ATTN_NORM_2_FEEDS_ATTENTION` and
  `NormSites::for_layer` cross the two pre-norm slots on the layers
  that carry the tensor (one graph of 140 on the generic path,
  measured). `ParallelResidual::second_norm` is the table column for
  it; the first row had said "parallel when `attn_norm_2` is present",
  and the 7B fixture refused to load before any code ran.
  `tests/falcon_graphs.rs`: KL 3.80e-8 (7B) and 1.94e-7 (40B) at the
  f16 GELU-table line; swapping the slots back diverges by more than
  1. 66 audited.
- **`command-r` runs: Command-R 35B and Aya-23.** The shared-norm
  parallel residual (`frink_models::parallel_residual`) over the
  weighted LayerNorm WITHOUT a bias (`command-r.cpp:68,127`,
  `capability::WEIGHTED_LAYER_NORM`'s second caller after `dbrx`), a
  `logit_scale` MULTIPLY read `required = false` and skipped at zero
  (`:4,137-138`; `LogitScaleUse::AsIsOptional`, a new variant beside
  the REQUIRED `AsIs` Grok and Talkie use, with a negative value
  refused), a tied lm_head, NORM RoPE. `tests/command_r_graphs.rs`: KL
  1.02e-15 with the key, 2.26e-13 without it (libllama's two goldens
  are in the ratio 0.0625, the key's value). Command-R+ (64 layers)
  carries the per-head LayerNorm QK norm `:28-31` REQUIRE at that depth
  and is refused by name (`frink_models::qk_layer_norm`) from a
  64-layer fixture libllama runs. 65 audited.
- **The parallel residual; `gptneox` (Pythia, GPT-NeoX-20B) and
  `plamo` (PLaMo-13B) run.** `x + attn(norm(x)) + ffn(norm(x))`,
  refused by name the PR before, is served by
  `frink_models::parallel_residual`: the FFN input on a parallel layer
  is a norm of the LAYER INPUT (`gptneox.cpp:149` its own `ffn_norm`;
  `plamo.cpp:97` and `stablelm.cpp:137` the vector attention read), so
  it is captured before attention beside the router's operand as
  `decoder::ffn_block::BranchInputs`, from one constructor
  (`Decoder::branch_inputs`) every host body calls at the top of every
  layer; `MoeWeights::parallel` is the per-layer fact, a shared-norm
  layer's pre-FFN slot is `NormOp::None`, and
  `ModelConfig::parallel_residual` fences every fused Metal launch.
  The table has all eight graphs that build the shape (a two-adds scan
  over the 140; `plamo` had been missed by a grep for `attn_out`), with
  the rule that decides each (`use_parallel_residual`, `ffn_norm`
  absent, `attn_norm_2` present, always). `gptneox` also needed the
  biased LayerNorm, the fused `attn_qkv` bias and the REQUIRED
  projection biases with the ungated GELU, all seams from the two days
  before. `tests/parallel_residual_graphs.rs`: `gptneox` under the key
  `true` and `false` (libllama's logits differ by 3.73; both matched
  at the f16 GELU-table line, 1.9e-3 / 2.1e-3, KL 5e-7 / 3e-7), `plamo`
  KL 1.64e-13; the `stablelm` parallel fixture matches, KL 1.95e-12
  (`tests/stablelm_graphs.rs`). Refusals for `command-r`, `cohere2`,
  `cohere2moe`, `falcon` and `phi2` now name what each needs on top of
  the residual. 64 audited.
- **`stablelm` runs: StableLM-2-1.6B and StableLM-3B-4E1T on the
  biased LayerNorm, with the graph's two other shapes refused by name.**
  `stablelm.cpp` decides three shapes by TENSOR PRESENCE and none by a
  key. A layer with `ffn_norm` is sequential and matches libllama, KL
  3.39e-13 (`tests/stablelm_graphs.rs`; the pre-FFN norm pair is
  `TENSOR_NOT_REQUIRED` upstream and `NormFunction::resolve` requires
  it as a pair). A layer without it is the PARALLEL residual
  (`x + attn(norm(x)) + ffn(norm(x))`, `:135-137`):
  `frink_models::parallel_residual` refuses it from a fixture whose
  libllama logits move by 8.85, and its table records the eight graphs
  that build the shape in two spellings (one shared norm: `stablelm`,
  `phi2`, `falcon`-7B, `command-r`, `cohere2`, `cohere2moe`, `plamo`;
  two norms under `gptneox`'s key or `falcon`'s `attn_norm_2`). A layer with
  `attn_q_norm` (`{n_embd_head_k, n_head}`, `LLM_NORM` per head, a
  distinct weight per head) is refused by `frink_models::qk_layer_norm`
  from a fixture whose logits move by 8.73, because the loader's length
  rule and the fused Metal attention would both have read that weight
  as one RMS over the whole projection; `command-r` and `chameleon`
  build the same op. `use_parallel_residual`, written by every export
  and read by nothing in the graph, is pinned ignored (libllama
  byte-identical). `frink_models::test_source::StubSource` is the one
  names-and-keys `TensorSource` for unit tests, replacing the first of
  five copies. 62 audited.
- **Projection biases on the dense path; `starcoder2`, `codeshell`
  and `jais2` run, and a `llama` file with biases loads.**
  `frink_models::proj_bias` reads `attn_output.bias` into
  `AttnWeights::o_bias` (added after `wo` and `o_scale`, `build_attn`'s
  order; gpt-oss's bias moved here from its side table) and the dense
  FFN's `ffn_{up,gate,down}.bias` into `MoeWeights::dense_bias`
  (`frink_moe::DenseBias`; `run_expert_biased` adds `up_b` / `gate_b`
  before the activation and `down_b` after `down`, on the same
  gate/up projections the unbiased body uses), for exactly the
  architectures whose graph creates the tensors: two tables measured
  over all 140 graphs (33 create `wo_b`, 27 the FFN biases, most
  OPTIONAL) with a `Required` / `Optional` column, so a bias on an
  architecture whose graph never creates it stays refused as unread.
  `FfnActivation::GeluUngated` (`LLM_FFN_GELU` under `LLM_FFN_SEQ`,
  eleven graphs) is aliased like `ReluSqr`. Every fused Metal dense
  launch and the attention view fence on the two fields. Goldens
  (`tests/proj_bias_graphs.rs`): `jais2` KL 6.6e-13; a `llama` with
  all four biases 2.7e-13 (the gate bias's only exercise); `starcoder2`
  4.7e-7 and `codeshell` 4.7e-6 at a documented 1e-2 line, because
  their 3e-3 / 8e-3 max deltas are entirely llama.cpp's f16 GELU table
  (emulated: 2e-13 / 1e-12); Nemotron's optional biases, refused the
  PR before, 2.1e-13. 61 audited.
- **`orion` and `nemotron` run: the LayerNorm with a bias.**
  `NormOp::LayerNormBias` is `build_norm(x, w, b, LLM_NORM, il)` --
  multiply, then add -- the variant `capability::WEIGHTED_LAYER_NORM`
  had named as having no caller. Read row by row, two of the eight
  "LayerNorm-with-bias group" rows need nothing else: Orion-14B
  (`orion.cpp:63-66,104-107,127-130`; a Llama with NEOX RoPE at the
  defaults) and Nemotron-4 / Minitron (`nemotron.cpp:71-74,111-114,
  136-139`; the ungated ReLU-squared FFN, partial NEOX RoPE).
  `NormFunction::resolve` asks the file for each PART the function has
  (`NormParam::{Weight, Bias}`), so the biased form cannot be built with
  the bias forgotten and a function with no bias never asks for one.
  `tests/biased_layer_norm_graphs.rs`: KL 2.33e-11 (orion; its 1.6e-5
  max delta is f32 noise on a SwiGLU fed a non-zero-mean norm, measured
  at unit weight scale too) and 5.13e-13 (nemotron); zeroing a bias,
  dropping it (dbrx's form) and RMS-norming the final norm each diverge;
  Nemotron's optional projection biases are refused as unread from a
  fixture whose libllama logits differ by 8.07. `tests/attn_bias.rs`
  now asks `BIASED_LAYER_NORM` which rows apply the three norm biases,
  and the six remaining rows keep their refusals with the bias named.
  58 audited.
- **`glm4` runs: GLM-4-0414 (9B, 32B), GLM-Z1 and GLM-OCR on the
  generic path, audited against libllama.** The row had been sent to
  the GLM-5.2 MLA loader for `q_lora_rank` and three more keys
  `src/models/glm4.cpp:3-9` never read -- the `glm4moe` defect on the
  family's dense members -- so a real GLM-4-9B-0414 failed on a key it
  is not supposed to have. Plain GQA with Q/K/V biases, NORM RoPE over
  half the head, Gemma-2's `post_attention_norm` / `post_ffw_norm` in
  Gemma-2's slots and a fused SwiGLU `ffn_up` (the Phi-3 split): no code
  changed for the row, its profile moved to `gqa_norm` and the fixture
  matched at KL 9.67e-15 (`tests/glm4_graphs.rs`). `frink_models::mrope`
  is new: a vision export's text tower declares `rope.dimension_sections`,
  under which llama.cpp rotates M-RoPE; on text positions that is NEOX
  band for band, so `glm4moe` serves it (byte-identical, measured) and
  `glm4` -- NORM, with weights the converter permuted to NEOX order,
  libllama's logits 0.72 apart -- refuses it by name. `glm-dsa` is the
  only architecture the GLM-5.2 loader accepts now. 56 audited.
- **`glm4moe` runs: GLM-4.5, GLM-4.5-Air and GLM-4.6 on the generic
  path, audited against libllama.** The refusal had named the pre-FFN
  norm stored as `blk.N.post_attention_norm` (`glm4-moe.cpp:75,215`,
  gpt-oss's slot) for a year; it is one row in
  `norm_sites::PRE_FFN_NORM_IS_POST_ATTENTION_NORM`, and with it the
  existing fixture matched at KL 1.51e-15 on the first run. `glm4moe`
  joins `EXPERT_WEIGHTS_SCALE_READERS` / `_NORM_READERS`
  (`glm4-moe.cpp:13-14`), leaves the GLM-5.2 dispatch everywhere, and
  three fixtures pin it (`tests/glm4moe_graphs.rs`): the 355B shape with
  per-head Q/K norms, the Air shape without (KL 2.41e-15), and a
  GLM-4.5V text tower's `rope.dimension_sections`, under which llama.cpp
  switches to M-RoPE and its logits on text positions are byte-identical
  to NEOX (measured), so frink rotates NEOX and pins the identity. 55
  audited.
- **`frink parity` reaches the MLA engine, and the first real MLA
  checkpoint went through it.** `prefill_logits` dispatches `deepseek2`
  / `mistral4` / `plm` to `MlaEngine` where it used to refuse them as
  `DedicatedOnly`. PLM-1.8B-Instruct Q8_0: tokenizer MATCH; the Q8_0
  logits read `WRONG` at KL 3.54e-2, and the arbiter -- the same file
  dequantized to f32 (`scripts/dequantize_gguf.py`, new) through both
  engines -- shows the graph at 4.5e-5, frink's Q8_0 at 4.5e-5 from
  llama.cpp's f32 (2.8e-9 from its own) and llama.cpp's Q8_0 at 3.7e-2
  from its own f32: the verdict is the reference's 8-bit activation
  quantization on the MLA latent, not frink (gap inventory §10.1). The
  reference dumper gained `LLAMA_LOGITS_FLASH_ATTN=0`, because llama.cpp
  aborts on this file with flash attention on. Twelve greedy tokens from
  the same prompt are identical between the two engines. The same
  libllama (1269cb1) has `gemma4.cpp` now, so the real Gemma-4-E2B went
  through parity too: tokenizer MATCH, logits MATCH at KL 5.1e-4 on
  Q4_K_M, the `Gemma4Engine`'s first cross-engine evidence.
- **YaRN on the MLA engine, as every real DeepSeek-V2 / V3 export
  declares it.** `frink_models::mla_yarn` resolves the three pieces
  llama.cpp computes across `deepseek2.cpp:34-37` (the key divided by
  0.1), `llama-context.cpp:194-231` (the `attn_factor`, with
  `LLM_ARCH_DEEPSEEK2`'s `mscale == mscale_all_dim` rule, which
  `mistral4` does not take -- a column in `mla_arch`) and
  `deepseek2.cpp:438-448` (`mscale^2` folded into `kq_scale`): per-band
  divisors on the `pe` slice, one magnitude, one softmax scale, handed
  to `mla_forward_token` as an argument. Three fixtures against
  libllama -- V2's `0.707`, V3's `1.0`, V2 on the legacy form -- KL
  2.98e-15 / 4.42e-15 / 2.94e-15 (`tests/deepseek2_graphs.rs`); YaRN
  moves the plain golden by 3.6e-3, the generations differ by 1.5e-3.
  The refusal that had stopped every real DeepSeek on this engine is
  gone; `yarn` without `original_context_length` and any other scaling
  type stay refused by name.
- **The MLA engine serves the split `attn_k_b` / `attn_v_b` every real
  DeepSeek export carries, and `deepseek2` has libllama goldens in both
  tensor forms.** `frink_models::mla::MlaKvB::{Combined, Split}`: the
  combined `attn_kv_b` expands per head and attends with per-head caches
  (`deepseek2.cpp:600-635`); the split pair, refused until now, absorbs
  the query through `wk_b`, attends as MQA over the latent `concat(c,
  k_pe)` and pulls through `wv_b` (`:563-598`; `frink_core::
  mla_absorbed`, unit-pinned equal to the naive form), with a cache
  `kv_lora_rank + qk_rope` wide instead of `n_heads * (qk_nope + qk_rope
  + v)`. `kq_scale` stays `1/sqrt(qk_nope + qk_rope)` for both. KL
  2.35e-15 (split) and 3.57e-15 (legacy), `tests/deepseek2_graphs.rs`.
  The fixture had never produced a golden: `scripts/
  make_deepseek2_fixture.py` wrote `head_count_kv = n_head` where
  `conversion/deepseek.py:307-308` writes 1 for every MLA export, and
  had blamed llama.cpp for the resulting `ggml.c:3942` abort. Fixed,
  with a `--legacy-kv-b` variant derived from the same draw the way the
  converter splits it (libllama's two branches agree on the pair to
  1.79e-7).
- **`arctic` runs, and Grok-2's refusal by name lifts with it.**
  `src/models/arctic.cpp:118-154` runs a dense SiLU FFN sized
  `{n_embd, n_embd}` on the post-attention residual and its router AND
  experts on `ffn_norm_exps(inpSA)`, the layer input under a second
  norm, and sums the two. Reach measured over every `build_moe_ffn`
  graph that also reads a dense `ffn_up`: two of 140 SUM the dense FFN
  with the routed output, `grok.cpp:171-184` (Grok-2, `sqrt(2)/2` on
  the sum) and `arctic.cpp`, so `frink_models::parallel_dense_ffn` is
  a two-row table (`DensePresence`, `sum_scale`) served through the
  shared-expert slot, and `MoeWeights::parallel_sum_scale` is applied
  beside `down_scale` at every site. `grep -l FFN_NORM_EXPS` is
  `arctic.cpp` alone: `RouterInput::NormedLayerInput`, the third
  variant, carries that the experts read the operand too, and the
  combine bodies take the routed and the dense operand as two
  arguments. KL 6.23e-14 (arctic; the same golden for a file declaring
  `expert_weights_scale`, which `arctic.cpp` never reads, libllama
  byte-identical), 3.28e-10 (Grok-2, GELU table)
  (`tests/parallel_dense_ffn_graphs.rs`). Measured rather than
  sabotaged: Grok-2's `sqrt(2)/2` sits before an RMSNorm and moves
  llama.cpp's own logits by 2.5e-4. 54 audited, 2 refusing (1 NEW CODE,
  1 UNKNOWN).
- **`plm` runs, on the MLA engine, which has its first libllama golden
  with it.** `src/models/plm.cpp:84-166` is `deepseek2.cpp`'s naive MLA
  branch on a dense model, and the three ways it differs are one table,
  `frink_models::mla_arch`: a DIRECT `attn_q` (`frink_models::
  mla_q_proj`, an enum the forward pass cannot reach without the file
  having answered low-rank or direct; `deepseek2.cpp:8,11-13` decide
  the same for the LITE layer counts before reading `q_lora_rank`, so
  every DeepSeek-V2-Lite / GigaChat3 / Kanana-2 export, which the loader
  had refused for that key, loads direct now), an ungated ReLU-squared
  dense FFN (`GluAct::ReluSqr` carried ON `MlaDenseFfn`, gate aliased as
  for `arcee`), and a tied lm_head (a decoy `output.weight` is refused
  as libllama refuses it, `wrong number of tensors`, measured). Head
  widths from `attention.key_length` / `value_length` when the `_mla`
  keys are absent, as `llama-hparams.cpp:259-265`. KL 1.87e-13
  (`tests/plm_graphs.rs`). The engine now REFUSES any `rope.scaling.type`
  but `none`, naming `deepseek2.cpp:312-328`: it has neither the
  frequency rewrite nor YaRN's mscale in `kq_scale`, and every real
  DeepSeek-V2 / V3 export declares YaRN. 53 audited on the generic path,
  3 refusing.
- **`talkie` runs, on four seams at once.** `src/models/talkie.cpp`
  norms without a weight at every site (`NormOp::RmsNoParams`, the RMS
  twin of OLMo-1's parameterless LayerNorm, through the same
  `NormFunction` table), applies one learned scalar per head after a
  per-head RMS on Q and a weightless per-head RMS on K, after RoPE
  (`QkNormStyle::PerHeadScalar`, decided by architecture because the
  weight's length is ambiguous with `head_dim`), adds the normed
  embedding into every layer's output times `layer_output_scale`
  (`frink_models::skip_stream`: the norm at the one embedding site,
  the add at the end of both FFN bodies), and its converter writes
  `attn_output.scale` / `ffn_down.scale`, which `build_lora_mm`
  multiplies in -- `frink_models::weight_scales` now serves exactly
  those two companions for any architecture (`AttnWeights::o_scale`,
  `MoeWeights::down_scale`) and still refuses the rest by name.
  `logit_scale` is required and multiplied (`MultiplierSupport::TALKIE`).
  Each was one graph of 140, measured. Two libllama-golden fixtures,
  KL 6.43e-14 (the converter's shape) and 1.47e-14 (without the gains;
  dropping them from the first file lands on the second's golden). The
  fused Metal launches refuse the model. 53 audited, 4 refusing.
- **`nanbeige` runs, on the layer-loop seam.** `src/models/nanbeige.cpp:
  6-31` read `num_loops` and make the logical layer count `n_phys *
  n_loops`, every logical layer with its own KV cache over shared
  weights (`:69-73` alias `layers[i + j * n_phys] = layers[i]`), and
  `:167-175` norm the residual with `output_norm` after every pass but
  the last unless `skip_loop_final_norm`; frink's decoder walked its
  layer vector once and the row refused as unaudited. One graph of 140
  reads either key (measured). `frink_models::layer_loops` says what
  the graph says -- the weights are shared and the KV is not:
  `Decoder::layers` stays physical, `ModelConfig::n_layers` is the
  logical count every KV cache and per-layer table is sized by,
  `Decoder::layer_for` / `physical_index` are the one mapping the three
  host bodies, the gpt-oss side table and the residency plan go
  through, `LayerShapes::replicated` is the copy `nanbeige.cpp:24-26`
  makes of the per-layer arrays, and the loop norm sits at the end of
  both FFN bodies. Every fused Metal launch refuses a looped model.
  Three libllama-golden fixtures (two passes over two layers, the same
  with the loop norm skipped, `num_loops = 1`), KL 3.06e-13 to
  8.70e-13; sabotaging the mapping turns four tests red. 52 audited, 5
  refusing.
- **`mimo2` (MiMo-V2-Flash, every export) runs on the host paths, on
  the split K/V head-width seam.** `conversion/mimo.py:154` writes
  `attention.value_length` from `v_head_dim` apart from the
  `attention.key_length` the base converter writes from `head_dim`
  (`192` / `128`), and `src/models/mimo2.cpp:47-48,132-140,152-154`
  size and view K and V separately with `wo` at `n_embd_head_v *
  n_head`; every KV cache, attention kernel and projection check here
  took ONE head width and the loader refused the file.
  `frink_models::kv_head_dims` admits the pair for the one generic-path
  architecture whose converter writes them apart (fourteen write
  `value_length`, three apart, two of those on the MLA engine) and keeps
  refusing it, naming llama.cpp's assert, for everyone else.
  `ModelConfig::v_head_dim` is `Some` only when the widths differ, so a
  `head_dim` set alone cannot leave V behind; `KvCache` / `PagedKvStore`
  size V by it (`new_split`), the three contiguous single-query kernels
  collapsed onto one `causal_gqa_attention_row` that accumulates over
  it, the paged kernel reads it off the store, the batched prefill
  kernel's PV tile takes its own offset and stride, and the projection
  check, the fused-QKV cut, both batched host bodies and the KV budget
  read it. Every fused Metal launch, the CUDA resident hook, the slot
  file and the KV block file refuse a split model. Its second half,
  `attention.value_scale` (`:180-183`, `0.707` on every export), is
  `frink_models::attn_value_scale`: one reader of 140, applied after
  `wo` in the one attention tail. Three libllama-golden fixtures, each
  carrying the per-layer `head_count_kv` array, the per-layer window
  array with `rope.freq_base_swa`, sinks, sigmoid routing with
  `exp_probs_b`, partial NEOX RoPE and MoE on every layer: KL 5.42e-15
  (fused `attn_qkv`), 5.42e-15 (split), 3.49e-15 (no value scale).
  51 audited, 6 refusing.

- **`bitnet` runs, on the two norms INSIDE the blocks.**
  `src/models/bitnet.cpp:24,36` require `attn_sub_norm` (on the
  attention output BEFORE `wo`, `:101-106`) and `ffn_sub_norm` (on
  `silu(gate) * up` BEFORE `down`, `:127-141`), two sites the generic
  decoder's four norm slots did not have; a file carrying them died on
  the unread-tensor gate. One graph of 140 creates either tensor
  (measured), so `frink_models::sub_norms` is one `bool` on
  `ModelConfig` read by the loader (the pair is REQUIRED; refused on a
  routed layer, where `build_moe_ffn` has no such site) and by the
  Metal predicate (every fused launch refuses; the per-layer fused
  attention loses its view of the layer through the exhaustive
  destructure), and two tensors on the layer applied in the one
  attention tail and the one dense FFN row body --
  `frink_moe::run_expert_sub_normed`, which shares its gate/up half
  with `run_expert` and cannot reach the fused on-device SwiGLU. One
  libllama-golden fixture, KL 1.88e-14, with the norm weights drawn
  away from one so that skipping either norm, applying either with
  unit weights, or reading the attention one as Gemma's post-norm each
  diverges by orders of magnitude (measured). The tied lm_head
  (`:164`, no `output` tensor) and `rope.scaling.type = linear` at 1.0
  (`conversion/bitnet.py:19-20`) were already served. A real
  BitNet-b1.58-2B-4T still needs `TQ1_0` / `TQ2_0` kernels; a Q8_0 or
  F16 re-export runs. 50 audited, 7 refusing.
- **Per-tensor weight scales are refused by name.** `build_lora_mm`
  multiplies a projection's output by an optional `<tensor>.scale`
  companion (`llama-graph.cpp:1492-1494`), and since
  `llama-model.cpp:1355-1440` a generic pass creates `.scale` and
  `.input_scale` beside EVERY architecture's projections; the NVFP4
  converter writes them, and older BitNet exports carry the seven
  `bitnet.cpp:27-43` created. frink does not apply them, and such a
  file used to die on the unread-tensor gate -- the right outcome with
  a message `FRINK_ALLOW_UNKNOWN_TENSORS=1` could talk past into every
  projection running at the wrong magnitude. `frink_models::
  weight_scales` refuses either suffix before that gate, from a fixture
  whose libllama logits differ from the unscaled file's (measured).
- **`smallthinker` (every SmallThinker export) runs, on the MoE
  router-operand seam.** `src/models/smallthinker.cpp:111` computes
  the router logits from `inpL` -- the residual stream as it ENTERS
  the layer, before `attn_norm` and before attention -- and `:151-161`
  hands them to `build_moe_ffn` as a precomputed `probs`; every frink
  MoE body routed on the normed FFN input, which is `build_moe_ffn`'s
  own default and what the experts read. `frink_models::router_input`
  is one two-variant enum and one table row; `Decoder::router_operand`
  is the one constructor, called where each host body applies
  `attn_norm`, and it carries logits rather than the operand so the
  post-attention residual (the same `Vec`, mutated in place) cannot
  reach the router by mistake; the GPU router paths refuse the row
  through `gpu_router_matches_host_routing`, the predicate they
  already shared. The reach was measured before it was written: all
  fifty-nine `build_moe_ffn` call sites in the 140 graphs, four pass a
  precomputed `probs_in`, and only this one on the generic path routes
  on something other than the normed FFN input (`grovemoe` shares the
  mechanism and not the cause; `gemma4` and `nemotron-h` are on other
  engines). Its `LLM_FFN_RELU` experts have a REAL gate, so
  `FfnActivation::Reglu` (`relu(gate) * up`) is split from `arcee`'s
  ungated `ReluSqr` -- the one `GluAct` variant that existed served
  `arcee` by aliasing gate to up, and a SmallThinker loaded through it
  would have dropped its gate tensors and computed `relu(up) * up`.
  `smallthinker.cpp:8` pins `n_swa` to 4096 over whatever the file
  declares (`capability::swa_window_override`, a third answer beside
  honour and drop; libllama's logits for a fixture declaring 3 and the
  same fixture declaring 4096 are byte-identical, measured). Three
  libllama-golden fixtures: window declared with sigmoid gating and
  NoPE on layers 0 and 4, no window with softmax gating, and a keyed
  `sliding_window_pattern = 2` beside the literal NoPE step. KL
  6.56e-15 to 1.27e-14. The three batched FFN tails (the Metal-prefill
  and host arms of the prefill body, and the multi-sequence body)
  collapsed onto one `Decoder::ffn_block_batch` on the way, because
  the seam needed an eighth fact in all of them. 49 audited, 8
  refusing.
- **`mistral3` (every Ministral-3 export) runs, on the per-position
  attention temperature seam.** `src/models/mistral3.cpp:5,14-17,153-156`
  reads `attention.temperature_scale`, floors it on `n_ctx_orig_yarn`
  and multiplies Q after RoPE by `log(floor(pos / floor) + 1) * scale +
  1` per token (`llama-graph.cpp:163-167`); frink had no per-position
  Q scale and no gate on the key, so a real Ministral-3 loaded and ran
  at the wrong temperature with no error. `frink_models::attn_temperature`
  is one value, one accessor and one helper on the three host bodies,
  with the fused Metal launches fenced off through the predicate the
  other host-only facts already share, and the census measured before
  it was written: three graphs of 140 build the input, and the other
  two (`llama4`, `deepseek2` / `mistral4`) are on other engines. Five
  libllama-golden fixtures: plain, the temperature stepping twice
  inside the prompt, the floor from `context_length` when the YaRN key
  is absent (byte-identical upstream, measured), and two YaRN files.
  KL 5.14e-15 to 9.16e-15. 48 audited, 9 refusing.

### Fixed

- **`expert_weights_scale` and `expert_weights_norm` were honoured for
  EVERY architecture; llama.cpp reads the two keys in twenty
  per-architecture loaders and nowhere else.** Everywhere else the
  graph passes a literal into `build_moe_ffn` and the key is dead
  metadata. Found by `mimo2`'s fixture, which declares
  `expert_weights_scale = 2.5` that `mimo2.cpp` never reads: libllama's
  golden is unscaled and frink was 2e-3 of KL away until the loader's
  `EXPERT_WEIGHTS_SCALE_READERS` / `EXPERT_WEIGHTS_NORM_READERS` (eight
  and seven on the generic path, measured) gated the keys on their
  readers. No real export of a non-reader writes either key, so no
  published checkpoint changes; a hand-written file would have. In the
  same measurement, `GATING_LITERAL_ARCHITECTURES` records the one
  generic-path graph that passes a SIGMOID literal (`mimo2.cpp:227`),
  so a file's `expert_gating_func` cannot turn it.
- **YaRN's magnitude term was not applied for ANY architecture on the
  generic path.** `llama-context.cpp:196-231` multiplies
  `rope.scaling.attn_factor` by `get_mscale(factor, 1) /
  get_mscale(factor, yarn_log_multiplier)` -- `1 + 0.1 ln factor` with
  no multiplier -- and frink's `rope_attn_factor` carried the key
  alone, so every YaRN checkpoint (`*-128K` Qwen3 exports, every
  Ministral-3) was roped at the right frequencies and the wrong
  magnitude, with attention logits low by `(1 + 0.1 ln factor)^2`:
  1.30x at factor 4. Found reading `mistral3.cpp:9` for
  `rope.scaling.yarn_log_multiplier`, whose only job is to adjust a
  term frink turned out not to have. `frink_models::yarn_magnitude`
  folds it into the field the CPU helper and the Metal `mscale`
  uniform already read; two fixtures at factor 4 match libllama with
  and without the multiplier (KL 9.14e-15, 3.45e-15). Only `mistral3`
  reads the multiplier on the generic path (measured), so it stays
  dead metadata everywhere else, as upstream.
- **The MLA engine (`deepseek2` / `mistral4`) silently dropped
  Mistral-Large-3's attention temperature.** `deepseek2.cpp:46-47`
  reads `attention.temperature_scale` and `attention.temperature_length`
  and the graph applies them; the MLA loader read neither. It refuses
  a nonzero scale by name now, from a fixture that carries both keys,
  rather than implementing a multiply that engine has no golden to
  check.
- **LoRA adapters, llama.cpp's `--lora` / `--lora-scaled`,
  `GET`/`POST /lora-adapters` and the per-request `lora` field.** An
  adapter GGUF (the file `convert_lora_to_gguf.py` writes) is applied
  as `build_lora_mm` applies it, `W x + scale * alpha / rank * B (A x)`
  on every projection it names, `token_embd` and `output` included,
  with two adapters on one weight summing. The delta is a decoration
  on `WeightMatrix` itself (`WeightMatrix::Adapted`,
  `frink-core/src/weight_matrix/lora.rs`), so the CPU row body, the
  batched host bodies and the per-matrix Metal and CUDA launches serve
  it through the one method they already call; the fused Metal stacks
  cannot see it and are fenced off for the whole model through the
  predicate they share (`metal_can_serve_model`), so an adapted model
  on Metal runs on the per-matrix path with the same tokens as CPU.
  Checked against libllama loaded with the same adapter: KL at or
  under 5.0e-13 on a fixture whose adapters were converted by
  upstream's own script, and 5.2e-4 on Llama-3.2-1B-Instruct Q8_0
  with a rank-8 adapter (base floor 1.9e-4; the adapter moves the
  distribution by 1.5e-1); scale 0 is byte-identical to no adapter,
  as it is upstream. Refused by name rather than approximated: an
  adapter for another architecture, a tensor the base lacks or does
  not fit (`llama-adapter.cpp`'s three checks), a routed-expert
  target (`build_lora_mm_id`), an activated LoRA, the embedding pair
  on a tied output head (libllama aborts in `ggml_mul_mat` on it,
  measured), and the dedicated engines. The server's scales are one
  atomic per adapter read at apply time; a `POST` or a per-request
  override runs exclusively against the generations in flight and the
  response cache keys on the scales a generation ran under.

## [0.21.0] - 2026-09-11

### Fixed

- **The Metal benchmark ledger booked the lm_head's GPU time as host
  time.** #149's "host = wall minus GPU" used the GPU time of ONE
  command buffer per token; a sampled decode token has two, and the
  lm_head's had no timing tag, so 1.2 ms (Llama-3.2-1B) to 2.8 ms
  (Gemma-2-2B) of GPU work read as a 26-29% host share that did not
  exist. `FRINK_METAL_GPU_TIMING=1` clocks encode, GPU and submit
  latency for every submission from one clock, and a submission cannot
  be timed with a phase left out. Measured encode is 2-3% of wall, so
  the argument-packing lever the issue named was retired unbuilt;
  the correction moved the worst Metal row from "host" to "kernel".
- **`/v1/rerank` scores from the published `ms-marco-MiniLM-L6-v2` GGUF
  were fifty times too small.** llama.cpp's converter drops
  `pooler.dense.*` for every BERT, so the file scores `classifier(cls)`
  where HuggingFace scores `classifier(tanh(pooler(cls)))`; orderings
  were right and the scale was not, which is why a threshold copied from
  another engine never fired. `frink splice-pooler -m in.gguf
  --safetensors model.safetensors -o out.gguf` writes the pooler back
  under llama.cpp's own tensor names (llama-server loads the result and
  applies it too), tied to the checkpoint by the classifier both files
  hold rather than by a name the published file gets wrong. Seventeen
  pairs within 0.051 of HuggingFace afterwards, orderings identical.
- **The GLM, MLA and hybrid dedicated loaders would have run a
  checkpoint's MTP block as one more decoder layer.** `glm4moe`,
  `glm-dsa`, `glm4`, `deepseek2`, `qwen3next`, `qwen35` and `qwen35moe`
  all subtract `nextn_predict_layers` from `block_count` in llama.cpp,
  and their converters append the block INSIDE `block_count`
  (`conversion/glm.py:99`, `deepseek.py:457`); the three loaders read
  `block_count` verbatim and no gate stood in front of them, so a real
  GLM-4.5 or DeepSeek-V3 export would have loaded, run its NextN block
  as a 47th or 62nd layer, and left the `nextn.*` tensors silently
  unread. All four dedicated loaders take their layer count from
  `frink_models::mtp_blocks::trunk_layers` now; the MLA loader has a
  trunk-only fixture that fails without it. Not observed on a
  checkpoint: found by reading the seventeen graphs that read the key
  against the loaders that own them.
- **A reasoning model that ran out of `max_tokens` inside its thought
  showed thinking and then nothing.** Studio sent `max_tokens: 512` on
  every request, DeepSeek-R1-Distill spends about 900 tokens thinking
  on an ordinary question, the server correctly returned `finish_reason:
  "length"` with empty content, and the UI rendered that as silence.
  The default is now no cap (the context is the limit, llama.cpp's
  `n_predict: -1`), a saved 512 from the old default is migrated away,
  a `length` finish is shown as a cut-off with the token count, and a
  **Continue** button carries on from where it stopped.
- **The conversation store dropped a reasoning model's chain of
  thought.** An answer that was entirely `reasoning_content` persisted
  as `content: ""` and reloaded as an empty turn. The store keeps
  `reasoning_content` beside `content`; records written before the
  field read back unchanged.
- **A leading-dense MoE file that omits `expert_shared_count` loaded
  with its shared experts unread.** The inference probed `blk.0` for a
  `_shexp` tensor, and layer 0 of such a model is dense. `laguna.cpp:20`
  assigns the count before reading a key its converter never writes,
  so a real Laguna export would have run without its REQUIRED shared
  expert on every MoE layer. The probe is the first MoE layer now.
- `afmoe` scales its embeddings by `sqrt(n_embd)` from arithmetic, the
  only non-Gemma graph that does (measured over all 140); the Gemma
  family match in the loader is a table with two rows now.

### Added

- **Every one of the 16 comparable Metal `tg128` rows is now faster
  than llama.cpp** (gap 0.60x-0.96x; prefill 0.99x-1.09x), re-measured
  on a quiet host with `frink 0.20.0` receipts. Gemma-2-2B decode went
  from 1.11x to 0.94x on three kernel rewrites none of which is
  Gemma-specific: RoPE (one thread per rotary pair, one templated
  NORM/NEOX kernel where there were four sources; 61.6 to 3.4 us),
  RMSNorm (float4 loads, at most two loop trips; 14.2 to 4.7 us),
  FA-vec decode at d=128/256 (compile-time tile loops so K and V loads
  overlap; 38.9 to 17.6 us with the softcap), and the final logit
  softcap moved off the host into the lm_head's command buffer as an
  epilogue (0.65 ms of scalar `tanh` per Gemma-2 token, gone).
  `FRINK_METAL_KERNEL_TIMING=1` attributes a token's GPU time per
  dispatch kind, which is how the three were found: the matvecs, 80% of
  the stack, were already at parity. `frink verify` token-identical and
  `frink parity` unchanged on four models. Closes #149.
- **The Studio Thinking block times the thought.** A live `Thinking for
  12 seconds` while the model reasons, collapsing to `Thought for 15
  seconds` (`1 min 20 s`, `1 h 5 min`) once the answer begins, one click
  away; a thought cut off with no answer stays open under the Continue
  banner and a continuation keeps counting. The time is the wall-clock
  between the first `reasoning_content` delta and the first `content`
  delta, persisted as `reasoning_ms` beside `reasoning_content`; older
  records load and show their thought with no time.
- **`grok` and `dbrx` are audited**, 37 to 39, each by extending a seam
  from the day before by one column. Grok-1 on the MiniCPM defaults
  hook: `grok.cpp:5-12` seeds seven hyper-parameters before the file
  may override them, `logit_scale` is a multiply there and
  `attention.output_scale` is "pre-scale Q, then softcap", so it
  resolves into slots that existed; two of the seven are read by
  llama.cpp and applied nowhere (measured), and frink neither applies
  nor refuses them. DBRX on `NormOp::LayerNorm` (weight, no bias, the
  variant OLMo-1 deliberately left unwritten until a caller arrived),
  a REQUIRED `attention.clamp_kqv` (the three QKV-bias loops collapsed
  onto `decoder/qkv_bias.rs` first, so the clamp is one line rather
  than three), and `norm_sites.rs`, one table for which tensor feeds
  which norm site, because `blk.N.attn_output_norm` is DBRX's pre-FFN
  norm and Grok's post-attention norm. The clamp closed OLMo-1's
  `clip_qkv` checkpoints with it. KL 4.7e-10 / 1.6e-10 (Grok, at the
  GeGLU f16-table tolerance, measured), 3.4e-12 (DBRX). Grok-2's
  parallel dense FFN stays refused by name from a fixture that has it.
- **`arcee`, `deci` and `openelm` are audited**, 39 to 42. `arcee` is
  the ungated ReLU-squared FFN, spelled as `GluAct::Reglu` with the gate
  aliased to the up matrix rather than a fourth expert shape; on the
  way, six Metal launch sites that derived `gelu = !is_swiglu()` (a
  third activation would have run as GELU on all of them) now refuse on
  `None` from one function. `deci` and `openelm` are one seam,
  `layer_shapes.rs`: llama.cpp reads `head_count`, `head_count_kv` and
  `feed_forward_length` as scalar-or-array for every architecture and
  frink carried scalars; all 140 graphs were scanned for which honour
  a per-layer value before a line was written, and the table records
  each. `AttnShape::{Gqa, Linear, Absent}` is an enum so an
  attention-less layer cannot be a zero count a loop accepts;
  `ModelConfig::new_kv_caches` replaced ninety hand-written
  `KvCache::new(config.n_kv_heads, ..)` sites and `KvCache::push`
  asserts the width. KL 2.27e-14, 1.44e-13, 7.29e-13, 1.28e-13. `plm`
  did NOT close with `arcee`: its verdict had been read from one file,
  and the diff is 150 lines of MLA attention.
- **`apertus` and `step35` are audited, on ONE seam with TWO
  activation bodies.** An FFN activation whose parameters vary by
  layer had no home: `FfnActivation` was a unit enum and every FFN
  body converted the model-wide value to a `GluAct` without knowing
  which layer it ran. `apertus.cpp:6-9` reads xIELU's `xielu.alpha_n` /
  `.alpha_p` / `.beta` / `.eps` as `n_layer`-long arrays (or a scalar
  broadcast) and `:132-138` hands layer `il`'s four to `ggml_xielu`;
  `step35.cpp:28-29` reads `swiglu_clamp_exp` / `_shexp` the same way
  and llama.cpp's generic `build_moe_ffn` / `build_ffn` clamp SwiGLU by
  layer `il`'s entry, the routed experts from one array and the shared
  experts AND the dense layers from the other. `frink_models::
  act_layers` reads both families as `get_key_or_arr` does,
  `FfnActivation::Xielu` / `::SwigluClamped` carry their tables,
  `frink_moe::GluAct` gained the two bodies (and lost `gate_fn`, a
  gate-only signature xIELU cannot fit), and `ModelConfig::
  layer_ffn_acts(il)` answers a `routed` / `dense` pair at every FFN
  body; no fused Metal kernel spells either, and both refuse through
  the predicate the launches share. Step-3.5's other blocker, a rotary
  width halved on the full layers with no key (`step35.cpp:9`), is
  `ModelConfig::rope_dim_swa` -- the two-valued `n_rot(il)` llama.cpp
  already had -- handed out per layer by `layer_rope`, which also
  SERVES a `rope.dimension_count_swa` differing from the full width
  (Laguna-XS.2's shape) where it used to refuse it; the two `_swa`
  head-width keys stay refused. Five libllama-golden fixtures: apertus
  KL 4.91e-14 (arrays) and 5.06e-14 (the scalar spelling llama.cpp
  broadcasts); step35 KL 1.59e-13 (clamped), 2.59e-13 (neither key),
  1.59e-13 (a NextN block inside `block_count`); the Laguna-XS.2
  rotary-width fixture 7.29e-14. Building them found `apertus.cpp:93,96`
  pass `NULL` for the QK-norm biases `:50,52` create, so a file
  carrying them is served with them ignored, as libllama serves it
  (measured byte-identical; `frink_models::unread_tensors`). 47
  architectures audited, 10 refuse, 9 of them NEW CODE.
- **`mellum` is audited, and every real EXAONE-4 32B, EXAONE-MoE and
  Olmo-3 export loads.** `{arch}.attention.sliding_window_pattern` as a
  per-layer bool ARRAY was refused for every architecture; llama.cpp
  reads it through `get_key_or_arr`, which for fifteen graphs
  (`exaone4`, `exaone-moe`, `olmo2`, ...) IGNORES the array and keeps
  the seeded period, for `mimo2` / `step35` / `gemma4` honours it and
  broadcasts a scalar as a bool, and for `mellum` / `cohere2moe` tries
  the scalar then the array. `frink_models::swa_layers` carries the
  three modes as one table and one enum (`All`, `Period`, `PerLayer`)
  behind `ModelConfig::layer_sliding_window(il)`, which every backend
  already asked per layer. Fixtures with the EXAONE array agreeing with
  and INVERTED against the period measure that libllama's logits do not
  move (KL 1.43e-14 both), and a Mellum whose array disagrees with the
  seed on two layers is honoured (KL 1.02e-14); a Mellum with a window
  AND a RoPE scaling, which every real Mellum2 is, stays refused by
  name. 45 architectures audited, 12 refuse, 11 of them NEW CODE.
- **NextN / MTP blocks are skipped, as llama.cpp skips them.**
  `nextn_predict_layers` was refused for every architecture on any
  nonzero value. `frink_models::mtp_blocks` subtracts the blocks from
  `block_count` for the seventeen graphs that read the key (measured),
  keeps refusing it elsewhere, marks the skipped tensors deliberately
  unread so the consumption gate still sees a missing term, and hands
  `block_count` rather than the trunk to the two things llama.cpp
  decides before reading the key (`exaone4.cpp:4`'s 64-layer gate, the
  per-layer shape array lengths). K-EXAONE's shape, one block after the
  trunk, has a fixture (KL 1.09e-14). `mimo2` and `step35` verdicts
  now lead with what is left: a V head width differing from K's, and
  per-layer SwiGLU clamp arrays with a half-width rotary.
- `continue_final_message` on `/v1/chat/completions`, llama.cpp's field
  and value set (`true`, `"reasoning_content"`, `"content"`): the
  trailing assistant message renders as a turn still being written, its
  thought re-opened in the family's own markers, so the model continues
  rather than starting over. **Default on, as llama.cpp's server**: a
  trailing assistant message is continued unless the request says
  `false` or the server was started with `--no-prefill-assistant`
  (llama.cpp's flag). `/v1/messages` and `/v1/responses` render through
  the same function, so the three routes hold one default rather than
  three literals. The channel-grammar families and a content
  continuation for an always-open family are 501 by name.
- `reasoning_budget_tokens` / `thinking_budget_tokens`, llama.cpp's
  sampler-level thinking budget (`common/reasoning-budget.cpp`), on
  `/v1/chat/completions`, `/v1/responses` and, as `thinking.budget_tokens`,
  `/v1/messages`; `--reasoning-budget N` is the server default. After N
  tokens of thought the closing tag is forced one token per step, so the
  answer still arrives with `finish_reason: "stop"`; `0` closes the
  block the moment it opens; `-1` is unrestricted. Measured
  token-for-token against llama.cpp master on DeepSeek-R1-Distill at
  temperature 0. Studio's sampling panel carries the field. Replaces the
  501 that refused the field by name.
- `reasoning_budget_tokens` / `thinking_budget_tokens` are refused by
  name (501) except `-1`, rather than silently dropped. llama.cpp
  enforces the budget in its sampler; frink has no such sampler yet.
- **`afmoe` and `laguna` run with evidence**, 42 to 44, on one seam:
  the learned attention output gate (`attn_gate.rs`). llama.cpp's three
  gating graphs were read side by side and are one op with two free
  parameters, the activation (sigmoid / softplus) and the width (per
  channel / per head, read off the tensor), so the type has two axes
  and a table. Three libllama-golden fixtures, KL 7.03e-13, 1.51e-13,
  9.57e-14. `step35`, the third graph, keeps its clamp arrays and window
  array and says the gate is done.
- Attention sinks are a tensor-presence fact (`AttnWeights::sinks`)
  rather than a gpt-oss name check: four llama.cpp graphs pass the
  tensor into the one `build_attn_mha`. gpt-oss still requires it and
  the fused Metal launches still refuse a layer that has one, by the
  tensor. `mimo2` does not close on it, because every real export
  carries MTP blocks and a per-layer window array.
- Every fused Metal attention launch takes its view of a layer's
  weights from ONE exhaustive destructure of `AttnWeights`, so a field
  added there does not compile until the Metal side says whether the
  kernels serve it.
- A sliding-window geometry the full-attention layers do not share --
  `rope.dimension_count_swa`, `attention.key_length_swa`,
  `attention.value_length_swa` -- is refused by name for every
  architecture (`swa_geometry.rs`); it loaded and was ignored before.
  The Olmo-3 "window plus scaling" refusal is one table for `olmo2`,
  `mellum` and `laguna` rather than one `if`.

## [0.20.0] - 2026-09-11

### Fixed

- **The tokenizer disagreed with llama.cpp on text that mentions special
  tokens** (#198). Silent-wrong-answer class. Two bugs, not one. A
  heuristic added for one checkpoint's `<|im_end|>` promoted ANY
  angle-bracket-shaped vocabulary entry to special, sweeping in `<s>`,
  `</s>`, `<unk>` and `<?>`; in Qwen2.5's file `<s>` is a plain token
  and llama.cpp never treats it as special under any setting. Removed.
  And llama.cpp's common tokenize path defaults to NOT parsing special
  tokens in text, while frink behaved as if it always did. Every
  `encode` now takes an explicit `SpecialTokens::{AsText, Parse}`, so a
  caller cannot avoid choosing, and each caller sits where llama.cpp's
  own source puts it, cited line by line. The oracle was strengthened
  first: the golden dumper writes every case under both settings, two
  new cases contain markers as prose, and they were confirmed RED on
  main before the fix. After it, all 20 local checkpoints match a
  current libllama across 21 cases and both settings.

- **Metal decode was thread-affine, and the pool gate is now relaxed
  for it** (#184, closing #166). A thread-local configuration flag was
  read on whichever thread ran the step. It is carried across the pool
  explicitly now: `Carry` destructures itself exhaustively with no `..`,
  so a setting added later and not carried fails to compile. CUDA and
  Vulkan still decline, stated as a verdict with the reason.

- **Evicting behind a sliding window leaked pool blocks** (#189). The
  shrink made `push` compare rows against a capacity that had moved, so
  a pool-backed cache drew a fresh block every `slack + 1` tokens forever
  and exhausted a pool where `push` is documented infallible. Reachable
  with `FRINK_KV_POOL_BLOCKS` and `FRINK_KV_WINDOW` together; the
  existing pool test never reached the shrink.

- **Gemma 4 tool calls fell through to the Llama 3 parser** (#190).
  Format inference tested the literal string `gemma4` while the
  checkpoint calls itself `Gemma-4-E2B-It`, so the arm had NEVER fired.
  Widened, with the earlier Gemmas asserted still not to match.

- **The Gemma family was exempted from four scaling keys it does not
  read** (#186), so a hand-written `gemma3.residual_scale` would have
  loaded and been ignored. Found by deriving the refusal list from the
  implementation table instead of restating it beside it.

- **`nextn_predict_layers` was refused nowhere** (#193). MTP blocks sit
  inside `block_count` and llama.cpp skips them, so a real EXAONE-MoE
  export with an MTP head would have run its speculative head as two
  more decoder layers. Gated on the value, since the converter writes
  `0` for sizes with no head.

- **Swapping the model through `POST /admin/models/load` could leave
  generation fluent and wrong** (#180). Silent-wrong-answer class, so
  read it twice. Two Metal caches map `(host pointer, host length)` to
  an uploaded `MTLBuffer`, and an address is not an identity: the
  outgoing model's allocations are freed with it and the incoming
  model's land on the same addresses. `resident_weight_buffer` knew
  that and checked; `resident_f32_buffer`, seventy lines below it in the
  same file, did not, and what it caches are the RMSNorm gammas a
  `Decoder` owns. Measured, not assumed: instrumenting every hit to
  compare it against the host bytes reported **49 stale hits in a
  24-token decode** of Llama-3.2-1B-Q6_K loaded after
  Llama-3.2-1B-Q4_K_M. The MoE stack had a third cache in front of both,
  keyed on a bare pointer with no length at all. Every resident cache
  now goes through one lookup that will not serve an entry unless the
  entry can still prove it holds the caller's bytes, and the Studio
  model selector is that endpoint. The repack cache named as the likely
  cause in the issue was NOT it: the same swap sequence under
  `FRINK_METAL=0` answers identically on every pair.

### Added

- **Ten more architectures run with evidence**, 26 to 37, each with a
  libllama-golden fixture, and the two cheap triage classes are now
  EMPTY: nothing still refusing is one fixture or one match arm away.
  - `olmo2` and `exaone4`, one post-norm residual topology (#183)
  - `chatglm` and `qwen`, sharing the fused `attn_qkv.bias` arm; `qwen`
    also needed its FFN width halved, which the verdict never named
    (#185)
  - `granite`, `granitemoe` and `granite-moe`, on one implementation of
    the four scalar multipliers, with 18 hand-written residual adds in
    `decoder.rs` collapsed onto one function (#186)
  - `minicpm`, on the defaults hook that Granite made a field of the
    same table (#191)
  - `olmo`, on a non-parametric LayerNorm; its `clamp_kqv` stays a
    refusal because llama.cpp's logits move when the key is present
    (#191)
  - `exaone-moe`, `smollm3` and EXAONE-4 32B, on one per-layer RoPE
    gate that llama.cpp applies in six architectures from literals and
    never from a key (#193)
- **Three rows turned out not to be architectures**: `mistral`,
  `mixtral` and `yi`. libllama refuses all three strings and every real
  checkpoint declares `llama`. They now refuse by name and say to
  re-convert (#185).
- **Forced `tool_choice` on 10 of 11 wire formats**, up from 8. Two
  recorded refusals were wrong: MiniMax-M3's ambiguity is real when
  reading and absent when writing from a schema, and Gemma 4 needed a
  new shape rather than a new branch. Muse-Glimmer still refuses for a
  stated reason (#190, closing #29).
- **`frink imatrix`**, a port of `llama-imatrix`, and `frink quantize
  --imatrix`. Importance-weighted quantization is byte-identical to
  `llama-quantize --imatrix` on 311 of 311 tensors across five targets.
  The matrix file matches llama.cpp's in format, names and shapes, with
  values agreeing to the forward pass's precision (#195).
- **`frink batched-bench`**, a port of `llama-batched-bench`, on the
  same guards as `frink bench` rather than beside them; the host
  preflight and receipt envelope were extracted so both tools call one
  function. Four llama.cpp flags refuse by name through an exhaustive
  destructure (#197).
- **Server slot save and restore**, with an identity check llama.cpp's
  own slot file lacks: a digest over the checkpoint's sorted metadata,
  tensor directory and a sample of every tensor, plus layer geometry.
  Restore under a different quantisation refuses naming the checkpoint;
  under a different model, naming the model (#192).
- **`-b` and `-ub` batch flags** on the server, which exposed one number
  spelled as two independent environment variables at two readers; both
  names now live in one array both readers index. `-np` was already
  wired and the audit was stale, so `/metrics` now reports the scheduler
  configuration the worker was spawned with (#192).
- **Windowed models are priced by their window** (#189, on #61). The
  store already evicted behind `FRINK_KV_WINDOW`, including per-layer
  for alternating models; what was missing was that nothing spent the
  saving. `KvBudget` now carries a residency, so `--ctx-size auto`, the
  pre-load check and `inspect-plan` see it. Gemma-2-2B at 32k context:
  6.50 GiB to 4.06 GiB.
- **`/v1/tokenize` honours `parse_special`**, which was a 501 by name
  (#198).

### Changed

- **Frink Studio has a mark instead of two letters, and a palette with
  no brand hue** (#187). The logo is alpha-iron's body-centred cubic
  cell seen down its body diagonal, one outline, three spokes, one
  node; it reads at 16 pixels. The neutral ramp is zero-chroma and the
  only coloured tokens are the semantic states; a test fails if a
  non-semantic token gains colour or the two theme blocks drift. The
  send button is a circle, and the send glyph is one whose horizontal
  centre is verifiable.

### Documented

- `docs/MODELS.md`'s list of audited architectures had been severed in
  half by an inserted section and was three rows stale; it is rejoined
  and now verified against `AUDITED_GENERIC_GQA` in both directions
  (#188).
- Studio screenshots in the README and `ui/README.md`, captured from a
  real server, in the dark theme (#194, #196).
- `frink quantize --help` claimed only Q8_0 and Q4_K write; a test now
  walks every target against the long help (#195).

## [0.19.1] - 2026-09-10

Frink Studio only. No crate in the workspace changed, so an engine
built from 0.19.0 behaves identically.

### Changed

- **One model selector instead of three surfaces claiming the model.**
  The chat header switcher and a `Load` button on every row of the
  Models table posted the *same* request for the same server-wide
  effect: the server holds one checkpoint and `/v1/chat/completions` has
  no per-request override, so these were not different scopes. Models is
  now facts plus the one verb a picker cannot express, `Unload`, and the
  header keeps the picker. The rule comes from how this class of UI
  splits generally: a management screen installs, removes and reports,
  while a picker beside the conversation selects.
- **The status control at the bottom of the sidebar reads as status.**
  It was rendering the loaded model id under a chevron, which made a
  health indicator look like a fourth model selector. It now shows the
  server state and version, with the model id, capabilities and
  last-request age one click into its popover.
- **The base URL is a new chat, and a conversation has its own URL.**
  Entry previously ended in an unconditional "reopen the newest
  conversation", on every path and after any elapsed time. `/ui/chat` is
  now empty and `/ui/chat/<id>` is that conversation, with the id
  stamped in by the first message.
- **Returning after 30 minutes away starts fresh** and offers the
  previous conversation back. "Away" is measured only while the document
  is visible and is stored per tab, so a reload of an old tab reads as
  away while a deep link into a new tab is simply honoured. It never
  fires over a running generation or a half-typed message.

  Worth recording that the research contradicted this one: no product
  surveyed implements a staleness rule, and the advice was not to invent
  one. It is here because it was asked for, which is why it is narrow,
  announced, and undoable rather than silent.

### Fixed

- The staleness rule **could never fire**: the visibility heartbeat
  stamped the tab awake from its mount effect while the entry check read
  that stamp from inside a promise, so the evidence was always already
  overwritten.
- Correcting the URL **re-loaded the conversation the rule had just
  declined**, because a route correction is a state update and the
  effect ran again on the old id, printing its banner over a resurrected
  transcript.

### Known issue

`POST /admin/models/load` can leave generation producing garbage until
the server is restarted, and the Studio model selector is that endpoint
([#180](https://github.com/antonellof/frink/issues/180)). Present in
0.19.0 and not fixed here. Deterministic, and a fresh start on the same
checkpoint is correct, so restarting the server clears it.

## [0.19.0] - 2026-09-10

### Fixed

- **Metal greedy decoding returned the wrong token in the default
  configuration.** This is the silent-wrong-answer kind, so read it
  twice. Metal has two paths for the final `lm_head` step: a fused GPU
  fold that argmaxes on device, and a host path that samples on the CPU.
  **The fold argmaxes the RAW logits; the host path applies the
  repetition penalties first**, and `--repeat-penalty` defaults to 1.1
  here rather than llama.cpp's 1.0. So the fast path answered a question
  nobody asked. Proven by checksum: at 1.1 the folded completion was
  bit-identical to the completion at 1.0, which is what "the penalty
  never ran" looks like, while the unfolded completion matched the CPU
  reference exactly.

  The cause was **one predicate answering two questions**.
  `greedy_equals_argmax` was called both after the penalties had been
  applied, where excluding them is correct, and by Metal before anything
  had been applied, where it is not. It is now split in two, each
  derived from one exhaustive match over the sampler chain and one
  exhaustive destructure of the parameters with no `..`, and the old
  name is deleted so every call site had to choose. A sampler field
  added later fails to compile until it is classified.

  The fold is refused when a penalty is live rather than the penalties
  being reimplemented in a Metal kernel, deliberately: a second
  implementation that must agree with the host about sign convention,
  the once-per-candidate rule and the window is this repo's dominant
  defect shape, and putting it inside the fix for that shape is how it
  recurs (#170, #172).

- **Two same-length activations could alias on Metal, across requests.**
  The residency cache matched on length alone. `cpu-cuda-parity.md`
  recorded that as safe because "exactly one site sets it": one site
  sets it and **three** consume it, each routinely handed a same-length
  activation that is not the published one. The published value was a
  raw buffer pointer that escaped the mutex protecting it, so two
  concurrent `frink-server` requests could have one answer the other's
  `lm_head`. Live, not latent. Publication now lives inside the guarded
  scratch, keyed on the host address and length of the exact buffer
  returned, and drops on any borrow (#171).

- **Metal decode was thread-affine and did not say so.** Running a
  forward on a different thread changed its output. The stated cause was
  the resident activation cache and that was wrong: disabling the reuse
  changes nothing, because the dense stack downloads with an exact copy.
  The cause was `GREEDY_ARGMAX`, a thread-local *configuration* flag set
  on the main thread and read on whichever thread ran the step, so a
  worker read the default and silently took the other `lm_head` path. It
  is now a three-state type with capture and adopt, since the two
  spellings of "false" are not the same claim (#166, #171).

### Changed

- **CPU decode enters the thread pool once per forward instead of about
  150 times.** Rayon's `join` has two arms: from a rayon worker it runs
  inline on a spin latch with no syscall, and from any other thread it
  injects the job and blocks on a mutex and condvar. Every forward was
  driven from a thread rayon did not own, at roughly five regions per
  layer. A profile put **74% of the token** in `__psynch_cvwait` on the
  driving thread, against 6.6% of samples in the actual matvec kernel.
  Interleaved within-process ratios: **135M +29%, 3B +9%, 8B +3%**,
  prefill flat (#128, #167).

  Note what this corrects. #128 had computed scheduling at 6.7% of a
  token and ruled it out. The arithmetic was right and **the denominator
  was stale**, taken against a 17 ms token before the repack fix in
  0.18.0 shrank it to about 5 ms. The ruled-out cause was the real one.

- **Every engine gets that, not just the generic decoder.** The five
  dedicated engines share the `Engine` trait, so the wrapper is written
  once as that trait's provided body and an engine supplies only its
  inner worker. Cold regions per decode step: Gemma-4 **100 to 1**, the
  BERT encoder **72 to 1**, Kimi and GLM-5.2 30 to 1, DeepSeek-V4 16 to
  1. A structural test refuses any engine that overrides the promoted
  entry point, so the seam cannot be bypassed silently (#169).

### Documented

- `benchmarks/RESULTS.md` is now the generated table and nothing else,
  291 lines to 81, with each model's prefill and decode on **one row**
  rather than ten rows apart. Nothing was re-benchmarked: `--render`
  reads the committed receipts, and the sorted multiset of every gap
  cell is identical before and after. The prose moved to
  `benchmarks/HISTORY.md` rather than being deleted, because the
  aarch64 rows and the before/after studies are measurements a generator
  cannot reproduce (#175).
- The 8.2x SmolLM2-135M row is marked **stale** rather than edited. It
  predates both the 0.18.0 repack fix and #167; on an M2 Pro it now
  reads about 1.9x. That is a different machine, so it is recorded as
  evidence the gap shrank rather than as a replacement number, and the
  row still needs a quiet Cortex-A725 (#168).
- `frink bench` does not use the greedy fold, so #172 cannot move the
  published Metal rows. Written down because it looks like it should
  (#173), along with a correction: the fold has **two** callers, not
  one, and the conclusion rests on neither being on the bench path
  (#174).
- **An inverted quant claim is corrected.** `body_quant`'s doc used
  `Llama-3.2-1B-Instruct-IQ4_XS.gguf` to teach that a filename is not a
  quantization, and said the file holds 96 `IQ4_NL` tensors and no
  IQ4_XS. The count was right and the type was backwards: it holds 96
  IQ4_XS, 16 Q5_K, one Q6_K and zero IQ4_NL. That inversion crosses the
  line that decides a verdict, because ggml declares `vec_dot_type =
  Q8_K` for IQ4_XS and `Q8_0` for IQ4_NL, so the comment described a
  file whose DRIFT would be unexplained while the real file's DRIFT is
  the expected case. The tool's verdict was always right; only the
  explanation was wrong. A new test pins the two look-alike neighbours
  to their ggml facts, because the existing one walked whatever the
  lists happened to contain and stayed green under the inversion (#176).
- The file-size table in `CLAUDE.md` was re-measured. One of five files
  shrank, so the rule still lost on balance, and the real wins left the
  table entirely: `repack.rs` 6446 lines to a directory of ten,
  `sampling.rs` 1569 to 894, `mul_mm.rs` to 865. Every one of those
  splits happened because somebody was about to add to the file and
  split it first (#165).

## [0.18.0] - 2026-09-09

### Added

- **The four missing samplers**, so the chain is llama.cpp's full nine
  steps in upstream's order: `dry`, `xtc`, `typ_p` and `top_n_sigma`
  join `penalties`, `top_k`, `top_p`, `min_p` and `temperature`. Golden
  values were read out of `libllama` rather than reasoned about. Every
  new step is a no-op at its neutral value, so a default run is
  unchanged. `mirostat` and `infill` remain refused by name, and the
  reason mirostat is refused is written down: upstream *replaces* the
  chain with it and it carries per-sequence state frink has nowhere to
  put (#160).
- **`frink gguf-split`**, a port of `llama-gguf-split`: split by tensor
  count or by size, merge, `--dry-run`, the same shard names and the
  same `split.*` metadata keys. Cross-checked against the real tool,
  which produced 6 of 6 shards of identical size, and each tool merges
  the other's output (#154).
- **Three more architectures run with evidence**: `gemma`,
  `hunyuan-dense` and `ernie4_5-moe` at step 1, each with a
  libllama-golden fixture. Audited 23 to 26, unaudited refusals 34 to
  31, and **the fixture-away class is now empty**: every row that needed
  only evidence has it, so everything left needs code (#161).
- **`frink quantize` writes Q5_K_M and Q6_K**, byte-identically (#162).
- **CUDA gains Q2_K, Q3_K, IQ4_NL, IQ4_XS and MXFP4**, each with both a
  matvec and a GEMM, since landing half of a kind is forbidden. Verified
  on the host across 11 kinds, 33 shapes and 75,042 positions with zero
  mismatches. **None has run on a GPU** (#157).
- **AVX2 GEMMs for all five interleaved repack kinds on x86**, with one
  per-workload dispatch rule shared by ten call sites. Verified by
  execution on real AVX2 silicon, not emulation, and **not yet
  benchmarked** (#159).

### Fixed

- **Q4_K quantization was not byte-identical, and the documented reason
  it "could never be" was wrong.** llama.cpp's `sumlx += w*x[i]*l` is
  contracted by its compiler into a single fused multiply-add; Rust does
  not contract, so the strict transcription that shipped was the defect.
  One unit in the last place flips a comparison and rewrites a whole
  super-block, which is why 1.15% of super-blocks differed rather than a
  rounding-sized fraction. Spelling the fusion as `mul_add` takes Q4_K,
  Q5_K and Q6_K to **zero differing super-blocks across all 147 tensors**
  of a real model (#162).
- **The int-dot matvec repacked every weight matrix on every call.** It
  passed a hand-written "uncacheable" identity where every other matvec
  passed a real cache key, so the interleaved layout was rebuilt and
  copied per token. It was 89% to 90% of decode work on Q8_0 and Q4_0
  models. This also corrects the premise of #128: the cost is
  proportional to gate and up projection bytes rather than fixed, and
  fires only on those two formats (#155).
- **`FRINK_CUDA=0` did not mean CPU.** The matvec launcher never
  honoured the disable flag, on the strength of a comment claiming CUDA
  needed no guard because launchers return an error with no device.
  That is true of Metal and false of CUDA, where the binding panics, so
  any quantized matvec on a CUDA build without a driver aborted the
  process (#157).
- **The CUDA host-check harness had silently stopped compiling** when
  the `float4` inner loop landed, so it verified nothing while still
  exiting green-adjacent. It now iterates the kind table rather than a
  hand-kept list (#157).
- **`frink gguf-split` was unreachable**: the CLI module existed but
  was never registered, so the subcommand would have fallen through to
  an implicit `frink run` and started generating text (#154).
- Three pre-existing test races on a process-global override, which
  passed only because the two halves of the int-dot tier used to move
  together (#159).

### Changed

- **The CPU scheduler is chosen by work size**, not by
  `FRINK_CPU_POOL`. One predicate decides per operation and the
  environment variable is now an A/B override. The crossover constant is
  **bracketed by the published measurements rather than swept**, and no
  quiet-host before-and-after has been run, so this is not yet a
  performance claim (#155).
- **The repack cache has a derived byte budget with eviction.** The fix
  above retains the packed copy, which cost +527 MB at 1.1B on Q8_0 and
  would scale per expert on a mixture-of-experts model. The budget is
  available memory minus a shared headroom constant minus committed
  expert bytes, then a quarter share, so it spends the same pool as
  `expert_store` rather than opening a second one. Zero disables the
  cache and reproduces the previous behaviour exactly (#158).
- **Metal encodes less per token**: 13% fewer dispatches and 9% fewer
  barriers, by fusing RoPE for Q and K, folding the K and V cache append
  into one grid, and deleting a barrier that guarded zero work on models
  without QKV bias or QK-norm (#156).

### Measured

- **The Metal suite was re-measured on a quiet M2 Pro** and the stale
  0.13.3 rows retired. Prefill spans **1.01× to 1.10×** and decode
  **0.64× to 1.11×**, with **12 of 14 comparable decode rows faster than
  llama.cpp**. MoE decode on OLMoE moved from ~1.41× to **0.96×**.
  Gemma-2-2B at 1.11× is the worst row, confirming the 1.12× that the
  concurrent-encode work predicted. Mistral-7B leaves the table because
  `--fit-host` refuses it at ~10 GiB needed against 11.2 GiB free, and a
  run from swap measures the swap (#163).

### Retired hypotheses

Both of these were the stated cause of an open issue, and both are now
disproven by measurement rather than argument.

- **Metal host cost is not dispatch count.** Removing 11.5% of encode
  operations bought **2.3%** of host time, and barriers were already
  hazard-driven rather than per-operation. What remains is per-dispatch
  argument binding: roughly 2400 encoder calls per token against 418
  dispatches and barriers combined (#149, #156).
- **The CPU per-token cost is not fixed.** See the repack fix above
  (#128, #155).

## [0.17.1] - 2026-09-04 

### Fixed

- **A character split across two tokens was destroyed.** The decode
  loop resolved UTF-8 one token at a time, so any character whose
  encoding spanned a token boundary became two U+FFFD before a caller
  saw the bytes. A DeepSeek answer ending in an emoji rendered as
  `today? \u{fffd}\u{fffd}`; the same applies to CJK text and every
  byte-fallback token. Both the streamed and the buffered paths, and
  each batched row now buffers its own tail (#124).

### Documented

- `FRINK_CPU_POOL` is measured rather than "unmeasured": on a quiet
  20-core aarch64 host the persistent pool is **+123% at 3B and +87% at
  8B**, which takes decode past llama.cpp (23.14 vs 17.86, 12.41 vs
  9.06). It stays opt-in because at 135M it is 37% slower,
  reproducibly and on quiet hosts (#27).
- `benchmarks/RESULTS.md` gains a second host and three caveats the
  single-laptop table could not show: prefill on server aarch64 is
  ~3x FASTER than llama.cpp; the published `1.41x to 5.06x` CPU range
  is aarch64-only and x86 looks far worse (#127); and the `cpu` rows
  may include Metal, because `--n-gpu-layers 0` does not force CPU
  (#126).
- `benchmarks/README.md` records the discipline lesson that cost this
  session a day of numbers: **a load average cannot see one busy
  core.**

### Added

- The batch GEMM tests now run through the int-dot kernels they gate,
  under both `ForceIntDot` settings, plus sub-tile shapes that bypass
  the repack path entirely.

## [0.17.0] - 2026-09-04

### Added

- **Seven more architectures run with evidence**, each with a
  libllama-golden fixture: `internlm2`, `xverse`, `ernie4_5`,
  `baichuan`, `exaone`, `bailingmoe2` (Ling-2.0) and `plamo3`. The
  audited count moves 16 to 23; unaudited refusals 41 to 34.
- `frink perplexity` — the quality axis nothing in the repo measured.
- `frink quantize` writes **Q4_K_S and Q4_K_M**, with a sub-block
  probe for llama.cpp encoder parity. Byte-identity is documented as
  the wrong bar for a K-quant; perplexity is the bar it is held to.
- A caller-supplied **sampler order** is honoured, and the samplers
  frink lacks are refused by name rather than ignored.
- **Sliding-window KV eviction** (`FRINK_KV_WINDOW`, off by default):
  a windowed layer's CPU cache drops rows behind its window. Gemma-3-4B
  at 32k context falls from 9.13 GiB to 1.69 GiB.
- `frink parity` gained a repeatable `--dumper` and `--dump-logits`,
  so a verdict can be taken against more than one reference build.
- The rerank route runs the GGUF's **pooler** when the file carries one,
  and reports which scale a score is on.

### Fixed

- **The parity oracle's WRONG line was a property of the reference
  build, not of frink.** It is now measured per checkpoint as
  `max(KL_WRONG, spread)` against the *nearest* reference. Three tuned
  constants were deleted and none added; no threshold moved. With one
  reference, a Q8_K-dotted checkpoint gets no WRONG line at all rather
  than a guessed one.
- Phi-4 applied LongRoPE context **after** the decode load, so the
  parity run measured a model configured differently from the one that
  answered.
- Metal Q5_0 MoE prefill on Qwen1.5-MoE mixed quant planes.
- `chatglm` was triaged FIXTURE-AWAY; it needs the fused QKV bias, and
  the triage now says so.
- The KV budget takes residency from the store instead of restating the
  rule — the repo's dominant bug shape, removed at one more site.
- **A batched row reported token counts and no rates at all.**
  Continuous batching built its `Usage` without timings, so every rate
  and duration came back null — and batching is the default on Metal,
  so Frink Studio's tok/s and duration columns were blank for every
  answer a Mac produced (#116).
- **Frink Studio dropped `reasoning_content`.** The server streams a
  reasoning model's thinking correctly; the client read only `content`,
  so an R1 distill looked like a dead stream and an answer that spent
  its whole budget thinking rendered as an empty message under a stat
  line reporting 512 decoded tokens. Thinking is now shown collapsed
  above the answer, and still never replayed as context (#118).

## [0.16.0] - 2026-09-02

### Added

- `-hf user/repo:QUANT`, llama.cpp's one-command model fetch, and `-d`
  to load a draft model so speculative decoding runs on a real
  checkpoint pair.
- `frink quantize` writes Q8_0 (byte-identical to llama.cpp, 272/272
  tensors) and refuses every other target by name.
- A forced tool call in eight of eleven wire formats.
- A persistent CPU worker pool behind `FRINK_CPU_POOL`.
- The llama.cpp server flags a copied command line actually carries.

### Fixed

- **`/v1/rerank` shipped broken**: it could not load a reranker at all,
  and ranked the answering document last.
- **Sampling penalties never saw the prompt.** Five call sites gave four
  different answers about the penalty window; one type decides it now,
  and the HTTP API penalises what llama-server penalises.
- `max_tokens` from an HTTP body could reach
  `Vec::with_capacity(usize::MAX)` from a single unauthenticated POST.
- A partial answer had a spelling that reached the response cache.
- The cache key is built from an **exhaustive destructure** of
  `GenerationParams`, so a new field cannot be silently dropped.
- Gemma-3 sliding-window layers roped unscaled; Gemma 27B takes
  llama.cpp's attention scale; the KV budget priced a window cap no
  store implements.
- A short `tokenizer.ggml.scores` array loaded and then panicked once
  per request.

## [0.15.3] - 2026-09-02

- Five one-match-arm architectures now run, and a dead gate is no longer
  mistaken for coverage.
- The batched prefill re-ran the whole prompt on top of the prefix it
  had just adopted.
- Host K/V stays authoritative for Metal continuous-batching prefill.

## [0.15.2] - 2026-09-02

- A second GGUF can be the drafter, which is what makes speculation
  worth running.
- Incremental token streaming under continuous batching.
- The reranker head gets a route; `response_format: json_schema` is
  served rather than refused.

## [0.15.1] - 2026-09-02

- **Release plumbing.** `frink-vulkan` must be publishable, because
  `frink-core` depends on it — this is what left 0.15.0 half-published.
  The dry run's "blocked by ordering" detector matched only one of the
  two ways Cargo says it, which is the same defect twice.
- The startup banner promised a KV dtype the run does not keep.

## [0.15.0] - 2026-09-02

### Added

- **BGE embeddings end to end**, checked against llama.cpp with a
  calibrated threshold; an encoder-only checkpoint can be the loaded
  model; the reranker classification head, ahead of its route.
- **Vulkan is a third backend**, and the registry list is generated
  rather than hand-kept.

### Fixed

- GGUF bounds allocations sized by untrusted header counts, and bounds
  array length and nesting depth (#25).
- The repack cache served a dead mapping's bytes, because a bool cannot
  say "still alive".

## [0.14.0] - 2026-09-01

### Added

- **Grammar-constrained decoding**: a GBNF engine ported from llama.cpp
  (parser and stack machine), JSON Schema to GBNF with everything
  unported refused by name, lazy grammars, `--grammar`,
  `--grammar-file`, `--json-schema`, and `tool_choice` required/named.
- **WordPiece tokenizer**, byte-exact against llama.cpp on a real BGE
  checkpoint — and putting it in the oracle showed the reference was the
  thing that was wrong.
- llama.cpp's native `POST /completion`, with four copies of the decode
  setup collapsed to one.
- A batched quantized CUDA GEMM, reached from batched prefill, closing
  the last silent CPU fallback.
- All 47 unaudited architectures **triaged**: the refusal now says which
  of three things is missing.

### Fixed

- `logit_bias` and JSON mode were both silently dropped, in four places
  between them; `/v1/completions` dropped four sampler fields.
- The attention-softcap refusal gated on a GGUF key no converter writes,
  so it could never fire — a gate that cannot fire reads as coverage.
- Metal Q5_0 decode ran on the CPU while its prefill ran on the GPU.
- The cross-target gate could not see Linux, which is what broke two
  releases.

## [0.13.3] - 2026-08-28

Chat-template and tokenizer correctness: Yi leaked its turn marker as
text, R1 distills lost their reasoning, a base model answered correctly
and then talked to itself for 512 tokens, one hardcoded regex was
pre-tokenizing every BPE checkpoint, and olmo's pre-tokenizer ends where
gpt2's does not. **The generic architecture path became opt-in**, because
a guess that loads is worse than a refusal.

## [0.13.0] - 2026-08-28

- **Four checkpoints loaded clean and computed the wrong thing.**
- The Metal MoE decode stack ignored four features its dense twin
  implements; Metal paged prefill kept the KV and handed back zeros, so
  two caches read a prompt the model never saw.
- The radix cache never gave a page back, so the pool drained until
  admission refused.
- `frink download`, so fetching a model needs no Python.
- CPU: swiglu/geglu spent a libm call per element; the i8mm feature
  probe ran 131k times per GEMM.

## [0.12.0] - 2026-08-27

Serving and bench hardening: two routes never matched, the paged-KV
guard missed the common way to ask for a GPU, the decode guard refused
every GPU run, and a suite that measured nothing could still republish
the ledger.

## [0.11.0] - 2026-08-24

- `frink serve` behind an optional, default-off `serve` feature.
- A compile-time assertion that backend features reach the server.
- 0.11.1 fixed the publish order and built the shipped binary with
  `serve`.

## [0.10.0] - 2026-08-24

- **Speculative decoding**: lossless verification, a `Drafter` trait,
  warm-cache resume, and acceptance metrics on `usage` and
  `/admin/stats`.
- Opt-in **resumable SSE streams** with a replay buffer and a JSON
  polling fallback, consumed by the UI.
- The bench asserts the engine *answered* the same, not just that it was
  asked the same.

## [0.9.0] - 2026-08-21

- **24 architectures rotated the wrong RoPE pairs**, plus MoE routing
  bias — the largest single correctness fix in the project.
- Stop sequences in two layers shared by both decode paths; stopping on
  the whole EOG set rather than `eos_token_id` alone.
- Batched requests admitted on an integer KV block budget and cancellable
  at a step boundary.
- Frink Studio rebuilt on React, Tailwind and assistant-ui.

## [0.8.0] - 2026-08-20

- **Published to crates.io** for the first time.
- A disk tier for KV prefix-cache blocks, read asynchronously and ahead
  of the request.
- The GGUF's own Jinja chat template is evaluated instead of sniffed.
- Two-tier cancellation for streamed generations.

## [0.7.0] - 2026-08-20

- `frink parity` — first-token distribution against llama.cpp. The
  oracle this project is now held to.
- The gpt-oss CPU graph, checked against llama.cpp.
- Frink Studio, three-state `/health`, `/admin`, request ids and
  per-phase usage timings, resumable chunked prefill.
- Exact pre-load KV budget arithmetic and a real per-backend device
  memory budget.

## [0.6.0] - 2026-08-18

- IQ2_XS / IQ2_S / IQ3_S / IQ1_M decode and mmap-resident load.
- Refuse checkpoints whose tensors this build never reads.
- Swappable active model and the `/admin` control surface.
- MoE layers run inside the fused Metal prefill stack.

## [0.5.0] - 2026-08-13

- F16 tensor loading; `frink verify --prompt` reaches prefill kernels;
  the `clippy -D warnings` gate restored on both feature sets.

## [0.4.0] - 2026-08-11

CPU quantization throughput: i8mm SMMLA tiers for Q8_0/Q4_0,
interleave-8 NEON kernels for Q4_K/Q5_K/Q6_K, NEON DotProd GEMV/GEMM for
Q6_K, one activation-quant pass shared across q/k/v and gate/up. 0.4.1
added simdgroup-MMA flash attention at d=128 and d=64, `frink verify`,
and a sealed kernel-lookup registry so a missing kernel is loud.

## [0.3.0] - 2026-08-10

Metal prefill rewritten around llama.cpp's `mul_mm`: a real simdgroup
GEMM for Q4_K extended to every quant kind, FA-vec prefill at d=64/96,
a batched dense FFN (4x on Metal pp512), and pooled scratch buffers.
`frink bench -m`, a `llama-bench` work-alike, landed here. Two silent
fallbacks were closed: batched prefill never touched the GPU, and
`--features cuda` never enabled CUDA in `frink-core`.

## [0.2.0] - 2026-08-06

Q8_0 KV cache in the Metal backend, a CUDA backend, and the first
benchmark ledger.

## [0.1.0] - 2026-08-05

First tag. GGUF mmap loader, quantized CPU kernels, Metal backend,
`frink` CLI and `frink-server`.

[0.22.0]: https://github.com/antonellof/frink/compare/v0.21.0...v0.22.0
[0.21.0]: https://github.com/antonellof/frink/compare/v0.20.0...v0.21.0
[0.20.0]: https://github.com/antonellof/frink/compare/v0.19.1...v0.20.0
[0.19.1]: https://github.com/antonellof/frink/compare/v0.19.0...v0.19.1
[0.19.0]: https://github.com/antonellof/frink/compare/v0.18.0...v0.19.0
[0.18.0]: https://github.com/antonellof/frink/compare/v0.17.1...v0.18.0
[0.17.1]: https://github.com/antonellof/frink/compare/v0.17.0...v0.17.1
[0.17.0]: https://github.com/antonellof/frink/compare/v0.16.0...v0.17.0
[0.16.0]: https://github.com/antonellof/frink/compare/v0.15.3...v0.16.0
[0.15.3]: https://github.com/antonellof/frink/compare/v0.15.2...v0.15.3
[0.15.2]: https://github.com/antonellof/frink/compare/v0.15.1...v0.15.2
[0.15.1]: https://github.com/antonellof/frink/compare/v0.15.0...v0.15.1
[0.15.0]: https://github.com/antonellof/frink/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/antonellof/frink/compare/v0.13.3...v0.14.0
[0.13.3]: https://github.com/antonellof/frink/compare/v0.13.0...v0.13.3
[0.13.0]: https://github.com/antonellof/frink/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/antonellof/frink/compare/v0.11.1...v0.12.0
[0.11.0]: https://github.com/antonellof/frink/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/antonellof/frink/compare/v0.9.1...v0.10.0
[0.9.0]: https://github.com/antonellof/frink/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/antonellof/frink/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/antonellof/frink/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/antonellof/frink/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/antonellof/frink/compare/v0.4.1...v0.5.0
[0.4.0]: https://github.com/antonellof/frink/compare/v0.3.1...v0.4.0
[0.3.0]: https://github.com/antonellof/frink/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/antonellof/frink/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/antonellof/frink/releases/tag/v0.1.0
