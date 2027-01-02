# HTTP API in depth

Every rule and exception of the server's routes. To look up a route or a field,
use the [reference](reference/http.md).

`frink-server` serves an HTTP API in three dialects: OpenAI's,
Anthropic's Messages, and llama-server's native routes.

A refusal is a 400 (the request is wrong) or a 501 (the server does not
implement it), with a message that names the field or the problem.

## Endpoints

| Endpoint | Status |
|---|---|
| `GET /health` | Supported (capability handshake, see [Health](#health)) |
| `GET /v1/models` | Supported |
| `POST /v1/chat/completions` | Supported (JSON + SSE) |
| `POST /v1/completions` | Supported, JSON only (`stream` is not served yet). See [Legacy completions](#legacy-completions) |
| `POST /completion` · `POST /completions` | llama.cpp's native completion endpoint, JSON + its own SSE shape. Not an alias of the line above |
| `POST /v1/tokenize` · `POST /tokenize` | Supported. The unprefixed spelling is llama.cpp's, on the same handler |
| `POST /v1/detokenize` · `POST /detokenize` | Supported, same aliasing |
| `POST /apply-template` | llama-server's prompt preview: a chat completions body in, `{"prompt": ...}` out, nothing generated. Same rendering as `/v1/chat/completions` |
| `POST /v1/score` · `POST /score` | Sentence-pair scoring. One text against many, or two lists of the same length paired element by element; different lengths are a **400** naming both counts. A cross-encoder answers with its head, a bi-encoder with the cosine of two embeddings, and `frink_score_kind` says which. A generative model is a **501** |
| `POST /v1/embeddings` | Supported. A BERT/BGE encoder when one is loaded, otherwise a pool of a GGUF decoder's hidden states (see [Embeddings](#embeddings)) |
| `POST /v1/rerank` · `POST /rerank` | Cross-encoder reranking with the checkpoint's own classification head (see [Reranking](#reranking)) |
| `POST /v1/messages` | Anthropic Messages, streaming and buffered |
| `POST /v1/messages/count_tokens` | Anthropic prompt sizing, no generation: the `usage.input_tokens` the same body would report, BOS and image rows included |
| `POST /v1/responses` | OpenAI Responses surface (what `codex` speaks), streaming and buffered |
| `GET /v1/responses/{id}` · `POST /v1/responses/{id}/cancel` | Always 404: no responses are stored. Cancel a live generation with `POST /v1/cancel` |
| `GET /v1/stats` · `GET /v1/requests` | Live telemetry and a page of the request ring (see [Serving telemetry](#serving-telemetry)) |
| `POST /v1/chat/completions/control` | llama.cpp's: end the thought of a running chat stream (see [Ending a thought](#ending-a-thought)) |
| `POST /v1/cancel` | Stop a streamed generation by `request_id` (see [Cancellation](#cancellation)) |
| `GET /v1/stream/{request_id}` · `GET /v1/stream/{request_id}/poll` | Reconnect into a resumable stream, over SSE or JSON (see [Resumable streams](#resumable-streams)) |
| `GET /v1/cache/status` · `POST /v1/cache/rebuild` | KV pool geometry and re-split (see [Cache pools and a clean stop](#cache-pools-and-a-clean-stop)) |
| `GET /v1/conversations` · `POST /v1/conversations` | Server-side transcripts: list newest first (`?q=` lists those that contain the words), or create |
| `GET /v1/conversations/{conversation_id}` · `POST /v1/conversations/{conversation_id}` | Read one with its messages, or rename, retarget, append, pin, archive and group |
| `POST /v1/conversations/{conversation_id}/delete` | Delete. A POST suffix, because the CORS allow-list is `GET, POST` |
| `POST /v1/conversations/{conversation_id}/messages/{message_id}/delete` | Delete a message and every message below it; answers the conversation that is left |
| `POST /v1/admin/prepare-stop` | Close admission, seal the accounting, write the receipt |
| `POST /slots/{id_slot}?action=save\|restore\|erase` | llama.cpp's slot save/restore. Needs `--slot-save-path` and `FRINK_PREFIX_CACHE_ENTRIES` (see [Slot save and restore](#slot-save-and-restore)) |
| `GET /slots` | llama.cpp's live slot listing, one entry per continuous-batcher seat under `-np N`. Refused without seats, and under `--no-slots` |
| `GET /props` · `POST /props` | llama.cpp's global properties. `POST` is llama.cpp's refusal without `--props` (see [Server properties](#server-properties-get-props)) |
| `POST /infill` | llama.cpp's fill-in-the-middle completion, in `/completion`'s shape (see [Infill](#infill-post-infill)) |
| `GET /lora-adapters` · `POST /lora-adapters` | llama.cpp's LoRA listing and scale setting; the per-request `lora` field works on `/v1/chat/completions`, `/v1/completions` and `/completion` (see [LoRA adapters](#lora-adapters)) |
| `GET /cache/stats` · `GET /metrics` | Response-cache and prefix-cache counters, and Prometheus metrics |
| `GET /admin/models` | Checkpoint inventory from GGUF headers (see [Admin control surface](#admin-control-surface)) |
| `POST /admin/models/load` · `POST /admin/models/unload` | Swap or drop the served model. A load is a background task |
| `POST /admin/models/delete` | Delete a model's files from the model directory |
| `POST /admin/download` | Fetch one `.gguf` from the Hugging Face Hub into the model directory, as a background task |
| `GET /admin/tasks` · `POST /admin/tasks/{task_id}/cancel` | List background tasks, or ask one to stop |
| `GET /admin/host` | The machine, and the model families this build serves |
| `GET /admin/experts` | A mixture-of-experts model at work: which experts are used and where they are held |
| `GET /admin/agents/sessions` · `POST /admin/agents/sessions` | Coding agents that the server runs for a page: list them, or start one. A `404` without `--agent-dir` (see [Agent sessions](reference/agent-sessions.md)) |
| `GET /admin/agents/sessions/{session_id}/events` | One session's history and what is added to it, as server-sent events. `?after=N` or `Last-Event-ID` continues after event N |
| `POST /admin/agents/sessions/{session_id}/message` · `POST /admin/agents/sessions/{session_id}/answer` · `POST /admin/agents/sessions/{session_id}/stop` · `POST /admin/agents/sessions/{session_id}/delete` | Say something, answer a question, stop, delete |
| `POST /admin/agents/sessions/{session_id}/ask` | Where the program of a session asks before a tool runs, as an MCP client. Not for a page, and not a way to answer |
| `GET /admin/stats` | Counters and the recent-request ring |
| `POST /sleep` · `POST /wake_up` · `GET /is_sleeping` | An unload that remembers the checkpoint path so the server can wake itself. Frees the KV pool, the paged store, the repack and expert caches and any device buffers. Idempotent. No checkpoint path on record is a `409`. While asleep, routes needing a model answer `503 server_sleeping` rather than `model_not_loaded`. One sleep level (weights are mmapped) |
| `GET /` | 404. The web UI in [`ui/`](../ui) is a separate app |
| Images | Any number of images per request on `/v1/chat/completions` (`image_url`), `/v1/responses` (`input_image`) and `/v1/messages` (`image`), with `--mmproj` on a CPU or Metal build (see [Image input](#image-input)) |
| Audio | Not supported. An `input_audio` part is a 501 that names #855 |

That is the complete list. Every public path is one constant in the
`frink-api` crate, except the `/v1/conversations` routes, which are the
server's own (`frink-server/src/conversations.rs`).

## Authentication

Set `FRINK_API_KEY` to one key or a comma-separated list, and every
route except `GET /health` needs one of them,
`/metrics` and `/cache/stats` included (a Prometheus scraper needs the
header too). Both `Authorization: Bearer <key>` and `x-api-key: <key>`
(what the Anthropic SDKs send) are read; if both are present,
`Authorization` wins. Every key opens every route, `/admin` included, but
for `/admin/agents`, which also needs a secret of its own
([Agent sessions](reference/agent-sessions.md#who-may-call-the-routes)).
`FRINK_API_KEY_MAX_PRIORITY` limits the `priority` each key may ask for
([CONFIG.md](CONFIG.md#security-and-transport)).

Request bodies are capped at 100 MiB, llama-server's own limit for a
request with files; a larger body is a `413` before any handler sees it.

## Chat completions fields

"All three generation wires" means `/v1/chat/completions`,
`/v1/completions` and `/completion`.

A field a request leaves out takes the server's default, in llama.cpp's
order: the GGUF's own `general.sampling.*`, then the sampling flags,
then the request ([CLI.md](CLI.md#sampling-defaults)). With no flag, a
sampler knob neither the file nor the request sets keeps frink-server's
baseline (greedy, every filter off), so a GGUF that carries
`general.sampling.temp` samples at that temperature and one that
carries no keys decodes greedily.

| Field | Status |
|---|---|
| `model` | Not read, as in llama-server: the loaded model answers, and the reply's `model` is its name. `/v1/completions`, `/v1/responses` and `/v1/messages` do the same; `/v1/embeddings` and the rerank route repeat the request's |
| `messages` | Supported |
| `max_tokens` · `max_completion_tokens` | One budget, read as aliases as llama-server does. Two that disagree are a 400 naming both. Default 32768. An explicit `0` is a 400 |
| `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `stop` | Supported. A `repetition_penalty` (`repeat_penalty` on `/completion`) of 0 or below is a **400**: it would undo a ban made with `logit_bias` or `ignore_eos`. llama.cpp throws on it as a flag and takes it in a request |
| `seed` | Supported on all three generation wires. Absent, the server's `-s`, else a fresh seed per request (`/v1/completions` used seed 0 before). frink's generator is not llama.cpp's, so a seed reproduces frink's draws, not upstream's. A request with a fixed seed (its own or `-s`) is cacheable |
| `typical_p`, `top_n_sigma`, `xtc_probability`, `xtc_threshold`, `dry_multiplier`, `dry_base`, `dry_allowed_length`, `dry_penalty_last_n`, `dry_sequence_breakers` | Supported, llama.cpp's spellings; absent means the sampler is off |
| `dynatemp_range`, `dynatemp_exponent` | Supported, llama.cpp's dynamic temperature (`temp_ext`): each token's temperature is picked in `[max(0, temperature - range), temperature + range]` from the entropy of the candidates that reach the step. A range of 0 or below is off. A positive range with a `temperature` of 0 or below (absent included, which is 0 here) is a **501** naming `dynatemp_range`: llama.cpp samples there and frink decodes greedily |
| `samplers` | Supported. The chain order, as a list of names or a `;`-separated string. Defaults to llama.cpp's default chain |
| `presence_penalty`, `frequency_penalty` | Supported |
| `stream` | Supported (SSE). `usage` rides the final chunk, so `stream_options` needs nothing more. A request refused before its first token is answered with its HTTP status, as in llama.cpp; a failure after that is an `{"error": …}` event that ends the stream without `[DONE]`. A request that has waited 15 seconds is already a stream, so its refusal is the event too |
| `tools` / `tool_choice: none\|auto` | Supported, parsed in the checkpoint's own wire format (see [Tool-call formats](#tool-call-formats)). On Hermes/Qwen and Ministral 3 templates an `auto` call is held to its tool's schema, as in llama-server (see [Tool calls under `auto`](#tool-calls-under-auto)) |
| `parallel_tool_calls` | Supported. `false` returns only the first call, in the whole answer and on the stream. Absent or `true` returns every call. Also on `/v1/responses`, and on `/v1/messages` as `tool_choice.disable_parallel_tool_use: true` |
| `tool_choice: required` / named function | Supported by a grammar (see [Grammar-constrained decoding](#grammar-constrained-decoding)) |
| `prompt_hints` | Supported, as in llama-server: with tools offered, a `tool_choice` of `none` or a named function adds a sentence saying so to the end of the last user message. `true` by default, or what `--prompt-hints` says. `false` leaves the message alone. Not on `/v1/messages` |
| `logprobs` | On `/v1/completions` (parallel arrays plus `text_offset`) and on chat as `logprobs: true` + `top_logprobs` (OpenAI's `content[]` shape). The model's own distribution, as in llama-server: the softmax of its logits, before the penalties, `logit_bias`, a grammar and the samplers, so none of them changes the numbers. A chosen token the model gave no probability at all (a grammar can force one) is `-3.4028235e38`, llama-server's value. `post_sampling_probs` reports the other distribution. Cap 5 on completions, 20 on chat; above is a 400. Such a request always misses the response cache. **501** on a chat stream, whose chunks do not carry it (llama-server's do), and on `/completion` |
| `post_sampling_probs` | llama.cpp's switch, where `logprobs` is served: `true` reports the distribution the token was drawn from. The penalties, the bias and the samplers are in it, and a candidate the chain removed is omitted. A grammar's mask is in it only when the grammar refused the first choice and the token was drawn again, as in llama.cpp. On chat the fields are then `prob` and `top_probs`, probabilities instead of logarithms, as in llama-server; `/v1/completions` keeps OpenAI's names and logarithms. It also decides what `best_of` ranks by. No effect without `logprobs` or `best_of`; **501** on `/completion` |
| `n` (>1) | On `/v1/completions` and chat: one prefill, KV forked per choice, `prompt_tokens` counts the prompt once. Choice `i` uses `seed + i`, so choice 0 equals the `n = 1` answer. The sum is 64 bits wide: llama-server's seed is 32, and a choice whose seed lands on 4294967295 draws a random one there (`seed: 4294967294`, choice 1), which here stays reproducible. Streamed on chat, choices are interleaved and each chunk carries its index. Under continuous batching each choice takes a seat, so more than `-np` is a **400**, as upstream. **501** on `/completion`, on a dedicated engine, and on a paged store whose model slides one window over every layer |
| `best_of` (>1) | Where `n` is served: generates `best_of` from one prefill and returns the `n` best by summed log-probability (not per-token mean) in the distribution `logprobs` reports, as upstream. `usage.completion_tokens` counts discards too. `best_of < n` is a 400, and `best_of > n` on a chat stream a **501**: the best are known only at the end |
| `cache_salt` | Every store. The caller's prefix-cache namespace; the contiguous cache, the response cache and the paged radix tree all key on it. Only its hash is kept. Absent, empty or whitespace is the shared namespace |
| `priority` | All three generation wires. Signed 32-bit integer (`-2147483648..=2147483647`); non-integers and values outside that range are a **400** naming `priority` (never clamped). Higher values are admitted first and evicted last in the continuous batcher; absent or `null` is `0` (arrival order). Never changes the answer and is not part of the response cache key. Above the limit of the request's API key (`FRINK_API_KEY_MAX_PRIORITY`) it is a **400** naming `priority`, never lowered. Under a limit below `0`, a request without `priority` runs at the limit. With no limit set, any client with a key can claim the top slot |
| `prompt_logprobs` | On `/v1/completions`: one entry per prompt token, the first `null`, each later one with a 1-based `rank`, scored from the plain softmax. Cap 5. On the paged store such a request skips the prefix tree. **501** on the other wires, under continuous batching and on a dedicated engine |
| `logit_bias` | All three generation wires, in llama.cpp's two forms: an object `{"<key>": <bias>}` or an array of `[key, bias]` pairs. A key is a token id (an object key when `strtol` reads all of it) or text, tokenized without BOS or special tokens and biasing each of its tokens. A bias of `false` bans the token. Each entry is added in request order, before the penalties as upstream, so a token named twice gets both. A negative id or one past the vocabulary is skipped, as upstream. A numeric bias outside `-100..100` (llama.cpp has no limit), a `true` or string bias and a malformed pair are a **400** where upstream skips them. `{}`, `[]` and `null` accepted. Any value, `null` and `{}` included, replaces the server's `-l` list and the bans `--ignore-eos` adds, as upstream's handler clears that list first. Cannot lift a token the checkpoint suppresses (`tokenizer.ggml.suppress_tokens`), nor a token a grammar (`json_object` included), `allowed_token_ids` or `bad_words` forbade |
| `allowed_token_ids`, `bad_words` | All three generation wires, masked before the draw, also under a grammar. `bad_words` works on tokens: a word's last token is forbidden only after the tokens before it, so it is exact only for the model's own tokenization. An empty `allowed_token_ids` is a **400** |
| `echo` | On `/v1/completions`, prompt and completion come back as one `text`; with `logprobs` the arrays cover both, and after truncation it echoes the kept tokens. With `logprobs` it needs what `prompt_logprobs` needs, and is a **501** where that is. On `/v1/chat/completions`, `/v1/responses` and `/v1/messages` it is llama.cpp's field for a continued message: a stream sends that message too (see `continue_final_message`), and it changes nothing else. llama-server drops it on `/v1/messages`. **501** on `/completion` |
| `truncate_prompt_tokens` | All three generation wires: keeps the prompt's last `k` tokens before prefill, so KV, `usage.prompt_tokens`, the prefix cache and `echo` (on `/completion`, the returned `prompt`) see the truncated prompt. Below 1 is a **400** |
| `skip_special_tokens` | All three generation wires. `false` keeps the end-of-generation token in the text and counts it; it still ends the answer. On `/v1/completions`, `/completion` and `/infill` it also writes the control tokens inside the answer ([Special tokens in the text](#special-tokens-in-the-text)). Absent, the server's `--special`. A single-token `stop` string still stops before the token |
| `return_tokens_as_token_ids` | All three generation wires: each reported token is spelled `token_id:123` in `tokens`, the `top_logprobs` keys and chat's `content[].token`. `text` is unchanged, and so is an answer that reports no tokens |
| `use_beam_search`, `prompt_embeds` | 501 naming the field on all three generation wires. `use_beam_search: false` is served |
| `response_format: json_object` | Supported: the grammar for the schema `{"type": "object"}`, as llama.cpp builds it, so a closed object ends the turn. An answer cut short of a closed object (`max_tokens`, a stop string) is a 400. 501 on the Inkling format (see [Reasoning content](#reasoning-content)) |
| `grammar` | Supported. llama.cpp's GBNF field, enforced per token. A request with no `grammar`, no JSON `response_format` and no tools in use runs under the server's `--grammar` or `-j`, if one is set |
| `response_format: json_schema` | Supported: compiled to GBNF and enforced per token. 501 on the Inkling format |
| Other `response_format` types | 400 naming the type, `text` included on this route |
| `session_id` | Frink extension (server-side history). The reply is stored split as the response returned it: `content`, `reasoning_content` and `tool_calls` (choice 0 after `best_of` ranking), except a call cut off by `max_tokens`, so the next turn renders as if the client had replayed that response |
| `stream_resumable` | Frink extension: keep a replay buffer so a client can reconnect (see [Resumable streams](#resumable-streams)) |
| `lora` | llama.cpp's per-request adapter scales (see [LoRA adapters](#lora-adapters)) |
| `chat_template_kwargs` | Supported (see [Chat templates](#chat-templates)) |
| `reasoning_effort` | Supported, passed to the template as sent (as llama-server); `none`/`off` turn thinking off, and `on`/`adaptive` select those states where the template has them. Applied after `chat_template_kwargs`, so it wins over an effort there (see [Chat templates](#chat-templates)) |
| `reasoning_format` | llama.cpp's per-request field (`server-common.cpp:1469-1471`). `none` leaves the thought in `content`, opened by whatever block the generation prompt wrote (`<think>\n` when the template opened it), streamed and whole alike; `auto`, `deepseek` and `deepseek-legacy` split it into `reasoning_content`, as with no field (at the pin `deepseek-legacy` differs only in a `/props` flag). Any other name is refused at deserialization like any malformed body, with llama.cpp's message `Unknown reasoning format: …`. `none` on the harmony and ATEM channel formats is 501 by name; on Inkling the thinking block stays in `content` with its own two markers, as llama.cpp keeps it. Also accepted at the top level of a `/v1/responses` body |
| `return_progress` | llama.cpp's: a stream starts with chunks that carry `prompt_progress` (`total`, `cache`, `processed`, `time_ms`). A batched server (`-np`) reports every 128 tokens or more; otherwise once before the prompt and once after, and after each batch when `-b` is set. No effect without `stream: true` |
| `timings_per_token` | llama.cpp's: every chunk with a token carries `timings` so far. No effect without `stream: true` |
| `reasoning_control` | llama.cpp's: lets `POST /v1/chat/completions/control` end this stream's thought. No effect without `stream: true` |
| `reasoning_budget_message` | llama.cpp's text forced before the closer when `reasoning_budget_tokens` runs out (`server-schema.cpp:386-398`), tokenized with special tokens parsed. Empty or absent forces the closer alone; no effect without a budget. Also accepted at the top level of a `/v1/responses` body |
| `thinking: {"type": …}` | Supported (DeepSeek wire): `enabled`/`disabled`, anything else is a 400. On `/v1/messages`, `thinking.budget_tokens` becomes `reasoning_budget_tokens` as llama.cpp's Anthropic lowering does (`server-chat.cpp:585-591`); `enabled` without a number gets 10,000. There `adaptive`, what Claude Code sends, leaves the template's default, and `output_config.effort` is `reasoning_effort` |
| `ignore_eos` | llama.cpp's field, on all three generation wires: `true` biases every end-of-generation token to `-inf` and runs past them, to produce exactly `max_tokens`. A caller's own `stop` strings still end the answer. Absent, the server's `--ignore-eos` |
| `reasoning_content` (both ways) | Frink extension: chain of thought split out of `content`, and replayable on the way in (`reasoning` is an alias). See [Reasoning content](#reasoning-content) |
| `continue_final_message` | llama.cpp's field and values: `true` (auto), `"reasoning_content"`, `"content"`, or `false`. A trailing assistant message is rendered as a turn still being written, thought included. On by default, as in llama.cpp (`server-common.cpp:1046-1056`). `false` renders it as a closed turn (llama.cpp reads `false` as absence; this is the one intended difference), and `--no-prefill-assistant` turns the default off server-wide. Same rule on `/v1/chat/completions`, `/v1/messages` and `/v1/responses`. The harmony channel format, Inkling's block format, and a turn with tool calls are 501 by name; a 501 reached through the default says how to switch it off. See [Continuing a message](#continuing-a-message) for what comes back |
| `reasoning_budget_tokens` / `thinking_budget_tokens` | llama.cpp's sampler-level budget (`common/reasoning-budget.cpp`). `-1` or absent takes `--reasoning-budget` (default `-1`, unrestricted); `N` allows N tokens of thought after the opener, then forces the closer, so the answer still ends with `finish_reason: "stop"`; `0` forces the closer immediately. The closer is not counted, waits for a split UTF-8 character, and a second block gets a fresh budget. Below `-1` is a 400. Also accepted at the top level of a `/v1/responses` body. No effect on a checkpoint with no reasoning format; the harmony and ATEM channel formats and Inkling's block format are 501 by name |

### Where a completion stops

Besides `max_tokens` and `stop`, generation ends on any token in the
checkpoint's end-of-generation set: the `eos`/`eot`/`eom` metadata ids
plus every vocabulary entry on llama.cpp's literal EOG list
(`<|eot_id|>`, `<end_of_turn>`, `<|im_end|>`, `<turn|>`, …) and the
fill-in-the-middle pad, repository and file-separator tokens. As in
llama.cpp, `<|end|>` is not in it for gpt-oss and Solar Open, where it
also closes the thought, nor `</s>` for Gemma 4, PLaMo and Beam, where it
is an ordinary token. Both decode paths use the same set. A Kimi K3 checkpoint keeps its vocabulary in
`tokenizer_config.json`, so its set comes from the special-token names
and the `eos_token_id` of `config.json`, which ends a turn.

BOS follows [CLI.md](CLI.md#who-adds-bos): the template owns it when it
prints one, the loader otherwise, never twice.

### When a request does not fit the context

A prompt that fits is served with `max_tokens` clamped to the room left
under the per-request ceiling. A prompt that fills the ceiling by itself
is refused; see
[Errors that retrying will not fix](#errors-that-retrying-will-not-fix).

## Chat templates

The prompt is rendered from the checkpoint's own
`tokenizer.chat_template` (Jinja2). With no template, it falls back to
ChatML (as llama.cpp `--jinja`), or to role-labeled lines for a byte or
synthetic tokenizer. A template that does not compile, or uses a
construct the evaluator lacks, fails the request with the compiler's
message; there is no guessed framing.

`chat_template_kwargs` entries become top-level template variables
(`enable_thinking` for Qwen3 and Gemma-4, `thinking` for DeepSeek,
`preserve_thinking`). They never shadow `messages`, `tools` or
`add_generation_prompt`.

`preserve_reasoning` is `true` unless the server was started with
`--no-reasoning-preserve` or the request sets it, as in llama-server. A
boolean value also reaches the template as `preserve_thinking`, and its
opposite as `clear_thinking`, `truncate_history_thinking` and
`drop_thinking` (what GLM-4.7, LFM2.5, LFM3, Nemotron-3, Laguna and
DeepSeek-V4 read to keep earlier turns' reasoning). A request that sets
one of those four keeps its own value.

`enable_thinking` is `true` when the template supports thinking and the
server was not started with `-rea off`, as in llama-server, so a
thinking checkpoint (DeepSeek V3.1 to V4, QwQ, R1-Distill, Gemma 4,
Laguna, MiniCPM5, Apertus 1.5) thinks by default. A request's `enable_thinking`,
`reasoning_effort: "none"` or `thinking: {"type": "disabled"}` turns it
off. `date_string` and `datetime` carry today's date in server local
time.

Rules applied before rendering:

* The top-level `reasoning_effort` is applied after
  `chat_template_kwargs` is merged, as in llama.cpp
  (`server-common.cpp:1497-1505`), so it wins over a `reasoning_effort`
  there. Its `none`, `off`, `on` and `adaptive` set the thinking state
  unless the kwargs set `enable_thinking`, `thinking` or
  `thinking_mode`, which the template then sees instead (llama.cpp's kwargs overwrite its `enable_thinking`
  in the template context). `thinking: {"type": …}` stands down when
  the kwargs set any of those or `reasoning_effort`.
* A string `enable_thinking` in `chat_template_kwargs` is a 400,
  `invalid type for "enable_thinking" (expected boolean, got string)`,
  as in llama.cpp; a boolean is the switch, and any other type reaches
  the template unread, as there.
* `none` and `off` turn thinking off.
  `thinking: {"type": "disabled"}` does the same and beats any effort.
  `none` is llama.cpp's (`server-common.cpp:1657-1664`): it sets
  `enable_thinking` false and no `thinking_mode` (so MiniMax-M3 stays
  in its own default), and reaches the template as
  `reasoning_effort: "none"` when the template lists `none` as a level
  (gpt-oss, Cohere2MoE) and is dropped otherwise. `off` sets
  `thinking_mode: "disabled"` as well, as its gear does.
* Any other effort reaches the template as sent, as llama-server passes
  it: nothing is rounded onto a level the template grades. A value the
  template does not know renders its own fallback (gpt-oss prints it,
  DeepSeek-V4 ignores it) or its refusal (Hy3 raises on `medium`), as
  in llama.cpp. An empty string is no effort. Inside
  `chat_template_kwargs`, `reasoning_effort` is a template variable like
  any other, so `{"reasoning_effort": "none"}` reaches Cohere2MoE, which
  reads it to turn reasoning off.
* `on` and `adaptive` (any case) name thinking states, not efforts,
  where the template has them: they select the same
  `chat_template_kwargs` as the gear of that name below. On a template
  without that state they are efforts like any other. This and `off`
  are where frink parts from llama-server, which passes all three
  through as efforts: frink advertises them as gears, so a client that
  sends a gear's name gets that gear.
* The effort also reaches the template as `reasoning_strength`, as in
  llama.cpp.

`GET /v1/models` reports the probe. `supported_reasoning_efforts` lists,
least thinking first, `off` and `adaptive` where the template has those
states, `on` where it can be turned on and no level renders its own
default, then the effort levels the template renders distinctly:
llama.cpp's `reasoning_effort_levels` rule (`common/jinja/caps.cpp`),
which tries `none`, `minimal`, `low`, `medium`, `high`, `xhigh` and
`max`, keeps a level only when its prompt differs from an unknown
level's, and of levels that render alike the highest. gpt-oss, LLM-jp,
Olala and Muse Glimmer 1.0 print any value they are given, so their levels
are the ones llama.cpp states: `low`, `medium` and `high`, with `none` for
Olala and `xhigh` for Muse Glimmer. Another of the seven sent as
`reasoning_effort` to one of them is a 400, as in llama.cpp, and `none`
turns thinking off without reaching the template. A `none` gear's
kwargs are `enable_thinking: false` and `reasoning_effort: "none"`,
what a request sending that effort resolves to. No gear lists an
`enable_thinking` the template does not read (setting it false and
true renders the same prompt), so Inkling's `none` gear is
`reasoning_effort: "none"` alone, and MiniMax-M3's `off` is
`thinking_mode: "disabled"` alone. DeepSeek-V4,
which moves only on `max`, lists `off`, `on`, `max`; Solar-Open lists
`low`. `reasoning_effort_kwargs` maps each gear to the exact
`chat_template_kwargs` object that selects it. To pick a gear, a client
sends that object as the request's `chat_template_kwargs`; that is what
`frink`'s `/think` and Frink Studio's think level do.
`default_reasoning_effort` is the gear a request with no thinking knob
renders in, with the server's `-rea`, `--reasoning-effort` and
`--chat-template-kwargs` applied: under `-rea off` it is `off`. It is
absent when that render is none of the gears (Hy3 defaults to
`no_think`, Solar-Open to a `high` it renders like an unknown value).
`thinking_off_switch` says whether the template has a switch
(`enable_thinking` or `thinking_mode`) whose off renders differently
from its on. When it is `false`, a `none` gear is only the template's
lowest effort level, and the model may still think at it. A checkpoint
that says nothing about thinking carries none of these fields.

### Messages of several parts

A `content` that is a list of text parts reaches the chat template as
llama-server gives it, on every chat route:

- A template that reads a list gets the list. Which ones do is learned at
  load by rendering one, and held to llama.cpp's answer for every template
  it bundles.
- Any other template gets one string, the parts joined with a newline. An
  image's place has no newline around it.
- The last assistant message, when it is continued, has a blank line between
  its parts, as in llama-server.

The other wires make the parts as llama-server's conversions do:

| Wire | Several text parts |
|---|---|
| `/v1/responses` message or `function_call_output` | a list, as above |
| `/v1/messages` text blocks of a turn | a list, as above |
| `/v1/messages` `system` blocks, `tool_result` text blocks, `thinking` blocks | one string, nothing between them |

Responses' `instructions` and its system and developer items still become
one system message with a blank line between the items, and so do Messages'
`system` and its `system`-role messages: a strict template refuses a second
one. llama-server sends each on its own.

A `/v1/messages` user turn that holds tool results and text becomes the
results first and then the text, wherever the results stand in the turn.
llama-server sends the text first. A result has to follow the call it
answers, and a strict template refuses a user turn between them.

For StepFun 3.5 every text, each text part and the replayed thinking lose
the whitespace around them before the template sees them, as in llama-server:
left there, it drives the model into reasoning loops. The template is known
by the line "You have access to the following functions in JSONSchema
format", so another template with that line gets the same.

Five differences from llama-server, by the names the render census lists
them under:

- `deviation:printed-parts`: GLM-4.6, GLM-4.7-Flash, Kimi-K2 and Apertus 1.5
  print a tool result sent as a list without reading its parts. llama.cpp's
  template engine prints nothing there, so the model never sees the result.
  frink prints the list as Python does, which is what the template's author
  saw. Send such a result as a string.
- `deviation:equal-lists`: Mistral Small 3.2 shows the tools beside the last
  user message, which it finds with `==`. In llama.cpp's engine a message
  holding a list equals nothing, itself included, so its tools vanish when
  the last user message is a list. frink shows them.
- `deviation:translate-gemma-parts`: TranslateGemma with a system message in
  parts is an error in llama-server, and is joined here.
- `deviation:inkling-image-blocks`: llama-server gives an image in an Inkling
  message a block of its own. DeepSeek V4.1 has a rule of its own there too:
  an image stays a text part beside the others, because its template puts a
  blank line around one (`render_message_to_json_deepseek_v4_1`), and llama.cpp
  bundles no V4.1 template for the census to check. frink has no projector for
  either, so no such request is served; a projector for one brings its rule.

- `deviation:reasoning-key`: a replayed thought reaches the template as
  `reasoning_content`, `reasoning` and `thinking`; llama-server sends the
  first, and `thinking` to the families that read it. Solar-Open reads only
  `reasoning`, so it sees the thought here and not there.

A replayed turn with a thought, text and a tool call keeps all three, except
on gpt-oss and LLM-jp 4.1: their templates refuse that, and the text goes, as
in llama-server.

Offering tools leaves thinking where it was, as in llama-server. Whether
tools are described by the template or by a text preamble is decided at
load by rendering with and without a tool; see
[Tool-call formats](#tool-call-formats).

## Health

`GET /health` returns JSON and is never behind auth or rate limiting.

```jsonc
{"state": "ready",                     // ready | detecting | unavailable
 "model": {"id": "…", "tokenizer": "…", "synthetic_weights": false},
 "capabilities": [{"id": "metal", "available": false,
   "reason": "metal_not_built",        // stable code, safe to switch on
   "detail": "Apple M2 Pro is present but this binary was built without --features metal; rebuild to use it."}],
 "version": "0.63.0", "pid": 4242, "uptime_seconds": 12.5,
 "server_time_unix_ms": 1786000000000,
 "last_request_age_seconds": 0.4}      // absent until one is served
```

- `detecting`: backend probing has not finished and capabilities are
  provisional. Detection gets 1 s, then is filled in with
  `reason: "detection_timed_out"`. The handler never blocks.
- Status is 200 for `ready` and `detecting`, 503 for `unavailable`
  (no model loaded, after `POST /admin/models/unload` or `POST /sleep`;
  `reason: "model_not_loaded"`, no `model`). A non-ready state carries a
  top-level `reason` and `detail`; `ready` carries neither.
- Capability ids: `cpu`, `metal`, `cuda`, `real_weights`,
  `continuous_batching`. Each has a machine `reason` and a human
  `detail`. `metal_unavailable` (no device), `metal_not_built` (this
  binary) and `disabled` (a flag) are distinct; `cuda_*` and `cpu_only`
  follow the same pattern.
- `last_request_age_seconds` shows a busy server is alive when a
  saturated GPU starves the health handler.

## Request ids

Every `/v1/chat/completions` response carries a server-assigned
`chatcmpl-…` id as `id` and again as `request_id`: in the body when
buffered, in the first SSE chunk when streamed. It is the key frink logs
and cancels by. `/v1/messages` states it in a `request-id` response
header (see [Cancellation](#cancellation)).

## Usage timings

`usage` extends the OpenAI shape with llama.cpp-style timings, prefill
and decode reported separately.

| Field | Meaning |
|---|---|
| `prompt_tokens`, `completion_tokens`, `total_tokens` | OpenAI convention |
| `completion_tokens_details.reasoning_tokens` | completion tokens inside a reasoning block, its opening and closing markers included, summed over every block (an Inkling turn can think more than once); the answer and its markers are not counted. llama-server reports no such field, so this is frink's own count. Present only when the reasoning split ran, on every decode path (the private loop, continuous batching and the dedicated engines) |
| `prompt_eval_duration_ms` | wall time on the prompt |
| `generation_duration_ms` | wall time in the decode loop |
| `time_to_first_token_ms` | prefill start to first token |
| `prompt_per_second`, `predicted_per_second` | per-phase throughput |
| `cached_tokens` | prompt tokens reused from the KV prefix cache. Absent: no prefix cache configured; `0`: consulted and missed |
| `acceptance_length` | completion tokens per target forward pass. 1.0 means speculation saved nothing, 2.0 half the forwards. A round that drafted nothing still counts |
| `draft_tokens` | draft tokens the target evaluated |
| `accepted_draft_tokens` | draft tokens kept |
| `draft_accept_rate_per_position` | entry `i` is the share of this request's rounds that offered position `i` and kept it |

Every timing is omitted, not nulled or zeroed, when it was not measured
(a cached response, a batched decode). Streamed requests get the same
`usage` on the final chunk.

### Speculative decoding

Every generic GGUF decode drafts, on the private loop and in the
continuous batch. Qwen4 drafts on its own engine when the server was started
with `--mtp`, an MTP `-md` or an n-gram `--spec-type`, and the other dedicated
engines never. The default drafter is prompt lookup (an n-gram match
over the request's own history, no second checkpoint). A server started
with `-md` drafts with that model (plain, DFlash, DSpark or EAGLE-3) instead, with KV of
the request's own; [`CLI.md`](CLI.md#server-flags) says where that is
refused. `--spec-type` names other n-gram drafters, alone or in front of
the model. A drafted token is kept only when it equals the server's own
sampler draw from the verify block's logits, so a draft is never taken on
trust. The text can still differ from an undrafted run's at
temperature 0. Where the backend uses another kernel for a batch than for
a single step, as ggml does
([ADR 0009](adr/0009-numerics-follow-ggml.md)), a block's logits can
differ from single steps', and that can turn a near tie. This is measured
on ARM with i8mm for Q4_K, where llama.cpp's drafting does the same. From
the code it also applies to Q5_K and Q6_K there, to Q4_K on x86 with AVX2,
and to Metal
([#905](https://github.com/antonellof/frink/issues/905)).

The four speculation fields are present when a request drafted at least
one token, absent otherwise. A request does not draft when:

- its target is recurrent and it runs on the paged store, or in the
  continuous batch of a server that was not told what to draft with (a
  rejected draft costs a recurrent model a second forward);
- it holds a paged lease under a sliding window;
- its KV lives on the Metal device and the host rows stop at the prompt
  (the private loop with Metal attention);
- it is a streamed `n > 1` request;
- it has no room left to draft.

`/admin/stats` and `/v1/requests` rows carry `acceptance_length` and
`draft_accept_rate_per_position` under the same rule.

## Admin control surface

Everything under `/admin` needs `FRINK_API_KEY`, like `/v1/*`. Shapes
are defined in the `frink-api` crate.

| Endpoint | Answer |
|---|---|
| `GET /admin/models` | inventory (below) |
| `POST /admin/models/load` `{"id":"…","mmproj":"…"}` | `202 {"task_id":"…"}`; `mmproj` is optional |
| `POST /admin/models/unload` | `200 {"ok":true,"active":null}` |
| `POST /admin/models/delete` `{"id":"…","path":"…"}` | `200 {"ok":true,"freed_bytes":…}` |
| `POST /admin/download` `{"repo":"…","file":"*.gguf"}` | `202 {"task_id":"…"}` |
| `GET /admin/tasks` | every task, newest last |
| `POST /admin/tasks/{task_id}/cancel` | `200 {"ok":true}` |
| `GET /admin/host` | `processor`, `gpu`, `memory_bytes`, `gpu_memory_bytes` (what Metal is willing to hold, a share of the memory; null on other builds), `free_disk_bytes` where downloads go, and `architectures`, every text family with an engine by its `general.architecture`. What the platform does not say is null |
| `GET /admin/experts` | the routed experts, how often each was used and where they are held ([below](#experts)) |
| `GET /admin/stats` | counters and the recent-request ring |

`POST /sleep`, `POST /wake_up` and `GET /is_sleeping` sit at the root,
behind the same key.

### Models

```jsonc
{"model_dir": "/models",               // null when none is configured
 "active": "Qwen3-0.6B-Q4_K_M",        // null when nothing is loaded
 "models": [{"id": "Qwen3-0.6B-Q4_K_M", // file stem, the only way to name a model
   "path": "/models/Qwen3-0.6B-Q4_K_M.gguf", "size_bytes": 396705472,
   "arch": "qwen3", "quant": "Q4_K_M", "context_length": 40960, "param_count": 596049920,
   "state": "available",               // loaded | loading | available | error
   "error": null,                      // why the last load failed, or which files are missing
   "incomplete": false,                // true for a split model with files missing
   "resident_bytes": null,
   "source": null}]}                   // {"repo","file"} of a download that has a folder
```

Read from GGUF headers only, never a weight. A field that is expensive
to establish is `null`, and the key is always present. `quant` comes
from `general.file_type` when that maps to a known name, else from the
dominant tensor dtype. `resident_bytes` is always `null` (checkpoints
are mmapped; the figure is a page-cache property).

Discovery scans `FRINK_MODEL_DIR` and the directory holding
`FRINK_MODEL_PATH`, non-recursively, for `*.gguf`, safetensors-index
checkpoint directories, and the folders that [downloads](#download) of
more than one file are kept in. Split checkpoints fold into one entry named
for the shard prefix, with the size of all their parts. One with files missing,
as a stopped download by an older version can leave, is `incomplete` with the
state `error`: a load answers `409`, and a delete takes its `.part` files too.

### Model swap

`POST /admin/models/load` answers at once with a task id and loads on a
blocking thread. It accepts only ids from `GET /admin/models` (unknown
is a 404); there is no load-by-path. A second load while one runs is a
`409`.

`mmproj` is the id of a projector in the same inventory (`"arch": "clip"`).
The model then takes images ([Image input](#image-input)). It is checked
as `--mmproj` is at startup, and one that does not fit fails the load by
name. Without it the loaded model reads no images, whatever the server
started with.

In-flight requests finish on the model they started on; the old model
is freed when the last of them ends.

After `POST /admin/models/unload`, generation endpoints answer `503`
with `"type": "model_not_loaded"`, `GET /v1/models` is an empty list,
and `/health` is `unavailable` (503). Adapters named by `--lora` are
attached to every checkpoint a load brings in, or the load is refused by
name. With `FRINK_PAGED_KV_BLOCKS` a model whose KV rows do not fit the
store the server started with is refused too, and the old one serves on
([CONFIG.md](CONFIG.md#sharing-pages-between-prompts)).

### Delete

`POST /admin/models/delete` removes a model's files for good: a file, every
part of a split one, or a download's folder. `id` and `path` are both as
`GET /admin/models` gives them, and a pair that does not match is a `404`,
since an id can pass to another file of the same name. Only what lies in
the model directory can go; a file elsewhere and a safetensors checkpoint
directory are a `400`. It is a `409` while the model is loaded, is what a
sleeping server wakes up with, serves as the loaded model's projector or as
the draft model, and while any model loads.

### Tasks

```jsonc
{"tasks": [{"task_id": "dl-2", "kind": "download",   // download | load
  "label": "Downloading *Q4_K_M.gguf from unsloth/Qwen3-0.6B-GGUF",
  "status": "running",        // queued | running | done | error | cancelled
  "error": null, "started_at_ms": 1786717917646, "updated_at_ms": 1786717925031,
  "progress": {"fraction": 0.126, "bytes_done": 50198634, "bytes_total": 396705472,
    "rate_bytes_per_s": 9802506.2, "eta_seconds": 35.3,
    "state": "stable"}}]}     // warming | stable
```

- Timestamps are server Unix epoch milliseconds. `done`, `error` and
  `cancelled` are terminal.
- `rate_bytes_per_s` and `eta_seconds` are `null` while `state` is
  `warming` (until the rate window holds at least 3 samples spanning at
  least 3 s). `fraction` is available immediately.
- Cancellation is cooperative: the task reaches `cancelled` once a
  worker acknowledges it. A download stops within one chunk and keeps
  its `.part` file for a resume. A load cannot be interrupted mid-mmap,
  so a cancel during one discards the result. Cancelling a finished task
  is a `409`; an unknown id is a `404`.

### Download

Fetches one model from the Hugging Face Hub into the model directory.
`file` is a path within the repo, or a `*` glob resolved against its file
list, folders included. A glob that matches several models fails the task
with their names; projectors, drafts and imatrix files count only when no
model matches. Any part of a split model
(`…-00002-of-00003.gguf`) stands for all of it: one task fetches every
part, with one progress over their whole size.

A single file at the top of a repo is saved under its own name. A split
model, or one in a folder, gets a folder of its own named
`<model>-<digest>`, the digest being of the repo and the path, so builds
that call their file the same do not collide. `frink-download.json` in it
says where it came from. It is filled as `<folder>.part` and renamed after
the last byte, so an unfinished model is not listed.

Bytes land in `<target>.part`. The same request after a cancel, a failure
or a restart keeps the parts that are whole and resumes the last with
`Range`, or restarts that file cleanly if the server answers `200` instead
of `206`. If the size of any part has changed since, all are fetched again.

Validation: each `repo` segment may contain only letters, digits, `-`,
`_` and `.`. `file` must end in `.gguf`, and no segment of it may be empty,
start with a dot or contain `\`, `:`, `?`, `#`, `%` or a control character.
Its folders are never made on disk. No model directory is a `412`. The same
request twice is a `409`, and a second download to a place that is being
written, or that exists, fails by name.

Set `HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`) for gated repos, and
`HF_ENDPOINT` for a mirror.

### Stats

```jsonc
{"uptime_seconds": 43, "requests_total": 1, "errors_total": 0,
 "cache_hits": 0, "cache_misses": 1, "tokens_prompt_total": 17,
 "tokens_generated_total": 24, "last_request_age_seconds": 0.02,
 "generating_now": 0,           // decoding right now, not a queue depth
 "queue_depth": null, "queue_rejected_total": null,
 "recent": [{"request_id": "chatcmpl-b28a1aeab8f8000000",
   "at_ms": 1786718007013, "route": "/v1/chat/completions",
   "model": "Qwen3-0.6B-Q4_K_M", "status": 200,
   "prompt_tokens": 17, "completion_tokens": 24,
   "ttft_ms": 6586.2, "duration_ms": 23603, "decode_ms": 17004.8,
   "cached_tokens": 0,          // absent without a prefix cache, as in usage
   "stream": false,
   "acceptance_length": 1.6,    // absent when the request did not draft
   "draft_accept_rate_per_position": [0.81, 0.62, 0.37],
   "via_api_key": "key-4f21a0c3", "client": "frink-studio"}]}
```

- `recent` is the last 200 requests, keyed by the `request_id` the
  response carried.
- `duration_ms` includes queue wait, prefill and decode; `decode_ms` is
  the decode loop alone. `decode_ms` and `ttft_ms` are `null` when not
  timed or served from cache.
- Recorded routes: every generation route (streamed or not, rejections
  included), `/v1/embeddings`, `/v1/rerank`, `/v1/score`, tokenize and
  detokenize (under the path the client called). Tokenize and
  detokenize carry no token counts, because `tokens_prompt_total` counts
  only tokens put through a forward pass. `/v1/embeddings` counts its
  prompt tokens and has `decode_ms: null`.
- `queue_depth` and `queue_rejected_total` (rejected by the queue cap
  since start) are `null` when continuous batching is off.
- `model` is the model that answered, as `/v1/models` reports it, never
  the request's `model` string. `null` means nothing was loaded (a 503
  row).
- `via_api_key` is a per-process salted fingerprint of the
  `Authorization: Bearer` key: stable within one run, meaningless across
  restarts. `null` means no Bearer header (including `x-api-key`
  requests and servers without `FRINK_API_KEY`).
- `client` is the unauthenticated `X-Frink-Client` header, kept to 32
  label characters. Frink Studio sends `frink-studio`.

### Experts

A mixture-of-experts model has many small networks, the experts, in most of
its layers, and a router that picks a few of them for each token.
`GET /admin/experts` says which it picked. Without a query it answers once:

```jsonc
{"model": "LFM2.5 8B A1B", "load_id": 0,     // another number at every load
 "layers": [{"block": 2,                     // the layer's index in the file
   "experts": 32, "used": 4,                 // how many it has, how many a token uses
   "uses": [118, 0, 41 /* … */],             // one an expert, since the load
   "partial": true}],                        // some choices were not counted
 "placement": {"device": "metal",            // cpu, metal, cuda, …
   "on_cpu": null,                           // what stays on the CPU, or why it is all there
   "shared_memory": true},                   // CPU and GPU use the same memory
 "file_bytes": 5042339840,                   // every part of a split file
 "store": {                                  // null when the experts are not streamed
   "budget_bytes": 1073741824, "experts_bytes": 4731174912,
   "counters": {"hits": 91, "misses": 37, "evictions": 0, "bytes_read": 230686720},
   "held": {"bytes": 230686720,
     "layers": [[0, "0500a010"]],            // [index into layers, bitmap]
     "reading": [[1, 7]]}}}                  // [index into layers, expert]
```

A bitmap has two hex digits a byte, and expert 0 is the lowest bit of the
first byte. `reading` holds the reads that were started ahead of their use; a
read nobody announced does not show. `held` is null while the store is busy.

After a start with a saved profile (`FRINK_EXPERT_PROFILE`) the empty room is
filled in the background with the experts earlier runs used most. They appear in
`held` as each arrives. Their reads are in neither `reading` nor the counters,
which hold only what answers asked for, so `held` can grow while `bytes_read`
stays at 0. `uses` starts at 0 all the same: it counts this load alone.

A model without routed experts has no `layers`. When the experts are not
streamed (`FRINK_EXPERT_CACHE_BYTES`) there is no `store`: the weights are mapped
from the file or copied whole, and which pages of a mapped file are in memory
at a moment only the system knows.

`?stream=true` answers with server-sent events. The first has `"type":"view"`
and the object above. After it, at most ten a second and only when something
moved:

```jsonc
{"type": "change", "at_ms": 1200,            // since the stream began
 "uses": [[0, [3, 2, 17, 1]]],               // layer, [expert, more uses, expert, more uses]
 "counters": null,                           // or all four again
 "held": {"bytes": 236978176, "layers": [[0, "0500a014"]], "reading": []}} // or null
{"type": "idle"}                             // after 15 s without news
{"type": "end", "reason": "swapped"}         // swapped | unloaded | asleep | shutdown
```

`held` comes at most twice a second and names only the layers whose bitmap
changed.

- The counts are the whole server's. Requests that run at once are counted
  together, and a drafted token that is thrown away counts too. An answer from
  the response cache counts nothing: the model did not run.
- Watching changes no token, and neither what the expert store evicts nor
  where experts are placed.
- `partial` is set once some choices went uncounted. The paths that route a
  whole batch on the device report their choices only while a stream is open:
  Metal prompt processing, batches of requests on Metal, greedy steps chosen
  on the device, Qwen4, GLM-5.3-Flash, ZAYA1, Metis 1.6, GLM-5.2, GLM-5.4, Kimi Linear, Kimi K3 (GGUF), Kimi K3.1, Ling 3.0, Raon-1 mini, Xing 4.0, Hy4, Hy4 Flash, DeepSeek-V3.2, dots3-note and Mistral Large 4 on Metal, and the Inkling 2, Kimi
  and DeepSeek-V2 family engines everywhere. K2-Horizon's value experts,
  a second router, are not reported at all. What CUDA, ROCm and Vulkan report was not checked.
- A stream is not a request to the server's statistics, and does not keep a
  model in memory. It ends when its model goes. `shutdown` is said by a server
  that stops in order (`--exit-on-stdin-close`); one that is killed just cuts
  the line.
- Eight streams may be open at once; the next is a `429` of type
  `too_many_watchers`. A stream of a model without routed experts is a `409` of
  type `no_routed_experts`. Without a model both forms are a `503`.

## Cache pools and a clean stop

`GET /v1/cache/status`:

```json
{"state": "ready",
 "kv": {"num_pages": 512, "used_pages": 40, "evictable_pages": 0, "page_size": 256, "num_tokens": 131072},
 "moe": null, "mamba": null, "swa": null, "resizable": ["kv"]}
```

`kv` is `null` with no shared KV pool (`FRINK_KV_POOL_BLOCKS` unset;
every request allocates privately). `moe`, `mamba` and `swa` are always
`null`: frink has no such pools.

`POST /v1/cache/rebuild` with `{"kv": <tokens>}` re-budgets the shared
KV pool on a live engine. Every check runs before anything is freed, so
a refused rebuild changes nothing. llama.cpp has no counterpart; its KV
is sized once at startup.

| Case | Answer |
|---|---|
| names `moe`, `mamba` or `swa`; missing `kv`; target below one page; no pool | 400 |
| target costs more than `FRINK_KV_BYTE_BUDGET`, when the pool was sized from one | 400 naming both byte figures. A pool sized with `FRINK_KV_POOL_BLOCKS` has no byte ceiling |
| target below the pages in-flight requests hold | 409 naming the floor in tokens |
| a rebuild already running, or a stop | 409 |
| a previous rebuild failed and latched the engine | 503 |
| success | clears the prefix cache, says so in `prefix_cache_invalidated` |

While a rebuild runs, generation requests answer 503 with
`type: "cache_rebuilding"`.

`POST /v1/admin/prepare-stop` closes admission and, once no generation
is in flight, seals the token totals:

```json
{"model_id": "…", "prompt_tokens_total": 1234, "completion_tokens_total": 5678,
 "uptime_s": 3600, "drain_complete": true}
```

Call it before signalling the process. While generations still run it
answers 503 with `drain_complete: false` and the `active` count, and
admission stays closed; retry. Sealing is idempotent, so a retry returns
the same numbers. With `FRINK_ACCOUNTING_OUTBOX` set, the totals are
also written as `<dir>/<id>.json` before the response, which then
carries `receipt_id` and `receipt_status`; a failed write is a 500 with
`retryable: true`. `drain_timeout_s` and `abort_timeout_s` are accepted
and not used. Generation requests after the call answer 503 with
`type: "server_stopping"`.

## Embeddings

Two things can answer `POST /v1/embeddings`:

| Source | How it is loaded | Default pooling | Normalized |
|---|---|---|---|
| An embedding model (BERT family, `llama-embed`, `gemma-embedding`, `gemma-embedding2`, `t5encoder`) | `FRINK_MODEL_PATH` at an encoder GGUF, `/admin/models/load`, or `FRINK_EMBEDDING_MODEL_PATH` beside a generative model | the checkpoint's own `pooling_type` (`CLS` for every BGE) | yes (L2) |
| A decoder's hidden states | whatever generative model is loaded | `mean` | no |

The decoder path is best effort: that model was not trained for
sentence embeddings. `embedding_type` overrides the default: `mean` and
`last` on both, `cls` on the encoder only. `none` and `rank` are refused
on both (`rank` is served by [Reranking](#reranking)).

### An encoder as the served model

`FRINK_MODEL_PATH=bge-small-en-v1.5-q8_0.gguf` works; the file's
`general.architecture` decides the loader. `GET /v1/models` then reports:

```json
{"id": "bge-small-en-v1.5", "object": "model", "frink_model_kind": "embedding",
 "frink_endpoints": ["/v1/embeddings"], "frink_n_embd": 384, "frink_pooling": "CLS",
 "frink_context_length": 512, "frink_tokenizer": "gguf-wordpiece"}
```

`frink_endpoints` lists `/v1/rerank` instead when `pooling_type` is
RANK. `GET /health` is `ready`. Every generation endpoint
(`/v1/chat/completions`, `/v1/completions`, `/completion`,
`/v1/messages`, `/v1/responses`) answers `501` naming the model:

```json
{"error": {"type": "unsupported", "param": "model",
  "message": "the loaded model 'bge-small-en-v1.5' is an embedding model (bert encoder, 384 dims, pooling CLS). An encoder has no output head, so it cannot generate text at all. There is no next token for it to predict. POST /v1/embeddings to use it, or load a generative checkpoint."}}
```

`/v1/tokenize` and `/v1/detokenize` work on an encoder. `add_special` is
a no-op there (the encoder wraps its own `[CLS]`/`[SEP]`, the tokens
`usage.prompt_tokens` counts). Every route that needs a decode refuses.

Encoder architectures that load
(`frink_models::bert_gguf_loader::ENCODER_ARCHS`): `bert`, `nomic-bert`,
`nomic-bert-moe`, `jina-bert-v2`, `jina-bert-v3`, `modern-bert`,
`neo-bert` and `eurobert`. Their tokenizer may be WordPiece or any other a
decoder may have here, such as the Unigram one of the XLM-RoBERTa models;
the tokens around a text are then the ones the file's flags ask for.
`llama-embed`, Llama's layers without an
output head, loads as well, with any tokenizer a Llama model may have. Its
tokens see the text both ways or only back, as the file's
`attention.causal` says, and its BOS and EOS are added as llama.cpp adds
them. So do `gemma-embedding` (EmbeddingGemma) and `gemma-embedding2`, whose
tokens always see the text both ways. The dense layers a `gemma-embedding`
file may have run after whichever pooling is used.

`t5encoder`, T5's encoder alone, loads too. A token does not see the ones
after it unless the file sets `t5encoder.attention.causal` to false, as in
llama-server. A whole T5 (`t5`) is refused: llama-server never runs its
encoder over a text prompt, so its answer would not depend on it. `frink -m`
runs one.

A file with no `pooling_type`, or NONE, has a vector for every token and
none for the text. `/v1/embeddings` answers `400` until the request names
an `embedding_type`, and `/v1/score` answers `400`.

The other embedding architectures upstream
builds, the decision-head scorers, refuse by name;
`frink_models::embedding_model::NOT_YET` is that list.

## Reranking

`POST /v1/rerank`, and llama.cpp's `/rerank` on the same handler, score
with the checkpoint's own classification head (`cls` / `cls.output`).
The route never substitutes cosine similarity of embeddings.

Request `{"model"?, "query", "documents": [...], "top_n"?,
"return_documents"?}`. Response `{"object": "list", "model", "results":
[{"index", "relevance_score", "document"?}], "usage"}`, best first.

- `index` is the position in the request's `documents`.
- Ties keep request order.
- `top_n` clamps to `documents.len()`; `top_n: 0` returns no results.
  An empty `documents` or `query` is a 400.
- Needs an encoder GGUF with a rank head, through `FRINK_MODEL_PATH` or
  `FRINK_EMBEDDING_MODEL_PATH`; anything else is a 501 naming the model.
- `/v1/embeddings` against a rank-head checkpoint refuses and points
  here.

The head reads the CLS row, or the mean of the rows for `modern-bert` and
for a file whose `classifier.pooling_type` says so.

A file with a rank head and a chat template of its own for the pair
(`tokenizer.chat_template.rerank`) is refused at load, since frink does not
render it (#1149).

With any tokenizer but WordPiece the pair is what llama-server builds: BOS, query, EOS, SEP,
document, EOS, each one if the file's flag for it is on, and all of it in
segment 0.

With WordPiece the pair is encoded as `[CLS] query [SEP] document [SEP]`, query in
segment 0 and document in segment 1, as HuggingFace does. llama.cpp
sets every token type to zero, which reorders results (on "How many
people live in Berlin?" the population document ranks first with
segments 0/1 and fifth with all zeros). A reranker whose token-type
table has fewer than two rows, or an encoder with no two-segment input
form, is refused at load.

Verified against `ms-marco-MiniLM-L6-v2`: scores match a NumPy
transcription of `BertForSequenceClassification` to 4e-3 and the order
matches HuggingFace on four query sets.

### Which head ran, and why it changes the scale

Each rerank response reports `frink_score_head`. Read it before
thresholding on an absolute score:

| `frink_score_head` | Meaning | Range on `ms-marco-MiniLM-L6-v2` |
|---|---|---|
| `classifier(tanh(pooler(cls)))` | The full head the checkpoint was trained with | about plus or minus 11 |
| `classifier(cls)` | The classifier alone, no pooler in the file | about plus or minus 0.2 |

The order is the same; the scale is not, so a `relevance_score > 0.5`
threshold from elsewhere never fires in the second regime. A load-time
note says the same to the operator.

Every published GGUF is the second regime: llama.cpp's converter drops
the pooler (`conversion/bert.py`, `BertModel.filter_tensors`). Under
llama.cpp's naming the pooler slot is `cls` and `cls.output` is the
classifier (`src/llama-graph.cpp`). frink reads `cls` when present and
never invents one. A missing pooler is a note, not a refusal, because
some checkpoints (`jina-reranker-v1-tiny-en`) really have none.

### Getting the first regime: `frink splice-pooler`

`frink splice-pooler` (see `docs/CLI.md`) writes a GGUF carrying the
pooler from the checkpoint's own safetensors. The two files are tied by
comparing their classifiers element-wise to within the GGUF's storage
precision, not by `general.name` (the published
`ms-marco-MiniLM-L6-v2-Q8_0.gguf` names the L12 model). A pooler from
another checkpoint is refused naming the element that disagrees.

Measured on `ms-marco-MiniLM-L6-v2`, four query sets, seventeen pairs,
against `scripts/rerank_reference_ms_marco.py` (`hf` rows):

| | `relevance_score` range | largest deviation from HuggingFace | orderings |
|---|---|---|---|
| converter's GGUF, `classifier(cls)` | about `-0.25 .. 0.15` | not comparable (a different function) | 4 of 4 match |
| spliced, `classifier(tanh(pooler(cls)))` | `-11.19 .. 10.93` | `0.051` | 4 of 4 match |

llama.cpp also runs the pooler on the spliced file (its `build_pooling`
RANK arm reads `cls`); its scores still differ by the all-zero token
types.

## Errors that retrying will not fix

Two ceilings do not move with load. Hitting one is a `400`, never a
`503`, because an idle server would answer the same way.

```json
{"error": {
  "message": "context_length_exceeded: prompt is too long: 9000 tokens > 8000 maximum",
  "type": "invalid_request_error", "code": "context_length_exceeded",
  "binding": "context_length_exceeded",
  "estimated_bytes": 4718592000, "limit_bytes": 4194304000,
  "positions": 9000, "positions_limit": 8000}}
```

`code` (copied in `binding`) names the ceiling:

| `code` | When | Fix |
|---|---|---|
| `context_length_exceeded` | The prompt alone reaches the per-request ceiling (`FRINK_CB_MAX_CONTEXT`, or the one derived from device memory at load). The message reads `prompt is too long: N tokens > M maximum`, the wording Claude Code and OpenClaw match on (the Anthropic wire has no code for it). A `prompt + max_tokens` that overflows the position counter gets the same code | A shorter prompt. `max_tokens` is already clamped |
| `device_memory_budget_exceeded` | The prompt plus the clamped `max_tokens` (with several choices under continuous batching, the prompt and one token for each) needs more KV than the whole budget (`FRINK_CB_KV_BLOCKS` under continuous batching, `FRINK_KV_POOL_BLOCKS` on the private loop) | A lower `max_tokens`, fewer choices or a shorter prompt; server side, more KV blocks or a smaller model |

`estimated_bytes` and `limit_bytes` are the KV cost of the request and
of the ceiling, priced as `frink inspect-plan` prints. The per-request
ceiling is checked first.

A model whose numbers leave their range is a `500`: its scores hold a NaN or
+infinity, or nothing finite, or a vector or score for a text is not finite.
The message names the position and the backend, and says so where the scores
are a drafter's, in which case the server works without that drafter. A
stream ends with an error event after the text already sent. Under
continuous batching only that request ends.

Momentary pressure is a `503` with `Retry-After`, counted separately in
`/metrics`. Every `503` carries `Retry-After: 1` unless the handler set
its own.

## Special tokens in the text

On `/v1/completions`, `/completion` and `/infill` a token the vocabulary
types `CONTROL` or `UNKNOWN` has no text in the answer, as in
llama-server: a model that writes `<think>` as a control token answers
without it. `--special` ([CLI.md](CLI.md#sampling-defaults)) or
`skip_special_tokens: false` writes it. A `USER_DEFINED` token is always
written. A hidden token still counts in `usage`, and a grammar still
reads it.

In `logprobs` a hidden token of the answer is `""`, drawn or an
alternative, as in llama-server. `top_logprobs` on `/v1/completions` is
keyed by text, so of several hidden alternatives only the likeliest is
there; `return_tokens_as_token_ids` names each. The tokens of an echoed
prompt, and `prompt_logprobs`, keep their text.

The chat routes write every special token, because the reasoning and
tool-call parsers find their markers in the text. llama-server writes
only those the chat format names (`preserved_tokens`), so another control
token inside a chat answer is in `content` here and not there. Its
`logprobs` alternatives are `""` for every such token; here they have
their text.

A Kimi K3 directory is the exception: its tokenizer has no text for any
special token, whatever is asked.

## Stop sequences

A stop sequence is matched at two levels:

1. Token level. A stop string that is exactly one token (`<|im_end|>`,
   `<end_of_turn>`, `<|eot_id|>`) is matched on the id before
   detokenizing; the token never enters the answer or `usage`.
2. Text level. Everything else is matched on emitted text. Only an
   actual partial match is withheld, and it is released when the answer
   ends if the match never completes.

A token hidden from the text ([above](#special-tokens-in-the-text)) is
still matched at the token level. llama-server matches text only, so
there a stop string that is a hidden token never stops.

A partial match never reaches the wire. On the OpenAI routes a stop
string reports `finish_reason: "stop"` and is trimmed from the answer.

On `/v1/messages` a caller's stop string reports
`stop_reason: "stop_sequence"` with `stop_sequence: "<the string>"`, on
the buffered body and in the terminal `message_delta`. Except:

- a stop the server added (the template's end-of-turn marker) reports
  `end_turn`;
- a truncated generation reports `max_tokens`, and one that produced
  tool calls reports `tool_use`.

## Cancellation

Both ways set the same server-side flag:

1. Drop the connection, streamed or buffered. The generation stops at
   the next token, unless the stream was opened with `stream_resumable`
   (see [Resumable streams](#resumable-streams)).
2. `POST /v1/cancel` with the request's id, behind `FRINK_API_KEY`. From
   a browser, send it with `keepalive: true` so it survives page unload.

```bash
curl -s http://127.0.0.1:8383/v1/cancel \
  -H 'Content-Type: application/json' \
  -d '{"request_id":"chatcmpl-…"}'
```

The answer is `200 {"request_id":"…","cancelled":true,"detail":"…"}`
when a live generation was signalled, and `404` with `"cancelled":
false` otherwise.

A cancelled stream ends with `finish_reason: "cancelled"` (not an OpenAI
value). Tokens already decoded are kept and counted in `usage`.
Continuous-batching requests stop wherever they are (queued,
mid-prefill or decoding) at the scheduler's next step. The flag is read
between tokens, so a forward pass already running completes. It is also
read before each image, or tile of one, is encoded.

| Route | Id the cancel takes |
|---|---|
| `/v1/chat/completions`, streamed | the `chatcmpl-…` id in the first chunk |
| `/v1/messages`, streamed | the `request-id` response header; the `message_start` id is a per-message `msg_…` the cancel registry does not know |
| `/v1/responses`, `/completion`, streamed | registered, but neither wire states the id; drop the connection |
| `/v1/completions` | none; it is buffered: drop the connection |

## Ending a thought

A chat stream started with `reasoning_control: true` can be told to stop
thinking and answer, with the `id` its chunks state:

```bash
curl -s http://127.0.0.1:8383/v1/chat/completions/control \
  -H 'Content-Type: application/json' \
  -d '{"id":"chatcmpl-…","action":"reasoning_end"}'
```

The sampler then forces the closer at its next token, as it does when
`reasoning_budget_tokens` runs out. The answer is `200 {"success": true}`, or
`"success": false` with a `message` when no such completion is running or it was
not started with `reasoning_control`. A missing `id` or another `action` is a 400.
A stream that is not inside a thought goes on unchanged.

The formats that refuse `reasoning_budget_tokens` have no closer to force: there
the answer is `"success": false`, where llama.cpp says `true` and does nothing.

## Keepalives

Every streamed endpoint sends a keepalive after 15 seconds of silence,
including the wait before the first token. Every keepalive is a data
frame, never an SSE comment, so a client's stream-idle timeout sees it.

| Endpoint | Keepalive frame |
|---|---|
| `/v1/chat/completions` | a `chat.completion.chunk` with an empty delta |
| `/v1/stream/{id}` (replay) | an id-less chunk with `choices: []` |
| `/v1/responses` | `response.in_progress` |
| `/v1/messages` | `ping` |
| `/completion`, `/infill` | a partial frame with empty `content` and `"stop": false` |

A replay never re-delivers keepalives, and the replay keepalive carries
no `id:`, so it is outside the `Last-Event-ID` sequence.

Streamed responses carry `X-Accel-Buffering: no` beside
`Cache-Control: no-cache`, so nginx-style proxies do not buffer
`text/event-stream`. Because keepalives flow every 15 s, measure a stall
timeout against bytes received, not tokens.

## Resumable streams

`id:` lines are emitted only where a replay buffer exists. A
`/v1/chat/completions` request asks for one:

```jsonc
{"model": "...", "messages": [...], "stream": true, "stream_resumable": true}
```

Every event then carries `id: {request_id}:{n}`, and the first also
carries `retry: 1500`. Two ways back in, both behind `FRINK_API_KEY`:

```bash
# Reconnect over SSE, continuing after the last event seen
curl -N http://127.0.0.1:8383/v1/stream/chatcmpl-… \
  -H 'Last-Event-ID: chatcmpl-…:41'

# Or drain the same buffer over plain JSON
curl "http://127.0.0.1:8383/v1/stream/chatcmpl-…/poll?from=42"
# {"request_id":"…","events":[{"index":42,"data":"{…}"}],
#  "next_index":43,"done":false}
```

`data` is the exact payload the stream sent, `[DONE]` included. `done`
is `true` only once the generation has ended and the buffer is drained.
A poll waits up to 10 s for the next event.

With `stream_resumable`, a dropped socket does not cancel: the
generation keeps running into the buffer, and `POST /v1/cancel` is its
stop path.

| Bound | Answer |
|---|---|
| Replay window 1 MiB per stream; oldest events dropped past it | asking for an evicted position is `410 replay_window_lost` |
| A finished stream is kept 120 s; at most 64 streams, oldest finished evicted first (a live stream never is) | an unknown or forgotten id is `404 stream_not_found` |
| `Last-Event-ID` naming a different request | `400 bad_last_event_id` |

## Continuous batching

Concurrent requests share one batched decode worker (llama.cpp's slot
model): many in-flight sequences, one `forward_multi_seq` step per tick.

Off by default on every backend. `--cont-batching` / `-cb`,
`-np N` / `--parallel N` (which also caps in-flight sequences at N) or
`FRINK_CONTINUOUS_BATCHING=1` turn it on. Without it, requests run one
at a time on the private decode loop.

On Metal a step of the batch is one command buffer for all its requests,
each attending over its own KV on the device (#1081). That takes a model
whose every layer the prefill stack runs: weights with a Metal matrix
kernel, floats included, and attention, dense or routed FFNs of the shapes in
[`KERNELS.md`](KERNELS.md). Any other model, and any model on the paged
store, attends on the host in the batch, which is much slower at long
context. The matrix kernel follows the number of rows in the step, by
ggml-metal's rule (#902), so a greedy answer can part from the one given
alone where two tokens nearly tie. How the device batch compares with the private loop has not been
measured, so it stays off unless asked for.

It serves the generic GGUF decoder only; the dedicated engines stay on
the private loop. On the contiguous KV path, a KV pool
(`FRINK_KV_POOL_BLOCKS`) or a prefix cache (`FRINK_PREFIX_CACHE_ENTRIES`)
also keeps requests on the private loop; the paged KV store lifts that
(see [`CONFIG.md`](CONFIG.md)). Streaming emits tokens as sampled, in
the same SSE shape.

A request field means the same in the batch as on the private loop, or is
refused by name. The batch keeps no logits for the prompt's positions, so
`prompt_logprobs`, and `echo` with `logprobs`, are a 501 there.

`n` and `best_of` are one request in the queue and one prefill. It is
admitted once there is a seat, and the KV of a whole answer, for every
choice; each is then a row of its own, which samples, stops and is
preempted alone. `max_tokens`, sent or left out, is cut so that every
choice fits: to the room after the prompt in an equal share of the KV
blocks, and on the paged store in its share of the pages, where whole
pages of the prompt are counted once. With one choice only the context
limit cuts it. An error in one choice fails the request, and a cancel
ends them all. More choices than `-np` (`FRINK_CB_MAX_SEQS`) are a `400`
that names it, and so is a prompt that leaves a choice no room for a
token (`device_memory_budget_exceeded`). Choices draft as any row does,
streamed or not; on the private loop streamed ones do not.

Prefill is chunked. Each tick runs one prefill chunk (round-robin across
waiting prompts) plus one decode step over every in-flight row. The
chunk is at most `FRINK_CB_PREFILL_CHUNK` (default 128), further limited
to what is left of `FRINK_CB_MAX_BATCH_TOKENS` (default 256) after the
decoding rows, with a floor of 16 prompt tokens per tick.

A row's token is chosen before the step that feeds it. Its text is
decoded, held to the stop strings and sent while that step runs, so the
device does not wait for it (`FRINK_CB_OVERLAP`). A `stop` string is
therefore met one step late and that step is thrown away; the answer and
its `usage` are the same.

On Metal the next step can also be launched before the last one's tokens
are read, because the device chooses them. That takes a batch whose every
row has `temperature` 0 and no grammar or JSON mode, penalty, `logit_bias`,
`logprobs` or reasoning budget, contiguous KV, and no drafting: start the
server with `--spec-type none`, since it drafts by prompt lookup otherwise.
The model's embedding table has to be quantized, and nothing may follow its
head (Gemma-2's cap, Granite's scale, an output bias). A row that ends costs
one step at most. A batch that does not qualify runs its steps one after
another, with the same answers.

`FRINK_CB_MAX_SEQS` caps in-flight sequences, counting prompts still
prefilling, each once per choice. `FRINK_CB_MAX_QUEUE` (default 512) caps requests waiting for
admission; past it a request gets a `503` with `Retry-After`, and the
body names the queue depth, the cap and `retry_after_seconds`.
Admission is first in, first out, except that a job whose prompt the
radix prefix cache already holds may jump ahead: only the first eight
waiting jobs are considered, and no job is passed over more than four
times. `priority` is the primary axis of that choice (absent or `null`
is `0`): the highest-priority job in the eight-job window goes first,
cache depth breaks ties within a priority class, full ties keep arrival
order, and the four-skip anti-starvation bound still wins over priority.
When preemption is enabled (`FRINK_CB_PREEMPT_AFTER_TICKS`), eviction
prefers the lowest-priority eligible decoding row (ties newest-first)
and never evicts a row whose priority is strictly higher than the
waiting request's. `priority` is client-chosen, up to the limit
`FRINK_API_KEY_MAX_PRIORITY` sets for the client's key; a key without a
limit can claim the top slot.

`-b N` / `--batch-size N` and `-ub N` / `--ubatch-size N` set the
prefill chunk on both decode paths (`FRINK_CB_PREFILL_CHUNK` here,
`FRINK_CHUNKED_PREFILL` on the private loop). With one prefill stage,
the two resolve as llama.cpp resolves them
(`src/llama-context.cpp:265`): the smaller of whichever was named.

## Serving telemetry

`GET /v1/stats` is one object for a status bar: `model`, `state`,
`uptime_s`, recent throughput (`throughput.decode_tps`,
`throughput.prefill_tps`), request counts and latencies
(`requests.active`, `completed`, `aborted`, `p95_ms`, `ttft_mean_ms`,
`prompt_tokens_total`, `completion_tokens_total`), pool gauges
(`pools`) and the live memory footprint (`memory`, `null` when it cannot
be read).

Both decode paths (the private loop and `FRINK_CONTINUOUS_BATCHING`)
feed the two rates, for streamed and buffered requests alike.
`prefill_tps` counts prompt tokens actually computed, so a prefix the
cache served is not in it; `decode_tps` counts completion tokens as
they are committed. Each is tokens over the span from the oldest sample
in the last 5 seconds to now, so an idle server decays to `0.0`.
`active` counts generations in flight on either path, queued for the
batch worker included; `completed` counts those answered and `aborted`
those answered after a cancel (`POST /v1/cancel` or a dropped stream).
A generation that failed is in neither, and a reply the response cache
served ran no generation and is in none of the three. The token totals
are summed from each finished request's `usage`.

`pools.kv_pages` is the shared KV pool (`used`, `total`, `evictable`,
`page_size`); `pools.prefix_cache` is what paged KV's prefix tree holds,
in tokens across every cache salt (`tokens`, `locked` by live requests,
`evictable` back to the store when it runs short, `page_size`). Each is
`null`, never a zero row, on a deployment without that pool:
`kv_pages` without `FRINK_KV_POOL_BLOCKS` or `FRINK_KV_BYTE_BUDGET`,
`prefix_cache` without `FRINK_PAGED_KV_BLOCKS`. `window_slots` and
`state_slots` are always `null`.

`GET /v1/requests?since=<cursor>&limit=<n>` pages the `/admin/stats`
request ring (rows as in [Stats](#stats)) and answers
`{"requests", "next_cursor", "missed", "total"}`. Pass `next_cursor`
back to read each row once; `missed` counts rows that left the ring
unread. `limit` defaults to, and is capped at, 200.

`GET /cache/stats` reports the response cache's counters and the prefix
cache's (`null` without `FRINK_PREFIX_CACHE_ENTRIES`).

`GET /metrics` is Prometheus text. With a batcher active it reports
`frink_prefill_chunks_total`, `frink_prefill_tokens_total`,
`frink_decode_steps_total`, `frink_scheduler_queue_depth`,
`frink_scheduler_queue_rejected_total`, and the configured caps
`frink_scheduler_max_seqs` (`-np`; 0 when unlimited) and
`frink_scheduler_prefill_chunk` (`-ub`). On every deployment:

| Family | Type | What |
|---|---|---|
| `frink_prompt_tokens_total` | counter | prompt tokens |
| `frink_prompt_tokens_cached_total` | counter | prompt tokens the prefix cache served. Over `frink_prompt_tokens_total`, the hit rate in tokens |
| `frink_generation_tokens_total` | counter | completion tokens |
| `frink_time_to_first_token_seconds` | histogram | request to first token, for the requests that timed it |
| `frink_time_per_output_token_seconds` | histogram | decode time over completion tokens |
| `frink_request_duration_seconds` | histogram | the whole request: queue wait, prefill and decode |

A histogram counts a request only when the request measured that field.

## Slot save and restore

llama.cpp's `POST /slots/{id_slot}?action=save|restore`, so a long
system prompt survives a restart. Route, `action` query, gate and
response fields are llama.cpp's (`tools/server/server.cpp:273`,
`server-context.cpp:4536-4567`, `server-task.cpp:1570-1592`).

```bash
FRINK_PREFIX_CACHE_ENTRIES=8 frink-server -m model.gguf \
  --slot-save-path ./slots --port 8383

# Prefill a prompt into the prefix cache and write ./slots/system.fslot
curl -s -X POST 'http://127.0.0.1:8383/slots/0?action=save' \
  -H 'content-type: application/json' \
  -d '{"filename":"system.fslot","prompt":"You are a terse assistant ..."}'
# {"id_slot":0,"filename":"system.fslot","n_saved":83,"n_written":5953021,"timings":{"save_ms":297.5}}
# ... restart the server ...
curl -s -X POST 'http://127.0.0.1:8383/slots/0?action=restore' \
  -H 'content-type: application/json' \
  -d '{"filename":"system.fslot"}'
# {"id_slot":0,"filename":"system.fslot","n_restored":83,"n_read":5953021,"timings":{"restore_ms":75.5}}
```

A completion whose prompt starts with those tokens then reports
`cached_tokens: 83` and prefills only the rest, with the same greedy
output as a cold server.

Differences from llama.cpp:

- `id_slot` is bookkeeping: frink builds KV per request and shares
  prefixes through one prefix cache. It is validated (a non-negative
  integer) and echoed.
- `save` takes a `prompt` to prefill (tokenized with BOS as a completion
  would be), instead of saving what the slot last served.
- A model with a recurrent state (Mamba's, a delta net's, RWKV's, a short
  convolution's beside attention) is refused as `unsupported_feature`: the
  file holds K and V rows only.
- A prompt with images (`multimodal_data`) is a `400`: a slot file holds
  text tokens only. llama-server writes its media chunks to the file.
- The file names the LoRA adapters it was computed under, in order, by
  file contents and scale, and a restore under any others is refused as
  `slot_model_mismatch`. llama-server records none, and takes a restored
  slot as computed under the scales of the last request it ran. Both
  actions use the scales in force on the server and wait for a request
  that runs under its own `lora`.
- A file written before adapters were recorded (format version 1) is
  refused as `invalid_slot_file`: save it again.

`action=erase` answers llama.cpp's `{"id_slot": 0, "n_erased": 83}`
(`0` if the slot held nothing) and drops the prefix cache entry for the
prompt that slot id last saved or restored. An entry another slot id
also holds stays, and so does a longer entry that only starts with the
prompt. Erase needs `--slot-save-path` and the prefix cache too.

A restore is refused when the file is not of the served model:

```
400 slot_model_mismatch
refusing to restore ./slots/system.fslot: checkpoint: the slot was saved
under 2b77f720... and this server is serving 3a59835e.... Restoring
attention state computed by other weights does not fail, it answers wrongly
```

The identity is a SHA-256 over the GGUF's metadata (sorted, typed), its
full tensor directory, and 4 KiB from the head and tail of every tensor,
beside the layer count, KV head count, head dimension and KV dtype. The
same model at another quantisation is refused on `checkpoint`; a
different model on `model` or the first differing shape field.
llama.cpp's own slot file (`src/llama-context.cpp:3081-3141`) carries no
identity.

The file is framed with a length-and-digest prefix, so a truncated,
edited or foreign file is refused before parsing. Filenames are a whitelist (`[A-Za-z0-9._-]`,
no leading dot), so a name cannot leave `--slot-save-path`.

Slots work on the generic GGUF decoder. Dedicated engines and a server
without a checkpoint on disk refuse by name. A model whose layers cache
different KV widths, whose K and V heads differ in width, or that caches
an adapter router layer past its last block (`graniteswitch`), is a 501.

### The live listing, `GET /slots`

An array with one object per seat of the continuous batcher (`-np N`
gives N); the first ones, as many as sequences decoding or prefilling,
are busy. `?fail_on_no_slot=1` answers `503 no slot available` when
every seat is busy.

```json
[{"id": 0, "n_ctx": 8192, "speculative": true, "is_processing": true},
 {"id": 1, "n_ctx": 8192, "speculative": true, "is_processing": false}]
```

`n_ctx` is the per-request context ceiling, absent when the model could
not be priced. `speculative` is `true`: a batched row drafts (prompt lookup or
`--model-draft`) except as [Speculative decoding](#speculative-decoding)
lists. `id`
is a position in the listing. Left out, because a seat keeps nothing
after its request: `id_task`, `n_prompt_tokens`,
`n_prompt_tokens_processed`, `n_prompt_tokens_cache`, `params`,
`next_token`, and the debug-only `prompt` and `generated`.

A deployment without seats is a 501: no batcher (continuous batching
off, or a KV pool or prefix cache keeping requests on the private loop),
or a batcher without `-np`. `--no-slots` (`LLAMA_ARG_ENDPOINT_SLOTS=0`)
turns the route off with llama.cpp's 501, `This server does not support
slots endpoint. Start it with --slots`. `--slots` is the default.

## LoRA adapters

llama.cpp's `GET /lora-adapters`, `POST /lora-adapters` and the
per-request `lora` field, over adapters loaded with `--lora` /
`--lora-scaled` (see [`CLI.md`](CLI.md#lora-adapters)).

```sh
frink-server -m model.gguf --lora style.gguf --lora-scaled tone.gguf:0.5

curl localhost:8383/lora-adapters
# [{"id":0,"path":"style.gguf","scale":1.0,"task_name":"","prompt_prefix":""},
#  {"id":1,"path":"tone.gguf","scale":0.5,"task_name":"","prompt_prefix":""}]

# Set the server's scales; an adapter not named goes to 0.
curl localhost:8383/lora-adapters -d '[{"id":1,"scale":1.0}]'
# {"success":true}

# One request under its own scales; the server's are untouched after.
curl localhost:8383/v1/chat/completions -d '{"model":"m",
  "messages":[{"role":"user","content":"hi"}], "lora":[{"id":0,"scale":0.25}]}'
```

- `GET` reports the scale currently applied (0 under
  `--lora-init-without-apply`).
- `POST` takes `[{id, scale}]`; an absent `scale` reads 0. An unknown
  `id` is a 400 naming the range (upstream ignores it).
- A request's `lora` list, as upstream's `construct_lora_list`: each
  named adapter gets its scale, every other one 0 for that request; an
  empty list means the server's scales. Naming an adapter on a server
  that loaded none is a 400; the field on a dedicated engine is a 501.
- A `POST`, or a request whose list differs from the applied scales,
  waits for in-flight generations and runs alone (llama.cpp's
  no-co-batching rule, at server granularity). A request naming exactly
  the current scales runs concurrently.
- The response cache keys on the scales a generation ran under.

## MCP

`--mcp-config PATH` loads server metadata under `frink_mcp` in
`GET /v1/models`. Tool invocation is not wired yet.

## Reasoning content

For a family that reasons inside markers (`<think>`, DeepSeek's DSML
variant, Gemma's channels, MiniMax-M3's namespaced pair, the gpt-oss
harmony `analysis` channel, Olala's, Seed-OSS's `<seed:think>`, Cohere's
`<|START_THINKING|>`, K2 Horizon's `<ifm|think>`), the block is split out of `content` into
`reasoning_content`, on the message and on each streamed delta. The
split the deltas concatenate to is the buffered message's, however the
output was cut into tokens.

For the marker families the output is read as llama.cpp reads it
(`chat-auto-parser-generator.cpp:148`): a block is recognised only at
the start of the output, after optional whitespace, or from the start
when the template opened it. A `<think>` later in the answer is answer
text. A reply that ends inside the opening marker is empty, except on
LFM2, where the piece is text. The whitespace between a marker and the text beside it, and after
the closer, belongs to the marker and is dropped in both modes; the
answer's own leading (when no block came first) and trailing whitespace
is kept.

Gemma 4 is read by its own rule in llama.cpp: thoughts
(`<|channel>thought`) and text may alternate, and every thought goes to
`reasoning_content`. A tool call ends a thought that is still open.

The family comes from the chat template, as in llama.cpp: from the tags
around a replayed thought, or from what its generation prompt writes when
thinking is on. `--alias` does not change it. The model's name is asked
only where the template shows nothing, and never on a Qwen3-Coder template
without `<think>`, whose model does not think. Where neither names a
family there is no reasoning parser, so a literal `<think>` in the output
stays in `content`. Whether a reply starts inside the thought is read from
the prompt. A request's `reasoning_format: "none"` turns the split off for that
request (see the request field table).

### Inkling

Inkling 1 and 2 write a turn as blocks, each opened by
`<|message_model|>` and closed by `<|end_message|>`: a thinking block
(`<|content_thinking|>`), a text block (`<|content_text|>`), or a tool
call (see [Tool-call formats](#tool-call-formats)). The family is chosen
by the chat template's text, as llama.cpp chooses it (both
`<|message_user|>` and `<|content_image|>` in the source), whatever the
served name. The blocks are read as `common/parsers/inkling.cpp` reads
them:

- Thinking blocks concatenate into `reasoning_content`, text blocks into
  `content`, with nothing between them.
- The reply ends at the first byte that is not a block: output with no
  header, a block of another kind, a text block after a call, and a
  call when the request offers no tools (or `tool_choice` is `none`)
  are dropped, not delivered.
- A block cut off by `max_tokens` keeps what it has.
- Inkling 1's template writes the first `<|message_model|>` in its
  generation prompt, Inkling 2's does not; either is read the same.
- With `reasoning_format: "none"` a thinking block stays in `content`
  with its `<|content_thinking|>` and `<|end_message|>`; headers and
  text markers do not.

Inkling's template has no thinking switch. It reads
`reasoning_effort` and writes it as a system line, `Thinking effort
level: N` (`none` 0, `minimal` 0.1, `low` 0.2, `medium` 0.7, `high` and
the default 0.9, `xhigh` and `max` 0.99), and never reads
`enable_thinking`. So, as llama.cpp renders it at the pin,
`reasoning_effort: "high"`, no effort and
`chat_template_kwargs: {"enable_thinking": false}` all render the same
prompt, and `none` renders effort 0, at which the model may still write
a thinking block (usually a shorter one). The request is accepted and
rendered byte for byte as libllama renders it; `/v1/models` says so
with `thinking_off_switch: false`.

`response_format`, `reasoning_budget_tokens` and
`continue_final_message` are 501 on Inkling, by name: llama.cpp writes
the first into its block grammar, which this server's output grammar
does not.

No stop string is added for the family: `<|end_message|>` closes every
block, so the turn ends on the vocabulary's end-of-generation token
(`<|content_model_end_sampling|>`), as llama.cpp ends it. An Inkling 2
GGUF is served on its own engine, on the CPU or Metal (see
[`MODELS.md`](MODELS.md)); `n` > 1 is refused there by name, as on every
dedicated engine.

### Ministral 3 and Mistral 5

Ministral 3, Magistral, Devstral Small, Mistral Large 3 and Mistral 5 think between
`[THINK]` and `[/THINK]` and call tools as `[TOOL_CALLS]name[ARGS]{...}`,
one call after the other. The family is chosen by the chat template's
text, as llama.cpp chooses it: `[SYSTEM_PROMPT]`, `[TOOL_CALLS]` and
`[ARGS]` in the source and no `[CALL_ID]`. A reply is read as
`common/parsers/ministral3.cpp` reads it, on `/v1/chat/completions`,
`/v1/responses` and `/v1/messages`, whole and streamed:

- A thought is read only when `[THINK]` is the first byte of the reply.
  It ends at `[/THINK]` or at `[TOOL_CALLS]`, whichever comes first, so a
  `[TOOL_CALLS]` quoted in a thought ends it. Whitespace inside the
  markers is kept; a thought of nothing else is none. Whitespace before
  the answer is dropped, after it kept.
- Text is everything up to the first `[TOOL_CALLS]`, and comes back
  beside the calls. A marker inside an argument string is part of the
  string.
- The reply ends at the first byte that does not fit: text or whitespace
  after a call, a tool the request did not offer, a call with no
  `[ARGS]`, arguments that are not JSON. What follows is dropped, not
  delivered, and the calls before it stand.
- A call cut off by `max_tokens` keeps the arguments it has, so they may
  not be valid JSON (`{"city": "Ro`), and the reply says `length`. On a
  whole `/v1/messages` answer, whose `input` is an object, they are `{}`.
  A call cut before its `[ARGS]` is dropped.
- Arguments stream as they are written. If they then turn out not to be
  JSON, the whole answer drops the call, but a stream has sent its start:
  the client is left with arguments that do not parse. llama-server ends
  such a stream with an error when the reply also had text, a thought or
  an earlier call.
- With `reasoning_format: "none"` the thought stays in `content` with its
  markers.

### Mistral Small 3.2

Its calls have an id between the name and the arguments,
`[TOOL_CALLS]name[CALL_ID]id[ARGS]{...}`, and the template refuses a
replayed call without one of nine characters. The id is returned as the
model wrote it.

llama.cpp derives this format from the template. At the pin the
derivation goes wrong when it knows the end token `</s>`, which every
checkpoint has: llama-server then fails the calls the template describes,
and its grammar asks for `[ARGS]` before the id as well as after it.
Without an end token, as in llama.cpp's own test of this template, it
derives the format above, and that is what frink reads and enforces.

### LFM2 and LFM2.5

Their calls are written like Python, in one list:
`<|tool_call_start|>[name(key='text', other=3)]<|tool_call_end|>`. They are
read as llama.cpp's `common/parsers/lfm2.cpp` reads them:

- The arguments come back as JSON: `'a'` is `"a"`, `True` is `true` and
  `None` is `null`. JSON's own spelling is read too.
- A call to a tool the request did not offer is returned.
- A thought is read on the templates that have `<think>` (LFM2.5 8B and
  VL). A call inside one is part of the thought.

Where llama-server answers a reply that does not fit with an error, frink
returns the text and the calls in it. Arguments that cannot be read are
returned as far as they go.

### Apriel, Nemotron Nano v2 and MiniMax-M1

Their calls are Hermes' JSON objects between tags of their own: a list in
`<tool_calls>` for Apriel 1.5 and 1.6 and in `<TOOLCALL>` for Nemotron Nano
v2, and one object per line in `<tool_calls>` for MiniMax-M1.

- Two MiniMax-M1 calls written as its template writes them, with a newline
  and no comma between, are both returned. llama-server's grammar asks for
  the comma, and its reader fails the reply without one.
- Where llama-server answers any other reply that does not fit with an
  error, frink returns the text and the calls in it. A block that holds no
  call to an offered tool is not text.
- Apriel 1.6's thought ends at `[BEGIN FINAL RESPONSE]`. The prompt opens it
  with the sentence "Here are my reasoning steps:", which llama-server puts in
  front of `reasoning_content`; frink returns what the model wrote. A call
  inside the thought is part of it, on both.

### GigaChat 3 and 3.1

GigaChat 3 writes a call as a message of its own: the marker that ends an
answer, the role `function call`, and `{"name": …, "arguments": {…}}`. A
turn on it holds one call, also with `parallel_tool_calls`, and what comes
after that marker is never `content`, as in llama.cpp. No stop string is taken
from this template: stopping at the end of the answer would lose the call. The
turn ends at the model's end token.

GigaChat 3.1 writes the same object after `<|function_call|>`, and several
with commas between them under `parallel_tool_calls`. Both are held to
llama.cpp's grammar. Where llama.cpp's parser fails or drops a call with an
`id`, or with the arguments before the name, frink returns it.

### Apertus

Apertus 8B and 1.5 name the tool by the key of its arguments:
`<|tools_prefix|>[{"get_weather": {…}}]<|tools_suffix|>`. Both are held to
llama.cpp's grammar, under which 1.5 may end its turn without the closer.

- 1.5 thinks between `<|inner_prefix|>` and `<|inner_suffix|>`, returned as
  `reasoning_content` with the space the model wrote. A call inside the
  thought is part of it, as in llama.cpp, and a thought can be continued. On
  the 8B model neither server takes a thought apart.
- 1.5's reply is read as llama.cpp reads it: one list of calls, and a list
  with anything else in it stays `content`. Where llama.cpp fails such a
  reply of the 8B model, frink returns the text and the calls in it.

### Olala

Olala writes a reply in channels, `<|channel_start|>NAME<|content|>` to
`<|channel_end|>`: `analysis`, which the prompt opens and which becomes
`reasoning_content`, `final`, which becomes `content`, and `tools`.

- Only the `tools` channel holds calls. The same markup in the answer or in
  the thought is text, as in llama.cpp. The id the model writes comes back.
- A turn is held to llama.cpp's grammar from its first token, forced or not:
  the thought, maybe an answer, and the calls, after which it ends. A named
  `tool_choice` allows that tool alone; llama.cpp's rule allows any.
- No stop string is taken from the template, since `<|channel_end|>` closes the
  thought too.
- With `reasoning_format: "none"` the thought stays in `content` with its
  markers, and the answer's are dropped.
- Where llama.cpp fails a reply its grammar would not have allowed, frink
  returns the text and the calls in it. A `tools` channel in a reply to a
  request without tools stays in `content` as written.

### Cohere

North Mini Code (`cohere2moe`) and Command R7B write a thought between
`<|START_THINKING|>` and `<|END_THINKING|>`, then an answer between
`<|START_TEXT|>` and `<|END_TEXT|>` (`<|START_RESPONSE|>` on Command R7B), or
calls, a JSON list between `<|START_ACTION|>` and `<|END_ACTION|>`. The markers
are taken off, also when the request has no tools.

- The `tool_call_id` the model writes comes back as the call's id.
- On North Mini Code the next block ends a thought that was not closed. On
  Command R7B only the closer does, and a call before it is part of the
  thought. Both as in llama.cpp.
- A call begun in an answer that was not closed is a call. llama.cpp holds it
  to the call's grammar and then returns it as text.
- With `reasoning_format: "none"` the thought stays in `content` with its
  markers. llama-server fails such a reply of Command R7B, and every reply that
  continues an answer of it; frink returns both.
- Where llama.cpp fails any other reply, frink returns the text and the calls
  in it. Calls in a reply to a request without tools stay in `content` as
  written.

### K2 Horizon

The thought's tag names the effort: `<ifm|think>` for `reasoning_effort`
`high`, the default, `<ifm|think_fast>` for `medium` and `<ifm|think_faster>`
for `low`. A thought ends at its own closer, at `</ifm|think>`, or at the opener
of the calls.

- The calls end the turn: text after them is dropped, as in llama.cpp.
- `chat_template_kwargs.tool_call_format` may be `xml`, the default, or
  `xml_typed`. `json` is a 501 for a request with tools.
- llama.cpp stops at a second `<ifm|tool_calls>` section; frink reads its calls
  too. Where llama.cpp fails a call its grammar would not have let the model
  write (an argument that is not declared, one that is missing), frink returns it.

### Functionary v3.2

A reply is parts that each begin with whom they are for: `>>>all` and a
newline before text, `>>>name` and a newline before the JSON arguments of a
call. The prompt ends in the first `>>>`. frink takes the heads off, also when
the request has no tools.

llama.cpp's parser and grammar leave out every `>>>` but the prompt's. So
llama-server returns a call after text as text, and fails a reply with two
calls. frink reads both, and its grammar lets the model write them, since the
template writes such turns back in that form. The grammar holds the turn from
its first token, forced or not, and `>>>` in the text begins a call. A forced
call may come after text.

Where llama.cpp fails a reply that begins with no recipient, or has text after
a call, frink returns the text.

### Functionary v3.1 and Solar Open

Functionary v3.1 writes `<function=name>{...}</function>`, read and enforced
with the rule llama.cpp derives from the template. A call of its `python`
tool, which the template writes after `<|python_tag|>`, is text on both.

Solar Open writes an id into each call, and frink returns it as written.
llama.cpp takes the id of its own probe, `call00001`, for a part of the
marker, so at the pin llama-server fails a call with any other id, and its
grammar makes the model write that one. Here the id is any text without a
`<`. The rest of the rule is llama.cpp's. The blocks around a Solar thought
and answer (`<|think|>`, `<|content|>`) are not taken apart, there or here.

### Replaying it

`reasoning_content` (alias `reasoning`) is accepted on request
assistant messages and passed to the template under both keys
(`message.reasoning_content` for DeepSeek and GLM, `message.reasoning`
for Qwen and gpt-oss). An empty string is dropped. It is never folded
into `content`.

Where the block stands is read from the template's generation prompt,
the tail it appends after the last message (llama.cpp's
`generation_prompt`: the render with `add_generation_prompt` minus the
render without it), never from a message. A template asked to think can
open the block there, and then the model's first token is reasoning
and the reasoning budget counts from the opener; one that opens and
closes it (Qwen3 with thinking off) leaves the model only the answer. A
`<think>` in a user or system message opens nothing. A continued
assistant message (`continue_final_message`) cuts the generation prompt
at its first opener and writes the block there, as llama.cpp does, with
the whitespace the template itself puts around a thought.

### Continuing a message

The message and what the model adds to it are read as one reply, as in
llama-server, so a thought or a tool call may stop in the message and go
on in the reply.

- **Without `stream`, the reply is the whole message**: the continued
  thought, text and calls, and the new part. Replace your message with
  it; do not append it.
- **With `stream`, the deltas hold only the new part.** A call the message
  had begun goes on under the index it has there. Its first delta names it
  again, with the arguments from where the message stopped; so does the
  last call of a message that ends after one. A call that the model wrote
  an id of its own into (Mistral Nemo) is not named again once the id is
  whole. Add `"echo": true` to receive the message as well.
- The closing events of a `/v1/responses` stream hold whole items, also of
  the parts the model added nothing to. A `/v1/messages` stream opens
  blocks only for what is new, and counts them from 0.
- Where the message ends in text that could begin a marker (a `<`) and it
  turns out to be text, llama-server's stream sends it a second time.
  frink's does not.
- A `session_id` keeps the reply in the message's place.

A text without a thought goes after the thought: an empty block is closed
first, or the answer's header written, as llama.cpp does on that template.

Four differences from llama-server in the prompt, all listed by the render
census:

- A message with a thought is a 501 where frink has no tags to write the
  thought between (`deviation:continued-thought-refused`). llama-server
  drops the thought on a template that shows none (Llama 3, Qwen2.5,
  Qwen3-Coder). On families whose thoughts frink does not write back
  (Command R+, LFM2 without `<think>`, Kimi K2 Instruct, Granite 3.3, Apertus 8B, Apriel) it continues it.
- RWKV World's template asks for a reply even when told not to, and
  llama-server then opens the thought twice, `<think><think>`. frink opens
  it once (`deviation:block-opened-once`).
- gpt-oss and Inkling refuse every continued message with a
  501 (`deviation:continued-message-refused`).
- Phi-3.5's template writes the end-of-sequence token whenever it is not
  asked for a reply. llama-server builds the continued prompt from that
  render, so its prompt reads `</s>|assistant|>`. frink's keeps the
  template's `<|assistant|>` (`deviation:eos-before-the-reply`).

On `/v1/responses`, a replayed `reasoning` item joins the assistant turn
just before it as that turn's `reasoning_content`, replacing any it had,
and a `function_call` item joins it as a call, as llama.cpp's
conversion does (`server-chat.cpp`, `merge_prev`). After any other turn
a `reasoning` item opens the next assistant turn. One difference
remains: an assistant `message` item after an assistant turn that
already has text or calls opens a new turn, where llama.cpp appends its
text to the previous one.

## Tool-call formats

When the template does not consume `tools`, the server adds a system
turn of its own that describes them and asks for a Hermes-style
`<tool_call>{"name": …, "arguments": {…}}</tool_call>`. llama-server
renders such a template without describing the tools, so this prompt
differs from llama-server's: on DeepSeek-R1-Distill, DeepSeek V3.1,
SmolLM3, Phi-3.5, Qwen3-ASR and RWKV World, the render census lists it under
`deviation:tool-preamble`. Parsing uses the format the checkpoint
implies: the one its template prints, else the one the model's name
implies, resolved the same way on `/v1/chat/completions`,
`/v1/messages` and `/v1/responses`. A forced `tool_choice` makes the call schema-constrained (see
[Grammar-constrained decoding](#grammar-constrained-decoding)).

| Family | Shape |
|---|---|
| Hermes / Qwen2.5 | `<tool_call>{"name": …, "arguments": {…}}</tool_call>` |
| Llama 3 | `{"name": …, "parameters": {…}}` anywhere in the turn, after `<\|python_tag\|>` or not, with `"type": "function"` before the name or not. An object that names no offered tool is text |
| Mistral | `[TOOL_CALLS] [{…}]` |
| Ministral 3, Mistral 5 | `[TOOL_CALLS]name[ARGS]{…}`, see [above](#ministral-3-and-mistral-5) |
| Mistral Small 3.2 | `[TOOL_CALLS]name[CALL_ID]id[ARGS]{…}`, see [above](#mistral-small-32) |
| LFM2, LFM2.5 | `<\|tool_call_start\|>[name(key=value)]<\|tool_call_end\|>`, see [above](#lfm2-and-lfm25) |
| Functionary v3.1 | `<function=name>{…}</function>` |
| Apertus 8B and 1.5 | `<\|tools_prefix\|>[{"name": {…}}, …]<\|tools_suffix\|>`; see [above](#apertus) |
| GigaChat 3 | `<\|message_sep\|>`, an empty line, `function call<\|role_sep\|>`, a newline and `{"name": …, "arguments": {…}}`; see [above](#gigachat-3-and-31) |
| GigaChat 3.1 | `<\|function_call\|>{"name": …, "arguments": {…}}` |
| Functionary v3.2 | `>>>name`, a newline and `{…}`; see [above](#functionary-v32) |
| Olala | `<\|channel_start\|>tools<\|content\|><toolcalls><call id="id"><name>name</name><arguments>{…}</arguments></call></toolcalls><\|channel_end\|>`; see [above](#olala) |
| MiniCPM5 | `<function name="name"><param name="k">v</param>…</function>`, one after the other; a text value may be `<![CDATA[…]]>`, which may hold `</param>` |
| Solar Open | `<\|tool_call:begin\|>id<\|tool_call:name\|>name<\|tool_call:args\|>{…}<\|tool_call:end\|>`, inside `<\|tool_calls\|>` or not; see [above](#functionary-v31-and-solar-open) |
| Apriel 1.5 and 1.6, MiniMax-M1 | `<tool_calls>[{"name": …, "arguments": {…}}, …]</tool_calls>`, on MiniMax-M1 without the brackets; see [above](#apriel-nemotron-nano-v2-and-minimax-m1) |
| Nemotron Nano v2 | `<TOOLCALL>[{"name": …, "arguments": {…}}, …]</TOOLCALL>` |
| Qwen3-Coder, Qwen3.5, Qwen4, Nemotron 3 Nano, StepFun 3.5, LFM3 | `<function=name><parameter=key>value</parameter></function>`, one tag per line; see [below](#qwen3-coder-calls) |
| GLM, Laguna, Spark 2.5, Ling 3 | `<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>` |
| DeepSeek V3.2, V4 | `<｜DSML｜invoke name="…"><｜DSML｜parameter name="…">…`, inside `<｜DSML｜function_calls>` on V3.2 and `<｜DSML｜tool_calls>` on V4; outside its block it is text |
| Cohere (North Mini Code, Command R7B) | `<\|START_ACTION\|>[{"tool_call_id": "0", "tool_name": …, "parameters": {…}}, …]<\|END_ACTION\|>`; see [above](#cohere) |
| K2 Horizon | `<ifm\|tool_calls>` around one `<ifm\|tool_call>name` a call, a newline, an `<ifm\|arg_key>k</ifm\|arg_key><ifm\|arg_value>v</ifm\|arg_value>` each, and `</ifm\|tool_call>`; see [above](#k2-horizon) |
| Seed-OSS | `<seed:tool_call>`, then `<function=name>`, a `<parameter=key>value</parameter>` each, and `</function>`, one per line, and `</seed:tool_call>` |
| MiniMax | `<minimax:tool_call><invoke name="…"><parameter name="…">…` |
| MiniMax-M3 | `]<]minimax[>[<tool_call>` around a namespaced element grammar |
| gpt-oss | `<\|channel\|>commentary to=functions.name<\|message\|>{…}<\|call\|>`; see [below](#gpt-oss-calls) |
| Gemma 4 | `<\|tool_call>call:name{k: v}<tool_call\|>`; see [below](#gemma-4-calls) |
| Kimi K2 | `<\|tool_call_begin\|>functions.name:0<\|tool_call_argument_begin\|>{…}<\|tool_call_end\|>`, inside `<\|tool_calls_section_begin\|>` or not. `functions.name:0` is the call's id |
| Muse Glimmer, Muse Spark | `<\|start\|>assistant to=name<\|message\|><atem:function_calls>`, then `<atem:invoke name="name">`, an `<atem:parameter name="k">v</atem:parameter>` each, `</atem:invoke>` and `</atem:function_calls>`, one per line; see [below](#muse-calls) |
| Inkling | `<\|message_model\|>name<\|content_invoke_tool_json\|>{"name": …, "args": {…}}<\|end_message\|>`; the name inside the JSON is the call's, and the one before the marker may be left out |

- Every call is returned. Its `id` is the one the model wrote, where the
  format has one (Mistral Nemo), as llama.cpp returns it, on every route:
  that template refuses a replayed call with any other. Otherwise it is
  `call_0`, `call_1`, … on `/v1/chat/completions`, and unique on
  `/v1/responses` and `/v1/messages`. Within one reply, correlate by index.
  llama-server puts `call_` in front of the model's id on `/v1/responses`;
  here it is as written, so that it can be sent back.
- Text before the calls comes back in `content`, whole and streamed;
  the field is left out when there was none.
- On the private decode path, Qwen3-Coder, GLM-4.7, DeepSeek, MiniMax,
  Muse, gpt-oss, Ministral 3, Mistral Small 3.2, Kimi K2, LFM2,
  Functionary v3.1 and v3.2, Solar, Olala, Seed-OSS, K2 Horizon and MiniCPM5 stream arguments as deltas: the first delta carries
  `index`, `id`, `type` and `function.name` with empty arguments, later
  ones only more `function.arguments` text. Concatenate in `index`
  order and parse. `/v1/messages` streams `content_block_start` with a
  `tool_use` block then `input_json_delta`; `/v1/responses` streams
  `response.output_item.added` then
  `response.function_call_arguments.delta`.
- The JSON-payload families (Hermes, Llama 3, Mistral, Apriel, Nemotron
  Nano v2, MiniMax-M1, GigaChat, Apertus, MiniMax-M3, Gemma, Inkling) arrive whole. Inkling's `arguments` are the
  `args` object as the model wrote it (`{}` when it is not an object),
  as llama.cpp returns them.
- A generation truncated mid-call reports `length`, not `tool_calls`.
- A reply cut off inside a call, in any format: nothing from the call's
  opener on is in `content`. Cut before the tool is named, there is no
  call. Cut after, the call is there with the arguments that had arrived
  and their JSON left open (`{"city":"Ro`), as in llama.cpp, so check
  for `length` before you parse them. On a whole `/v1/messages` answer,
  whose `input` is an object, they are `{}`. Sent back in a later request,
  open arguments are a 400 that names the call where the chat template
  reads them as an object, and are printed as they are where it takes the
  string, as in llama.cpp; a `session_id` does not store such a call.
- MiniMax-M2 writes the calls of one turn into one block, and all of them
  are returned. llama.cpp at the pin returns the first and drops the rest.
  An `<invoke>` outside a block is text, as in llama.cpp.
- A reply reads the same however its stream was cut into pieces, whole
  included. `policy::parser::hostile` holds every format to that over
  replies no template would write.
- A turn may hold several calls. `parallel_tool_calls: false` returns the
  first. The turn ends at the model's own end token; only a Hermes turn of
  one call, and a template that shows no tools, also stop at
  `</tool_call>`.
- A call naming a tool the request did not offer is dropped, whole and
  streamed, and its markup is not in `content`; a namespaced name
  (`skills:read`) is forwarded. Inkling and LFM2 forward every name, as
  llama.cpp's parsers for them do.
- In the XML-like formats a value is typed from the tool's `parameters`
  schema; a declared `string` is passed verbatim (`"018956"` stays a
  string).

## Image input

`frink-server -m qwen2-vl.gguf --mmproj mmproj.gguf` decodes an image
in a chat request through the Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Gemma 3,
Pixtral, LLaVA (1.5 and 1.6), Idefics3 (SmolVLM), InternVL, MiniCPM-V or
Muse Glimmer (1.0 and 1.5) projector, as llama-server does
([`plans/multimodal.md`](plans/multimodal.md), step 5b):

```json
{"messages": [{"role": "user", "content": [
  {"type": "text", "text": "What is this?"},
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0..."}}
]}]}
```

- `/v1/responses` takes `{"type": "input_image", "image_url": "<url>"}`
  in a message's content, and `/v1/messages` an `image` block whose
  `source` is `{"type": "base64", "media_type", "data"}` (`image/jpeg`
  when no type is named) or `{"type": "url", "url"}`. Both become the
  `image_url` part above. So do the images in a Messages `tool_result`
  and in the `output` list of a Responses `function_call_output`, in
  their place among the result's text.
- `/completion` (and `/completions`) takes images in its `prompt`
  object, as llama-server does:

  ```json
  {"prompt": {"prompt_string": "What is this? <__media_...__>",
              "multimodal_data": ["iVBORw0..."]}}
  ```

  Each entry is an image's bytes in raw base64 (no `data:` URI, no
  `file://`), and `prompt_string` holds the server's media marker where
  each one goes. The marker is `/props`' `media_marker`: drawn when the
  process first needs it and the same until it exits, or the value of
  `LLAMA_MEDIA_MARKER`. `/v1/completions` does not read
  `multimodal_data`, as in llama-server: a 400 that names `/completion`.
- A prompt needs as many markers as images. Another count is a 400,
  `number of media markers in the prompt (2) does not match number of
  media files (1)`, also on the chat routes when the chat template
  drops or repeats a message's content.
- The URL is a `data:image/...;base64,` URI, raw base64, or `file://NAME`
  read from `--media-path` (`FRINK_MEDIA_PATH`); without
  `--media-path`, and for a name with `..`, `:`, `*`, `?`, `"`, `<`,
  `>`, `|`, a control character or a leading or trailing space, it is a
  400. The bytes are PNG or JPEG, decoded to the bytes libmtmd's decoder
  gives; GIF, BMP, Netpbm, TGA, WebP and the rest are a 501 by name,
  and bytes that are no image a 400.
- A message holding an image is one string to the template: its parts
  joined with a newline, none before or after the image, as
  llama-server joins them. On the chat routes the image's place is a
  marker drawn for the request, so no text a client sends can stand in
  for an image.
- Several images, in one message or across messages, are each a part
  of their own and reach the model in the order the parts come, with
  no limit on the count, as llama-server takes them (one marker per
  request, every part's file in one list). Each is encoded on its own
  and decoded at the running position, which it advances by its longer
  side (Qwen) or by its row count (Gemma 3, Pixtral, LLaVA,
  Muse Glimmer).
- Through SmolVLM's, InternVL's, LLaVA 1.6's or MiniCPM-V's projector one image is several: a grid of tiles and
  an overview, each with its own rows and markers, so a small picture can
  fill more than a thousand positions. A prompt whose images do not fit
  the context is refused as any prompt too long is, before an image is
  encoded.
- `usage.prompt_tokens` counts every image's rows in the cache, every
  tile's included. `/v1/messages/count_tokens` gives the same number
  without encoding the image. `/props` reports `modalities.vision: true`.
- With `FRINK_PREFIX_CACHE_ENTRIES` set, a follow-up turn does not encode
  the images of the turn before it again, and `cached_tokens` counts their
  rows. An image is known by its file's bytes. Without it every turn
  encodes every image of the chat, which llama-server does not do by
  default (#940).
- One request's images are encoded at a time, in order of arrival, with
  or without `--parallel`. A request whose client leaves stops waiting.
- Under `--parallel` / `-cb` an image request shares the batch like any
  other, with the same tokens. It takes its place in the queue first, so
  a full queue (`FRINK_CB_MAX_QUEUE`) answers `503` before its image is
  encoded. The other rows do not wait for the encoder, only while the
  image's rows are decoded: a slice per tick, or for Gemma 3, whose image
  rows attend to each other, all of them in one. With `FRINK_CB_PREEMPT_AFTER_TICKS` set it holds the KV
  of its whole answer from the start and is never preempted.
- On a Metal build the vision encoder runs on Metal, as
  llama-server's `--mmproj-offload` default puts it on the GPU;
  `--no-mmproj-offload` (`LLAMA_ARG_MMPROJ_OFFLOAD=0`), `-dev cpu` or
  `-dev none` keep it on the CPU, and `-ngl` does not move it. The
  startup log names where it runs.

**Remote URLs are not fetched.** An `http://` or `https://` image URL is
a 501. llama-server downloads it (10 MB, 10 s, public addresses only
unless `--media-allow-private-urls`). frink does not, by choice: a
server that fetches what a request names can be pointed at hosts its
client cannot reach, cloud metadata and the loopback services beside
it among them, and upstream's guard checks a DNS answer that a second
lookup, the one that connects, need not repeat. There is no flag that
turns fetching on (`--media-allow-private-urls` does not parse). Send
the bytes as a `data:` URI, or put the file under `--media-path`.

Refused by name: audio and video parts (501), an image when the model has no projector (501,
naming `--mmproj`; a model that
[`/admin/models/load`](#model-swap) loads has the one named there),
`truncate_prompt_tokens`
or `prompt_logprobs` with an image (501), and an image in a Responses
`system` or `developer` item (501).

A content part of a type the prompt would not show is refused by that type
with or without an image: any unknown one on `/v1/chat/completions` and
`/v1/responses` (400, as upstream), and a `tool_reference` there or in a
Messages `tool_result` (501: upstream passes it to the chat template, which
may write the tool's definition in its place). A block `/v1/messages` does
not know is skipped, as upstream.

At startup
`--mmproj` is refused on a CUDA, ROCm
or Vulkan build, on a dedicated engine other than Qwen4, beside a draft model, and
when the projector's rows are not the model's width. An image prompt
skips the response cache and does not draft, which leaves its tokens
unchanged.

The request body cap (100 MiB, [Authentication](#authentication)) holds
for an image too, base64 included.

## Legacy completions

`/v1/completions` takes `prompt` (a string) and `max_tokens` (default
16). Every sampling field of the chat table is read the same way
(`SamplingKnobs::resolve`), as are `seed`, `stop`, `ignore_eos`,
`grammar`, `lora` and `logit_bias`, plus the rows the chat table marks
as served here (`logprobs`, `prompt_logprobs`, `n`, `best_of`, `echo`,
`cache_salt`, `priority`, `allowed_token_ids`, `bad_words`,
`truncate_prompt_tokens`, `skip_special_tokens`,
`return_tokens_as_token_ids`). An absent `min_p` is `0.0` (off) on both
routes, not llama.cpp's CLI default of `0.05`, unless the server's own
`--min-p` sets a default ([CLI.md](CLI.md#sampling-defaults)).

The route answers with one JSON body. Refused by name: `stream: true`
(use `/completion` or `/v1/chat/completions`), token-id prompts
(`[int]` / `[[int]]`), `suffix`, and any `response_format` other than
`{"type": "text"}`.

## llama.cpp's native `/completion`

`POST /completion` and `POST /completions` (one handler; `/admin/stats`
records the path called) are llama.cpp's completion endpoint, what its
web UI, `llama.vim` and many wrappers speak. Same engine, sampler,
grammar and stop machinery as `/v1/completions`.

| | `/completion` (llama.cpp) | `/v1/completions` (OpenAI) |
|---|---|---|
| budget | `n_predict`; `-1`, and absent, mean "until the context is full" | `max_tokens`, default 16 |
| repetition | `repeat_penalty`, `repeat_last_n` | `repetition_penalty` |
| response | flat object: `content`, `stop`, `stop_type`, `timings`, `generation_settings` | `choices[].text`, `finish_reason` |
| stream frame | `data: {"content":…,"stop":false}` | not streamed |
| stream end | the terminal object with `"stop": true`, and no `[DONE]` | not streamed |

### What it honours

`prompt` (string, or `{"prompt_string": "…"}`, with `multimodal_data`
for [images](#image-input)) · `n_predict` (or `max_completion_tokens`, or
`max_tokens`) ·
`stream` · `stop` · `temperature` · `top_p` · `min_p` · `top_k` ·
`typical_p` · `top_n_sigma` · `xtc_probability` · `xtc_threshold` ·
`dry_multiplier` · `dry_base` · `dry_allowed_length` ·
`dry_penalty_last_n` · `dry_sequence_breakers` · `dynatemp_range` ·
`dynatemp_exponent` · `repeat_penalty` (or `repetition_penalty`) ·
`repeat_last_n` · `presence_penalty` · `frequency_penalty` · `samplers`
· `seed` (`-1` draws one) · `ignore_eos` · `grammar` · `json_schema` ·
`logit_bias` · `lora` · `cache_prompt` · `priority`.

- The nine samplers of llama.cpp's default chain run in its order
  (`penalties, dry, top_n_sigma, top_k, typical_p, top_p, min_p, xtc,
  temperature`). An absent field makes its sampler a no-op.
- `dry_sequence_breakers` are strings tokenised against the model's
  vocabulary (llama.cpp's `get_overlapping_token_sequences`). With no
  real vocabulary (synthetic weights) `dry_multiplier` is refused; send
  `dry_sequence_breakers: []` to run DRY with no breakers on purpose.
- Of a field's names, the first in the order above that is sent wins, as
  in llama-server. `null` is the same as absent.
- `n_predict` absent is `-1`, resolved against the context ceiling
  minus the prompt, its images' rows included. With no ceiling (model
  not priced), `-1` is a 501
  naming `n_predict` and `FRINK_CB_MAX_CONTEXT`. `n_predict: 0`
  generates nothing.
- `repeat_last_n: -1` ("the whole context") is refused.
- `cache_prompt: true` (default) is always served. `cache_prompt: false`
  is refused when `FRINK_PREFIX_CACHE_ENTRIES` is set.
- `json_schema` is compiled like `response_format: json_schema`. A
  `grammar` and a `json_schema` together are a 400 (upstream drops the
  schema).
- The response's `prompt` is what the model saw, not the request's
  text: the prompt's ids, BOS included, detokenized with every special
  token written out, as llama-server returns it
  (`server_tokens::detokenize(ctx, true)`). The vocabulary's own rules
  apply: an SPM vocabulary drops the space its prefix rule added when no
  BOS is in front, and a BPE vocabulary whose `tokenizer.ggml.pre` arm
  keeps `clean_spaces` (llama3, gpt-2 and others) closes ` ,`, ` .`,
  ` 's` and the like, so `"Hello , world"` comes back as
  `"<|begin_of_text|>Hello, world"`. An entry the vocabulary types
  UNUSED or UNDEFINED and does not make special spells nothing, as in
  llama.cpp's `token_to_piece`, here, in `/detokenize` and in generated
  text (PLaMo-2 and RWKV excepted, whose upstream pieces ignore the type). One
  difference remains: a prompt
  whose text already opens with the BOS is prefilled with one BOS where
  llama.cpp pushes a second, so its echo has one `<s>` where upstream's
  has two.

### What it refuses, by name

Each option below is served at the value where llama.cpp treats it as
off (stock clients send most of them explicitly) and is a 501 naming the
field at any other value:

`mirostat` · `n_probs` (and `logprobs`, its other name) and `post_sampling_probs` ·
`min_keep` · `return_tokens` · `n_indent` · `n_keep` (frink refuses an
oversized request rather than shifting context) · `n_cmpl` ·
`n_discard` · `n_cache_reuse` · `t_max_predict_ms` · `id_slot` ·
`response_fields` · `return_progress` · `timings_per_token` ·
`sse_ping_interval` (the keepalive is fixed at 15 s) · `backend_sampling` ·
`grammar_lazy` · `grammar_triggers` · `preserved_tokens` ·
`reasoning_control` · `reasoning_budget_tokens`.

Also refused: token-id prompts, multiple prompts, and the fields the
chat table marks as 501 on this route, such as `n`
above 1.

Accepted without effect, because they change nothing in llama-server's
native answer either, or only under an option refused above:
`mirostat_tau` · `mirostat_eta` · `adaptive_target` · `adaptive_decay` ·
`verbose` · `stream_options` · `reasoning_format` ·
`continue_final_message` · `reasoning_budget_start_tag` ·
`reasoning_budget_end_tags` (and `reasoning_budget_end_tag`) ·
`reasoning_budget_message`. A field llama.cpp does not define is ignored,
as upstream. `completion::schema_tests` holds every name in llama-server's
schema at the pin to one of these lists.

### Response fields

- `truncated` is always `false`: frink refuses rather than truncates.
- A `timings` value not measured is `null`, not `0`; `timings.cache_n`
  is `-1` (upstream's sentinel) when no prefix cache is configured.
- `stop_type` uses llama.cpp's `eos`, `word`, `limit`, plus `cancelled`
  for an answer stopped by `POST /v1/cancel` or a disconnect. `none`
  means still generating.
- Known inaccuracy: a stop string that is exactly one token is caught at
  the token level and reported as `"eos"` where llama.cpp says `"word"`;
  `/v1/messages` loses its `stop_sequence` attribution on the same
  inputs. Multi-token stop strings are reported correctly.

## Infill, `POST /infill`

llama.cpp's fill-in-the-middle completion: a `/completion` body with
three more fields, answered with `/completion`'s object and stream.

```bash
curl -s http://127.0.0.1:8383/infill -H 'content-type: application/json' -d '{
  "input_prefix": "def add(a, b):\n    ",
  "input_suffix": "\n\nprint(add(1, 2))\n",
  "input_extra": [{"filename": "util.py", "text": "def sub(a, b): return a - b\n"}],
  "n_predict": 32
}'
```

- `input_prefix` and `input_suffix` (required): a string, or an array of
  strings and non-negative token ids; strings are tokenized without
  parsing special markers.
- `input_extra` (optional): an array of `{"filename", "text"}`, other
  files the model reads first. `filename` defaults to `tmp`.
- `prompt` (optional): text appended to the prefix, tokenized with
  special markers parsed.

The prompt is assembled as llama.cpp's `format_prompt_infill` does,
with the repo-level pattern when the vocabulary has its tokens:
`[FIM_REP]myproject\n`, each extra file as `[FIM_SEP]filename\n` and its
text (or llama.cpp's `--- snippet ---` separator without a file
separator), a closing `[FIM_SEP]filename\n`, then BOS where the
vocabulary adds one, `[FIM_PRE]` prefix and prompt, `[FIM_SUF]` suffix,
`[FIM_MID]`. `--spm-infill` puts the suffix first. The prefix keeps its
last `3 * (n_batch / 4)` tokens, the suffix its first
`n_batch / 4 - (2 + prompt)`, where `n_batch` is `-b` (default 2048),
and the extra context its last `n_ctx - n_batch + 2`. The response's
`prompt` is the detokenized assembly, rendered as `/completion`'s
is.

FIM tokens come from `tokenizer.ggml.fim_*_token_id` (and the deprecated
`prefix_token_id`, `suffix_token_id`, `middle_token_id`), then by text
as llama.cpp finds them (`<|fim_prefix|>`, `<fim_prefix>`, `▁<PRE>`, …).
A missing prefix, suffix or middle token is llama.cpp's 501,
`Infill is not supported by this model: prefix token is missing.` (and
so on). Where two entries of one kind match, the lower id is taken.

The body is checked with llama.cpp's messages (`"input_prefix" is
required`, `"input_extra" must be an array of {"filename": string,
"text": string}`, `extra_context chunk must contain a "text" field with
a string value`, ...), then as a `/completion` request. Differences:

- A non-string `prompt`, or a missing `input_prefix` or `input_suffix`,
  is a 400 (llama.cpp carries on).
- The dedicated engines (Kimi, MLA, Gemma-4, GLM-5.2) are a 501.
- Repo-level context on a deployment where the model could not be priced
  is a 501.

## Server properties, `GET /props`

llama.cpp's global properties, with its names, nesting and types. A
field frink has no value for is left out rather than defaulted.

| Field | Value |
|---|---|
| `default_generation_settings.params` | What `/completion` resolves an empty request to: the samplers in default order by llama.cpp's names, each knob at its default (the GGUF's `general.sampling.*` and the server's sampling flags included, see [CLI.md](CLI.md#sampling-defaults)), `ignore_eos` at `--ignore-eos`, and the options frink lacks (`mirostat`, `n_probs`, `min_keep`, `n_keep`, `timings_per_token`, `post_sampling_probs`) at their off value. `n_predict` and `max_tokens` are `-1` |
| `default_generation_settings.n_ctx` | The per-request context ceiling |
| `total_slots` | The `-np` seats of the continuous batcher |
| `model_alias` | The served name (`-a`, or the model's own) |
| `model_ftype` | `general.file_type` in llama.cpp's words (`Q4_K - Medium`), for the generic GGUF decoder |
| `model_path` | The checkpoint path |
| `modalities` | `vision` `true` when the model has a projector (`--mmproj`, or `mmproj` in `/admin/models/load`); `video` and `audio` `false` |
| `media_marker` | What a `/completion` `prompt_string` holds where an [image](#image-input) goes: `LLAMA_MEDIA_MARKER`, else drawn once per process |
| `endpoint_slots` | `false` under `--no-slots` |
| `endpoint_props` | `false`: there is no `--props` |
| `endpoint_metrics` | `true` |
| `ui` | `false` |
| `chat_template` | The Jinja source the checkpoint is served with |
| `bos_token` · `eos_token` | The vocabulary entries the GGUF names |
| `build_info` | `frink-server` and its version |
| `is_sleeping` | `true` between `POST /sleep` and `POST /wake_up` |
| `cors_proxy_enabled` | `false` |

Left out:

- `seed` in `params` without `-s` (llama.cpp's `4294967295` would read
  here as a fixed seed; frink draws one per request). With `-s` it is
  that seed.
- `mirostat_tau`, `mirostat_eta`,
  `adaptive_target`, `adaptive_decay`, `n_discard`.
- `chat_format`, `reasoning_format`, `reasoning_in_content`,
  `generation_prompt`, `speculative.types`, `backend_sampling`.
- `n_ctx`, `total_slots`, `model_ftype`, `model_path`, `chat_template`,
  `bos_token`, `eos_token` when the deployment lacks them (no ceiling,
  no `-np`, unknown file type or a dedicated engine, no file on disk, a
  builtin template, no named BOS or EOS).
- `ui_settings`, `chat_template_caps`,
  `chat_template_tool_use`, `connect_code`.

An encoder model's `/props` carries only the model and server fields.
Asleep, `/props` answers from the snapshot taken at sleep, with
`is_sleeping: true`, as llama.cpp does. `POST /props` is llama.cpp's 501
without `--props`.

## Tokenize / detokenize, in both dialects

`/v1/tokenize` and `/v1/detokenize` (frink's spelling) and llama.cpp's
`/tokenize` and `/detokenize` share one handler; `/admin/stats` records
the path called. Both body dialects work on both paths:

| Field | Status |
|---|---|
| `content` | llama.cpp's name for the text. Supported |
| `prompt` | frink's name for the same text. Supported |
| both at once | 400 |
| neither | 400 naming both (llama.cpp answers an empty array) |
| `add_special` | Supported, default `false`. Prepends the BOS the generation path would, including its no-op when metadata says not to add one |
| `parse_special: true` (upstream's default) | Supported. Special-token markers become the tokens they name |
| `parse_special: false` | Supported. `<|im_start|>` is tokenized as plain characters |
| `with_pieces: true` | 501 by name (no raw per-token piece bytes) |
| `model` | Accepted and ignored |

Tokenize answers `tokens` (llama.cpp) plus `count`. Detokenize answers
the text under both `content` (llama.cpp) and `text` (frink).

## Grammar-constrained decoding

`"grammar": "<GBNF>"` is llama.cpp's field and syntax, accepted on
`/v1/chat/completions`, `/v1/completions` and `/completion`, compiled
once per request and enforced per token by a stack machine.

- `response_format: json_object` is the grammar llama.cpp builds for
  the schema `{"type": "object"}`: end-of-generation is legal once the
  object closes, and nothing may follow it. It is a constraint of its
  own, so a `grammar` beside it is a 400. Under a thinking template the
  grammar applies from the first token, so no reasoning is produced
  before the object (#680).
- A satisfied grammar with no legal continuation ends normally
  (`finish_reason: "stop"`). A grammar that dead-ends unsatisfied is a
  400 with `failure_code: "invalid_grammar"`; under continuous batching
  only that row fails.
- `response_format: {"type": "json_schema", "json_schema": {"name": ...,
  "schema": {...}, "strict": true}}` is compiled to GBNF by the converter
  `tool_choice` uses, so `required` properties and `enum` values are
  enforced. `name` and `description` constrain nothing. `required`
  members are enforced in declared order, as llama.cpp does.
- Inside `json_schema`, an unknown member is a 400 naming it, and
  `strict: false` is a 400 (the schema is always enforced). An omitted
  `strict` is enforced.
- A schema whose grammar would pass 20,000 schemas or 16 MiB of rules is a
  400, here and in a tool's `parameters` (there with the tool's name and
  the code `schema_too_large`, counted over all the tools). A `type` that
  lists several types counts once for each, with all that is nested in it.
  So is one with schemas more than 256 deep, `$ref`s followed; with a
  `pattern` of more than 200 groups in one another; or with `$ref`s to more
  than 16 MiB, each counted whole. llama.cpp has none of these limits.
- The GBNF parser refuses a rule that repeats 2,000 others, as llama.cpp's
  does, and groups more than 1,000 deep, which is frink's own limit. Both
  hold for a `grammar` too. In a schema, a `maxLength`, `minLength`,
  `maxItems` or `minItems` of 2,000 or more reaches the first, and so do
  some hundred optional properties in a nested object. A property name of
  more than 1,000 characters beside `additionalProperties` that are not
  `false` reaches the second, and so do more than 1,000 optional arguments
  of a Gemma 4 tool (llama.cpp stops at some 256). All are a 400.
- A `$ref` that leads back to itself with nothing of the value before it,
  such as an `x` that is `{"$ref": "#/$defs/x"}`, is a 400, as in
  llama-server. In a tool's `parameters` it names the tool, with the code
  `schema_refers_to_itself`, under `auto` too. A list whose items are the
  list again is fine.
- Three more limits are frink's own, for a `grammar` as for a schema.
  The rules may unroll to 64 MiB, a repetition `{m,n}` being a rule for
  each time; that is an object of some 250 strings with a `maxLength` of
  1999. A left-recursive rule is refused also where only another rule
  makes it one. And a grammar may not leave too many ways open at once:
  alternates that begin alike and end differently multiply with the
  text. The last can end a reply that has begun, with `invalid_grammar`,
  and only that one. Two requests with a grammar, a schema or tools have
  theirs made at a time, and the next waits for its turn; a request
  without any does not.
- A schema the converter will not compile is a 400 naming the keyword
  and its subschema. This is stricter than llama.cpp, which drops
  untested keywords (`{"type": "string", "pattern": "^[a-z]+$"}`
  compiles upstream to any string).
- A `grammar` and a `json_schema` together, or a forced `tool_choice`
  beside either, is a 400.

### Constraints and the reasoning block

On a checkpoint whose reasoning is a marker pair (`<think>` /
`</think>` and the like), a constraint waits for the block to close,
as llama.cpp's do:

| Constraint | Inside the block | After it closes |
|---|---|---|
| `response_format` (`json_schema`, `json_object`) | not applied; the turn may not end there | whitespace, then the schema |
| forced `tool_choice` | not applied; the turn may not end there | applied (a `<tool_call>` written while thinking does not fire it) |
| `tool_choice: auto` | not applied | applied from the call's marker on |
| either one on a Qwen3-Coder template | applied: the thought is free text, and a `<tool_call>` ends it and starts the call | applied |
| the caller's own `grammar` | applied | applied |

A `response_format` follows llama.cpp's
`reasoning_parser + space + response_format`: the model may open one
block before the constrained text (on a toggle template with thinking
on), starts inside it when the prompt opened it (a forced-open
template), and starts after it when the prompt closed it (thinking
off). The caller's own GBNF is applied from the first token, as
llama.cpp applies a user grammar; write the thought into it to allow
one. When a family's tool-call opener also ends the thought, that
opener is replayed into the tool-call grammar and fires it. `gpt_oss` has no marker pair to track, so its
constraints apply from the first token, and so does `inkling`'s forced
call. `response_format` is a 501 on `inkling` and `muse_glimmer`, whose
answer has a header that llama.cpp writes into the grammar. JSON mode validates the answer
after the reasoning split, not the thought.

### Tool calls under `auto`

With `tools` and no `tool_choice` (or `"auto"`), llama-server samples
freely until the family's call marker and under a grammar from there: the
name is one that was offered, and the arguments are complete and match the
tool's `parameters`. frink does the same on these families, with
llama.cpp's own rule:

| Templates | The grammar starts at | Then |
|---|---|---|
| Hermes / Qwen (Qwen2.5, Qwen3, QwQ, Hermes, Granite 4, MiMo, Reka, Bielik) | `<tool_call>` and a newline | `{"name": …, "arguments": …}` and `</tool_call>`; more blocks may follow, and with `parallel_tool_calls` several objects in one block |
| Llama 3.1, 3.2, 3.3 | `{"name":`, spaced or not, or `{"type": "function",` | the rest of `{"name": …, "parameters": …}`, repeated after commas with `parallel_tool_calls` |
| Mistral Nemo | `[TOOL_CALLS]` | a list of `{"name": …, "arguments": …, "id": …}`, more than one with `parallel_tool_calls` |
| Mistral Small 3.2 | `[TOOL_CALLS]` | `NAME[CALL_ID]ID[ARGS]{…}`, the id left out or not, repeated with `parallel_tool_calls` |
| Ministral 3, Devstral Small, Mistral 5 | `[TOOL_CALLS]` | `NAME[ARGS]{…}`, repeated with `parallel_tool_calls`, with nothing between two calls |
| Qwen3-Coder, Qwen3.5, Qwen4, Nemotron 3 Nano, StepFun 3.5, LFM3, Raon | `<tool_call>`; on Qwen3-Coder also `<function=NAME>` for an offered name | the call [below](#qwen3-coder-calls), repeated with `parallel_tool_calls` |
| gpt-oss | a header addressed to `functions.` | the name, the rest of the header, and the arguments; one call, which ends the turn ([below](#gpt-oss-calls)) |
| GLM 4.6 and 4.7, Laguna, Spark 2.5 | `<tool_call>` | the name and one `<arg_key>`, `<arg_value>` pair per argument; more blocks with `parallel_tool_calls` |
| Cohere | `<\|START_ACTION\|>` | a list of `{"tool_call_id": …, "tool_name": …, "parameters": …}` and the closer, more than one with `parallel_tool_calls` |
| K2 Horizon | `<ifm\|tool_calls>` | GLM's pairs under K2 Horizon's tags, the required arguments in any order; more calls in the section with `parallel_tool_calls` |
| Seed-OSS | `<seed:tool_call>` and a newline | `<function=…>` with its `<parameter=…>`s and `</function>`, one to a block; more blocks with `parallel_tool_calls` |
| MiniMax-M2 | `<minimax:tool_call>` and a newline | one `<invoke>` with its `<parameter>`s; more in the same block, after `, `, with `parallel_tool_calls` |
| Ling 3 | `<tool_call>` | GLM's call with the required arguments in any order; text may follow the calls, up to `<\|role_end\|>` |
| MiniMax-M3 | `]<]minimax[>[<tool_call>` | one invoke with an element per argument, nested for objects and arrays; more in the same block with `parallel_tool_calls` |
| DeepSeek V3.2, V4 | `<｜DSML｜function_calls>`, `<｜DSML｜tool_calls>` | one invoke with its parameters, each marked `string="true"` or `"false"`; more in the same block with `parallel_tool_calls` |
| Kimi K2 | `<\|tool_call_begin\|>` | `functions.NAME:N`, the arguments and the call's closer, repeated with `parallel_tool_calls`; the section's closer may follow |
| LFM2, LFM2.5 | `<\|tool_call_start\|>` | the list of calls [above](#lfm2-and-lfm25), several with `parallel_tool_calls`. An argument the schema calls a string is a quoted one; nothing else of the schema is enforced, and a tool that was not offered may be named |
| Functionary v3.1 | `<function=` | `NAME>`, the arguments and `</function>`, repeated with `parallel_tool_calls` |
| Apertus 8B and 1.5 | `<\|tools_prefix\|>` | a list of `{"name": {…}}` and the closer, which 1.5 may leave out, more than one with `parallel_tool_calls` |
| GigaChat 3 | the whole opener [above](#gigachat-3-and-31) | one call |
| GigaChat 3.1 | `<\|function_call\|>` | the call, several with commas between them with `parallel_tool_calls` |
| Functionary v3.2 | `>>>` | `name`, a newline and the arguments, repeated with `parallel_tool_calls` ([above](#functionary-v32)) |
| Olala | the header of the `tools` channel | the list of calls, more than one with `parallel_tool_calls`, which ends the turn ([above](#olala)) |
| MiniCPM5 | `<function` | ` name="NAME">`, the arguments in any order (as in llama.cpp, a required one may be missing) and `</function>`, repeated with `parallel_tool_calls` |
| Solar Open | `<\|tool_calls\|>` | the calls [above](#functionary-v31-and-solar-open), several with `parallel_tool_calls`, and `<\|calls\|>` |
| Apriel 1.5 and 1.6 | `<tool_calls>` | a list of `{"name": …, "arguments": …}` and the closer, more than one with `parallel_tool_calls` |
| Nemotron Nano v2 | `<TOOLCALL>` | the same list in its tags; more blocks may follow |
| MiniMax-M1 | `<tool_calls>` and a newline | the same objects with no brackets around them |
| Gemma 4 | `<\|tool_call>` | the call [below](#gemma-4-calls), repeated with `parallel_tool_calls`, with nothing between two calls |

- On GLM, Laguna, Spark and MiniMax-M2 the newlines between the tags are the
  ones the template writes. On these, DeepSeek and MiniMax-M3 the required arguments come first,
  in the schema's order. One that may be a string is free text up to its
  closing tag, so its `enum`, `pattern` or length is not enforced; every
  other one, and one of no stated type, is JSON.
- A turn without a call ends as before, and its text is unconstrained.
- After a call only whitespace or another call may follow, except on Ling 3.
- A marker that is one token of the vocabulary starts the grammar as that
  token, not when the same characters are spelled out.
- An absent `parallel_tool_calls` is what the template supports, as in
  llama-server. With `false` a Hermes turn stops after its first block;
  llama-server's grammar lets it write another and returns both.
- A `parameters` schema with an unknown `type`, or a `$ref` to another
  document or to nothing, is a 400, as in llama-server; on Gemma 4 and LFM2 that
  tool's calls may then hold any arguments, also as there. A keyword only
  frink's converter refuses (a numeric range, `allOf`, `not`, a `pattern`
  without anchors, `format: email`) leaves the calls of that request
  unconstrained, with a warning in the log.
- A request that continues an assistant message goes on from where that
  message stops, as in llama-server: inside its thought, its text, or a
  call it has begun. This holds for the grammars that are not lazy
  (Qwen3-Coder's, gpt-oss's, Gemma 4's, Olala's and Functionary v3.2's), also under a forced `tool_choice`. When
  no call can follow the continued text, the request is a 400: on
  Gemma 4 and gpt-oss a forced call cannot follow text.
- A request with its own `grammar` or JSON `response_format` runs under
  that one. llama-server refuses a `grammar` beside `tools`.

Every other family samples its calls freely under `auto`, where
llama-server constrains them:

- Inkling: llama.cpp runs a grammar from the
  first token, with the free text written into it.
- Templates whose calls frink does not read, such as Hy3 and
  Kimi K3.

CI compares these rules with libllama's grammar for every template
llama.cpp bundles, and fails when a template moves between these lists.

### Muse calls

Muse Glimmer 1.0 and 1.5 and Muse Spark write a turn as messages, each
with a header naming who it is for: ` to=self` is a thought,
` to=commentary` text before a call, ` to=user` or no recipient the answer,
and any other name a tool. Thoughts are joined into `reasoning_content`,
the text before a call and the answer into `content`. After the answer or
the first call only calls are read.

With `tools` the whole turn runs under llama.cpp's grammar from its first
token, under `auto` and when a call is forced. It does not hold the model
to the required arguments, as upstream's does not. Two deviations: a named
`tool_choice` allows only that tool, and a reply the grammar would not have
allowed comes back as its text and the calls in it, where llama-server
fails the request.

### Qwen3-Coder calls

```text
<tool_call>
<function=get_weather>
<parameter=city>
Rome
</parameter>
</function>
</tool_call>
```

One grammar, llama.cpp's, serves `auto`, `required` and a named
`tool_choice`. It is not lazy: it runs from the first token and scans the
free text itself, and only a forced choice keeps the turn from ending in
that text.

- The required arguments come first, in any order; above six, in the
  schema's order. The optional ones follow in any order, and may repeat.
- An argument that may be a string takes any text. Its `enum`, `const`,
  `pattern` and length are **not enforced**, also under a forced
  `tool_choice`, as in llama.cpp. Every other argument is JSON that
  matches its schema.
- The text of such an argument is read as JSON where its schema also
  allows another type and the text is one (`3` for `["string",
  "integer"]`), else as a string. Whitespace around it makes it a string:
  `3` and a space is `"3 "`.
- A value ends at a newline, `</parameter>` and a newline, so it may hold
  `</parameter>` or `</tool_call>` as text. llama.cpp knows no other end.
  **frink differs** for a call sampled without the grammar: if the reply
  finishes without that ending, the value ends at its first
  `</parameter>`. A stream sends nothing of a value until its end is
  certain, so a value with a bare closing tag arrives when the reply
  ends, and arguments already sent never change. Such a call is also kept
  when one argument is undeclared, is not of its type, or has whitespace
  around a value that cannot be a string; llama.cpp drops the call.

### gpt-oss calls

```text
<|start|>assistant to=functions.get_weather<|channel|>commentary json<|message|>{"city": "Rome"}
<|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{"city": "Rome"}
```

The template selects this format, as in llama.cpp: one that holds
`<|channel|>`, but for llm-jp 4.1's and the Harmony XML ones. The served
name no longer matters.

- The grammar is llama.cpp's and is not lazy. It starts after the
  `<|start|>assistant` the prompt ends in. Under `auto` the reply is free
  text up to a call's `to=functions.`. Under a forced `tool_choice` it is
  thoughts and preambles, then the call.
- The function may be named in the role or in the channel, on the
  `commentary` or the `analysis` channel, with or without the type hint.
- A turn holds one call, also with `parallel_tool_calls`, and nothing
  after it or after the final message is read.
- The arguments are sent as the model spaced them, and end where their
  JSON ends: `<|call|>` inside a string is text.
- A named `tool_choice` allows that tool alone. **frink differs** here:
  llama.cpp's gpt-oss rule lets the model call any offered tool.
- Where llama.cpp's parser fails the whole reply, frink answers with what
  text it has and no call. A call to a tool that was not offered is
  dropped, so `content` may be empty. A message to another recipient, or a
  reply with no channel, comes back as text.

### Gemma 4 calls

```text
<|tool_call>call:get_weather{city:<|"|>Rome<|"|>,days:3}<tool_call|>
```

The template selects this format, as in llama.cpp: one that holds
`'<|tool_call>call:'`. The served name does not matter. One grammar,
llama.cpp's, serves `auto`, `required` and a named `tool_choice`. It is
not lazy: under `auto` it reads free text up to a call, and a forced turn
is one thought or none, then the call.

- **Scalar types are not enforced**, also under a forced `tool_choice`,
  as in llama.cpp: a `days` declared `integer` may come back as a string.
  `enum`, `const`, `pattern` and bounds are not enforced either, so check
  the values.
- `object` and `array` arguments work, at any depth. Their shape is
  enforced: the names, which of them are required, and an array's item
  shape, but not its length.
- The arguments come in the order the template writes them, sorted by
  name without regard to case. An optional one may be left out.
- A `parameters` schema llama.cpp cannot read (an unknown `type`, a
  `$ref` to nothing) leaves that tool's arguments free, with a warning in
  the log.
- `arguments` come back as JSON. A string ends only at `<|"|>`, so it may
  hold `<tool_call|>`. Text after a call is dropped, as in llama.cpp.
- A named `tool_choice` allows that tool alone. **frink differs** here:
  llama.cpp's Gemma 4 rule lets the model call any offered tool.
- For a reply sampled without the grammar, **frink keeps** what
  llama.cpp drops: a call whose arguments are out of order, missing,
  undeclared or a string without its quotes, a second call after text or
  whitespace, and the text from a channel other than `thought` or from a
  stray `<channel|>` on.

### Forced tool calls

Every format but [Qwen3-Coder's](#qwen3-coder-calls),
[gpt-oss's](#gpt-oss-calls), [Gemma 4's](#gemma-4-calls),
[Olala's](#olala) and [Functionary v3.2's](#functionary-v32) is described here.
`tool_choice: "required"` and a named `tool_choice` use a lazy grammar
built from the request's `tools`; each tool's `arguments` rule is its
`parameters` schema compiled to GBNF, and a named choice narrows the
union to one tool.

Unlike llama.cpp's eager grammar, the trigger is the wire format's
opening marker, because several families open a reasoning block in the
prompt and an eager call would be parsed as thinking. While waiting, the
grammar refuses only the end-of-generation tokens: the prefix is free,
but the turn cannot end before a call begins. A model that never opens
a call runs to `max_tokens` and finishes `"length"`.

| Shape | Formats | Root rule |
|---|---|---|
| JSON payload | Hermes/Qwen2.5, Mistral | a marker, a JSON object naming the tool, a closing marker |
| Bare JSON | Llama 3 | `{"name": …, "parameters": …}`, triggered on its first key |
| Named | `ministral3` | `[TOOL_CALLS]NAME[ARGS]`, then JSON |
| Elements | `glm47`, `minimax`, `deepseekv32`, `deepseekv4`, `minimax_m3` | an invoke element holding one element per argument |
| Inkling | `inkling` | `<\|content_invoke_tool_json\|>{"name":"NAME","args":{…}}<\|end_message\|>`, triggered on the call marker so the header and name before it are free |

The grammar's literals come from the same marker description the
streaming parser reads, so forced output always parses back.

Refused by property name, on the element formats: a property with no
declared `type`.

## Not yet

Audio input · MCP tool invocation · multi-GPU, tensor
parallel, prefill/decode disaggregation · streamed argument deltas for
the JSON-payload tool formats · `stream` on `/v1/completions`. Narrower
gaps are noted in their sections: refused embedding architectures,
requests that do not speculate, `/infill` on dedicated engines, the
per-task fields of `GET /slots`.

## Fields by endpoint

Fields the sections above do not cover.

| Endpoint | Field | Meaning |
|---|---|---|
| `/v1/chat/completions` | `tool_call_id` | On a `tool` message, the `id` of the call it answers |
| `/v1/responses` | `max_output_tokens` | The output budget, default 32768. Below 1 is a 400 |
| `/v1/responses` | `background`, `previous_response_id` | `background: true` and any `previous_response_id` are a 400: no responses are stored, so send the whole context in `input` |
| `/v1/messages` | `stop_sequences` | A list of [stop strings](#stop-sequences) |
| `/v1/messages`, `/v1/messages/count_tokens` | `system` | A string, or text blocks. The `cch=` stamp of Claude Code's `x-anthropic-billing-header` block is overwritten with `fffff`, as llama-server does, since it changes on each request and would keep the prefix cache from matching |
| `/v1/messages`, `/v1/messages/count_tokens` | `tools[].input_schema` | The tool's JSON schema, chat's `parameters` |
| `/v1/messages`, `/v1/messages/count_tokens` | `tool_choice.disable_parallel_tool_use` | `true` is chat's `parallel_tool_calls: false` |
| `/v1/embeddings` | `encoding_format` | `float`, the default. Anything else is a 400 |
| `/v1/score` | `text_1`, `text_2` | The two sides, each a string or a list of strings |
| `GET /v1/stream/{request_id}` | `?last_event_id=` | The `Last-Event-ID` header for a client that cannot set one; the header wins |
| `/v1/conversations`, `/v1/conversations/{conversation_id}` | `title`, `model`, `head_id` | `head_id` is the message the client has selected, which must be in the conversation; `""` clears it. In an update, a field left out keeps its value |
| `/v1/conversations`, `/v1/conversations/{conversation_id}` | `pinned`, `archived`, `group` | Where the conversation is kept. `group` is a name of at most 60 characters, and `""` takes it out of one. They do not change `updated_at`, and are left out of an answer when off |
| `GET /v1/conversations` | `q` (in the query) | Words, in any case: the title, or one message, has to contain all of them. A match in a message comes with a `snippet` of it |
| `/v1/conversations` | `messages` | The first messages, in the shape `append` takes |
| `/v1/conversations/{conversation_id}` | `append` | Messages to add. Each has an `id` new to the conversation and a `role`, and may have `parent_id` (the message it follows), `content`, `reasoning_content`, `reasoning_ms` and `metadata` |

## Fields that are read and not used

`metadata` on `/v1/messages`, `store` and `metadata` on
`/v1/responses`, `user` on the chat route, and `stream_options` (`usage`
always rides the final chunk) are accepted and change nothing. Fields
that would change the tokens or the text and are not implemented are
refused by name (the 501 rows above). Any field this page does not name
is dropped by the JSON parser without an error.
`crates/frink-server/tests/documented_request_fields.rs` holds the page
to naming every field the server reads.

See [`plans/north-star.md`](plans/north-star.md) for what comes next.
