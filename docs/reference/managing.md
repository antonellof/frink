# Managing the server

The guide is [The server](../guide/server.md). With `--api-key`, all routes here but
`/health` need the key.

## Health

`GET /health` answers 200 when the server is ready and 503 when no model is loaded.

```json
{"state": "ready",
 "model": {"id": "local", "tokenizer": "gguf-bpe", "synthetic_weights": false},
 "capabilities": [{"id": "metal", "available": true, "reason": "available", "detail": "…"}],
 "version": "0.93.0", "uptime_seconds": 12.5}
```

`capabilities` says for `cpu`, `metal`, `cuda` and others whether each can be used and, if
not, why.

## Change the model

| Route | Body | What it does |
|---|---|---|
| `GET /admin/models` | | Lists the models in the server's folder |
| `POST /admin/models/load` | `{"id": "Qwen3-0.6B-Q4_K_M"}` | Loads one of them. Add `"mmproj"` for its projector |
| `POST /admin/models/unload` | | Drops the model |
| `POST /admin/models/delete` | `{"id": "…", "path": "…"}`, both from the list | Deletes a model's files for good |
| `POST /admin/download` | `{"repo": "Qwen/Qwen3-0.6B-GGUF", "file": "*Q8_0.gguf"}` | Downloads a model into the folder |
| `GET /admin/tasks` | | Shows loads and downloads, with their progress |
| `POST /admin/tasks/{task_id}/cancel` | | Stops one |
| `GET /admin/host` | | Shows the memory, the free disk and the model families it can run |

A model that is split into parts is one download: name any of them, with its folder if it
is in one (`"Q4_K_M/model-Q4_K_M-00001-of-00002.gguf"`). It is listed once every part is
there. A download that was stopped goes on where it was when you ask for it again.

A load and a download answer at once with a `task_id`, and go on by themselves. Requests
already running finish on the old model.

The folder is that of the model the server started with, plus
[`FRINK_MODEL_DIR`](environment.md#models).

## Sleep

`POST /sleep` frees the model's memory and `POST /wake_up` loads it again.
`GET /is_sleeping` answers `{"is_sleeping": false}`. While asleep, requests for text get a
503.

## Cancel a request

Close the connection, or send the `id` of the answer:

```bash
curl http://127.0.0.1:8383/v1/cancel \
  -H 'content-type: application/json' -d '{"request_id": "chatcmpl-…"}'
```

For `/v1/messages` the id is in the `request-id` header. The answer so far is kept, with
`finish_reason` `cancelled`.

## End a thought

Start a chat stream with `"reasoning_control": true`, and send its `id` when you have
waited long enough. The model stops thinking and writes its answer:

```bash
curl http://127.0.0.1:8383/v1/chat/completions/control \
  -H 'content-type: application/json' -d '{"id": "chatcmpl-…", "action": "reasoning_end"}'
```

It answers `{"success": true}`, or `false` with a `message` that says why.

## Resume a stream

A chat request with `"stream": true` and `"stream_resumable": true` numbers its events.
If the connection drops, the answer goes on being written, and a client can ask for the
rest:

```bash
curl -N http://127.0.0.1:8383/v1/stream/chatcmpl-… -H 'Last-Event-ID: chatcmpl-…:41'
```

`GET /v1/stream/{request_id}/poll?from=42` returns the same events as JSON. A finished
stream is kept for two minutes. Such an answer is stopped only by `/v1/cancel`.

## Numbers

| Route | What it gives |
|---|---|
| `GET /v1/stats` | Speed now, requests in progress and done, memory |
| `GET /v1/requests` | The latest 200 requests, with their times. `?since=` continues from `next_cursor` |
| `GET /admin/experts` | For a mixture-of-experts model: how often each expert was used, and which are in memory. `?stream=true` goes on with what changes, as server-sent events |
| `GET /admin/stats` | Totals since the start, and the same requests |
| `GET /metrics` | Counters and histograms for Prometheus |
| `GET /cache/stats` | How often stored prompts and answers were used |

The most useful in `/metrics`:

| Name | What it counts |
|---|---|
| `frink_prompt_tokens_total`, `frink_generation_tokens_total` | Tokens read and written |
| `frink_prompt_tokens_cached_total` | Tokens that were already in memory |
| `frink_time_to_first_token_seconds` | The wait for the first token |
| `frink_time_per_output_token_seconds` | The time for each token after it |
| `frink_request_duration_seconds` | The whole request |
| `frink_scheduler_queue_depth` | Requests waiting, with `-np` or `-cb` |

## Properties and slots

`GET /props` gives llama.cpp's properties: the default sampling, the context, the chat
template and whether images are read. `GET /slots` lists the seats of `-np N` and what each
is doing. Without `-np` there are no seats, and it answers 501.

## Saved prompts

The state after a long system prompt can be written to a file and read back after a
restart. It needs a folder and the prompt cache:

```bash
FRINK_PREFIX_CACHE_ENTRIES=8 frink serve -m model.gguf --slot-save-path ./slots
```

```bash
curl -X POST 'http://127.0.0.1:8383/slots/0?action=save' \
  -H 'content-type: application/json' \
  -d '{"filename": "system.fslot", "prompt": "You are a terse assistant."}'
```

`action=restore` with the same `filename` reads it, and `action=erase` forgets it. A file
made with another model is refused.

## LoRA adapters

For adapters given with `--lora` or `--lora-scaled`:

```bash
curl http://127.0.0.1:8383/lora-adapters                                 # list them
curl http://127.0.0.1:8383/lora-adapters -d '[{"id": 1, "scale": 0.5}]'  # set the strength
```

An adapter that is not in the list gets strength 0. A request can have its own, for itself
only: `"lora": [{"id": 0, "scale": 0.25}]`.

## Conversations

The server can keep conversations, one file each, in
[`FRINK_CONVERSATIONS_DIR`](environment.md#files).

| Route | Body | What it does |
|---|---|---|
| `GET /v1/conversations` | | Lists them, newest first |
| `GET /v1/conversations?q=rome+hotel` | | Lists those that contain both words, with a `snippet` |
| `POST /v1/conversations` | `{"title": "Trip"}` | Makes one |
| `GET /v1/conversations/{conversation_id}` | | Reads one, with its messages |
| `POST /v1/conversations/{conversation_id}` | `{"title": "…", "append": […]}` | Renames it, or adds messages |
| `POST /v1/conversations/{conversation_id}/delete` | | Deletes it |
| `POST /v1/conversations/{conversation_id}` | `{"pinned": true, "group": "Trips"}` | Files it; `archived` too |
| `POST /v1/conversations/{conversation_id}/messages/{message_id}/delete` | | Deletes a message and what is below it |

A chat request with that id in `session_id` adds its answer to it.

## Before stopping

`POST /v1/admin/prepare-stop` takes no new requests. It answers 503 while answers are being
written, and 200 when all are done and the process can be stopped.

`GET /v1/cache/status` and `POST /v1/cache/rebuild` show and change the memory that
requests share, when [`FRINK_KV_POOL_BLOCKS`](../CONFIG.md#tuning) sets one.

Every field: [HTTP API in depth](../API.md#admin-control-surface).
