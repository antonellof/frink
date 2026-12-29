# The server

```bash
frink serve -m model.gguf --alias local
```

`frink serve` and `frink-server` are the same program. It listens on
`127.0.0.1:8383`; `--host` and `--port` change that.

## APIs

| Client | Address | Route |
|---|---|---|
| OpenAI | `http://127.0.0.1:8383/v1` | `/v1/chat/completions`, `/v1/completions` |
| OpenAI Responses | `http://127.0.0.1:8383/v1` | `/v1/responses` |
| Anthropic | `http://127.0.0.1:8383` | `/v1/messages` |
| llama.cpp | `http://127.0.0.1:8383` | `/completion`, `/infill` and others |

All of them use the same model at the same time. A field that Frink does not
support is an error with the field's name, not a different answer.
[HTTP API](../reference/http.md) has the fields of each.

## Streaming

`"stream": true` sends the answer as it is written, in the form each API uses. If
the connection drops, a client can
[continue the stream](../reference/managing.md#resume-a-stream) from the last event it got.

To stop an answer, close the connection, or send its `request_id` to
`/v1/cancel`.

## Options of a request

| Field | Effect |
|---|---|
| `max_tokens` | The most tokens to generate |
| `temperature`, `top_p`, `top_k`, `min_p`, `seed` | Sampling |
| `stop` | Texts that end the answer |
| `response_format` | JSON, or a schema: [Structured output](structured-output.md) |
| `tools`, `tool_choice` | [Tool calls](tool-calls.md) |
| `reasoning_effort` | How much the model thinks, where its template allows it |
| `reasoning_budget_tokens` | The most tokens it may think |

When a request gives no temperature, Frink uses the one in the model's file, and 0
when there is none. `--temp`, `--top-p` and the others
[set the server's own](../reference/serve.md#defaults-for-requests).

## Another model

One server holds one model. It can be changed without a restart:

```bash
curl http://127.0.0.1:8383/admin/models
curl -X POST http://127.0.0.1:8383/admin/models/load \
  -H 'content-type: application/json' -d '{"id": "Qwen3-0.6B-Q4_K_M"}'
```

The first request lists the models in the folder of the current one, and in
`FRINK_MODEL_DIR` when it is set. The second takes an `id` from that list.

`/sleep` frees the memory and `/wake_up` loads the model again.
[Admin](../reference/managing.md) has the rest.

## Watching it

| Route | What it reports |
|---|---|
| `/health` | Whether the server is ready, and what it can do |
| `/metrics` | Counters for Prometheus |
| `/v1/stats`, `/v1/requests` | Speed now, and the latest requests |
| `/slots` | What each seat is doing, with `-np N` |

## Next

- [Many clients](many-clients.md): batching and shared prompts
- [Containers and security](deploy.md): keys, TLS and Docker
- [Agents and editors](../AGENTS_COOKBOOK.md)
