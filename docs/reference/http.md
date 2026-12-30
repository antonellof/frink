# HTTP API

The server listens on `http://127.0.0.1:8383`. It answers in the shapes of OpenAI,
Anthropic and llama.cpp, so most clients need only the address.

| Client | Base address |
|---|---|
| OpenAI libraries and tools | `http://127.0.0.1:8383/v1` |
| Anthropic libraries and tools | `http://127.0.0.1:8383` |
| llama.cpp clients | `http://127.0.0.1:8383` |

## Signing in

Without `--api-key`, no key is needed; give a library any text. With it, every route
but `/health` wants one of these headers:

```
Authorization: Bearer <key>
x-api-key: <key>
```

A key opens every route, `/admin` included. A request can be up to 100 MiB.

## Text

| Route | What it does |
|---|---|
| [`POST /v1/chat/completions`](chat-completions.md) | OpenAI's chat |
| [`POST /v1/completions`](text-routes.md#v1completions) | OpenAI's older text completion |
| [`POST /v1/responses`](text-routes.md#v1responses) | OpenAI's Responses |
| [`POST /v1/messages`](text-routes.md#v1messages) | Anthropic's Messages |
| [`POST /v1/messages/count_tokens`](text-routes.md#v1messages) | The size of such a request, without an answer |
| [`POST /completion`](text-routes.md#completion), `POST /completions` | llama.cpp's completion |
| [`POST /infill`](text-routes.md#infill) | llama.cpp's completion in the middle of a text |
| [`POST /apply-template`](text-routes.md#tokens-and-templates) | The prompt a chat becomes |
| [`POST /v1/tokenize`](text-routes.md#tokens-and-templates), `POST /tokenize` | Text to tokens |
| [`POST /v1/detokenize`](text-routes.md#tokens-and-templates), `POST /detokenize` | Tokens to text |

## Vectors and scores

| Route | What it does |
|---|---|
| [`POST /v1/embeddings`](embeddings.md#embeddings) | A vector for each text |
| [`POST /v1/rerank`](embeddings.md#reranking), `POST /rerank` | Documents in order of how well they answer a question |
| [`POST /v1/score`](embeddings.md#scores), `POST /score` | A score for each pair of texts |

## Requests in progress

| Route | What it does |
|---|---|
| [`POST /v1/cancel`](managing.md#cancel-a-request) | Stops an answer |
| [`POST /v1/chat/completions/control`](managing.md#end-a-thought) | Ends the thinking of a running answer |
| [`GET /v1/stream/{request_id}`](managing.md#resume-a-stream) | Continues a stream after the connection dropped |
| [`GET /v1/stream/{request_id}/poll`](managing.md#resume-a-stream) | The same, as plain JSON |

## The server

| Route | What it does |
|---|---|
| [`GET /health`](managing.md#health) | Whether it is ready |
| `GET /v1/models` | The model that is loaded |
| [`GET /admin/models`](managing.md#change-the-model) | The models it could load |
| [`POST /admin/models/load`](managing.md#change-the-model), `POST /admin/models/unload` | Changes the model |
| [`POST /admin/models/delete`](managing.md#change-the-model) | Deletes a model's files |
| [`POST /admin/download`](managing.md#change-the-model) | Downloads a model from Hugging Face |
| [`GET /admin/tasks`](managing.md#change-the-model), `POST /admin/tasks/{task_id}/cancel` | Loads and downloads in progress |
| [`POST /sleep`](managing.md#sleep), `POST /wake_up`, `GET /is_sleeping` | Frees the memory, and loads again |
| [`GET /admin/host`](managing.md#change-the-model) | The machine and the model families it can run |
| [`GET /admin/experts`](managing.md#numbers) | Which experts of a mixture-of-experts model are used, live |
| [`GET /admin/agents/sessions`](agent-sessions.md#routes), `POST /admin/agents/sessions` | Coding agents that the server runs. Off without `--agent-dir` |
| [`GET /admin/agents/sessions/{session_id}/events`](agent-sessions.md#routes) | One of them, live |
| [`POST /admin/agents/sessions/{session_id}/message`](agent-sessions.md#routes), `POST /admin/agents/sessions/{session_id}/answer`, `POST /admin/agents/sessions/{session_id}/stop`, `POST /admin/agents/sessions/{session_id}/delete` | Talks to it, answers it, stops it, deletes it |
| [`POST /admin/agents/sessions/{session_id}/ask`](agent-sessions.md#claude-code) | Where an agent's program asks before a tool runs. Not for a page |
| [`GET /v1/stats`](managing.md#numbers), `GET /v1/requests`, `GET /admin/stats` | Speed and the latest requests |
| [`GET /metrics`](managing.md#numbers), `GET /cache/stats` | Counters, for Prometheus and as JSON |
| [`GET /props`](managing.md#properties-and-slots), `POST /props` | llama.cpp's properties. The `POST` is refused |
| [`GET /slots`](managing.md#properties-and-slots) | What each seat is doing |
| [`POST /slots/{id_slot}`](managing.md#saved-prompts) | Saves, restores or erases a prompt |
| [`GET /lora-adapters`](managing.md#lora-adapters), `POST /lora-adapters` | The adapters and their strength |
| [`GET /v1/conversations`](managing.md#conversations), `POST /v1/conversations` | Conversations kept by the server |
| `GET /v1/conversations/{conversation_id}`, `POST /v1/conversations/{conversation_id}` | One of them |
| `POST /v1/conversations/{conversation_id}/delete` | Deletes one |
| `POST /v1/conversations/{conversation_id}/messages/{message_id}/delete` | Deletes a message and what is below it |
| [`GET /v1/cache/status`](managing.md#before-stopping), `POST /v1/cache/rebuild` | The memory shared by requests |
| [`POST /v1/admin/prepare-stop`](managing.md#before-stopping) | Lets answers finish before a stop |

`GET /v1/responses/{id}` and `POST /v1/responses/{id}/cancel` always answer 404,
since the server keeps no responses. `GET /` is a 404 too: the web page is
[Frink Studio](../guide/studio.md), a separate program.

## Not supported

- Audio and video.
- `stream` on `/v1/completions`. Use the chat route or `/completion`.
- Beam search.

A field that the server knows and cannot honour is an [error](errors.md) with the
field's name.
