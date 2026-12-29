# Errors

An error has a status and, in most cases, a body in the form of the API you called. On
the OpenAI routes:

```json
{"error": {"message": "max_tokens must be at least 1",
           "type": "invalid_request_error", "param": "max_tokens", "code": null}}
```

`message` names the field, or what is missing.

| Status | Meaning | What to do |
|---|---|---|
| 400 | A value is wrong, or the request can never fit | Change the request |
| 401 | The key is missing or wrong | Send [a key](http.md#signing-in) |
| 404 | No such route, model, task or request | Check the name |
| 409 | Something else is in progress, such as a load | Wait for it |
| 410 | The part of the stream you ask for is gone | Send the request again |
| 413 | The body is over 100 MiB | Send less |
| 422 | The JSON does not have the expected form | Compare it with the route's fields |
| 429 | Over the server's limit of requests a minute | Wait |
| 501 | Frink knows the field or route and does not support it here | Leave it out |
| 503 | Not now | Wait for the seconds in `Retry-After` |

## The request does not fit

A 400 with one of these in `code` will be the same however often it is sent:

| `code` | Meaning | What to do |
|---|---|---|
| `context_length_exceeded` | The prompt is longer than the context | Shorten it, or start the server with a larger `-c` |
| `device_memory_budget_exceeded` | Prompt and answer need more memory than the server has for them | Lower `max_tokens` or `n`, or use a smaller model |

`estimated_bytes` and `limit_bytes` in the body are the sizes.

## Not now

| `type` | Why |
|---|---|
| `model_not_loaded` | No model is loaded. [Load one](managing.md#change-the-model) |
| `server_sleeping` | It is [asleep](managing.md#sleep) |
| `cache_rebuilding` | Its memory is being divided again |

A 503 without these means that the queue is full.

## The server does not start

| Message | What to do |
|---|---|
| `… instance(s) are already running a model` | Stop the other one, or add `--allow-multiple-instances` |
| It names an architecture, a tensor or a key of the file | The model is not supported. See [Supported models](models.md) |
| It names an option | The option, or that value of it, does not exist here. See [frink serve](serve.md) |
| It asks for a key | It will not listen beyond this machine without `--api-key` |
