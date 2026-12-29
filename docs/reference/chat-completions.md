# Chat completions

`POST /v1/chat/completions`, as in OpenAI's API.

```bash
curl http://127.0.0.1:8383/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 50}'
```

## The request

Only `messages` is required.

### Text and length

| Field | What it does | Default |
|---|---|---|
| `messages` | The conversation: `system`, `user`, `assistant` and `tool` messages | |
| `model` | Not read. The loaded model answers | |
| `max_tokens` | The longest answer. Also `max_completion_tokens` | 32768, or what fits |
| `stop` | A text, or a list, that ends the answer | |
| `ignore_eos` | Goes on until `max_tokens` | `false` |
| `n` | How many answers | 1 |
| `best_of` | Writes this many and returns the `n` best | |
| `continue_final_message` | Whether a last message from the assistant is continued | `true` |

### Sampling

Without these, the server uses the values in the model's file or its own
[options](serve.md#defaults-for-requests), and temperature 0 when there are none.

| Field | What it does |
|---|---|
| `temperature` | `0` always takes the likeliest token |
| `top_p`, `top_k`, `min_p` | Which tokens may be chosen |
| `seed` | The same seed gives the same answer |
| `presence_penalty`, `frequency_penalty` | OpenAI's penalties |
| `repetition_penalty` | Makes recent tokens less likely. `1` is off |
| `logit_bias` | Raises or lowers tokens, by id or by text. `false` bans one |
| `allowed_token_ids`, `bad_words` | Only these tokens, or never these words |

::: details Less common samplers

`typical_p`, `top_n_sigma`, `xtc_probability`, `xtc_threshold`, `dynatemp_range`,
`dynatemp_exponent`, `dry_multiplier`, `dry_base`, `dry_allowed_length`,
`dry_penalty_last_n`, `dry_sequence_breakers` and `samplers` are llama.cpp's, and mean
what the options of [`frink run`](run.md#sampling) mean. They are off when left out.

:::

### Form of the answer

| Field | What it does |
|---|---|
| `response_format` | `{"type": "json_object"}`, or `json_schema` with a schema |
| `grammar` | A GBNF grammar |

The guide is [Structured output](../guide/structured-output.md).

### Tools

| Field | What it does | Default |
|---|---|---|
| `tools` | The functions the model may ask for | |
| `tool_choice` | `auto`, `none`, `required`, or one function | `auto` |
| `parallel_tool_calls` | `false` returns only the first call | `true` |

The guide is [Tool calls](../guide/tool-calls.md).

### Thinking

| Field | What it does |
|---|---|
| `reasoning_effort` | How much to think, in the words the model's template knows. `none` turns it off |
| `reasoning_budget_tokens` | The most tokens of thought. `0` is none |
| `reasoning_budget_message` | A text put in when that runs out |
| `reasoning_format` | `none` leaves the thought inside `content` |
| `thinking` | `{"type": "enabled"}` or `{"type": "disabled"}`, as DeepSeek has it |
| `chat_template_kwargs` | Variables for the model's template |

### Images

A part of a message can be an image, when the server has a
[projector](../guide/images.md#on-the-server):

```json
{"role": "user", "content": [
  {"type": "text", "text": "What is this?"},
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0…"}}
]}
```

### Probabilities

| Field | What it does |
|---|---|
| `logprobs` | `true` returns the logarithm of each token's probability. Not with `stream` |
| `top_logprobs` | And of up to 20 others at each place |
| `post_sampling_probs` | The probabilities after sampling instead of the model's own |

### The server

| Field | What it does |
|---|---|
| `stream` | Sends the answer as it is written |
| `stream_resumable` | Keeps the stream, so that it can be [resumed](managing.md#resume-a-stream) |
| `priority` | Higher goes first when requests wait. A whole number, `0` when left out |
| `cache_salt` | Requests share stored prompts only with others that have the same text here |
| `lora` | [Strength of each adapter](managing.md#lora-adapters) for this request |
| `session_id` | Adds the exchange to a [conversation](managing.md#conversations) kept by the server |
| `truncate_prompt_tokens` | Keeps only the last N tokens of the prompt |
| `skip_special_tokens`, `return_tokens_as_token_ids` | How tokens are written in the answer |

## The answer

```json
{
  "id": "chatcmpl-b10e14866640000000",
  "object": "chat.completion",
  "model": "local",
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "Hi"},
    "finish_reason": "stop"
  }],
  "usage": {
    "prompt_tokens": 37, "completion_tokens": 1, "total_tokens": 38,
    "prompt_per_second": 97.6, "predicted_per_second": 133.8,
    "time_to_first_token_ms": 379.2, "cached_tokens": 0
  }
}
```

In `message`, `reasoning_content` holds the thought and `tool_calls` the calls, when
there are any.

| `finish_reason` | Why it ended |
|---|---|
| `stop` | The model was done, or a `stop` text came |
| `length` | `max_tokens`, or the end of the context |
| `tool_calls` | The model asks for a tool |
| `cancelled` | The request was [cancelled](managing.md#cancel-a-request) |

### usage

| Field | What it says |
|---|---|
| `prompt_tokens`, `completion_tokens`, `total_tokens` | As in OpenAI's API |
| `completion_tokens_details.reasoning_tokens` | How many of them were thought |
| `cached_tokens` | Tokens of the prompt that were already in memory |
| `time_to_first_token_ms` | The wait for the first token |
| `prompt_eval_duration_ms`, `generation_duration_ms` | Time reading, and time writing |
| `prompt_per_second`, `predicted_per_second` | The same as speeds |
| `draft_tokens`, `accepted_draft_tokens`, `acceptance_length` | How [speculative decoding](../guide/speculative-decoding.md) went |

A number that was not measured is left out.

## Streaming

With `"stream": true` the answer comes as server-sent events, one piece each, and
ends with `[DONE]`. `usage` is in the last piece.

```
data: {"id":"chatcmpl-…","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","content":"Hi"},"finish_reason":null}]}

data: {"id":"chatcmpl-…","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{…}}

data: [DONE]
```

After 15 seconds of silence an empty piece is sent, so that proxies keep the
connection open. Closing the connection stops the answer.

Every rule and exception of these fields:
[HTTP API in depth](../API.md#chat-completions-fields).
