# Other text routes

They run the same model as [chat completions](chat-completions.md), in the shapes that
other clients expect.

## /v1/messages

Anthropic's Messages. `max_tokens`, `system`, `messages`, `stop_sequences`,
`temperature`, `top_p`, `top_k`, `tools`, `tool_choice`, `thinking`, images and
`stream` work as in that API.

```bash
curl http://127.0.0.1:8383/v1/messages \
  -H 'content-type: application/json' \
  -d '{"model": "local", "max_tokens": 50,
       "messages": [{"role": "user", "content": "Say hi"}]}'
```

```json
{"id": "msg_…", "type": "message", "role": "assistant", "model": "local",
 "content": [{"type": "text", "text": "Hi"}],
 "stop_reason": "end_turn", "stop_sequence": null,
 "usage": {"input_tokens": 0, "output_tokens": 1, "cache_read_input_tokens": 37}}
```

`input_tokens` leaves out what was read from the cache. The same body sent to
`/v1/messages/count_tokens` returns `{"input_tokens": 37}`.

## /v1/responses

OpenAI's Responses, which `codex` uses. `input`, `instructions`, `max_output_tokens`,
`tools`, `reasoning`, images and `stream` work.

```bash
curl http://127.0.0.1:8383/v1/responses \
  -H 'content-type: application/json' \
  -d '{"input": "Say hi", "max_output_tokens": 50}'
```

The server keeps no responses. Send the whole conversation in `input`:
`previous_response_id` and `background` are errors.

## /v1/completions

OpenAI's older route: a text goes in and its continuation comes out. No chat template
is applied.

```bash
curl http://127.0.0.1:8383/v1/completions \
  -H 'content-type: application/json' \
  -d '{"prompt": "The capital of France is", "max_tokens": 4}'
```

`max_tokens` is 16 when left out. The sampling fields are those of the chat route.

| Also | What it does |
|---|---|
| `echo` | Returns the prompt before the text |
| `logprobs` | A number up to 5: that many likely tokens at each place |
| `prompt_logprobs` | The same for the prompt |
| `skip_special_tokens` | `false` writes the model's control tokens, which are left out otherwise. Also on `/completion` and `/infill` |

The prompt is one text, not a list. `stream` and `suffix` are errors.

## /completion

llama.cpp's own completion, also at `/completions`. It takes llama.cpp's names:

| Field | What it does | Default |
|---|---|---|
| `prompt` | The text to continue | |
| `n_predict` | The longest answer. `-1` goes on to the end of the context | -1 |
| `repeat_penalty`, `repeat_last_n` | Penalty for recent tokens | off |
| `json_schema`, `grammar` | The form of the answer | |
| `stream` | Sends it as it is written, without a `[DONE]` at the end | `false` |

The other sampling fields are those of the chat route. The answer is llama.cpp's flat
object, with `content`, `stop_type` and `timings`.

## /infill

Writes what goes between two texts, for editors. The model must have been trained for
it.

```bash
curl http://127.0.0.1:8383/infill \
  -H 'content-type: application/json' \
  -d '{"input_prefix": "def add(a, b):\n    ",
       "input_suffix": "\n\nprint(add(1, 2))\n", "n_predict": 32}'
```

`input_extra` is a list of other files, each with a `filename` and a `text`. The rest is
as in `/completion`.

## Tokens and templates

| Route | Request | Answer |
|---|---|---|
| `/v1/tokenize` | `{"content": "Hello world"}` | `{"tokens": [9906, 1917], "count": 2}` |
| `/v1/detokenize` | `{"tokens": [9906, 1917]}` | `{"text": "Hello world", "content": "Hello world"}` |
| `/apply-template` | `{"messages": […]}` | `{"prompt": "…"}`, what the model would read |

With `"add_special": true`, `/v1/tokenize` puts the model's first token in front.

Every rule and exception: [HTTP API in depth](../API.md#llamacpps-native-completion).
