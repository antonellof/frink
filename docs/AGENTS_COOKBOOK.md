# Agents and editors

Any tool that lets you change the address of its API can use a model on your machine.

## Start the server for an agent

```bash
FRINK_PREFIX_CACHE_ENTRIES=2 frink serve -m model.gguf --alias local
```

An agent sends the whole conversation at every step. The variable keeps the last two in
memory, so that only the new part is read.

Agents need a model that can [call tools](guide/tool-calls.md) and a long context: their
own instructions are often more than 20,000 tokens. The server takes the largest context
that fits:

```bash
curl -s http://127.0.0.1:8383/props | grep -o '"n_ctx":[0-9]*'
```

## Set up a tool

::: code-group

```bash [Claude Code]
export ANTHROPIC_BASE_URL=http://127.0.0.1:8383
export ANTHROPIC_AUTH_TOKEN=none
export ANTHROPIC_MODEL=local
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768   # the server's n_ctx
claude
```

```toml [Codex]
# ~/.codex/config.toml
model = "local"
model_provider = "frink"

[model_providers.frink]
name = "Frink"
base_url = "http://127.0.0.1:8383/v1"
wire_api = "responses"
```

```json [OpenCode]
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "frink": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Frink",
      "options": { "baseURL": "http://127.0.0.1:8383/v1" },
      "models": { "local": { "name": "Local model" } }
    }
  }
}
```

```bash [Others]
export OPENAI_BASE_URL=http://127.0.0.1:8383/v1
export OPENAI_API_KEY=none
```

:::

In a tool with a settings page, such as Cline, choose the provider called *OpenAI
compatible*, and give it `http://127.0.0.1:8383/v1`, any key and the model `local`.

An editor that sends requests from its maker's servers instead of from your machine cannot
reach `127.0.0.1`.

If the server has a [key](guide/deploy.md#a-key), put it where these say `none`.

## When it does not work

| What you see | Why |
|---|---|
| `context_length_exceeded` | The agent's instructions are longer than the context. Use a smaller model or quantization, so that more fits |
| The call appears as text in the answer | The model's template is not one of those [Frink reads](API.md#tool-call-formats), or the model was not trained for tools |
| Every step is slow to start | The conversation is read again each time. Check that `cached_tokens` in `usage` is more than 0 |
| The second agent waits for the first | The server answers one request at a time. See below |

## Several agents

```bash
FRINK_PAGED_KV_BLOCKS=4096 FRINK_PAGED_KV_BLOCK_SIZE=16 \
  frink serve -m model.gguf --alias local -np 4
```

Up to four answers are written at the same time, and instructions they have in common are
kept once. [Many clients](guide/many-clients.md) explains the choice.

Some models have an engine of their own and are always served one at a time: DeepSeek V2 to
V4.1, Gemma 4, GLM-5.2, GLM-5.3-Flash, Inkling 2, Mistral 5
and Qwen4.

## Free the memory for a while

```bash
curl -X POST http://127.0.0.1:8383/sleep
curl -X POST http://127.0.0.1:8383/wake_up
```

The server goes on running, and loads the same model again when it wakes.
