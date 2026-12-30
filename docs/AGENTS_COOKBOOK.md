# Agents and editors

Any tool that lets you change the address of its API can use a model on your machine.

## In one command

In your project's folder:

```bash
frink start claude
```

This opens Claude Code on a model on your machine. `pi`, `opencode` and `codex` work the
same way. The agent has to be installed; if it is not, the command says how its makers
install it and stops.

If a Frink server is already running, the agent uses it. If not, one is started for the
agent and stops when the last agent that uses it ends, also when a terminal is closed or
something crashes. The options for the model are those of
[`frink serve`](reference/serve.md), and what follows `--` goes to the agent:

```bash
frink start claude -m model.gguf
frink start codex -hf owner/repo-GGUF:Q4_K_M -c 65536
frink start pi -- -p "What does this project do?"
```

With no model named, it takes the only one it finds in `FRINK_MODEL_DIR`, `./models` or
Frink's cache. If there are several it asks, or lists them and stops when there is no
terminal to ask in.

| Option | What it does |
|---|---|
| `--port N` | Another port than 8383, for a second model |
| `--keep` | Leaves the server running afterwards |
| `--join` | Uses the server that is there, and never starts one |

[`frink start`](reference/start.md) has the details.

**Your own settings stay as they are.** The agent is told about the server for this
session only. Keys for cloud providers are not passed on to it, so a session cannot use
one by mistake. Conversations are kept where the agent always keeps them.

## The model

An agent needs a model that can [call tools](guide/tool-calls.md) and a long context,
because its own instructions come before your first word: about 19,000 tokens for Claude
Code, 6,500 for Codex and 1,400 for pi. `frink start` says when a model lacks either, and
stops when the instructions alone do not fit.

The first answer takes longest, since all of the instructions are read. After that only
what is new is read.

## By hand

For a tool that `frink start` does not know, or settings that last. Start the server:

```bash
FRINK_PREFIX_CACHE_ENTRIES=2 frink serve -m model.gguf --alias local
```

An agent sends the whole conversation at every step. The variable keeps the last two in
memory, so that only the new part is read. The server takes the largest context that fits:

```bash
curl -s http://127.0.0.1:8383/props | grep -o '"n_ctx":[0-9]*'
```

Then tell the tool:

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
| `context_length_exceeded` | The conversation is longer than the context. Use a larger `-c`, or a smaller model or quantization so that more fits |
| The call appears as text in the answer | The model's template is not one of those [Frink reads](API.md#tool-call-formats), or the model was not trained for tools |
| Every step is slow to start | The conversation is read again each time. Check that `cached_tokens` in `usage` is more than 0 |
| The second agent waits for the first | The server answers one request at a time. See below |
| `frink start` says that another instance holds a model | One Frink process holds a model at a time. Stop the other, join it with its `--port`, or add `--allow-multiple-instances` |

## Several agents

```bash
FRINK_PAGED_KV_BLOCKS=4096 FRINK_PAGED_KV_BLOCK_SIZE=16 \
  frink serve -m model.gguf --alias local -np 4
```

Up to four answers are written at the same time, and instructions they have in common are
kept once. Agents opened with `frink start --join` use it. [Many clients](guide/many-clients.md) explains the choice.

Some models have an engine of their own and are always served one at a time: DeepSeek V2 to
V4.1, Gemma 4, GLM-5.2, GLM-5.3-Flash, Inkling 2, Mistral 5
and Qwen4.

## Free the memory for a while

```bash
curl -X POST http://127.0.0.1:8383/sleep
curl -X POST http://127.0.0.1:8383/wake_up
```

The server goes on running, and loads the same model again when it wakes.
