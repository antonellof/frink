# frink start

Opens a coding agent on a local model.

```bash
frink start claude -m model.gguf
```

The guide is [Agents and editors](../AGENTS_COOKBOOK.md).

```
frink start <claude|pi|opencode|codex> [options] [-- <the agent's arguments>]
```

Run it in the project's folder. To have the server run an agent for a web page instead,
see [Agent sessions](agent-sessions.md).

## Options

| Option | What it does | Default |
|---|---|---|
| `--port` N | The server's port, on this machine | 8383 |
| `--keep` | Leaves a server that this command started running | off |
| `--join` | Uses the server on the port, and never starts one | off |
| `-m`, `-hf`, `-c`, `-ngl`, … | The options of [`frink serve`](serve.md), for a new server | |

`--host` other than `127.0.0.1`, `--port 0` and `--ssl-*` are errors here.

## The server

A Frink server on the port is joined, whichever model it has. It is an error, and nothing
is started, when

- `-m` or `-hf` names another model than the one it has,
- another option is given that it was not started with,
- it wants a key and `FRINK_API_KEY` is not set to it,
- the program on the port is not a Frink server.

Name another `--port` to have a second server.

With no server there, one is started as `frink serve` would be, on `127.0.0.1`, with

- the name `local` for the model, unless `--alias` gives one,
- `FRINK_PREFIX_CACHE_ENTRIES=2`, for a model and options that allow it,
- its log, journal and saved conversations in `~/.cache/frink/start/<port>/` (or under
  `FRINK_CACHE`), not in your project.

It stops with the last agent that uses it. It is never stopped if this command did not
start it, or started it with `--keep`. Stopping it needs macOS or
Linux: elsewhere use `--keep` or `--join`.

A key for the server is read from `FRINK_API_KEY`, `--api-key` or `--api-key-file`. It is
given on by the environment or in a file that only you can read. It is not printed, and
Frink does not put it in the arguments of the programs it starts. An `--api-key` you type
is itself visible to other users of the machine, so prefer the variable.

## The model

| Named by | |
|---|---|
| `-m`, `-hf` | As for `frink serve`. `-hf` downloads the model the first time |
| `FRINK_MODEL_PATH` | When neither is given |
| nothing | The only model in `FRINK_MODEL_DIR`, `./models` and Frink's cache. With several you are asked, or shown the list |

Before the agent starts, the command stops if the model makes embeddings, or if its
context is too short for the agent's own instructions. It warns if little is left beside
them, and if the model's chat template has no place for tools.

## The agent

Ctrl-C goes to the agent, and the exit code is the agent's.

| Agent | How it is told |
|---|---|
| Claude Code | Environment variables, and the same in a temporary file for `--settings`, which wins over your settings file. Every model and subagent is the local one. Update checks, telemetry and requests for a title are off |
| pi | A temporary extension given with `-e`, with `--provider` and `--model`. `PI_OFFLINE=1` stops its update checks |
| opencode | `OPENCODE_CONFIG_CONTENT`. Version 2 also gets `--standalone`, since its background server would not see it |
| Codex | `-c` options that define a provider. Web search, update checks and analytics are off |

Each is told the context the server has. `NO_PROXY` gets this machine's address.

The keys of model providers, such as `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` and
`GEMINI_API_KEY`, are taken out of the agent's environment. `GITHUB_TOKEN`, `HF_TOKEN` and
the `AWS_*` variables stay, because the project's own commands may need them. If the
project needs one that is taken out, put it in a file the project reads.

Settings of yours that do not name a model or a server still apply, tool servers
included. They may reach other machines.
