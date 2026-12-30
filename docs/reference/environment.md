# Environment variables

Mostly for the server in a container or a service. An option on the command line wins over
its variable. llama.cpp's `LLAMA_ARG_*` variables work too, for the
[options](serve.md) that Frink has.

## Models

| Variable | What it does | Option |
|---|---|---|
| `FRINK_MODEL_PATH` | The model to serve | `-m` |
| `FRINK_MODEL_NAME` | The name clients see | `--alias` |
| `FRINK_MMPROJ_PATH` | The projector that reads images | `--mmproj` |
| `FRINK_EMBEDDING_MODEL_PATH` | An embedding model beside the chat model | |
| `FRINK_MODEL_DIR` | Another folder of models to [load from](managing.md#change-the-model) | |
| `FRINK_MODEL_DRAFT` | The draft model | `-md` |
| `FRINK_LORA` | Adapters, as `path:scale` with commas | `--lora` |
| `HF_TOKEN` | For private and gated repositories | `--hf-token` |
| `HF_ENDPOINT` | A mirror of Hugging Face | |

## Address and access

| Variable | What it does | Option |
|---|---|---|
| `FRINK_ADDR` | Address and port, such as `0.0.0.0:8383` | `--host`, `--port` |
| `FRINK_API_KEY` | The key, or several with commas | `--api-key` |
| `FRINK_ALLOW_UNAUTHENTICATED_REMOTE` | `1` lets it listen beyond this machine without a key | |
| `FRINK_TLS_CERT`, `FRINK_TLS_KEY` | Certificate and key for HTTPS | `--ssl-cert-file`, `--ssl-key-file` |
| `FRINK_CORS_ORIGINS` | Web pages that may call the server, [agent sessions](agent-sessions.md) included | `--cors-origins` |
| `FRINK_RATE_LIMIT_PER_MINUTE` | Requests in a minute, for the whole server | |

## Where it runs

| Variable | What it does | Option |
|---|---|---|
| `FRINK_METAL`, `FRINK_CUDA`, `FRINK_VULKAN` | `1` uses that backend, `0` does not | `-dev`, `-ngl` |
| `FRINK_CPU_THREADS` | CPU threads | `-t` |
| `FRINK_CTK`, `FRINK_CTV` | How keys and values are kept | `-ctk`, `-ctv` |

## Several clients

| Variable | What it does | Default |
|---|---|---|
| `FRINK_CONTINUOUS_BATCHING` | `1` answers requests together, as `-cb` | off |
| `FRINK_CB_MAX_SEQS` | How many at a time, as `-np` | no limit |
| `FRINK_CB_MAX_QUEUE` | How many may wait before a 503 | 512 |
| `FRINK_CB_MAX_CONTEXT` | The longest prompt and answer together, as `-c` | what fits |
| `FRINK_PREFIX_CACHE_ENTRIES` | Conversations kept in memory, without batching | off |
| `FRINK_PAGED_KV_BLOCKS` | Blocks of memory that share the common start of prompts | off |
| `FRINK_PAGED_KV_BLOCK_SIZE` | Tokens in such a block. Required with the one above | |

[Many clients](../guide/many-clients.md) says which to choose.

## Memory

| Variable | What it does | Default |
|---|---|---|
| `FRINK_DEVICE_BUDGET_BYTES` | Memory to plan with, for a container or a shared GPU | what is free |
| `FRINK_SSD_STREAMING` | `1` reads the experts of a large model from disk as needed, `0` never | decided at load |
| `FRINK_EXPERT_CACHE_BYTES` | Memory for those experts | decided at load |
| `FRINK_EXPERT_PROFILE` | `0` does not remember which experts were used for the next start, `reset` forgets them first | `1` |

## Files

| Variable | What it does | Default |
|---|---|---|
| `FRINK_CACHE` | Where `-hf` keeps downloads, `expert-profiles/`, `frink start` its servers' logs, and `agents/` the [agent sessions](agent-sessions.md) | `~/.cache/frink` |
| `FRINK_CONVERSATIONS_DIR` | Where conversations are kept | `./frink-conversations` |
| `FRINK_SLOT_SAVE_PATH` | Where [saved prompts](managing.md#saved-prompts) go | off |

## The terminal

| Variable | What it does |
|---|---|
| `NO_COLOR` | Any value turns colours off |
| `FRINK_QUIET` | Any value drops the line printed after loading |
| `FRINK_ALLOW_MULTIPLE_INSTANCES` | `1` starts beside another Frink that holds a model |

## The installer

`FRINK_VERSION` and `FRINK_INSTALL_DIR` belong to the
[install script](../guide/install.md#script).

The rest are for tuning kernels, for measuring and for Frink's own tests:
[Environment in depth](../CONFIG.md).
