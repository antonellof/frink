# frink serve

Starts the HTTP server. `frink-server` is the same program under its own name.

```bash
frink serve -m model.gguf --alias local
```

The guide is [The server](../guide/server.md). The routes are in the
[HTTP API](http.md).

## The model

| Option | What it does | Default |
|---|---|---|
| `-m`, `--model` FILE | The model: a GGUF file or a Hugging Face directory | |
| `-hf`, `--hf-repo` REPO[:QUANT] | Downloads it from Hugging Face the first time, with all its parts | `Q4_K_M` if there is one |
| `-hff`, `--hf-file` FILE | The exact file in that repository, with its folder | |
| `-hft`, `--hf-token` TOKEN | For a private or gated repository | `HF_TOKEN` |
| `--offline` | Uses only what is already downloaded | |
| `-a`, `--alias` NAME | The name clients see | the file's |
| `-mm`, `--mmproj` FILE | The projector, for a model that reads images | |
| `--mmproj-offload` / `--no-mmproj-offload` | Whether images are read on the GPU | on |
| `--media-path` DIR | Lets requests name images in this folder with `file://` | off |
| `--lora` FILE | Applies a LoRA adapter. Repeatable | |
| `--lora-scaled` FILE:SCALE | The same, with a strength | |
| `--lora-init-without-apply` | Loads the adapters with strength 0 | |

## Address and access

| Option | What it does | Default |
|---|---|---|
| `--host` IP | The address to listen on. Others than this machine need a key | `127.0.0.1` |
| `--port` N | The port. `0` takes a free one | 8383 |
| `--api-key` KEY | Clients must send this key. Several with commas | off |
| `--api-key-file` FILE | Reads the keys from a file, one per line | |
| `--api-key-max-priority` N,N | The highest `priority` each key may ask for | no limit |
| `--ssl-cert-file` FILE | The certificate, for HTTPS | |
| `--ssl-key-file` FILE | Its private key | |
| `--cors-origins` URL,URL | Web pages that may call the server, by exact address | none |

## Several clients

See [Many clients](../guide/many-clients.md).

| Option | What it does | Default |
|---|---|---|
| `-np`, `--parallel` N | Answers up to N requests at a time | one at a time |
| `-cb`, `--cont-batching` / `-nocb`, `--no-cont-batching` | Answers requests together, with no limit of N | off |
| `-b`, `--batch-size` N | Prompt tokens read in one step | |
| `-ub`, `--ubatch-size` N | The same. The smaller of the two is used | |
| `--threads-http` N | Threads for HTTP | 2 |

## Where it runs

| Option | What it does | Default |
|---|---|---|
| `-c`, `--ctx-size` N | The longest prompt and answer together | the most that fits |
| `-ngl`, `--n-gpu-layers` all\|0\|auto | On the GPU or on the CPU | `auto` |
| `-dev`, `--device` NAME | `auto`, `none`, `cpu`, `metal`, `cuda`, `rocm` or `vulkan` | `auto` |
| `--list-devices` | Prints the devices and exits | |
| `-t`, `--threads` N | CPU threads | the performance cores |
| `-ctk`, `--cache-type-k` TYPE | How keys are kept: `f16`, `f32`, `q8_0`; also `q4_0` on Metal | `f16` |
| `-ctv`, `--cache-type-v` TYPE | How values are kept. On Metal the same as `-ctk` | `f16` |
| `-lm`, `--load-mode` MODE | `mmap`, `none`, `mlock` or `mmap+mlock` | `auto`, which is `mmap` |
| `-fa`, `--flash-attn` on\|off\|auto | Flash attention. `off` works on the CPU with `-ctk f32 -ctv f32` | `auto` |

## Defaults for requests

Used when a request does not say. A value in the request always wins.

| Option | What it does | Default |
|---|---|---|
| `--temp` N | Temperature | the file's, else 0 |
| `--top-k` N, `--top-p` N, `--min-p` N | The usual samplers | the file's, else off |
| `--repeat-penalty` N, `--repeat-last-n` N | Penalty for recent tokens | the file's, else off |
| `--presence-penalty` N, `--frequency-penalty` N | OpenAI's penalties | off |
| `-s`, `--seed` N | The seed | a new one each time |
| `-l`, `--logit-bias` ID±N | Raises or lowers one token | |
| `--ignore-eos` | Goes on after the model wants to stop | |
| `-sp`, `--special` | Writes control tokens on the plain completion routes, and the token that ends an answer | |
| `--grammar` TEXT, `--grammar-file` FILE | A GBNF grammar | |
| `-j`, `--json-schema` TEXT, `-jf`, `--json-schema-file` FILE | A JSON schema | |

::: details Less common samplers

`--typical`, `--top-nsigma`, `--xtc-probability`, `--xtc-threshold`,
`--dynatemp-range`, `--dynatemp-exp`, `--dry-multiplier`, `--dry-base`,
`--dry-allowed-length`, `--dry-penalty-last-n`, `--dry-sequence-breaker`,
`--samplers` and `--sampler-seq` mean what they do on
[`frink run`](run.md#sampling), and are off when unset.

`--mirostat` accepts only `0`. `--mirostat-lr`, `--mirostat-ent`,
`--adaptive-target` and `--adaptive-decay` have no effect.

:::

## Thinking and the template

| Option | What it does | Default |
|---|---|---|
| `-rea`, `--reasoning` on\|off\|auto | Whether the model thinks first | `auto` |
| `--reasoning-effort` LEVEL | How much, in the words the model's template knows | the template's |
| `--reasoning-budget` N | The most tokens it may think. `0` is none, `-1` no limit | -1 |
| `--reasoning-preserve` / `--no-reasoning-preserve` | Whether earlier thoughts stay in the prompt | on |
| `--prefill-assistant` / `--no-prefill-assistant` | Whether a last message from the assistant is continued | on |
| `--chat-template` TEXT | Another chat template: Jinja source, or `chatml` | the file's |
| `--chat-template-file` FILE | Reads the template from a file | |
| `--chat-template-kwargs` JSON | Variables for the template. Repeatable | |
| `--prompt-hints on\|off` | Tell the model about a `tool_choice` of `none` or a named function | on |

## Speculative decoding

See the [guide](../guide/speculative-decoding.md).

| Option | What it does | Default |
|---|---|---|
| `-md`, `--model-draft` FILE | A small model that proposes tokens | |
| `--mtp` | Proposes tokens with the prediction head in the model's own file. The same as `--spec-type draft-mtp` | off |
| `--draft-max` N | The most tokens proposed in a step | 3 |
| `--draft-p-min` N | Stops proposing below this probability | 0 |

::: details Drafting from the text itself

`--spec-type`, `--spec-default` and the sizes, with the meaning and defaults they
have on [`frink run`](run.md#speculative-decoding):
`--spec-ngram-simple-size-n`, `--spec-ngram-simple-size-m`,
`--spec-ngram-simple-min-hits`, `--spec-ngram-map-k-size-n`,
`--spec-ngram-map-k-size-m`, `--spec-ngram-map-k-min-hits`,
`--spec-ngram-map-k4v-size-n`, `--spec-ngram-map-k4v-size-m`,
`--spec-ngram-map-k4v-min-hits`, `--spec-ngram-mod-n-match`,
`--spec-ngram-mod-n-min` and `--spec-ngram-mod-n-max`.

:::

## Routes and the process

| Option | What it does | Default |
|---|---|---|
| `--slots` / `--no-slots` | Whether `GET /slots` answers | on |
| `--slot-save-path` DIR | Lets [`/slots`](managing.md#saved-prompts) write prompts here and read them back | off |
| `--spm-infill` | Puts the suffix first in `/infill` | |
| `--agent-dir` DIR | Lets a page run coding agents in this folder and below, see [Agent sessions](agent-sessions.md). Several times for several folders | off |
| `--exit-on-stdin-close` | Stops when the program that started it goes away | |
| `--allow-multiple-instances` | Starts beside another Frink that holds a model | |

Accepted for llama.cpp's command lines, with nothing to do: `--jinja` (always on;
`--no-jinja` is refused), `--metrics` (always on) and `--no-warmup`.
`--mcp-config` lists MCP servers in `/v1/models` and does not call them.

## From the environment

Most options can be set by a variable instead, which suits containers:
see [Environment variables](environment.md). An option wins over its variable.

More on each option: [Commands in depth](../CLI.md#server-flags).
