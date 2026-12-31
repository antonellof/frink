# frink run

Answers one prompt and exits.

```bash
frink run -m model.gguf -p "Why is the sky blue?" -n 256
```

The word `run` can be left out. The guide is [In the terminal](../guide/terminal.md).

## The model

| Option | What it does | Default |
|---|---|---|
| `-m`, `--model` FILE | The model: a GGUF file, or a [Hugging Face directory](../guide/choosing-a-model.md#hugging-face-directories) | |
| `-hf`, `--hf-repo` REPO[:QUANT] | Downloads it from Hugging Face the first time, with all its parts | `Q4_K_M` if there is one |
| `-hff`, `--hf-file` FILE | The exact file in that repository, with its folder | |
| `-hft`, `--hf-token` TOKEN | For a private or gated repository | `HF_TOKEN` |
| `--offline` | Uses only what is already downloaded | |
| `--lora` FILE | Applies a LoRA adapter. Repeatable | |
| `--lora-scaled` FILE:SCALE | The same, with a strength | |

## The prompt

| Option | What it does | Default |
|---|---|---|
| `-p`, `--prompt` TEXT | The prompt | empty |
| `-f`, `--file` FILE | Reads the prompt from a file | |
| `-sys`, `--system` TEXT | The system prompt | |
| `-sysf`, `--system-prompt-file` FILE | Reads the system prompt from a file | |
| `--no-cnv` | Sends the text as it is, without the chat template | |
| `-e`, `--escape` / `--no-escape` | Whether `\n` and `\t` in `-p` become a line break and a tab | on |
| `--image` FILE | Adds a PNG or JPEG. Repeatable; needs `--mmproj` | |
| `-mm`, `--mmproj` FILE | The projector that reads images | |
| `--mmproj-offload` / `--no-mmproj-offload` | Whether images are read on the GPU | on |

## The answer

| Option | What it does | Default |
|---|---|---|
| `-n`, `--n-predict` N | The most tokens to generate. `-1` is no limit | 128 |
| `--ignore-eos` | Never lets the model stop before `-n` | |
| `-sp`, `--special` | Prints control tokens, and the one that ends the answer | |
| `-j`, `--json-schema` SCHEMA | Holds the answer to a JSON schema | |
| `-jf`, `--json-schema-file` FILE | Reads the schema from a file | |
| `--grammar` TEXT | Holds the answer to a GBNF grammar | |
| `--grammar-file` FILE | Reads the grammar from a file | |
| `--show-timings` / `--no-show-timings` | Whether the speed is printed at the end | on |
| `-co`, `--color` on\|off\|auto | Colours on standard error | `auto` |
| `--verbose-prompt` | Prints the final prompt first | |

## Thinking and the template

| Option | What it does | Default |
|---|---|---|
| `-rea`, `--reasoning` on\|off\|auto | Whether the model thinks first | `auto` |
| `--reasoning-effort` LEVEL | How much, in the words the model's template knows | the template's |
| `--reasoning-preserve` / `--no-reasoning-preserve` | Whether earlier thoughts stay in the prompt | on |
| `--chat-template` TEXT | Another chat template: Jinja source, or `chatml` | the file's |
| `--chat-template-file` FILE | Reads the template from a file | |
| `--chat-template-kwargs` JSON | Variables for the template. Repeatable | |

## Where it runs

| Option | What it does | Default |
|---|---|---|
| `-ngl`, `--n-gpu-layers` all\|0\|auto | On the GPU or on the CPU. Part of the layers is refused | `auto` |
| `-dev`, `--device` NAME | `auto`, `none`, `cpu`, `metal`, `cuda`, `rocm` or `vulkan` | `auto` |
| `--list-devices` | Prints the devices and exits | |
| `-t`, `--threads` N | CPU threads | the performance cores |
| `-lm`, `--load-mode` MODE | `mmap` maps the file, `none` reads it into memory, `mlock` and `mmap+mlock` lock it there | `auto`, which is `mmap` |
| `-fa`, `--flash-attn` on\|off\|auto | Flash attention. `off` works on the CPU with `-ctk f32 -ctv f32` | `auto` |
| `--warmup` / `--no-warmup` | Whether an empty pass runs before the timed one | on |

## Context and memory

| Option | What it does | Default |
|---|---|---|
| `-c`, `--ctx-size` N\|auto | Tokens of context. `0` is what the model was trained with, `auto` the most that fits | 0 |
| `-ctk`, `--cache-type-k` TYPE | How keys are kept: `f16`, `f32`, `q8_0`; also `q4_0` on Metal | `f16` |
| `-ctv`, `--cache-type-v` TYPE | How values are kept. On Metal the same as `-ctk` | `f16` |
| `--strict-budget` | Refuses to load when the context will not fit, instead of warning | |

## Sampling

| Option | What it does | Default |
|---|---|---|
| `--temp` N | Temperature. `0` always takes the likeliest token | 0.8 |
| `-s`, `--seed` N | Same seed, same text. `-1` is a new one each time | -1 |
| `--top-k` N | Keeps the N likeliest tokens. `0` is off | 40 |
| `--top-p` N | Keeps the likeliest that add up to N. `1` is off | 0.95 |
| `--min-p` N | Drops tokens below N times the likeliest. `0` is off | 0.05 |
| `--repeat-penalty` N | Makes recent tokens less likely. `1` is off | 1 |
| `--repeat-last-n` N | How many recent tokens that looks at | 64 |
| `--presence-penalty` N | Lowers tokens that have appeared at all | 0 |
| `--frequency-penalty` N | Lowers tokens by how often they appeared | 0 |
| `-l`, `--logit-bias` ID±N | Raises or lowers one token. `15043-inf` bans it | |

::: details Less common samplers

| Option | What it does | Default |
|---|---|---|
| `--typical` N | Locally typical sampling. `1` is off | 1 |
| `--top-nsigma` N | Keeps tokens within N deviations of the best. `-1` is off | -1 |
| `--xtc-probability` N | How often XTC removes the top candidates | 0 |
| `--xtc-threshold` N | How likely a token must be for XTC to remove it | 0.1 |
| `--dynatemp-range` N | Lets the temperature move by N either way | 0 |
| `--dynatemp-exp` N | How entropy maps to that range | 1 |
| `--dry-multiplier` N | Strength of DRY, which avoids repeated sequences | 0 |
| `--dry-base` N | Its base | 1.75 |
| `--dry-allowed-length` N | Repeats up to this length are free | 2 |
| `--dry-penalty-last-n` N | How far back it looks. `-1` is the whole context | -1 |
| `--dry-sequence-breaker` TEXT | A text it does not look past. Repeatable | `\n` `:` `"` `*` |
| `--samplers` LIST | The order of the samplers, separated by `;` | llama.cpp's |
| `--sampler-seq` LETTERS | The same, one letter each | `edskypmxt` |

Mirostat is not implemented: `--mirostat` accepts only `0`, and `--mirostat-lr`
and `--mirostat-ent` have no effect.

:::

## Speculative decoding

See the [guide](../guide/speculative-decoding.md).

| Option | What it does | Default |
|---|---|---|
| `-md`, `--model-draft` FILE | A small model that proposes tokens | |
| `--mtp` | Proposes tokens with the prediction head in the model's own file. The same as `--spec-type draft-mtp` | off |
| `--spec-draft-n-max` N | The most tokens proposed in a step. Also `--draft-max` | 3 |
| `--spec-draft-n-min` N | Shorter proposals are dropped | 0 |
| `--spec-draft-p-min` N | Stops proposing below this probability | 0 |

::: details Drafting from the text itself

| Option | What it does | Default |
|---|---|---|
| `--spec-type` TYPE | `ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-mod`, `ngram-cache`, `draft-mtp`, `draft-simple`, `draft-dflash`, `draft-dflash2`, `draft-dspark`, `draft-eagle3` or `none`. Several with commas | |
| `--spec-default` | `ngram-mod` with its own sizes | |
| `--spec-ngram-simple-size-n` N | Tokens `ngram-simple` looks up | 12 |
| `--spec-ngram-simple-size-m` N | Tokens it proposes | 48 |
| `--spec-ngram-map-k-size-n` N | Tokens `ngram-map-k` looks up | 12 |
| `--spec-ngram-map-k-size-m` N | Tokens it proposes | 48 |
| `--spec-ngram-map-k4v-size-n` N | Tokens `ngram-map-k4v` looks up | 12 |
| `--spec-ngram-map-k4v-size-m` N | Tokens it proposes | 48 |
| `--spec-ngram-map-k4v-min-hits` N | How often a key must have been seen | 1 |
| `--spec-ngram-mod-n-match` N | Tokens `ngram-mod` looks up | 24 |
| `--spec-ngram-mod-n-min` N | The fewest it proposes | 48 |
| `--spec-ngram-mod-n-max` N | The most it proposes | 64 |

`--spec-ngram-simple-min-hits` and `--spec-ngram-map-k-min-hits` are accepted and
have no effect, as in llama.cpp.

:::

## Stretching the context

For a model that is to read more than it was trained for. Unset, the file's own
values are used.

::: details RoPE and YaRN

| Option | What it does |
|---|---|
| `--rope-scaling` none\|linear\|yarn | The method |
| `--rope-scale` N | Stretches the context by N |
| `--rope-freq-scale` N | The same, as a factor of 1/N |
| `--rope-freq-base` N | The base frequency |
| `--yarn-orig-ctx` N | The context the model was trained with |
| `--yarn-ext-factor` N | The extrapolation mix |
| `--yarn-attn-factor` N | The attention magnitude |
| `--yarn-beta-slow` N | The high correction dimension |
| `--yarn-beta-fast` N | The low correction dimension |

:::

## Accepted for llama.cpp's command lines

| Option | Here |
|---|---|
| `--jinja` | Always on. `--no-jinja` is refused |
| `-st`, `--single-turn` | `frink run` is one turn already |
| `--allow-multiple-instances` | Frink's own: starts beside another Frink that holds a model |

How the defaults differ from llama.cpp's is in
[Coming from llama.cpp](../guide/from-llama-cpp.md#what-to-look-out-for). More on each
option: [Commands in depth](../CLI.md#completion-flags).
