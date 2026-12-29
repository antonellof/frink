# In the terminal

`frink -m model.gguf -p "…"` is short for `frink run -m model.gguf -p "…"`. It
prints the answer to standard output, and everything else to standard error, so
it can be piped.

## Prompts

```bash
frink -m model.gguf -p "What is 2+2?" --system "Answer briefly."
frink -m model.gguf -f prompt.txt -n 256
frink -m model.gguf -p "The capital of France is" --no-cnv
```

A model with a chat template gets the prompt as a user's message. `--no-cnv`
sends the text as it is, for a base model or to continue a sentence.

## Sampling

```bash
frink -m model.gguf -p "Once upon a time" -n 256 \
  --temp 0.8 --top-k 40 --top-p 0.95 -s 42
```

`--temp 0` always takes the likeliest token. `-s` is the seed: the same seed
gives the same text, though not the text llama.cpp draws from it.

## Thinking

For a model that thinks before it answers:

```bash
frink -m model.gguf -p "Plan a trip" -rea off
frink -m model.gguf -p "Plan a trip" --reasoning-effort low
```

What `--reasoning-effort` accepts depends on the model's template.

## A fixed form

```bash
frink -m model.gguf -p "Describe Rome as JSON" -j '{
  "type": "object",
  "properties": {"country": {"type": "string"}, "population": {"type": "integer"}},
  "required": ["country", "population"]
}'
```

`-j` takes a JSON schema and `-jf` a file with one. `--grammar` and
`--grammar-file` take a grammar in llama.cpp's GBNF. One of the four at a time.

## Context and memory

| Flag | Effect |
|---|---|
| `-c 8192` | Tokens of context |
| `-c auto` | The most that fits |
| `-ctk q8_0 -ctv q8_0` | Keep the conversation in half the memory of `f16`, on the CPU |
| `-t 8` | CPU threads. The performance cores when unset |

## LoRA adapters

```bash
frink -m model.gguf --lora style.gguf --lora-scaled tone.gguf:0.5 -p "Hi"
```

The adapter is a GGUF file from llama.cpp's `convert_lora_to_gguf.py`. The server
takes the same flags, and a request can set
[its own scales](../reference/managing.md#lora-adapters).

## A conversation

`frink chat` talks to a [running server](server.md), and remembers the
conversation:

```bash
frink chat --url http://127.0.0.1:8383
```

All flags are under [Commands](../reference/run.md).
