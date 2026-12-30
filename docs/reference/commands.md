# Commands

`frink` is one program with a command for each task. `frink -m model.gguf …`
without a command is `frink run`.

## Everyday

| Command | What it does |
|---|---|
| [`frink run`](run.md) | Answers one prompt. Also `frink cli` |
| [`frink serve`](serve.md) | Starts the HTTP server. Also a program of its own, `frink-server` |
| [`frink start`](start.md) | Opens a coding agent on a local model |
| [`frink chat`](tools.md#chat) | A conversation in the terminal, with a running server |
| [`frink download`](tools.md#download) | Gets a GGUF file from Hugging Face |

## About a file or this machine

| Command | What it does |
|---|---|
| [`frink inspect`](tools.md#inspect) | Prints a file's name, architecture and tensors |
| [`frink inspect-plan`](tools.md#inspect-plan) | Says how much memory a model needs and the largest context that fits |
| `frink archs` | Lists every architecture and whether it runs |
| `frink caps` | Prints what this machine has: cores, memory, SIMD, GPU |
| `frink --list-devices` | Lists the devices this build can use |

## Making files

| Command | What it does |
|---|---|
| [`frink quantize`](tools.md#quantize) | Writes a smaller copy of a model |
| [`frink imatrix`](tools.md#imatrix) | Measures which weights matter, for `quantize` |
| [`frink gguf-split`](tools.md#gguf-split) | Splits a file into parts, or joins them |
| [`frink splice-pooler`](tools.md#splice-pooler) | Restores the part of a reranker that conversion drops |

## Measuring

| Command | What it does |
|---|---|
| [`frink bench`](tools.md#bench) | Speed of one model, as `llama-bench` |
| [`frink batched-bench`](tools.md#batched-bench) | Speed with several sequences at once |
| [`frink serve-bench`](tools.md#serve-bench) | Speed of a running server |
| [`frink perplexity`](tools.md#perplexity) | How well a model predicts a text |

## Checking

| Command | What it does |
|---|---|
| [`frink verify`](tools.md#verify) | Compares the GPU's answers with the CPU's |
| [`frink parity`](tools.md#parity) | Compares Frink's answers with llama.cpp's |

`frink help` lists a few more, for working on Frink itself. `frink <command>
--help` prints every option of one.

## Rules for all of them

- Options have llama.cpp's names, in its long and short forms. `-ngl`, `-hf` and
  the like work as written.
- An option that Frink does not have is an error.
- One Frink process holds a model at a time. `--allow-multiple-instances` lifts
  that for one command.
- The answer goes to standard output and everything else to standard error.
