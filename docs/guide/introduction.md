# Introduction

Frink runs GGUF language models on your own machine, from the command line
or behind an OpenAI-compatible server. The loader, the kernels, the
attention and the expert routing are written in Rust, with no C or C++
engine underneath.

## Start here

```bash
curl -fsSL https://raw.githubusercontent.com/antonellof/frink/main/scripts/install.sh | bash
frink -hf Qwen/Qwen3-1.7B-GGUF:Q8_0 -p "Explain quantization in two sentences" -n 256
```

The first line installs `frink`. The second downloads a model of 1.8 GB,
runs it and prints the answer.

## What it is for

- **Replacing llama.cpp.** Commands and flags are llama.cpp's, and answers
  are tested against it. See [Coming from llama.cpp](from-llama-cpp.md).
- **Serving a model to other programs.** One server speaks the OpenAI,
  Anthropic and Responses APIs. See [The server](server.md).
- **Running models inside a Rust program**, through the
  [library](library.md).

## How it behaves

**It refuses what it does not support.** An architecture, a flag or a request
field that Frink does not implement is an error that names what is missing.
It does not run something close to it.

**It says where a model runs.** The lines printed at load name the device, and
any part of the model that stays on the CPU.

**Speed depends on the backend.** Metal is the closest to llama.cpp. CUDA and
the CPU are behind it on some work. The
[measurements](../../benchmarks/RESULTS.md) say on which hardware, and
[`frink bench`](benchmark.md) measures yours.

## Where to go next

- [Install](install.md) it, or build it with another backend.
- [Quickstart](quickstart.md): a prompt, a chat, a server and a request.
- [Choosing a model](choosing-a-model.md): what fits in your memory.
- [Agents and editors](../AGENTS_COOKBOOK.md): point a coding agent at it.
- [Commands](../reference/commands.md) and the [HTTP API](../reference/http.md), in full.
