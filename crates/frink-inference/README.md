# frink-inference

The library of [Frink](https://github.com/antonellof/frink), a
pure-Rust GGUF / MoE inference engine: mmap loaders, quantized CPU +
Apple Metal + CUDA kernels, and an OpenAI-compatible server.

`Model` loads a GGUF and generates text. The engine's crates are
re-exported beside it. The `frink` crate on crates.io is unrelated.

```toml
[dependencies]
frink-inference = "0.91"
```

```rust,no_run
use frink_inference::{Error, GenerateOptions, Message, Model};

fn main() -> Result<(), Error> {
    let model = Model::load("model.gguf")?;
    let options = GenerateOptions::default().max_tokens(128);
    let answer = model.chat(&[Message::user("Name three rivers.")], &options)?;
    println!("{}", answer.text);
    Ok(())
}
```

At the same settings it gives the text `frink run` gives. Sampling is
greedy unless you set a temperature.

| Call | What it does |
|---|---|
| `Model::load`, `load_with` | Loads a GGUF, with the context size of your choice |
| `generate`, `stream` | Continues a prompt as it is |
| `chat`, `chat_stream` | Answers a conversation through the model's chat template |

A `Model` can be shared between threads. Each call starts from an empty
context, so send the whole conversation every time. Models that run on a
dedicated engine (Gemma 4, GLM-5.2, DeepSeek-V4) are refused by name; the
command and the server run them.

## The binaries are elsewhere

```bash
cargo install frink-cli      # installs the `frink` binary
cargo install frink-server   # OpenAI-compatible HTTP server
```

Not from this crate, so two crates never install a `frink` binary to
the same path.

## Features

| Feature | Effect |
|---|---|
| `metal` | Apple Metal kernels. Apple Silicon only. |
| `cuda` | CUDA/NVRTC kernels. Builds without a CUDA toolkit; the driver and NVRTC libraries are loaded at run time. |
| `api` | Re-export `frink-api` (route constants + wire DTOs). |

Neither GPU feature is on by default. `cuda` compiles anywhere
(`cudarc` opens the driver with `dlopen`) but runs only with an NVIDIA
GPU and driver. What each backend covers is in
[`docs/FEATURES.md`](https://github.com/antonellof/frink/blob/main/docs/FEATURES.md).

## The rest of the workspace

| Crate | What it is |
|---|---|
| [`frink-gguf`](https://crates.io/crates/frink-gguf) | GGUF mmap reader, sharded checkpoints |
| [`frink-quant`](https://crates.io/crates/frink-quant) | Block layouts, fused dequant+dot |
| [`frink-safetensors`](https://crates.io/crates/frink-safetensors) | SafeTensors mmap reader |
| [`frink-core`](https://crates.io/crates/frink-core) | Tensor ops, RoPE, GQA, KV cache, MoE expert residency |
| [`frink-moe`](https://crates.io/crates/frink-moe) | Expert routing and dispatch |
| [`frink-models`](https://crates.io/crates/frink-models) | Loaders and decoder stacks |
| [`frink-api`](https://crates.io/crates/frink-api) | Route constants + wire DTOs |
| [`frink-metal`](https://crates.io/crates/frink-metal) | Apple Metal kernels |
| [`frink-cuda`](https://crates.io/crates/frink-cuda) | CUDA/NVRTC kernels |
| [`frink-vulkan`](https://crates.io/crates/frink-vulkan) | Early, opt-in Vulkan backend |

The serving policy (prefix cache, scheduler, output parsers) lives in
`frink-server`'s `policy` module. Speed against llama.cpp, same host and
GGUF, is in
[`benchmarks/RESULTS.md`](https://github.com/antonellof/frink/blob/main/benchmarks/RESULTS.md).

Apache-2.0.
