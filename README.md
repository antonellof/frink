<div align="center">

<img src="docs/assets/frink-logo.webp" alt="Frink" width="38%" />

**A GGUF inference engine in pure Rust, for CPU, Apple Metal and CUDA.**

[![CI][ci-badge]][ci-workflow]
[![Latest release][release-badge]][latest-release]
[![crates.io][crates-badge]][crates-url]
[![docs.rs][docs-badge]][docs-url]
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

[Documentation](https://antonellof.github.io/frink/) ·
[Commands](docs/reference/commands.md) ·
[HTTP API](docs/reference/http.md) ·
[Models](docs/reference/models.md) ·
[Features](docs/FEATURES.md) ·
[Benchmarks](benchmarks/README.md) ·
[Agents](docs/AGENTS_COOKBOOK.md) ·
[Roadmap](docs/plans/north-star.md) ·
[Changelog](CHANGELOG.md)

</div>

Frink runs GGUF language models from the command line or behind an
OpenAI-compatible server. The loader, kernels, attention and expert
routing are written in Rust, with no C or C++ engine underneath.
Commands and flags are the same as in llama.cpp, the reference it is
tested against.

- **Models.** 120 architectures run with a logit comparison against the
  reference implementation, dense and mixture-of-experts. Any other is
  refused with an error that names what is missing.
- **Quantization.** K-quants, the IQ types, MXFP4, F16 and BF16.
  Weights are memory-mapped and stay quantized.
- **Server.** OpenAI, Anthropic and Responses APIs, tool calls, JSON
  schema and GBNF output, embeddings, reranking and image input.
- **Serving.** Continuous batching and prefix sharing.
  [Measured](benchmarks/RESULTS.md#serving-features-measured): 1.28x
  throughput at eight concurrent requests, and 736 of 757 prompt tokens
  reused on a shared system prompt.
- **Speculative decoding.** A draft model, a DFlash, DSpark or EAGLE-3 draft,
  the model's own MTP head, or n-gram drafts with no second model.
- **Tools.** `download`, `quantize`, `imatrix`, `gguf-split`, `bench`,
  and `parity`, which checks a model against the reference.

## Install

```bash
curl -fsSL https://raw.githubusercontent.com/antonellof/frink/main/scripts/install.sh | bash
```

This installs `frink` and `frink-server` into `~/.local/bin`, for macOS
arm64 (Metal) and Linux x86_64 (CPU). `FRINK_INSTALL_DIR` changes the
folder and `FRINK_VERSION=v0.94.0` pins a version.

With Cargo, choose the backend as a feature: `metal`, `cuda`, or none
for the CPU.

```bash
cargo install frink-cli --features metal
```

CPU and CUDA server images are on `ghcr.io/antonellof/frink`; see
[Containers](docs/CONFIG.md#containers).

## Quick start

Run a model from Hugging Face (1.8 GB):

```bash
frink -hf Qwen/Qwen3-1.7B-GGUF:Q8_0 -p "Explain quantization in two sentences" -n 256
```

Or serve it on `127.0.0.1:8383`:

```bash
frink serve -hf Qwen/Qwen3-1.7B-GGUF:Q8_0 --alias local

curl http://127.0.0.1:8383/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model": "local", "messages": [{"role": "user", "content": "Hi"}]}'
```

Or open a coding agent on it, in your project's folder. `pi`, `opencode`
and `codex` work [the same way](docs/AGENTS_COOKBOOK.md):

```bash
frink start claude
```

Use `-m model.gguf` for a local file and `-ngl 0` to stay on the CPU.
Every option is under [frink run](docs/reference/run.md) and
[frink serve](docs/reference/serve.md).

[Frink Studio](ui/README.md) is a web interface for the server:

<img src="docs/assets/studio-chat.webp" alt="Frink Studio chat" width="100%" />

DeepSeek-V4-Flash, 144 GB, on a Mac with 128 GB of memory: Studio shows which experts
work on an answer, and which are in memory or on disk.

<img src="docs/assets/studio-experts.webp" alt="The experts of DeepSeek-V4-Flash at work, beside a chat" width="100%" />

## Performance

Speed relative to llama.cpp on the same file and machine. Every
published row was measured on an older build than the current one.

| Backend | Hardware, version | Result |
|---|---|---|
| Metal | Apple M2 Pro, 0.20.0 | Prefill within 11%; decode level or ahead |
| CUDA, dense 3B to 12B | NVIDIA L40S, 0.59.0 | Decode 1.2x to 1.4x slower; prefill 3x to 4x slower |
| CUDA, Qwen3-30B-A3B | NVIDIA L40S, 0.59.0 | Decode 2x slower; prefill 5.5x slower |
| CPU | See the results | Behind, more on prefill than on decode |

The rows and their receipts are in
[benchmarks/RESULTS.md](benchmarks/RESULTS.md). To measure your own
machine, run `frink bench -m model.gguf --compare`.

## Library

[`frink-inference`](https://crates.io/crates/frink-inference) exposes the
engine to Rust programs. The `frink` crate on crates.io is unrelated.

```toml
[dependencies]
frink-inference = "0.94"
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

`stream` and `chat_stream` hand the text over as it comes. Models that
run on a dedicated engine (Gemma 4, GLM-5.2, DeepSeek-V4) are refused by
name here; the command and the server run them.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md), and [SECURITY.md](SECURITY.md)
to report a vulnerability.

Frink is developed with heavy assistance from AI tools (Cursor, Grok
4.5, GPT 5.6 and Claude Fable 5). Humans lead the ideas, the testing and
the debugging.

## Acknowledgements

Frink exists because of
[llama.cpp](https://github.com/ggerganov/llama.cpp) and GGML, whose
kernels, quantization formats and open development were its main
reference. Some pieces, notably the IQ codebook tables, are retained or
adapted under the MIT license; the notices are in
[docs/THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md).

## License

[Apache-2.0](LICENSE)

[ci-badge]: https://github.com/antonellof/frink/actions/workflows/ci.yml/badge.svg
[ci-workflow]: https://github.com/antonellof/frink/actions/workflows/ci.yml
[release-badge]: https://img.shields.io/github/v/release/antonellof/frink?display_name=tag
[latest-release]: https://github.com/antonellof/frink/releases/latest
[crates-badge]: https://img.shields.io/crates/v/frink-inference.svg
[crates-url]: https://crates.io/crates/frink-inference
[docs-badge]: https://docs.rs/frink-inference/badge.svg
[docs-url]: https://docs.rs/frink-inference
