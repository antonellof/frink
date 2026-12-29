# Rust library

`frink-inference` runs a model inside your program.

::: code-group

```bash [CPU]
cargo add frink-inference
```

```bash [Metal]
cargo add frink-inference --features metal
```

```bash [CUDA]
cargo add frink-inference --features cuda
```

:::

```rust
use frink_inference::{Error, GenerateOptions, Message, Model};

fn main() -> Result<(), Error> {
    let model = Model::load("model.gguf")?;
    let options = GenerateOptions::default().max_tokens(128);
    let answer = model.chat(&[Message::user("Name three rivers.")], &options)?;
    println!("{}", answer.text);
    Ok(())
}
```

| Call | What it does |
|---|---|
| `Model::load`, `load_with` | Loads a GGUF file, with a context size of your choice |
| `chat`, `chat_stream` | Answers a conversation, through the model's chat template |
| `generate`, `stream` | Continues a text as it is |

The two that stream hand over the text as it is written.

- Sampling is greedy until you set a temperature.
- A `Model` can be shared between threads.
- Every call starts from nothing, so send the whole conversation each time.
- Models with an engine of their own (Gemma 4, GLM-5.2, DeepSeek-V4) are refused by
  name. The command and the server run them.

The full reference is on [docs.rs](https://docs.rs/frink-inference). The `frink`
crate on crates.io is an unrelated project.
