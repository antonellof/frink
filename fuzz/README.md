# Fuzz targets

One per parser that reads bytes frink did not write:

| Target | Input |
|---|---|
| `gguf` | a model file: header, tensor table, hyperparameters, tokenizer |
| `safetensors` | a safetensors file |
| `gbnf` | `grammar` in a request |
| `json_schema` | `json_schema` in a request |
| `image` | a PNG or JPEG in a request |

```bash
cargo install cargo-fuzz
fuzz/run.sh image 300                      # needs a nightly toolchain
cargo fuzz run image fuzz/artifacts/image/crash-...   # replay a finding
```

A finding is fixed with a unit test beside the parser. One that affects a
running server goes through [`SECURITY.md`](../SECURITY.md) first.
`.github/workflows/fuzz.yml` runs every target for 20 minutes a week.
The crate is outside the workspace, so `cargo test --workspace` does not
build it.
