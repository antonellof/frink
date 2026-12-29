# Coming from llama.cpp

Put `frink` where the llama.cpp program was:

| llama.cpp | Frink |
|---|---|
| `llama-cli …`, `llama cli …` | `frink …`, `frink cli …` |
| `llama-server …`, `llama serve …` | `frink serve …`, or `frink-server …` |
| `llama-bench …` | `frink bench …` |
| `llama-batched-bench …` | `frink batched-bench …` |
| `llama-perplexity …` | `frink perplexity …` |
| `llama-quantize in out TYPE` | `frink quantize in out --type TYPE` |
| `llama-imatrix …` | `frink imatrix …` |
| `llama-gguf-split …` | `frink gguf-split …` |

Flags have the same names and meanings, and the server reads llama.cpp's
`LLAMA_ARG_*` variables for the flags it accepts. A flag that Frink does not have
is an error, never ignored.

## What to look out for

| | llama.cpp | Frink |
|---|---|---|
| `-n` unset | until the model stops | 128 tokens; `-n -1` for no limit |
| `--repeat-penalty` unset | 1.0, off | 1.1 on `frink run`; pass `1.0` for llama.cpp's tokens |
| Temperature unset, on the server | 0.8 | the file's own, else 0 |
| `-ngl` | any count of layers | all of them or none |
| `-c 0`, on the server | the trained context | refused; leave `-c` out to get what fits |
| Several requests at a time, on the server | on | off until `-cb` or `-np N` |
| Port of the server | 8080 | 8383 |

[Every difference](../CLI.md#deliberate-differences-from-llamacpp) has its
reason beside it.

## The server's own routes

Besides the OpenAI routes, llama-server's `/completion`, `/infill`,
`/tokenize`, `/detokenize`, `/apply-template`, `/props`, `/slots`,
`/lora-adapters` and `/rerank` answer in llama.cpp's shapes. The
[HTTP API](../reference/http.md) lists them all. `GET /` is a 404: the web page is
[a separate program](studio.md).

## Checking an answer

At temperature 0 both programs should give the same text.
[`frink parity`](benchmark.md#against-llamacpp) compares them on your own file.
If they differ, please
[open an issue](https://github.com/antonellof/frink/issues) with its output.
