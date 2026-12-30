# Tools

The commands besides [`run`](run.md) and [`serve`](serve.md), with the options most
used. `frink <command> --help` prints the rest.

## chat

A conversation with a running server.

```bash
frink chat --url http://127.0.0.1:8383 --system "Be brief."
```

| Option | What it does | Default |
|---|---|---|
| `--url` URL | The server | `http://127.0.0.1:8383` |
| `--system` TEXT | The system prompt | |
| `--max-tokens` N | The longest answer | 256 |
| `--temperature` N, `--top-p` N | Sampling | 0.7, 0.95 |
| `--no-stream` | Prints the answer when it is complete | |

`/clear` starts again and `/quit` leaves.

## download

```bash
frink download Qwen/Qwen3-1.7B-GGUF:Q8_0 --local-dir models
```

| Option | What it does | Default |
|---|---|---|
| REPO | The repository on Hugging Face, with `:QUANT` to choose a file | |
| FILE | A file with its folder, or a pattern with `*`, that names one model. Any part of a split model brings all of it | the only model there |
| `--local-dir` DIR | Where to put it | `models` |

## inspect

```bash
frink inspect model.gguf
```

Prints the name, the architecture, the context the model was trained with and the first
20 tensors, or with `--all` every one. Nothing is loaded.

## inspect-plan

```bash
frink inspect-plan model.gguf --backend metal --context 32768
```

| Option | What it does | Default |
|---|---|---|
| `--backend` NAME | Whose memory to plan for | `cpu` |
| `--context` N | Tokens of context | the model's own |
| `--concurrency` N | Requests at a time | 1 |
| `--strict` | Fails when it does not fit | |

## quantize

```bash
frink quantize model-f16.gguf model-q4_k_m.gguf --type q4_k_m
```

| Option | What it does |
|---|---|
| `--type` TYPE | `Q8_0`, `Q6_K`, `Q5_K_M`, `Q5_K_S`, `Q4_K_M`, `Q4_K_S` or `Q4_0` |
| `--imatrix` FILE | Weighs the rounding with a matrix from `frink imatrix` |
| `--pure` | One type for every tensor, instead of llama.cpp's mix |
| `--dry-run` | Prints the plan and the size, and writes nothing |
| `--force` | Replaces an existing file |

The source must be F32, F16 or BF16.

## imatrix

```bash
frink imatrix -m model-f16.gguf -f calibration.txt -o imatrix.gguf
```

| Option | What it does | Default |
|---|---|---|
| `-f`, `--file` FILE | Typical text for the model | |
| `-o`, `--output` FILE | Where to write | `imatrix.gguf` |
| `-c`, `--ctx-size` N | Tokens read at a time | 512 |
| `--chunks` N | How many such pieces. `-1` is all | -1 |

## gguf-split

```bash
frink gguf-split --split --split-max-size 4G model.gguf model-part
frink gguf-split --merge model-part-00001-of-00003.gguf model.gguf
```

| Option | What it does | Default |
|---|---|---|
| `--split` / `--merge` | Which way | `--split` |
| `--split-max-size` N(M\|G) | The largest part | |
| `--split-max-tensors` N | The most tensors in a part | 128 |
| `--dry-run` | Prints the plan, and writes nothing | |

## splice-pooler

```bash
frink splice-pooler -m reranker.gguf --safetensors model.safetensors -o reranker-full.gguf
```

llama.cpp's converter leaves out a layer of some rerankers, so their scores fall in
a narrow range. This adds it back from the original files. The order of the
results stays the same.

## bench

```bash
frink bench -m model.gguf -p 512 -n 128 -ngl 99
```

| Option | What it does | Default |
|---|---|---|
| `-p`, `--n-prompt` N | Tokens of the prompt test, `pp512`. `0` skips it | 512 |
| `-n`, `--n-gen` N | Tokens of the generation test, `tg128`. `0` skips it | 128 |
| `-d`, `--n-depth` N | Tokens already in the context before each test | |
| `-r`, `--repetitions` N | Times each test runs | 3 |
| `-ngl`, `--n-gpu-layers` N | `0` is the CPU, `99` the GPU | |
| `-t`, `--threads` N | CPU threads | the performance cores |
| `-o`, `--output` FORMAT | `md`, `csv`, `json`, `jsonl` or `sql` | `md` |
| `--compare` | Also runs `llama-bench` on the same file | |
| `--max-load` N | Refuses to measure on a machine busier than this. `0` always measures | 2 |

## batched-bench

```bash
frink batched-bench -m model.gguf -npp 128,512 -ntg 128 -npl 1,2,4,8
```

Every combination of prompt length, answer length and number of sequences, as
`llama-batched-bench` does it.

## serve-bench

```bash
frink serve-bench --concurrency 8 --requests 32
```

| Option | What it does | Default |
|---|---|---|
| `--url` URL | The server | `http://127.0.0.1:8383` |
| `--requests` N | Requests in all | 32 |
| `--concurrency` N | At the same time | 8 |
| `--output-len` N | Tokens of each answer | 128 |
| `--prompt-chars` N | Characters of each prompt | 512 |
| `--shared-prefix` N | Characters that all prompts begin with | 0 |
| `--json` | Prints JSON | |

## perplexity

```bash
frink perplexity -m model.gguf -f text.txt
```

`-c` is the size of each piece of text, 512 by default, and `--chunks` how many to
read. Compare results only at the same size.

## verify

```bash
frink verify -m model.gguf --backend metal
```

Runs the model on the CPU and on the GPU and compares `-n` tokens, 24 by default.

## parity

```bash
frink parity -m model.gguf --dumper target/llama_logits
```

Compares Frink with llama.cpp on your file. It needs a small program built from
llama.cpp: [how to build it, and how to read the
result](../CLI.md#correctness-verify-parity).
