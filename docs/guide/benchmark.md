# Benchmark and verify

## Speed

```bash
frink bench -m model.gguf -p 512 -n 128              # CPU
frink bench -m model.gguf -p 512 -n 128 -ngl 99      # GPU
```

`pp512` is reading a prompt of 512 tokens and `tg128` generating 128, as in
`llama-bench`. Add `--compare` for the llama.cpp command to run beside it.

Close other programs first. Frink does not measure on a machine that is busy,
because the numbers would be too low. `--max-load 0` measures anyway.

## Speed of a server

With a server running:

```bash
frink serve-bench --help
```

It sends several clients at once and reports the time to the first token and the
tokens per second. See [Commands](../CLI.md#serving-benchmark-serve-bench).

## Between backends

```bash
frink verify -m model.gguf
```

It runs the model on the CPU and on the GPU, and compares.

## Against llama.cpp

`frink parity` compares the first token's logits, and then a decode, with
llama.cpp's library on your own file. It needs a small program built from
llama.cpp first; [Commands](../CLI.md#correctness-verify-parity) shows how to
build it and how to read the result.

## Published results

The [results](../../benchmarks/RESULTS.md) name the hardware, the version and the
file of every row.
