# Choosing a model

Frink reads GGUF files, the format llama.cpp uses. Most models on Hugging Face
have a repository with `GGUF` in its name.

## Is it supported?

[Models](../reference/models.md) lists the families that run, with notes for each, and
those that do not. On the command line:

```bash
frink archs                 # every architecture, and its state
frink inspect model.gguf    # what one file holds
```

You can also just try it: a model that Frink cannot run stops with an error that
says what is missing.

## Will it fit?

The file's size is close to the memory its weights need. The conversation needs
more, and grows with the context. To let Frink work it out:

```bash
frink inspect-plan model.gguf --backend metal   # the largest context that fits
frink -m model.gguf -p "Hi" -c auto             # and to run with it
```

The server does the same when `-c` is not given.

## Which quantization?

| Label | Size against F16 | When |
|---|---|---|
| `Q4_K_M` | about 30% | The usual choice |
| `Q5_K_M`, `Q6_K` | about 35 to 40% | A little closer to the original, when it fits |
| `Q8_0` | about 53% | Small models, where 4 bits cost more |
| `F16`, `BF16` | 100% | To [quantize](quantize.md) from, or to compare with |

The IQ types, `Q2_K`, `Q3_K` and MXFP4 also run. [Kernel coverage](../KERNELS.md)
shows which types each backend computes itself and which go back to the CPU.

## Models larger than memory

A mixture-of-experts model can keep its experts on disk and read them as they
are needed. By default Frink decides when it loads the model;
`FRINK_SSD_STREAMING` and `FRINK_EXPERT_CACHE_BYTES`
[control it](../CONFIG.md#expert-streaming). A dense model has to fit.

It is slower than a model that fits. Before it runs, Frink prints how much of the
model is in memory, how much is read from disk, and how many experts it can keep.
It remembers which experts were used most, as counts and never text, and
[reads those first](../CONFIG.md#between-runs) the next time.

## Downloading

```bash
frink download Qwen/Qwen3-1.7B-GGUF:Q8_0 --local-dir models
```

A model that is published in several files, or in a folder, is one download.
A download that was interrupted continues where it stopped. For a private or
gated repository, set `HF_TOKEN`. `--offline` with `-hf` uses only what is
already on the disk.

## Hugging Face directories

`-m` also takes a checkpoint as Hugging Face publishes it, a folder with
`config.json`, safetensors and a tokenizer, for the
[architectures listed](../MODELS.md#hugging-face-directories). There is no
conversion step.
