# Quantize and convert

## Quantize

```bash
frink quantize model-f16.gguf model-q4_k_m.gguf --type q4_k_m
```

From an F32, F16 or BF16 file, to `Q8_0`, `Q6_K`, `Q5_K_M`, `Q5_K_S`, `Q4_K_M`,
`Q4_K_S` or `Q4_0`, as `llama-quantize` writes them. Other types run in Frink but
have to be made with llama.cpp. An existing file is kept unless you add `--force`.

## With an importance matrix

A matrix measured on typical text tells the quantizer which weights matter:

```bash
frink imatrix -m model-f16.gguf -f calibration.txt -o imatrix.gguf
frink quantize model-f16.gguf model-q4_k_m.gguf --type q4_k_m --imatrix imatrix.gguf
```

## Measure what was lost

```bash
frink perplexity -m model-q4_k_m.gguf -f text.txt
```

Lower is better. Compare files of the same model on the same text.

## Split and merge

```bash
frink gguf-split --split --split-max-size 4G model.gguf model-part
frink gguf-split --merge model-part-00001-of-00003.gguf model.gguf
```

A split model needs no merging to run: give `-m` the first part.

## From Hugging Face files

A folder of safetensors [runs as it is](choosing-a-model.md#hugging-face-directories)
for the architectures listed there. For a GGUF file, use llama.cpp's
`convert_hf_to_gguf.py`.

Details are under [Commands](../CLI.md#quantize-frink-quantize).
