# frink-gguf

GGUF mmap loader for Frink.

Reads the [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
binary format (metadata + tensor blobs) via memory-mapped files so quantized
weights stay on disk until kernels touch them.

`ShardedGguf::open` also takes a Hugging Face checkpoint directory
(`config.json`, safetensors, `tokenizer.json`) of a supported
architecture and reads it as the GGUF llama.cpp's
`convert_hf_to_gguf.py` writes from it, matrices served from the
safetensors mmap (except the few the converter transforms: Llama's
permuted Q/K rows and its generated `rope_freqs`).
