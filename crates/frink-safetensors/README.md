# frink-safetensors

SafeTensors mmap loader for Frink.

From-scratch reader for Hugging Face safetensors shards (header + raw
tensor bytes). Used for Kimi-style checkpoints that ship as safetensors
rather than GGUF, and by `frink-gguf`, which reads a Hugging Face
checkpoint directory as the GGUF llama.cpp's converter writes from it.
