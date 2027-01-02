# Supported models

Look for the model's name here. If you have the file, ask it for its architecture, the
name in the last column:

```bash
frink inspect model.gguf
```

A fine-tuned model has the architecture of the model it was made from. A model that is not
supported stops at load with the reason.

## Text

| Maker | Models | Architecture |
|---|---|---|
| Meta | Llama 2, 3 and 4 | `llama`, `llama4` |
| Alibaba | Qwen, Qwen2.5, Qwen3 | `qwen`, `qwen2`, `qwen3` |
| | Qwen2-MoE, Qwen3-MoE | `qwen2moe`, `qwen3moe` |
| | Qwen3-Next, Qwen3.5, Qwen3.8 | `qwen3next`, `qwen35`, `qwen35moe` |
| | Qwen4 (CPU and Metal) | `qwen4exp` |
| Mistral | Mistral, Mixtral, Mistral Small, Ministral 3 | `llama`, `mistral3` |
| | Mistral Large 3, Mistral 5 | `deepseek2`, `mistral4`, `nemochonk` |
| Google | Gemma 1, 2 and 3 | `gemma`, `gemma2`, `gemma3` |
| | Gemma 4 E2B | `gemma4` |
| Microsoft | Phi-1.5, Phi-2, Phi-3, Phi-3.5-MoE, Phi-4-mini | `phi2`, `phi3`, `phimoe` |
| | BitNet | `bitnet` |
| DeepSeek | V1, V2, V3, R1 | `deepseek`, `deepseek2` |
| | V4 (CPU and Metal) | `deepseek4` |
| | V4.1 (CPU only) | `deepseek41` |
| | DeepSeek-OCR (text only) | `deepseek2-ocr` |
| OpenAI | gpt-oss, GPT-2 | `gpt-oss`, `gpt2` |
| Z.ai | ChatGLM, GLM-4, GLM-4.5, GLM-4.6 | `chatglm`, `glm4`, `glm4moe` |
| | GLM-5.3-Flash (CPU and Metal) | `glm5-next` |
| | CogVLM, CogVLM2 (text only) | `cogvlm` |
| Zyphra | ZAYA1 (CPU and Metal) | `zaya1` |
| Lernex | Metis 1.6 (CPU and Metal) | `metis16` |
| RWKV | RWKV-7 (CPU and Metal) | `rwkv7`, `arwkv7` |
| | RWKV-6 (CPU and Metal) | `rwkv6`, `rwkv6qwen2` |
| IBM | Granite 3, 4.0 and 4.1, Granite Switch | `granite`, `granitemoe`, `granite-moe`, `granitehybrid`, `granite-hybrid`, `granite_swa`, `graniteswitch` |
| NVIDIA | Nemotron 4, Nemotron-H, Nemotron 3 Nano | `nemotron`, `nemotron_h`, `nemotron_h_moe` |
| Cohere | Command R, Command R7B, Command A, Aya 23, North Mini Code | `command-r`, `cohere2`, `cohere2moe` |
| Liquid | LFM2, LFM2.5, LFM3 | `lfm2`, `lfm2moe`, `lfm3` |
| Ai2 | OLMo, OLMo 2, Olmo 3, OLMoE | `olmo`, `olmo2`, `olmoe` |
| Hugging Face | SmolLM2, SmolLM3 | `llama`, `smollm3` |
| MiniMax | Text-01, M1, M2, M3 | `minimax-01`, `minimax-m2`, `minimax-m3` |
| OpenBMB | MiniCPM, MiniCPM3, MiniCPM5, MiniCPM5 MoE | `minicpm`, `minicpm3`, `llama`, `minicpm5_moe` |
| LG | EXAONE 3, EXAONE 4, EXAONE-MoE | `exaone`, `exaone4`, `exaone-moe` |
| Baidu | ERNIE 4.5 | `ernie4_5`, `ernie4_5-moe` |
| | PaddleOCR-VL (text only) | `paddleocr` |
| Tencent | Hunyuan, HY V3, Hy4, Hy4 Flash | `hunyuan-dense`, `hunyuan-moe`, `hy_v3`, `hy_v4`, `hy_v4_flash` |
| ByteDance | Seed-OSS | `seed_oss` |
| Ant Group | Ling, GroveMoE | `bailingmoe`, `bailingmoe2`, `bailingmoe3`, `grovemoe` |
| TII | Falcon, Falcon-H1, FalconMamba | `falcon`, `falcon-h1`, `mamba` |
| xAI | Grok 1, Grok 2 | `grok` |
| AI21 | Jamba | `jamba` |
| Google | T5, Flan-T5 (`frink -m`, not the server) | `t5` |
| Preferred Networks | PLaMo, PLaMo 2, PLaMo 3 | `plamo`, `plamo2`, `plamo3` |
| KRAFTON | Raon-1 mini | `raon1` |

::: details More models

| Models | Architecture |
|---|---|
| AFMoE | `afmoe` |
| Aion | `aion` |
| Apertus | `apertus` |
| Arcee | `arcee` |
| Arctic | `arctic` |
| Baichuan | `baichuan` |
| Beam | `beam` |
| Bienenelfe-1 | `bienenelfe1`, `kolibri1` |
| BLOOM | `bloom` |
| Clover MoE | `clover_moe` |
| CodeShell | `codeshell` |
| DBRX | `dbrx` |
| Deci | `deci` |
| DFM Mimir | `hrm_text` |
| Domyn Edge | `domynedge` |
| dots.llm1 | `dots1` |
| Ergo | `ergo` |
| Flint | `flint` |
| GPT-NeoX, Pythia | `gptneox` |
| Inkling 2 | `inkling2`, `inkling2_loop` |
| InternLM 2 | `internlm2` |
| Jais, Jais 2 | `jais`, `jais2` |
| K2 Horizon | `k2-horizon` |
| Laguna | `laguna` |
| Limite | `limite` |
| Maincoder | `maincoder` |
| Maion-Coder | `maion-coder` |
| Mamba, Mamba 2 | `mamba`, `mamba2` |
| Maple | `maple` |
| Mellum | `mellum` |
| MiMo V2 | `mimo2` |
| MPT | `mpt` |
| Muse Glimmer, Muse Spark | `muse-glimmer`, `muse-spark` |
| Nanbeige | `nanbeige` |
| OpenELM | `openelm` |
| openPangu-Embedded | `pangu-embedded` |
| Orion | `orion` |
| PLM | `plm` |
| Quark | `quark` |
| Refact | `refact` |
| Ricursive | `ricursive` |
| SmallThinker | `smallthinker` |
| Spark 2.5 | `spark2_5` |
| StableLM | `stablelm` |
| StarCoder, StarCoder 2 | `starcoder`, `starcoder2` |
| Step 3.5 | `step35` |
| Talkie | `talkie` |
| Xing 4.0 | `xing4_0` |
| XVERSE | `xverse` |
| Yi, TinyLlama, MiroThinker | `llama` |

:::

## Reading images

These need their projector file and a CPU or Metal build. See
[Images](../guide/images.md).

| Models | Architecture of the text model |
|---|---|
| Qwen2-VL, Qwen2.5-VL, Qwen3-VL | `qwen2vl`, `qwen3vl`, `qwen3vlmoe` |
| Gemma 3 | `gemma3` |
| Mistral Small 3.1 and 3.2, Pixtral | `mistral3`, `llama` |
| LLaVA 1.5 and 1.6, Yi-VL | `llama` |
| SmolVLM, SmolVLM2 | `llama` |
| InternVL 2.5 and 3, over Qwen2.5 | `qwen2` |
| MiniCPM-V 2.6 and 4.5 | `qwen2`, `qwen3` |

## Embeddings and reranking

| Models | Architecture |
|---|---|
| BERT, BGE, MiniLM and their rerankers | `bert` |
| Nomic Embed, version 2 MoE too | `nomic-bert`, `nomic-bert-moe` |
| ModernBERT, mmBERT, Granite Embedding 311m | `modern-bert` |
| Jina Embeddings 2 and 3 | `jina-bert-v2`, `jina-bert-v3` |
| NeoBERT, EuroBERT | `neo-bert`, `eurobert` |
| llama-embed-nemotron | `llama-embed` |
| EmbeddingGemma, EmbeddingGemma 2 | `gemma-embedding`, `gemma-embedding2` |
| T5 encoders | `t5encoder` |

The tokenizer can be WordPiece, Unigram (XLM-RoBERTa), SentencePiece or BPE.

## Masked diffusion

Only [`frink diffusion`](../CLI.md#masked-diffusion-frink-diffusion) runs these, on the CPU.

| Models | Architecture |
|---|---|
| Dream | `dream` |
| LLaDA | `llada` |

## Not supported

| Models | Why |
|---|---|
| GLM-5.2, GLM-5.4, Kimi Linear, Kimi K3 (GGUF), Kimi K3.1, Ling 3.0, Raon-1 mini, Xing 4.0, Hy4, Hy4 Flash, MiniMax M3 (text), Gemma 3n (text), DeepSeek V3.2, dots3-note (text), Mistral Large 4, DeepSeek-OCR, PaddleOCR-VL, CogVLM (text) | They run on test files only; no published file has been tried |
| Command R+, StableLM 2 12B | Use a normalization the others do not |
| Speech and audio models | Audio is not supported |

DeepSeek V4 and V4.1 are held to llama.cpp on small test files. Nobody has yet run a
published one, which is over 150 GB.

## Types of weights

| Types | |
|---|---|
| `F32`, `F16`, `BF16` | Unquantized |
| `Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `Q3_K`, `Q2_K`, `Q4_0` | The usual ones |
| `IQ1` to `IQ4`, MXFP4, ternary | Also run |

Which of them each backend computes itself is under
[Kernel coverage](../KERNELS.md).

What is special about each family, and what each refuses:
[Model notes](../MODELS.md).
