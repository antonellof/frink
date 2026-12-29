# Parity audit, 2026-12-29: the pin moves to `447c7e64`

What this is: the llama.cpp pin moved from `752103e9` (2026-12-18) to
`447c7e64` (2026-12-28, master that day). The move is the first step of
serving Muse Glimmer 1.5, whose image encoder and chat template arrived
upstream in between. It follows
[`parity-audit-2026-12-18.md`](https://github.com/antonellof/frink/blob/fd3bf238/docs/plans/parity-audit-2026-12-18.md).

Method: every count below came from a command, printed beside it. The
trees were compared as plain directories (`old/` at `752103e9`, `new/` at
`447c7e64`). Line numbers are at `447c7e64`. The goldens are CI's answer
(ADR 0011), not this Mac's.

## 0. The one-line answer

331 commits, 2 new architecture names, 1 new graph file. Both new names
are refused by name. Two served graphs changed what they compute
(`gptneox`, `plamo2`), and so did four things below the graphs: how
pre-tokenizer patterns are matched, the erf GELU's far tail, one ARM
Q4_K product, and what a Unigram vocabulary does with a byte it has no
piece for. Each is matched here.

## 1. What the pin brought

```
$ git rev-list --count 752103e9..447c7e64                           # 331
$ ls old/src/models/*.cpp | wc -l                                   # 196
$ ls new/src/models/*.cpp | wc -l                                   # 197, added quark
$ grep -oE '\{ *LLM_ARCH_[A-Z0-9_]+, *"[^"]+" *\}' {old,new}/src/llama-arch.cpp \
    | sed -E 's/.*"([^"]+)".*/\1/' | sort                           # 191 names -> 193
```

| arch | catalog answer | what decides it |
|---|---|---|
| `glm-loop` (GLM-5.4) | refused by name | `glm-dsa`'s graph with a range of layers run twice (`glm-dsa.cpp:73-90`), the second visit on its own windowed cache, and a learned gate at each end (`:143`) |
| `quark` | refused by name | the first layer's values mixed into every layer's through a gate (`quark.cpp:66-67,132-142`), and a short convolution beside the attention of the sliding layers (`:72-78,208-212`) |

`muse-glimmer-1.5` is a new image encoder and a new chat template on the
unchanged `muse-glimmer` text graph. It lands in its own changes (#407,
#898), not with the pin.

## 2. What changed under a served path

45 of the 196 graph files changed. Most move the memory choice into the
model class (`create_memory`, `get_memory_layers`), fuse an add or a
multiply with its activation type, or gate the attention output per head
instead of per row: the same numbers. To find the rest, the keys, tensors,
activations and norms each file names were compared between the trees. Among
the graphs frink serves, two gained any:

| change | frink |
|---|---|
| `gptneox.cpp:49-54`: the MLP is the exact GELU, and the tanh one only for the 20B or when `hidden_activation` says so | fixed: `models::gptneox::ffn_activation`. `GPTNEOX_GOLDEN` moved by 1.9e-3 and `GPTNEOX_SEQUENTIAL_GOLDEN` by 2.0e-3 |
| `plamo2.cpp:412-425`: a quantized `ssm_out` reads each token divided by its mean magnitude, since the activations can pass what a half can hold | fixed: `plamo2_ssm::project_out`, with a fixture past that range (`tests/plamo2_int_dot.rs`) |
| `plamo2.cpp`: the attention rotates in every spelling of `head_count` | the deviation frink had listed is gone: both rotate now |

Below the graphs:

| change | frink |
|---|---|
| Pre-tokenizer patterns run on the text itself, with `\p{..}`, `\s` and `\d` written out as ranges of llama.cpp's own tables. They ran on a collapsed copy of the text | matched: `tokenizer::regex_split`. The rows of `pretokenize_golden.rs` were dumped again; 10 moved |
| `k2-horizon`'s pre-tokenizer has patterns | served; it was refused |
| The erf GELU below -5.5 uses `erfc`, where `1 + erf` cancels to 0 (`vec.h:1011-1020`) | matched: `frink_core::erf` |
| The two-row ARM Q4_K product of `ggml_vec_dot_q4_K_q8_K` adds in another order | matched: `frink_quant::kquant_vec_dot`, with new vectors in `aarch64_i8mm.txt` |
| A Unigram vocabulary with `BYTE` pieces spells an unknown character in bytes | matched, and a vocabulary missing some of the 256 is refused |
| `exaone-moe` cleans spaces when it decodes, as the other BPE models do | matched |
| A rank head's activation is read from `classifier.activation` | matched: tanh, GELU, ReLU and SiLU. Another name is refused |
| `llama-quantize` keeps `loop_gate_*`, `quark`'s `attn_value_res_*` and PLaMo 2's `ssm_out.weight` at source precision | matched, with goldens from the pin's `llama-quantize` |

`--act-type bf16` runs a graph's activations in BF16. The default is F32
(`common.h:628`), so no default answer moved. frink has no such option.

## 3. Flags

```
$ python3 scripts/llama_cpp_flags.py new --commit 447c7e644afc0734bfb2a57a252d463c03dcf43a \
    > crates/frink-cli/tests/llama_cpp_flags.txt
    # cli 210 -> 213, server 274 -> 279, bench 46 -> 47
```

New: `--act-type` (all three), `--kv-offload-dir` and
`--moe-cache-host-mib` (cli and server), `--kv-unified-preempt` and
`--prompt-hints` (server). frink accepts none of them yet, and
`llama_flags::PINNED_NOT_ACCEPTED` counts them.

`--prompt-hints` is on by default upstream: a request whose `tool_choice`
is `none`, names a function or lists `allowed_tools` gets a sentence
saying so at the end of its last user message. frink does not add it yet,
so such a prompt differs from llama.cpp's (#898).

## 4. The oracle at the new pin

`scripts/oracle.sh --report-only --golden-tol 1e-3` on an arm64 Mac,
against a portable libllama:

- **Goldens.** 413 rows: 384 hold at 1e-3, 3 are NumPy references, and 26
  read as moved by up to 3.6e-3. Those are 21 image goldens and 5 greedy
  decodes (two of Gemma 4, three after an image), recorded on CI's x86. Four of the image encoders and
  both Gemma 4 fixtures were run against the old pin's build on the same
  Mac, and its answers are the new pin's, bit for bit.
- **`frink parity`.** 457 runs. 455 end as `tools/oracle/fixtures.tsv`
  says. `deepseek4_mxfp4_tiny` drifts at 100 tokens, by 1.41e-3 under the
  old pin's build and the new one's alike. It matches on CI.
- **Pre-tokenizer splits.** 95 served pre-tokenizers, 3080 texts, no
  difference. 10 are refused by name.
- **Chat renders.** 89 templates by 27 requests. Of the 2139 prompts
  libllama renders, 169 differ, each under a deviation that
  `tests/llama_renders/known_differences.txt` names. New at this pin:
  llama.cpp states the reasoning levels of gpt-oss, LLM-jp, Olala and
  Muse Glimmer 1.0 instead of probing them, and refuses the others. frink
  does the same (`policy::effort`).

A hole in frink's own checks turned up on the way: the model tests took the
worst difference with `f32::max`, which drops a NaN, so a graph whose every
logit was NaN passed its golden. They count a NaN as the worst difference
now, and every golden still holds.
