#!/usr/bin/env python3
"""Generate the tiny synthetic `nomic-bert-moe` GGUFs, and a `bert` one
over the same vocabulary.

llama.cpp's `src/models/nomic-bert-moe.cpp`: `nomic-bert`'s rotation,
`bert`'s GELU, and experts on every second layer, of which a token takes
2 of 5. The vocabulary is XLM-RoBERTa's (Unigram, "<mask>" taking the
space before it), which its converter writes for this model and for many
`bert` files.

    (none)       MEAN
    --cls, --last, --none   the other poolings
    --q8         the matrices as Q8_0, for the kernels of a real file
    --bert       `bert`, with its position table and no experts
    --bert-rank  the same with a head over the CLS row
    --bert-rank-template   and a chat template for the pair, which frink refuses

Weights are pseudo-random from a fixed seed so the file is byte-stable.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \
        python3 scripts/make_nomic_bert_moe_fixture.py OUT.gguf [VARIANT]

The golden values that go with them come from llama.cpp itself
(`tools/llama_logits.c --embed`), not from this script.
"""

import sys

import gguf
import numpy as np

N_HEAD = 4
N_LAYER = 4
N_EXPERT = 5
CTX = 256
EPS = 1e-5
LETTERS = "abcdefghijklmnopqrstuv"
VARIANTS = ("", "--cls", "--last", "--none", "--q8", "--bert", "--bert-rank", "--bert-rank-template")


def vocabulary(w: gguf.GGUFWriter, roberta: bool = True) -> int:
    """XLM-RoBERTa's special tokens and flags, or T5's: an EOS and no flag."""
    space = "\u2581"
    tokens = ["<s>", "<pad>", "</s>", "<unk>", space]
    scores = [0.0, 0.0, 0.0, 0.0, -2.0]
    for i, c in enumerate(LETTERS):
        tokens += [c, space + c]
        scores += [-4.0 - i / 8, -3.0 - i / 8]
    # Better than its letters after a space and worse without one.
    tokens += [space + "ab", "ab", "<mask>"]
    scores += [-3.5, -9.0, 0.0]
    n = len(tokens)
    kinds = [int(gguf.TokenType.NORMAL)] * n
    for i in (0, 1, 2, n - 1):
        kinds[i] = int(gguf.TokenType.CONTROL)
    kinds[3] = int(gguf.TokenType.UNKNOWN)
    w.add_tokenizer_model("t5")
    w.add_tokenizer_pre("default")
    w.add_token_list(tokens)
    w.add_token_scores(scores)
    w.add_token_types(kinds)
    w.add_add_space_prefix(True)
    w.add_remove_extra_whitespaces(True)
    if roberta:
        w.add_bos_token_id(0)
    w.add_pad_token_id(1)
    w.add_eos_token_id(2)
    if roberta:
        w.add_sep_token_id(2)
    w.add_unk_token_id(3)
    if not roberta:
        return n
    w.add_mask_token_id(n - 1)
    w.add_add_bos_token(True)
    w.add_add_eos_token(True)
    return n


def main(out_path: str, variant: str) -> None:
    bert = variant.startswith("--bert")
    q8 = variant == "--q8"
    n_embd, n_ff = (64, 96) if q8 else (32, 48)
    rng = np.random.default_rng(0x3E)

    def rnd(*shape: int) -> np.ndarray:
        return (rng.standard_normal(shape) * 0.25).astype(np.float32)

    arch = "bert" if bert else "nomic-bert-moe"
    w = gguf.GGUFWriter(out_path, arch)
    w.add_name(f"frink-{arch}-fixture")
    w.add_block_count(N_LAYER)
    w.add_context_length(CTX)
    w.add_embedding_length(n_embd)
    w.add_feed_forward_length(n_ff)
    w.add_head_count(N_HEAD)
    w.add_layer_norm_eps(EPS)
    w.add_causal_attention(False)
    w.add_token_type_count(1)
    pooling = {
        "--cls": gguf.PoolingType.CLS,
        "--last": gguf.PoolingType.LAST,
        "--none": None,
        "--bert-rank": gguf.PoolingType.RANK,
        "--bert-rank-template": gguf.PoolingType.RANK,
    }.get(variant, gguf.PoolingType.MEAN)
    if pooling is not None:
        w.add_pooling_type(pooling)
    if not bert:
        w.add_rope_freq_base(1000.0)
        w.add_moe_every_n_layers(2)
        w.add_expert_count(N_EXPERT)
        w.add_expert_used_count(2)
    w.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0 if q8 else gguf.LlamaFileType.ALL_F32)
    n_vocab = vocabulary(w)

    def matrix(name: str, data: np.ndarray) -> None:
        if q8:
            kind = gguf.GGMLQuantizationType.Q8_0
            w.add_tensor(name, gguf.quants.quantize(data, kind), raw_dtype=kind)
        else:
            w.add_tensor(name, data)

    matrix("token_embd.weight", rnd(n_vocab, n_embd))
    w.add_tensor("token_types.weight", rnd(1, n_embd))
    if bert:
        w.add_tensor("position_embd.weight", rnd(CTX, n_embd))
    w.add_tensor("token_embd_norm.weight", rnd(n_embd) + 1.0)
    w.add_tensor("token_embd_norm.bias", rnd(n_embd))
    for il in range(N_LAYER):
        p = f"blk.{il}."
        for x in ("attn_q", "attn_k", "attn_v", "attn_output"):
            matrix(p + x + ".weight", rnd(n_embd, n_embd))
            w.add_tensor(p + x + ".bias", rnd(n_embd))
        w.add_tensor(p + "attn_output_norm.weight", rnd(n_embd) + 1.0)
        w.add_tensor(p + "attn_output_norm.bias", rnd(n_embd))
        if not bert and il % 2 == 1:
            w.add_tensor(p + "ffn_gate_inp.weight", rnd(N_EXPERT, n_embd))
            matrix(p + "ffn_up_exps.weight", rnd(N_EXPERT, n_ff, n_embd))
            matrix(p + "ffn_down_exps.weight", rnd(N_EXPERT, n_embd, n_ff))
        else:
            matrix(p + "ffn_up.weight", rnd(n_ff, n_embd))
            w.add_tensor(p + "ffn_up.bias", rnd(n_ff))
            matrix(p + "ffn_down.weight", rnd(n_embd, n_ff))
            w.add_tensor(p + "ffn_down.bias", rnd(n_embd))
        w.add_tensor(p + "layer_output_norm.weight", rnd(n_embd) + 1.0)
        w.add_tensor(p + "layer_output_norm.bias", rnd(n_embd))
    if variant == "--bert-rank-template":
        w.add_chat_template([{"name": "rerank", "template": "{query} x {document}"}])
    if variant.startswith("--bert-rank"):
        # `a</s></s>b`, as the converter reads it out of the pair template.
        w.add_add_sep_token(True)
        w.add_classifier_output_labels(["relevance"])
        w.add_tensor("cls.weight", rnd(n_embd, n_embd))
        w.add_tensor("cls.bias", rnd(n_embd))
        w.add_tensor("cls.output.weight", rnd(1, n_embd))
        w.add_tensor("cls.output.bias", rnd(1))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    variant = sys.argv[2] if len(sys.argv) > 2 else ""
    if len(sys.argv) < 2 or variant not in VARIANTS:
        sys.exit(__doc__)
    main(sys.argv[1], variant)
