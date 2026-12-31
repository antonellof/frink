#!/usr/bin/env python3
"""Generate the tiny synthetic `modern-bert` GGUFs.

llama.cpp's `src/models/modern-bert.cpp`, with values that tell its
parts apart: rotations of base 1000 and 10 on the layers that see the
whole text and on those with a window, a window of 5 (two tokens to
either side, where 3 would be a rounding up), and no norm before layer 0.

    (none)      MEAN, dense layers 0 and 3 by the pattern llama.cpp seeds
    --cls       CLS, the pattern as a period of 2, and a norm on layer 0
    --last      LAST, the pattern as an array, SiLU
    --none      no pooling type and no window
    --mmbert    mmBERT's vocabulary, and the GELU of ggml's table
    --granite   the Granite 311m model's vocabulary, and ReLU
    --rank      a head over the mean, with the exact GELU
    --rank-cls  a head over the CLS row, with tanh
    --q8        the matrices as Q8_0, for the kernels of a real file

Weights are pseudo-random from a fixed seed so the file is byte-stable.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \
        python3 scripts/make_modern_bert_fixture.py OUT.gguf [VARIANT]

The golden values that go with them come from llama.cpp itself
(`tools/llama_logits.c --embed`), not from this script.
"""

import sys

import gguf
import numpy as np

ARCH = "modern-bert"
N_HEAD = 4
N_LAYER = 5
CTX = 256
EPS = 1e-5
LETTERS = "abcdefghijklmnopqrstuv"
VARIANTS = (
    "",
    "--cls",
    "--last",
    "--none",
    "--mmbert",
    "--granite",
    "--rank",
    "--rank-cls",
    "--q8",
)


def vocabulary(w: gguf.GGUFWriter, variant: str) -> int:
    raw = variant in ("--mmbert", "--granite")
    # The byte map's space, or the metaspace.
    space = "\u2581" if raw else "\u0120"
    mask = "<mask>" if variant == "--mmbert" else "[MASK]"
    special = ["<pad>", "<bos>", "<eos>", "<sep>", mask]
    newline = ["\n", "\n\n"] if raw else ["\u010a"]
    tokens = special + newline + [space] + list(LETTERS) + [space + c for c in LETTERS]
    # A merge that would cross a word: "b\u2581" is taken before "\u2581c"
    # unless each word is merged alone.
    tokens += ["ab", space + "ab", "b" + space, space + space]
    if raw:
        # A character with no entry is its bytes.
        tokens += [f"<0x{b:02X}>" for b in range(256)]
    merges = [f"b {space}", f"{space} {space}", "a b", f"{space} ab"]
    merges += [f"{space} {c}" for c in LETTERS]
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre(
        {"--mmbert": "mmbert", "--granite": "granite-embed-multi-311m"}.get(
            variant, "modern-bert"
        )
    )
    w.add_token_list(tokens)
    w.add_token_types(
        [int(gguf.TokenType.CONTROL)] * len(special)
        + [int(gguf.TokenType.NORMAL)] * (len(tokens) - len(special))
    )
    w.add_token_merges(merges)
    w.add_pad_token_id(0)
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_sep_token_id(3)
    w.add_mask_token_id(4)
    # As the converter's `ModernBertModel.set_vocab`.
    w.add_add_bos_token(True)
    w.add_add_eos_token(True)
    w.add_add_sep_token(True)
    return len(tokens)


def main(out_path: str, variant: str) -> None:
    q8 = variant == "--q8"
    n_embd, n_ff = (64, 96) if q8 else (32, 48)
    rng = np.random.default_rng(0x3B)

    def rnd(*shape: int) -> np.ndarray:
        return (rng.standard_normal(shape) * 0.25).astype(np.float32)

    w = gguf.GGUFWriter(out_path, ARCH)
    # llama.cpp gives "[MASK]" its `lstrip` by this name.
    w.add_name("frink-modern-bert-fixture")
    w.add_block_count(N_LAYER)
    w.add_context_length(CTX)
    w.add_embedding_length(n_embd)
    w.add_feed_forward_length(n_ff)
    w.add_head_count(N_HEAD)
    w.add_layer_norm_eps(EPS)
    w.add_rope_freq_base(1000.0)
    w.add_rope_freq_base_swa(10.0)
    w.add_rope_scaling_type(gguf.RopeScalingType.NONE)
    w.add_causal_attention(False)
    if variant != "--none":
        w.add_sliding_window(5)
    if variant == "--cls":
        w.add_sliding_window_pattern(2)
    elif variant == "--last":
        w.add_sliding_window_pattern([True, False, False, True, True])
    pooling = {
        "--cls": gguf.PoolingType.CLS,
        "--last": gguf.PoolingType.LAST,
        "--none": None,
        "--rank": gguf.PoolingType.RANK,
        "--rank-cls": gguf.PoolingType.RANK,
    }.get(variant, gguf.PoolingType.MEAN)
    if pooling is not None:
        w.add_pooling_type(pooling)
    act = {"--last": "silu", "--mmbert": "gelu_new", "--granite": "relu", "--cls": "gelu"}
    if variant in act:
        w.add_hidden_act(act[variant])
    w.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0 if q8 else gguf.LlamaFileType.ALL_F32)
    n_vocab = vocabulary(w, variant)

    def matrix(name: str, data: np.ndarray) -> None:
        if q8:
            kind = gguf.GGMLQuantizationType.Q8_0
            w.add_tensor(name, gguf.quants.quantize(data, kind), raw_dtype=kind)
        else:
            w.add_tensor(name, data)

    matrix("token_embd.weight", rnd(n_vocab, n_embd))
    w.add_tensor("token_embd_norm.weight", rnd(n_embd) + 1.0)
    w.add_tensor("output_norm.weight", rnd(n_embd) + 1.0)
    for il in range(N_LAYER):
        p = f"blk.{il}."
        if il > 0 or variant == "--cls":
            w.add_tensor(p + "attn_norm.weight", rnd(n_embd) + 1.0)
        matrix(p + "attn_qkv.weight", rnd(3 * n_embd, n_embd))
        matrix(p + "attn_output.weight", rnd(n_embd, n_embd))
        w.add_tensor(p + "ffn_norm.weight", rnd(n_embd) + 1.0)
        matrix(p + "ffn_up.weight", rnd(2 * n_ff, n_embd))
        matrix(p + "ffn_down.weight", rnd(n_embd, n_ff))
    if variant.startswith("--rank"):
        if variant == "--rank-cls":
            w.add_uint32(f"{ARCH}.classifier.pooling_type", int(gguf.PoolingType.CLS))
            w.add_string(f"{ARCH}.classifier.activation", "tanh")
        w.add_classifier_output_labels(["relevance"])
        w.add_tensor("cls.weight", rnd(n_embd, n_embd))
        w.add_tensor("cls.norm.weight", rnd(n_embd) + 1.0)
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
