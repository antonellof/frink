#!/usr/bin/env python3
"""Generate the tiny synthetic `llama-embed` GGUFs used by
`crates/frink-models/tests/llama_embed_graphs.rs` and
`llama_embed_metal.rs`.

`src/models/llama-embed.cpp` is `llama`'s graph without its output head
(`llama.cpp:236-244`), over no cache (`:113-115`), masked as
`{arch}.attention.causal` says, which is causal without the key. Every
file but the Q8_0 one holds the same weights, so only a key can tell their
answers apart:

  (default)  `attention.causal` false, MEAN pooling and an EOS after the
             text, which moves the mean, the last row and, both ways, the
             first one
  --causal   no `attention.causal` key and LAST pooling
  --cls      `attention.causal` false and CLS pooling: the first row, which
             a causal mask would leave blind to the text after it
  --none     `attention.causal` false and no `pooling_type`: every row
  --q8       the first in Q8_0 and wider, for Metal, with heads of 64, which
             ggml's Metal flash attention takes (narrower ones it does not,
             and libllama then keeps K and V in f32)

The vocabulary is SentencePiece: the letters a to v with and without the
leading space, so "a b c" is three tokens.

Weights are pseudo-random from a fixed seed so the file is byte-stable.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_llama_embed_fixture.py OUT.gguf [variant]

The golden values that go with it are produced by llama.cpp itself
(`tools/llama_logits.c --embed`), not by this script.
"""

import sys

import numpy as np

import gguf

N_LAYER = 3
N_HEAD = 4
N_HEAD_KV = 2
CTX = 128
LETTERS = "abcdefghijklmnopqrstuv"
VARIANTS = ("", "--causal", "--cls", "--none", "--q8")


def main(out_path: str, variant: str) -> None:
    q8 = variant == "--q8"
    n_embd, n_ff = (64, 96) if q8 else (32, 48)
    head_dim = 64 if q8 else n_embd // N_HEAD
    rng = np.random.default_rng(0x3E8D)

    def rnd(*shape: int) -> np.ndarray:
        return (rng.standard_normal(shape) * 0.25).astype(np.float32)

    w = gguf.GGUFWriter(out_path, "llama-embed")
    w.add_name("frink-llama-embed-fixture")
    w.add_block_count(N_LAYER)
    w.add_context_length(CTX)
    w.add_embedding_length(n_embd)
    w.add_feed_forward_length(n_ff)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    if q8:
        w.add_key_length(head_dim)
        w.add_value_length(head_dim)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_rope_freq_base(10000.0)
    w.add_rope_dimension_count(head_dim)
    if variant != "--causal":
        w.add_causal_attention(False)
    pooling = {
        "--causal": gguf.PoolingType.LAST,
        "--cls": gguf.PoolingType.CLS,
        "--none": None,
    }.get(variant, gguf.PoolingType.MEAN)
    if pooling is not None:
        w.add_pooling_type(pooling)
    ftype = gguf.LlamaFileType.MOSTLY_Q8_0 if q8 else gguf.LlamaFileType.ALL_F32
    w.add_file_type(ftype)

    pieces = ["\u2581"] + ["\u2581" + c for c in LETTERS] + list(LETTERS)
    tokens = ["<unk>", "<s>", "</s>"] + pieces
    n_vocab = len(tokens)
    w.add_tokenizer_model("llama")
    w.add_token_list(tokens)
    w.add_token_scores([0.0] * n_vocab)
    types = [gguf.TokenType.CONTROL if i < 3 else gguf.TokenType.NORMAL for i in range(n_vocab)]
    w.add_token_types([int(t) for t in types])
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)
    if variant in ("", "--q8"):
        w.add_add_eos_token(True)

    def matrix(name: str, data: np.ndarray) -> None:
        if q8:
            kind = gguf.GGMLQuantizationType.Q8_0
            w.add_tensor(name, gguf.quants.quantize(data, kind), raw_dtype=kind)
        else:
            w.add_tensor(name, data)

    matrix("token_embd.weight", rnd(n_vocab, n_embd) * 4.0)
    for il in range(N_LAYER):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", rnd(n_embd) + 1.0)
        matrix(p + "attn_q.weight", rnd(N_HEAD * head_dim, n_embd))
        matrix(p + "attn_k.weight", rnd(N_HEAD_KV * head_dim, n_embd))
        matrix(p + "attn_v.weight", rnd(N_HEAD_KV * head_dim, n_embd))
        matrix(p + "attn_output.weight", rnd(n_embd, N_HEAD * head_dim))
        w.add_tensor(p + "ffn_norm.weight", rnd(n_embd) + 1.0)
        matrix(p + "ffn_gate.weight", rnd(n_ff, n_embd))
        matrix(p + "ffn_up.weight", rnd(n_ff, n_embd))
        matrix(p + "ffn_down.weight", rnd(n_embd, n_ff))
    w.add_tensor("output_norm.weight", rnd(n_embd) + 1.0)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    args = sys.argv[1:]
    out = args[0] if args else "llama-embed-fixture.gguf"
    variant = args[1] if len(args) > 1 else ""
    if variant not in VARIANTS:
        sys.exit(f"unknown variant {variant}")
    main(out, variant)
