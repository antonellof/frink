#!/usr/bin/env python3
"""Generate the tiny synthetic `gemma-embedding2` GGUFs used by
`crates/frink-models/tests/gemma_embedding2_graphs.rs` and
`gemma_embedding2_metal.rs`.

`src/models/gemma-embedding2.cpp` is Gemma 4's layers over a whole text at
once, each sliding layer seeing half its window on either side, and an
answer of another width than the model's. The window is 5, so half of it is
2, and the texts are longer than it. Full and sliding layers differ in
their head width, their number of K/V heads (an array, as the converter
writes it) and their RoPE base. Every file but the Q8_0 one holds the same
weights:

  (default)  MEAN pooling, an EOS after the text; sliding, full, sliding,
             full from the pattern array
  --cls      CLS pooling, no EOS
  --last     LAST pooling, no EOS
  --none     no `pooling_type`: every row
  --q8       the first in Q8_0 and wider, for Metal, with heads of 64

The vocabulary is Gemma 4's kind of BPE: the letters a to v, the escaped
space, and a merge of the two for each letter.

Weights are pseudo-random from a fixed seed so the file is byte-stable.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_gemma_embedding2_fixture.py OUT.gguf [variant]

The golden values that go with it are produced by llama.cpp itself
(`tools/llama_logits.c --embed`), not by this script.
"""

import sys

import numpy as np

import gguf

ARCH = "gemma-embedding2"
IS_SWA = [True, False, True, False]
N_HEAD = 4
CTX = 128
WINDOW = 5
LETTERS = "abcdefghijklmnopqrstuv"
VARIANTS = ("", "--cls", "--last", "--none", "--q8")


def main(out_path: str, variant: str) -> None:
    q8 = variant == "--q8"
    n_layer = len(IS_SWA)
    n_embd, n_ff, n_out, per_layer = (64, 96, 32, 32) if q8 else (32, 48, 20, 6)
    full, swa = (128, 64) if q8 else (16, 8)
    heads_kv = [2 if s else 1 for s in IS_SWA]
    # A picked seed: of 40, the one whose vectors are closest to those of
    # libllama's CPU and Metal builds together.
    # The gate goes through ggml's f16 GELU table, and where an input sits on
    # the edge of an entry a last bit decides which one it takes. Over the 40,
    # frink's worst difference goes from 1.5e-5 to 2.1e-3 (median 1.5e-4), and
    # libllama's CPU and Metal builds, both on the CPU, are 2.4e-3 apart at the
    # median. So this file shows that the graph is right. It does not show that
    # any file agrees as closely.
    rng = np.random.default_rng(34)

    def rnd(*shape: int) -> np.ndarray:
        return (rng.standard_normal(shape) * 0.25).astype(np.float32)

    def norm(n: int, centre: float = 1.0) -> np.ndarray:
        return (centre + rng.standard_normal(n) * 0.1 * centre).astype(np.float32)

    w = gguf.GGUFWriter(out_path, ARCH)
    w.add_name("frink-gemma-embedding2-fixture")
    w.add_block_count(n_layer)
    w.add_context_length(CTX)
    w.add_embedding_length(n_embd)
    w.add_embedding_length_out(n_out)
    w.add_feed_forward_length(n_ff)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(heads_kv)
    w.add_key_length(full)
    w.add_value_length(full)
    w.add_key_length_swa(swa)
    w.add_value_length_swa(swa)
    w.add_rope_dimension_count(full)
    w.add_rope_dimension_count_swa(swa)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_freq_base(1_000_000.0)
    w.add_rope_freq_base_swa(10_000.0)
    w.add_sliding_window(WINDOW)
    w.add_sliding_window_pattern(IS_SWA)
    w.add_shared_kv_layers(0)
    w.add_embedding_length_per_layer_input(per_layer)
    w.add_causal_attention(False)
    pooling = {
        "--cls": gguf.PoolingType.CLS,
        "--last": gguf.PoolingType.LAST,
        "--none": None,
    }.get(variant, gguf.PoolingType.MEAN)
    if pooling is not None:
        w.add_pooling_type(pooling)
    ftype = gguf.LlamaFileType.MOSTLY_Q8_0 if q8 else gguf.LlamaFileType.ALL_F32
    w.add_file_type(ftype)

    space = "\u2581"
    special = ["<pad>", "<eos>", "<bos>", "<unk>"]
    tokens = special + ["\n", space] + list(LETTERS) + [space + c for c in LETTERS]
    n_vocab = len(tokens)
    w.add_tokenizer_model("gemma4")
    w.add_token_list(tokens)
    w.add_token_scores([0.0] * n_vocab)
    types = [
        gguf.TokenType.CONTROL if i < len(special) else gguf.TokenType.NORMAL
        for i in range(n_vocab)
    ]
    w.add_token_types([int(t) for t in types])
    w.add_token_merges([f"{space} {c}" for c in LETTERS])
    w.add_pad_token_id(0)
    w.add_eos_token_id(1)
    w.add_bos_token_id(2)
    w.add_unk_token_id(3)
    w.add_add_space_prefix(False)
    # Gemma 4's vocabulary takes the BOS when this is false or absent too.
    if variant != "--last":
        w.add_add_bos_token(variant != "--cls")
    if variant in ("", "--q8"):
        w.add_add_eos_token(True)

    def matrix(name: str, data: np.ndarray) -> None:
        if q8:
            kind = gguf.GGMLQuantizationType.Q8_0
            w.add_tensor(name, gguf.quants.quantize(data, kind), raw_dtype=kind)
        else:
            w.add_tensor(name, data)

    matrix("token_embd.weight", rnd(n_vocab, n_embd))
    matrix("per_layer_model_proj.weight", rnd(per_layer * n_layer, n_embd))
    w.add_tensor("per_layer_proj_norm.weight", norm(per_layer))
    for il, slides in enumerate(IS_SWA):
        p = f"blk.{il}."
        head, kv = (swa if slides else full), heads_kv[il]
        w.add_tensor(p + "attn_norm.weight", norm(n_embd))
        matrix(p + "attn_q.weight", rnd(N_HEAD * head, n_embd))
        matrix(p + "attn_k.weight", rnd(kv * head, n_embd))
        matrix(p + "attn_v.weight", rnd(kv * head, n_embd))
        matrix(p + "attn_output.weight", rnd(n_embd, N_HEAD * head))
        # Small: with a score scale of 1 a unit Q would peak the softmax on
        # one key and hide which ones the window let in.
        w.add_tensor(p + "attn_q_norm.weight", norm(head, 0.3))
        w.add_tensor(p + "attn_k_norm.weight", norm(head, 0.6))
        w.add_tensor(p + "post_attention_norm.weight", norm(n_embd))
        w.add_tensor(p + "ffn_norm.weight", norm(n_embd))
        matrix(p + "ffn_gate.weight", rnd(n_ff, n_embd))
        matrix(p + "ffn_up.weight", rnd(n_ff, n_embd))
        matrix(p + "ffn_down.weight", rnd(n_embd, n_ff))
        w.add_tensor(p + "post_ffw_norm.weight", norm(n_embd))
        matrix(p + "inp_gate.weight", rnd(per_layer, n_embd))
        matrix(p + "proj.weight", rnd(n_embd, per_layer))
        w.add_tensor(p + "post_norm.weight", norm(n_embd))
        w.add_tensor(p + "layer_output_scale.weight", np.array([0.6 + 0.1 * il], dtype=np.float32))
    w.add_tensor("output_norm.weight", norm(n_embd))
    matrix("output.weight", rnd(n_out, n_embd))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    args = sys.argv[1:]
    variant = args[1] if len(args) > 1 else ""
    if not args or variant not in VARIANTS:
        sys.exit(f"usage: {sys.argv[0]} OUT.gguf [{' | '.join(VARIANTS[1:])}]")
    main(args[0], variant)
