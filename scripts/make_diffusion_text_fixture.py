#!/usr/bin/env python3
"""Generate the tiny synthetic GGUFs of llama.cpp's masked-diffusion text
models, `dream` (src/models/dream.cpp) and `llada` (src/models/llada.cpp).

Both are ordinary graphs without a causal mask: Qwen2's with half-split RoPE,
and Llama's with pairs of neighbours. Each file holds what its loader takes
and its graph never reads, drawn large, so that whoever applies it is far off:

  dream   `output.bias`. Q, K and V have biases, which the graph does read.
          No `diffusion.shift_logits`, as its converter writes none, which
          llama-diffusion-cli reads as true. `--tied` has no `output.weight`.
  llada   `attn_output.bias`, the three FFN biases and `rope_freqs.weight`
          (`get_rope_params` drops the factors). Its heads are wider than
          n_embd / n_head, and `diffusion.shift_logits` is false.

`--text` has a vocabulary that spells printable ASCII, and a chat template,
for the whole command; the other files only take token ids.

Two K/V heads serve four query heads. Weights are pseudo-random from a fixed
seed so the file is byte-stable.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_diffusion_text_fixture.py OUT.gguf dream|llada [--tied] [--text]

The goldens come from tools/oracle/diffusion_ref.cpp.
"""

import argparse

import gguf
import numpy as np

N_LAYER = 2
N_EMBD = 64
N_HEAD = 4
N_HEAD_KV = 2
N_FF = 96
MASK = 47
CTX = 1024
TEMPLATE = (
    "{{ bos_token }}{% for m in messages %}[{{ m.role }}] {{ m.content }}\n{% endfor %}"
    "{% if add_generation_prompt %}[assistant]{% endif %}"
)
WIDTH = {"dream": N_EMBD // N_HEAD, "llada": 24}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("arch", choices=sorted(WIDTH))
    ap.add_argument("--tied", action="store_true")
    ap.add_argument("--text", action="store_true")
    a = ap.parse_args()
    llada, head = a.arch == "llada", WIDTH[a.arch]
    if a.text:
        # The newline is a byte token, as in every vocabulary of this kind.
        spelled = ["<0x0A>", "\u2581"] + [chr(c) for c in range(0x21, 0x7F)]
    else:
        spelled = [f"tok{i}" for i in range(3, MASK)]
    tokens = ["<unk>", "<s>", "</s>"] + spelled + ["<mask>"]
    n_vocab, mask = len(tokens), len(tokens) - 1
    rng = np.random.default_rng(0x1261 + llada + 2 * a.tied)

    def rnd(*shape: int) -> np.ndarray:
        return (rng.standard_normal(shape) * 0.25).astype(np.float32)

    w = gguf.GGUFWriter(a.out, a.arch)
    w.add_name(f"frink-{a.arch}-fixture")
    w.add_block_count(N_LAYER)
    w.add_context_length(CTX)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    w.add_key_length(head)
    w.add_value_length(head)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_rope_freq_base(10000.0)
    w.add_rope_dimension_count(head)
    w.add_causal_attention(False)
    w.add_file_type(gguf.LlamaFileType.ALL_F32)
    if llada:
        w.add_diffusion_shift_logits(False)

    types = [gguf.TokenType.NORMAL] * n_vocab
    for i in (0, 1, 2, mask):
        types[i] = gguf.TokenType.CONTROL
    if a.text:
        types[3] = gguf.TokenType.BYTE
        w.add_chat_template(TEMPLATE)
    w.add_tokenizer_model("llama")
    w.add_token_list(tokens)
    w.add_token_scores([0.0] * n_vocab)
    w.add_token_types([int(t) for t in types])
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)
    w.add_mask_token_id(mask)
    w.add_add_bos_token(llada)

    w.add_tensor("token_embd.weight", rnd(n_vocab, N_EMBD) * 2.0)
    if llada:
        w.add_tensor("rope_freqs.weight", np.abs(rnd(head // 2)) * 8.0 + 2.0)
    q, kv = N_HEAD * head, N_HEAD_KV * head
    for il in range(N_LAYER):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", rnd(N_EMBD) + 1.0)
        # Wide, or the scores of a short sequence lie so close together that
        # a mask or a rotation hardly moves the softmax.
        w.add_tensor(p + "attn_q.weight", rnd(q, N_EMBD) * 1.5)
        w.add_tensor(p + "attn_k.weight", rnd(kv, N_EMBD) * 1.5)
        w.add_tensor(p + "attn_v.weight", rnd(kv, N_EMBD) * 1.5)
        w.add_tensor(p + "attn_output.weight", rnd(N_EMBD, q))
        if llada:
            w.add_tensor(p + "attn_output.bias", rnd(N_EMBD) * 8.0)
        else:
            w.add_tensor(p + "attn_q.bias", rnd(q))
            w.add_tensor(p + "attn_k.bias", rnd(kv))
            w.add_tensor(p + "attn_v.bias", rnd(kv))
        w.add_tensor(p + "ffn_norm.weight", rnd(N_EMBD) + 1.0)
        for name, rows, cols in (("gate", N_FF, N_EMBD), ("up", N_FF, N_EMBD), ("down", N_EMBD, N_FF)):
            w.add_tensor(p + f"ffn_{name}.weight", rnd(rows, cols))
            if llada:
                w.add_tensor(p + f"ffn_{name}.bias", rnd(rows) * 8.0)
    w.add_tensor("output_norm.weight", rnd(N_EMBD) + 1.0)
    if not a.tied:
        w.add_tensor("output.weight", rnd(n_vocab, N_EMBD))
    if not llada:
        w.add_tensor("output.bias", rnd(n_vocab) * 8.0)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
