#!/usr/bin/env python3
"""Generate the tiny synthetic `domynedge` GGUFs used by
`crates/frink-models/tests/domynedge_graphs.rs`.

`src/models/domyn-edge.cpp` (Domyn Edge 4B) is a sandwich-normed GQA
transformer over an iSWA cache whose sliding layers carry a SECOND HEAD
WIDTH: every per-layer width is `n_embd_head_k(il)`, which is
`attention.key_length_swa` on a sliding layer (`:42-44,87-90`). Each
piece is drawn so it binds:

  * THE SECOND HEAD WIDTH: sliding heads 8 wide, full heads 16, so the
    Q/K/V and `wo` shapes, the K norm, RoPE's head, `1/sqrt(head)` and
    the cache rows all differ between the two kinds of layer.
  * PER-LAYER KV HEAD COUNTS (`:43-44,89`): `head_count_kv` an array
    whose entries differ, both on sliding and on full layers.
  * A WINDOW of 3, shorter than the 6-token prompt and the 32-step
    decode, on a sliding-pattern ARRAY whose full layers are 1 and 3.
  * ROPE on the layers `attention.rope_pattern` marks (`:16,108-113`):
    the sliding ones and full layer 3, so layer 1 is NoPE and layer 3 a
    full layer that rotates. `rope.dimension_count_swa` 4 of the 8-wide
    sliding heads, `rope.dimension_count` 12 of the 16-wide full ones,
    both partial NEOX.
  * Q NORMED PER HEAD WITH NO WEIGHT and K with its `attn_k_norm`
    (`:100-105`), the K norm drawn far from ones.
  * SANDWICH NORMS (`:121,145`): post-attention and post-FFN norms drawn
    far from ones.

Variants:

  --no-rot-swa     no `rope.dimension_count_swa`: `:7` reads it with
                   `get_key` (required) and throws (refusal evidence)
  --wide-rot-swa   `rope.dimension_count_swa` 10 against 8-wide sliding
                   heads: `:9-11` throws `invalid n_rot_swa` (refusal
                   evidence)

Weights are pseudo-random from a fixed seed so the file is byte-stable.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_domynedge_fixture.py OUT.gguf [variant]

The golden values that go with it are produced by llama.cpp itself
(`tools/oracle/goldens.tsv`), not by this script.
"""

import sys

import numpy as np

import gguf

ARCH = "domynedge"

N_LAYER = 4
N_EMBD = 32
N_HEAD = 2
# Per layer: differs on sliding (0, 2) and on full (1, 3) layers.
N_HEAD_KV = [1, 2, 2, 1]
HEAD_FULL = 16
HEAD_SWA = 8
ROT_FULL = 12
ROT_SWA = 4
N_FF = 48
N_VOCAB = 48
CTX = 64
SWA_WINDOW = 3
ROPE_BASE = 10000.0
RMS_EPS = 1e-6
IS_SWA = [True, False, True, False]
# Full layer 1 is NoPE, full layer 3 rotates.
ROPE = [True, False, True, True]


def main(out_path: str, variant: str) -> None:
    rng = np.random.default_rng(7)

    def rnd(*shape: int) -> np.ndarray:
        return (rng.standard_normal(shape) * 0.25).astype(np.float32)

    def gain(n: int) -> np.ndarray:
        return (1.0 + rng.standard_normal(n) * 0.3).astype(np.float32)

    w = gguf.GGUFWriter(out_path, ARCH)
    w.add_name("frink-domynedge-fixture")
    w.add_block_count(N_LAYER)
    w.add_context_length(CTX)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    w.add_key_length(HEAD_FULL)
    w.add_value_length(HEAD_FULL)
    w.add_key_length_swa(HEAD_SWA)
    w.add_value_length_swa(HEAD_SWA)
    w.add_layer_norm_rms_eps(RMS_EPS)
    w.add_rope_freq_base(ROPE_BASE)
    w.add_rope_dimension_count(ROT_FULL)
    if variant == "--wide-rot-swa":
        w.add_rope_dimension_count_swa(10)
    elif variant != "--no-rot-swa":
        w.add_rope_dimension_count_swa(ROT_SWA)
    w.add_sliding_window(SWA_WINDOW)
    w.add_sliding_window_pattern(IS_SWA)
    w.add_rope_pattern(ROPE)
    w.add_file_type(gguf.LlamaFileType.ALL_F32)

    tokens = ["<unk>", "<s>", "</s>"] + [f"tok{i}" for i in range(3, N_VOCAB)]
    w.add_tokenizer_model("llama")
    w.add_token_list(tokens)
    w.add_token_scores([0.0] * N_VOCAB)
    types = [gguf.TokenType.CONTROL if i < 3 else gguf.TokenType.NORMAL for i in range(N_VOCAB)]
    w.add_token_types([int(t) for t in types])
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)
    w.add_add_bos_token(False)
    w.add_add_eos_token(False)

    w.add_tensor("token_embd.weight", rnd(N_VOCAB, N_EMBD) * 2.0)
    w.add_tensor("output_norm.weight", gain(N_EMBD))

    for il in range(N_LAYER):
        p = f"blk.{il}."
        head = HEAD_SWA if IS_SWA[il] else HEAD_FULL
        n_q = N_HEAD * head
        n_kv = N_HEAD_KV[il] * head
        w.add_tensor(p + "attn_norm.weight", gain(N_EMBD))
        w.add_tensor(p + "attn_q.weight", rnd(n_q, N_EMBD) * 2.0)
        w.add_tensor(p + "attn_k.weight", rnd(n_kv, N_EMBD) * 2.0)
        w.add_tensor(p + "attn_v.weight", rnd(n_kv, N_EMBD) * 2.0)
        # ne = {n_embd_head_i}, one weight every head shares (`:54`).
        w.add_tensor(p + "attn_k_norm.weight", gain(head))
        w.add_tensor(p + "attn_output.weight", rnd(N_EMBD, n_q) * 1.5)
        w.add_tensor(p + "post_attention_norm.weight", gain(N_EMBD))
        w.add_tensor(p + "ffn_norm.weight", gain(N_EMBD))
        w.add_tensor(p + "ffn_gate.weight", rnd(N_FF, N_EMBD) * 2.0)
        w.add_tensor(p + "ffn_up.weight", rnd(N_FF, N_EMBD) * 2.0)
        w.add_tensor(p + "ffn_down.weight", rnd(N_EMBD, N_FF))
        w.add_tensor(p + "post_ffw_norm.weight", gain(N_EMBD))

    w.add_tensor("output.weight", rnd(N_VOCAB, N_EMBD) * 2.5)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    args = sys.argv[1:]
    out = args[0] if args else "domynedge-fixture.gguf"
    variant = args[1] if len(args) > 1 else ""
    if variant not in ("", "--no-rot-swa", "--wide-rot-swa"):
        sys.exit(f"unknown variant {variant}")
    main(out, variant)
