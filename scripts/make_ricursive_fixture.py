#!/usr/bin/env python3
"""Generate the tiny synthetic `ricursive` GGUFs used by
`crates/frink-models/tests/ricursive_graphs.rs`.

`src/models/ricursive.cpp` (Ripple) is GQA with per-head QK RMS over an
iSWA cache, sandwich norms, RoPE on the sliding layers only, a clamped
SwiGLU and an optional per-element sigmoid gate. The one piece no other
graph has is the VALUE RESIDUAL (`:87,103-105,121-122,148-155`): every
layer's V is projected from `x0 + (attn_norm(h) - x0) * sigmoid(lambda)`,
`x0` the (scaled) token embeddings and `lambda` the layer's own
`attn_vres_lambda`. The fixture draws each piece so it binds:

  * a lambda per layer away from 0 and from saturation, different on
    every layer, so the mix is neither input and a swapped or
    sign-flipped mix answers otherwise;
  * `embedding_scale` 2.5 (`:5`), which scales `x0` as well as layer 0's
    input;
  * `swiglu_clamp` per layer, some entries zero and some small enough
    that the gate's clamp binds (`:7-12,207-209`);
  * a window of 3 under the six-token prompt, an explicit pattern array
    whose full layers are not the default `i % 5 == 4` ones, and the
    matching `rope_pattern` (`:24-47`), as the converter writes both;
  * `rope.freq_base_swa` away from the model's base (`:50-52`);
  * the gate projection drawn wide so the sigmoid leaves its plateau.

Variants:

  --plain           no gate, no lambda, no clamp, no pattern arrays (the
                    default period 5, layer 4 full), no SWA base, no
                    embedding scale, no `output.weight`
  --mixed-vres      `attn_vres_lambda` on layer 0 only: `:103-105` throws
                    (refusal evidence)
  --rope-mismatch   a `rope_pattern` that rotates a full layer: `:42-47`
                    throws (refusal evidence)

Weights are pseudo-random from a fixed seed so the file is byte-stable.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_ricursive_fixture.py OUT.gguf [variant]

The golden values that go with it are produced by llama.cpp itself
(see `scripts/gptoss_reference_logits.cpp`), not by this script.
"""

import sys

import numpy as np

import gguf

ARCH = "ricursive"

N_LAYER = 5
N_EMBD = 32
N_HEAD = 4
N_HEAD_KV = 2
HEAD_DIM = 8
N_FF = 48
N_VOCAB = 48
CTX = 64
SWA_WINDOW = 3
ROPE_BASE = 10000.0
ROPE_BASE_SWA = 500.0
RMS_EPS = 1e-5
EMBEDDING_SCALE = 2.5
# The full layers (False) are 1 and 4, not the default's 4 alone.
IS_SWA = [True, False, True, True, False]
LAMBDAS = [-1.3, 0.6, 2.1, -0.4, 1.1]
CLAMPS = [0.0, 0.6, 1.5, 0.0, 0.8]


def main(out_path: str, variant: str) -> None:
    plain = variant == "--plain"
    mixed_vres = variant == "--mixed-vres"
    rope_mismatch = variant == "--rope-mismatch"
    rng = np.random.default_rng(0x81C6)

    def rnd(*shape: int) -> np.ndarray:
        return (rng.standard_normal(shape) * 0.25).astype(np.float32)

    w = gguf.GGUFWriter(out_path, ARCH)
    w.add_name("frink-ricursive-fixture")
    w.add_block_count(N_LAYER)
    w.add_context_length(CTX)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    w.add_key_length(HEAD_DIM)
    w.add_value_length(HEAD_DIM)
    w.add_layer_norm_rms_eps(RMS_EPS)
    w.add_rope_freq_base(ROPE_BASE)
    w.add_rope_dimension_count(HEAD_DIM)
    w.add_sliding_window(SWA_WINDOW)
    if not plain:
        w.add_rope_freq_base_swa(ROPE_BASE_SWA)
        w.add_embedding_scale(EMBEDDING_SCALE)
        w.add_sliding_window_pattern(IS_SWA)
        rope = list(IS_SWA)
        if rope_mismatch:
            rope[1] = True
        w.add_rope_pattern(rope)
        w.add_swiglu_clamp(CLAMPS)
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

    n_embd_q = N_HEAD * HEAD_DIM
    n_embd_kv = N_HEAD_KV * HEAD_DIM

    for il in range(N_LAYER):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", rnd(N_EMBD) + 1.0)
        w.add_tensor(p + "attn_q.weight", rnd(n_embd_q, N_EMBD) * 2.0)
        w.add_tensor(p + "attn_k.weight", rnd(n_embd_kv, N_EMBD) * 2.0)
        w.add_tensor(p + "attn_v.weight", rnd(n_embd_kv, N_EMBD) * 2.0)
        w.add_tensor(p + "attn_output.weight", rnd(N_EMBD, n_embd_q))
        w.add_tensor(p + "attn_q_norm.weight", rnd(HEAD_DIM) + 1.5)
        w.add_tensor(p + "attn_k_norm.weight", rnd(HEAD_DIM) + 1.5)
        if not plain:
            # ne = {n_embd, n_head * head_dim}; drawn wide so the sigmoid
            # leaves its ~0.5 plateau.
            w.add_tensor(p + "attn_gate.weight", rnd(n_embd_q, N_EMBD) * 4.0)
            if not mixed_vres or il == 0:
                w.add_tensor(
                    p + "attn_vres_lambda.weight",
                    np.array([LAMBDAS[il]], dtype=np.float32),
                )
        w.add_tensor(p + "post_attention_norm.weight", rnd(N_EMBD) + 1.0)
        w.add_tensor(p + "ffn_norm.weight", rnd(N_EMBD) + 1.0)
        w.add_tensor(p + "ffn_gate.weight", rnd(N_FF, N_EMBD) * 2.0)
        w.add_tensor(p + "ffn_up.weight", rnd(N_FF, N_EMBD) * 2.0)
        w.add_tensor(p + "ffn_down.weight", rnd(N_EMBD, N_FF))
        w.add_tensor(p + "post_ffw_norm.weight", rnd(N_EMBD) + 1.0)

    w.add_tensor("output_norm.weight", rnd(N_EMBD) + 1.0)
    output = rnd(N_VOCAB, N_EMBD)
    if not plain:
        w.add_tensor("output.weight", output)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    args = sys.argv[1:]
    out = args[0] if args else "ricursive-fixture.gguf"
    variant = args[1] if len(args) > 1 else ""
    if variant not in ("", "--plain", "--mixed-vres", "--rope-mismatch"):
        sys.exit(f"unknown variant {variant}")
    main(out, variant)
