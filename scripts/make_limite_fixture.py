#!/usr/bin/env python3
"""Generate the tiny synthetic `limite` GGUFs used by
`crates/frink-models/tests/limite_graphs.rs`.

`src/models/limite.cpp` is a pre-norm GQA transformer whose every norm
is weightless RMS, over an iSWA cache with RoPE on the sliding layers
only. Four pieces no other graph has, each drawn so it binds:

  * DENSE CROSS-LAYER CONNECTIONS (MUDD, `:18-29,69-74,117-157`): on a
    tapped layer, a GELU MLP over the weightless-RMS-normed layer input
    gives `2 * n_taps` weights per token, and the attention input and
    the residual are each a weighted sum of earlier layers' INPUTS
    (`hist[tap]`). The weights are drawn far from one-hot, the two rows
    differ, one layer in the middle has no taps, and a tap list repeats
    an entry. The default fixture has four taps (`ggml_dsv4_hc_pre`,
    `:143-145`); `--taps3` has three (the generic mul + sum_rows path,
    `:146-148`).
  * A GATED VALUE EMBEDDING (`:41,59,104-106,166-172`): a per-token row
    of `value_embd`, one `head_dim` slice per KV head, added to V times
    `sigmoid(attn_ve_gate . attn_in)` per KV head, on some layers only.
    The gate is drawn so the sigmoid is not saturated.
  * EXCLUSIVE SELF-ATTENTION (`:10,60,190-204`): each head's output
    minus `alpha_h` times its projection on the L2-normed own V, on some
    layers only, with alphas of both signs.
  * A SIGMOID LOGIT CAP (`:11,255-261`): `a * sigmoid((x + b) / c)`, with
    an output head drawn wide enough that the cap compresses the top.

Around them: a per-head sigmoid output gate on some layers, scalar
residual scales on both adds (`:62-63,224,240`), a window of 3 with a
pattern array whose full layers are not the default's (`:13-16`), a
rotary width below the head width, and an `attention.scale` that is
not `1/sqrt(head_dim)`.

Variants:

  --plain          no MUDD keys, no value-embedding gates, no XSA, no
                   output gate, no cap, no pattern (the default period
                   4), no `output.weight`
  --taps3          three taps per tapped layer
  --no-mudd-down   a tapped layer without `mudd_down`: `:71` creates it
                   with flag 0 (refusal evidence)
  --bad-tap        a tap past its own layer: `:137` asserts
                   `taps[j] <= il` (refusal evidence)

Weights are pseudo-random from a fixed seed so the file is byte-stable.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_limite_fixture.py OUT.gguf [variant]

The golden values that go with it are produced by llama.cpp itself
(see `scripts/gptoss_reference_logits.cpp`), not by this script.
"""

import sys

import numpy as np

import gguf

ARCH = "limite"

N_LAYER = 5
N_EMBD = 32
N_HEAD = 4
N_HEAD_KV = 2
HEAD_DIM = 8
N_ROT = 6
N_FF = 48
N_VOCAB = 48
N_MUDD = 8
CTX = 64
SWA_WINDOW = 3
ROPE_BASE = 10000.0
RMS_EPS = 1e-6
ATTN_SCALE = 0.3
XSA_EPS = 1e-6
# scale, shift, temperature (`:255-261`).
CAP = (10.0, -0.5, 2.5)
# The full layers (False) are 2 and 4, not the default period 4's 3.
IS_SWA = [True, True, False, True, False]
# Per layer, -1 for an untapped one. Layer 2 has none; layer 1 repeats.
TAPS4 = [None, [0, 1, 1, 0], None, [0, 1, 2, 3], [1, 2, 3, 4]]
TAPS3 = [None, [1, 0, 1], None, [0, 2, 3], [4, 1, 3]]
VE_GATE_LAYERS = [0, 2, 3]
GATE_LAYERS = [1, 2, 4]
XSA_ALPHA = {0: [0.7, -0.5, 0.35, 0.9], 1: [-0.8, 0.6, 0.45, -0.3], 3: [0.95, 0.2, -0.65, 0.5]}
ATTN_RESID = [0.9, 1.1, 0.8, 1.2, 1.05]
FFN_RESID = [1.1, 0.85, 1.15, 0.95, 1.0]


def main(out_path: str, variant: str) -> None:
    plain = variant == "--plain"
    taps = TAPS3 if variant == "--taps3" else TAPS4
    if variant == "--bad-tap":
        taps = [list(t) if t else None for t in taps]
        taps[3][1] = 4
    n_taps = len(next(t for t in taps if t))
    rng = np.random.default_rng(11)

    def rnd(*shape: int) -> np.ndarray:
        return (rng.standard_normal(shape) * 0.25).astype(np.float32)

    w = gguf.GGUFWriter(out_path, ARCH)
    w.add_name("frink-limite-fixture")
    w.add_block_count(N_LAYER)
    w.add_context_length(CTX)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    w.add_key_length(HEAD_DIM)
    w.add_value_length(HEAD_DIM)
    w.add_layer_norm_rms_eps(RMS_EPS)
    w.add_attention_scale(ATTN_SCALE)
    w.add_rope_freq_base(ROPE_BASE)
    w.add_rope_dimension_count(N_ROT)
    w.add_sliding_window(SWA_WINDOW)
    if not plain:
        w.add_xsa_eps(XSA_EPS)
        w.add_sliding_window_pattern(IS_SWA)
        w.add_final_logit_sigmoid_capping(*CAP)
        idx = []
        for t in taps:
            idx.extend(t if t else [-1] * n_taps)
        w.add_mudd_feed_forward_length(N_MUDD)
        w.add_mudd_tap_count(n_taps)
        w.add_mudd_tap_indices(idx)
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

    n_embd_q = N_HEAD * HEAD_DIM
    n_embd_kv = N_HEAD_KV * HEAD_DIM

    w.add_tensor("token_embd.weight", rnd(N_VOCAB, N_EMBD) * 2.0)
    # ne = {n_embd_v_gqa, n_vocab} (`:41`).
    w.add_tensor("value_embd.weight", rnd(N_VOCAB, n_embd_kv) * 4.0)

    for il in range(N_LAYER):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_q.weight", rnd(n_embd_q, N_EMBD) * 2.0)
        w.add_tensor(p + "attn_k.weight", rnd(n_embd_kv, N_EMBD) * 2.0)
        w.add_tensor(p + "attn_v.weight", rnd(n_embd_kv, N_EMBD) * 2.0)
        w.add_tensor(p + "attn_output.weight", rnd(N_EMBD, n_embd_q) * 1.5)
        if not plain:
            if il in GATE_LAYERS:
                # ne = {n_embd, n_head}: one gate per head (`:58`).
                w.add_tensor(p + "attn_gate.weight", rnd(N_HEAD, N_EMBD) * 2.0)
            if il in VE_GATE_LAYERS:
                # ne = {n_embd, n_head_kv} (`:59`).
                w.add_tensor(p + "attn_ve_gate.weight", rnd(N_HEAD_KV, N_EMBD) * 1.5)
            if il in XSA_ALPHA:
                w.add_tensor(p + "attn_xsa_alpha.weight", np.array(XSA_ALPHA[il], dtype=np.float32))
        w.add_tensor(p + "attn_resid_scale.weight", np.array([ATTN_RESID[il]], dtype=np.float32))
        w.add_tensor(p + "ffn_resid_scale.weight", np.array([FFN_RESID[il]], dtype=np.float32))
        w.add_tensor(p + "ffn_gate.weight", rnd(N_FF, N_EMBD) * 2.0)
        w.add_tensor(p + "ffn_up.weight", rnd(N_FF, N_EMBD) * 2.0)
        w.add_tensor(p + "ffn_down.weight", rnd(N_EMBD, N_FF))
        if not plain and taps[il]:
            if not (variant == "--no-mudd-down" and il == 3):
                # ne = {n_embd, n_mudd} (`:71`). The MLP is drawn
                # flatter than the other matrices: at twice these scales
                # a one-ulp change to the embeddings moved the 32-step
                # decode's logits by 6e-5 (2e-4 with three taps), past
                # GRAPH_TOL, so any two correct summation orders (decode
                # against prefill, frink against libllama) disagreed.
                # Here it is 1.1e-5, under the fixture without MUDD.
                w.add_tensor(p + "mudd_down.weight", rnd(N_MUDD, N_EMBD) * 1.0)
            # ne = {n_mudd, 2 * n_taps}: rows [0, n_taps) weigh the
            # attention input, [n_taps, 2 * n_taps) the residual (`:70-73`).
            w.add_tensor(p + "mudd_up.weight", rnd(2 * n_taps, N_MUDD) * 0.5)
            bias = np.concatenate([
                np.linspace(0.9, 0.2, n_taps),
                np.linspace(0.3, 0.8, n_taps),
            ]).astype(np.float32)
            w.add_tensor(p + "mudd_up.bias", bias)

    if not plain:
        w.add_tensor("output.weight", rnd(N_VOCAB, N_EMBD) * 2.5)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    args = sys.argv[1:]
    out = args[0] if args else "limite-fixture.gguf"
    variant = args[1] if len(args) > 1 else ""
    if variant not in ("", "--plain", "--taps3", "--no-mudd-down", "--bad-tap"):
        sys.exit(f"unknown variant {variant}")
    main(out, variant)
