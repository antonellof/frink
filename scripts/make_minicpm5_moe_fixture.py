#!/usr/bin/env python3
"""Generate the tiny synthetic `minicpm5_moe` GGUFs used by
`crates/frink-models/tests/minicpm5_moe_graphs.rs`.

`src/models/minicpm5-moe.cpp` (MiniCPM5 MoE) is a plain GQA attention
block with NEOX RoPE whose output is gated per ELEMENT by
`sigmoid(attn_gate(attn_norm(x)))` before `wo` (`:50,119,133-140`),
leading dense layers then routed ones with a shared expert, sigmoid
routing seeded when the file has no `expert_gating_func` (`:14-18`) and
a REQUIRED `exp_probs_b` (`:58`). Every piece is a row on a seam frink
already serves, and this fixture is drawn so each one moves the logits:

  * the gate projection drawn wide, so the sigmoid leaves its 0.5
    plateau and is not a uniform scale;
  * a leading dense layer (`leading_dense_block_count = 1`, `:9,72-77`);
  * `exp_probs_b` drawn large enough to reorder the top-k against the
    unbiased scores;
  * one shared expert, `n_ff_exp * n_expert_shared` wide (`:65-70`);
  * `expert_weights_scale` 2.5 and `expert_weights_norm` true (`:12-13`),
    both REQUIRED keys;
  * NO `expert_gating_func` key, as the converter writes none
    (`conversion/minicpm.py:74-83`): `:14-18` seed SIGMOID, so the file
    declaring nothing is the case that tells the default from a key.

Variants:

  --softmax       softmax gating (1), `expert_weights_norm` false and no
                  `output.weight` (`:31-34`, the embedding stands in)
  --no-probs-b    no `blk.1.exp_probs_b.bias`: `:58` creates it with flag
                  0, so libllama refuses the file (refusal evidence)

Weights are pseudo-random from a fixed seed so the file is byte-stable.
Q and K stay at the base scale and the embeddings are drawn four times
it: with Q and K at twice it the attention sharpened until f32
summation-order noise grew past `GRAPH_TOL` over the 32-step decode
(frink's own decode and prefill parted by 1.4e-4), and the seed is one
whose every step leads its runner-up by far more than that.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_minicpm5_moe_fixture.py OUT.gguf [variant]

The golden values that go with it are produced by llama.cpp itself
(see `scripts/gptoss_reference_logits.cpp`), not by this script.
"""

import sys

import numpy as np

import gguf

ARCH = "minicpm5_moe"

N_LAYER = 4
N_EMBD = 32
N_HEAD = 4
N_HEAD_KV = 2
HEAD_DIM = 8
N_FF = 48
N_FF_EXP = 16
N_EXPERT = 6
N_EXPERT_USED = 2
N_EXPERT_SHARED = 1
N_DENSE_LEAD = 1
N_VOCAB = 48
CTX = 64
ROPE_BASE = 10000.0
RMS_EPS = 1e-5
EXPERT_WEIGHTS_SCALE = 2.5


def main(out_path: str, variant: str) -> None:
    softmax = variant == "--softmax"
    no_probs_b = variant == "--no-probs-b"
    rng = np.random.default_rng(0x5C95)

    def rnd(*shape: int) -> np.ndarray:
        return (rng.standard_normal(shape) * 0.25).astype(np.float32)

    w = gguf.GGUFWriter(out_path, ARCH)
    w.add_name("frink-minicpm5-moe-fixture")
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
    w.add_expert_count(N_EXPERT)
    w.add_expert_used_count(N_EXPERT_USED)
    w.add_expert_shared_count(N_EXPERT_SHARED)
    w.add_expert_feed_forward_length(N_FF_EXP)
    w.add_leading_dense_block_count(N_DENSE_LEAD)
    w.add_expert_weights_scale(1.0 if softmax else EXPERT_WEIGHTS_SCALE)
    w.add_expert_weights_norm(not softmax)
    if softmax:
        w.add_expert_gating_func(gguf.ExpertGatingFuncType.SOFTMAX)
    # Otherwise deliberately NO add_expert_gating_func: minicpm5-moe.cpp:14-18
    # seed SIGMOID when the key is absent, as the converter leaves it.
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

    w.add_tensor("token_embd.weight", rnd(N_VOCAB, N_EMBD) * 4.0)

    n_embd_q = N_HEAD * HEAD_DIM
    n_embd_kv = N_HEAD_KV * HEAD_DIM
    n_ff_shexp = N_FF_EXP * N_EXPERT_SHARED

    for il in range(N_LAYER):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", rnd(N_EMBD) + 1.0)
        w.add_tensor(p + "attn_q.weight", rnd(n_embd_q, N_EMBD))
        w.add_tensor(p + "attn_k.weight", rnd(n_embd_kv, N_EMBD))
        w.add_tensor(p + "attn_v.weight", rnd(n_embd_kv, N_EMBD))
        w.add_tensor(p + "attn_output.weight", rnd(N_EMBD, n_embd_q))
        # ne = {n_embd, n_head * head_dim} -> numpy [n_head * head_dim, n_embd].
        # Drawn wide so the sigmoid leaves the ~0.5 plateau.
        w.add_tensor(p + "attn_gate.weight", rnd(n_embd_q, N_EMBD) * 4.0)

        w.add_tensor(p + "ffn_norm.weight", rnd(N_EMBD) + 1.0)

        if il < N_DENSE_LEAD:
            w.add_tensor(p + "ffn_gate.weight", rnd(N_FF, N_EMBD))
            w.add_tensor(p + "ffn_up.weight", rnd(N_FF, N_EMBD))
            w.add_tensor(p + "ffn_down.weight", rnd(N_EMBD, N_FF))
            continue

        w.add_tensor(p + "ffn_gate_inp.weight", rnd(N_EXPERT, N_EMBD) * 2.0)
        probs_b = (rng.standard_normal(N_EXPERT) * 0.6).astype(np.float32)
        if not (no_probs_b and il == N_DENSE_LEAD):
            w.add_tensor(p + "exp_probs_b.bias", probs_b)
        w.add_tensor(p + "ffn_gate_exps.weight", rnd(N_EXPERT, N_FF_EXP, N_EMBD))
        w.add_tensor(p + "ffn_up_exps.weight", rnd(N_EXPERT, N_FF_EXP, N_EMBD))
        w.add_tensor(p + "ffn_down_exps.weight", rnd(N_EXPERT, N_EMBD, N_FF_EXP))

        w.add_tensor(p + "ffn_gate_shexp.weight", rnd(n_ff_shexp, N_EMBD))
        w.add_tensor(p + "ffn_up_shexp.weight", rnd(n_ff_shexp, N_EMBD))
        w.add_tensor(p + "ffn_down_shexp.weight", rnd(N_EMBD, n_ff_shexp))

    w.add_tensor("output_norm.weight", rnd(N_EMBD) + 1.0)
    output = rnd(N_VOCAB, N_EMBD)
    if not softmax:
        w.add_tensor("output.weight", output)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    args = sys.argv[1:]
    out = args[0] if args else "minicpm5_moe-fixture.gguf"
    variant = args[1] if len(args) > 1 else ""
    if variant not in ("", "--softmax", "--no-probs-b"):
        sys.exit(f"unknown variant {variant}")
    main(out, variant)
