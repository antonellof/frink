#!/usr/bin/env python3
"""Generate the tiny synthetic `beam` GGUF for tests/beam_graphs.rs.

`src/models/beam.cpp` (llama.cpp ee467158) is GQA with per-head QK RMS
norms over an iSWA cache, RoPE on the sliding layers only, a power-form
attention temperature on the NoPE full layers, a per-element sigmoid
gate with a per-head bias on the attention output, sandwich norms,
leading dense layers then sigmoid-routed experts, and a residual add
that is not a sum: every branch rejoins the stream as
`h / sqrt(i) + r * sqrt((i - 1) / i)`, `i` counting the adds. The
fixture is drawn so each of those is visible in the logits:

  * the window ARRAY `[1, 0, 1, 0]` (:22-29, REQUIRED, one entry per
    layer) with a window of 3 under the six-token prompt (:20), so the
    two full layers are NoPE and the two sliding ones rotate (:32-33);
  * `rope.freq_base_swa` at 20 against a model base of 50 (:34-36,
    read, optional) and a linear scaling of 2 the sliding layers keep
    (:35);
  * the power-form temperature `(1 + (pos + 1) / length) ^ scale`
    (:38-51, `llama-graph.cpp:320-326`) with `temperature_scale` 0.8
    and `temperature_length` 3, so it is far from 1 at every position;
  * the attention gate `{n_embd, n_head * head_dim}` and its per-head
    bias `{n_head}` (:82-83, :174-182), the bias drawn in [-2, 2];
  * sandwich norms on both branches (:74, :86, :189, :228);
  * an RMS epsilon of 0.25: the depth-scaled stream telescopes to the
    plain sum times 1/sqrt(n) (sqrt(i) h_i = b_i + sqrt(i - 1) h_{i-1}),
    and every reader of the stream is an RMS norm, so the residual form
    shows only through the epsilon; at 1e-5 it moves the logits by 6e-5;
  * one leading dense layer (:5, :88-91), then sigmoid routing with an
    `exp_probs_b` bias, `expert_weights_norm` and `expert_weights_scale`
    2.5 from the file (:7-9, :95-100, :213-226);
  * `final_logit_softcapping` at 3 (:10-11, :247-251), which bends the
    logits of a model whose raw logits reach past it.

`--defaults` writes the other side of every optional read: no
`expert_gating_func` (sigmoid, :13-15), `expert_weights_norm = false`,
no temperature keys (0.1 over 2048, :39-42), no
`rope.freq_base_swa` (the model's, :34) and no softcap (:10).
`--no-gate-bias` drops `blk.N.attn_gate.bias` (:83, REQUIRED) and
`--zero-temp-scale` writes `temperature_scale = 0` (the :43-45 throw);
libllama refuses both files, and so does frink.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_beam_fixture.py OUT.gguf \\
        [--defaults | --no-gate-bias | --zero-temp-scale]
"""

import sys

import numpy as np

import gguf

ARCH = "beam"

N_EMBD = 32
N_HEAD = 4
N_HEAD_KV = 2
HEAD_DIM = 8
N_VOCAB = 48
CTX = 64
SWA_WINDOW = 3
ROPE_BASE = 50.0
ROPE_BASE_SWA = 20.0
ROPE_LINEAR = 2.0
TEMP_SCALE = 0.8
TEMP_LENGTH = 3
SOFTCAP = 3.0
RMS_EPS = 0.25
N_EXPERT = 8
N_EXPERT_USED = 2
FF_DENSE = 24
FF_EXP = 8
N_DENSE_LEAD = 1

IS_SWA = [True, False, True, False]


def main(out_path: str, defaults: bool, no_gate_bias: bool, zero_temp_scale: bool) -> None:
    n_layer = len(IS_SWA)
    rng = np.random.default_rng(0x5392)

    def rnd(*shape: int, scale: float = 0.25) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    w = gguf.GGUFWriter(out_path, ARCH)
    w.add_name("frink-beam-fixture")
    w.add_block_count(n_layer)
    w.add_context_length(CTX)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(FF_DENSE)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    w.add_key_length(HEAD_DIM)
    w.add_value_length(HEAD_DIM)
    w.add_layer_norm_rms_eps(RMS_EPS)
    w.add_rope_freq_base(ROPE_BASE)
    w.add_rope_scaling_type(gguf.RopeScalingType.LINEAR)
    w.add_rope_scaling_factor(ROPE_LINEAR)
    w.add_rope_dimension_count(HEAD_DIM)
    w.add_sliding_window(SWA_WINDOW)
    w.add_sliding_window_pattern(IS_SWA)
    w.add_leading_dense_block_count(N_DENSE_LEAD)
    w.add_expert_count(N_EXPERT)
    w.add_expert_used_count(N_EXPERT_USED)
    w.add_expert_feed_forward_length(FF_EXP)
    w.add_expert_weights_scale(2.5)
    if defaults:
        w.add_expert_weights_norm(False)
    else:
        w.add_expert_weights_norm(True)
        w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
        w.add_rope_freq_base_swa(ROPE_BASE_SWA)
        w.add_attn_temperature_scale(0.0 if zero_temp_scale else TEMP_SCALE)
        w.add_attn_temperature_length(TEMP_LENGTH)
        w.add_final_logit_softcapping(SOFTCAP)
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

    w.add_tensor("token_embd.weight", rnd(N_VOCAB, N_EMBD, scale=1.0))

    n_embd_q = N_HEAD * HEAD_DIM
    n_embd_kv = N_HEAD_KV * HEAD_DIM

    for il in range(n_layer):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", rnd(N_EMBD) + 1.0)
        w.add_tensor(p + "post_attention_norm.weight", rnd(N_EMBD) + 1.0)
        w.add_tensor(p + "attn_q.weight", rnd(n_embd_q, N_EMBD) * 3.0)
        w.add_tensor(p + "attn_k.weight", rnd(n_embd_kv, N_EMBD) * 3.0)
        w.add_tensor(p + "attn_v.weight", rnd(n_embd_kv, N_EMBD) * 3.0)
        w.add_tensor(p + "attn_output.weight", rnd(N_EMBD, n_embd_q))
        w.add_tensor(p + "attn_q_norm.weight", rnd(HEAD_DIM) + 1.5)
        w.add_tensor(p + "attn_k_norm.weight", rnd(HEAD_DIM) + 1.5)
        w.add_tensor(p + "attn_gate.weight", rnd(n_embd_q, N_EMBD, scale=0.5))
        gate_bias = rng.uniform(-2.0, 2.0, N_HEAD).astype(np.float32)
        if not no_gate_bias:
            w.add_tensor(p + "attn_gate.bias", gate_bias)

        w.add_tensor(p + "ffn_norm.weight", rnd(N_EMBD) + 1.0)
        w.add_tensor(p + "post_ffw_norm.weight", rnd(N_EMBD) + 1.0)
        if il < N_DENSE_LEAD:
            w.add_tensor(p + "ffn_gate.weight", rnd(FF_DENSE, N_EMBD))
            w.add_tensor(p + "ffn_up.weight", rnd(FF_DENSE, N_EMBD))
            w.add_tensor(p + "ffn_down.weight", rnd(N_EMBD, FF_DENSE))
            continue
        w.add_tensor(p + "ffn_gate_inp.weight", rnd(N_EXPERT, N_EMBD, scale=0.45))
        w.add_tensor(p + "exp_probs_b.bias", rng.uniform(-1.0, 1.0, N_EXPERT).astype(np.float32))
        w.add_tensor(p + "ffn_gate_exps.weight", rnd(N_EXPERT, FF_EXP, N_EMBD))
        w.add_tensor(p + "ffn_up_exps.weight", rnd(N_EXPERT, FF_EXP, N_EMBD))
        w.add_tensor(p + "ffn_down_exps.weight", rnd(N_EXPERT, N_EMBD, FF_EXP))

    w.add_tensor("output_norm.weight", rnd(N_EMBD) + 1.0)
    w.add_tensor("output.weight", rnd(N_VOCAB, N_EMBD, scale=0.6))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    flags = sys.argv[2:]
    main(
        sys.argv[1] if len(sys.argv) > 1 else "beam-fixture.gguf",
        "--defaults" in flags,
        "--no-gate-bias" in flags,
        "--zero-temp-scale" in flags,
    )
