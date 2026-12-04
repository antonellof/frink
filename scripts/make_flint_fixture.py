#!/usr/bin/env python3
"""Generate the tiny synthetic `flint` GGUF for tests/flint_graphs.rs.

`src/models/flint.cpp` (llama.cpp ee467158) is GQA with per-head QK RMS
norms and attention sinks over an iSWA cache, leading dense layers, then
routed experts plus one ungated shared expert. Each of its pieces is a
seam frink already serves; the fixture is drawn so that each one is
visible in the logits, and so the candidate forms of each part it
shares with other graphs answer differently:

  * the per-layer RoPE mask `attention.rope_pattern` (:14, REQUIRED),
    drawn so it is neither "all layers" nor "the sliding layers only":
    layer 1 is FULL and rotates, layer 2 slides and does not;
  * the sliding-window bool ARRAY (:13, REQUIRED) and a window of 3
    under the six-token prompt (:15, REQUIRED);
  * RoPE base AND scale on the sliding layers are the model's (:73-80):
    a linear scaling of 2 the sliding layers must honour, and
    `rope.freq_base_swa` written at 7 (against a model base of 50), a
    key the graph never reads;
  * attention sinks on every layer (:41, REQUIRED), large enough to
    move the softmax;
  * one leading dense layer (:5, REQUIRED; :46-49);
  * one ungated shared expert (:65-68) of its own width, with
    `expert_shared_count` written as 2, the ratio the converter writes
    (conversion/flint.py:18-20), which the graph never multiplies by;
  * sigmoid gating, `expert_weights_norm` and an `exp_probs_b` bias
    from the file (:7-10, :51), and `expert_weights_scale` at 2.5, which
    `build_moe_ffn` applies (:8, optional, read);
  * NEOX RoPE (llama-model.cpp's FLINT row) at a base of 50.

`--softmax` writes softmax gating with `expert_weights_norm = false`
and no `exp_probs_b` (`TENSOR_NOT_REQUIRED`, :51), the other branch of
each. `--no-sinks` drops `attn_sinks`, and `--no-rope-pattern` drops
`attention.rope_pattern`; :41 and :14 make each REQUIRED, so libllama
refuses those files, and so does frink.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_flint_fixture.py OUT.gguf \\
        [--softmax | --no-sinks | --no-rope-pattern]
"""

import sys

import numpy as np

import gguf

ARCH = "flint"

N_EMBD = 32
N_HEAD = 4
N_HEAD_KV = 2
HEAD_DIM = 8
N_VOCAB = 48
CTX = 64
SWA_WINDOW = 3
ROPE_BASE = 50.0
ROPE_LINEAR = 2.0
DEAD_ROPE_BASE_SWA = 7.0
RMS_EPS = 1e-5
N_EXPERT = 8
N_EXPERT_USED = 2
FF_DENSE = 24
FF_EXP = 8
FF_SHEXP = 16
N_DENSE_LEAD = 1

IS_SWA = [True, False, True, True]
ROPE = [True, True, False, True]


def main(out_path: str, softmax: bool, no_sinks: bool, no_rope_pattern: bool) -> None:
    n_layer = len(IS_SWA)
    rng = np.random.default_rng(0x538F)

    def rnd(*shape: int, scale: float = 0.25) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    w = gguf.GGUFWriter(out_path, ARCH)
    w.add_name("frink-flint-fixture")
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
    w.add_rope_freq_base_swa(DEAD_ROPE_BASE_SWA)
    w.add_rope_dimension_count(HEAD_DIM)
    w.add_sliding_window(SWA_WINDOW)
    w.add_sliding_window_pattern(IS_SWA)
    if not no_rope_pattern:
        w.add_rope_pattern(ROPE)
    w.add_leading_dense_block_count(N_DENSE_LEAD)
    w.add_expert_count(N_EXPERT)
    w.add_expert_used_count(N_EXPERT_USED)
    w.add_expert_feed_forward_length(FF_EXP)
    w.add_expert_shared_count(FF_SHEXP // FF_EXP)
    w.add_expert_shared_feed_forward_length(FF_SHEXP)
    w.add_expert_weights_norm(not softmax)
    w.add_expert_weights_scale(2.5)
    w.add_expert_gating_func(
        gguf.ExpertGatingFuncType.SOFTMAX if softmax else gguf.ExpertGatingFuncType.SIGMOID
    )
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

    w.add_tensor("token_embd.weight", rnd(N_VOCAB, N_EMBD))

    n_embd_q = N_HEAD * HEAD_DIM
    n_embd_kv = N_HEAD_KV * HEAD_DIM

    for il in range(n_layer):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", rnd(N_EMBD) + 1.0)
        w.add_tensor(p + "attn_q.weight", rnd(n_embd_q, N_EMBD) * 3.0)
        w.add_tensor(p + "attn_k.weight", rnd(n_embd_kv, N_EMBD) * 3.0)
        w.add_tensor(p + "attn_v.weight", rnd(n_embd_kv, N_EMBD) * 3.0)
        w.add_tensor(p + "attn_q_norm.weight", rnd(HEAD_DIM) + 1.5)
        w.add_tensor(p + "attn_k_norm.weight", rnd(HEAD_DIM) + 1.5)
        w.add_tensor(p + "attn_output.weight", rnd(N_EMBD, n_embd_q))
        sinks = rng.uniform(-1.0, 3.0, N_HEAD).astype(np.float32)
        if not no_sinks:
            w.add_tensor(p + "attn_sinks.weight", sinks)

        w.add_tensor(p + "ffn_norm.weight", rnd(N_EMBD) + 1.0)
        if il < N_DENSE_LEAD:
            w.add_tensor(p + "ffn_gate.weight", rnd(FF_DENSE, N_EMBD))
            w.add_tensor(p + "ffn_up.weight", rnd(FF_DENSE, N_EMBD))
            w.add_tensor(p + "ffn_down.weight", rnd(N_EMBD, FF_DENSE))
            continue
        w.add_tensor(p + "ffn_gate_inp.weight", rnd(N_EXPERT, N_EMBD, scale=0.45))
        bias = rng.uniform(-1.0, 1.0, N_EXPERT).astype(np.float32)
        if not softmax:
            w.add_tensor(p + "exp_probs_b.bias", bias)
        w.add_tensor(p + "ffn_gate_exps.weight", rnd(N_EXPERT, FF_EXP, N_EMBD))
        w.add_tensor(p + "ffn_up_exps.weight", rnd(N_EXPERT, FF_EXP, N_EMBD))
        w.add_tensor(p + "ffn_down_exps.weight", rnd(N_EXPERT, N_EMBD, FF_EXP))
        w.add_tensor(p + "ffn_gate_shexp.weight", rnd(FF_SHEXP, N_EMBD))
        w.add_tensor(p + "ffn_up_shexp.weight", rnd(FF_SHEXP, N_EMBD))
        w.add_tensor(p + "ffn_down_shexp.weight", rnd(N_EMBD, FF_SHEXP))

    w.add_tensor("output_norm.weight", rnd(N_EMBD) + 1.0)
    w.add_tensor("output.weight", rnd(N_VOCAB, N_EMBD))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    flags = sys.argv[2:]
    main(
        sys.argv[1] if len(sys.argv) > 1 else "flint-fixture.gguf",
        "--softmax" in flags,
        "--no-sinks" in flags,
        "--no-rope-pattern" in flags,
    )
