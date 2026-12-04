#!/usr/bin/env python3
"""Generate the tiny synthetic `k2-horizon` GGUF for tests/k2_horizon_graphs.rs.

`src/models/k2-horizon.cpp` (llama.cpp ee467158) is GQA with per-head
QK RMS over a plain KV cache, a leading dense prefix and routed layers
after it, and three pieces of its own: a GROUPED RMS norm at every site
(:5-8,121-134), a base-2 softplus attention gate (:85,270-290), and value
experts (MoVA) that route each token's V on the routed layers
(:25-33,76-81,136-207). The fixture is drawn the way
conversion/k2_horizon.py writes a file, with each of those visible in the
logits:

  * `attention.group_norm_groups` 4 over a 32-wide row, the token
    embeddings drawn at a different magnitude per group, so the grouped
    norm is not the whole-row one;
  * the gate on layers 0, 1 and 3 and absent on layer 2 (:85, optional);
  * per-head QK norm weights distinct per head, written flat as
    `{head_dim * n_head}` (:73-74 reshape it);
  * `leading_dense_block_count` 1, then three routed layers with a
    shared expert (`expert_shared_feed_forward_length` written as the
    converter writes it) and `exp_probs_b`;
  * 4 value experts, 2 used, with a router bias (:78, optional), the
    experts' heads at different magnitudes;
  * sigmoid routing (written as the converter writes it: no
    `expert_gating_func` key, :19-21's default), `expert_weights_norm`
    false and `expert_weights_scale` 2.5, shared by the FFN and value
    routers.

`--softmax` writes softmax gating with `expert_weights_norm` true, no
scale and no `output.weight` (the embedding stands in, :56-59).
`--groups 3` writes a group count that does not divide `n_embd`
(:123 asserts it), and `--no-v-exps` drops layer 1's `attn_v_exps`
(:79, flag 0); libllama refuses both files, and so does frink.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_k2_horizon_fixture.py OUT.gguf \\
        [--softmax | --groups 3 | --no-v-exps]
"""

import sys

import numpy as np

import gguf

ARCH = "k2-horizon"

N_EMBD = 32
N_HEAD = 4
N_HEAD_KV = 2
HEAD_DIM = 8
N_VOCAB = 48
CTX = 64
ROPE_BASE = 100.0
RMS_EPS = 1e-5
N_LAYER = 4
N_DENSE = 1
N_FF = 16
N_EXPERT = 8
N_EXPERT_USED = 2
FF_EXP = 8
N_SHARED = 1
N_VALUE_EXPERT = 4
N_VALUE_EXPERT_USED = 2
GROUPS = 4

GATED = [True, True, False, True]


def main(out_path: str, softmax: bool, groups: int, no_v_exps: bool) -> None:
    rng = np.random.default_rng(0x2C41)

    def rnd(*shape: int, scale: float = 0.25) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    w = gguf.GGUFWriter(out_path, ARCH)
    w.add_name("frink-k2-horizon-fixture")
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
    w.add_group_norm_groups(groups)
    w.add_expert_count(N_EXPERT)
    w.add_expert_used_count(N_EXPERT_USED)
    w.add_expert_feed_forward_length(FF_EXP)
    w.add_leading_dense_block_count(N_DENSE)
    w.add_moe_every_n_layers(1)
    w.add_expert_shared_count(N_SHARED)
    w.add_expert_shared_feed_forward_length(FF_EXP * N_SHARED)
    if softmax:
        w.add_expert_gating_func(gguf.ExpertGatingFuncType.SOFTMAX)
        w.add_expert_weights_norm(True)
    else:
        w.add_expert_weights_norm(False)
        w.add_expert_weights_scale(2.5)
    w.add_attention_value_expert_count(N_VALUE_EXPERT)
    w.add_attention_value_expert_used_count(N_VALUE_EXPERT_USED)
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

    # Each norm group of the embedding at its own magnitude, so a norm
    # over the whole row answers differently from one per group.
    group_scale = np.repeat(np.array([0.5, 1.0, 2.0, 0.7], dtype=np.float32), N_EMBD // 4)
    w.add_tensor("token_embd.weight", rnd(N_VOCAB, N_EMBD, scale=1.0) * group_scale)

    n_embd_q = N_HEAD * HEAD_DIM
    n_embd_kv = N_HEAD_KV * HEAD_DIM
    # Each V head at its own magnitude, so the experts' rows differ in
    # scale head by head.
    v_head_scale = np.repeat(np.array([0.5, 2.0], dtype=np.float32), HEAD_DIM)[:, None]

    for il in range(N_LAYER):
        p = f"blk.{il}."
        routed = il >= N_DENSE
        w.add_tensor(p + "attn_norm.weight", rnd(N_EMBD) + 1.0)
        w.add_tensor(p + "attn_q.weight", rnd(n_embd_q, N_EMBD))
        w.add_tensor(p + "attn_k.weight", rnd(n_embd_kv, N_EMBD))
        w.add_tensor(p + "attn_q_norm.weight", rnd(N_HEAD * HEAD_DIM, scale=0.4) + 1.0)
        w.add_tensor(p + "attn_k_norm.weight", rnd(N_HEAD_KV * HEAD_DIM, scale=0.4) + 1.0)
        if routed:
            w.add_tensor(p + "attn_v_gate.weight", rnd(N_VALUE_EXPERT, N_EMBD, scale=0.5))
            w.add_tensor(p + "attn_v_gate.bias", rnd(N_VALUE_EXPERT, scale=0.5))
            if not (no_v_exps and il == N_DENSE):
                exps = rnd(N_VALUE_EXPERT, n_embd_kv, N_EMBD, scale=0.4) * v_head_scale
                w.add_tensor(p + "attn_v_exps.weight", exps)
        else:
            w.add_tensor(p + "attn_v.weight", rnd(n_embd_kv, N_EMBD) * v_head_scale)
        w.add_tensor(p + "attn_output.weight", rnd(N_EMBD, n_embd_q))
        if GATED[il]:
            w.add_tensor(p + "attn_gate.weight", rnd(n_embd_q, N_EMBD, scale=0.4))

        w.add_tensor(p + "ffn_norm.weight", rnd(N_EMBD) + 1.0)
        if routed:
            w.add_tensor(p + "ffn_gate_inp.weight", rnd(N_EXPERT, N_EMBD, scale=0.6))
            w.add_tensor(p + "exp_probs_b.bias", rnd(N_EXPERT, scale=0.5))
            w.add_tensor(p + "ffn_gate_exps.weight", rnd(N_EXPERT, FF_EXP, N_EMBD))
            w.add_tensor(p + "ffn_up_exps.weight", rnd(N_EXPERT, FF_EXP, N_EMBD))
            w.add_tensor(p + "ffn_down_exps.weight", rnd(N_EXPERT, N_EMBD, FF_EXP))
            n_ff_sh = FF_EXP * N_SHARED
            w.add_tensor(p + "ffn_gate_shexp.weight", rnd(n_ff_sh, N_EMBD))
            w.add_tensor(p + "ffn_up_shexp.weight", rnd(n_ff_sh, N_EMBD))
            w.add_tensor(p + "ffn_down_shexp.weight", rnd(N_EMBD, n_ff_sh))
        else:
            w.add_tensor(p + "ffn_gate.weight", rnd(N_FF, N_EMBD))
            w.add_tensor(p + "ffn_up.weight", rnd(N_FF, N_EMBD))
            w.add_tensor(p + "ffn_down.weight", rnd(N_EMBD, N_FF))

    w.add_tensor("output_norm.weight", rnd(N_EMBD) + 1.0)
    if not softmax:
        w.add_tensor("output.weight", rnd(N_VOCAB, N_EMBD, scale=0.25))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    flags = sys.argv[2:]
    main(
        sys.argv[1] if len(sys.argv) > 1 else "k2-horizon-fixture.gguf",
        "--softmax" in flags,
        int(flags[flags.index("--groups") + 1]) if "--groups" in flags else GROUPS,
        "--no-v-exps" in flags,
    )
