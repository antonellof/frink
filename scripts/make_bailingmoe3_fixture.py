#!/usr/bin/env python3
"""Generate the tiny synthetic Ling 3.0 GGUFs used by frink's `bailingmoe3`
coverage (`crates/frink-models/tests/bailingmoe3_graphs.rs`,
`bailingmoe3_metal.rs`, and the oracle's `frink parity` rows).

The keys and the tensors are those `conversion/bailingmoe3.py` writes at the
pin, read back by `src/models/bailingmoe3.cpp`. Each form the graph can take
is made visible, so a wrong form moves the logits:

  * delta attention on layers 0, 1 and 3, whose decay gate and output gate are
    one matrix each. `ssm_a` is stored positive, where Kimi's files have it
    negative, in the converter's shape `[1, heads]`; the decay is bounded at -2;
  * latent attention on layers 2 and 4, its queries out of a latent of their
    own, the last 32 channels of a head and of a row rotated with a base of 100
    so that six positions tell, and a sigmoid for every head of its answer;
  * a dense layer, then routed experts beside a shared one whose width is a key
    of its own and no multiple of an expert's;
  * SwiGLU limits that bind, another on every layer, those of the experts
    apart from those of the shared one, which the dense layer reads too, and 0
    for none.

A row is 96 wide with a latent of 64, and a delta head is 32, which ggml-metal
has kernels for: with others, libllama's Metal build runs these layers on the
CPU.

`--open` leaves out what a file may: the query latent, the limits, the shared
expert's width (it is two experts wide), the weights' norm and scale, the
output matrix and `kda.safe_gate`. It starts with a latent layer, has no dense
one and routes by a softmax. After the trunk it has an MTP block, which a plain
run does not read.

`--q8` stores the projections and experts as Q8_0.

Weights are pseudo-random from a fixed seed so the files are byte-stable.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_bailingmoe3_fixture.py OUT.gguf [--open | --q8]
"""

import sys

import numpy as np

import gguf

ARCH = "bailingmoe3"
Q8 = gguf.GGMLQuantizationType.Q8_0
N_HEAD = 4
D_CONV = 4
KDA_DIM = 32
Q_LORA = 32
KV_LORA = 64
N_ROT = 32
N_EXPERT = 4
N_EXPERT_USED = 2
N_FF_EXP = 32
N_FF = 64
N_VOCAB = 48
CTX = 1024
# Stored exact beside the norms and the convolutions.
EXACT = ("ssm_a", "ssm_dt", "exp_probs_b", "norm", "conv1d")
EXPERT_LIMITS = [0.0, 0.5, 0.0, 0.3, 0.4]
SHARED_LIMITS = [0.6, 0.35, 0.5, 0.0, 0.25]


def main(out_path: str, flags: set) -> None:
    q8 = "--q8" in flags
    free = "--open" in flags
    # 0 linear, 1 latent.
    latent = [1, 0, 1, 1] if free else [0, 0, 1, 0, 1]
    n_trunk = len(latent)
    n_mtp = 1 if free else 0
    latent += [1] * n_mtp
    n_embd = 64 if q8 else 32
    k_nope = 32 if q8 else 16
    v_head = 32 if q8 else 12
    k_head = k_nope + N_ROT
    n_dense = 0 if free else 1
    n_shared = 2 if free else 1
    shared = n_shared * N_FF_EXP if free else 64 if q8 else 48
    rng = np.random.default_rng(0x424D if free else 0x424C)

    def rnd(*shape: int, s: float = 0.25) -> np.ndarray:
        return (rng.standard_normal(shape) * s).astype(np.float32)

    def near_one(*shape: int) -> np.ndarray:
        return (1.0 + rnd(*shape, s=0.3)).astype(np.float32)

    w = gguf.GGUFWriter(out_path, ARCH)

    def put(name: str, arr: np.ndarray) -> None:
        exact = any(k in name for k in EXACT)
        if q8 and arr.ndim > 1 and arr.shape[-1] % 32 == 0 and not exact:
            w.add_tensor(name, gguf.quants.quantize(arr, Q8), raw_dtype=Q8)
        else:
            w.add_tensor(name, arr)

    w.add_name("frink-bailingmoe3-fixture")
    w.add_block_count(len(latent))
    w.add_context_length(CTX)
    w.add_embedding_length(n_embd)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(latent)
    w.add_layer_norm_rms_eps(1e-3)
    w.add_rope_freq_base(100.0)
    w.add_vocab_size(N_VOCAB)
    w.add_ssm_conv_kernel(D_CONV)
    w.add_kda_head_dim(KDA_DIM)
    w.add_kda_gate_lower_bound(-2.0)
    if not free:
        w.add_kda_safe_gate(True)
        w.add_q_lora_rank(Q_LORA)
        w.add_expert_shared_feed_forward_length(shared)
        w.add_expert_weights_scale(1.7)
        w.add_swiglu_clamp_exp(EXPERT_LIMITS)
        w.add_swiglu_clamp_shexp(SHARED_LIMITS)
    else:
        w.add_nextn_predict_layers(n_mtp)
    w.add_expert_weights_norm(not free)
    w.add_kv_lora_rank(KV_LORA)
    w.add_rope_dimension_count(N_ROT)
    w.add_key_length(KV_LORA + N_ROT)
    w.add_key_length_mla(k_head)
    w.add_value_length_mla(v_head)
    w.add_expert_count(N_EXPERT)
    w.add_expert_used_count(N_EXPERT_USED)
    w.add_expert_feed_forward_length(N_FF_EXP)
    w.add_expert_shared_count(n_shared)
    w.add_leading_dense_block_count(n_dense)
    kinds = gguf.ExpertGatingFuncType
    w.add_expert_gating_func(kinds.SOFTMAX if free else kinds.SIGMOID)
    w.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0 if q8 else gguf.LlamaFileType.ALL_F32)

    w.add_tokenizer_model("llama")
    w.add_token_list(["<unk>", "<s>", "</s>"] + [f"tok{i}" for i in range(3, N_VOCAB)])
    w.add_token_scores([0.0] * N_VOCAB)
    w.add_token_types([
        int(gguf.TokenType.CONTROL if i < 3 else gguf.TokenType.NORMAL) for i in range(N_VOCAB)
    ])
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)
    w.add_add_bos_token(False)
    w.add_add_eos_token(False)

    # numpy shapes are ggml's `ne` reversed.
    put("token_embd.weight", rnd(N_VOCAB, n_embd, s=1.0))
    put("output_norm.weight", near_one(n_embd))
    if not free:
        put("output.weight", rnd(N_VOCAB, n_embd, s=0.6))

    for i in range(len(latent)):
        p = f"blk.{i}."
        put(p + "attn_norm.weight", near_one(n_embd))
        put(p + "ffn_norm.weight", near_one(n_embd))
        if latent[i]:
            if free:
                put(p + "attn_q.weight", rnd(N_HEAD * k_head, n_embd, s=0.5))
            else:
                put(p + "attn_q_a.weight", rnd(Q_LORA, n_embd, s=0.5))
                put(p + "attn_q_a_norm.weight", near_one(Q_LORA))
                put(p + "attn_q_b.weight", rnd(N_HEAD * k_head, Q_LORA, s=0.5))
            put(p + "attn_kv_a_mqa.weight", rnd(KV_LORA + N_ROT, n_embd, s=0.4))
            put(p + "attn_kv_a_norm.weight", near_one(KV_LORA))
            put(p + "attn_k_b.weight", rnd(N_HEAD, KV_LORA, k_nope, s=0.3))
            put(p + "attn_v_b.weight", rnd(N_HEAD, v_head, KV_LORA, s=0.3))
            put(p + "attn_gate.weight", rnd(N_HEAD, n_embd, s=0.5))
            put(p + "attn_output.weight", rnd(n_embd, N_HEAD * v_head))
        else:
            d_inner = N_HEAD * KDA_DIM
            for t in "qkv":
                put(p + f"attn_{t}.weight", rnd(d_inner, n_embd, s=0.5 if t == "v" else 0.02))
                put(p + f"ssm_conv1d_{t}.weight", rnd(1, d_inner, 1, D_CONV, s=0.5))
            put(p + "ssm_f_a.weight", rnd(d_inner, n_embd, s=0.4))
            put(p + "ssm_dt.bias", rnd(d_inner, s=0.5))
            put(p + "ssm_a", (0.2 + rng.random((N_HEAD, 1))).astype(np.float32))
            put(p + "ssm_beta.weight", rnd(N_HEAD, n_embd, s=0.5))
            put(p + "ssm_g_a.weight", rnd(d_inner, n_embd, s=0.5))
            put(p + "ssm_norm.weight", near_one(KDA_DIM))
            put(p + "attn_output.weight", rnd(n_embd, d_inner))
        if i < n_dense:
            put(p + "ffn_gate.weight", rnd(N_FF, n_embd, s=0.4))
            put(p + "ffn_down.weight", rnd(n_embd, N_FF, s=0.3))
            put(p + "ffn_up.weight", rnd(N_FF, n_embd, s=0.4))
            continue
        put(p + "ffn_gate_inp.weight", rnd(N_EXPERT, n_embd, s=0.5))
        put(p + "exp_probs_b.bias", rnd(N_EXPERT, s=0.2))
        put(p + "ffn_gate_exps.weight", rnd(N_EXPERT, N_FF_EXP, n_embd, s=0.4))
        put(p + "ffn_down_exps.weight", rnd(N_EXPERT, n_embd, N_FF_EXP, s=0.4))
        put(p + "ffn_up_exps.weight", rnd(N_EXPERT, N_FF_EXP, n_embd, s=0.4))
        put(p + "ffn_gate_shexp.weight", rnd(shared, n_embd, s=0.4))
        put(p + "ffn_down_shexp.weight", rnd(n_embd, shared, s=0.3))
        put(p + "ffn_up_shexp.weight", rnd(shared, n_embd, s=0.4))
        if i >= n_trunk:
            put(p + "nextn.eh_proj.weight", rnd(n_embd, 2 * n_embd))
            for name in ("nextn.enorm", "nextn.hnorm", "layer_output_norm"):
                put(p + name + ".weight", near_one(n_embd))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    args = sys.argv[1:]
    flags = {a for a in args if a.startswith("--")}
    paths = [a for a in args if not a.startswith("--")]
    if len(paths) != 1 or flags - {"--open", "--q8"} or len(flags) > 1:
        sys.exit(__doc__)
    main(paths[0], flags)
