#!/usr/bin/env python3
"""Generate the tiny synthetic Raon-1 mini GGUFs used by frink's `raon1`
coverage (`crates/frink-models/tests/raon1_graphs.rs`, `raon1_metal.rs`, and
the oracle's `frink parity` rows).

The keys and the tensors are those `conversion/raon1_mini.py` writes at the
pin, read back by `src/models/raon1-mini.cpp`. Each form the graph can take is
made visible, so a wrong form moves the logits:

  * four residual streams, whose mix is a point of the chart around
    `(I + 1/4) / 2` in the Helmert basis, shrunk so that no weight is negative.
    The answers' weights go up to 1.5;
  * delta attention on layers 0, 1 and 3 that writes with another gate
    (`ssm_rda`) than it erases with; the decay is bounded at -2;
  * latent attention on layers 2 and 4, unrotated, with an epsilon of 0.05 in
    the norms of its latents, where every other norm has 1e-3, and a gate on every
    channel;
  * SiTU with betas that bind, a dense layer, and routed experts beside a
    shared one.

A row is 96 wide with a latent of 64, and a delta head is 32, which ggml-metal
has kernels for: with others, libllama's Metal build runs these layers on the
CPU.

`--open` has three streams, no bound on the decay, no shared expert, no dense
layer, a softmax router and weights as they are, and begins with a latent
layer.

`--q8` stores what the converter stores as Q8_0, and as F16 what it keeps.

Weights are pseudo-random from a fixed seed so the files are byte-stable.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_raon1_fixture.py OUT.gguf [--open | --q8]
"""

import sys

import numpy as np

import gguf

ARCH = gguf.MODEL_ARCH_NAMES[gguf.MODEL_ARCH.RAON1_MINI]
Q8 = gguf.GGMLQuantizationType.Q8_0
N_HEAD = 4
D_CONV = 4
KDA_DIM = 32
KDA_RANK = 24
Q_LORA = 32
KV_LORA = 64
N_NOPE = 32
N_EXPERT = 4
N_EXPERT_USED = 2
N_FF_EXP = 32
N_FF = 64
N_VOCAB = 48
CTX = 1024
# F32 beside every vector.
EXACT = ("ssm_a", "ssm_dt", "exp_probs_b", "norm", "conv1d", "_base", "_scale", "ffn_gate_inp")
HALF = ("hc_", "ssm_f_a", "ssm_f_b", "ssm_beta", "ssm_rda", "attn_kv_a_mqa", "attn_k_b", "attn_v_b")


def main(out_path: str, flags: set) -> None:
    q8 = "--q8" in flags
    free = "--open" in flags
    # 0 delta, 1 latent.
    latent = [1, 0, 1, 1] if free else [0, 0, 1, 0, 1]
    n_embd = 64 if q8 else 32
    k_nope = 32 if q8 else 16
    v_head = 32 if q8 else 12
    k_head = k_nope + N_NOPE
    hc = 3 if free else 4
    n_dense = 0 if free else 1
    n_shared = 0 if free else 2
    # The Q8_0 file's is the first from 0x5301 on for which libllama keeps its
    # answer to the parity prompt when the last bit of every F32 weight moves (64
    # copies): with 0x5240 an activation lay on a rounding tie (#901).
    rng = np.random.default_rng(0x530A if q8 else 0x5241 if free else 0x5240)

    def rnd(*shape: int, s: float = 0.25) -> np.ndarray:
        return (rng.standard_normal(shape) * s).astype(np.float32)

    def near_one(*shape: int) -> np.ndarray:
        return (1.0 + rnd(*shape, s=0.3)).astype(np.float32)

    w = gguf.GGUFWriter(out_path, ARCH)

    def put(name: str, arr: np.ndarray) -> None:
        if q8 and arr.ndim > 1 and not any(k in name for k in EXACT):
            if any(k in name for k in HALF):
                w.add_tensor(name, arr.astype(np.float16))
                return
            if arr.shape[-1] % 32 == 0:
                w.add_tensor(name, gguf.quants.quantize(arr, Q8), raw_dtype=Q8)
                return
        w.add_tensor(name, arr)

    w.add_name("frink-raon1-fixture")
    w.add_block_count(len(latent))
    w.add_context_length(CTX)
    w.add_embedding_length(n_embd)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(latent)
    w.add_layer_norm_rms_eps(1e-3)
    w.add_latent_norm_rms_eps(0.05)
    w.add_vocab_size(N_VOCAB)
    w.add_ssm_conv_kernel(D_CONV)
    w.add_ssm_time_step_rank(KDA_RANK)
    w.add_kda_head_dim(KDA_DIM)
    if not free:
        w.add_kda_gate_lower_bound(-2.0)
    w.add_q_lora_rank(Q_LORA)
    w.add_kv_lora_rank(KV_LORA)
    w.add_rope_dimension_count(N_NOPE)
    w.add_key_length(KV_LORA + N_NOPE)
    w.add_value_length(KV_LORA)
    w.add_key_length_mla(k_head)
    w.add_value_length_mla(v_head)
    w.add_expert_count(N_EXPERT)
    w.add_expert_used_count(N_EXPERT_USED)
    w.add_expert_feed_forward_length(N_FF_EXP)
    w.add_expert_shared_count(n_shared)
    w.add_leading_dense_block_count(n_dense)
    w.add_expert_weights_scale(1.0 if free else 1.7)
    w.add_expert_weights_norm(not free)
    kinds = gguf.ExpertGatingFuncType
    w.add_expert_gating_func(kinds.SOFTMAX if free else kinds.SIGMOID)
    w.add_activation_situ_beta(1.5)
    w.add_activation_situ_linear_beta(0.75)
    w.add_hyper_connection_count(hc)
    w.add_hyper_connection_epsilon(0.05)
    w.add_hyper_connection_magnitude(1.5)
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
    put("output.weight", rnd(N_VOCAB, n_embd, s=0.6))
    mix = 2 * hc + (hc - 1) ** 2
    for i, is_latent in enumerate(latent):
        p = f"blk.{i}."
        put(p + "attn_norm.weight", near_one(n_embd))
        put(p + "ffn_norm.weight", near_one(n_embd))
        for site in ("attn", "ffn"):
            put(p + f"hc_{site}_fn.weight", rnd(mix, hc * n_embd, s=0.1))
            put(p + f"hc_{site}_base.weight", rnd(mix, s=0.3))
            # Of the pre gates, the post gates, the mix, and the logit of its share.
            put(p + f"hc_{site}_scale.weight", np.float32([1.3, 0.8, 0.4, 0.6]) * near_one(4))
        if is_latent:
            put(p + "attn_q_a.weight", rnd(Q_LORA, n_embd, s=0.1))
            put(p + "attn_q_a_norm.weight", near_one(Q_LORA))
            put(p + "attn_q_b.weight", rnd(N_HEAD * k_head, Q_LORA, s=0.5))
            put(p + "attn_kv_a_mqa.weight", rnd(KV_LORA + N_NOPE, n_embd, s=0.1))
            put(p + "attn_kv_a_norm.weight", near_one(KV_LORA))
            put(p + "attn_k_b.weight", rnd(N_HEAD, KV_LORA, k_nope, s=0.3))
            put(p + "attn_v_b.weight", rnd(N_HEAD, v_head, KV_LORA, s=0.3))
            put(p + "attn_gate.weight", rnd(N_HEAD * v_head, n_embd, s=0.5))
            put(p + "attn_output.weight", rnd(n_embd, N_HEAD * v_head))
        else:
            d_inner = N_HEAD * KDA_DIM
            for t in "qkv":
                put(p + f"attn_{t}.weight", rnd(d_inner, n_embd, s=0.5 if t == "v" else 0.02))
                put(p + f"ssm_conv1d_{t}.weight", rnd(1, d_inner, 1, D_CONV, s=0.5))
            put(p + "ssm_f_a.weight", rnd(KDA_RANK, n_embd, s=0.5))
            put(p + "ssm_f_b.weight", rnd(d_inner, KDA_RANK, s=0.3))
            put(p + "ssm_dt.bias", rnd(d_inner, s=0.5))
            put(p + "ssm_a", -(0.2 + rng.random(N_HEAD)).astype(np.float32))
            put(p + "ssm_beta.weight", rnd(N_HEAD, n_embd, s=0.5))
            put(p + "ssm_rda.weight", rnd(N_HEAD, n_embd, s=0.5))
            put(p + "ssm_g.weight", rnd(d_inner, n_embd, s=0.5))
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
        if n_shared:
            shared = n_shared * N_FF_EXP
            put(p + "ffn_gate_shexp.weight", rnd(shared, n_embd, s=0.4))
            put(p + "ffn_down_shexp.weight", rnd(n_embd, shared, s=0.3))
            put(p + "ffn_up_shexp.weight", rnd(shared, n_embd, s=0.4))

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
