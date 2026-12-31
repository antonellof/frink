#!/usr/bin/env python3
"""Generate the tiny synthetic Xing 4.0 GGUFs used by frink's `xing4_0`
coverage (`crates/frink-models/tests/xing4_0_graphs.rs`, `xing4_0_metal.rs`,
and the oracle's `frink parity` rows).

The keys and the tensors are those `conversion/xing.py` writes at the pin,
read back by `src/models/xing4-0.cpp`. Each form the graph can take is made
visible, so a wrong form moves the logits:

  * four residual streams under two Sinkhorn iterations, few enough that rows
    and columns of the mix do not both sum to one, so a mix read with its
    indices changed over is another;
  * an epsilon of 0.05, which `deepseek4` adds to a pre gate and this graph
    does not;
  * in one site, logits of the mix of 45 and 38 for one stream: a clamp at 30,
    which llama.cpp's other graph has, makes them equal;
  * latent attention rotated under YaRN by 4, with a magnitude in the softmax;
  * a dense layer, and routed experts beside a shared one.

`--tied` has no `output`, no `expert_gating_func` (a softmax), no
`exp_probs_b`, no dense layer, no YaRN and three iterations, and a draft block
after its layers.

`--q8` stores as Q8_0 what the converter does, the streams' matrices too.

A row is 96 wide with a latent of 64, which ggml-metal has kernels for.

Weights are pseudo-random from a fixed seed so the files are byte-stable.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_xing4_0_fixture.py OUT.gguf [--tied | --q8]
"""

import sys

import numpy as np

import gguf

ARCH = gguf.MODEL_ARCH_NAMES[gguf.MODEL_ARCH.XING4_0]
Q8 = gguf.GGMLQuantizationType.Q8_0
N_HEAD = 4
Q_LORA = 32
KV_LORA = 64
N_ROT = 32
HC = 4
MIX = (2 + HC) * HC
N_EXPERT = 4
N_EXPERT_USED = 2
N_FF_EXP = 32
N_FF = 64
N_SHARED = 2
N_VOCAB = 48
CTX = 1024
# F32 beside every vector.
EXACT = ("exp_probs_b", "norm", "_base", "_scale", "ffn_gate_inp")
# Chosen by libllama alone (ADR 0009, "One golden for every host"): the first from 0x5400 on
# whose file it answers alike when the last bit of every F32 weight moves, over 64 copies.
SEEDS = {"": 0x5406, "--tied": 0x5401, "--q8": 0x58F5}


def main(out_path: str, flag: str) -> None:
    q8 = flag == "--q8"
    tied = flag == "--tied"
    n_layer = 3 if tied else 4
    n_dense = 0 if tied else 1
    n_draft = 1 if tied else 0
    n_embd = 64 if q8 else 32
    k_nope = 32 if q8 else 16
    v_head = 32 if q8 else 12
    k_head = k_nope + N_ROT
    rng = np.random.default_rng(SEEDS[flag])

    def rnd(*shape: int, s: float = 0.25) -> np.ndarray:
        return (rng.standard_normal(shape) * s).astype(np.float32)

    def near_one(*shape: int) -> np.ndarray:
        return (1.0 + rnd(*shape, s=0.3)).astype(np.float32)

    w = gguf.GGUFWriter(out_path, ARCH)

    def put(name: str, arr: np.ndarray) -> None:
        if q8 and arr.ndim > 1 and not any(k in name for k in EXACT):
            w.add_tensor(name, gguf.quants.quantize(arr, Q8), raw_dtype=Q8)
        else:
            w.add_tensor(name, arr)

    w.add_name("frink-xing4_0-fixture")
    w.add_block_count(n_layer + n_draft)
    w.add_context_length(CTX)
    w.add_embedding_length(n_embd)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(1)
    w.add_layer_norm_rms_eps(1e-3)
    w.add_rope_freq_base(10000.0)
    if not tied:
        w.add_rope_scaling_type(gguf.RopeScalingType.YARN)
        w.add_rope_scaling_factor(4.0)
        w.add_rope_scaling_orig_ctx_len(128)
        w.add_rope_scaling_yarn_log_mul(0.1 * 0.7)
    w.add_leading_dense_block_count(n_dense)
    w.add_vocab_size(N_VOCAB)
    w.add_q_lora_rank(Q_LORA)
    w.add_kv_lora_rank(KV_LORA)
    w.add_key_length(KV_LORA + N_ROT)
    w.add_value_length(KV_LORA)
    w.add_key_length_mla(k_head)
    w.add_value_length_mla(v_head)
    w.add_expert_feed_forward_length(N_FF_EXP)
    w.add_expert_count(N_EXPERT)
    w.add_expert_used_count(N_EXPERT_USED)
    w.add_expert_shared_count(N_SHARED)
    w.add_expert_weights_scale(1.7)
    if not tied:
        w.add_expert_weights_norm(True)
        w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
    w.add_rope_dimension_count(N_ROT)
    if n_draft:
        w.add_nextn_predict_layers(n_draft)
    w.add_hyper_connection_count(HC)
    w.add_hyper_connection_sinkhorn_iterations(3 if tied else 2)
    w.add_hyper_connection_epsilon(0.05)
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
    if not tied:
        put("output.weight", rnd(N_VOCAB, n_embd, s=0.6))
    for i in range(n_layer + n_draft):
        p = f"blk.{i}."
        put(p + "attn_norm.weight", near_one(n_embd))
        put(p + "ffn_norm.weight", near_one(n_embd))
        for site in ("attn", "ffn") if i < n_layer else ():
            base = rnd(MIX, s=0.5)
            if (i, site) == (1, "ffn"):
                base[2 * HC : 3 * HC] = [38.0, -3.0, 45.0, 1.0]
            put(p + f"hc_{site}_fn.weight", rnd(MIX, HC * n_embd, s=0.1))
            put(p + f"hc_{site}_base.weight", base)
            # Of the pre gates, the post gates and the mix.
            put(p + f"hc_{site}_scale.weight", np.float32([1.3, 0.8, 1.6]) * near_one(3))
        put(p + "attn_q_a.weight", rnd(Q_LORA, n_embd, s=0.1))
        put(p + "attn_q_a_norm.weight", near_one(Q_LORA))
        put(p + "attn_q_b.weight", rnd(N_HEAD * k_head, Q_LORA, s=0.5))
        put(p + "attn_kv_a_mqa.weight", rnd(KV_LORA + N_ROT, n_embd, s=0.2))
        put(p + "attn_kv_a_norm.weight", near_one(KV_LORA))
        put(p + "attn_k_b.weight", rnd(N_HEAD, KV_LORA, k_nope, s=0.3))
        put(p + "attn_v_b.weight", rnd(N_HEAD, v_head, KV_LORA, s=0.3))
        put(p + "attn_output.weight", rnd(n_embd, N_HEAD * v_head))
        if i < n_dense:
            put(p + "ffn_gate.weight", rnd(N_FF, n_embd, s=0.4))
            put(p + "ffn_down.weight", rnd(n_embd, N_FF, s=0.3))
            put(p + "ffn_up.weight", rnd(N_FF, n_embd, s=0.4))
        else:
            put(p + "ffn_gate_inp.weight", rnd(N_EXPERT, n_embd, s=0.5))
            if not tied:
                put(p + "exp_probs_b.bias", rnd(N_EXPERT, s=0.2))
            put(p + "ffn_gate_exps.weight", rnd(N_EXPERT, N_FF_EXP, n_embd, s=0.4))
            put(p + "ffn_down_exps.weight", rnd(N_EXPERT, n_embd, N_FF_EXP, s=0.4))
            put(p + "ffn_up_exps.weight", rnd(N_EXPERT, N_FF_EXP, n_embd, s=0.4))
            shared = N_SHARED * N_FF_EXP
            put(p + "ffn_gate_shexp.weight", rnd(shared, n_embd, s=0.4))
            put(p + "ffn_down_shexp.weight", rnd(n_embd, shared, s=0.3))
            put(p + "ffn_up_shexp.weight", rnd(shared, n_embd, s=0.4))
        if i >= n_layer:
            put(p + "nextn.eh_proj.weight", rnd(n_embd, 2 * n_embd))
            put(p + "nextn.enorm.weight", near_one(n_embd))
            put(p + "nextn.hnorm.weight", near_one(n_embd))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    args = sys.argv[1:]
    flags = [a for a in args if a.startswith("--")]
    paths = [a for a in args if not a.startswith("--")]
    if len(paths) != 1 or len(flags) > 1 or not set(flags) <= set(SEEDS):
        sys.exit(__doc__)
    main(paths[0], flags[0] if flags else "")
