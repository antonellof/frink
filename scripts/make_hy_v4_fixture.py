#!/usr/bin/env python3
"""Generate the tiny synthetic Hy4 GGUFs used by frink's `hy_v4` coverage
(`crates/frink-models/tests/hy_v4_graphs.rs`, `hy_v4_metal.rs`, and the
oracle's `frink parity` rows).

The keys and the tensors are those `conversion/hy_v4.py` writes at the pin,
read back by `src/models/hy-v4.cpp`. Each form the graph can take is made
visible, so a wrong form moves the logits:

  * three residual streams that never mix, where the other graphs have four,
    under an epsilon of 0.05 on every gate and a magnitude of 1.7;
  * a sum of the streams by learned weights at the end, not their mean;
  * attention sinks as large as the scores;
  * an indexer that keeps 4 positions, its key 128 wide with the last 32
    channels rotated, on layers 0 and 2 of 5, whose choice the others read;
  * a clamp of the routed experts that binds and differs by layer, one layer
    without it, and a tighter `swiglu_clamp_shexp` that the graph never reads;
  * a dense layer, and routed experts beside a shared one.

`--full` has no indexer, five streams, a softmax router without `exp_probs_b`
whose weights are normalised, no clamp and no dense layer.

`--q8` stores as Q8_0 what the converter does: the streams' matrices, the
indexer's `proj` and every vector stay F32.

A row is 96 wide with a latent of 64, which ggml-metal has kernels for.

Weights are pseudo-random from a fixed seed so the files are byte-stable.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_hy_v4_fixture.py OUT.gguf [--full | --q8]
"""

import sys

import numpy as np

import gguf

ARCH = gguf.MODEL_ARCH_NAMES[gguf.MODEL_ARCH.HY_V4]
Q8 = gguf.GGMLQuantizationType.Q8_0
N_HEAD = 4
Q_LORA = 32
KV_LORA = 64
N_ROT = 32
# So many that no two keys tie at the cut: a key that every head scores below zero
# scores exactly 0, and ggml leaves the order of ties open (ADR 0009, #660).
N_INDEX_HEAD = 16
INDEX_KEY = 128
TOP_K = 4
N_EXPERT = 4
N_EXPERT_USED = 2
N_FF_EXP = 32
N_FF = 64
N_SHARED = 2
N_VOCAB = 48
CTX = 1024
# F32 beside every vector.
EXACT = ("exp_probs_b", "norm", "hc_", "sinks", "ffn_gate_inp", "indexer.proj")
# Chosen by libllama alone (ADR 0009, "One golden for every host"): the first from 0x5600 on
# whose file it answers alike when the last bit of every F32 weight moves, over 64 copies.
SEEDS = {"": 0x5600, "--full": 0x5600, "--q8": 0x562B}


def main(out_path: str, flag: str) -> None:
    q8 = flag == "--q8"
    full = flag == "--full"
    own = [] if full else [1, 0, 1, 0, 0]
    n_layer = 3 if full else 5
    n_dense = 0 if full else 1
    hc = 5 if full else 3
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

    w.add_name("frink-hy_v4-fixture")
    w.add_block_count(n_layer)
    w.add_context_length(CTX)
    w.add_embedding_length(n_embd)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(1)
    w.add_layer_norm_rms_eps(1e-3)
    w.add_rope_freq_base(10000.0)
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
    w.add_expert_weights_norm(full)
    w.add_expert_gating_func(
        gguf.ExpertGatingFuncType.SOFTMAX if full else gguf.ExpertGatingFuncType.SIGMOID)
    if not full:
        w.add_swiglu_clamp_exp([0.3, 0.3, 0.0, 0.5, 0.2])
        w.add_swiglu_clamp_shexp([0.1] * n_layer)
    w.add_rope_dimension_count(N_ROT)
    w.add_hyper_connection_count(hc)
    w.add_hyper_connection_epsilon(0.05)
    w.add_hyper_connection_magnitude(1.7)
    if own:
        w.add_indexer_head_count(N_INDEX_HEAD)
        w.add_indexer_key_length(INDEX_KEY)
        w.add_indexer_top_k(TOP_K)
        w.add_indexer_types([bool(o) for o in own])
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
    put("output_hc_fn.weight", rnd(hc, hc * n_embd, s=0.1))
    put("output_hc_base.weight", rnd(hc, s=1.0))
    put("output_hc_scale.weight", np.float32([1.4]))
    for i in range(n_layer):
        p = f"blk.{i}."
        put(p + "attn_norm.weight", near_one(n_embd))
        put(p + "ffn_norm.weight", near_one(n_embd))
        for site in ("attn", "ffn"):
            put(p + f"hc_{site}_fn.weight", rnd(2 * hc, hc * n_embd, s=0.1))
            put(p + f"hc_{site}_base.weight", rnd(2 * hc, s=0.8))
            # Of the pre gates and of the post gates.
            put(p + f"hc_{site}_scale.weight", np.float32([1.3, 0.8]) * near_one(2))
        put(p + "attn_sinks.weight", rnd(N_HEAD, s=1.5))
        put(p + "attn_q_a.weight", rnd(Q_LORA, n_embd, s=0.1))
        put(p + "attn_q_a_norm.weight", near_one(Q_LORA))
        put(p + "attn_q_b.weight", rnd(N_HEAD * k_head, Q_LORA, s=0.5))
        put(p + "attn_kv_a_mqa.weight", rnd(KV_LORA + N_ROT, n_embd, s=0.2))
        put(p + "attn_kv_a_norm.weight", near_one(KV_LORA))
        put(p + "attn_k_b.weight", rnd(N_HEAD, KV_LORA, k_nope, s=0.3))
        put(p + "attn_v_b.weight", rnd(N_HEAD, v_head, KV_LORA, s=0.3))
        put(p + "attn_gate.weight", rnd(N_HEAD * v_head, n_embd, s=0.4))
        put(p + "attn_output.weight", rnd(n_embd, N_HEAD * v_head, s=0.5))
        if own and own[i]:
            put(p + "indexer.attn_q_b.weight", rnd(N_INDEX_HEAD * INDEX_KEY, Q_LORA, s=0.3))
            put(p + "indexer.attn_k.weight", rnd(INDEX_KEY, n_embd, s=0.3))
            put(p + "indexer.k_norm.weight", near_one(INDEX_KEY))
            put(p + "indexer.k_norm.bias", rnd(INDEX_KEY))
            put(p + "indexer.proj.weight", rnd(N_INDEX_HEAD, n_embd, s=0.5))
        if i < n_dense:
            put(p + "ffn_gate.weight", rnd(N_FF, n_embd, s=0.4))
            put(p + "ffn_down.weight", rnd(n_embd, N_FF, s=0.3))
            put(p + "ffn_up.weight", rnd(N_FF, n_embd, s=0.4))
        else:
            put(p + "ffn_gate_inp.weight", rnd(N_EXPERT, n_embd, s=0.5))
            if not full:
                put(p + "exp_probs_b.bias", rnd(N_EXPERT, s=0.2))
            put(p + "ffn_gate_exps.weight", rnd(N_EXPERT, N_FF_EXP, n_embd, s=0.4))
            put(p + "ffn_down_exps.weight", rnd(N_EXPERT, n_embd, N_FF_EXP, s=0.4))
            put(p + "ffn_up_exps.weight", rnd(N_EXPERT, N_FF_EXP, n_embd, s=0.4))
            shared = N_SHARED * N_FF_EXP
            put(p + "ffn_gate_shexp.weight", rnd(shared, n_embd, s=0.4))
            put(p + "ffn_down_shexp.weight", rnd(n_embd, shared, s=0.3))
            put(p + "ffn_up_shexp.weight", rnd(shared, n_embd, s=0.4))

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
