#!/usr/bin/env python3
"""Generate the tiny synthetic GLM-5.3-Flash GGUFs used by frink's
`glm5-next` coverage (`crates/frink-models/tests/glm5_next_graphs.rs` and the
oracle's `frink parity` rows).

`src/models/glm5-next.cpp` at the pin. Each form the graph can take is made
visible, so a wrong form moves the logits:

  * linear layers (0, 1, 3 and 6) whose decay differs from key channel to key
    channel, under a lower bound, with a convolution of its own for each of
    Q, K and V;
  * latent attention on layers 2, 4 and 5: 2 and 5 choose 2 blocks of 4
    positions (`attention.indexer.top_k` 8), so the choice binds from the
    12th token on, and 4 has no indexer and reads what 2 chose, a linear layer
    between them. 16 indexer heads of both signs, so that no two blocks tie at
    a score of 0 where the choice is cut (ADR 0009). The widths of a query
    head, a value head and the latent all differ;
  * two dense layers, then routed experts beside a shared one two wide, with
    clamps that bind and differ between the routed and the other
    feed-forwards and from layer to layer. Not tighter: limits under 1 made
    libllama's own answer move by 3e-4 with where a batch is cut.

`--open` has no lower bound (the softplus decay), no clamps, no dense layer,
blocks of 3, an indexer on every latent layer, normed expert weights and no
weights scale.

`--dense` has no experts at all.

`--q8` stores the projections and experts as Q8_0.

`--mtp` appends an MTP block, which the text graph does not run, to the plain
file: the same tokens as without it.

Weights are pseudo-random from a fixed seed so the files are byte-stable.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_glm5_next_fixture.py OUT.gguf [--open | --dense | --q8 | --mtp]
"""

import sys

import numpy as np

import gguf

ARCH = "glm5-next"
Q8 = gguf.GGMLQuantizationType.Q8_0
HC = 4
HC_MIX = (2 + HC) * HC
N_HEAD = 4
D_CONV = 4
IDX_HEADS = 16
IDX_DIM = 32
N_EXPERT = 4
N_EXPERT_USED = 2
N_SHARED = 2
N_FF_EXP = 32
N_FF = 96
N_VOCAB = 48
CTX = 1024
# 0 linear, 1 latent.
LATENT = [0, 0, 1, 0, 1, 1, 0]
FULL_INDEXER = [True, True, True, True, False, True, True]
# What the converter keeps exact (`tensor_force_quant`), and the norms.
EXACT = ("hc_attn_", "hc_ffn_", "indexer_compressor_", "ssm_a", "ssm_dt", "exp_probs_b",
         "norm", "conv1d")


def main(out_path: str, flags: set) -> None:
    q8 = "--q8" in flags
    free = "--open" in flags
    dense = "--dense" in flags
    mtp = "--mtp" in flags
    n_embd = 64 if q8 else 32
    kda_dim = 32 if q8 else 16
    q_lora = 32 if q8 else 20
    kv_lora = 64 if q8 else 24
    k_head = 32 if q8 else 8
    v_head = 32 if q8 else 12
    kpool, top_k = (3, 6) if free else (4, 8)
    n_layer = len(LATENT)
    n_all = n_layer + int(mtp)
    n_dense = n_layer if dense else 0 if free else 2
    # The MTP block is written last, so the trunk is drawn the same.
    rng = np.random.default_rng(0x613)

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

    w.add_name("frink-glm5-next-fixture")
    w.add_block_count(n_all)
    if mtp:
        w.add_nextn_predict_layers(1)
    w.add_context_length(CTX)
    w.add_embedding_length(n_embd)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(LATENT + [1] * int(mtp))
    w.add_layer_norm_rms_eps(1e-6)
    w.add_layer_norm_eps(1e-6)
    w.add_ssm_conv_kernel(D_CONV)
    w.add_kda_head_dim(kda_dim)
    if not free:
        w.add_kda_gate_lower_bound(-3.0)
    w.add_q_lora_rank(q_lora)
    w.add_kv_lora_rank(kv_lora)
    w.add_rope_dimension_count(0)
    w.add_key_length(kv_lora)
    w.add_value_length(kv_lora)
    w.add_key_length_mla(k_head)
    w.add_value_length_mla(v_head)
    w.add_indexer_head_count(IDX_HEADS)
    w.add_indexer_key_length(IDX_DIM)
    w.add_indexer_top_k(top_k)
    w.add_indexer_kpool(kpool)
    if not free:
        w.add_indexer_kpool_select_tail(True)
        w.add_indexer_types(FULL_INDEXER)
    w.add_hyper_connection_count(HC)
    w.add_hyper_connection_sinkhorn_iterations(3)
    w.add_hyper_connection_epsilon(1e-6)
    w.add_leading_dense_block_count(n_dense)
    w.add_expert_feed_forward_length(N_FF_EXP)
    w.add_expert_shared_count(N_SHARED)
    if not dense:
        w.add_expert_count(N_EXPERT)
        w.add_expert_used_count(N_EXPERT_USED)
        w.add_expert_weights_norm(free)
        if not free:
            w.add_expert_weights_scale(1.7)
    if not free:
        w.add_swiglu_clamp_exp([2.5 + 0.5 * i for i in range(n_all)])
        w.add_swiglu_clamp_shexp([6.0 - 0.5 * i for i in range(n_all)])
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

    for i in range(n_all):
        p = f"blk.{i}."
        latent = i >= n_layer or LATENT[i]
        put(p + "attn_norm.weight", near_one(n_embd))
        put(p + "ffn_norm.weight", near_one(n_embd))
        if i < n_layer:
            for site in ("attn", "ffn"):
                put(p + f"hc_{site}_fn.weight", rnd(HC_MIX, HC * n_embd, s=0.2))
                put(p + f"hc_{site}_base.weight", rnd(HC_MIX, s=0.8))
                put(p + f"hc_{site}_scale.weight", near_one(3))
        if latent:
            put(p + "attn_q_a.weight", rnd(q_lora, n_embd, s=0.5))
            put(p + "attn_q_a_norm.weight", near_one(q_lora))
            put(p + "attn_q_b.weight", rnd(N_HEAD * k_head, q_lora, s=0.5))
            put(p + "attn_kv_a_mqa.weight", rnd(kv_lora, n_embd, s=0.5))
            put(p + "attn_kv_a_norm.weight", near_one(kv_lora))
            put(p + "attn_k_b.weight", rnd(N_HEAD, kv_lora, k_head, s=0.4))
            put(p + "attn_v_b.weight", rnd(N_HEAD, v_head, kv_lora, s=0.4))
            put(p + "attn_output.weight", rnd(n_embd, N_HEAD * v_head))
            if i >= n_layer or free or FULL_INDEXER[i]:
                put(p + "indexer.k_norm.weight", near_one(IDX_DIM))
                put(p + "indexer.k_norm.bias", rnd(IDX_DIM, s=0.3))
                put(p + "indexer.proj.weight", rnd(IDX_HEADS, n_embd, s=0.5))
                put(p + "indexer.attn_k.weight", rnd(IDX_DIM, n_embd, s=0.5))
                put(p + "indexer.attn_q_b.weight", rnd(IDX_HEADS * IDX_DIM, q_lora))
                put(p + "indexer_compressor_gate.weight", rnd(IDX_DIM, n_embd, s=0.4))
                put(p + "indexer_compressor_ape.weight", rnd(kpool, IDX_DIM, s=0.8))
        else:
            d_inner = N_HEAD * kda_dim
            for t in "qkv":
                put(p + f"attn_{t}.weight", rnd(d_inner, n_embd, s=0.5))
                put(p + f"ssm_conv1d_{t}.weight", rnd(1, d_inner, 1, D_CONV, s=0.5))
            put(p + "ssm_f_a.weight", rnd(kda_dim, n_embd, s=0.5))
            put(p + "ssm_f_b.weight", rnd(d_inner, kda_dim, s=0.4))
            put(p + "ssm_dt.bias", rnd(d_inner, s=0.5))
            put(p + "ssm_a", (-(0.5 + rng.random(N_HEAD))).astype(np.float32))
            put(p + "ssm_beta.weight", rnd(N_HEAD, n_embd, s=0.5))
            put(p + "ssm_g_a.weight", rnd(kda_dim, n_embd, s=0.5))
            put(p + "ssm_g_b.weight", rnd(d_inner, kda_dim, s=0.4))
            put(p + "ssm_norm.weight", near_one(kda_dim))
            put(p + "attn_output.weight", rnd(n_embd, d_inner))
        if i < n_dense:
            put(p + "ffn_gate.weight", rnd(N_FF, n_embd, s=0.4))
            put(p + "ffn_up.weight", rnd(N_FF, n_embd, s=0.4))
            put(p + "ffn_down.weight", rnd(n_embd, N_FF, s=0.3))
        else:
            sh = N_SHARED * N_FF_EXP
            put(p + "ffn_gate_inp.weight", rnd(N_EXPERT, n_embd, s=0.5))
            put(p + "exp_probs_b.bias", rnd(N_EXPERT, s=0.2))
            put(p + "ffn_gate_exps.weight", rnd(N_EXPERT, N_FF_EXP, n_embd, s=0.4))
            put(p + "ffn_down_exps.weight", rnd(N_EXPERT, n_embd, N_FF_EXP, s=0.4))
            put(p + "ffn_up_exps.weight", rnd(N_EXPERT, N_FF_EXP, n_embd, s=0.4))
            put(p + "ffn_gate_shexp.weight", rnd(sh, n_embd, s=0.4))
            put(p + "ffn_down_shexp.weight", rnd(n_embd, sh, s=0.3))
            put(p + "ffn_up_shexp.weight", rnd(sh, n_embd, s=0.4))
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
    flags = {a for a in args if a.startswith("--")}
    paths = [a for a in args if not a.startswith("--")]
    if len(paths) != 1 or flags - {"--open", "--dense", "--q8", "--mtp"} or len(flags) > 1:
        sys.exit(__doc__)
    main(paths[0], flags)
