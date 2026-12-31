#!/usr/bin/env python3
"""Generate the tiny synthetic Kimi K3 and K3.1 GGUFs used by frink's
`kimi-k3` and `kimi-k31` coverage (`crates/frink-models/tests/kimi_k3_*.rs`,
`kimi_k31_*.rs`, and the oracle's `frink parity` rows).

The keys and the tensors are those `conversion/kimi_k3.py` writes at the pin,
read back by `src/models/kimi-k3.cpp`. Each form the graph can take is made
visible, so a wrong form moves the logits:

  * residual attention every second layer of five, so that a mix has none,
    one, two or three stored states beside the stream, and scores that weigh
    them apart;
  * delta attention on layers 0, 1 and 3, its decay bounded at -2 and its
    output gate one matrix;
  * latent attention on layers 2 and 4, its queries out of a latent of their
    own, nothing rotated, and a sigmoid for every channel of its answer;
  * a dense layer, then routed experts 16 wide in a model of 32, their sum
    normed before it is taken back, beside a shared expert two wide that reads
    the model's width;
  * SiTU with a beta of 1.5 and a linear beta of 2, which the values reach.

A row is 96 wide with a latent of 64, and a delta head is 32, which ggml-metal
has kernels for: with others, libllama's Metal build runs these layers on the
CPU.

`--open` leaves out what a file may: it starts with a latent layer and has no
dense one, no query latent, no output gate on the latent attention, no norm on
the experts' sum, no bound on the decay and none on SiTU's up branch. It stores
a state at every layer and routes by a softmax whose weights are not normed.

`--flat` has no residual attention and no latent for the experts.

`--mxfp4` has the types the converter writes of the published checkpoint:
experts in MXFP4 and the other matrices in BF16.

`--k31` is the first file as Kimi K3.1 (`conversion/kimi_k3.py`'s
`KimiK31Model`, `src/models/kimi-k31.cpp`): each latent layer has an indexer
that keeps 3 positions. Its heads are 128 wide, the one width ggml-metal's
indexer takes (`ggml-metal-device.m`, `OP_LIGHTNING_INDEXER_DK`), and its keys
are so small that their LayerNorm's epsilon weighs. Half of the heads weigh with the other
sign of the other half: a token all of whose heads weigh against scores 0 at
best, for several positions at once, and which of them are kept is then up to
the sort. `--k31-mxfp4` is that in the converter's types.

`--k31-shared` has a latent layer more, which reads what the one before it
kept, with a delta layer between them. The first layer is no latent one: its
index would give a token the same key wherever it stands, and which of two
equal ones is kept is up to the sort again. The epsilon is not in the file, and
`attention.indexer.types` says true of the delta layers too, which have no
indexer whatever it says.

Weights are pseudo-random from a fixed seed so the files are byte-stable.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_kimi_k3_fixture.py OUT.gguf \\
        [--open | --flat | --mxfp4 | --k31 | --k31-mxfp4 | --k31-shared]
"""

import sys

import numpy as np

import gguf

from make_deepseek4_fixture import BF16, MXFP4, mxfp4_blocks

N_HEAD = 4
D_CONV = 4
KDA_DIM = 32
Q_LORA = 24
KV_LORA = 64
N_ROT = 32
K_NOPE = 16
V_HEAD = 12
N_EXPERT = 4
N_EXPERT_USED = 2
N_SHARED = 2
N_FF_EXP = 32
N_FF = 64
N_EMBD = 32
N_VOCAB = 48
CTX = 1024
INDEX_HEADS = 12
INDEX_DIM = 128
INDEX_KEPT = 3
# The converter leaves these F32 beside every vector.
EXACT = ("ffn_gate_inp", "conv1d", "norm")


def main(out_path: str, flags: set) -> None:
    k31 = any(f.startswith("--k31") for f in flags)
    mxfp4 = any(f.endswith("mxfp4") for f in flags)
    shared_index = "--k31-shared" in flags
    free = "--open" in flags
    flat = "--flat" in flags
    # 0 linear, 1 latent.
    latent = [1, 0, 1, 1, 0] if free else [0, 1, 0, 1, 1] if shared_index else [0, 0, 1, 0, 1]
    block = 1 if free else 0 if flat else 2
    # An MXFP4 block is 32 wide.
    n_routed = 32 if flat or mxfp4 else 16
    # Which layers an index of their own would be on.
    indexed = [True, True, True, False, True] if shared_index else [bool(kind) for kind in latent]
    k_head = K_NOPE + N_ROT
    n_layer = len(latent)
    n_dense = 0 if free else 1
    # Another seed for the open one, whose answers the last bits of its weights
    # move by up to 0.3 with this one.
    rng = np.random.default_rng(0x4B36 if free else 0x4B33)

    # Of the indexers alone: the rest of `--k31` is the first file's.
    index_rng = np.random.default_rng(0x4B41)

    def rnd(*shape: int, s: float = 0.25, rng: np.random.Generator = rng) -> np.ndarray:
        return (rng.standard_normal(shape) * s).astype(np.float32)

    def near_one(*shape: int) -> np.ndarray:
        return (1.0 + rnd(*shape, s=0.3)).astype(np.float32)

    w = gguf.GGUFWriter(out_path, "kimi-k31" if k31 else "kimi-k3")

    def put(name: str, arr: np.ndarray) -> None:
        if mxfp4 and arr.ndim > 1 and not any(k in name for k in EXACT):
            w.add_tensor(name, gguf.quants.quantize(arr, BF16), raw_dtype=BF16)
        else:
            w.add_tensor(name, arr)

    def experts(name: str, *shape: int) -> None:
        if mxfp4:
            w.add_tensor(name, mxfp4_blocks(rng, *shape), raw_dtype=MXFP4)
        else:
            w.add_tensor(name, rnd(*shape, s=0.4))

    w.add_name("frink-kimi-k31-fixture" if k31 else "frink-kimi-k3-fixture")
    w.add_vocab_size(N_VOCAB)
    w.add_block_count(n_layer)
    w.add_context_length(CTX)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(latent)
    w.add_layer_norm_rms_eps(1e-3)
    w.add_ssm_conv_kernel(D_CONV)
    w.add_kda_head_dim(KDA_DIM)
    if not free:
        w.add_kda_gate_lower_bound(-2.0)
        w.add_q_lora_rank(Q_LORA)
    w.add_kv_lora_rank(KV_LORA)
    w.add_rope_dimension_count(N_ROT)
    w.add_key_length(KV_LORA + N_ROT)
    w.add_value_length(KV_LORA)
    w.add_key_length_mla(k_head)
    w.add_value_length_mla(V_HEAD)
    w.add_expert_count(N_EXPERT)
    w.add_expert_used_count(N_EXPERT_USED)
    w.add_expert_feed_forward_length(N_FF_EXP)
    w.add_expert_shared_count(N_SHARED)
    w.add_leading_dense_block_count(n_dense)
    w.add_expert_weights_scale(1.7)
    w.add_expert_weights_norm(not free)
    kinds = gguf.ExpertGatingFuncType
    w.add_expert_gating_func(kinds.SOFTMAX if free else kinds.SIGMOID)
    if not flat:
        w.add_expert_latent_length(n_routed)
    w.add_activation_situ_beta(1.5)
    w.add_activation_situ_linear_beta(0.0 if free else 2.0)
    w.add_attn_res_block_size(block)
    if k31:
        w.add_indexer_head_count(INDEX_HEADS)
        w.add_indexer_key_length(INDEX_DIM)
        w.add_indexer_top_k(INDEX_KEPT)
        w.add_indexer_types(indexed)
        if not shared_index:
            w.add_layer_norm_eps(1e-3)
    w.add_file_type(gguf.LlamaFileType.MOSTLY_MXFP4_MOE if mxfp4 else gguf.LlamaFileType.ALL_F32)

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
    put("token_embd.weight", rnd(N_VOCAB, N_EMBD, s=1.0))
    put("output_norm.weight", near_one(N_EMBD))
    put("output.weight", rnd(N_VOCAB, N_EMBD, s=0.6))
    if block:
        put("output_res_score.weight", rnd(N_EMBD, s=0.3))

    for i in range(n_layer):
        p = f"blk.{i}."
        put(p + "attn_norm.weight", near_one(N_EMBD))
        put(p + "ffn_norm.weight", near_one(N_EMBD))
        if block:
            put(p + "attn_res_score.weight", rnd(N_EMBD, s=0.3))
            put(p + "ffn_res_score.weight", rnd(N_EMBD, s=0.3))
        if latent[i]:
            if free:
                put(p + "attn_q.weight", rnd(N_HEAD * k_head, N_EMBD, s=0.5))
            else:
                put(p + "attn_q_a.weight", rnd(Q_LORA, N_EMBD, s=0.5))
                put(p + "attn_q_a_norm.weight", near_one(Q_LORA))
                put(p + "attn_q_b.weight", rnd(N_HEAD * k_head, Q_LORA, s=0.5))
                put(p + "attn_gate.weight", rnd(N_HEAD * V_HEAD, N_EMBD, s=0.5))
            put(p + "attn_kv_a_mqa.weight", rnd(KV_LORA + N_ROT, N_EMBD, s=0.4))
            put(p + "attn_kv_a_norm.weight", near_one(KV_LORA))
            put(p + "attn_k_b.weight", rnd(N_HEAD, KV_LORA, K_NOPE, s=0.3))
            put(p + "attn_v_b.weight", rnd(N_HEAD, V_HEAD, KV_LORA, s=0.3))
            put(p + "attn_output.weight", rnd(N_EMBD, N_HEAD * V_HEAD))
            if k31 and indexed[i]:
                key = 5e-4 if shared_index else 5e-3
                own = {"rng": index_rng}
                put(p + "indexer.attn_q_b.weight", rnd(INDEX_HEADS * INDEX_DIM, Q_LORA, s=0.5, **own))
                put(p + "indexer.attn_k.weight", rnd(INDEX_DIM, N_EMBD, s=key, **own))
                put(p + "indexer.k_norm.weight", 1.0 + rnd(INDEX_DIM, s=0.3, **own))
                put(p + "indexer.k_norm.bias", rnd(INDEX_DIM, s=0.5, **own))
                half = rnd(INDEX_HEADS // 2, N_EMBD, s=0.5, **own)
                put(p + "indexer.proj.weight", np.concatenate([half, np.float32(-0.7) * half]))
        else:
            d_inner = N_HEAD * KDA_DIM
            for t in "qkv":
                put(p + f"attn_{t}.weight", rnd(d_inner, N_EMBD, s=0.5 if t == "v" else 0.02))
                put(p + f"ssm_conv1d_{t}.weight", rnd(1, d_inner, 1, D_CONV, s=0.5))
            put(p + "ssm_f_a.weight", rnd(KDA_DIM, N_EMBD, s=0.5))
            put(p + "ssm_f_b.weight", rnd(d_inner, KDA_DIM, s=0.3))
            put(p + "ssm_dt.bias", rnd(d_inner, s=0.5))
            put(p + "ssm_a", (-(0.2 + rng.random(N_HEAD))).astype(np.float32))
            put(p + "ssm_beta.weight", rnd(N_HEAD, N_EMBD, s=0.5))
            put(p + "ssm_g.weight", rnd(d_inner, N_EMBD, s=0.5))
            put(p + "ssm_norm.weight", near_one(KDA_DIM))
            put(p + "attn_output.weight", rnd(N_EMBD, d_inner))
        if i < n_dense:
            put(p + "ffn_gate.weight", rnd(N_FF, N_EMBD, s=0.4))
            put(p + "ffn_down.weight", rnd(N_EMBD, N_FF, s=0.3))
            put(p + "ffn_up.weight", rnd(N_FF, N_EMBD, s=0.4))
            continue
        shared = N_SHARED * N_FF_EXP
        put(p + "ffn_gate_inp.weight", rnd(N_EXPERT, N_EMBD, s=0.5))
        put(p + "exp_probs_b.bias", rnd(N_EXPERT, s=0.2))
        experts(p + "ffn_gate_exps.weight", N_EXPERT, N_FF_EXP, n_routed)
        experts(p + "ffn_down_exps.weight", N_EXPERT, n_routed, N_FF_EXP)
        experts(p + "ffn_up_exps.weight", N_EXPERT, N_FF_EXP, n_routed)
        if not flat:
            put(p + "ffn_routed_down.weight", rnd(n_routed, N_EMBD, s=0.5))
            put(p + "ffn_routed_up.weight", rnd(N_EMBD, n_routed, s=0.3))
            if not free:
                put(p + "ffn_routed_norm.weight", near_one(n_routed))
        put(p + "ffn_gate_shexp.weight", rnd(shared, N_EMBD, s=0.4))
        put(p + "ffn_down_shexp.weight", rnd(N_EMBD, shared, s=0.3))
        put(p + "ffn_up_shexp.weight", rnd(shared, N_EMBD, s=0.4))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    args = sys.argv[1:]
    flags = {a for a in args if a.startswith("--")}
    paths = [a for a in args if not a.startswith("--")]
    known = {"--open", "--flat", "--mxfp4", "--k31", "--k31-mxfp4", "--k31-shared"}
    if len(paths) != 1 or flags - known or len(flags) > 1:
        sys.exit(__doc__)
    main(paths[0], flags)
