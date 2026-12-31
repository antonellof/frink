#!/usr/bin/env python3
"""Generate the tiny synthetic Kimi Linear GGUFs used by frink's
`kimi-linear` coverage (`crates/frink-models/tests/kimi_linear_graphs.rs`,
`kimi_linear_metal.rs`, and the oracle's `frink parity` rows).

The keys and the tensors are those `conversion/kimi_linear.py` writes at the
pin, read back by `src/models/kimi-linear.cpp`. Each form the graph can take
is made visible, so a wrong form moves the logits:

  * delta attention on layers 0, 1 and 3, whose decay differs from key channel
    to key channel, with a convolution of its own for each of Q, K and V.
    `ssm_a` has the converter's shape, `[1, heads, 1, 1]`;
  * latent attention on layers 2 and 4, whose queries come straight from the
    layer's input. The last 32 channels of a head and of a row are not rotated
    and not normed: `rope.dimension_count` counts them all the same;
  * `attention.layer_norm_rms_epsilon` of 1e-3, and queries and keys of the
    delta attention so small that the epsilon of their unit norm, which is the
    same key, shows;
  * a dense layer, then routed experts beside a shared one two wide, with
    weights that are normed though no key says so, and scaled.

A row is 96 wide with a latent of 64, and a delta head is 32, which ggml-metal
has kernels for: with others, libllama's Metal build runs these layers on the
CPU.

`--open` starts with a latent layer, has no dense one, routes by a softmax and
has no weights scale.

`--dense` has no experts at all.

`--q8` stores the projections and experts as Q8_0.

`--bf16` stores every matrix as BF16, `--mxfp4` the experts as MXFP4 and the
rest as BF16. Their experts are 64 by 64: ggml-metal multiplies narrower ones a
token at a time, and never in the GEMM whose tiles are bfloat for these types.
A token takes all four of them: bf16 keeps eight bits, and with a choice to make
libllama's own answers part.

Weights are pseudo-random from a fixed seed so the files are byte-stable.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_kimi_linear_fixture.py \\
        OUT.gguf [--open | --dense | --q8 | --bf16 | --mxfp4]
"""

import sys

import numpy as np

import gguf

from make_deepseek4_fixture import BF16, MXFP4, mxfp4_blocks

ARCH = "kimi-linear"
Q8 = gguf.GGMLQuantizationType.Q8_0
N_HEAD = 4
D_CONV = 4
KDA_DIM = 32
KV_LORA = 64
N_ROT = 32
N_EXPERT = 4
N_EXPERT_USED = 2
N_SHARED = 2
N_FF_EXP = 32
N_FF = 64
N_VOCAB = 48
CTX = 1024
# Stored exact beside the norms and the convolutions.
EXACT = ("ssm_a", "ssm_dt", "exp_probs_b", "norm", "conv1d")


def main(out_path: str, flags: set) -> None:
    q8 = "--q8" in flags
    free = "--open" in flags
    dense = "--dense" in flags
    mxfp4 = "--mxfp4" in flags
    bf16 = mxfp4 or "--bf16" in flags
    kind = Q8 if q8 else BF16 if bf16 else None
    # 0 linear, 1 latent.
    latent = [1, 0, 1, 1] if free else [0, 0, 1, 0, 1]
    n_embd = 64 if kind else 32
    n_ff_exp = 64 if bf16 else N_FF_EXP
    k_nope = 32 if kind else 16
    v_head = 32 if kind else 12
    k_head = k_nope + N_ROT
    n_layer = len(latent)
    n_dense = n_layer if dense else 0 if free else 1
    # Another seed for the open one, which this one lets repeat a token.
    rng = np.random.default_rng(0x4B4D if free else 0x4B4C)

    def rnd(*shape: int, s: float = 0.25) -> np.ndarray:
        return (rng.standard_normal(shape) * s).astype(np.float32)

    def near_one(*shape: int) -> np.ndarray:
        return (1.0 + rnd(*shape, s=0.3)).astype(np.float32)

    w = gguf.GGUFWriter(out_path, ARCH)

    def put(name: str, arr: np.ndarray) -> None:
        # The converter keeps the router in F32 whatever the file's type is; the
        # Q8_0 form does not.
        exact = any(k in name for k in EXACT) or bf16 and "ffn_gate_inp" in name
        if mxfp4 and "_exps" in name:
            w.add_tensor(name, mxfp4_blocks(rng, *arr.shape), raw_dtype=MXFP4)
        elif kind and arr.ndim > 1 and arr.shape[-1] % 32 == 0 and not exact:
            w.add_tensor(name, gguf.quants.quantize(arr, kind), raw_dtype=kind)
        else:
            w.add_tensor(name, arr)

    w.add_name("frink-kimi-linear-fixture")
    w.add_block_count(n_layer)
    w.add_context_length(CTX)
    w.add_embedding_length(n_embd)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(latent)
    w.add_layer_norm_rms_eps(1e-3)
    w.add_rope_freq_base(10000.0)
    w.add_ssm_conv_kernel(D_CONV)
    w.add_kda_head_dim(KDA_DIM)
    w.add_kv_lora_rank(KV_LORA)
    w.add_rope_dimension_count(N_ROT)
    w.add_key_length(KV_LORA + N_ROT)
    w.add_key_length_mla(k_head)
    w.add_value_length_mla(v_head)
    w.add_expert_feed_forward_length(n_ff_exp)
    w.add_expert_shared_count(N_SHARED)
    w.add_leading_dense_block_count(n_dense)
    kinds = gguf.ExpertGatingFuncType
    w.add_expert_gating_func(kinds.SOFTMAX if free else kinds.SIGMOID)
    if not dense:
        w.add_expert_count(N_EXPERT)
        w.add_expert_used_count(N_EXPERT if bf16 else N_EXPERT_USED)
    if not free:
        w.add_expert_weights_scale(2.446)
    types = gguf.LlamaFileType
    ftype = types.MOSTLY_MXFP4_MOE if mxfp4 else types.MOSTLY_BF16 if bf16 else types.ALL_F32
    w.add_file_type(types.MOSTLY_Q8_0 if q8 else ftype)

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

    for i in range(n_layer):
        p = f"blk.{i}."
        put(p + "attn_norm.weight", near_one(n_embd))
        put(p + "ffn_norm.weight", near_one(n_embd))
        if latent[i]:
            put(p + "attn_q.weight", rnd(N_HEAD * k_head, n_embd, s=0.5))
            put(p + "attn_kv_a_mqa.weight", rnd(KV_LORA + N_ROT, n_embd, s=0.4))
            put(p + "attn_kv_a_norm.weight", near_one(KV_LORA))
            put(p + "attn_k_b.weight", rnd(N_HEAD, KV_LORA, k_nope, s=0.3))
            put(p + "attn_v_b.weight", rnd(N_HEAD, v_head, KV_LORA, s=0.3))
            put(p + "attn_output.weight", rnd(n_embd, N_HEAD * v_head))
        else:
            d_inner = N_HEAD * KDA_DIM
            for t in "qkv":
                put(p + f"attn_{t}.weight", rnd(d_inner, n_embd, s=0.5 if t == "v" else 0.02))
                put(p + f"ssm_conv1d_{t}.weight", rnd(1, d_inner, 1, D_CONV, s=0.5))
            put(p + "ssm_f_a.weight", rnd(KDA_DIM, n_embd, s=0.5))
            put(p + "ssm_f_b.weight", rnd(d_inner, KDA_DIM, s=0.3))
            put(p + "ssm_dt.bias", rnd(d_inner, s=0.5))
            a = -(0.2 + rng.random((1, 1, N_HEAD, 1)))
            put(p + "ssm_a", a.astype(np.float32))
            put(p + "ssm_beta.weight", rnd(N_HEAD, n_embd, s=0.5))
            put(p + "ssm_g_a.weight", rnd(KDA_DIM, n_embd, s=0.5))
            put(p + "ssm_g_b.weight", rnd(d_inner, KDA_DIM, s=0.3))
            put(p + "ssm_norm.weight", near_one(KDA_DIM))
            put(p + "attn_output.weight", rnd(n_embd, d_inner))
        if i < n_dense:
            put(p + "ffn_gate.weight", rnd(N_FF, n_embd, s=0.4))
            put(p + "ffn_down.weight", rnd(n_embd, N_FF, s=0.3))
            put(p + "ffn_up.weight", rnd(N_FF, n_embd, s=0.4))
            continue
        shared = N_SHARED * n_ff_exp
        put(p + "ffn_gate_inp.weight", rnd(N_EXPERT, n_embd, s=0.5))
        put(p + "exp_probs_b.bias", rnd(N_EXPERT, s=0.2))
        put(p + "ffn_gate_exps.weight", rnd(N_EXPERT, n_ff_exp, n_embd, s=0.4))
        put(p + "ffn_down_exps.weight", rnd(N_EXPERT, n_embd, n_ff_exp, s=0.4))
        put(p + "ffn_up_exps.weight", rnd(N_EXPERT, n_ff_exp, n_embd, s=0.4))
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
    if len(paths) != 1 or flags - {"--open", "--dense", "--q8", "--bf16", "--mxfp4"} or len(flags) > 1:
        sys.exit(__doc__)
    main(paths[0], flags)
