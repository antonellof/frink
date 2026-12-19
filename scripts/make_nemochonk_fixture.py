#!/usr/bin/env python3
"""Generate the tiny synthetic NemoChonk GGUFs used by frink's
`nemochonk` coverage (`crates/frink-models/tests/nemochonk_graphs.rs` and
the oracle's `frink parity` rows).

`src/models/nemochonk.cpp` at the pin. Each form the graph can take is
made visible, so a wrong form moves the logits:

  * five blocks of every kind the converter writes: gated-delta mixer with
    a dense FFN, attention with experts, a mixer with no FFN at all, a
    mixer with experts, and attention with a dense FFN;
  * the active expert count (2, then 3) and the expert width (64, then 32)
    differ by layer, as arrays;
  * stream reads, writes and mixes far from each other, and mixes that are
    not diagonal (the converter writes diagonal ones, the graph multiplies
    by the whole matrix), so a transposed mix shows;
  * `attention.indexer.top_k` 12 over 16 indexer heads: the 6-token
    prompt stays under it, the long goldens go far past it;
  * `expert_shared_count` 1 and up-projections large enough that the
    `16*tanh(x/16)` of the squared ReLU bends many activations, in the
    experts, the shared expert and the dense FFN;
  * `ssm.decay_min` -0.35, which binds on some heads and not on others;
  * `expert_weights_scale` 1.7 with normalised weights, and expert biases
    large enough to change which experts are chosen. `--logit` adds them
    to the logits instead of the scores and leaves the weights
    unnormalised.

`--mxfp4` writes the types of the converter's own file: experts MXFP4, the
projections and the embedding Q8_0, the mixes and `indexer.proj` BF16, the
rest F32. `--mtp` appends the MTP block behind the same weights: the
text graph does not run it, so its logits are the plain fixture's.

Weights are pseudo-random from a fixed seed so the files are byte-stable.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_nemochonk_fixture.py OUT.gguf [--logit] [--mxfp4] [--mtp]
"""

import sys

import numpy as np

import gguf

ARCH = "nemochonk"
N_EMBD = 32
N_VOCAB = 48
CTX = 1024
STREAMS = 3
UPDATES = 3
GROUPS = 2
D_STATE = 128
D_VALUE = 64
D_CONV = 4
N_HEAD = 2
HEAD_DIM = 32
# Many narrow heads: a position no head likes scores exactly 0, and `ggml_top_k`
# leaves the order of equal scores open.
IDX_HEADS = 16
IDX_DIM = 8
TOP_K = 12
LATENT = 64
N_EXPERT = 6
# (is a delta-net mixer, dense width, expert width, active experts)
BLOCKS = [
    (True, 96, 0, 0),
    (False, 0, 64, 2),
    (True, 0, 0, 0),
    (True, 0, 32, 3),
    (False, 96, 0, 0),
]
MTP_BLOCK = (False, 0, 64, 2)

Q8 = gguf.GGMLQuantizationType.Q8_0
BF16 = gguf.GGMLQuantizationType.BF16
MXFP4 = gguf.GGMLQuantizationType.MXFP4


def mxfp4_blocks(rng: np.random.Generator, *shape: int) -> np.ndarray:
    """Random MXFP4 rows: an exponent byte then 32 nibbles per block."""
    out = rng.integers(0, 256, size=(*shape[:-1], shape[-1] // 32, 17), dtype=np.uint8)
    out[..., 0] = rng.integers(124, 127, size=out.shape[:-1], dtype=np.uint8)
    return out.reshape(*shape[:-1], shape[-1] // 32 * 17)


def main(out_path: str, logit: bool, mxfp4: bool, mtp: bool) -> None:
    blocks = BLOCKS + ([MTP_BLOCK] if mtp else [])
    rng = np.random.default_rng(0x3E30)

    def rnd(*shape: int, s: float = 0.25) -> np.ndarray:
        return (rng.standard_normal(shape) * s).astype(np.float32)

    def near_one(*shape: int) -> np.ndarray:
        return (1.0 + rnd(*shape, s=0.3)).astype(np.float32)

    w = gguf.GGUFWriter(out_path, ARCH)

    def put(name: str, arr: np.ndarray) -> None:
        w.add_tensor(name, arr)

    def proj(name: str, arr: np.ndarray) -> None:
        if mxfp4 and arr.shape[-1] % 32 == 0:
            w.add_tensor(name, gguf.quants.quantize(arr, Q8), raw_dtype=Q8)
        else:
            w.add_tensor(name, arr)

    def bf16(name: str, arr: np.ndarray) -> None:
        # What the converter leaves in BF16: ggml rounds the other operand
        # of such a product too.
        if mxfp4:
            w.add_tensor(name, gguf.quants.quantize(arr, BF16), raw_dtype=BF16)
        else:
            w.add_tensor(name, arr)

    def experts(name: str, *shape: int, s: float) -> None:
        if mxfp4:
            w.add_tensor(name, mxfp4_blocks(rng, *shape), raw_dtype=MXFP4)
        else:
            w.add_tensor(name, rnd(*shape, s=s))

    w.add_name("frink-nemochonk-fixture")
    w.add_block_count(len(blocks))
    w.add_context_length(CTX)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length([b[1] for b in blocks])
    w.add_head_count(N_HEAD)
    w.add_head_count_kv([0 if b[0] else 1 for b in blocks])
    w.add_key_length(HEAD_DIM)
    w.add_value_length(HEAD_DIM)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_layer_norm_eps(1e-5)
    w.add_indexer_head_count(IDX_HEADS)
    w.add_indexer_key_length(IDX_DIM)
    w.add_indexer_top_k(TOP_K)
    w.add_ssm_conv_kernel(D_CONV)
    w.add_ssm_group_count(GROUPS)
    w.add_ssm_state_size(D_STATE)
    w.add_ssm_time_step_rank(GROUPS)
    w.add_ssm_inner_size(GROUPS * D_VALUE)
    w.add_ssm_decay_min(-0.35)
    w.add_hyper_connection_count(STREAMS)
    w.add_moe_latent_size(LATENT)
    w.add_expert_count(N_EXPERT)
    w.add_expert_used_count([b[3] for b in blocks])
    w.add_expert_feed_forward_length([b[2] for b in blocks])
    w.add_expert_shared_count(1)
    w.add_expert_weights_scale(1.7)
    w.add_expert_weights_norm(not logit)
    w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
    w.add_router_bias_space("logit" if logit else "score")
    if mtp:
        w.add_nextn_predict_layers(1)
    w.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0 if mxfp4 else gguf.LlamaFileType.ALL_F32)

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
    proj("token_embd.weight", rnd(N_VOCAB, N_EMBD, s=1.0))
    proj("output.weight", rnd(N_VOCAB, N_EMBD, s=0.5))
    put("output_norm.weight", near_one(N_EMBD))
    put("hc_head_read.weight", rnd(STREAMS, s=0.6))

    for i, (recurrent, n_ff, n_ff_exp, _) in enumerate(blocks):
        p = f"blk.{i}."
        draft = i >= len(BLOCKS)

        def site(name: str) -> None:
            put(p + f"hc_{name}_read.weight", (0.6 + rnd(STREAMS, s=0.4)).astype(np.float32))
            put(p + f"hc_{name}_write.weight", (0.7 + rnd(STREAMS, s=0.4)).astype(np.float32))
            mix = np.diag(0.8 + rnd(STREAMS, s=0.1)) + rnd(STREAMS, STREAMS, s=0.12)
            bf16(p + f"hc_{name}_mix.weight", mix.astype(np.float32))

        put(p + "attn_norm.weight", near_one(N_EMBD))
        if not draft:
            site("attn")
        else:
            proj(p + "nextn.eh_proj.weight", rnd(N_EMBD, 2 * N_EMBD))
            put(p + "nextn.enorm.weight", near_one(N_EMBD))
            put(p + "nextn.hnorm.weight", near_one(N_EMBD))
            put(p + "nextn.shared_head_norm.weight", near_one(N_EMBD))

        if recurrent:
            d, v = GROUPS * D_STATE, GROUPS * D_VALUE
            proj(p + "attn_q.weight", rnd(d, N_EMBD))
            proj(p + "attn_k.weight", rnd(d * UPDATES, N_EMBD))
            proj(p + "attn_v.weight", rnd(v * UPDATES, N_EMBD))
            proj(p + "attn_output.weight", rnd(N_EMBD, v, s=0.15))
            proj(p + "attn_gate.weight", rnd(v, N_EMBD))
            put(p + "ssm_conv1d.weight", rnd(d + UPDATES * (d + v), D_CONV, s=0.6))
            proj(p + "ssm_alpha.weight", rnd(GROUPS, N_EMBD, s=0.1))
            proj(p + "ssm_beta.weight", rnd(GROUPS * UPDATES, N_EMBD))
            put(p + "ssm_a.weight", -np.exp(np.linspace(-2.5, 0.0, GROUPS)).astype(np.float32))
            put(p + "ssm_dt.bias", rnd(GROUPS, s=0.5))
            put(p + "ssm_norm.weight", near_one(v))
        else:
            proj(p + "attn_q.weight", rnd(N_HEAD * HEAD_DIM, N_EMBD, s=0.3))
            proj(p + "attn_k.weight", rnd(HEAD_DIM, N_EMBD, s=0.3))
            proj(p + "attn_v.weight", rnd(HEAD_DIM, N_EMBD, s=0.3))
            proj(p + "attn_output.weight", rnd(N_EMBD, N_HEAD * HEAD_DIM, s=0.3))
            put(p + "indexer.q_norm.weight", near_one(N_EMBD))
            put(p + "indexer.q_norm.bias", rnd(N_EMBD, s=0.3))
            put(p + "indexer.k_norm.weight", near_one(IDX_DIM))
            put(p + "indexer.k_norm.bias", rnd(IDX_DIM, s=0.3))
            proj(p + "indexer.attn_q_b.weight", rnd(IDX_HEADS * IDX_DIM, N_EMBD))
            proj(p + "indexer.attn_k.weight", rnd(IDX_DIM, N_EMBD))
            bf16(p + "indexer.proj.weight", rnd(IDX_HEADS, N_EMBD, s=0.5))

        if not n_ff and not n_ff_exp:
            continue
        put(p + "ffn_norm.weight", near_one(N_EMBD))
        if not draft:
            site("ffn")
        if not n_ff_exp:
            proj(p + "ffn_up.weight", rnd(n_ff, N_EMBD, s=1.2))
            proj(p + "ffn_down.weight", rnd(N_EMBD, n_ff, s=0.004))
            continue
        if not draft:
            put(p + "hc_moe_read.weight", (0.4 + rnd(STREAMS, s=0.5)).astype(np.float32))
        put(p + "ffn_pre_exp_norm.weight", near_one(N_EMBD))
        put(p + "ffn_gate_inp.weight", rnd(N_EXPERT, N_EMBD, s=0.2))
        put(p + "exp_probs_b.bias", rnd(N_EXPERT, s=0.5))
        proj(p + "ffn_latent_down.weight", rnd(LATENT, N_EMBD, s=0.5))
        proj(p + "ffn_latent_up.weight", rnd(N_EMBD, LATENT, s=0.2))
        put(p + "ffn_routed_norm.weight", near_one(LATENT))
        experts(p + "ffn_up_exps.weight", N_EXPERT, n_ff_exp, LATENT, s=0.6)
        experts(p + "ffn_down_exps.weight", N_EXPERT, LATENT, n_ff_exp, s=0.02)
        proj(p + "ffn_up_shexp.weight", rnd(n_ff_exp, N_EMBD, s=1.2))
        proj(p + "ffn_down_shexp.weight", rnd(N_EMBD, n_ff_exp, s=0.005))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    args = sys.argv[1:]
    flags = {a for a in args if a.startswith("--")}
    paths = [a for a in args if not a.startswith("--")]
    if len(paths) != 1 or flags - {"--logit", "--mxfp4", "--mtp"}:
        sys.exit(__doc__)
    main(paths[0], "--logit" in flags, "--mxfp4" in flags, "--mtp" in flags)
