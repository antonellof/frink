#!/usr/bin/env python3
"""Generate the tiny synthetic Inkling 2 GGUFs used by frink's Inkling 2
coverage (`crates/frink-models/tests/inkling2_graphs.rs` and the oracle's
`frink parity` rows).

`inkling2` (`src/models/inkling2.cpp`) and `inkling2_loop`
(`src/models/inkling2-loop.cpp`) at `ee467158`. Each form the graph can
take is made visible here, with the size of the fixture chosen so a
wrong form moves the logits:

  * relative attention with no RoPE: the full layers' table extent is 4
    and the sliding window is 3, so over a 6-token prompt and 32 decode
    steps the full layers read the PADDED zero bucket for every key
    four or more tokens back, and the sliding layers drop keys;
  * `qk_clip` 2.5 and `relative_clip` 0.8 bind on most heads (the row
    norms of Q, K and R sit well above them), and `attn_q_clip` /
    `attn_rel_clip` are per channel scales drawn away from one;
  * the log position scale: `log_scale_floor` 4 and alpha 0.3, so tau
    leaves 1 at position 4, inside the prompt;
  * the short convolution on K, V and both sublayer outputs with
    `l_cache` 3, and the dynamic taps on the full layers;
  * attention over depth with `attn_res.block_size` 2 (blocks start at
    layers 0, 2 and 4): a sliding layer mixes one query, a full layer
    three;
  * per-layer head counts (`[4, 4, 2, 4, 4, 2]` over `[2, 1, 2, 2, 1, 1]`
    KV heads);
  * `situ` with beta 1.5 and linear beta 2.0, so both tanh terms
    saturate and SiLU would not match; sigmoid routing over 4 experts,
    top 2, with `exp_probs_b` and `expert_weights_scale` 2.5;
  * `final_logit_softcapping` 5, and `vocab_size` 64 padded over 48
    tokens, so the head's last 16 rows must be dropped.

`--q8` writes the projections, experts, embedding and head as Q8_0
where a row is whole blocks, as a Q8_0 export does, so the quantized
matmuls (Q8_0 activations included) are held to libllama too.

`--bf16` writes the same tensors as BF16 (every row, BF16 has no
blocks), as a BF16 export does: ggml's CPU rounds the activations of a
BF16 matmul to bf16 (`vec_dot_type`), so that rounding is held to
libllama too (#726).

`--loop` writes `inkling2_loop`: layers 2..4 (one sliding, one full)
run 3 times, with controllers whose weights are large enough that the
gates bind (tanh well away from 0), so a loop that ran once, skipped
the controllers, or reused pass 0's cache slots each moves the logits.

`--metal` writes `inkling2_loop` in Q8_0 with heads 128 wide and an
expert width of 32 (whole Q8_0 blocks for `ffn_down_exps`), the shapes
the Metal device run takes (#746); `models/inkling2/metal/tests.rs`
holds the device run to the host body on it. Against libllama it is KL
0 with the default f16 cache and in the oracle's configuration (f32
cache, flash attention off), on Apple silicon and x86 (#759).

`--wide` writes the `--metal` file with every product as wide as
ggml-metal's GEMM needs it, so a prompt of 20 or more tokens rounds in
all of them (#1191): `n_embd` and the expert width 64, controllers of
rank 32, and twelve heads over a relative table 32 wide on the full core
layer, which rounds the table for a single token too. The window is 24
and the table's extent 40, both inside a prompt of 40.

`--chat` writes `inkling2_chat`: the same weights, with the first
entries after `</s>` spelling Inkling's block markers
(`<|message_model|>`, `<|content_thinking|>`, `<|content_text|>`,
`<|end_message|>`) as CONTROL tokens, as the real vocabulary carries
them, so a served reply can be made of blocks (#753).

Weights are pseudo-random from a fixed seed so the files are
byte-stable.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_inkling2_fixture.py OUT.gguf [--loop] [--q8 | --bf16 | --metal | --wide] [--chat]
"""

import sys

import numpy as np

import gguf

N_EMBD = 32
HEAD_DIM = 8
N_HEAD = [4, 4, 2, 4, 4, 2]
N_KV = [2, 1, 2, 2, 1, 1]
SLIDING = [True, False, True, False, True, False]
N_EXPERT = 4
N_EXPERT_USED = 2
N_FF_EXP = 12
N_VOCAB = 48
N_VOCAB_PADDED = 64
CTX = 64
L_CACHE = 3
WINDOW = 3
N_REL = 4
REL_EXTENT = 4
QK_CLIP = 2.5
REL_CLIP = 0.8
LOG_FLOOR = 4
LOG_ALPHA = 0.3
BLOCK = 2
RMS_EPS = 1e-5
LOOP = (2, 4, 3, 4)  # start, end, count, gate rank
SEED = 0x1B2
# The first of 0x201 to 0x204 for which libllama's Metal keeps its tokens
# when the last bit of every F32 weight moves
# (`crates/frink-models/tests/inkling2_metal.rs`).
WIDE_SEED = 0x201
WIDE = False

# What the converter writes as Q8_0 in a Q8_0 export (the real
# Inkling-2-Mini-Q8_0.gguf): the projections, the experts, the embedding
# and the head. Norms, conv kernels, clip scales, the relative table,
# the depth queries, the router and the loop controllers stay F32.
Q8_SUFFIXES = (
    "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
    "attn_gate.weight", "attn_sink_proj.weight", "attn_rel.weight",
    "attn_k_conv_proj.weight", "attn_v_conv_proj.weight",
    "ffn_gate_up_exps.weight", "ffn_down_exps.weight", "token_embd.weight", "output.weight",
)


# Inkling's block markers, in the order `--chat` places them after `</s>`.
CHAT_MARKERS = [
    "<|message_model|>",
    "<|content_thinking|>",
    "<|content_text|>",
    "<|end_message|>",
]


def main(out_path: str, looped: bool, q8: bool, bf16: bool = False, chat: bool = False) -> None:
    arch = "inkling2_loop" if looped else "inkling2"
    n_layer = len(N_HEAD)
    rng = np.random.default_rng(SEED + (1 if looped else 0))

    def rnd(*shape: int, s: float = 0.25) -> np.ndarray:
        if WIDE and shape[-1] >= 32:
            # The narrow files' gain at this width, halved: at full gain the
            # last bit of a weight changes the tokens.
            s *= 0.5 * (32 / shape[-1]) ** 0.5
        return (rng.standard_normal(shape) * s).astype(np.float32)

    def near_one(*shape: int) -> np.ndarray:
        return (1.0 + rnd(*shape, s=0.4)).astype(np.float32)

    w = gguf.GGUFWriter(out_path, arch)
    if q8:
        add_f32 = w.add_tensor

        def add_q8(name, arr, **kw):
            # A row that is not whole Q8_0 blocks stays F32, as the
            # converter leaves it.
            if name.endswith(Q8_SUFFIXES) and arr.shape[-1] % 32 == 0:
                qt = gguf.GGMLQuantizationType.Q8_0
                add_f32(name, gguf.quants.quantize(arr, qt), raw_dtype=qt)
            else:
                add_f32(name, arr, **kw)

        w.add_tensor = add_q8
    elif bf16:
        add_f32 = w.add_tensor

        def add_bf16(name, arr, **kw):
            if name.endswith(Q8_SUFFIXES):
                qt = gguf.GGMLQuantizationType.BF16
                add_f32(name, gguf.quants.quantize(arr, qt), raw_dtype=qt)
            else:
                add_f32(name, arr, **kw)

        w.add_tensor = add_bf16
    k = lambda s: f"{arch}.{s}"  # noqa: E731
    w.add_name(f"frink-{arch}-fixture")
    w.add_block_count(n_layer)
    w.add_context_length(CTX)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(N_FF_EXP)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_KV)
    w.add_key_length(HEAD_DIM)
    w.add_value_length(HEAD_DIM)
    w.add_layer_norm_rms_eps(RMS_EPS)
    w.add_expert_count(N_EXPERT)
    w.add_expert_used_count(N_EXPERT_USED)
    w.add_expert_feed_forward_length(N_FF_EXP)
    w.add_uint32(k("vocab_size"), N_VOCAB_PADDED)
    w.add_uint32(k("vocab_size_unpadded"), N_VOCAB)
    w.add_uint32(k("rope.dimension_count"), 0)
    w.add_sliding_window(WINDOW)
    w.add_array(k("attention.sliding_window_pattern"), SLIDING)
    w.add_uint32(k("shortconv.l_cache"), L_CACHE)
    w.add_float32(k("expert_weights_scale"), 2.5)
    w.add_float32(k("activation.situ_beta"), 1.5)
    w.add_float32(k("activation.situ_linear_beta"), 2.0)
    w.add_uint32(k("attn_res.block_size"), BLOCK)
    w.add_float32(k("final_logit_softcapping"), 5.0)
    w.add_uint32(k("attention.relative_length"), N_REL)
    w.add_uint32(k("attention.relative_extent"), REL_EXTENT)
    w.add_float32(k("attention.qk_clip"), QK_CLIP)
    w.add_float32(k("attention.relative_clip"), REL_CLIP)
    w.add_uint32(k("attention.log_scale_floor"), LOG_FLOOR)
    w.add_float32(k("attention.log_scale_alpha"), LOG_ALPHA)
    if looped:
        start, end, count, rank = LOOP
        w.add_uint32(k("loop.start"), start)
        w.add_uint32(k("loop.end"), end)
        w.add_uint32(k("loop.count"), count)
        w.add_uint32(k("loop.gate_rank"), rank)
        w.add_bool(k("loop.varying"), False)
    w.add_file_type(
        gguf.LlamaFileType.MOSTLY_Q8_0 if q8
        else gguf.LlamaFileType.MOSTLY_BF16 if bf16
        else gguf.LlamaFileType.ALL_F32
    )

    tokens = ["<unk>", "<s>", "</s>"] + [f"tok{i}" for i in range(3, N_VOCAB)]
    n_control = 3
    if chat:
        tokens[3:3 + len(CHAT_MARKERS)] = CHAT_MARKERS
        n_control += len(CHAT_MARKERS)
    w.add_tokenizer_model("llama")
    w.add_token_list(tokens)
    w.add_token_scores([0.0] * N_VOCAB)
    types = [
        gguf.TokenType.CONTROL if i < n_control else gguf.TokenType.NORMAL
        for i in range(N_VOCAB)
    ]
    w.add_token_types([int(t) for t in types])
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)
    w.add_add_bos_token(False)
    w.add_add_eos_token(False)

    # numpy shapes are ggml's `ne` reversed.
    w.add_tensor("token_embd.weight", rnd(N_VOCAB_PADDED, N_EMBD, s=1.0))
    w.add_tensor("token_embd_norm.weight", near_one(N_EMBD))
    w.add_tensor("output.weight", rnd(N_VOCAB_PADDED, N_EMBD))
    w.add_tensor("output_norm.weight", near_one(N_EMBD))
    w.add_tensor("output_res_query.weight", rnd(N_EMBD, s=1.0))

    for i in range(n_layer):
        p = f"blk.{i}."
        nh, nkv = N_HEAD[i], N_KV[i]
        q_w, kv_w = nh * HEAD_DIM, nkv * HEAD_DIM
        extent = WINDOW if SLIDING[i] else REL_EXTENT
        w.add_tensor(p + "attn_q.weight", rnd(q_w, N_EMBD, s=0.6))
        w.add_tensor(p + "attn_k.weight", rnd(kv_w, N_EMBD, s=0.6))
        w.add_tensor(p + "attn_v.weight", rnd(kv_w, N_EMBD))
        w.add_tensor(p + "attn_output.weight", rnd(N_EMBD, q_w))
        w.add_tensor(p + "attn_gate.weight", rnd(q_w, N_EMBD))
        w.add_tensor(p + "attn_q_clip.weight", near_one(nh, HEAD_DIM))
        w.add_tensor(p + "attn_sink_proj.weight", rnd(nh, N_EMBD))
        w.add_tensor(p + "attn_rel.weight", rnd(N_REL * nh, N_EMBD, s=0.6))
        w.add_tensor(p + "attn_rel_bias.weight", rnd(extent, N_REL, s=1.5))
        w.add_tensor(p + "attn_rel_clip.weight", near_one(nh, N_REL))
        w.add_tensor(p + "attn_k_conv.weight", rnd(kv_w, L_CACHE, s=0.8))
        w.add_tensor(p + "attn_v_conv.weight", rnd(kv_w, L_CACHE, s=0.8))
        w.add_tensor(p + "attn_post_conv.weight", rnd(N_EMBD, L_CACHE, s=0.8))
        w.add_tensor(p + "ffn_post_conv.weight", rnd(N_EMBD, L_CACHE, s=0.8))
        if SLIDING[i]:
            w.add_tensor(p + "attn_norm.weight", near_one(N_EMBD))
        else:
            w.add_tensor(p + "attn_q_inp_norm.weight", near_one(N_EMBD))
            w.add_tensor(p + "attn_k_inp_norm.weight", near_one(N_EMBD))
            w.add_tensor(p + "attn_v_inp_norm.weight", near_one(N_EMBD))
            w.add_tensor(p + "attn_k_conv_proj.weight", rnd(L_CACHE * nkv, N_EMBD))
            w.add_tensor(p + "attn_v_conv_proj.weight", rnd(L_CACHE * nkv, N_EMBD))
        if i > 0:
            # One query on a sliding layer (written 1-D, as the converter
            # does), three on a full one.
            q = rnd(N_EMBD, s=1.0) if SLIDING[i] else rnd(3, N_EMBD, s=1.0)
            w.add_tensor(p + "attn_res_query.weight", q)
        w.add_tensor(p + "ffn_res_query.weight", rnd(N_EMBD, s=1.0))
        w.add_tensor(p + "ffn_norm.weight", near_one(N_EMBD))
        w.add_tensor(p + "ffn_gate_inp.weight", rnd(N_EXPERT, N_EMBD, s=0.6))
        # Further apart than two probabilities can be: which experts run is
        # the layer's, not a rounding's.
        bias = (rng.permutation(N_EXPERT) * 1.2).astype(np.float32) if WIDE else rnd(N_EXPERT, s=0.3)
        w.add_tensor(p + "exp_probs_b.bias", bias)
        w.add_tensor(p + "ffn_gate_up_exps.weight", rnd(N_EXPERT, 2 * N_FF_EXP, N_EMBD, s=0.8))
        w.add_tensor(p + "ffn_down_exps.weight", rnd(N_EXPERT, N_EMBD, N_FF_EXP))

    if looped:
        start, end, _, rank = LOOP
        for i in range(start, end):
            p = f"blk.{i}.loop_"
            w.add_tensor(p + "msg_query.weight", rnd(4, N_EMBD, s=1.0))
            for c in ["q", "k", "v", "ffn"]:
                w.add_tensor(p + f"{c}_ctrl_down.weight", rnd(rank, 2 * N_EMBD, s=0.3))
                w.add_tensor(p + f"{c}_ctrl_gain.weight", rnd(N_EMBD, rank, s=0.5))
                w.add_tensor(p + f"{c}_ctrl_forget.weight", rnd(N_EMBD, rank, s=0.5))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    args = sys.argv[1:]
    looped = "--loop" in args
    q8 = "--q8" in args
    bf16 = "--bf16" in args
    if "--metal" in args:
        HEAD_DIM = 128
        N_FF_EXP = 32
        looped = q8 = True
    if "--wide" in args:
        HEAD_DIM = 128
        N_EMBD = N_FF_EXP = 64
        N_HEAD = [2, 2, 2, 12, 2, 2]
        N_KV = [2, 1, 1, 4, 1, 1]
        WINDOW, N_REL, REL_EXTENT = 24, 32, 40
        LOOP = (2, 4, 3, 32)
        CTX = 2048
        looped = q8 = True
        SEED, WIDE = WIDE_SEED, True
    chat = "--chat" in args
    paths = [a for a in args if not a.startswith("--")]
    if len(paths) != 1 or (q8 and bf16):
        sys.exit(__doc__)
    main(paths[0], looped, q8, bf16, chat)
