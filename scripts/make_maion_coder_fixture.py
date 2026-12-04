#!/usr/bin/env python3
"""Generate the tiny synthetic `maion-coder` GGUF for tests/maion_coder_graphs.rs.

`src/models/maion-coder.cpp` (llama.cpp ee467158) is GQA with per-head
QK RMS norms over an iSWA cache, RoPE on the sliding layers only,
sandwich norms, and a MoE every `interleave_moe_layer_step` layers whose
experts run in a LATENT width: the router reads the normed FFN input,
the experts read `ffn_latent_down` of it, and their weighted sum goes
back up through `ffn_latent_up` (:118-130). The fixture is drawn so
each of those is visible in the logits:

  * the window ARRAY `[1, 0, 1, 0]` (:13-19, REQUIRED, one entry per
    layer) with a window of 3 under the six-token prompt, so the two
    full layers are NoPE and the two sliding ones rotate (:20,96-98);
  * a linear RoPE scaling of 2 the sliding layers keep (:23) and a
    `rope.freq_base_swa` of 20 against a model base of 50 that the graph
    never reads (:22 seeds the sliding base from the model's);
  * `interleave_moe_layer_step` 2 (:6), so layers 1 and 3 route and 0
    and 2 run the dense FFN (:38,51-63,111-131);
  * `moe_latent_size` 16 against an embedding of 32 (:7,31,54-58);
  * softmax routing with `norm_w = true` and no scale (:120-129), with
    the routing keys the graph does NOT read written to their other
    side: `expert_gating_func` sigmoid, `expert_weights_scale` 2.5,
    `expert_weights_norm` false and `leading_dense_block_count` 2;
  * sandwich norms on both branches (:46,49,107,133);
  * an RMS epsilon of 0.25 and a small `ffn_latent_up`: the MoE branch
    is post-normed before it reaches the stream (:133), so a uniform
    scale on the experts' weights (`norm_w`, `w_scale`) shows only
    through the epsilon, and only when the branch is small beside it.

`--step1` writes an interleave step of 1 (every layer routed).
`--no-latent-size` drops `moe_latent_size` (:7, REQUIRED) and
`--short-pattern` writes a window array one entry short (:15-18 throw);
libllama refuses both files, and so does frink.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_maion_coder_fixture.py OUT.gguf \\
        [--step1 | --no-latent-size | --short-pattern]
"""

import sys

import numpy as np

import gguf

ARCH = "maion-coder"

N_EMBD = 32
N_HEAD = 4
N_HEAD_KV = 2
HEAD_DIM = 8
N_VOCAB = 48
CTX = 64
SWA_WINDOW = 3
ROPE_BASE = 50.0
ROPE_BASE_SWA_UNREAD = 20.0
ROPE_LINEAR = 2.0
RMS_EPS = 0.25
N_EXPERT = 8
N_EXPERT_USED = 2
FF_DENSE = 24
FF_EXP = 8
LATENT = 16

IS_SWA = [True, False, True, False]


def main(out_path: str, step1: bool, no_latent_size: bool, short_pattern: bool) -> None:
    n_layer = len(IS_SWA)
    step = 1 if step1 else 2
    rng = np.random.default_rng(0x3A10)

    def rnd(*shape: int, scale: float = 0.25) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    w = gguf.GGUFWriter(out_path, ARCH)
    w.add_name("frink-maion-coder-fixture")
    w.add_block_count(n_layer)
    w.add_context_length(CTX)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(FF_DENSE)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    w.add_key_length(HEAD_DIM)
    w.add_value_length(HEAD_DIM)
    w.add_layer_norm_rms_eps(RMS_EPS)
    w.add_rope_freq_base(ROPE_BASE)
    w.add_rope_freq_base_swa(ROPE_BASE_SWA_UNREAD)
    w.add_rope_scaling_type(gguf.RopeScalingType.LINEAR)
    w.add_rope_scaling_factor(ROPE_LINEAR)
    w.add_rope_dimension_count(HEAD_DIM)
    w.add_sliding_window(SWA_WINDOW)
    w.add_sliding_window_pattern(IS_SWA[:-1] if short_pattern else IS_SWA)
    w.add_expert_count(N_EXPERT)
    w.add_expert_used_count(N_EXPERT_USED)
    w.add_expert_feed_forward_length(FF_EXP)
    w.add_interleave_moe_layer_step(step)
    if not no_latent_size:
        w.add_moe_latent_size(LATENT)
    # Keys maion-coder.cpp never reads, each on the side that would move
    # the logits if it were honoured.
    w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
    w.add_expert_weights_scale(2.5)
    w.add_expert_weights_norm(False)
    w.add_leading_dense_block_count(2)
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

    w.add_tensor("token_embd.weight", rnd(N_VOCAB, N_EMBD, scale=1.0))

    n_embd_q = N_HEAD * HEAD_DIM
    n_embd_kv = N_HEAD_KV * HEAD_DIM

    for il in range(n_layer):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", rnd(N_EMBD) + 1.0)
        w.add_tensor(p + "attn_q.weight", rnd(n_embd_q, N_EMBD) * 3.0)
        w.add_tensor(p + "attn_k.weight", rnd(n_embd_kv, N_EMBD) * 3.0)
        w.add_tensor(p + "attn_v.weight", rnd(n_embd_kv, N_EMBD) * 3.0)
        w.add_tensor(p + "attn_output.weight", rnd(N_EMBD, n_embd_q))
        w.add_tensor(p + "attn_q_norm.weight", rnd(HEAD_DIM) + 1.0)
        w.add_tensor(p + "attn_k_norm.weight", rnd(HEAD_DIM) + 1.0)
        w.add_tensor(p + "post_attention_norm.weight", rnd(N_EMBD) + 1.0)

        w.add_tensor(p + "ffn_norm.weight", rnd(N_EMBD) + 1.0)
        w.add_tensor(p + "post_ffw_norm.weight", rnd(N_EMBD) + 1.0)
        if (il + 1) % step != 0:
            w.add_tensor(p + "ffn_gate.weight", rnd(FF_DENSE, N_EMBD))
            w.add_tensor(p + "ffn_up.weight", rnd(FF_DENSE, N_EMBD))
            w.add_tensor(p + "ffn_down.weight", rnd(N_EMBD, FF_DENSE))
            continue
        w.add_tensor(p + "ffn_gate_inp.weight", rnd(N_EXPERT, N_EMBD, scale=0.6))
        w.add_tensor(p + "ffn_latent_down.weight", rnd(LATENT, N_EMBD, scale=0.5))
        w.add_tensor(p + "ffn_gate_exps.weight", rnd(N_EXPERT, FF_EXP, LATENT, scale=0.6))
        w.add_tensor(p + "ffn_up_exps.weight", rnd(N_EXPERT, FF_EXP, LATENT, scale=0.6))
        w.add_tensor(p + "ffn_down_exps.weight", rnd(N_EXPERT, LATENT, FF_EXP, scale=0.6))
        w.add_tensor(p + "ffn_latent_up.weight", rnd(N_EMBD, LATENT, scale=0.03))

    w.add_tensor("output_norm.weight", rnd(N_EMBD) + 1.0)
    w.add_tensor("output.weight", rnd(N_VOCAB, N_EMBD, scale=0.6))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    flags = sys.argv[2:]
    main(
        sys.argv[1] if len(sys.argv) > 1 else "maion-coder-fixture.gguf",
        "--step1" in flags,
        "--no-latent-size" in flags,
        "--short-pattern" in flags,
    )
