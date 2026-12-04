#!/usr/bin/env python3
"""Generate the tiny synthetic `muse-spark` GGUF for tests/muse_spark_graphs.rs.

`src/models/muse-spark.cpp` (llama.cpp ee467158) is `muse-glimmer`'s
attention over an iSWA cache with every layer routed through a latent
MoE, and three pieces of its own: a per-channel residual
(`x * alpha + branch * beta`, :153-155,195-197), norms in two new orders
and one new place (each head normed before the gate, :129-133; a
weightless post-attention norm, :145; the post-FFN weight applied BEFORE
its RMS, :191-192), and norms on both sides of the latent experts
(`ffn_pre_exp_norm`, :165; `build_moe_ffn`'s `post_exp_norm`, :184). The
fixture is drawn so each of those is visible in the logits:

  * the residual vectors are drawn per channel from a gate the way the
    converter resolves one (conversion/muse_spark.py:125-140), alpha near
    1 and beta well below it;
  * the heads' magnitudes differ, so the per-head norm is not the
    whole-vector one; `post_ffw_norm` and both expert norms are
    non-uniform, so the weight-first order is not `build_norm`'s;
  * an RMS epsilon of 0.1 and a post-norm epsilon of 0.5, apart, with a
    small `ffn_latent_up`: the FFN branch is normed before the stream, so
    a uniform scale on the experts' weights (`expert_weights_norm`,
    `expert_weights_scale`) shows only through that epsilon;
  * the window ARRAY `[1, 0, 1, 0]` (:17, REQUIRED) with a window of 3
    under the six-token prompt, RoPE on the sliding layers only (:18) at
    `rope.freq_base_swa` 20 (:7, REQUIRED) against a model base of 50,
    and a linear scaling of 2 the sliding layers do NOT take (their scale
    is `llama-hparams.h:173`'s 1);
  * sigmoid routing with `exp_probs_b`, `expert_weights_norm` false and
    `expert_weights_scale` 2.5, all REQUIRED (:11-13,65);
  * `logit_scale` 0.7 and a final softcap of 3 that binds (:8-9,211-217).

`--softmax` writes softmax gating with `expert_weights_norm` true and a
scale of 1. `--no-post-norm-eps` drops `post_norm_epsilon` (:5, REQUIRED)
and `--no-pre-exp-norm` drops layer 0's `ffn_pre_exp_norm` (:70, flag 0);
libllama refuses both files, and so does frink.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_muse_spark_fixture.py OUT.gguf \\
        [--softmax | --no-post-norm-eps | --no-pre-exp-norm]
"""

import sys

import numpy as np

import gguf

ARCH = "muse-spark"

N_EMBD = 32
N_HEAD = 4
N_HEAD_KV = 2
HEAD_DIM = 8
N_VOCAB = 48
CTX = 64
SWA_WINDOW = 3
ROPE_BASE = 50.0
ROPE_BASE_SWA = 20.0
ROPE_LINEAR = 2.0
RMS_EPS = 0.1
POST_NORM_EPS = 0.5
N_EXPERT = 8
N_EXPERT_USED = 2
FF_EXP = 8
LATENT = 16
LOGIT_SCALE = 0.7
SOFTCAP = 3.0

IS_SWA = [True, False, True, False]


def main(out_path: str, softmax: bool, no_post_norm_eps: bool, no_pre_exp_norm: bool) -> None:
    n_layer = len(IS_SWA)
    rng = np.random.default_rng(0x5BA4)

    def rnd(*shape: int, scale: float = 0.25) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def resid_gate() -> tuple[np.ndarray, np.ndarray]:
        # conversion/muse_spark.py:125-140 resolves a learned gate `w`
        # into the pair: beta = sigmoid(w), alpha = sqrt(sigmoid(-w) *
        # (1 + beta)) floored at 1e-3. Drawn per channel around -1.5, so
        # alpha sits near 1 and beta well below it, as a trained gate's do.
        w = rng.normal(-1.5, 0.7, N_EMBD)
        beta = 1.0 / (1.0 + np.exp(-w))
        alpha = np.sqrt(np.maximum(1.0 / (1.0 + np.exp(w)) * (1.0 + beta), 1e-3))
        return alpha.astype(np.float32), beta.astype(np.float32)

    w = gguf.GGUFWriter(out_path, ARCH)
    w.add_name("frink-muse-spark-fixture")
    w.add_block_count(n_layer)
    w.add_context_length(CTX)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(FF_EXP)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    w.add_key_length(HEAD_DIM)
    w.add_value_length(HEAD_DIM)
    w.add_layer_norm_rms_eps(RMS_EPS)
    if not no_post_norm_eps:
        w.add_post_norm_eps(POST_NORM_EPS)
    w.add_rope_freq_base(ROPE_BASE)
    w.add_rope_freq_base_swa(ROPE_BASE_SWA)
    w.add_rope_scaling_type(gguf.RopeScalingType.LINEAR)
    w.add_rope_scaling_factor(ROPE_LINEAR)
    w.add_rope_dimension_count(HEAD_DIM)
    w.add_sliding_window(SWA_WINDOW)
    w.add_sliding_window_pattern(IS_SWA)
    w.add_logit_scale(LOGIT_SCALE)
    w.add_final_logit_softcapping(SOFTCAP)
    w.add_expert_count(N_EXPERT)
    w.add_expert_used_count(N_EXPERT_USED)
    w.add_expert_feed_forward_length(FF_EXP)
    w.add_moe_latent_size(LATENT)
    if softmax:
        w.add_expert_gating_func(gguf.ExpertGatingFuncType.SOFTMAX)
        w.add_expert_weights_norm(True)
        w.add_expert_weights_scale(1.0)
    else:
        w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
        w.add_expert_weights_norm(False)
        w.add_expert_weights_scale(2.5)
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
    # Each V head at its own magnitude, so a norm per head differs from
    # one over the whole row.
    v_head_scale = np.repeat(np.array([0.5, 2.0], dtype=np.float32), HEAD_DIM)[:, None]

    for il in range(n_layer):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", rnd(N_EMBD) + 1.0)
        w.add_tensor(p + "attn_q.weight", rnd(n_embd_q, N_EMBD) * 3.0)
        w.add_tensor(p + "attn_k.weight", rnd(n_embd_kv, N_EMBD) * 3.0)
        w.add_tensor(p + "attn_v.weight", rnd(n_embd_kv, N_EMBD) * v_head_scale)
        w.add_tensor(p + "attn_output.weight", rnd(N_EMBD, n_embd_q))
        w.add_tensor(p + "attn_q_norm.weight", rnd(HEAD_DIM) + 1.0)
        w.add_tensor(p + "attn_k_norm.weight", rnd(HEAD_DIM) + 1.0)
        w.add_tensor(p + "attn_gate.weight", rnd(n_embd_q, N_EMBD, scale=0.6))
        alpha, beta = resid_gate()
        w.add_tensor(p + "attn_resid_alpha.weight", alpha)
        w.add_tensor(p + "attn_resid_beta.weight", beta)

        w.add_tensor(p + "ffn_norm.weight", rnd(N_EMBD) + 1.0)
        w.add_tensor(p + "post_ffw_norm.weight", rnd(N_EMBD, scale=0.5) + 1.0)
        alpha, beta = resid_gate()
        w.add_tensor(p + "ffn_resid_alpha.weight", alpha)
        w.add_tensor(p + "ffn_resid_beta.weight", beta)

        w.add_tensor(p + "ffn_gate_inp.weight", rnd(N_EXPERT, N_EMBD, scale=0.6))
        w.add_tensor(p + "exp_probs_b.bias", rnd(N_EXPERT, scale=0.5))
        w.add_tensor(p + "ffn_latent_down.weight", rnd(LATENT, N_EMBD, scale=0.5))
        if not (no_pre_exp_norm and il == 0):
            w.add_tensor(p + "ffn_pre_exp_norm.weight", rnd(LATENT, scale=0.5) + 1.0)
        w.add_tensor(p + "ffn_post_exp_norm.weight", rnd(LATENT, scale=0.5) + 1.0)
        w.add_tensor(p + "ffn_gate_exps.weight", rnd(N_EXPERT, FF_EXP, LATENT, scale=0.6))
        w.add_tensor(p + "ffn_up_exps.weight", rnd(N_EXPERT, FF_EXP, LATENT, scale=0.6))
        w.add_tensor(p + "ffn_down_exps.weight", rnd(N_EXPERT, LATENT, FF_EXP, scale=0.6))
        w.add_tensor(p + "ffn_latent_up.weight", rnd(N_EMBD, LATENT, scale=0.05))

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
        sys.argv[1] if len(sys.argv) > 1 else "muse-spark-fixture.gguf",
        "--softmax" in flags,
        "--no-post-norm-eps" in flags,
        "--no-pre-exp-norm" in flags,
    )
