#!/usr/bin/env python3
"""Generate the tiny synthetic `ergo` GGUFs used by
`crates/frink-models/tests/ergo_graphs.rs`.

`src/models/ergo.cpp` is a sandwich-normed iSWA decoder, NoPE on its full
layers, with leading dense layers and then routed ones. What it has that
no other graph does, and what this fixture draws so each one moves the
logits:

  * the residual STREAM scaled per channel, `branch + x * scale`
    (`:45,55,133,180`), the scale drawn as `conversion/ergo.py` resolves a
    learned gate `w`: `sqrt(1 + sigmoid(w)) * exp(-0.5 * softplus(w))`,
    with `sigmoid(w)` merged into the post norm's weight;
  * each routed expert's output normed and then multiplied by ITS OWN row
    of `ffn_post_exp_norm` `{n_embd, n_expert}` (`:68,161`,
    `llama-graph.cpp:2802-2816`), the rows far apart, and the shared
    expert's output normed by `ffn_post_shexp_norm` (`:72,170`);
  * a PER-LAYER expert width (`:6,61`): `expert_feed_forward_length` an
    array whose routed entries differ;
  * ungated ReLU-squared everywhere: the dense lead layer, the routed
    experts and the shared expert (`:140-169`);
  * sigmoid routing with `exp_probs_b`, `expert_weights_norm` true and
    `expert_weights_scale` 2.5 (`:8-14`);
  * the window: an ARRAY `(il + 1) % 4 != 0`, as the converter writes it,
    with a window of 3 under the six-token prompt; RoPE on the sliding
    layers only (`:25`) at the model's base, with a `rope.freq_base_swa`
    of 20 that the graph never reads (`:26`).

Variants:

  --period            no window array, the scalar pattern 2 instead:
                      `load_swa_pattern` (`llama-model.cpp:4367-4374`)
                      reads it, so every other layer is full
  --shared-count-0    `expert_shared_count` 0: the graph never reads it
                      and creates the shared expert anyway, so this file is
                      the default one to libllama
  --dense-overflow    `leading_dense_block_count` above the layer count:
                      `:16-18` throws (refusal evidence)
  --no-exp-norm       layer 2 without `ffn_post_exp_norm` (`:68`, flag 0):
                      libllama refuses the file (refusal evidence)

Weights are pseudo-random from a fixed seed so the files are byte-stable,
and the seed is one whose every greedy step over the 32-step decode leads
its runner-up by a clear margin.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_ergo_fixture.py OUT.gguf [variant]

The golden values that go with it are produced by llama.cpp itself
(see `scripts/gptoss_reference_logits.cpp`), not by this script.
"""

import sys

import numpy as np

import gguf

ARCH = "ergo"

N_EMBD = 32
N_HEAD = 4
N_KV = 2
HEAD_DIM = 8
N_VOCAB = 48
CTX = 64
N_LAYER = 5
N_DENSE = 1
N_FF = 20
# One entry per layer, the dense layer's unread (`n_ff_exp(il)` is asked
# on routed layers only).
N_FF_EXP = [16, 16, 24, 8, 16]
N_FF_SHEXP = 12
N_EXPERT = 4
N_EXPERT_USED = 2
WINDOW = 3
EVERY_N = 4
ROPE_BASE = 50.0
ROPE_BASE_SWA = 20.0
RMS_EPS = 1e-5
SEED = 1


def main(out_path: str, variant: str) -> None:
    rng = np.random.default_rng(SEED)

    def rnd(*shape: int, scale: float = 0.3) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def gate() -> tuple[np.ndarray, np.ndarray]:
        # conversion/ergo.py: out = sigmoid(w) * branch
        #   + sqrt(1 + sigmoid(w)) * exp(-0.5 * softplus(w)) * residual,
        # the first factor merged into the post norm, the second the scale.
        w = rng.normal(-1.0, 0.8, N_EMBD)
        s = 1.0 / (1.0 + np.exp(-w))
        scale = np.sqrt(1.0 + s) * np.exp(-0.5 * np.log1p(np.exp(w)))
        return s.astype(np.float32), scale.astype(np.float32)

    w = gguf.GGUFWriter(out_path, ARCH)
    w.add_name("frink-ergo-fixture")
    w.add_block_count(N_LAYER)
    w.add_context_length(CTX)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_KV)
    w.add_key_length(HEAD_DIM)
    w.add_value_length(HEAD_DIM)
    w.add_layer_norm_rms_eps(RMS_EPS)
    w.add_rope_freq_base(ROPE_BASE)
    w.add_rope_freq_base_swa(ROPE_BASE_SWA)
    w.add_rope_dimension_count(HEAD_DIM)
    w.add_sliding_window(WINDOW)
    if variant == "--period":
        w.add_sliding_window_pattern(2)
    else:
        w.add_sliding_window_pattern([(il + 1) % EVERY_N != 0 for il in range(N_LAYER)])
    w.add_leading_dense_block_count(N_LAYER + 1 if variant == "--dense-overflow" else N_DENSE)
    w.add_expert_count(N_EXPERT)
    w.add_expert_used_count(N_EXPERT_USED)
    w.add_array(f"{ARCH}.expert_feed_forward_length", N_FF_EXP)
    w.add_expert_shared_feed_forward_length(N_FF_SHEXP)
    w.add_expert_shared_count(0 if variant == "--shared-count-0" else 1)
    w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
    w.add_expert_weights_norm(True)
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

    n_q = N_HEAD * HEAD_DIM
    n_kv = N_KV * HEAD_DIM
    for il in range(N_LAYER):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", rnd(N_EMBD) + 1.0)
        w.add_tensor(p + "attn_q.weight", rnd(n_q, N_EMBD, scale=0.6))
        w.add_tensor(p + "attn_k.weight", rnd(n_kv, N_EMBD, scale=0.6))
        w.add_tensor(p + "attn_v.weight", rnd(n_kv, N_EMBD, scale=0.6))
        w.add_tensor(p + "attn_output.weight", rnd(N_EMBD, n_q))
        w.add_tensor(p + "attn_q_norm.weight", rnd(HEAD_DIM) + 1.0)
        w.add_tensor(p + "attn_k_norm.weight", rnd(HEAD_DIM) + 1.0)
        s, scale = gate()
        w.add_tensor(p + "post_attention_norm.weight", (rnd(N_EMBD) + 1.0) * s)
        w.add_tensor(p + "attn_resid_scale.weight", scale)

        w.add_tensor(p + "ffn_norm.weight", rnd(N_EMBD) + 1.0)
        s, scale = gate()
        w.add_tensor(p + "post_ffw_norm.weight", (rnd(N_EMBD) + 1.0) * s)
        w.add_tensor(p + "ffn_resid_scale.weight", scale)

        if il < N_DENSE:
            w.add_tensor(p + "ffn_up.weight", rnd(N_FF, N_EMBD, scale=0.5))
            w.add_tensor(p + "ffn_down.weight", rnd(N_EMBD, N_FF, scale=0.5))
            continue
        ff = N_FF_EXP[il]
        w.add_tensor(p + "ffn_gate_inp.weight", rnd(N_EXPERT, N_EMBD, scale=0.6))
        w.add_tensor(p + "exp_probs_b.bias", rnd(N_EXPERT, scale=0.5))
        w.add_tensor(p + "ffn_up_exps.weight", rnd(N_EXPERT, ff, N_EMBD, scale=0.5))
        w.add_tensor(p + "ffn_down_exps.weight", rnd(N_EXPERT, N_EMBD, ff, scale=0.5))
        if not (variant == "--no-exp-norm" and il == 2):
            # One row per expert, far apart, so a row of another expert
            # (or one row for all) moves the logits.
            rows = rnd(N_EXPERT, N_EMBD, scale=0.4) + np.linspace(0.3, 1.8, N_EXPERT)[:, None]
            w.add_tensor(p + "ffn_post_exp_norm.weight", rows.astype(np.float32))
        w.add_tensor(p + "ffn_up_shexp.weight", rnd(N_FF_SHEXP, N_EMBD, scale=0.5))
        w.add_tensor(p + "ffn_down_shexp.weight", rnd(N_EMBD, N_FF_SHEXP, scale=0.5))
        w.add_tensor(p + "ffn_post_shexp_norm.weight", rnd(N_EMBD, scale=0.4) + 0.8)

    w.add_tensor("output_norm.weight", rnd(N_EMBD) + 1.0)
    w.add_tensor("output.weight", rnd(N_VOCAB, N_EMBD, scale=0.6))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0] if args else "ergo-fixture.gguf", args[1] if len(args) > 1 else "")
