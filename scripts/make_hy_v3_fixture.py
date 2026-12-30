#!/usr/bin/env python3
"""Generate the tiny synthetic `hy_v3` GGUFs used by
`crates/frink-models/tests/hy_v3_graphs.rs`.

`src/models/hy-v3.cpp` (HY V3) is a text model: pre-norm GQA with
REQUIRED per-head Q and K norms before NEOX RoPE (`:52-53,133-137`), and
an FFN that is dense or routed PER LAYER. What the fixture is drawn to
tell apart:

  * a layer is dense when the FILE has no `ffn_gate_inp` for it
    (`:63,157`), and no key says which: the converter writes no
    `leading_dense_block_count` (`conversion/hunyuan.py:398-410`). Layers
    0 AND 2 are dense, so no leading prefix gives the same model;
  * the selection bias is named `blk.N.exp_probs_b`, with NO `.bias`
    suffix (`:59`; every other graph has one), and is drawn large enough
    to reorder the top-k;
  * the shared expert has its own width (`expert_shared_feed_forward_length`,
    `:6,43`), 24 against the experts' 16;
  * `expert_weights_scale` 2.5 and `expert_weights_norm` true (`:8-9`);
  * NO `expert_gating_func` key: `:12-14` seed SIGMOID.

Variants:

  --mtp            one NextN block past the trunk (`:74-90`), as the
                   converter appends it. The trunk is the same file, so
                   the golden is the same
  --softmax        softmax gating (1), no `expert_weights_norm` (false,
                   `llama-hparams.h`), no scale, no `output.weight`
                   (`:33-36`), and a `leading_dense_block_count` of 3
                   that nothing upstream reads
  --suffixed-bias  `blk.1.exp_probs_b.bias`, which the graph never
                   creates: libllama refuses the file (refusal evidence)
  --no-q-norm      no `blk.1.attn_q_norm.weight` (`:52`, required)

Weights are pseudo-random from a fixed seed so the file is byte-stable.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_hy_v3_fixture.py OUT.gguf [variant]

The golden values that go with it are produced by llama.cpp itself
(see `scripts/gptoss_reference_logits.cpp`), not by this script.
"""

import sys

import numpy as np

import gguf

ARCH = "hy_v3"

N_LAYER = 4
DENSE_LAYERS = (0, 2)
N_EMBD = 32
N_HEAD = 4
N_HEAD_KV = 2
HEAD_DIM = 8
N_FF = 48
N_FF_EXP = 16
N_FF_SHEXP = 24
N_EXPERT = 6
N_EXPERT_USED = 2
N_VOCAB = 48
CTX = 64
ROPE_BASE = 10000.0
RMS_EPS = 1e-5
EXPERT_WEIGHTS_SCALE = 2.5

VARIANTS = ("", "--mtp", "--softmax", "--suffixed-bias", "--no-q-norm")


def main(out_path: str, variant: str) -> None:
    mtp = variant == "--mtp"
    softmax = variant == "--softmax"
    rng = np.random.default_rng(0x4833)

    def rnd(*shape: int) -> np.ndarray:
        return (rng.standard_normal(shape) * 0.25).astype(np.float32)

    w = gguf.GGUFWriter(out_path, ARCH)
    w.add_name("frink-hy-v3-fixture")
    w.add_block_count(N_LAYER + int(mtp))
    w.add_context_length(CTX)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    w.add_key_length(HEAD_DIM)
    w.add_value_length(HEAD_DIM)
    w.add_layer_norm_rms_eps(RMS_EPS)
    w.add_rope_freq_base(ROPE_BASE)
    w.add_expert_count(N_EXPERT)
    w.add_expert_used_count(N_EXPERT_USED)
    w.add_expert_feed_forward_length(N_FF_EXP)
    w.add_expert_shared_feed_forward_length(N_FF_SHEXP)
    if softmax:
        w.add_expert_gating_func(gguf.ExpertGatingFuncType.SOFTMAX)
        w.add_leading_dense_block_count(3)
    else:
        w.add_expert_weights_scale(EXPERT_WEIGHTS_SCALE)
        w.add_expert_weights_norm(True)
    if mtp:
        w.add_nextn_predict_layers(1)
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

    w.add_tensor("token_embd.weight", rnd(N_VOCAB, N_EMBD) * 4.0)

    n_embd_q = N_HEAD * HEAD_DIM
    n_embd_kv = N_HEAD_KV * HEAD_DIM

    def block(il: int, dense: bool) -> None:
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", rnd(N_EMBD) + 1.0)
        w.add_tensor(p + "attn_q.weight", rnd(n_embd_q, N_EMBD))
        w.add_tensor(p + "attn_k.weight", rnd(n_embd_kv, N_EMBD))
        w.add_tensor(p + "attn_v.weight", rnd(n_embd_kv, N_EMBD))
        w.add_tensor(p + "attn_output.weight", rnd(N_EMBD, n_embd_q))
        q_norm = rnd(HEAD_DIM) + 1.0
        if not (variant == "--no-q-norm" and il == 1):
            w.add_tensor(p + "attn_q_norm.weight", q_norm)
        w.add_tensor(p + "attn_k_norm.weight", rnd(HEAD_DIM) + 1.0)
        w.add_tensor(p + "ffn_norm.weight", rnd(N_EMBD) + 1.0)

        if dense:
            w.add_tensor(p + "ffn_gate.weight", rnd(N_FF, N_EMBD))
            w.add_tensor(p + "ffn_up.weight", rnd(N_FF, N_EMBD))
            w.add_tensor(p + "ffn_down.weight", rnd(N_EMBD, N_FF))
            return

        w.add_tensor(p + "ffn_gate_inp.weight", rnd(N_EXPERT, N_EMBD) * 2.0)
        suffix = ".bias" if variant == "--suffixed-bias" and il == 1 else ""
        w.add_tensor(
            p + "exp_probs_b" + suffix,
            (rng.standard_normal(N_EXPERT) * 0.6).astype(np.float32),
        )
        w.add_tensor(p + "ffn_gate_exps.weight", rnd(N_EXPERT, N_FF_EXP, N_EMBD))
        w.add_tensor(p + "ffn_up_exps.weight", rnd(N_EXPERT, N_FF_EXP, N_EMBD))
        w.add_tensor(p + "ffn_down_exps.weight", rnd(N_EXPERT, N_EMBD, N_FF_EXP))

        w.add_tensor(p + "ffn_gate_shexp.weight", rnd(N_FF_SHEXP, N_EMBD))
        w.add_tensor(p + "ffn_up_shexp.weight", rnd(N_FF_SHEXP, N_EMBD))
        w.add_tensor(p + "ffn_down_shexp.weight", rnd(N_EMBD, N_FF_SHEXP))

    for il in range(N_LAYER):
        block(il, il in DENSE_LAYERS)

    w.add_tensor("output_norm.weight", rnd(N_EMBD) + 1.0)
    output = rnd(N_VOCAB, N_EMBD)
    if not softmax:
        w.add_tensor("output.weight", output)

    if mtp:
        # Drawn after the trunk, so the trunk is the plain fixture's.
        p = f"blk.{N_LAYER}."
        block(N_LAYER, False)
        w.add_tensor(p + "nextn.eh_proj.weight", rnd(N_EMBD, 2 * N_EMBD))
        w.add_tensor(p + "nextn.enorm.weight", rnd(N_EMBD) + 1.0)
        w.add_tensor(p + "nextn.hnorm.weight", rnd(N_EMBD) + 1.0)
        w.add_tensor(p + "nextn.shared_head_norm.weight", rnd(N_EMBD) + 1.0)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    args = sys.argv[1:]
    out = args[0] if args else "hy_v3-fixture.gguf"
    variant = args[1] if len(args) > 1 else ""
    if variant not in VARIANTS:
        sys.exit(f"unknown variant {variant}")
    main(out, variant)
