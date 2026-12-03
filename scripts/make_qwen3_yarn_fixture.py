#!/usr/bin/env python3
"""Generate the tiny synthetic `qwen3` YaRN GGUFs used by frink's
YaRN-key coverage test (#699).

At the `ee467158` pin llama.cpp's generic loader reads all four YaRN
keys for EVERY architecture (`src/llama-model.cpp:1737-1740`):
`rope.scaling.yarn_ext_factor`, `yarn_attn_factor`, `yarn_beta_fast`,
`yarn_beta_slow`. At the earlier pin only four graphs read the betas
and none of the generic ones read the other two, so a `qwen3` file that
declared them rotated with the seeded 32 / 1 in frink and with the
declared values upstream. `conversion/base.py:2055-2062` writes the
four keys from any HF YaRN block, so this is a real converter's shape.

One weight set, four files, so the goldens differ ONLY by the keys
under test. Every file declares YaRN factor 4 over an original context
of 64 with a head of 16 (8 rotation bands, base 10000), chosen so that
the correction range moves by whole bands that rotate fast enough to
show inside a six-token prompt:

  --yarn        no beta keys: the seeded 32 / 1 give the band range
                [0, 3].
  --yarn-betas  `yarn_beta_fast = 2`, `yarn_beta_slow = 0.25`: the range
                becomes [1, 4], so band 1 (0.32 rad per position) goes
                from a third interpolated to fully extrapolated.
  --yarn-ext    `yarn_ext_factor = 0.5` (ggml's `rope_yarn` mixes half
                the extrapolated angle back in, `ggml-cpu/ops.cpp:
                6325-6326`) and `yarn_attn_factor = 0.7`, which is DEAD
                here: `get_yarn_attn_factor` recomputes the magnitude
                whenever ext_factor != 0 (`llama-model.cpp:2973-2996`).
  --yarn-ext0   `yarn_ext_factor = 0` and `yarn_attn_factor = 0.7`: plain
                interpolation of every band by the factor, with the key
                as the whole magnitude (`:2973-2975`).
  --yarn-noorig no `rope.scaling.original_context_length` and a
                `context_length` of 4096: llama.cpp measures the ramp
                against `context_length` (`llama-model.cpp:1707-1708`),
                which moves the band range to [2, 6]; frink ran this
                file unscaled before #712.

`qwen3` graph (`src/models/qwen3.cpp`): RMS attn_norm, per-head
`attn_q_norm` / `attn_k_norm` before NEOX RoPE, SwiGLU, untied output.

Weights are pseudo-random from a fixed seed so every file is
byte-stable.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_qwen3_yarn_fixture.py OUT.gguf VARIANT

The golden logits that go with each file are produced by llama.cpp
itself (tools/oracle/goldens.tsv), not by this script.
"""

import sys

import numpy as np

import gguf

ARCH = "qwen3"

N_LAYER = 2
N_EMBD = 32
N_HEAD = 4
N_HEAD_KV = 2
HEAD_DIM = 16
N_FF = 48
N_VOCAB = 48
CTX = 256
ORIG_CTX = 64
YARN_FACTOR = 4.0
ROPE_BASE = 10000.0
RMS_EPS = 1e-6

VARIANTS = ("--yarn", "--yarn-betas", "--yarn-ext", "--yarn-ext0", "--yarn-noorig")
NOORIG_CTX = 4096


def main(out_path: str, variant: str) -> None:
    if variant not in VARIANTS:
        raise SystemExit(f"variant must be one of {VARIANTS}, got {variant!r}")
    rng = np.random.default_rng(0x0A0E3)

    def rnd(*shape: int) -> np.ndarray:
        return (rng.standard_normal(shape) * 0.25).astype(np.float32)

    w = gguf.GGUFWriter(out_path, ARCH)
    w.add_name("frink-qwen3-yarn-fixture")
    w.add_block_count(N_LAYER)
    w.add_context_length(NOORIG_CTX if variant == "--yarn-noorig" else CTX)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    w.add_key_length(HEAD_DIM)
    w.add_value_length(HEAD_DIM)
    w.add_layer_norm_rms_eps(RMS_EPS)
    w.add_rope_freq_base(ROPE_BASE)
    w.add_rope_dimension_count(HEAD_DIM)
    w.add_file_type(gguf.LlamaFileType.ALL_F32)

    w.add_rope_scaling_type(gguf.RopeScalingType.YARN)
    w.add_rope_scaling_factor(YARN_FACTOR)
    if variant != "--yarn-noorig":
        w.add_rope_scaling_orig_ctx_len(ORIG_CTX)
    if variant == "--yarn-betas":
        w.add_rope_scaling_yarn_beta_fast(2.0)
        w.add_rope_scaling_yarn_beta_slow(0.25)
    if variant == "--yarn-ext":
        w.add_rope_scaling_yarn_ext_factor(0.5)
        w.add_rope_scaling_yarn_attn_factor(0.7)
    if variant == "--yarn-ext0":
        w.add_rope_scaling_yarn_ext_factor(0.0)
        w.add_rope_scaling_yarn_attn_factor(0.7)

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

    w.add_tensor("token_embd.weight", rnd(N_VOCAB, N_EMBD))

    n_embd_q = N_HEAD * HEAD_DIM
    n_embd_kv = N_HEAD_KV * HEAD_DIM
    for il in range(N_LAYER):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", rnd(N_EMBD) + 1.0)
        # Projections drawn wide so attention over six tokens is far
        # from uniform and a moved band changes the logits visibly.
        w.add_tensor(p + "attn_q.weight", rnd(n_embd_q, N_EMBD) * 4.0)
        w.add_tensor(p + "attn_k.weight", rnd(n_embd_kv, N_EMBD) * 4.0)
        w.add_tensor(p + "attn_v.weight", rnd(n_embd_kv, N_EMBD) * 4.0)
        w.add_tensor(p + "attn_q_norm.weight", rnd(HEAD_DIM) + 1.5)
        w.add_tensor(p + "attn_k_norm.weight", rnd(HEAD_DIM) + 1.5)
        w.add_tensor(p + "attn_output.weight", rnd(N_EMBD, n_embd_q))
        w.add_tensor(p + "ffn_norm.weight", rnd(N_EMBD) + 1.0)
        w.add_tensor(p + "ffn_gate.weight", rnd(N_FF, N_EMBD))
        w.add_tensor(p + "ffn_up.weight", rnd(N_FF, N_EMBD))
        w.add_tensor(p + "ffn_down.weight", rnd(N_EMBD, N_FF))

    w.add_tensor("output_norm.weight", rnd(N_EMBD) + 1.0)
    w.add_tensor("output.weight", rnd(N_VOCAB, N_EMBD))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
