#!/usr/bin/env python3
"""Generate the tiny synthetic `llama` LongRoPE GGUFs used by frink's
LongRoPE-pick coverage test (#712).

`llama.cpp:61-67` creates `rope_factors_long.weight` and
`rope_factors_short.weight` (`TENSOR_NOT_REQUIRED`, each on its own)
when `rope.scaling.type` is `longrope`, and the graph rotates by
`llama_model::get_rope_factors` (`llama-model.cpp:3006-3019` at
`ee467158`):

    rope_freqs present        -> rope_freqs
    n_ctx_seq > n_ctx_orig    -> rope_long   (nullptr when absent)
    otherwise                 -> rope_short  (nullptr when absent)

with `hparams.n_ctx_orig_yarn` = `rope.scaling.original_context_length`,
seeded from `context_length` when the key is absent
(`llama-model.cpp:1707-1708`). frink read the key alone and fell back
from a missing set to the other one, so two of these files rotated
differently there.

The reference dumper runs `n_ctx = 128`, which libllama pads to
`n_ctx_seq = 256` (`llama-context.cpp:395-398`). One weight set, four
files, `context_length 4096` in each:

  --orig-long      `original_context_length 64`, both sets: 256 > 64,
                   the LONG set (what frink already did).
  --no-orig        no `original_context_length`, both sets: the
                   threshold is `context_length` 4096, so the SHORT set
                   (frink applied none).
  --long-missing   `original_context_length 64`, the short set only:
                   NO factors (frink applied the short set).
  --short-missing  `original_context_length 4096`, the long set only:
                   NO factors (frink applied the long set).

The two sets differ from each other and from 1 on the fast bands, which
turn far enough over a six-token prompt to move the logits.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_longrope_fixture.py OUT.gguf VARIANT

The golden logits that go with each file are produced by llama.cpp
itself (tools/oracle/goldens.tsv), not by this script.
"""

import sys

import numpy as np

import gguf

ARCH = "llama"

N_LAYER = 2
N_EMBD = 64  # llama derives head_dim = N_EMBD / N_HEAD = HEAD_DIM
N_HEAD = 4
N_HEAD_KV = 2
HEAD_DIM = 16
N_FF = 48
N_VOCAB = 48
CTX = 4096
ROPE_BASE = 10000.0
RMS_EPS = 1e-6

LONG = [4.0, 3.0, 2.5, 2.0, 1.5, 1.0, 1.0, 1.0]
SHORT = [0.5, 0.75, 1.5, 1.25, 1.0, 1.0, 1.0, 1.0]

# variant: (original_context_length or None, long, short)
VARIANTS = {
    "--orig-long": (64, True, True),
    "--no-orig": (None, True, True),
    "--long-missing": (64, False, True),
    "--short-missing": (4096, True, False),
}


def main(out_path: str, variant: str) -> None:
    if variant not in VARIANTS:
        raise SystemExit(f"variant must be one of {tuple(VARIANTS)}, got {variant!r}")
    orig, long_set, short_set = VARIANTS[variant]
    rng = np.random.default_rng(0x712)

    def rnd(*shape: int) -> np.ndarray:
        return (rng.standard_normal(shape) * 0.25).astype(np.float32)

    w = gguf.GGUFWriter(out_path, ARCH)
    w.add_name("frink-llama-longrope-fixture")
    w.add_block_count(N_LAYER)
    w.add_context_length(CTX)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    w.add_layer_norm_rms_eps(RMS_EPS)
    w.add_rope_freq_base(ROPE_BASE)
    w.add_rope_dimension_count(HEAD_DIM)
    w.add_file_type(gguf.LlamaFileType.ALL_F32)

    w.add_rope_scaling_type(gguf.RopeScalingType.LONGROPE)
    if orig is not None:
        w.add_rope_scaling_orig_ctx_len(orig)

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
    if long_set:
        w.add_tensor("rope_factors_long.weight", np.array(LONG, dtype=np.float32))
    if short_set:
        w.add_tensor("rope_factors_short.weight", np.array(SHORT, dtype=np.float32))

    n_embd_q = N_HEAD * HEAD_DIM
    n_embd_kv = N_HEAD_KV * HEAD_DIM
    for il in range(N_LAYER):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", rnd(N_EMBD) + 1.0)
        # Q and K drawn a little wide so a changed band moves the
        # logits visibly. Not wider: `llama` has no QK norm, and at 4x
        # the attention logits were large enough that Metal's f16 KV and
        # half-staged prefill GEMM put its 32-step decode 0.3 from the
        # CPU's (`decode_step_graphs`' METAL_DECODE_TOL is 0.2).
        w.add_tensor(p + "attn_q.weight", rnd(n_embd_q, N_EMBD) * 1.5)
        w.add_tensor(p + "attn_k.weight", rnd(n_embd_kv, N_EMBD) * 1.5)
        w.add_tensor(p + "attn_v.weight", rnd(n_embd_kv, N_EMBD) * 1.0)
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
