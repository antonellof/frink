#!/usr/bin/env python3
"""Generate the tiny synthetic `gemma4-assistant` GGUF that holds frink's
Gemma 4 drafter to libllama, beside `gemma4_tiny.gguf` as its target.

The assistant (`src/models/gemma4-assistant.cpp`) has no K, no V and no
cache: it reads the target's token embeddings, its hidden row after the
final norm, and the K/V of its last sliding and its last full layer. What
the fixture makes bind:

  * widths that all differ: 24 inside, 32 in the target
    (`embedding_length_out`), and 3 query heads over the target's one K/V
    head, which the target reads with 2.
  * both layer kinds, the full one first: its head is 16 wide and the
    sliding one's 8, the target's own. Reading the wrong target layer is a
    width that does not fit.
  * the target's window of 4. The anchor is not in the target's cache, so a
    sliding query sees 3 rows there. A reader that takes 4 moves the scores.
  * `rope_freqs` that are not all one, and other values than the target's.
  * out scales that are not 1.

`--masked` adds the two tensors of the original's masked embedding, which
the converter leaves out. llama.cpp names both and then throws on either, as
it creates them without a shape.

Weights are pseudo-random from a fixed seed so the file is byte-stable.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_gemma4_assistant_fixture.py OUT.gguf [--masked]
"""

import sys

import numpy as np

import gguf
from make_gemma4_fixture import (
    HEAD_DIM_FULL,
    HEAD_DIM_SWA,
    N_HEAD_KV,
    N_VOCAB,
    RMS_EPS,
    ROPE_BASE,
    ROPE_BASE_SWA,
    SWA_WINDOW,
)
from make_gemma4_fixture import N_EMBD as BACKBONE  # the target's width

ARCH = "gemma4-assistant"
N_EMBD = 24
N_HEAD = 3
N_FF = 40
CTX = 64
IS_SWA = [False, True, True]


def main(out_path: str, masked: bool) -> None:
    n_layer = len(IS_SWA)
    rng = np.random.default_rng(0xA5515)

    def rnd(*shape: int, scale: float = 0.25) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def norm(n: int, centre: float = 1.0) -> np.ndarray:
        return (centre + rng.standard_normal(n) * 0.1).astype(np.float32)

    w = gguf.GGUFWriter(out_path, ARCH)
    w.add_name("frink-gemma4-assistant-fixture")
    w.add_block_count(n_layer)
    w.add_nextn_predict_layers(n_layer)
    w.add_context_length(CTX)
    w.add_embedding_length(N_EMBD)
    w.add_embedding_length_out(BACKBONE)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    w.add_key_length(HEAD_DIM_FULL)
    w.add_value_length(HEAD_DIM_FULL)
    w.add_key_length_swa(HEAD_DIM_SWA)
    w.add_value_length_swa(HEAD_DIM_SWA)
    w.add_rope_dimension_count(HEAD_DIM_FULL)
    w.add_uint32(f"{ARCH}.rope.dimension_count_swa", HEAD_DIM_SWA)
    w.add_layer_norm_rms_eps(RMS_EPS)
    w.add_rope_freq_base(ROPE_BASE)
    w.add_rope_freq_base_swa(ROPE_BASE_SWA)
    w.add_sliding_window(SWA_WINDOW)
    w.add_sliding_window_pattern(IS_SWA)
    w.add_shared_kv_layers(n_layer)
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

    w.add_tensor("token_embd.weight", rnd(N_VOCAB, N_EMBD))
    w.add_tensor(
        "rope_freqs.weight",
        np.array([1.0 if i % 3 else 2.0 for i in range(HEAD_DIM_FULL // 2)], dtype=np.float32),
    )
    w.add_tensor("nextn.post_projection.weight", rnd(BACKBONE, N_EMBD))
    w.add_tensor("nextn.pre_projection.weight", rnd(N_EMBD, 2 * BACKBONE))

    for il, swa in enumerate(IS_SWA):
        p = f"blk.{il}."
        hd = HEAD_DIM_SWA if swa else HEAD_DIM_FULL
        w.add_tensor(p + "attn_norm.weight", norm(N_EMBD))
        w.add_tensor(p + "attn_q.weight", rnd(N_HEAD * hd, N_EMBD))
        # As in the target: a small Q norm, so no key takes the softmax whole.
        w.add_tensor(p + "attn_q_norm.weight", norm(hd, 0.3))
        w.add_tensor(p + "attn_output.weight", rnd(N_EMBD, N_HEAD * hd))
        w.add_tensor(p + "post_attention_norm.weight", norm(N_EMBD))
        w.add_tensor(p + "ffn_norm.weight", norm(N_EMBD))
        w.add_tensor(p + "ffn_gate.weight", rnd(N_FF, N_EMBD))
        w.add_tensor(p + "ffn_up.weight", rnd(N_FF, N_EMBD))
        w.add_tensor(p + "ffn_down.weight", rnd(N_EMBD, N_FF))
        w.add_tensor(p + "post_ffw_norm.weight", norm(N_EMBD))
        w.add_tensor(p + "layer_output_scale.weight", np.array([0.7 + 0.1 * il], dtype=np.float32))

    w.add_tensor("output_norm.weight", norm(N_EMBD))
    if masked:
        w.add_tensor("masked_embd_centroids.weight", rnd(4, N_EMBD))
        w.add_tensor("masked_embd_ordering", np.arange(N_VOCAB, dtype=np.int32))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[2:] not in ([], ["--masked"]):
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    main(sys.argv[1], masked=len(sys.argv) == 3)
