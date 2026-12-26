#!/usr/bin/env python3
"""Generate the tiny synthetic `qwen3` GGUF that frink's q8_0 host K/V
store is held to (#535).

The graph fixtures' heads are 8 or 16 wide, which a q8_0 cache cannot
hold: llama.cpp refuses a K or V head that is not a whole number of
32-element blocks (`llama_init_from_model`). This file's heads are 128
wide, so a q8_0 cache runs on both sides AND llama.cpp's attention
rotation is on at its widest (`llama-kv-cache.cpp`: `n_rot_k` 128, the
largest power of two that divides the head, `n_rot_v` 64): Q and K go
through a 128-point Walsh-Hadamard transform, V and the attention
output through two 64-point ones. A store that skipped the rotation, or
used one width for both, would quantize different values.

Every 2-D matrix whose rows are whole Q8_0 blocks is stored Q8_0 (the
head is the tied embedding), so with `FRINK_CPU_INT_DOT` both engines
run the same integer dots and the decode can be held bit for bit: what
is left to differ is the cache.

`qwen3` graph (`src/models/qwen3.cpp`): RMS attn_norm, per-head
`attn_q_norm` / `attn_k_norm` before NEOX RoPE, SwiGLU, the output
tied to the embedding.
The projections are drawn wide so attention over a six-token prompt is
far from uniform.

`--gemma` writes the same file as a `gemma` one (`src/models/gemma.cpp`),
whose graph scales Q by `1/sqrt(head_dim)` before attention and passes a
scale of 1 (#970). A q8_0 cache quantizes the Q it is handed, so scaling
the score instead gives other values, and its heads are 96 wide because
at a power of four the factor is a power of two and the two orders are
the same bits. No Q or K norm there, a GeGLU, and embeddings scaled by
`sqrt(n_embd)`.

Weights are pseudo-random from a fixed seed so the file is byte-stable.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_kv_q8_fixture.py OUT.gguf [--gemma]

The golden that goes with it is produced by llama.cpp itself
(`crates/frink-models/tests/q8_0_host_kv_exact.rs` says how), not by this
script.
"""

import sys

import numpy as np

import gguf

N_LAYER = 2
N_EMBD = 128
N_HEAD = 4
N_HEAD_KV = 2
N_FF = 128
N_VOCAB = 64
CTX = 256
ROPE_BASE = 10000.0
RMS_EPS = 1e-6


def main(out_path: str, gemma: bool) -> None:
    arch, head_dim = ("gemma", 96) if gemma else ("qwen3", 128)
    rng = np.random.default_rng(0x535)

    def rnd(*shape: int) -> np.ndarray:
        return (rng.standard_normal(shape) * 0.25).astype(np.float32)

    w = gguf.GGUFWriter(out_path, arch)
    w.add_name("frink-kv-q8-fixture")
    w.add_block_count(N_LAYER)
    w.add_context_length(CTX)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    w.add_key_length(head_dim)
    w.add_value_length(head_dim)
    w.add_layer_norm_rms_eps(RMS_EPS)
    w.add_rope_freq_base(ROPE_BASE)
    w.add_rope_dimension_count(head_dim)
    w.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0)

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

    def add(name: str, data: np.ndarray) -> None:
        if data.ndim == 2 and data.shape[1] % 32 == 0:
            q = gguf.GGMLQuantizationType.Q8_0
            w.add_tensor(name, gguf.quants.quantize(data, q), raw_dtype=q)
        else:
            w.add_tensor(name, data)

    add("token_embd.weight", rnd(N_VOCAB, N_EMBD))

    n_embd_q = N_HEAD * head_dim
    n_embd_kv = N_HEAD_KV * head_dim
    for il in range(N_LAYER):
        p = f"blk.{il}."
        add(p + "attn_norm.weight", rnd(N_EMBD) + 1.0)
        add(p + "attn_q.weight", rnd(n_embd_q, N_EMBD) * 2.0)
        add(p + "attn_k.weight", rnd(n_embd_kv, N_EMBD) * 2.0)
        add(p + "attn_v.weight", rnd(n_embd_kv, N_EMBD) * 2.0)
        if not gemma:
            add(p + "attn_q_norm.weight", rnd(head_dim) + 1.5)
            add(p + "attn_k_norm.weight", rnd(head_dim) + 1.5)
        add(p + "attn_output.weight", rnd(N_EMBD, n_embd_q))
        add(p + "ffn_norm.weight", rnd(N_EMBD) + 1.0)
        add(p + "ffn_gate.weight", rnd(N_FF, N_EMBD))
        add(p + "ffn_up.weight", rnd(N_FF, N_EMBD))
        add(p + "ffn_down.weight", rnd(N_EMBD, N_FF))

    add("output_norm.weight", rnd(N_EMBD) + 1.0)
    # No `output.weight`: the head is the tied Q8_0 `token_embd`
    # (`qwen3.cpp` falls back to it). A separate Q8_0 head is a Vulkan
    # matvec of its own outside the layer stack, which the Vulkan decode
    # gate counts as a second submission per pass
    # (`tests/decode_step_graphs/vulkan.rs`); an F32 one is not the same
    # bits as libllama's.

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or sys.argv[2:] not in ([], ["--gemma"]):
        raise SystemExit(__doc__)
    main(sys.argv[1], len(sys.argv) == 3)
