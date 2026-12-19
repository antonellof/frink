#!/usr/bin/env python3
"""Generate a tiny synthetic `llama` GGUF whose matmuls run one K-quant
(or Q4_1 or Q5_1), for the oracle's parity rows (#895).

The other fixtures are 24 to 64 wide, and a K-quant row is a multiple of
256, so none of them could hold frink's K-quant dots to libllama's. Here
`n_embd` is 256 and every weight whose rows are `n_embd` long is `--kind`:

  * `attn_q` 32 rows, `attn_k` and `attn_v` 16, `ffn_gate` and `ffn_up` 24:
    whole groups of eight, which ggml's AVX2 and ARM builds repack for Q4_K;
  * `output` 44 rows, the vocabulary: not a multiple of eight, so
    `ggml_vec_dot_*` for every row.

`parity.py`'s six-token prompt is one full quad of activations and two
past it, which ggml gives to its GEMM and its GEMV, and the decode steps
are all GEMV. `attn_output` and `ffn_down` (32 and 24 wide, too narrow to
quantize) and `token_embd` are F16, whose dots the F16 fixtures hold.

gguf-py cannot encode a K-quant, so the blocks are random bytes with the
scale fields set: every code and every sub-block scale occurs, and the
f16 scales are chosen for a standard deviation near that of the other
fixtures' weights.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_kquant_fixture.py OUT.gguf --kind Q4_K

The parity rows read libllama at run time; there is no golden file.
"""

import sys

import numpy as np

import gguf

N_LAYER = 2
N_EMBD = 256
N_HEAD = 4
N_HEAD_KV = 2
HEAD_DIM = 8
N_FF = 24
N_VOCAB = 44

# Per kind: byte offsets of `d` and of the min (or None), and the min that
# centres uniformly random codes, in units of `d`. The K-quant min is
# subtracted after a random sub-block scale of its own; the legacy one is
# added.
KINDS = {
    "Q2_K": (80, 82, 1.5),
    "Q3_K": (108, None, 0.0),
    "Q4_K": (0, 2, 7.5),
    "Q5_K": (0, 2, 15.5),
    "Q6_K": (208, None, 0.0),
    "Q4_1": (0, 2, -7.5),
    "Q5_1": (0, 2, -15.5),
}


def blocks(rng, kind: str, rows: int, std: float) -> np.ndarray:
    """`rows` rows of N_EMBD random weights in `kind`, as raw bytes."""
    qtype = gguf.GGMLQuantizationType[kind]
    elems, size = gguf.GGML_QUANT_SIZES[qtype]
    at_d, at_m, centre = KINDS[kind]
    n = rows * N_EMBD // elems
    raw = rng.integers(0, 256, (n, size), dtype=np.uint8)

    def scales(d: np.ndarray) -> None:
        for at, v in ((at_d, d), (at_m, d * centre)):
            if at is not None:
                raw[:, at : at + 2] = v.astype("<f2").view(np.uint8).reshape(n, 2)

    # One pass at a known scale to learn the spread, then the real one,
    # each block a little different so that no scale is shared.
    scales(np.full(n, 2.0**-6, dtype=np.float32))
    unit = gguf.quants.dequantize(raw.reshape(rows, -1), qtype).std() * 2.0**6
    scales((std / unit * rng.uniform(0.7, 1.3, n)).astype(np.float32))
    return raw.reshape(rows, -1)


def main(out_path: str, kind: str) -> None:
    rng = np.random.default_rng(0x0895)
    qtype = gguf.GGMLQuantizationType[kind]

    def f32(*shape: int, std: float = 0.25) -> np.ndarray:
        return (rng.standard_normal(shape) * std).astype(np.float32)

    w = gguf.GGUFWriter(out_path, "llama")
    w.add_name(f"frink-kquant-fixture-{kind}")
    w.add_block_count(N_LAYER)
    w.add_context_length(64)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    w.add_key_length(HEAD_DIM)
    w.add_value_length(HEAD_DIM)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_rope_freq_base(10000.0)
    w.add_rope_dimension_count(HEAD_DIM)

    w.add_tokenizer_model("llama")
    w.add_token_list(["<unk>", "<s>", "</s>"] + [f"tok{i}" for i in range(3, N_VOCAB)])
    w.add_token_scores([0.0] * N_VOCAB)
    w.add_token_types(
        [int(gguf.TokenType.CONTROL if i < 3 else gguf.TokenType.NORMAL) for i in range(N_VOCAB)]
    )
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)
    w.add_add_bos_token(False)
    w.add_add_eos_token(False)

    def quantized(name: str, rows: int, std: float) -> None:
        w.add_tensor(name, blocks(rng, kind, rows, std), raw_dtype=qtype)

    w.add_tensor("token_embd.weight", f32(N_VOCAB, N_EMBD).astype(np.float16))
    for il in range(N_LAYER):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", 1.0 + f32(N_EMBD))
        quantized(p + "attn_q.weight", N_HEAD * HEAD_DIM, 0.25)
        quantized(p + "attn_k.weight", N_HEAD_KV * HEAD_DIM, 0.25)
        quantized(p + "attn_v.weight", N_HEAD_KV * HEAD_DIM, 0.1)
        w.add_tensor(p + "attn_output.weight", f32(N_EMBD, N_HEAD * HEAD_DIM).astype(np.float16))
        w.add_tensor(p + "ffn_norm.weight", 1.0 + f32(N_EMBD))
        quantized(p + "ffn_gate.weight", N_FF, 0.1)
        quantized(p + "ffn_up.weight", N_FF, 0.1)
        w.add_tensor(p + "ffn_down.weight", f32(N_EMBD, N_FF).astype(np.float16))
    w.add_tensor("output_norm.weight", 1.0 + f32(N_EMBD))
    quantized("output.weight", N_VOCAB, 0.1)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[2] != "--kind" or sys.argv[3] not in KINDS:
        sys.exit(f"usage: {sys.argv[0]} OUT.gguf --kind {{{','.join(KINDS)}}}")
    main(sys.argv[1], sys.argv[3])
