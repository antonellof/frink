#!/usr/bin/env python3
"""Generate a tiny synthetic `llama` GGUF whose matmuls run one K-quant
(or Q4_1, Q5_1, Q1_0, Q2_0, TQ2_0 or NVFP4), for the oracle's parity rows (#895).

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
quantize) and `token_embd` are F16, whose dots the F16 fixtures hold. For
`LOW_BIT` the embedding is `--kind` as well, so its lookup is held too
(#1093).

`NVFP4` (#1093) differs in three ways. Its weights have their `.scale`, no
two alike and none of them one, and so has the F16 `attn_output`; `attn_q` has
an `.input_scale` too. The FFN is 64 wide, a block, so `ffn_down` is NVFP4.
And llama.cpp has nowhere to put the scale of a looked-up row, so
`token_embd` stays F16. `--tied` leaves `output` out, and `--experts N` routes
the FFN, with a scale an expert.

gguf-py cannot encode a K-quant, so the blocks are random bytes with the
scale fields set: every code and every sub-block scale occurs, and the
f16 scales are chosen for a standard deviation near that of the other
fixtures' weights.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_kquant_fixture.py OUT.gguf --kind Q4_K

`--kind F16` is for a fixture that must decode the same whether or not the
integer dot is on (`FRINK_CPU_INT_DOT`), as in a library test, where it is off.
`--suppress=7,9` also writes `tokenizer.ggml.suppress_tokens` (#958) and a
vocabulary a text prompt can be written in; neither changes a logit.

The parity rows read libllama at run time. The `LOW_BIT` and NVFP4
fixtures also have goldens, `tests/fixtures/decode_steps/llama_*.txt`.
"""

import argparse

import numpy as np

import gguf

N_LAYER = 2
N_EMBD = 256
N_HEAD = 4
N_HEAD_KV = 2
HEAD_DIM = 8
N_FF = 24
N_VOCAB = 44
LETTERS = "\u2581abcdefghijklmnopqrstuvwxyz0123456789.,!?"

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
    "Q1_0": (0, None, 0.0),
    "Q2_0": (0, None, 0.0),
    "TQ2_0": (64, None, 0.0),
}
LOW_BIT = ("Q1_0", "Q2_0", "TQ2_0")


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
    if kind == "TQ2_0":
        # A quantizer writes the codes 0, 1 and 2 only.
        qs = raw[:, :64]
        qs &= ~((qs & 0x55) & ((qs >> 1) & 0x55))
    return raw.reshape(rows, -1)


def ue4m3(x: np.ndarray) -> np.ndarray:
    """The nearest UE4M3 code below each `x` in its normal range."""
    mantissa, exponent = np.frexp(x)
    return ((exponent + 6) * 8 + np.floor(mantissa * 16) - 8).astype(np.uint8)


def nvfp4(rng, shape: tuple[int, ...], std: float, scales: np.ndarray) -> np.ndarray:
    """Random NVFP4 rows of `shape`, whose spread times `scales` (one value,
    or one an outermost index) is `std`."""
    codes = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    raw = rng.integers(0, 256, (*shape[:-1], shape[-1] // 64, 36), dtype=np.uint8)
    d = std / np.sqrt((codes**2).mean()) * rng.uniform(0.7, 1.3, (*raw.shape[:-1], 4))
    raw[..., :4] = ue4m3(d / scales.reshape(-1, *[1] * (d.ndim - 1)))
    return raw.reshape(*shape[:-1], -1)


def main(out_path: str, kind: str, suppress: list[int], tied: bool, experts: int, seed: int) -> None:
    rng = np.random.default_rng(seed)

    def f32(*shape: int, std: float = 0.25) -> np.ndarray:
        return (rng.standard_normal(shape) * std).astype(np.float32)

    w = gguf.GGUFWriter(out_path, "llama")
    w.add_name(f"frink-kquant-fixture-{kind}")
    w.add_block_count(N_LAYER)
    w.add_context_length(64)
    w.add_embedding_length(N_EMBD)
    n_ff = 64 if kind == "NVFP4" else N_FF
    w.add_feed_forward_length(n_ff)
    if experts:
        w.add_expert_count(experts)
        w.add_expert_used_count(2)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    w.add_key_length(HEAD_DIM)
    w.add_value_length(HEAD_DIM)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_rope_freq_base(10000.0)
    w.add_rope_dimension_count(HEAD_DIM)

    w.add_tokenizer_model("llama")
    # Single characters where a prompt has to be text (`--suppress`).
    words = LETTERS if suppress else [f"tok{i}" for i in range(3, N_VOCAB)]
    w.add_token_list(["<unk>", "<s>", "</s>"] + list(words))
    w.add_token_scores([0.0] * N_VOCAB)
    w.add_token_types(
        [int(gguf.TokenType.CONTROL if i < 3 else gguf.TokenType.NORMAL) for i in range(N_VOCAB)]
    )
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)
    w.add_add_bos_token(False)
    w.add_add_eos_token(False)
    if suppress:
        w.add_suppress_tokens(suppress)

    def scaled(name: str, n: int, suffix: str = "scale") -> np.ndarray:
        values = rng.uniform(0.3, 3.0, n).astype(np.float32)
        w.add_tensor(name.replace("weight", suffix), values)
        return values

    def quantized(name: str, rows: int, std: float, cols: int = N_EMBD, n: int = 0) -> None:
        if kind == "NVFP4":
            shape = (n, rows, cols) if n else (rows, cols)
            data = nvfp4(rng, shape, std, scaled(name, n or 1))
            w.add_tensor(name, data, raw_dtype=gguf.GGMLQuantizationType.NVFP4)
        elif kind == "F16":
            w.add_tensor(name, f32(rows, N_EMBD, std=std).astype(np.float16))
        else:
            qtype = gguf.GGMLQuantizationType[kind]
            w.add_tensor(name, blocks(rng, kind, rows, std), raw_dtype=qtype)

    if kind in LOW_BIT:
        quantized("token_embd.weight", N_VOCAB, 0.25)
    else:
        w.add_tensor("token_embd.weight", f32(N_VOCAB, N_EMBD).astype(np.float16))
    for il in range(N_LAYER):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", 1.0 + f32(N_EMBD))
        quantized(p + "attn_q.weight", N_HEAD * HEAD_DIM, 0.25)
        quantized(p + "attn_k.weight", N_HEAD_KV * HEAD_DIM, 0.25)
        quantized(p + "attn_v.weight", N_HEAD_KV * HEAD_DIM, 0.1)
        if kind == "NVFP4":
            scaled(p + "attn_q.weight", 1, "input_scale")
            scaled(p + "attn_output.weight", 1)
        w.add_tensor(p + "attn_output.weight", f32(N_EMBD, N_HEAD * HEAD_DIM).astype(np.float16))
        w.add_tensor(p + "ffn_norm.weight", 1.0 + f32(N_EMBD))
        if experts:
            w.add_tensor(p + "ffn_gate_inp.weight", f32(experts, N_EMBD))
            quantized(p + "ffn_gate_exps.weight", n_ff, 0.1, n=experts)
            quantized(p + "ffn_up_exps.weight", n_ff, 0.1, n=experts)
            quantized(p + "ffn_down_exps.weight", N_EMBD, 0.25, n_ff, experts)
            continue
        quantized(p + "ffn_gate.weight", n_ff, 0.1)
        quantized(p + "ffn_up.weight", n_ff, 0.1)
        if kind == "NVFP4":
            quantized(p + "ffn_down.weight", N_EMBD, 0.25, n_ff)
        else:
            w.add_tensor(p + "ffn_down.weight", f32(N_EMBD, n_ff).astype(np.float16))
    w.add_tensor("output_norm.weight", 1.0 + f32(N_EMBD))
    if not tied:
        quantized("output.weight", N_VOCAB, 0.1)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("out")
    args.add_argument("--kind", required=True, choices=[*KINDS, "NVFP4", "F16"])
    args.add_argument("--tied", action="store_true", help="no output.weight")
    args.add_argument("--experts", type=int, default=0, help="route the FFN (NVFP4 only)")
    # Most seeds put some activation within a last bit of a Q8_0 rounding
    # tie, where a host's f32 arithmetic picks the code, so that libllama's
    # x86 and arm64 answers part. The NVFP4 files take the first seed on
    # which every mix of frink's NEON and x86 bodies (the dot, the Q8_0
    # quantizer, the f32 dot, exp) agrees over the oracle's 32 steps and
    # libllama's top two are 0.05 apart at each.
    args.add_argument("--seed", type=lambda s: int(s, 0), default=0x0895)
    args.add_argument("--suppress", default="", help="ids for tokenizer.ggml.suppress_tokens, 3,7")
    a = args.parse_args()
    if a.experts and a.kind != "NVFP4":
        args.error("--experts is written for NVFP4")
    main(a.out, a.kind, [int(i) for i in a.suppress.split(",") if i], a.tied, a.experts, a.seed)
