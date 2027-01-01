#!/usr/bin/env python3
"""Generate the tiny synthetic Quark GGUFs used by frink's `quark` coverage
(`crates/frink-models/tests/quark_graphs.rs`, `quark_int_dot.rs`).

The keys and the tensors are those `conversion/quark.py` writes at the pin,
read back by `src/models/quark.cpp`. Each form the graph can take is made
visible, so a wrong form moves the logits:

  * 6 layers that slide, rest, slide, slide, rest, slide over a window of 5,
    which the shortest prompt (6 tokens) already passes, with 2, 4, 1, 2, 2
    and 4 K/V heads: the value residual joins layer 0's two heads to another
    count, and a transposed mix has another shape;
  * the value residual's logits are of order 1, so neither the sigmoid nor the
    tanh is near its linear part;
  * the sliding layers have sinks between 0.5 and 3 and rotate at a base of
    their own; the global ones rotate by `rope_freqs` with a magnitude of 1.3;
  * the convolution sees 3 earlier tokens, and `local_mix` is drawn from
    [-0.3, 1.3], so neither branch is nearly alone;
  * an RMS epsilon of 0.25. Every reader of the stream is an RMS norm, so the
    scales of the residual show only through it (as in
    `make_beam_fixture.py`).

`--global-first` begins with a global layer, whose values are then the anchor,
has no `rope_freqs` and no magnitude, a head of its own and the fused
`attn_qkv`. `--plain` has no pattern key (4, the last one global), no
`rope_freqs`, and a convolution that sees one earlier token. `--q8` is a file
of a sliding and a global layer as `llama-quantize` writes it for Q8_0: the
value residual's matrix, the convolution's kernel and every vector stay F32.

`--global-sinks` has sinks on a global layer and `--no-sinks` none on a
sliding one; libllama refuses both, and so does frink.

The weights are pseudo-random from a fixed seed, so the files are byte-stable.
libllama alone chooses the seeds, in the order 0x6100, 0x6101, ... for the
first file, from 0x6200 for `--global-first`, 0x6300 for `--plain` and 0x6400
for `--q8`, before frink reads one. Each file has the first seed from which 64
copies, every F32 tensor moved by one last bit, do not part: the same 32
tokens, KL at most 1e-5. The conditions are GRAPH_PROMPT and @APERIODIC (230
tokens) over an F32 cache without flash attention and over an F16 cache with
it, and @APERIODIC over the F16 cache in batches of 100, 1, 40 and 89. `--q8`
is asked over the F16 cache only. Those are 0x6102, 0x6200, 0x6300 and 0x6413:
on every seed before them a copy moved the answer further.

`--wide` and `--wide-q8` are for Metal (`quark_metal.rs`): a layer that
slides, one that rests and two that slide, at widths ggml-metal has its kernels
for: a stream of 128 channels and heads of 64, over a window of 24. The
matrices are F16 in the one and Q8_0 in the other; what the converter and
`llama-quantize` leave in F32 is F32 in both.

libllama's Metal alone chooses their seeds, in the order 0x6500, 0x6501, ...
for each file, and for each seed a prompt (`aperiodic_prompt`, seeds 1 to 4),
before frink reads one: the first pair that no 64 copies, every F32 tensor
moved by one last bit, move to another token or by a KL above 1e-4, with tensor
units and without, for the first 12 (also in batches of 5), 20, 40 (also in two
batches of 20) and 600 tokens, and which writes the same tokens in those
batches as in one. The cache is F16 and flash attention is on auto.
Those are 0x6500 with prompt 1 and, for Q8_0, 0x6501 with prompt 2.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_quark_fixture.py OUT.gguf \\
        [--global-first|--plain|--q8|--wide|--wide-q8|--global-sinks|--no-sinks]
"""

import sys

import numpy as np

import gguf

ARCH = "quark"
SEED = {
    "": 0x6102,
    "--global-first": 0x6200,
    "--plain": 0x6300,
    "--q8": 0x6413,
    "--wide": 0x6500,
    "--wide-q8": 0x6501,
}

N_HEAD = 4
HEAD_DIM = 8
N_VOCAB = 48
WINDOW = 5
RMS_EPS = 0.25
SLIDES = [True, False, True, True, False, True]
N_KV = [2, 4, 1, 2, 2, 4]


def main(out_path: str, flag: str) -> None:
    rng = np.random.default_rng(SEED.get(flag, SEED[""]))
    n_embd, n_ff, l_cache = 32, 48, 4
    head_dim = HEAD_DIM
    slides, n_kv, window = SLIDES, N_KV, WINDOW
    wide, q8 = flag.startswith("--wide"), flag.endswith("q8")
    if flag == "--global-first":
        slides, n_kv = [False, True, False, True], [4, 2, 1, 4]
    elif flag == "--plain":
        slides, n_kv = [True, True, True, False, True], [1, 2, 4, 2, 2]
        l_cache = 2
    elif flag == "--q8":
        slides, n_kv = [True, False], [2, 4]
        n_embd, n_ff, head_dim = 64, 96, 16
    elif wide:
        slides, n_kv, window = [True, False, True, True], [2, 4, 1, 2], 24
        n_embd, n_ff, head_dim = 128, 256, 64
    yarn = flag not in ("--global-first", "--plain")

    def rnd(*shape: int, scale: float = 0.25) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def norm(n: int, mean: float = 1.0) -> np.ndarray:
        return rnd(n) + np.float32(mean)

    w = gguf.GGUFWriter(out_path, ARCH)
    w.add_name("frink-quark-fixture")
    w.add_block_count(len(slides))
    w.add_context_length(1024)
    w.add_embedding_length(n_embd)
    w.add_feed_forward_length(n_ff)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(n_kv)
    w.add_key_length(head_dim)
    w.add_value_length(head_dim)
    w.add_rope_dimension_count(head_dim)
    w.add_layer_norm_rms_eps(RMS_EPS)
    w.add_shortconv_l_cache(l_cache)
    w.add_sliding_window(window)
    if flag != "--plain":
        w.add_sliding_window_pattern(slides)
    w.add_rope_freq_base(500.0)
    w.add_rope_freq_base_swa(20.0)
    if yarn:
        w.add_rope_scaling_attn_factors(1.3)
    kinds = gguf.LlamaFileType
    w.add_file_type(kinds.MOSTLY_Q8_0 if q8 else kinds.MOSTLY_F16 if wide else kinds.ALL_F32)
    w.add_quantization_version(gguf.GGML_QUANT_VERSION)

    w.add_tokenizer_model("llama")
    w.add_token_list(["<unk>", "<s>", "</s>"] + [f"tok{i}" for i in range(3, N_VOCAB)])
    w.add_token_scores([0.0] * N_VOCAB)
    types = [gguf.TokenType.CONTROL if i < 3 else gguf.TokenType.NORMAL for i in range(N_VOCAB)]
    w.add_token_types([int(t) for t in types])
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)
    w.add_add_bos_token(False)
    w.add_add_eos_token(False)

    def matrix(name: str, data: np.ndarray) -> None:
        if q8:
            kind = gguf.GGMLQuantizationType.Q8_0
            w.add_tensor(name, gguf.quants.quantize(data, kind), raw_dtype=kind)
        else:
            w.add_tensor(name, data.astype(np.float16) if wide else data)

    matrix("token_embd.weight", rnd(N_VOCAB, n_embd, scale=1.0))
    w.add_tensor("token_embd_norm.weight", norm(n_embd))
    w.add_tensor("output_norm.weight", norm(n_embd))
    if flag == "--global-first":
        matrix("output.weight", rnd(N_VOCAB, n_embd, scale=0.6))

    has_rope_freqs = False
    for il, (slide, kv) in enumerate(zip(slides, n_kv)):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", norm(n_embd))
        w.add_tensor(p + "post_attention_norm.weight", norm(n_embd))
        q = rnd(N_HEAD * head_dim, n_embd, scale=0.75)
        k = rnd(kv * head_dim, n_embd, scale=0.75)
        v = rnd(kv * head_dim, n_embd, scale=0.75)
        if flag == "--global-first":
            matrix(p + "attn_qkv.weight", np.concatenate([q, k, v]))
        else:
            matrix(p + "attn_q.weight", q)
            matrix(p + "attn_k.weight", k)
            matrix(p + "attn_v.weight", v)
        matrix(p + "attn_output.weight", rnd(n_embd, N_HEAD * head_dim))
        w.add_tensor(p + "attn_q_norm.weight", norm(head_dim, 1.5))
        w.add_tensor(p + "attn_k_norm.weight", norm(head_dim, 1.5))
        if il > 0:
            w.add_tensor(p + "attn_value_res_z.weight", rnd(kv * (1 + n_kv[0]), n_embd, scale=1.5))
            w.add_tensor(p + "attn_value_res_lambda.weight", rnd(kv, n_kv[0], scale=0.5))
        sinks = rng.uniform(0.5, 3.0, N_HEAD).astype(np.float32)
        if (slide and flag != "--no-sinks") or (not slide and flag == "--global-sinks"):
            w.add_tensor(p + "attn_sinks.weight", sinks)
        if slide:
            w.add_tensor(p + "shortconv.conv.weight", rnd(n_embd, l_cache, scale=0.5))
            matrix(p + "shortconv.in_proj.weight", rnd(3 * n_embd, n_embd))
            matrix(p + "shortconv.out_proj.weight", rnd(n_embd, n_embd))
            w.add_tensor(p + "local_mix.weight", rng.uniform(-0.3, 1.3, n_embd).astype(np.float32))
        elif yarn and not has_rope_freqs:
            has_rope_freqs = True
            factors = np.geomspace(1.0, 8.0, head_dim // 2) + np.linspace(0.0, 0.7, head_dim // 2)
            w.add_tensor("rope_freqs.weight", factors.astype(np.float32))
        w.add_tensor(p + "ffn_norm.weight", norm(n_embd))
        w.add_tensor(p + "post_ffw_norm.weight", norm(n_embd))
        matrix(p + "ffn_gate.weight", rnd(n_ff, n_embd, scale=0.4))
        matrix(p + "ffn_up.weight", rnd(n_ff, n_embd, scale=0.4))
        matrix(p + "ffn_down.weight", rnd(n_embd, n_ff))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main(
        sys.argv[1] if len(sys.argv) > 1 else "quark-fixture.gguf",
        sys.argv[2] if len(sys.argv) > 2 else "",
    )
