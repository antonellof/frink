#!/usr/bin/env python3
"""Generate the tiny synthetic `t5` and `t5encoder` GGUFs.

llama.cpp's `src/models/t5.cpp` and `t5encoder.cpp`. Every file has a head
that is not `n_embd / n_head` wide, position biases large enough to turn
the scores, and 32 buckets, so that distances past 8 (encoder) and 16
(decoder) share one.

    (none)       `t5` as the first T5: ReLU, one bias table a stack, the
                 embedding as the head, 3 encoder layers and 2 decoder ones
    --gated      `t5` as Flan-T5: a gated GELU and a head of its own; also 4
                 encoder layers and 3 decoder ones, tables of their own in
                 later layers, the cross-attention table nothing reads, and no
                 decoder start token, so BOS starts the answer
    --q8         (none) with the matrices as Q8_0
    --no-start   (none) with nothing to start the decoder from
    --deep-decoder   (none) with 1 encoder layer and 2 decoder ones, which
                 libllama has no cache for
    --encoder    `t5encoder`, MEAN, without `attention.causal`, as the
                 converter leaves it; --encoder-both-ways says false there; --encoder-cls, --encoder-last and
                 --encoder-none are the other poolings, --encoder-gated has
                 the gate, and the head that nothing reads, and --encoder-q8
                 is Q8_0

Weights are pseudo-random from a fixed seed so the file is byte-stable. The
seed is one whose greedy answers use many different tokens; it was not picked
for how close frink comes.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_t5_fixture.py OUT.gguf [VARIANT]

The golden values that go with them come from llama.cpp itself
(`scripts/gptoss_reference_logits.cpp`, `tools/llama_logits.c --embed`),
not from this script.
"""

import sys

import gguf
import numpy as np
from make_nomic_bert_moe_fixture import vocabulary

N_HEAD = 4
N_BUCKETS = 32
CTX = 256
EPS = 1e-6
POOLING = {
    "--encoder": gguf.PoolingType.MEAN,
    "--encoder-gated": gguf.PoolingType.MEAN,
    "--encoder-both-ways": gguf.PoolingType.MEAN,
    "--encoder-q8": gguf.PoolingType.MEAN,
    "--encoder-cls": gguf.PoolingType.CLS,
    "--encoder-last": gguf.PoolingType.LAST,
    "--encoder-none": None,
}
VARIANTS = ("", "--gated", "--q8", "--no-start", "--deep-decoder", *POOLING)


def main(out_path: str, variant: str) -> None:
    only_encoder = variant in POOLING
    gated = variant.endswith("gated")
    q8 = variant.endswith("q8")
    n_embd, n_ff, head_dim = (64, 96, 24) if q8 else (32, 48, 12)
    n_enc, n_dec = {"--gated": (4, 3), "--deep-decoder": (1, 2)}.get(variant, (3, 2))
    rng = np.random.default_rng(3)

    def rnd(*shape: int, scale: float = 0.25) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    arch = "t5encoder" if only_encoder else "t5"
    w = gguf.GGUFWriter(out_path, arch)
    w.add_name(f"frink-{arch}-fixture")
    w.add_block_count(n_enc)
    w.add_context_length(CTX)
    w.add_embedding_length(n_embd)
    w.add_feed_forward_length(n_ff)
    w.add_head_count(N_HEAD)
    w.add_key_length(head_dim)
    w.add_value_length(head_dim)
    w.add_layer_norm_eps(EPS)
    w.add_layer_norm_rms_eps(EPS)
    w.add_relative_attn_buckets_count(N_BUCKETS)
    if only_encoder:
        if variant == "--encoder-both-ways":
            w.add_causal_attention(False)
        if POOLING[variant] is not None:
            w.add_pooling_type(POOLING[variant])
    else:
        w.add_decoder_block_count(n_dec)
        if variant not in ("--gated", "--no-start"):
            w.add_decoder_start_token_id(1)
    w.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0 if q8 else gguf.LlamaFileType.ALL_F32)
    n_vocab = vocabulary(w, roberta=variant == "--gated")

    def matrix(name: str, data: np.ndarray) -> None:
        if q8:
            kind = gguf.GGMLQuantizationType.Q8_0
            w.add_tensor(name, gguf.quants.quantize(data, kind), raw_dtype=kind)
        else:
            w.add_tensor(name, data)

    def norm(name: str) -> None:
        w.add_tensor(name + ".weight", rnd(n_embd) + 1.0)

    def attention(site: str) -> None:
        width = N_HEAD * head_dim
        for x in "qkv":
            matrix(f"{site}_{x}.weight", rnd(width, n_embd))
        matrix(f"{site}_o.weight", rnd(n_embd, width))

    matrix("token_embd.weight", rnd(n_vocab, n_embd))
    if gated:
        matrix("output.weight", rnd(n_vocab, n_embd))
    for stack, n_layer in (("enc", n_enc), ("dec", 0 if only_encoder else n_dec)):
        for il in range(n_layer):
            p = f"{stack}.blk.{il}."
            norm(p + "attn_norm")
            attention(p + "attn")
            if il == 0 or (gated and il == 2):
                w.add_tensor(p + "attn_rel_b.weight", rnd(N_BUCKETS, N_HEAD, scale=1.5))
            if stack == "dec":
                norm(p + "cross_attn_norm")
                attention(p + "cross_attn")
                if gated:
                    w.add_tensor(p + "cross_attn_rel_b.weight", rnd(N_BUCKETS, N_HEAD))
            norm(p + "ffn_norm")
            if gated:
                matrix(p + "ffn_gate.weight", rnd(n_ff, n_embd))
            matrix(p + "ffn_up.weight", rnd(n_ff, n_embd))
            matrix(p + "ffn_down.weight", rnd(n_embd, n_ff))
        if stack == "enc" or not only_encoder:
            norm(stack + ".output_norm")

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    variant = sys.argv[2] if len(sys.argv) > 2 else ""
    if variant not in VARIANTS:
        sys.exit(f"unknown variant {variant!r}")
    main(sys.argv[1], variant)
