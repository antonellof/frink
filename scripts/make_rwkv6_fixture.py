#!/usr/bin/env python3
"""Generate the tiny synthetic RWKV-6 GGUFs for frink's `rwkv6` and
`rwkv6qwen2`.

The keys and the tensors are those `conversion/rwkv.py` writes at the pin, read
back by `src/models/rwkv6.cpp` and `rwkv6qwen2.cpp`. Each form the graph can
take is made visible, so a wrong form moves the logits:

  * the five mixes (w, k, v, r, g) have five different rows, and a low-rank
    term of their own each, so a mix in another's place shows at once;
  * the ranks of the two low-rank terms differ;
  * several heads, each with its own square state;
  * `rwkv6`: the stream is halved after every second layer, so of three layers
    once and not after the last. A key per channel (`time_mix_first`) weighs
    the token itself, and the channel mix has a receptance;
  * `rwkv6qwen2`: four heads share two of keys and values, where a repeat of
    each one and a repeat of the row are two different answers. Keys, values
    and receptance have a bias, and the recurrence is the gated linear
    attention, scaled by the head's width;
  * the epsilon of the norms is 1e-3, which is not the group norm's 64e-5.

The plain file is `rwkv6`. `--old` is one from before the mixes were fused:
five tensors for them, and here three heads, other ranks and no halving.
`--qwen2` is the other architecture, `--qwen2-wide` has two heads 128 wide,
keys and values for each, and no bias. `--q8` and `--qwen2-q8` are files of two
layers as `llama-quantize` writes them for Q8_0: the low-rank terms, the mixes
and every vector stay F32. `--qwen2-q8` has one head of keys and values for two.

`--qwen2-norm-bias` is the `--qwen2` file with a bias on `output_norm`, which
`rwkv6qwen2.cpp:32` takes where there is one and the converter does not write.

All have the 48 tokens of a SentencePiece vocabulary. The `rwkv` tokenizer is
held by `rwkv7_tiny`.

The weights are pseudo-random from a fixed seed, so the files are byte-stable.
Everything is computed in f64 and cast at the end.

libllama alone chooses the seeds, before frink reads a file, in the order
0x8200, 0x8201, ... for the first file, from 0x8300 for `--old`, 0x8400 for
`--q8`, 0x8500 for `--qwen2`, 0x8600 for `--qwen2-wide`, 0x8700 for
`--qwen2-q8` and 0x8800 for `--qwen2-norm-bias`. Each file has the first seed for which

  1. 64 copies, every F32 tensor moved by one last bit, do not part: the same
     32 tokens, KL at most 1e-5;
  2. the 32 tokens after GRAPH_PROMPT are at least 8 different ones.

The prompts are GRAPH_PROMPT, @APERIODIC (230 tokens) whole and in batches of
100, 1, 40 and 89, and @APERIODIC1_600, which is two ubatches of 512. The Q8_0
files and `--qwen2-norm-bias` are asked with GRAPH_PROMPT only, which is what their goldens record.
Those are the first seed of three files, 0x8430, 0x8601 and 0x8708. Of the 56
Q8_0 files before the two, seven repeated themselves and in 49 a last bit turned
a rounding of an activation; one file of the wide ones repeated itself.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_rwkv6_fixture.py OUT.gguf \\
        [--old|--q8|--qwen2|--qwen2-wide|--qwen2-q8|--qwen2-norm-bias]
"""

import sys

import numpy as np

import gguf
from make_rwkv7_fixture import EPS, spm_vocab

SEED = {
    "": 0x8200,
    "--old": 0x8300,
    "--q8": 0x8430,
    "--qwen2": 0x8500,
    "--qwen2-wide": 0x8601,
    "--qwen2-q8": 0x8708,
    "--qwen2-norm-bias": 0x8800,
}
MIXES = "wkvrg"


def main(out_path: str, flag: str) -> None:
    rng = np.random.default_rng(SEED[flag])
    hybrid = flag.startswith("--qwen2")
    old, wide, q8 = flag == "--old", flag.endswith("wide"), flag.endswith("q8")
    n_layer = 2 if q8 or wide else 3
    head_size = 128 if wide else 64
    n_head = 3 if old else 4 if flag in ("--qwen2", "--qwen2-norm-bias") else 2
    n_head_kv = {"--qwen2": 2, "--qwen2-norm-bias": 2, "--qwen2-wide": 2, "--qwen2-q8": 1}.get(flag, n_head)
    n_embd, n_kv = n_head * head_size, n_head_kv * head_size
    n_ff = 96 if hybrid else 160
    mix, decay = (8, 20) if old or wide else (6, 12)

    def rnd(*shape: int, scale: float = 0.25) -> np.ndarray:
        return rng.standard_normal(shape) * scale

    def around(n: int, mean: float = 1.0, scale: float = 0.25) -> np.ndarray:
        return rnd(n, scale=scale) + mean

    def dense(n_out: int, n_in: int, gain: float) -> np.ndarray:
        """A row times an input of size 1 is of size `gain`."""
        return rnd(n_out, n_in, scale=gain / n_in**0.5)

    w = gguf.GGUFWriter(out_path, "rwkv6qwen2" if hybrid else "rwkv6")
    w.add_name("frink-rwkv6-fixture")
    w.add_context_length(1048576)
    w.add_embedding_length(n_embd)
    w.add_block_count(n_layer)
    if hybrid:
        w.add_layer_norm_rms_eps(EPS)
        w.add_token_shift_count(1)
        w.add_head_count_kv(n_head_kv)
    else:
        w.add_layer_norm_eps(EPS)
        w.add_rescale_every_n_layers(0 if old else 2)
    w.add_wkv_head_size(head_size)
    w.add_time_mix_extra_dim(mix)
    w.add_time_decay_extra_dim(decay)
    w.add_feed_forward_length(n_ff)
    w.add_head_count(0)
    w.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0 if q8 else gguf.LlamaFileType.ALL_F32)
    w.add_quantization_version(gguf.GGML_QUANT_VERSION)
    n_vocab = spm_vocab(w)

    def f32(name: str, data: np.ndarray) -> None:
        w.add_tensor(name, data.astype(np.float32))

    def matrix(name: str, data: np.ndarray) -> None:
        if q8:
            kind = gguf.GGMLQuantizationType.Q8_0
            w.add_tensor(name, gguf.quants.quantize(data.astype(np.float32), kind), raw_dtype=kind)
        else:
            f32(name, data)

    def norm(name: str) -> None:
        f32(name + ".weight", around(n_embd))
        if not hybrid:
            f32(name + ".bias", rnd(n_embd, scale=0.1))

    matrix("token_embd.weight", rnd(n_vocab, n_embd, scale=1.0))
    if not hybrid:
        norm("token_embd_norm")
    norm("output_norm")
    if flag == "--qwen2-norm-bias":
        f32("output_norm.bias", rnd(n_embd, scale=0.5))
    matrix("output.weight", dense(n_vocab, n_embd, 3.0))

    for il in range(n_layer):
        p = f"blk.{il}."
        norm(p + "attn_norm")
        f32(p + "time_mix_w1.weight", dense(5 * mix, n_embd, 1.0))
        f32(p + "time_mix_w2.weight", rnd(5, n_embd, mix, scale=0.4 / mix**0.5))
        f32(p + "time_mix_lerp_x.weight", rng.uniform(0.0, 1.0, n_embd))
        lerps = rng.uniform(0.0, 1.0, (5, n_embd))
        if old:
            for letter, row in zip(MIXES, lerps):
                f32(p + f"time_mix_lerp_{letter}.weight", row)
        else:
            f32(p + "time_mix_lerp_fused.weight", lerps.reshape(5, 1, 1, n_embd))
        # Decays from about 0.98 down to 0.2 a token.
        f32(p + "time_mix_decay.weight", rng.uniform(-4.0, 0.5, n_embd))
        f32(p + "time_mix_decay_w1.weight", dense(decay, n_embd, 1.0))
        f32(p + "time_mix_decay_w2.weight", dense(n_embd, decay, 0.7))
        matrix(p + "time_mix_key.weight", dense(n_kv, n_embd, 0.6))
        matrix(p + "time_mix_value.weight", dense(n_kv, n_embd, 0.6))
        matrix(p + "time_mix_receptance.weight", dense(n_embd, n_embd, 0.6))
        matrix(p + "time_mix_gate.weight", dense(n_embd, n_embd, 1.0))
        matrix(p + "time_mix_output.weight", dense(n_embd, n_embd, 0.8))
        if hybrid:
            if not wide:
                f32(p + "time_mix_key.bias", rnd(n_kv, scale=0.3))
                f32(p + "time_mix_value.bias", rnd(n_kv, scale=0.3))
                f32(p + "time_mix_receptance.bias", rnd(n_embd, scale=0.3))
            norm(p + "ffn_norm")
            matrix(p + "ffn_gate.weight", dense(n_ff, n_embd, 1.0))
            matrix(p + "ffn_up.weight", dense(n_ff, n_embd, 1.0))
            matrix(p + "ffn_down.weight", dense(n_embd, n_ff, 1.0))
        else:
            f32(p + "time_mix_first.weight", rnd(n_head, head_size, scale=0.7))
            f32(p + "time_mix_ln.weight", around(n_embd))
            f32(p + "time_mix_ln.bias", rnd(n_embd, scale=0.1))
            norm(p + "attn_norm_2")
            f32(p + "channel_mix_lerp_k.weight", rng.uniform(0.0, 1.0, n_embd))
            f32(p + "channel_mix_lerp_r.weight", rng.uniform(0.0, 1.0, n_embd))
            matrix(p + "channel_mix_key.weight", dense(n_ff, n_embd, 1.0))
            matrix(p + "channel_mix_value.weight", dense(n_embd, n_ff, 0.8))
            matrix(p + "channel_mix_receptance.weight", dense(n_embd, n_embd, 1.0))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main(
        sys.argv[1] if len(sys.argv) > 1 else "rwkv6-fixture.gguf",
        sys.argv[2] if len(sys.argv) > 2 else "",
    )
