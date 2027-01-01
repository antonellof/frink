#!/usr/bin/env python3
"""Generate the tiny synthetic RWKV-7 GGUFs used by frink's `rwkv7` and
`arwkv7` coverage (`crates/frink-models/tests/rwkv7_graphs.rs`,
`rwkv7_int_dot.rs`, `arwkv7_int_dot.rs`, `rwkv_tokenizer.rs`).

The keys and the tensors are those `conversion/rwkv.py` writes at the pin, read
back by `src/models/rwkv7.cpp` and `arwkv7.cpp`. Each form the graph can take
is made visible, so a wrong form moves the logits:

  * the six mixes of a token with the one before it are six different rows, and
    so is the channel mix's, so a shifted row that is late, or that starts over,
    shows at once;
  * three layers, so that the value a layer mixes in is told apart: the first
    layer's, not the one before. The first layer has the three tensors of that
    mix too, which the graph never reads;
  * the ranks of the low-rank terms all differ;
  * several heads, each with its own 64 x 64 state. ggml's kernel steps by up
    to 64 floats, so a head is a multiple of that;
  * the epsilon of the norms is 1e-3, which is not the group norm's 64e-5, and
    the values are small enough for both to show.

`rwkv7_tiny` has the `rwkv` vocabulary, as `_set_vocab_rwkv_world` writes it:
token 0, the 256 bytes, longer tokens as Python's `repr` of their bytes, and
padding. Some of them are not UTF-8, one is reached through prefixes that are
no token, and the last one spells `A` a second time, as an escape. The other
files have 48 tokens of a SentencePiece vocabulary.

`--wide` has three heads and other ranks. `--arwkv7` is the other architecture:
RMS norms without bias, a SiLU-gated FFN that sees no token before, and here
neither the gate nor the group norm, so five mixes. `--arwkv7-wide` has three
heads and both. `--q8` and `--arwkv7-q8` are files of two layers as
`llama-quantize` writes them for Q8_0: the low-rank terms, the mixes and every
vector stay F32. `--arwkv7-q8` has the group norm and no gate.

The weights are pseudo-random from a fixed seed, so the files are byte-stable.
Everything is computed in f64 and cast at the end.

libllama alone chooses the seeds, before frink reads a file, in the order
0x7800, 0x7801, ... for the first file, from 0x7900 for `--wide`, 0x7A00 for
`--q8`, 0x7B00 for `--arwkv7`, 0x7C00 for `--arwkv7-wide` and 0x7D00 for
`--arwkv7-q8`. Each file has the first seed for which

  1. 64 copies, every F32 tensor moved by one last bit, do not part: the same
     32 tokens, KL at most 1e-5;
  2. the 32 tokens after GRAPH_PROMPT are at least 8 different ones.

The prompts are GRAPH_PROMPT, @APERIODIC (230 tokens) whole and in batches of
100, 1, 40 and 89, and @APERIODIC1_600, which is two ubatches of 512. The Q8_0
files are asked with GRAPH_PROMPT only, which is what their goldens record.
Those are the first seed of four files, 0x7A17 and 0x7D01: of 23 Q8_0 files
before the one, two repeated themselves and in 21 a last bit turned a rounding
of an activation, as it did in the one before the other.

`--gpu`, `--gpu-q8`, `--arwkv7-gpu` and `--arwkv7-gpu-q8` are for Metal
(`rwkv7_metal.rs`): 3 layers of 3 heads, with ranks as wide as the converter's
own, 64, 96, 32 and 128, where ggml-metal has its kernels for a row of 32 or
more. Types are those of a converted file: in `--gpu` the matrices are F16 and
with them every low-rank term but the decay's, which the converter leaves in
F32; `llama-quantize` then makes the matrices Q8_0 and leaves the low-rank terms
as they are. `--arwkv7-gpu` has neither the gate nor the group norm,
`--arwkv7-gpu-q8` has both.

libllama's Metal alone chooses their seeds, in the order 0x7E00, 0x7E01, ...
for the first, from 0x7F00 for `--gpu-q8`, 0x8000 for `--arwkv7-gpu` and 0x8100
for `--arwkv7-gpu-q8`, and for each seed a prompt (`aperiodic_prompt`, seeds 1
to 4), before frink reads one: the first pair where

  1. no 64 copies, every F32 tensor moved by one last bit, move it to another
     token or by a KL above 1e-4, with tensor units and without, for the first
     12 (also in batches of 5), 20, 40 (also in two batches of 20) and 600
     tokens, 32 greedy steps each, and the batches write the tokens that one
     writes;
  2. the 32 tokens after the first 12 are at least 8 different ones.

Those are the first seed of each, with prompt 1.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_rwkv7_fixture.py OUT.gguf \\
        [--wide|--q8|--gpu|--gpu-q8|--arwkv7|--arwkv7-wide|--arwkv7-q8|
         --arwkv7-gpu|--arwkv7-gpu-q8]
"""

import sys

import numpy as np

import gguf

SEED = {
    "": 0x7800,
    "--wide": 0x7900,
    "--q8": 0x7A17,
    "--arwkv7": 0x7B00,
    "--arwkv7-wide": 0x7C00,
    "--arwkv7-q8": 0x7D01,
    "--gpu": 0x7E00,
    "--gpu-q8": 0x7F00,
    "--arwkv7-gpu": 0x8000,
    "--arwkv7-gpu-q8": 0x8100,
}

HEAD_SIZE = 64
EPS = 1e-3

# After the 256 bytes, so "\n\n" is 261, the converter's end of turn.
LONGER = [
    b"\t\t", b"\r\n", b"  ", b"   ", b"\n\n", b"\n\n\n",
    # "abcde" passes through "abc" and "abcd", which are no tokens.
    b"ab", b"abcde", b"bc", b"de",
    b" the", b"the", b"th", b"User", b"Assistant", b":", b" <think>",
    b"it's", b"'\"", b"\\n", b"\\x41", b"</s>",
    "é".encode(), "日".encode(), "日本".encode(), "語".encode(),
    # Parts of characters, as the World vocabulary has them.
    "日".encode()[:2], "本".encode()[1:], b"\xff\xfe", b"\xf0\x9f", b"\xf0\x9f\x98",
    "😀".encode(), b"\x00\x00",
]


def rwkv_vocab(w: gguf.GGUFWriter) -> int:
    singles = [b for b in LONGER if len(b) > 1]
    words = [bytes([b]) for b in range(256)] + singles
    tokens = ["<s>"] + [repr(b)[2:-1] for b in words]
    types = [gguf.TokenType.CONTROL] + [gguf.TokenType.NORMAL] * len(words)
    while len(tokens) < 295:
        tokens.append(f"[PAD{len(tokens)}]")
        types.append(gguf.TokenType.UNUSED)
    tokens.append("\\x41")
    types.append(gguf.TokenType.NORMAL)
    w.add_tokenizer_model("rwkv")
    w.add_token_list([t.encode() for t in tokens])
    w.add_token_types([int(t) for t in types])
    w.add_eot_token_id(261)
    w.add_bos_token_id(0)
    w.add_eos_token_id(0)
    assert tokens[261] == "\\n\\n"
    return len(tokens)


def spm_vocab(w: gguf.GGUFWriter) -> int:
    n = 48
    w.add_tokenizer_model("llama")
    w.add_token_list(["<unk>", "<s>", "</s>"] + [f"tok{i}" for i in range(3, n)])
    w.add_token_scores([0.0] * n)
    types = [gguf.TokenType.CONTROL if i < 3 else gguf.TokenType.NORMAL for i in range(n)]
    w.add_token_types([int(t) for t in types])
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)
    w.add_add_bos_token(False)
    w.add_add_eos_token(False)
    return n


def main(out_path: str, flag: str) -> None:
    rng = np.random.default_rng(SEED[flag])
    hybrid = flag.startswith("--arwkv7")
    wide, q8 = flag.endswith("wide"), flag.endswith("q8")
    gpu = "gpu" in flag
    gate = not hybrid or wide or (gpu and q8)
    group_norm = not hybrid or wide or q8
    n_layer, n_head = (3, 3) if gpu else (2, 3) if wide else (2, 2) if q8 else (3, 2)
    n_embd = n_head * HEAD_SIZE
    n_ff = 96 if hybrid else 160
    decay, iclr, mix, gating = (20, 16, 8, 24) if wide else (12, 10, 6, 14)
    if gpu:
        decay, iclr, mix, gating = 64, 96, 32, 128

    def rnd(*shape: int, scale: float = 0.25) -> np.ndarray:
        return rng.standard_normal(shape) * scale

    def around(n: int, mean: float = 1.0, scale: float = 0.25) -> np.ndarray:
        return rnd(n, scale=scale) + mean

    def dense(n_out: int, n_in: int, gain: float) -> np.ndarray:
        """A row times an input of size 1 is of size `gain`."""
        return rnd(n_out, n_in, scale=gain / n_in**0.5)

    w = gguf.GGUFWriter(out_path, "arwkv7" if hybrid else "rwkv7")
    w.add_name("frink-rwkv7-fixture")
    w.add_context_length(1048576)
    w.add_embedding_length(n_embd)
    w.add_block_count(n_layer)
    if hybrid:
        w.add_layer_norm_rms_eps(EPS)
        w.add_token_shift_count(1)
    else:
        w.add_layer_norm_eps(EPS)
    w.add_wkv_head_size(HEAD_SIZE)
    w.add_decay_lora_rank(decay)
    w.add_iclr_lora_rank(iclr)
    w.add_value_residual_mix_lora_rank(mix)
    w.add_gate_lora_rank(gating if gate else 0)
    w.add_feed_forward_length(n_ff)
    w.add_head_count(0)
    kind = gguf.LlamaFileType
    w.add_file_type(kind.MOSTLY_Q8_0 if q8 else kind.MOSTLY_F16 if gpu else kind.ALL_F32)
    w.add_quantization_version(gguf.GGML_QUANT_VERSION)
    n_vocab = rwkv_vocab(w) if flag == "" else spm_vocab(w)

    def f32(name: str, data: np.ndarray) -> None:
        w.add_tensor(name, data.astype(np.float32))

    def f16(name: str, data: np.ndarray) -> None:
        w.add_tensor(name, data.astype(np.float32).astype(np.float16))

    def matrix(name: str, data: np.ndarray) -> None:
        if q8:
            kind = gguf.GGMLQuantizationType.Q8_0
            w.add_tensor(name, gguf.quants.quantize(data.astype(np.float32), kind), raw_dtype=kind)
        elif gpu:
            f16(name, data)
        else:
            f32(name, data)

    def norm(name: str) -> None:
        f32(name + ".weight", around(n_embd))
        if not hybrid:
            f32(name + ".bias", rnd(n_embd, scale=0.1))

    def low_rank(p: str, letter: str, rank: int, bias: float = 0.0) -> None:
        if bias:
            f32(p + f"time_mix_{letter}0.weight", rnd(n_embd, scale=bias))
        term = f16 if gpu and letter != "w" else f32
        term(p + f"time_mix_{letter}1.weight", dense(rank, n_embd, 1.0))
        term(p + f"time_mix_{letter}2.weight", dense(n_embd, rank, 1.0))

    matrix("token_embd.weight", rnd(n_vocab, n_embd, scale=1.0))
    if not hybrid:
        norm("token_embd_norm")
    norm("output_norm")
    matrix("output.weight", dense(n_vocab, n_embd, 3.0))

    for il in range(n_layer):
        p = f"blk.{il}."
        norm(p + "attn_norm")
        low_rank(p, "w", decay, 1.5)
        low_rank(p, "a", iclr, 0.7)
        low_rank(p, "v", mix if il else iclr, 0.7)
        if gate:
            low_rank(p, "g", gating)
        n_mix = 6 if gate else 5
        f32(p + "time_mix_lerp_fused.weight", rng.uniform(0.0, 1.0, (n_mix, 1, 1, n_embd)))
        f32(p + "time_mix_k_k.weight", around(n_embd, 0.8))
        f32(p + "time_mix_k_a.weight", around(n_embd, 1.1))
        f32(p + "time_mix_r_k.weight", rnd(n_embd, scale=0.4))
        matrix(p + "time_mix_receptance.weight", dense(n_embd, n_embd, 0.6))
        matrix(p + "time_mix_key.weight", dense(n_embd, n_embd, 0.6))
        matrix(p + "time_mix_value.weight", dense(n_embd, n_embd, 0.3))
        matrix(p + "time_mix_output.weight", dense(n_embd, n_embd, 0.8))
        if group_norm:
            f32(p + "time_mix_ln.weight", around(n_embd))
            f32(p + "time_mix_ln.bias", rnd(n_embd, scale=0.1))
        if hybrid:
            norm(p + "ffn_norm")
            matrix(p + "ffn_gate.weight", dense(n_ff, n_embd, 1.0))
            matrix(p + "ffn_up.weight", dense(n_ff, n_embd, 1.0))
            matrix(p + "ffn_down.weight", dense(n_embd, n_ff, 1.0))
        else:
            norm(p + "attn_norm_2")
            f32(p + "channel_mix_lerp_k.weight", rng.uniform(0.0, 1.0, n_embd))
            matrix(p + "channel_mix_key.weight", dense(n_ff, n_embd, 1.0))
            matrix(p + "channel_mix_value.weight", dense(n_embd, n_ff, 0.8))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main(
        sys.argv[1] if len(sys.argv) > 1 else "rwkv7-fixture.gguf",
        sys.argv[2] if len(sys.argv) > 2 else "",
    )
