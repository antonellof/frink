#!/usr/bin/env python3
"""Generate the tiny synthetic Hy4 Flash GGUFs used by frink's `hy_v4_flash`
coverage (`crates/frink-models/tests/hy_v4_flash_graphs.rs`,
`hy_v4_flash_metal.rs`, and the oracle's `frink parity` rows).

The keys and the tensors are those `conversion/hy_v4_flash.py` writes at the
pin, read back by `src/models/hy-v4-flash.cpp`. Each form the graph can take
is made visible, so a wrong form moves the logits:

  * layer 0 of 3 reads a window of 7 positions, with 6 heads and a rotation
    of another base; the others have 4 heads and an indexer each;
  * the indexer keeps 3 blocks of 3 positions, a token's own among them,
    which no token scores; a block's key is a sum of its members' values
    under a gate, normed, its last 32 channels of 128 rotated at the block's
    first position;
  * a norm after every attention and feed-forward, far from 1;
  * experts at a width of their own, under a clamp that binds and differs by
    layer, one layer without it;
  * three residual streams, a sink a head and a gate a channel, as in Hy4
    (`make_hy_v4_fixture.py`).

`--plain` has blocks of 4 of which 2 are kept, a window of 5, experts as wide
as the model behind a softmax router without `exp_probs_b` whose weights are
normalised, no clamp, no dense layer and five streams. Its layer with a window
is between the two with an indexer, and routed.

`--vl` is the first file as the converter writes it from a checkpoint with
images: the same trunk, the sections of its rotation and an MTP block. Two
bands turn by the fourth position, which the graph makes the first
(`hy_v4_flash_pos`) where the other graphs leave a 0.

`--q8` stores as Q8_0 what the converter does: the streams' matrices, the
router, the indexer's `proj`, the places' bias and every vector stay F32. It
has two layers, one of each kind, which hold every kind of matrix once.

`--engram` is the first file with the Engram n-gram memory on layer 0, which
reads a window, and on layer 2, which has an indexer; `--engram-q8` the Q8_0
one with it on its second layer. Every other tensor is that file's:

  * the hash is over 3 tokens, with 2 heads for each of its two orders, and
    its multipliers are the converter's, which pass 32 bits;
  * the token map is no identity, sends two tokens to one id and two to -1,
    11 of them, which is the third token of `GRAPH_PROMPT`; the pad token's
    own id in it is another number than the pad token;
  * the rows of one head of each layer are a sixteenth as large as the
    others, so that the epsilon they are normed with shows;
  * the table is F32 in the first and BF16 in the second, as the converter
    writes it for either file type.

A row is 96 wide with a latent of 64, which ggml-metal has kernels for.

Weights are pseudo-random from a fixed seed so the files are byte-stable.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_hy_v4_flash_fixture.py OUT.gguf [--plain | --vl | --q8 | --engram | --engram-q8]
"""

import sys

import numpy as np

import gguf

ARCH = gguf.MODEL_ARCH_NAMES[gguf.MODEL_ARCH.HY_V4_FLASH]
Q8 = gguf.GGMLQuantizationType.Q8_0
Q_LORA = 32
KV_LORA = 64
N_ROT = 32
# So many that no two keys tie at the cut (`make_hy_v4_fixture.py`).
N_INDEX_HEAD = 16
INDEX_KEY = 128
N_EXPERT = 4
N_EXPERT_USED = 2
N_FF_EXP = 32
N_FF = 64
N_SHARED = 2
N_VOCAB = 48
CTX = 1024
# F32 beside every vector.
EXACT = ("exp_probs_b", "norm", "hc_", "sinks", "ffn_gate_inp", "indexer.proj", "_ape",
         "engram_kv_b", "engram_gate")
# Chosen by libllama alone (ADR 0009, "One golden for every host"): the first from 0x5700 on
# (`--plain`) and from 0x5800 on (the others) whose file it answers alike when the last bit of
# every F32 weight moves, over 64 copies. The others had five layers at first and no seed of 235
# and of 167 passed: libllama's own f16 noise grows with the depth, each indexer adds cuts that
# may be near ties, and each Q8_0 product adds activations that may round the other way.
SEEDS = {"": 0x5800, "--plain": 0x5700, "--q8": 0x5801}
SEEDS["--vl"] = SEEDS[""]
SEEDS["--engram"] = SEEDS[""]
SEEDS["--engram-q8"] = SEEDS["--q8"]

ENGRAM_NGRAM = 3
ENGRAM_HEADS = 2
ENGRAM_HEAD_DIM = 32
ENGRAM_PAD = 2
# Bucket counts, primes, one a head and layer.
ENGRAM_PRIMES = [53, 59, 61, 67, 71, 73, 79, 83]
COMPRESSED_VOCAB = 40
# The seeds of Engram's own tensors, the other tensors being those of the file without it.
# The rule is the one above, and this is its order, written and committed before any result and
# before Frink reads such a file: the first seed from 0x5910 on that passes every row. (0x5900
# showed that libllama loads the files, and is no candidate.)
#   --engram: tokens 3 7 11 19 23 5; `aperiodic_prompt`'s 230; the 100 of `frink parity`. On the
#     CPU over f32 K/V and over f16 with flash attention, and the first two on Metal too, the 230
#     there in sevens.
#   --engram-q8: the same 6 tokens on the CPU, over both. Then, for its golden, the first row of
#     `default_rng(0x5901).integers(3, 48, (200, 6))`, its third token made 11, that passes over
#     f32 and on Metal.
#   No two scores of an indexer may tie at a cut.
#   A prompt in one batch on Metal, for --engram: the first row of
#     `default_rng(0x5902).integers(3, 48, (200, 20))`, its fifth token made 11, where no copy
#     moves the KL by more than 1e-4, with tensor units and without.
# What came of it: --engram took the first seed and the first wide prompt. --engram-q8 took its
# second, a copy of the first moving the KL by 8e-4, and the fourth prompt, 17 39 11 24 9 32.
# That prompt did not hold on x86. libllama's answer there is 6.6e-2 from the one on ARM at step
# 27, the same tokens, where a value lies next to a rounding of Q8_0. The 64 copies had moved no
# bit, a last bit of the weights being less than what another order of summation moves. Moved by up
# to 2, 4 and 8 last bits, 3, 21 and 38 of 64 copies part by a KL above 1e-5. So the search goes on
# with the next row of the same list, which has to pass these first, over f32 on the CPU:
#   libllama built with ggml's generic kernels, which sum in another order;
#   64 copies with every F32 weight moved by up to 8 last bits. No row of the list passes that. So
#   by up to 4, and if no row passes that either, by up to 2.
# Neither may part by a KL above 1e-5. CI's libllama on x86 has the last word.
# What came of it: no row at 8 or at 4; at 2 the eighth, 5 5 11 28 25 40.
ENGRAM_SEEDS = {"--engram": 0x5910, "--engram-q8": 0x5911}


def engram_multipliers(layers: list[int]) -> list[int]:
    """`_engram_multipliers` of conversion/hy_v4_flash.py, with a seed of 0."""
    bound = (np.iinfo(np.int64).max // COMPRESSED_VOCAB) // 2
    of = [np.random.default_rng(10007 * (il + 1)).integers(0, bound, size=ENGRAM_NGRAM)
          for il in layers]
    return [int(m) * 2 + 1 for layer in of for m in layer]


def engram_token_map() -> list[int]:
    mapped = [(i * 7 + 3) % COMPRESSED_VOCAB for i in range(N_VOCAB)]
    mapped[19] = mapped[7]
    mapped[11] = mapped[30] = -1
    return mapped


def main(out_path: str, flag: str) -> None:
    plain, vl = (flag == f for f in ("--plain", "--vl"))
    q8 = flag.endswith("q8")
    engram = {"--engram": [0, 2], "--engram-q8": [1]}.get(flag, [])
    slides = [0, 1, 0] if plain else [1, 0] if q8 else [1, 0, 0]
    trunk = len(slides)
    # The MTP block is a layer without a window.
    slides = slides + [0] * vl
    heads = [6 if s else 4 for s in slides]
    kpool, kept, window = (4, 2, 5) if plain else (3, 3, 7)
    n_dense = 0 if plain else 1
    hc = 5 if plain else 3
    n_embd = 64 if q8 else 32
    latent = n_embd if plain else 32 if q8 else 24
    k_nope = 32 if q8 else 16
    v_head = 32 if q8 else 12
    k_head = k_nope + N_ROT
    rng = np.random.default_rng(SEEDS[flag])

    def rnd(*shape: int, s: float = 0.25) -> np.ndarray:
        return (rng.standard_normal(shape) * s).astype(np.float32)

    def near_one(*shape: int) -> np.ndarray:
        return (1.0 + rnd(*shape, s=0.3)).astype(np.float32)

    w = gguf.GGUFWriter(out_path, ARCH)

    def put(name: str, arr: np.ndarray) -> None:
        if q8 and arr.ndim > 1 and not any(k in name for k in EXACT):
            w.add_tensor(name, gguf.quants.quantize(arr, Q8), raw_dtype=Q8)
        else:
            w.add_tensor(name, arr)

    w.add_name("frink-hy_v4_flash-fixture")
    w.add_block_count(len(slides))
    w.add_context_length(CTX)
    w.add_embedding_length(n_embd)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(heads)
    w.add_head_count_kv(1)
    w.add_layer_norm_rms_eps(1e-3)
    w.add_rope_freq_base(10000.0)
    w.add_rope_freq_base_swa(500.0)
    w.add_sliding_window(window)
    w.add_sliding_window_pattern([bool(s) for s in slides])
    w.add_leading_dense_block_count(n_dense)
    w.add_vocab_size(N_VOCAB)
    w.add_q_lora_rank(Q_LORA)
    w.add_kv_lora_rank(KV_LORA)
    w.add_key_length(KV_LORA + N_ROT)
    w.add_value_length(KV_LORA)
    w.add_key_length_mla(k_head)
    w.add_value_length_mla(v_head)
    w.add_expert_feed_forward_length(N_FF_EXP)
    w.add_expert_count(N_EXPERT)
    w.add_expert_used_count(N_EXPERT_USED)
    w.add_expert_shared_count(N_SHARED)
    w.add_expert_weights_scale(1.7)
    w.add_expert_weights_norm(plain)
    w.add_expert_gating_func(
        gguf.ExpertGatingFuncType.SOFTMAX if plain else gguf.ExpertGatingFuncType.SIGMOID)
    if not plain:
        w.add_expert_latent_length(latent)
        w.add_swiglu_clamp_exp([0.3, 0.5, 0.0][:trunk] + [0.3] * vl)
    w.add_rope_dimension_count(N_ROT)
    if vl:
        w.add_rope_dimension_sections([4, 6, 6, 0])
        w.add_nextn_predict_layers(1)
    w.add_hyper_connection_count(hc)
    w.add_hyper_connection_epsilon(0.05)
    w.add_hyper_connection_magnitude(1.7)
    w.add_indexer_head_count(N_INDEX_HEAD)
    w.add_indexer_key_length(INDEX_KEY)
    w.add_indexer_top_k(kept * kpool)
    w.add_indexer_types([not s for s in slides[:trunk]])
    w.add_indexer_kpool(kpool)
    w.add_indexer_kpool_select_tail(True)
    columns = (ENGRAM_NGRAM - 1) * ENGRAM_HEADS
    primes = ENGRAM_PRIMES[:len(engram) * columns]
    if engram:
        w.add_ple_layers(engram)
        w.add_ple_ngram_size(ENGRAM_NGRAM)
        w.add_ple_heads_per_ngram(ENGRAM_HEADS)
        w.add_embedding_length_per_layer_input(ENGRAM_HEAD_DIM)
        w.add_ple_layer_multipliers(engram_multipliers(engram))
        w.add_ple_head_offsets([sum(primes[:i]) for i in range(len(primes))])
        w.add_ple_head_vocab_sizes(primes)
        w.add_engram_pad_token_id(ENGRAM_PAD)
        w.add_engram_token_map(engram_token_map())
    w.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0 if q8 else gguf.LlamaFileType.ALL_F32)

    w.add_tokenizer_model("llama")
    w.add_token_list(["<unk>", "<s>", "</s>"] + [f"tok{i}" for i in range(3, N_VOCAB)])
    w.add_token_scores([0.0] * N_VOCAB)
    w.add_token_types([
        int(gguf.TokenType.CONTROL if i < 3 else gguf.TokenType.NORMAL) for i in range(N_VOCAB)
    ])
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)
    w.add_add_bos_token(False)
    w.add_add_eos_token(False)

    # numpy shapes are ggml's `ne` reversed.
    put("token_embd.weight", rnd(N_VOCAB, n_embd, s=1.0))
    put("output_norm.weight", near_one(n_embd))
    put("output.weight", rnd(N_VOCAB, n_embd, s=0.6))
    put("output_hc_fn.weight", rnd(hc, hc * n_embd, s=0.1))
    put("output_hc_base.weight", rnd(hc, s=1.0))
    put("output_hc_scale.weight", np.float32([1.4]))
    for i, (slide, n_head) in enumerate(zip(slides, heads)):
        p = f"blk.{i}."
        mtp = i >= trunk
        for norm in ("attn_norm", "ffn_norm"):
            put(p + norm + ".weight", near_one(n_embd))
        for norm, by in (("post_attention_norm", 1.6), ("post_ffw_norm", 0.6)):
            put(p + norm + ".weight", by * near_one(n_embd))
        for site in () if mtp else ("attn", "ffn"):
            put(p + f"hc_{site}_fn.weight", rnd(2 * hc, hc * n_embd, s=0.1))
            put(p + f"hc_{site}_base.weight", rnd(2 * hc, s=0.8))
            # Of the pre gates and of the post gates.
            put(p + f"hc_{site}_scale.weight", np.float32([1.3, 0.8]) * near_one(2))
        put(p + "attn_sinks.weight", rnd(n_head, s=1.5))
        put(p + "attn_q_a.weight", rnd(Q_LORA, n_embd, s=0.1))
        put(p + "attn_q_a_norm.weight", near_one(Q_LORA))
        put(p + "attn_q_b.weight", rnd(n_head * k_head, Q_LORA, s=0.5))
        put(p + "attn_kv_a_mqa.weight", rnd(KV_LORA + N_ROT, n_embd, s=0.2))
        put(p + "attn_kv_a_norm.weight", near_one(KV_LORA))
        put(p + "attn_k_b.weight", rnd(n_head, KV_LORA, k_nope, s=0.3))
        put(p + "attn_v_b.weight", rnd(n_head, v_head, KV_LORA, s=0.3))
        put(p + "attn_gate.weight", rnd(n_head * v_head, n_embd, s=0.4))
        put(p + "attn_output.weight", rnd(n_embd, n_head * v_head, s=0.5))
        if not slide:
            put(p + "indexer.attn_q_b.weight", rnd(N_INDEX_HEAD * INDEX_KEY, Q_LORA, s=0.3))
            put(p + "indexer.attn_k.weight", rnd(INDEX_KEY, n_embd, s=0.3))
            put(p + "indexer.k_norm.weight", near_one(INDEX_KEY))
            put(p + "indexer.proj.weight", rnd(N_INDEX_HEAD, n_embd, s=0.5))
            put(p + "indexer_compressor_value.weight", rnd(INDEX_KEY, INDEX_KEY, s=0.1))
            put(p + "indexer_compressor_gate.weight", rnd(INDEX_KEY, INDEX_KEY, s=0.1))
            put(p + "indexer_compressor_ape.weight", rnd(kpool, INDEX_KEY, s=1.0))
            put(p + "indexer_compressor_norm.weight", near_one(INDEX_KEY))
        if i < n_dense:
            put(p + "ffn_gate.weight", rnd(N_FF, n_embd, s=0.4))
            put(p + "ffn_down.weight", rnd(n_embd, N_FF, s=0.3))
            put(p + "ffn_up.weight", rnd(N_FF, n_embd, s=0.4))
        else:
            put(p + "ffn_gate_inp.weight", rnd(N_EXPERT, n_embd, s=0.5))
            if not plain:
                put(p + "exp_probs_b.bias", rnd(N_EXPERT, s=0.2))
                put(p + "ffn_routed_down.weight", rnd(latent, n_embd, s=0.3))
                put(p + "ffn_routed_up.weight", rnd(n_embd, latent, s=0.3))
            put(p + "ffn_gate_exps.weight", rnd(N_EXPERT, N_FF_EXP, latent, s=0.4))
            put(p + "ffn_down_exps.weight", rnd(N_EXPERT, latent, N_FF_EXP, s=0.4))
            put(p + "ffn_up_exps.weight", rnd(N_EXPERT, N_FF_EXP, latent, s=0.4))
            shared = N_SHARED * N_FF_EXP
            put(p + "ffn_gate_shexp.weight", rnd(shared, n_embd, s=0.4))
            put(p + "ffn_down_shexp.weight", rnd(n_embd, shared, s=0.3))
            put(p + "ffn_up_shexp.weight", rnd(shared, n_embd, s=0.4))
        if mtp:
            for norm in ("enorm", "hnorm", "shared_head_norm"):
                put(p + f"nextn.{norm}.weight", near_one(n_embd))
            put(p + "nextn.eh_proj.weight", rnd(n_embd, 2 * n_embd))

    if engram:
        # Draws of its own: the rest of the file stays as it is.
        rng = np.random.default_rng(ENGRAM_SEEDS[flag])
        table = rnd(sum(primes), ENGRAM_HEAD_DIM, s=0.5)
        for e in range(len(engram)):
            at = e * columns + 1
            table[sum(primes[:at]):sum(primes[:at + 1])] /= 16
        name = "per_layer_token_embd.weight"
        bf16 = gguf.GGMLQuantizationType.BF16
        if q8:
            w.add_tensor(name, gguf.quants.quantize(table, bf16), raw_dtype=bf16)
        else:
            w.add_tensor(name, table)
        for i in engram:
            p = f"blk.{i}.engram_"
            put(p + "kv.weight", rnd((hc + 1) * n_embd, columns * ENGRAM_HEAD_DIM, s=0.1))
            put(p + "kv_b.weight", rnd(hc + 1, n_embd, s=0.5))
            put(p + "gate.weight", rnd(hc, n_embd, s=1.0))
            put(p + "lookup_norm.weight", near_one(columns, ENGRAM_HEAD_DIM))
            put(p + "pre_gamma.weight", 0.7 * near_one(n_embd))
            put(p + "hc_scale.weight", rnd(hc, n_embd, s=0.3))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    args = sys.argv[1:]
    flags = [a for a in args if a.startswith("--")]
    paths = [a for a in args if not a.startswith("--")]
    if len(paths) != 1 or len(flags) > 1 or not set(flags) <= set(SEEDS):
        sys.exit(__doc__)
    main(paths[0], flags[0] if flags else "")
