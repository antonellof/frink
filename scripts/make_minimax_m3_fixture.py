#!/usr/bin/env python3
"""Generate the tiny synthetic MiniMax-M3 GGUFs used by frink's `minimax-m3`
coverage (`crates/frink-models/tests/minimax_m3_graphs.rs`).

The keys and the tensors are those `conversion/minimax.py` writes at the pin,
read back by `src/models/minimax-m3.cpp`. Each form the graph can take is made
visible, so a wrong form moves the logits:

  * 4 layers: dense without an indexer, dense with one, and two routed with
    one. `indexer.types` says which, as `leading_dense_block_count` alone
    would not;
  * 4 query heads over 2 K/V heads, each K/V head with an indexer query of its
    own, so the two heads of a token read different blocks;
  * blocks of 4 positions of which 3 are kept, the last 2 always: from the
    13th token on the score chooses one block;
  * 16 of a head's 32 channels are rotated, and 16 of an index key's 64;
  * the feed-forwards are wide enough for swigluoai's limit of 7 to bind, and
    the experts' weights are normed and scaled by 1.3.

`--q8` is a file of two layers, a dense and a routed one, both with an
indexer, as `llama-quantize` writes it for Q8_0: the indexer's matrices stay
F32 as the converter has them, and so does the router.

The weights are pseudo-random from a fixed seed, so the files are byte-stable.
libllama alone chooses the seeds, in the order 0x4100, 0x4101, ... for the F32
file and 0x4200, 0x4201, ... for the Q8_0 file, before frink reads one:

  * the F32 file has the first seed from which 64 copies, every F32 tensor
    moved by one last bit, do not part (the same 32 tokens, KL at most 1e-5)
    for GRAPH_PROMPT and @APERIODIC, each over an F32 cache without flash
    attention, where llama.cpp reads every position, and with it over an F32
    and an F16 cache, where the indexer chooses;
  * the Q8_0 file has the first seed with four prompts of `prompts()` that
    pass #1212's sieve over an F16 cache with flash attention: 64 copies moved
    by up to two last bits, and a build with ggml's generic kernels. CI's
    oracle answered the first four, in order, and the golden is the first on
    which x86 and arm64 agree to 1e-5: the first of all.

`--wide` and `--wide-q8` are for Metal (`minimax_m3_metal.rs`): the first
three layers of the first file, at widths ggml-metal has its kernels for: heads of 64 and
index keys of 128 channels, experts 64 wide. The matrices are F16 in the one
and Q8_0 in the other, the norms, the router and the indexer's matrices F32 in
both. 600 tokens are 192 blocks with the padding, which ggml-metal ranks with
its radix select, and every shorter prompt 128 or fewer, which it sorts.

libllama's Metal alone chooses the seeds, from 0x5300 on for each file, and a
prompt for it (`aperiodic_prompt`, seeds 1 to 4), before frink reads one: the
first pair that no 64 copies, every F32 tensor moved by one last bit, move to
another token or by a KL above 1e-4, with tensor units and without, for the
first 12, 20, 40 (also in two batches of 20), 230 and 600 tokens. The cache is
F16 and flash attention is on auto.
Those are 0x5308 with prompt 4, the 36th pair, and 0x5306 with prompt 1, the
25th: on every pair before them a copy moved the answer further.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_minimax_m3_fixture.py OUT.gguf [--q8|--wide|--wide-q8]
"""

import sys

import numpy as np

import gguf

ARCH = "minimax-m3"
SEED = {"": 0x4101, "--q8": 0x4200, "--wide": 0x5308, "--wide-q8": 0x5306}

N_HEAD = 4
N_HEAD_KV = 2
BLOCK = 4
TOP_K = 3
LOCAL = 2
N_EXPERT = 6
N_EXPERT_USED = 2
N_SHARED = 2
N_VOCAB = 48


def prompts() -> list[list[int]]:
    """The Q8_0 file's candidate prompts, in the order they are tried. Long
    enough for the indexer to choose inside the prompt."""
    return np.random.default_rng(0x41).integers(3, N_VOCAB, (32, 20)).tolist()


def main(out_path: str, flag: str = "") -> None:
    wide, q8 = flag.startswith("--wide"), flag.endswith("q8")
    two_layers = flag == "--q8"
    indexed = [False, True, True] if wide else [False, True, True, True]
    indexed = [True, True] if two_layers else indexed
    n_dense = 1 if two_layers else 2
    # 32 is the narrowest head that ggml-metal has flash attention for.
    N_EMBD, HEAD_DIM, N_ROT, INDEX_KEY = (128, 64, 32, 128) if wide else (64, 32, 16, 64)
    N_FF, N_FF_EXP, CTX = (192, 64, 1024) if wide else (96, 32, 512)
    n_layer = len(indexed)
    rng = np.random.default_rng(SEED[flag])

    def rnd(*shape: int, scale: float) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def norm(n: int) -> np.ndarray:
        return (1.0 + rng.standard_normal(n) * 0.3).astype(np.float32)

    w = gguf.GGUFWriter(out_path, ARCH)
    w.add_name("frink-minimax-m3-fixture")
    w.add_block_count(n_layer)
    w.add_context_length(CTX)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    w.add_key_length(HEAD_DIM)
    w.add_value_length(HEAD_DIM)
    w.add_layer_norm_rms_eps(1e-3)
    w.add_rope_freq_base(5000.0)
    w.add_rope_dimension_count(N_ROT)
    w.add_expert_count(N_EXPERT)
    w.add_expert_used_count(N_EXPERT_USED)
    w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
    w.add_expert_feed_forward_length(N_FF_EXP)
    w.add_expert_shared_count(N_SHARED)
    w.add_expert_weights_scale(1.3)
    w.add_expert_weights_norm(True)
    w.add_leading_dense_block_count(n_dense)
    w.add_indexer_head_count(N_HEAD_KV)
    w.add_indexer_key_length(INDEX_KEY)
    w.add_indexer_top_k(TOP_K)
    w.add_indexer_block_size(BLOCK)
    w.add_indexer_local_blocks(LOCAL)
    w.add_indexer_types(indexed)
    kinds = gguf.LlamaFileType
    w.add_file_type(kinds.MOSTLY_Q8_0 if q8 else kinds.MOSTLY_F16 if wide else kinds.ALL_F32)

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

    def matrix(name: str, arr: np.ndarray) -> None:
        if q8:
            kind = gguf.GGMLQuantizationType.Q8_0
            w.add_tensor(name, gguf.quants.quantize(arr, kind), raw_dtype=kind)
        else:
            w.add_tensor(name, arr.astype(np.float16) if wide else arr)

    # numpy shapes are ggml's `ne` reversed.
    matrix("token_embd.weight", rnd(N_VOCAB, N_EMBD, scale=1.0))
    w.add_tensor("output_norm.weight", norm(N_EMBD))
    matrix("output.weight", rnd(N_VOCAB, N_EMBD, scale=0.4))
    for il in range(n_layer):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", norm(N_EMBD))
        matrix(p + "attn_q.weight", rnd(N_HEAD * HEAD_DIM, N_EMBD, scale=0.25))
        matrix(p + "attn_k.weight", rnd(N_HEAD_KV * HEAD_DIM, N_EMBD, scale=0.25))
        matrix(p + "attn_v.weight", rnd(N_HEAD_KV * HEAD_DIM, N_EMBD, scale=0.25))
        matrix(p + "attn_output.weight", rnd(N_EMBD, N_HEAD * HEAD_DIM, scale=0.08))
        w.add_tensor(p + "attn_q_norm.weight", norm(HEAD_DIM))
        w.add_tensor(p + "attn_k_norm.weight", norm(HEAD_DIM))
        w.add_tensor(p + "ffn_norm.weight", norm(N_EMBD))
        if indexed[il]:
            w.add_tensor(p + "indexer.q_proj.weight",
                         rnd(N_HEAD_KV * INDEX_KEY, N_EMBD, scale=0.25))
            w.add_tensor(p + "indexer.k_proj.weight", rnd(INDEX_KEY, N_EMBD, scale=0.25))
            w.add_tensor(p + "indexer.q_norm.weight", norm(INDEX_KEY))
            w.add_tensor(p + "indexer.k_norm.weight", norm(INDEX_KEY))
        if il < n_dense:
            matrix(p + "ffn_gate.weight", rnd(N_FF, N_EMBD, scale=0.6))
            matrix(p + "ffn_up.weight", rnd(N_FF, N_EMBD, scale=0.6))
            matrix(p + "ffn_down.weight", rnd(N_EMBD, N_FF, scale=0.01))
            continue
        w.add_tensor(p + "ffn_gate_inp.weight", rnd(N_EXPERT, N_EMBD, scale=0.15))
        w.add_tensor(p + "exp_probs_b.bias", rnd(N_EXPERT, scale=0.2))
        matrix(p + "ffn_gate_exps.weight", rnd(N_EXPERT, N_FF_EXP, N_EMBD, scale=0.6))
        matrix(p + "ffn_up_exps.weight", rnd(N_EXPERT, N_FF_EXP, N_EMBD, scale=0.6))
        matrix(p + "ffn_down_exps.weight", rnd(N_EXPERT, N_EMBD, N_FF_EXP, scale=0.02))
        shared = N_SHARED * N_FF_EXP
        matrix(p + "ffn_gate_shexp.weight", rnd(shared, N_EMBD, scale=0.6))
        matrix(p + "ffn_up_shexp.weight", rnd(shared, N_EMBD, scale=0.6))
        matrix(p + "ffn_down_shexp.weight", rnd(N_EMBD, shared, scale=0.01))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] not in SEED):
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    main(*sys.argv[1:])
