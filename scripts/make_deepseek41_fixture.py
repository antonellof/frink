#!/usr/bin/env python3
"""Generate the tiny synthetic DeepSeek-V4.1 GGUFs used by frink's
`deepseek41` coverage (`crates/frink-models/tests/deepseek41_graphs.rs`
and the oracle's `frink parity` rows).

`src/models/deepseek41.cpp` and `src/llama-kv-cache-dsv4.cpp` at the pin,
laid out as conversion/deepseek41.py writes it. Each form the graph can
take is made visible, so a wrong form moves the logits:

  * ratios `[0, 2, 2, 2, 2, 1, 1, 1, 1, 0]` over a raw window of 8, with
    compressed rows owned by layers 1, 3 and 5 and top-k selections by
    1, 3, 4, 5, 6 and 8. So layer 2 borrows both from layer 1, layer 4
    takes layer 3's rows with a selection of its own, and layer 7 takes
    layer 5's rows with layer 6's selection;
  * layer 5 is the candidate source: the 2 best blocks of 4 rows, so from
    position 8 on layers 6 and 8 are kept from rows they would choose;
  * layers 6 to 9 run only the last 8 tokens of a longer batch, so the
    answer depends on where the batches end, as libllama's does;
  * Engram on layers 1 and 4 with a 3-gram hash, 2 heads per order and
    bucket counts that never repeat. The plain file's token map stops
    before the vocabulary does, so the last tokens are dead, and two
    tokens share an id;
  * `attention.indexer.top_k` 3 with 16 indexer heads whose weights take
    both signs, so that no two rows or runs tie at a score of 0 where a
    choice is cut (ADR 0009: the order of ties is unspecified), RoPE on
    the trailing 16 dims, a compress base and YaRN only the compressed layers
    read, hyper-connection mixes far from the identity, clamps that bind,
    `exp_probs_b` on every layer. The two head widths are equal, which
    libllama cannot load for `deepseek4` and can here.

`--mxfp4` writes the types the converter writes: experts MXFP4, the
Engram table, the projections and the hyper-connection matrices BF16, the
router and the Engram gate F32, and a token map as long as the
vocabulary. Its attention head is 128 wide and its indexer head 64, the
indexer the narrower one as in the real file.

`--q8` writes the experts, the projections and the Engram table Q8_0: the
file the expert store streams, and a quantized table (llama-quantize
gives it the token embedding's type).

Weights are pseudo-random from a fixed seed so the files are
byte-stable.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_deepseek41_fixture.py OUT.gguf [--mxfp4 | --q8]
"""

import sys

import numpy as np

import gguf

from make_deepseek4_fixture import BF16, MXFP4, Q8, mxfp4_blocks

ARCH = "deepseek41"
N_EMBD = 32
N_HEAD = 4
N_ROT = 16
Q_LORA = 32
O_GROUPS = 2
O_LORA = 16
RATIOS = [0, 2, 2, 2, 2, 1, 1, 1, 1, 0]
KV_SOURCES = [1, 3, 5]
INDEX_SOURCES = [1, 3, 4, 5, 6, 8]
CAND_SOURCE = 5
CAND_TOP_K_BLOCKS = 2
CAND_BLOCK = 4
WINDOW = 8
IDX_HEADS = 16
IDX_TOP_K = 3
HC = 4
HC_MIX = (2 + HC) * HC
N_EXPERT = 4
N_EXPERT_USED = 2
N_FF_EXP = 32
N_VOCAB = 48
CTX = 1024

ENGRAM_LAYERS = [1, 4]
ENGRAM_NGRAM = 3
ENGRAM_HEADS = 2
ENGRAM_HEAD_DIM = 32
ENGRAM_PAD = 2
# Engram bucket counts: primes, none used twice, as `engram_primes`.
ENGRAM_PRIMES = [53, 59, 61, 67, 71, 73, 79, 83]
COMPRESSED_VOCAB = 40


def engram_multipliers() -> list[int]:
    """conversion/deepseek41.py's: odd, and far wider than 32 bits."""
    bound = (np.iinfo(np.int64).max // COMPRESSED_VOCAB) // 2
    out = []
    for il in ENGRAM_LAYERS:
        rng = np.random.default_rng(10007 * il)
        values = rng.integers(low=0, high=bound, size=(ENGRAM_NGRAM,), dtype=np.int64)
        out += [int(v) * 2 + 1 for v in values]
    return out


def main(out_path: str, q8: bool, mxfp4: bool) -> None:
    head, idx_head = (128, 64) if mxfp4 else (32, 32)
    n_layer = len(RATIOS)
    rng = np.random.default_rng(0xD541)

    def rnd(*shape: int, s: float = 0.25) -> np.ndarray:
        return (rng.standard_normal(shape) * s).astype(np.float32)

    def near_one(*shape: int) -> np.ndarray:
        return (1.0 + rnd(*shape, s=0.3)).astype(np.float32)

    w = gguf.GGUFWriter(out_path, ARCH)

    def put(name: str, arr: np.ndarray, kind=None) -> None:
        if kind is None or arr.shape[-1] % 32 != 0:
            w.add_tensor(name, arr)
        else:
            w.add_tensor(name, gguf.quants.quantize(arr, kind), raw_dtype=kind)

    proj = Q8 if q8 else BF16 if mxfp4 else None
    hc_kind = BF16 if mxfp4 else None

    def put_experts(name: str, *shape: int, s: float) -> None:
        if mxfp4:
            w.add_tensor(name, mxfp4_blocks(rng, *shape), raw_dtype=MXFP4)
        else:
            put(name, rnd(*shape, s=s), proj)

    w.add_name("frink-deepseek41-fixture")
    w.add_block_count(n_layer)
    w.add_context_length(CTX)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(N_FF_EXP)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(1)
    w.add_key_length(head)
    w.add_value_length(head)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_dimension_count(N_ROT)
    w.add_rope_freq_base(10000.0)
    w.add_rope_scaling_type(gguf.RopeScalingType.YARN)
    w.add_rope_scaling_factor(4.0)
    w.add_rope_scaling_orig_ctx_len(128)
    w.add_rope_scaling_yarn_beta_fast(32.0)
    w.add_rope_scaling_yarn_beta_slow(1.0)
    w.add_q_lora_rank(Q_LORA)
    w.add_sliding_window(WINDOW)
    w.add_expert_count(N_EXPERT)
    w.add_expert_used_count(N_EXPERT_USED)
    w.add_expert_feed_forward_length(N_FF_EXP)
    w.add_expert_shared_count(1)
    w.add_expert_weights_scale(1.5)
    w.add_expert_weights_norm(True)
    w.add_expert_gating_func(gguf.ExpertGatingFuncType.SQRTSOFTPLUS)
    w.add_swiglu_clamp_exp([0.3 + 0.1 * i for i in range(n_layer)])
    w.add_swiglu_clamp_shexp([1.3 - 0.1 * i for i in range(n_layer)])
    w.add_indexer_head_count(IDX_HEADS)
    w.add_indexer_key_length(idx_head)
    w.add_indexer_top_k(IDX_TOP_K)
    w.add_attention_output_group_count(O_GROUPS)
    w.add_attention_output_lora_rank(O_LORA)
    w.add_attention_compress_ratios(RATIOS)
    w.add_attention_compress_rope_freq_base(500.0)
    w.add_hyper_connection_count(HC)
    w.add_hyper_connection_sinkhorn_iterations(3)
    w.add_hyper_connection_epsilon(1e-6)
    w.add_hash_layer_count(0)
    w.add_attention_kv_source_layers(KV_SOURCES)
    w.add_indexer_source_layers(INDEX_SOURCES)
    w.add_indexer_candidate_source_layer(CAND_SOURCE)
    w.add_indexer_candidate_top_k_blocks(CAND_TOP_K_BLOCKS)
    w.add_indexer_candidate_block_size(CAND_BLOCK)

    w.add_key_value(gguf.Keys.PerLayerEmbedding.LAYERS.format(arch=ARCH), ENGRAM_LAYERS,
                    gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT32)
    w.add_ple_ngram_size(ENGRAM_NGRAM)
    w.add_ple_heads_per_ngram(ENGRAM_HEADS)
    w.add_embedding_length_per_layer_input(ENGRAM_HEAD_DIM)
    w.add_ple_layer_multipliers(engram_multipliers())
    w.add_ple_head_offsets([sum(ENGRAM_PRIMES[:i]) for i in range(len(ENGRAM_PRIMES))])
    w.add_ple_head_vocab_sizes(ENGRAM_PRIMES)
    w.add_engram_pad_token_id(ENGRAM_PAD)
    # Not the identity, and 9 and 11 collapse.
    mapped = [(i * 7 + 3) % COMPRESSED_VOCAB for i in range(N_VOCAB if mxfp4 else 44)]
    mapped[11] = mapped[9]
    w.add_engram_token_map(mapped)
    w.add_file_type(
        gguf.LlamaFileType.MOSTLY_Q8_0 if q8
        else gguf.LlamaFileType.MOSTLY_BF16 if mxfp4 else gguf.LlamaFileType.ALL_F32
    )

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
    put("token_embd.weight", rnd(N_VOCAB, N_EMBD, s=1.0), proj)
    put("output_norm.weight", near_one(N_EMBD))
    put("output.weight", rnd(N_VOCAB, N_EMBD, s=0.6), proj)
    put("per_layer_token_embd.weight", rnd(sum(ENGRAM_PRIMES), ENGRAM_HEAD_DIM, s=0.5), proj)

    for i in range(n_layer):
        p = f"blk.{i}."
        put(p + "attn_norm.weight", near_one(N_EMBD))
        put(p + "attn_sinks.weight", rnd(N_HEAD, s=0.8))
        put(p + "attn_q_a.weight", rnd(Q_LORA, N_EMBD), proj)
        put(p + "attn_q_a_norm.weight", near_one(Q_LORA))
        # No norm follows this one, so its scale reaches the scores.
        put(p + "attn_q_b.weight", rnd(N_HEAD * head, Q_LORA, s=0.3), proj)
        put(p + "attn_kv.weight", rnd(head, N_EMBD, s=0.4), proj)
        put(p + "attn_kv_a_norm.weight", near_one(head))
        put(p + "attn_output_a.weight", rnd(O_LORA * O_GROUPS, N_HEAD * head // O_GROUPS), proj)
        put(p + "attn_output_b.weight", rnd(N_EMBD, O_LORA * O_GROUPS), proj)
        for site in ("attn", "ffn"):
            put(p + f"hc_{site}_fn.weight", rnd(HC_MIX, HC * N_EMBD, s=0.12), hc_kind)
            put(p + f"hc_{site}_base.weight", rnd(HC_MIX, s=0.8))
            put(p + f"hc_{site}_scale.weight", near_one(3))
        if i in KV_SOURCES:
            put(p + "attn_compressor_kv.weight", rnd(head, N_EMBD, s=0.4), proj)
            put(p + "attn_compressor_norm.weight", near_one(head))
            if RATIOS[i] > 1:
                put(p + "attn_compressor_gate.weight", rnd(head, N_EMBD, s=0.8), proj)
            put(p + "indexer.attn_k.weight", rnd(idx_head, head), proj)
            put(p + "indexer.k_norm.weight", near_one(idx_head))
        if i in INDEX_SOURCES:
            put(p + "indexer.attn_q_b.weight", rnd(IDX_HEADS * idx_head, Q_LORA), proj)
            put(p + "indexer.proj.weight", rnd(IDX_HEADS, N_EMBD, s=1.0), proj)
        if i in ENGRAM_LAYERS:
            n_cols = (ENGRAM_NGRAM - 1) * ENGRAM_HEADS
            put(p + "engram_kv.weight", rnd((HC + 1) * N_EMBD, n_cols * ENGRAM_HEAD_DIM), proj)
            put(p + "engram_gate.weight", rnd(HC, N_EMBD, s=1.0))

        put(p + "ffn_gate_inp.weight", rnd(N_EXPERT, N_EMBD, s=0.5))
        put(p + "exp_probs_b.bias", rnd(N_EXPERT, s=0.6))
        put(p + "ffn_norm.weight", near_one(N_EMBD))
        put_experts(p + "ffn_gate_exps.weight", N_EXPERT, N_FF_EXP, N_EMBD, s=0.3)
        put_experts(p + "ffn_down_exps.weight", N_EXPERT, N_EMBD, N_FF_EXP, s=0.5)
        put_experts(p + "ffn_up_exps.weight", N_EXPERT, N_FF_EXP, N_EMBD, s=0.3)
        put(p + "ffn_gate_shexp.weight", rnd(N_FF_EXP, N_EMBD, s=0.3), proj)
        put(p + "ffn_down_shexp.weight", rnd(N_EMBD, N_FF_EXP, s=0.4), proj)
        put(p + "ffn_up_shexp.weight", rnd(N_FF_EXP, N_EMBD, s=0.3), proj)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    args = sys.argv[1:]
    flags = {a for a in args if a.startswith("--")}
    paths = [a for a in args if not a.startswith("--")]
    if len(paths) != 1 or flags - {"--q8", "--mxfp4"} or len(flags) > 1:
        sys.exit(__doc__)
    main(paths[0], "--q8" in flags, "--mxfp4" in flags)
