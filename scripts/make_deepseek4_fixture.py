#!/usr/bin/env python3
"""Generate the tiny synthetic DeepSeek-V4 GGUFs used by frink's
`deepseek4` coverage (`crates/frink-models/tests/deepseek4_graphs.rs` and
the oracle's `frink parity` rows).

`src/models/deepseek4.cpp` and `src/llama-kv-cache-dsv4.cpp` at the pin.
Each form the graph can take is made visible, so a wrong form moves the
logits:

  * compression ratios `[0, 4, 128, 4, 0, 128]`: uncompressed, CSA (with
    the lightning indexer) and HCA layers, over a raw window of 8. The
    long goldens run past position 256, so two HCA blocks and 64 CSA
    blocks complete, and a token reads its history almost only through
    compressed rows. The array is one entry longer than the layers, as
    the converter writes it;
  * `attention.indexer.top_k` 3 with 8 indexer heads, so from position 15
    on the indexer excludes blocks and zero-score ties are unlikely;
  * RoPE on the trailing 16 dims only (`rope.dimension_count`), with a
    compress base (500) away from `rope.freq_base` (10000) and YaRN that
    only the compressed layers read;
  * hyper-connection mixes far from the identity (weights and biases of
    order one, per-site scales), 3 Sinkhorn iterations;
  * two hash-routed layers (`ffn_gate_tid2eid`), then `exp_probs_b`;
    `expert_weights_scale` 1.5, weights normalised;
  * `swiglu_clamp_exp` / `_shexp` differ from each other and by layer and
    bind on many gates; two shared experts' width;
  * attention sinks per head, and a grouped (2 groups) output projection.

`--mxfp4` writes the file as the converter does (conversion/deepseek.py):
experts MXFP4, projections and the embedding Q8_0, the hyper-connection
matrices BF16. Its attention head is 64 wide and its indexer head 128,
as wide as the real file's, so the indexer's Hadamard block is 128 and
not the smallest one (llama-kv-cache.cpp:328-336). The two widths never
agree in a fixture: where they do, libllama at the pin does not return
from context creation (the same loop over a cache with no layers).

`--q8` writes the experts and projections Q8_0 with the 32-wide head:
the file the expert store streams.

`--mtp` appends one MTP block (`nextn_predict_layers` 1) behind the same
weights: the text graph does not run it, so its logits are the plain
fixture's.

Weights are pseudo-random from a fixed seed so the files are
byte-stable.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_deepseek4_fixture.py OUT.gguf [--mxfp4 | --q8] [--mtp]
"""

import sys

import numpy as np

import gguf

ARCH = "deepseek4"
N_EMBD = 32
N_HEAD = 4
N_ROT = 16
Q_LORA = 32
O_GROUPS = 2
O_LORA = 16
RATIOS = [0, 4, 128, 4, 0, 128]
N_HASH = 2
WINDOW = 8
IDX_HEADS = 8
IDX_TOP_K = 3
HC = 4
HC_MIX = (2 + HC) * HC
N_EXPERT = 4
N_EXPERT_USED = 2
N_SHARED = 2
N_FF_EXP = 32
N_VOCAB = 48
CTX = 1024

Q8 = gguf.GGMLQuantizationType.Q8_0
BF16 = gguf.GGMLQuantizationType.BF16
MXFP4 = gguf.GGMLQuantizationType.MXFP4


def mxfp4_blocks(rng: np.random.Generator, *shape: int) -> np.ndarray:
    """Random MXFP4 rows: an exponent byte then 32 nibbles per block."""
    blocks = shape[-1] // 32
    out = rng.integers(0, 256, size=(*shape[:-1], blocks, 17), dtype=np.uint8)
    out[..., 0] = rng.integers(123, 126, size=out.shape[:-1], dtype=np.uint8)
    return out.reshape(*shape[:-1], blocks * 17)


def main(out_path: str, q8: bool, mxfp4: bool, mtp: bool) -> None:
    head, idx_head = (64, 128) if mxfp4 else (32, 64)
    n_layer = len(RATIOS)
    n_blocks = n_layer + int(mtp)
    rng = np.random.default_rng(0xD5F4)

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

    proj = Q8 if q8 or mxfp4 else None
    hc_kind = BF16 if mxfp4 else None

    def put_experts(name: str, *shape: int, s: float) -> None:
        if mxfp4:
            w.add_tensor(name, mxfp4_blocks(rng, *shape), raw_dtype=MXFP4)
        else:
            put(name, rnd(*shape, s=s), proj)

    w.add_name("frink-deepseek4-fixture")
    w.add_block_count(n_blocks)
    w.add_context_length(CTX)
    w.add_embedding_length(N_EMBD)
    w.add_embedding_length_out(N_EMBD * HC)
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
    w.add_expert_shared_count(N_SHARED)
    w.add_expert_weights_scale(1.5)
    w.add_expert_weights_norm(True)
    w.add_expert_gating_func(gguf.ExpertGatingFuncType.SQRTSOFTPLUS)
    w.add_swiglu_clamp_exp([0.3 + 0.1 * i for i in range(n_blocks)])
    w.add_swiglu_clamp_shexp([0.8 - 0.1 * i for i in range(n_blocks)])
    w.add_indexer_head_count(IDX_HEADS)
    w.add_indexer_key_length(idx_head)
    w.add_indexer_top_k(IDX_TOP_K)
    w.add_attention_output_group_count(O_GROUPS)
    w.add_attention_output_lora_rank(O_LORA)
    w.add_attention_compress_ratios(RATIOS + [0])
    w.add_attention_compress_rope_freq_base(500.0)
    w.add_hyper_connection_count(HC)
    w.add_hyper_connection_sinkhorn_iterations(3)
    w.add_hyper_connection_epsilon(1e-6)
    w.add_hash_layer_count(N_HASH)
    if mtp:
        w.add_nextn_predict_layers(1)
    w.add_file_type(
        gguf.LlamaFileType.MOSTLY_Q8_0 if q8 or mxfp4 else gguf.LlamaFileType.ALL_F32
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
    put("output_hc_fn.weight", rnd(HC, HC * N_EMBD, s=0.2), hc_kind)
    put("output_hc_base.weight", rnd(HC, s=0.8))
    put("output_hc_scale.weight", near_one(1))

    for i in range(n_blocks):
        p = f"blk.{i}."
        ratio = RATIOS[i] if i < n_layer else 0
        put(p + "attn_norm.weight", near_one(N_EMBD))
        put(p + "attn_sinks.weight", rnd(N_HEAD, s=0.8))
        put(p + "attn_q_a.weight", rnd(Q_LORA, N_EMBD), proj)
        put(p + "attn_q_a_norm.weight", near_one(Q_LORA))
        put(p + "attn_q_b.weight", rnd(N_HEAD * head, Q_LORA, s=0.4), proj)
        put(p + "attn_kv.weight", rnd(head, N_EMBD, s=0.4), proj)
        put(p + "attn_kv_a_norm.weight", near_one(head))
        put(p + "attn_output_a.weight", rnd(O_LORA * O_GROUPS, N_HEAD * head // O_GROUPS), proj)
        put(p + "attn_output_b.weight", rnd(N_EMBD, O_LORA * O_GROUPS), proj)
        for site in ("attn", "ffn"):
            put(p + f"hc_{site}_fn.weight", rnd(HC_MIX, HC * N_EMBD, s=0.12), hc_kind)
            put(p + f"hc_{site}_base.weight", rnd(HC_MIX, s=0.8))
            put(p + f"hc_{site}_scale.weight", near_one(3))
        if ratio:
            coff = 2 if ratio == 4 else 1
            put(p + "attn_compressor_kv.weight", rnd(coff * head, N_EMBD, s=0.4), proj)
            put(p + "attn_compressor_gate.weight", rnd(coff * head, N_EMBD, s=0.4), proj)
            put(p + "attn_compressor_ape.weight", rnd(ratio, coff * head, s=0.8))
            put(p + "attn_compressor_norm.weight", near_one(head))
        if ratio == 4:
            put(p + "indexer.proj.weight", near_one(IDX_HEADS, N_EMBD), proj)
            put(p + "indexer.attn_q_b.weight", rnd(IDX_HEADS * idx_head, Q_LORA), proj)
            put(p + "indexer_compressor_kv.weight", rnd(2 * idx_head, N_EMBD), proj)
            put(p + "indexer_compressor_gate.weight", rnd(2 * idx_head, N_EMBD), proj)
            put(p + "indexer_compressor_ape.weight", rnd(ratio, 2 * idx_head, s=0.8))
            put(p + "indexer_compressor_norm.weight", near_one(idx_head))

        put(p + "ffn_gate_inp.weight", rnd(N_EXPERT, N_EMBD, s=0.5))
        if i < N_HASH:
            table = np.stack([rng.permutation(N_EXPERT)[:N_EXPERT_USED] for _ in range(N_VOCAB)])
            w.add_tensor(p + "ffn_gate_tid2eid.weight", table.astype(np.int32))
        else:
            put(p + "exp_probs_b.bias", rnd(N_EXPERT, s=0.6))
        put(p + "ffn_norm.weight", near_one(N_EMBD))
        put_experts(p + "ffn_gate_exps.weight", N_EXPERT, N_FF_EXP, N_EMBD, s=0.3)
        put_experts(p + "ffn_down_exps.weight", N_EXPERT, N_EMBD, N_FF_EXP, s=0.5)
        put_experts(p + "ffn_up_exps.weight", N_EXPERT, N_FF_EXP, N_EMBD, s=0.3)
        n_sh = N_SHARED * N_FF_EXP
        put(p + "ffn_gate_shexp.weight", rnd(n_sh, N_EMBD, s=0.3), proj)
        put(p + "ffn_down_shexp.weight", rnd(N_EMBD, n_sh, s=0.4), proj)
        put(p + "ffn_up_shexp.weight", rnd(n_sh, N_EMBD, s=0.3), proj)
        if i >= n_layer:
            put(p + "nextn.eh_proj.weight", rnd(N_EMBD, 2 * N_EMBD), proj)
            put(p + "nextn.enorm.weight", near_one(N_EMBD))
            put(p + "nextn.hnorm.weight", near_one(N_EMBD))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    args = sys.argv[1:]
    flags = {a for a in args if a.startswith("--")}
    paths = [a for a in args if not a.startswith("--")]
    if len(paths) != 1 or flags - {"--q8", "--mxfp4", "--mtp"} or {"--q8", "--mxfp4"} <= flags:
        sys.exit(__doc__)
    main(paths[0], "--q8" in flags, "--mxfp4" in flags, "--mtp" in flags)
