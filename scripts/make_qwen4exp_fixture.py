#!/usr/bin/env python3
"""Generate the tiny synthetic Qwen4 GGUFs used by frink's `qwen4exp`
coverage (`crates/frink-models/tests/qwen4exp_graphs.rs` and the oracle's
`frink parity` rows).

`src/models/qwen4exp.cpp` at the pin. Each form the graph can take is made
visible, so a wrong form moves the logits:

  * three streams, whose mean is not a power of two, mixed by gates far
    from one half;
  * linear attention on layers 0, 1, 3 and 4, stated as an array the
    interval rule would not give, with fewer K heads than V heads and a
    sigmoid output gate;
  * full attention on layers 2, 5 and 6: 2 and 6 choose 2 blocks of 4
    positions (`attention.indexer.top_k` 8), so the choice binds from the
    13th token on, and 5 has a compress ratio of 0 and reads every
    position. 16 indexer heads of both signs, so that no two blocks tie at
    a score of 0 where the choice is cut (ADR 0009);
  * the n-gram table on layer 1, 3-grams over 2 heads per order, with an
    end token (19) that is inside the golden prompts and is not the
    tokenizer's, and a convolution of kernel 3 dilated by 3;
  * routed experts beside a shared one of another width.

`--merged` writes what the converter writes: `[down | inject]`,
`[qkv | gate]` and `[beta | alpha]` as one tensor each, the recurrent
layers by interval, four streams, and no `output.weight`.

`--dense` has no experts, no n-gram table and no compress ratios, and the
stream norms stored flat.

`--q8` stores experts, projections and the n-gram table as Q8_0 with a
`.scale` beside the table, over the merged layout.

`--mtp` appends an MTP block, which the text graph does not run, to the
plain file or to a `--merged` one: the same tokens as without it. The block
is one more layer that chooses blocks. `--mtp-alone` is the plain one
without its trunk, as `convert_hf_to_gguf.py --mtp` writes it: a head for
`-md`, not a model.

`--vision` is a text model that images are decoded through (`--qwen3vl
--plain` of make_qwen2vl_mmproj_fixture.py makes its projector): Qwen's
vision marker tokens, and rope sections that leave two of the eight bands
on the fourth position stream, which a token, an image row and a block's
key each set to another value. The plain layout also says which token an
image row is hashed as (`ple.image_token_id`); `--merged` does not, and
then it is the end token.

Weights are pseudo-random from a fixed seed so the files are byte-stable.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_qwen4exp_fixture.py OUT.gguf [--merged | --dense | --q8] [--mtp | --mtp-alone | --vision]
"""

import sys

import numpy as np

import gguf

ARCH = "qwen4exp"
Q8 = gguf.GGMLQuantizationType.Q8_0
N_HEAD = 4
N_KV = 2
HEAD_DIM = 32
N_ROT = 16
SECTIONS = [3, 3, 2, 0]
# IMROPE turns the bands by t, h, w, t, h, e, t, e.
VISION_SECTIONS = [4, 2, 1, 0]
VISION_FREQ_BASE = 100.0
VISION_TOKENS = ["<|vision_start|>", "<|vision_end|>", "<|image_pad|>"]
IMAGE_TOKEN = 5
IDX_HEADS = 16
IDX_DIM = 32
IDX_TOP_K = 8
RATIO = 4
D_CONV = 4
SSM_DIM = 16
N_K_HEADS = 2
N_V_HEADS = 4
N_EXPERT = 4
N_EXPERT_USED = 2
N_FF_EXP = 32
N_FF_SHEXP = 64
N_FF = 96
N_VOCAB = 48
CTX = 1024
PLE_LAYER = 1
PLE_KERNEL = 3
PLE_EOS = 19
# Row counts of the n-gram heads, never used twice.
PLE_VOCABS = [53, 59, 61, 67]
# conversion/qwen4exp.py's are about 45 bits wide.
PLE_MULTIPLIERS = [23456789012345, 31415926535897, 27182818284591]


def main(out_path: str, flags: set) -> None:
    q8 = "--q8" in flags
    dense = "--dense" in flags
    alone = "--mtp-alone" in flags
    mtp = alone or "--mtp" in flags
    merged = q8 or "--merged" in flags
    vision = "--vision" in flags
    n_embd = 64 if q8 else 32
    hc = 4 if merged else 3
    lr = 32 if q8 else 8
    hc_dim = hc * n_embd
    heads_per_ngram = 1 if q8 else 2
    n_ple_heads = 2 * heads_per_ngram
    ple_dim = n_embd // n_ple_heads
    vocabs = PLE_VOCABS[:n_ple_heads]
    recurrent = (
        [(i + 1) % 4 != 0 for i in range(8)] if merged
        else [True, True, False, True, True, False, False]
    )
    n_layer = len(recurrent)
    n_all = n_layer + int(mtp)
    ratios = [0 if r else RATIO for r in recurrent] + [RATIO] * int(mtp)
    if not merged:
        ratios[5] = 0
    # The MTP block is written last, so the trunk is drawn the same.
    rng = np.random.default_rng(0x4E4E)

    def rnd(*shape: int, s: float = 0.25) -> np.ndarray:
        return (rng.standard_normal(shape) * s).astype(np.float32)

    def near_one(*shape: int) -> np.ndarray:
        return (1.0 + rnd(*shape, s=0.3)).astype(np.float32)

    w = gguf.GGUFWriter(out_path, ARCH)

    def put(name: str, arr: np.ndarray) -> None:
        kept = ("token_embd.", "output.", f"blk.{n_layer}.")
        if alone and not name.startswith(kept):
            return
        if q8 and arr.ndim > 1 and arr.shape[-1] % 32 == 0 and "norm" not in name:
            w.add_tensor(name, gguf.quants.quantize(arr, Q8), raw_dtype=Q8)
        else:
            w.add_tensor(name, arr)

    def put_pair(prefix: str, joined: str, a: tuple, b: tuple) -> None:
        if merged:
            put(prefix + joined + ".weight", np.concatenate([a[1], b[1]], axis=0))
        else:
            put(prefix + a[0] + ".weight", a[1])
            put(prefix + b[0] + ".weight", b[1])

    def stream_norm() -> np.ndarray:
        g = near_one(hc, n_embd)
        return g.reshape(-1) if dense else g

    w.add_name("frink-qwen4exp-fixture")
    w.add_block_count(n_all)
    if mtp:
        w.add_nextn_predict_layers(1)
    w.add_context_length(CTX)
    w.add_embedding_length(n_embd)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_KV)
    w.add_key_length(HEAD_DIM)
    w.add_value_length(HEAD_DIM)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_freq_base(VISION_FREQ_BASE if vision else 10000.0)
    w.add_rope_dimension_count(N_ROT)
    w.add_rope_dimension_sections(VISION_SECTIONS if vision else SECTIONS)
    w.add_ssm_conv_kernel(D_CONV)
    w.add_ssm_state_size(SSM_DIM)
    w.add_ssm_group_count(N_K_HEADS)
    w.add_ssm_time_step_rank(N_V_HEADS)
    w.add_ssm_inner_size(SSM_DIM * N_V_HEADS)
    if merged:
        w.add_full_attention_interval(4)
    else:
        w.add_recurrent_layers(recurrent + [False] * int(mtp))
    w.add_hyper_connection_count(hc)
    w.add_hyper_connection_low_rank(lr)
    w.add_indexer_head_count(IDX_HEADS)
    w.add_indexer_key_length(IDX_DIM)
    w.add_indexer_top_k(IDX_TOP_K)
    if not dense:
        w.add_attention_compress_ratios(ratios)
        w.add_expert_count(N_EXPERT)
        w.add_expert_used_count(N_EXPERT_USED)
        w.add_expert_feed_forward_length(N_FF_EXP)
        w.add_expert_shared_feed_forward_length(N_FF_SHEXP)
    if not dense and not alone:
        w.add_ple_layers([PLE_LAYER])
        w.add_ple_ngram_size(3)
        w.add_ple_heads_per_ngram(heads_per_ngram)
        w.add_ple_conv_kernel(PLE_KERNEL)
        w.add_ple_eos_token_id(PLE_EOS)
        if vision and not merged:
            w.add_ple_image_token_id(IMAGE_TOKEN)
        w.add_embedding_length_per_layer_input(ple_dim)
        w.add_ple_layer_multipliers(PLE_MULTIPLIERS)
        w.add_ple_head_offsets([sum(vocabs[:i]) for i in range(n_ple_heads)])
        w.add_ple_head_vocab_sizes(vocabs)
    w.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0 if q8 else gguf.LlamaFileType.ALL_F32)

    w.add_tokenizer_model("llama")
    special = ["<unk>", "<s>", "</s>"] + (VISION_TOKENS if vision else [])
    w.add_token_list(special + [f"tok{i}" for i in range(len(special), N_VOCAB)])
    w.add_token_scores([0.0] * N_VOCAB)
    w.add_token_types([
        int(gguf.TokenType.CONTROL if i < len(special) else gguf.TokenType.NORMAL) for i in range(N_VOCAB)
    ])
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)
    w.add_add_bos_token(False)
    w.add_add_eos_token(False)

    # numpy shapes are ggml's `ne` reversed.
    put("token_embd.weight", rnd(N_VOCAB, n_embd, s=1.0))
    if not merged:
        put("output.weight", rnd(N_VOCAB, n_embd, s=0.6))
    put("output_hc_norm.weight", stream_norm())
    put("output_hc_down.weight", rnd(lr, hc_dim, s=0.4))
    put("output_hc_up.weight", rnd(hc_dim, lr, s=1.5))
    if not dense:
        put("per_layer_token_embd.weight", rnd(sum(vocabs) + 5, ple_dim, s=0.5))
        if q8:
            w.add_tensor("per_layer_token_embd.scale", np.array([1.75], dtype=np.float32))

    for i in range(n_all):
        p = f"blk.{i}."
        for site in ("attn", "ffn"):
            put(p + f"hc_{site}_norm.weight", stream_norm())
            put(p + f"hc_{site}_up.weight", rnd(hc_dim, lr, s=1.5))
            put_pair(p, f"hc_{site}_down_inject",
                     (f"hc_{site}_down", rnd(lr, hc_dim, s=0.4)),
                     (f"hc_{site}_inject", rnd(hc, hc_dim, s=0.4)))
        if i < n_layer and recurrent[i]:
            key, value = SSM_DIM * N_K_HEADS, SSM_DIM * N_V_HEADS
            conv = 2 * key + value
            put_pair(p, "attn_qkv_gate",
                     ("attn_qkv", rnd(conv, n_embd, s=0.5)),
                     ("attn_gate", rnd(value, n_embd, s=0.5)))
            put(p + "ssm_conv1d.weight", rnd(conv, D_CONV, s=0.5))
            put(p + "ssm_dt.bias", rnd(N_V_HEADS, s=0.5))
            put(p + "ssm_a", (-(0.5 + 2.0 * rng.random(N_V_HEADS))).astype(np.float32))
            put_pair(p, "ssm_beta_alpha",
                     ("ssm_beta", rnd(N_V_HEADS, n_embd, s=0.5)),
                     ("ssm_alpha", rnd(N_V_HEADS, n_embd, s=0.5)))
            put(p + "ssm_norm.weight", near_one(SSM_DIM))
            put(p + "ssm_out.weight", rnd(n_embd, value))
        else:
            put(p + "attn_q.weight", rnd(2 * N_HEAD * HEAD_DIM, n_embd, s=0.5))
            put(p + "attn_k.weight", rnd(N_KV * HEAD_DIM, n_embd, s=0.5))
            put(p + "attn_v.weight", rnd(N_KV * HEAD_DIM, n_embd, s=0.3))
            put(p + "attn_output.weight", rnd(n_embd, N_HEAD * HEAD_DIM))
            put(p + "attn_q_norm.weight", near_one(HEAD_DIM))
            put(p + "attn_k_norm.weight", near_one(HEAD_DIM))
            put(p + "indexer.q_proj.weight", rnd(IDX_HEADS * IDX_DIM, n_embd))
            put(p + "indexer.k_proj.weight", rnd(IDX_DIM, n_embd))
            put(p + "indexer.q_norm.weight", near_one(IDX_DIM))
            put(p + "indexer.k_norm.weight", near_one(IDX_DIM))
        if i == PLE_LAYER and not dense:
            put(p + "ple_key.weight", rnd(hc_dim, n_embd, s=0.5))
            put(p + "ple_value.weight", rnd(n_embd, n_embd, s=0.5))
            for n in ("key", "query", "conv"):
                put(p + f"ple_norm_{n}.weight", near_one(hc, n_embd))
            put(p + "ple_conv1d.weight", rnd(hc_dim, PLE_KERNEL, s=0.6))
        if dense:
            put(p + "ffn_gate.weight", rnd(N_FF, n_embd, s=0.3))
            put(p + "ffn_up.weight", rnd(N_FF, n_embd, s=0.3))
            put(p + "ffn_down.weight", rnd(n_embd, N_FF, s=0.3))
        else:
            put(p + "ffn_gate_inp.weight", rnd(N_EXPERT, n_embd, s=0.8))
            put(p + "ffn_gate_exps.weight", rnd(N_EXPERT, N_FF_EXP, n_embd, s=0.4))
            put(p + "ffn_down_exps.weight", rnd(N_EXPERT, n_embd, N_FF_EXP, s=0.4))
            put(p + "ffn_up_exps.weight", rnd(N_EXPERT, N_FF_EXP, n_embd, s=0.4))
            put(p + "ffn_gate_inp_shexp.weight", rnd(n_embd, s=0.5))
            put(p + "ffn_gate_shexp.weight", rnd(N_FF_SHEXP, n_embd, s=0.3))
            put(p + "ffn_down_shexp.weight", rnd(n_embd, N_FF_SHEXP, s=0.3))
            put(p + "ffn_up_shexp.weight", rnd(N_FF_SHEXP, n_embd, s=0.3))
        if i >= n_layer:
            put(p + "nextn.eh_proj.weight", rnd(n_embd, 2 * n_embd))
            put(p + "nextn.enorm.weight", near_one(n_embd))
            put(p + "nextn.hnorm.weight", near_one(hc_dim))
            put(p + "nextn.hc_head_norm.weight", near_one(hc, n_embd))
            put(p + "nextn.hc_head_down.weight", rnd(lr, hc_dim))
            put(p + "nextn.hc_head_up.weight", rnd(hc_dim, lr))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    args = sys.argv[1:]
    flags = {a for a in args if a.startswith("--")}
    paths = [a for a in args if not a.startswith("--")]
    layouts, heads = {"--merged", "--dense", "--q8"}, {"--mtp", "--mtp-alone", "--vision"}
    if (
        len(paths) != 1
        or flags - layouts - heads
        or max(len(flags & layouts), len(flags & heads)) > 1
    ):
        sys.exit(__doc__)
    main(paths[0], flags)
