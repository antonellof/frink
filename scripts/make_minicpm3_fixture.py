#!/usr/bin/env python3
"""Generate the tiny synthetic `minicpm3` GGUFs used by
`crates/frink-models/tests/minicpm3_graphs.rs`.

`src/models/minicpm3.cpp` (MiniCPM3) is DeepSeek-2's latent attention
under MiniCPM's multipliers, on a dense SwiGLU model. What the fixture is
drawn to tell apart:

  * Q is always low-rank through its own norm (`:35-37`), and
    `attention.q_lora_rank` is REQUIRED (`:5`);
  * the rope part of Q and the shared `k_pe` rotate in the NEOX layout
    (`llama-model.cpp`'s MINICPM3 row), 4 channels wide, where the two
    layouts pair different channels;
  * the multipliers are LITERALS with no key (`:65-67`): embeddings by
    12, each branch by 1.4 / sqrt(n_layer), the normed stream by
    256 / n_embd before the head. 3 layers and 32 channels make none of
    them 1;
  * `rope_factors_long` / `rope_factors_short` (`:54-55`) are different
    vectors, and the context picks one: `context_length` is 256, so a
    128 context (padded to 256) takes the short set and a 512 one the
    long set;
  * NO `attention.value_length` key, as the converter writes none
    (`conversion/minicpm.py:123-139`): the value width is
    `n_embd / n_head` = 8, while the nope part of a key is 6 wide.

Variants:

  --plain       no factor tensors and no `output.weight` (`:23-26`, the
                embedding stands in), `rope.freq_base` 5000
  --q8          every matrix whose rows are whole Q8_0 blocks as Q8_0,
                with ranks and an FFN width that make all of them so: the
                file whose products a GPU takes
  --no-q-rank   no `attention.q_lora_rank`: `:5` throws
  --no-q-norm   no `blk.1.attn_q_a_norm.weight` (`:35`, flag 0)
  --kv-heads    `attention.head_count_kv` 2 against 4 heads: the graph
                builds K and V for every head, the cache for two

Weights are pseudo-random from a fixed seed so the file is byte-stable.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_minicpm3_fixture.py OUT.gguf [variant]

The golden values that go with it are produced by llama.cpp itself
(see `scripts/gptoss_reference_logits.cpp`), not by this script.
"""

import sys

import numpy as np

import gguf

ARCH = "minicpm3"

N_LAYER = 3
N_EMBD = 32
N_HEAD = 4
QK_NOPE = 6
QK_ROPE = 4
V_HEAD = N_EMBD // N_HEAD
Q_LORA = 20
KV_LORA = 12
N_FF = 48
N_VOCAB = 48
CTX = 256
RMS_EPS = 1e-5

VARIANTS = ("", "--plain", "--q8", "--no-q-rank", "--no-q-norm", "--kv-heads")


def main(out_path: str, variant: str) -> None:
    plain = variant == "--plain"
    q8 = variant == "--q8"
    q_lora = 32 if q8 else Q_LORA
    kv_lora = 32 if q8 else KV_LORA
    n_ff = 64 if q8 else N_FF
    rng = np.random.default_rng(0x3C3)

    def rnd(*shape: int) -> np.ndarray:
        return (rng.standard_normal(shape) * 0.25).astype(np.float32)

    def away_from_one(*shape: int) -> np.ndarray:
        return (1.5 + rng.standard_normal(shape) * 0.5).astype(np.float32)

    qk_head = QK_NOPE + QK_ROPE

    w = gguf.GGUFWriter(out_path, ARCH)
    w.add_name("frink-minicpm3-fixture")
    # conversion/minicpm.py:123-139, key for key.
    w.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0 if q8 else gguf.LlamaFileType.ALL_F32)
    w.add_context_length(CTX)
    w.add_embedding_length(N_EMBD)
    w.add_block_count(N_LAYER)
    w.add_feed_forward_length(n_ff)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(2 if variant == "--kv-heads" else N_HEAD)
    w.add_layer_norm_rms_eps(RMS_EPS)
    w.add_vocab_size(N_VOCAB)
    if variant != "--no-q-rank":
        w.add_q_lora_rank(q_lora)
    w.add_kv_lora_rank(kv_lora)
    w.add_key_length(qk_head)
    w.add_rope_dimension_count(QK_ROPE)
    if plain:
        w.add_rope_freq_base(5000.0)

    def add(name: str, t: np.ndarray) -> None:
        if q8:
            kind = gguf.GGMLQuantizationType.Q8_0
            w.add_tensor(name, gguf.quantize(t, kind), raw_dtype=kind)
        else:
            w.add_tensor(name, t)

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

    add("token_embd.weight", rnd(N_VOCAB, N_EMBD) * 0.25)
    if not plain:
        # :54-55 {n_rot / 2}.
        w.add_tensor("rope_factors_long.weight", np.array([3.0, 7.0], dtype=np.float32))
        w.add_tensor("rope_factors_short.weight", np.array([1.25, 0.4], dtype=np.float32))

    for il in range(N_LAYER):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", away_from_one(N_EMBD))
        q_a_norm = away_from_one(q_lora)
        if not (variant == "--no-q-norm" and il == 1):
            w.add_tensor(p + "attn_q_a_norm.weight", q_a_norm)
        w.add_tensor(p + "attn_kv_a_norm.weight", away_from_one(kv_lora))
        add(p + "attn_q_a.weight", rnd(q_lora, N_EMBD))
        # Per head: nope, then rope.
        add(p + "attn_q_b.weight", rnd(N_HEAD * qk_head, q_lora))
        # The compressed KV, then the one shared k_pe.
        add(p + "attn_kv_a_mqa.weight", rnd(kv_lora + QK_ROPE, N_EMBD))
        # Per head: k_nope, then v.
        add(p + "attn_kv_b.weight", rnd(N_HEAD * (QK_NOPE + V_HEAD), kv_lora) * 2.0)
        add(p + "attn_output.weight", rnd(N_EMBD, N_HEAD * V_HEAD) * 2.0)
        w.add_tensor(p + "ffn_norm.weight", away_from_one(N_EMBD))
        add(p + "ffn_gate.weight", rnd(n_ff, N_EMBD))
        add(p + "ffn_up.weight", rnd(n_ff, N_EMBD))
        add(p + "ffn_down.weight", rnd(N_EMBD, n_ff) * 2.0)

    # Tied, the head is as large as the embedding: keep the logits small.
    w.add_tensor("output_norm.weight", away_from_one(N_EMBD) * (0.25 if plain else 1.0))
    if not plain:
        add("output.weight", rnd(N_VOCAB, N_EMBD) * 0.06)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    args = sys.argv[1:]
    out = args[0] if args else "minicpm3-fixture.gguf"
    variant = args[1] if len(args) > 1 else ""
    if variant not in VARIANTS:
        sys.exit(f"unknown variant {variant}")
    main(out, variant)
