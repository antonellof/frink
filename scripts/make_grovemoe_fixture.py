#!/usr/bin/env python3
"""Generate the tiny synthetic `grovemoe` GGUFs used by
`crates/frink-models/tests/grovemoe_graphs.rs` and `grovemoe_metal.rs`.

`src/models/grovemoe.cpp` (GroveMoE) is pre-norm GQA with REQUIRED
per-head Q and K norms before NEOX RoPE (`:43-44,102-110`), and two banks
of experts behind one router (`:133-170`): the second has one chunk expert
for every `experts_per_group` ordinary ones. What the fixture is drawn to
tell apart:

  * 3 experts are chosen of 9 in groups of 3, so chosen experts often
    share a chunk, which then counts once for each of their weights;
  * the chunk experts are 12 wide, against 16 for the experts and 8 for a
    head, which is the width without the key (`:52`);
  * `expert_group_scale` 0.7 (the converter writes 0.05, whose share of
    the logits would be small).

Variants:

  --plain       no `expert_chunk_feed_forward_length` (a head's width), no
                `output.weight` (`:23-27`), and the keys nothing upstream
                reads: a SIGMOID `expert_gating_func`, an
                `expert_weights_scale`, `expert_weights_norm` false, a
                shared count of 1 and a dense lead of 1
  --rounding    82 experts in groups of 41, one layer. The graph divides by
                multiplying with 1.0f/41 and cutting (`llama-graph.cpp:
                2645-2649`), so expert 41 lands on chunk 0, not 1; its
                router row is large, with the sign that chooses it for the last
                prompt token
  --q8          every matrix but the router in Q8_0, 64 and 32 wide, for
                Metal
  --bad-group   groups of 4 for 9 experts: `:31-33` throw
  --no-scale    no `expert_group_scale` (`:6`, required)
  --no-q-norm   no `blk.1.attn_q_norm.weight` (`:44`, required)

Weights are pseudo-random from a fixed seed so the file is byte-stable.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_grovemoe_fixture.py OUT.gguf [variant]

The golden values that go with it are produced by llama.cpp itself
(see `scripts/gptoss_reference_logits.cpp`), not by this script.
"""

import sys

import numpy as np

import gguf

ARCH = "grovemoe"

N_EMBD = 32
N_HEAD = 4
N_HEAD_KV = 2
HEAD_DIM = 8
N_VOCAB = 48
CTX = 64
ROPE_BASE = 10000.0
RMS_EPS = 1e-5
EXPERT_GROUP_SCALE = 0.7

VARIANTS = (
    "",
    "--plain",
    "--rounding",
    "--q8",
    "--bad-group",
    "--no-scale",
    "--no-q-norm",
)


def main(out_path: str, variant: str) -> None:
    plain = variant == "--plain"
    rounding = variant == "--rounding"
    q8 = variant == "--q8"
    n_layer = 1 if rounding else 3
    n_expert, group = (82, 41) if rounding else (9, 3)
    n_ff_exp = 64 if q8 else 8 if rounding else 16
    n_ff_chexp = 32 if q8 else HEAD_DIM if plain else 12
    head_dim = 16 if q8 else HEAD_DIM
    n_chunk = n_expert // group
    rng = np.random.default_rng(0x6707)

    def rnd(*shape: int) -> np.ndarray:
        return (rng.standard_normal(shape) * 0.25).astype(np.float32)

    w = gguf.GGUFWriter(out_path, ARCH)
    w.add_name("frink-grovemoe-fixture")
    w.add_block_count(n_layer)
    w.add_context_length(CTX)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(48)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    w.add_key_length(head_dim)
    w.add_value_length(head_dim)
    w.add_layer_norm_rms_eps(RMS_EPS)
    w.add_rope_freq_base(ROPE_BASE)
    w.add_expert_count(n_expert)
    w.add_expert_used_count(3)
    w.add_expert_feed_forward_length(n_ff_exp)
    if plain:
        w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
        w.add_expert_weights_scale(2.5)
        w.add_expert_weights_norm(False)
        w.add_expert_shared_count(1)
        w.add_leading_dense_block_count(1)
    else:
        w.add_expert_chunk_feed_forward_length(n_ff_chexp)
    if variant != "--no-scale":
        w.add_expert_group_scale(EXPERT_GROUP_SCALE)
    w.add_experts_per_group(4 if variant == "--bad-group" else group)
    ftype = gguf.LlamaFileType.MOSTLY_Q8_0 if q8 else gguf.LlamaFileType.ALL_F32
    w.add_file_type(ftype)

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

    def matrix(name: str, data: np.ndarray) -> None:
        if q8:
            kind = gguf.GGMLQuantizationType.Q8_0
            w.add_tensor(name, gguf.quants.quantize(data, kind), raw_dtype=kind)
        else:
            w.add_tensor(name, data)

    matrix("token_embd.weight", rnd(N_VOCAB, N_EMBD) * 4.0)

    n_embd_q = N_HEAD * head_dim
    n_embd_kv = N_HEAD_KV * head_dim
    for il in range(n_layer):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", rnd(N_EMBD) + 1.0)
        matrix(p + "attn_q.weight", rnd(n_embd_q, N_EMBD))
        matrix(p + "attn_k.weight", rnd(n_embd_kv, N_EMBD))
        matrix(p + "attn_v.weight", rnd(n_embd_kv, N_EMBD))
        matrix(p + "attn_output.weight", rnd(N_EMBD, n_embd_q))
        q_norm = rnd(head_dim) + 1.0
        if not (variant == "--no-q-norm" and il == 1):
            w.add_tensor(p + "attn_q_norm.weight", q_norm)
        w.add_tensor(p + "attn_k_norm.weight", rnd(head_dim) + 1.0)
        w.add_tensor(p + "ffn_norm.weight", rnd(N_EMBD) + 1.0)

        router = rnd(n_expert, N_EMBD) * 2.0
        if rounding:
            # The sign that gives it a large logit at the last prompt token.
            router[group] *= -6.0
        w.add_tensor(p + "ffn_gate_inp.weight", router)
        for bank, n, width in (("exps", n_expert, n_ff_exp), ("chexps", n_chunk, n_ff_chexp)):
            matrix(p + f"ffn_gate_{bank}.weight", rnd(n, width, N_EMBD))
            matrix(p + f"ffn_up_{bank}.weight", rnd(n, width, N_EMBD))
            matrix(p + f"ffn_down_{bank}.weight", rnd(n, N_EMBD, width))

    w.add_tensor("output_norm.weight", rnd(N_EMBD) + 1.0)
    output = rnd(N_VOCAB, N_EMBD)
    if not plain:
        matrix("output.weight", output)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    args = sys.argv[1:]
    out = args[0] if args else "grovemoe-fixture.gguf"
    variant = args[1] if len(args) > 1 else ""
    if variant not in VARIANTS:
        sys.exit(f"unknown variant {variant}")
    main(out, variant)
