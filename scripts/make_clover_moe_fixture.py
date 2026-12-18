#!/usr/bin/env python3
"""Generate the tiny synthetic `clover_moe` GGUFs used by
`crates/frink-models/tests/clover_moe_graphs.rs`.

`src/models/clover-moe.cpp` (Clover-35B-A3B) is `qwen35moe.cpp`'s hybrid
line for line: a gated delta net on the recurrent layers and gated full
attention (the gate interleaved inside `attn_q`, per-head QK norm, NEOX
RoPE) elsewhere, the pre-FFN norm stored as `post_attention_norm`,
softmax routing with `norm_w = true` and a shared expert scaled by its
own sigmoid gate. What it adds, and what this fixture draws so each one
moves the logits:

  * a PER-LAYER expert width (`:9,70`): `expert_feed_forward_length` is
    an array whose entries differ, and each layer's expert tensors are
    created at its own entry;
  * the recurrent layers from `full_attention_interval` (REQUIRED when
    there is no `attention.recurrent_layers` array, `:22-31`), over
    every layer: no MTP block;
  * plain NEOX RoPE over a partial width, no M-RoPE sections;
  * the q / k l2 norm at a LITERAL 1e-6 (`:369-370`) where `qwen35moe`
    passes the RMS epsilon. This fixture's RMS epsilon is 1e-5, but the
    epsilon is a floor under each head's norm (`ggml_l2_norm`) and binds
    on no head here, so the logits cannot see it; the unit test in
    `frink_models::gdn_l2_eps` pins the rule instead.

Variants:

  --array        the layout from `attention.recurrent_layers` (a different
                 one: full attention on layers 1 and 3)
  --no-shared    `expert_shared_count` 0 and no shared tensors (`:106`)
  --no-interval  neither `full_attention_interval` nor the array: `:23`
                 reads the interval REQUIRED, so libllama refuses the file
                 (refusal evidence)
  --bad-width    layer 2's experts at a width that is not its array entry:
                 `create_tensor` refuses the shape (refusal evidence)

Weights are pseudo-random from a fixed seed so the files are byte-stable,
and the seed is one whose every greedy step over the 32-step decode leads
its runner-up by a clear margin.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_clover_moe_fixture.py OUT.gguf [variant]

The golden values that go with it are produced by llama.cpp itself
(see `scripts/gptoss_reference_logits.cpp`), not by this script.
"""

import sys

import numpy as np

import gguf

ARCH = "clover_moe"

N_EMBD = 32
N_HEAD = 4
N_KV = 2
HEAD_DIM = 8
ROPE_DIM = 4
N_VOCAB = 48
CTX = 64
ROPE_BASE = 10000.0
RMS_EPS = 1e-5

# Gated delta net.
D_CONV = 4
HEAD_KV = 8  # ssm.state_size
N_K_HEADS = 2  # ssm.group_count
N_V_HEADS = 4  # ssm.time_step_rank
KEY_DIM = HEAD_KV * N_K_HEADS
VALUE_DIM = HEAD_KV * N_V_HEADS
CONV_DIM = 2 * KEY_DIM + VALUE_DIM

N_LAYER = 4
INTERVAL = 4
ARRAY_RECURRENT = [True, False, True, False]

N_EXPERT = 4
N_EXPERT_USED = 2
N_FF_EXP = [16, 24, 8, 16]
N_FF_SHEXP = 12
SEED = 4


def main(out_path: str, variant: str) -> None:
    as_array = variant == "--array"
    shared = variant != "--no-shared"
    rng = np.random.default_rng(SEED)

    def rnd(*shape: int) -> np.ndarray:
        return (rng.standard_normal(shape) * 0.25).astype(np.float32)

    if as_array:
        recurrent = ARRAY_RECURRENT
    else:
        recurrent = [(il + 1) % INTERVAL != 0 for il in range(N_LAYER)]

    w = gguf.GGUFWriter(out_path, ARCH)
    w.add_name("frink-clover-moe-fixture")
    w.add_block_count(N_LAYER)
    w.add_context_length(CTX)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(N_FF_EXP[0])
    w.add_expert_count(N_EXPERT)
    w.add_expert_used_count(N_EXPERT_USED)
    w.add_array(f"{ARCH}.expert_feed_forward_length", N_FF_EXP)
    w.add_expert_shared_count(1 if shared else 0)
    if shared:
        w.add_expert_shared_feed_forward_length(N_FF_SHEXP)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_KV)
    w.add_key_length(HEAD_DIM)
    w.add_value_length(HEAD_DIM)
    w.add_layer_norm_rms_eps(RMS_EPS)
    w.add_rope_freq_base(ROPE_BASE)
    w.add_rope_dimension_count(ROPE_DIM)
    w.add_ssm_conv_kernel(D_CONV)
    w.add_ssm_state_size(HEAD_KV)
    w.add_ssm_group_count(N_K_HEADS)
    w.add_ssm_time_step_rank(N_V_HEADS)
    w.add_ssm_inner_size(VALUE_DIM)
    if as_array:
        w.add_array(f"{ARCH}.attention.recurrent_layers", ARRAY_RECURRENT)
    elif variant != "--no-interval":
        w.add_full_attention_interval(INTERVAL)
    w.add_file_type(gguf.LlamaFileType.ALL_F32)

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

    w.add_tensor("token_embd.weight", rnd(N_VOCAB, N_EMBD) * 2.0)

    for il in range(N_LAYER):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", (1.0 + rnd(N_EMBD)).astype(np.float32))
        w.add_tensor(p + "post_attention_norm.weight", (1.0 + rnd(N_EMBD)).astype(np.float32))
        if recurrent[il]:
            # clover-moe.cpp:91-99.
            w.add_tensor(p + "attn_qkv.weight", rnd(CONV_DIM, N_EMBD) * 2.0)
            w.add_tensor(p + "attn_gate.weight", rnd(VALUE_DIM, N_EMBD) * 2.0)
            w.add_tensor(p + "ssm_conv1d.weight", rnd(CONV_DIM, D_CONV) * 2.0)
            w.add_tensor(p + "ssm_dt.bias", rnd(N_V_HEADS) * 2.0)
            w.add_tensor(p + "ssm_a", (-(0.5 + 2.0 * rng.random(N_V_HEADS))).astype(np.float32))
            w.add_tensor(p + "ssm_beta.weight", rnd(N_V_HEADS, N_EMBD) * 2.0)
            w.add_tensor(p + "ssm_alpha.weight", rnd(N_V_HEADS, N_EMBD) * 2.0)
            w.add_tensor(p + "ssm_norm.weight", (1.0 + rnd(HEAD_KV)).astype(np.float32))
            w.add_tensor(p + "ssm_out.weight", rnd(N_EMBD, VALUE_DIM))
        else:
            # clover-moe.cpp:85-89: q and its gate interleaved per head.
            w.add_tensor(p + "attn_q.weight", rnd(2 * N_HEAD * HEAD_DIM, N_EMBD) * 2.0)
            w.add_tensor(p + "attn_k.weight", rnd(N_KV * HEAD_DIM, N_EMBD) * 2.0)
            w.add_tensor(p + "attn_v.weight", rnd(N_KV * HEAD_DIM, N_EMBD))
            w.add_tensor(p + "attn_output.weight", rnd(N_EMBD, N_HEAD * HEAD_DIM))
            w.add_tensor(p + "attn_q_norm.weight", (1.0 + rnd(HEAD_DIM)).astype(np.float32))
            w.add_tensor(p + "attn_k_norm.weight", (1.0 + rnd(HEAD_DIM)).astype(np.float32))
        # clover-moe.cpp:102-104: each layer's experts at its own width.
        ff = N_FF_EXP[il]
        if variant == "--bad-width" and il == 2:
            ff = N_FF_EXP[il] + 8
        w.add_tensor(p + "ffn_gate_inp.weight", rnd(N_EXPERT, N_EMBD) * 4.0)
        w.add_tensor(p + "ffn_gate_exps.weight", rnd(N_EXPERT, ff, N_EMBD))
        w.add_tensor(p + "ffn_up_exps.weight", rnd(N_EXPERT, ff, N_EMBD))
        w.add_tensor(p + "ffn_down_exps.weight", rnd(N_EXPERT, N_EMBD, ff))
        if shared:
            # :106-111.
            w.add_tensor(p + "ffn_gate_inp_shexp.weight", rnd(N_EMBD) * 2.0)
            w.add_tensor(p + "ffn_gate_shexp.weight", rnd(N_FF_SHEXP, N_EMBD))
            w.add_tensor(p + "ffn_up_shexp.weight", rnd(N_FF_SHEXP, N_EMBD))
            w.add_tensor(p + "ffn_down_shexp.weight", rnd(N_EMBD, N_FF_SHEXP))

    w.add_tensor("output_norm.weight", (1.0 + rnd(N_EMBD)).astype(np.float32))
    w.add_tensor("output.weight", rnd(N_VOCAB, N_EMBD))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path} ({ARCH} {variant or 'default'})")


if __name__ == "__main__":
    args = sys.argv[1:]
    out = args[0] if args else "clover_moe-fixture.gguf"
    variant = args[1] if len(args) > 1 else ""
    if variant not in ("", "--array", "--no-shared", "--no-interval", "--bad-width"):
        sys.exit(f"unknown variant {variant}")
    main(out, variant)
