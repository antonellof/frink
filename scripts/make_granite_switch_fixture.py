#!/usr/bin/env python3
"""Generate the tiny synthetic `graniteswitch` GGUF for tests/granite_switch_graphs.rs.

`src/models/granite-switch.cpp` (llama.cpp ee467158) is Granite's dense
body (the four scalar multipliers, `rope.scaling.finetuned` as the RoPE
switch, a fused `attn_qkv`, the tied head) with a per-token LoRA adapter
selection: activation tokens embedded as their substitutes (:151-180,
250), a router attention layer past the last block that picks each
token's adapter slot (:56-71,262-286), and `B[slot] (A[slot] x)` on all
seven projections (:113-130,194-220,355-357,378,401-405). The fixture is
drawn the way conversion/granite.py (`GraniteSwitchModel`) writes a file:
slot 0 of every stacked LoRA tensor is the zero adapter, no
`output.weight` (`lm_head` is tied), `expert_used_count` 0, the shared
FFN width written as `expert_shared_feed_forward_length`.

The graph tests' prompt is `3 7 11 19 23 5`. Adapters 1, 2 and 3 are
activated by tokens 7, 41 and 19, so at the default router gain (15) the
router answers slot 0, then 1, 1, then the rounded mean of slots 1 and 3,
which is 2 (an adapter no prompt token activated), for the last three
tokens: three slots across six tokens, each with its own nonzero LoRA
pairs.

`--soft` writes `adapters.router_gain` 0.5, where the softmax no longer
lets one activation token dominate (slot 1 for every token after the
first), and `rope.scaling.finetuned` false, which turns RoPE off
(:12-15). `--short-ids` writes one substitute id fewer than the adapter
count (:42-46) and `--no-down-b` drops `blk.1.ffn_down.lora_b` (:130,
flag 0); libllama refuses both files, and so does frink.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_granite_switch_fixture.py OUT.gguf \\
        [--soft | --short-ids | --no-down-b]
"""

import sys

import numpy as np

import gguf

ARCH = "graniteswitch"

N_EMBD = 32
N_HEAD = 4
N_HEAD_KV = 2
HEAD_DIM = N_EMBD // N_HEAD
N_VOCAB = 48
CTX = 64
ROPE_BASE = 100.0
RMS_EPS = 1e-5
N_LAYER = 2
N_FF = 16
N_ADAPTERS = 3
RANK = 4

# Adapter i (slot i + 1) is activated by ACTIVATE[i] and embedded as SUBSTITUTE[i].
ACTIVATE = [7, 41, 19]
SUBSTITUTE = [44, 45, 46]


def main(out_path: str, soft: bool, short_ids: bool, no_down_b: bool) -> None:
    rng = np.random.default_rng(0x6A87)

    def rnd(*shape: int, scale: float = 0.25) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def stacked(n_out: int, n_in: int, scale: float) -> np.ndarray:
        # `{n_in, n_out, n_slots}` in ggml order, slot 0 the zero adapter
        # (`_lora_a` / `_lora_b` cat a zero slice in front).
        a = rnd(N_ADAPTERS, n_out, n_in, scale=scale)
        return np.concatenate([np.zeros((1, n_out, n_in), np.float32), a], axis=0)

    w = gguf.GGUFWriter(out_path, ARCH)
    w.add_name("frink-graniteswitch-fixture")
    w.add_block_count(N_LAYER)
    w.add_context_length(CTX)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    w.add_layer_norm_rms_eps(RMS_EPS)
    w.add_rope_freq_base(ROPE_BASE)
    w.add_vocab_size(N_VOCAB)
    w.add_rope_dimension_count(HEAD_DIM)
    # GraniteModel's four multipliers.
    w.add_attention_scale(0.2)
    w.add_embedding_scale(1.5)
    w.add_residual_scale(0.5)
    w.add_logit_scale(2.0)
    # GraniteMoeModel / GraniteSwitchModel on a dense checkpoint.
    w.add_expert_shared_feed_forward_length(N_FF)
    w.add_expert_used_count(0)
    w.add_adapter_count(N_ADAPTERS)
    w.add_adapter_lora_rank(RANK)
    w.add_adapter_token_ids_activate(ACTIVATE)
    w.add_adapter_token_ids_substitute(SUBSTITUTE[:-1] if short_ids else SUBSTITUTE)
    w.add_adapter_router_gain(0.5 if soft else 15.0)
    if soft:
        w.add_rope_scaling_finetuned(False)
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

    w.add_tensor("token_embd.weight", rnd(N_VOCAB, N_EMBD, scale=1.0))

    n_embd_q = N_HEAD * HEAD_DIM
    n_embd_kv = N_HEAD_KV * HEAD_DIM
    for il in range(N_LAYER):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", rnd(N_EMBD) + 1.0)
        w.add_tensor(p + "attn_qkv.weight", rnd(n_embd_q + 2 * n_embd_kv, N_EMBD))
        w.add_tensor(p + "attn_output.weight", rnd(N_EMBD, n_embd_q))
        w.add_tensor(p + "ffn_norm.weight", rnd(N_EMBD) + 1.0)
        w.add_tensor(p + "ffn_gate.weight", rnd(N_FF, N_EMBD))
        w.add_tensor(p + "ffn_up.weight", rnd(N_FF, N_EMBD))
        w.add_tensor(p + "ffn_down.weight", rnd(N_EMBD, N_FF))
        for base, n_in, n_out in [
            ("attn_q", N_EMBD, n_embd_q),
            ("attn_k", N_EMBD, n_embd_kv),
            ("attn_v", N_EMBD, n_embd_kv),
            ("attn_output", n_embd_q, N_EMBD),
            ("ffn_gate", N_EMBD, N_FF),
            ("ffn_up", N_EMBD, N_FF),
            ("ffn_down", N_FF, N_EMBD),
        ]:
            w.add_tensor(p + base + ".lora_a", stacked(RANK, n_in, 0.4))
            if not (no_down_b and il == 1 and base == "ffn_down"):
                w.add_tensor(p + base + ".lora_b", stacked(n_out, RANK, 0.4))

    w.add_tensor("output_norm.weight", rnd(N_EMBD) + 1.0)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    flags = sys.argv[2:]
    main(
        sys.argv[1] if len(sys.argv) > 1 else "graniteswitch-fixture.gguf",
        "--soft" in flags,
        "--short-ids" in flags,
        "--no-down-b" in flags,
    )
