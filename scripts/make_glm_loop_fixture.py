#!/usr/bin/env python3
"""Generate the tiny synthetic `glm-loop` (GLM-5.4) GGUFs behind the
loop's libllama-golden tests (#1152).

Keys and tensor names are the converter's: `conversion/glm.py::GlmLoopModel`
(:386-405) on `GlmMoeDsaModel` (:362-383) and `DeepseekV2Model`, read back by
`src/models/glm-dsa.cpp:32-101`.

Six layers, of which 2 and 3 run twice:

  layer      0     1     2       3     4       5
  indexer    own   own   shared  own   shared  own
  feed-fwd   dense MoE   MoE     MoE   MoE     MoE
  pass       1     1     1, 2    1, 2  1       1

so a second pass that read the choice in force and not the one its layer had
the first time parts at layer 2, and a layer after the loop that read the
second pass' would at layer 4. A token keeps 4 positions and the window is 5,
so both leave rows out and overlap. The gates are far from 0 and 1.

A row is 96 wide with a value of 64 and an index key 128, which ggml-metal has
kernels for: `-ngl 99` runs the attention and the indexer on the GPU.

  --tied    no `output.weight` and no `exp_probs_b`, which glm-dsa.cpp allows.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_glm_loop_fixture.py OUT.gguf [--tied]
"""

import sys

import numpy as np

import gguf

ARCH = "glm-loop"
OWN_INDEXER = [True, True, False, True, False, True]
N_LAYER = len(OWN_INDEXER)
LOOP = (2, 4)
WINDOW = 5
N_DENSE_LEAD = 1
N_EMBD = 32
N_HEAD = 4
Q_LORA = 16
KV_LORA = 64
N_ROT = 32
K_HEAD = 40
V_HEAD = 8
INDEXER_N_HEAD = 8
INDEXER_HEAD_DIM = 128
INDEXER_TOP_K = 4
N_EXPERT = 6
N_EXPERT_USED = 2
N_FF = 40
N_FF_EXP = 16
N_VOCAB = 48


def main(out_path: str, tied: bool) -> None:
    # A seed on which libllama picks the same tokens however the prompt is cut
    # and on its CPU as on its GPU (4.4e-3 apart, the GPU's half-precision
    # queries): with four positions kept, rounding alone chooses others on most.
    rng = np.random.default_rng(0x100ba)

    def rnd(*shape: int) -> np.ndarray:
        return (rng.standard_normal(shape) * 0.25).astype(np.float32)

    w = gguf.GGUFWriter(out_path, ARCH)
    w.add_name("frink-glm-loop-fixture")
    w.add_block_count(N_LAYER)
    w.add_context_length(512)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(1)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_rope_freq_base(10000.0)
    w.add_expert_count(N_EXPERT)
    w.add_expert_used_count(N_EXPERT_USED)
    w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
    w.add_leading_dense_block_count(N_DENSE_LEAD)
    w.add_vocab_size(N_VOCAB)
    w.add_q_lora_rank(Q_LORA)
    w.add_kv_lora_rank(KV_LORA)
    w.add_key_length(KV_LORA + N_ROT)
    w.add_value_length(KV_LORA)
    w.add_key_length_mla(K_HEAD)
    w.add_value_length_mla(V_HEAD)
    w.add_expert_feed_forward_length(N_FF_EXP)
    w.add_expert_shared_count(1)
    w.add_expert_weights_scale(2.5)
    w.add_expert_weights_norm(True)
    w.add_rope_dimension_count(N_ROT)
    w.add_indexer_head_count(INDEXER_N_HEAD)
    w.add_indexer_key_length(INDEXER_HEAD_DIM)
    w.add_indexer_top_k(INDEXER_TOP_K)
    w.add_indexer_types(OWN_INDEXER)
    # glm.py:402-405.
    w.add_loop_start(LOOP[0])
    w.add_loop_end(LOOP[1])
    w.add_loop_count(2)
    w.add_sliding_window(WINDOW)
    w.add_file_type(gguf.LlamaFileType.ALL_F32)

    w.add_tokenizer_model("llama")
    w.add_token_list(["<unk>", "<s>", "</s>"] + [f"tok{i}" for i in range(3, N_VOCAB)])
    w.add_token_scores([0.0] * N_VOCAB)
    types = [gguf.TokenType.CONTROL if i < 3 else gguf.TokenType.NORMAL for i in range(N_VOCAB)]
    w.add_token_types([int(t) for t in types])
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)
    w.add_add_bos_token(False)
    w.add_add_eos_token(False)

    w.add_tensor("token_embd.weight", rnd(N_VOCAB, N_EMBD))
    w.add_tensor("output_norm.weight", 1.0 + rnd(N_EMBD))
    if not tied:
        w.add_tensor("output.weight", rnd(N_VOCAB, N_EMBD))
    for i, bias in enumerate((0.4, -0.3)):
        w.add_tensor(f"loop_gate_{i}.weight", rnd(1, N_EMBD))
        w.add_tensor(f"loop_gate_{i}.bias", np.array([bias], dtype=np.float32))

    for il in range(N_LAYER):
        def add(name: str, data: np.ndarray) -> None:
            w.add_tensor(f"blk.{il}.{name}", data)

        add("attn_norm.weight", 1.0 + rnd(N_EMBD))
        add("attn_q_a.weight", rnd(Q_LORA, N_EMBD))
        add("attn_q_a_norm.weight", 1.0 + rnd(Q_LORA))
        # Small enough that no score drowns the others: rounding a query to
        # half, as flash attention does, then moves little.
        add("attn_q_b.weight", rnd(N_HEAD * K_HEAD, Q_LORA) * np.float32(0.3))
        add("attn_kv_a_mqa.weight", rnd(KV_LORA + N_ROT, N_EMBD))
        add("attn_kv_a_norm.weight", 1.0 + rnd(KV_LORA))
        add("attn_k_b.weight", rnd(N_HEAD, KV_LORA, K_HEAD - N_ROT))
        add("attn_v_b.weight", rnd(N_HEAD, V_HEAD, KV_LORA))
        add("attn_output.weight", rnd(N_EMBD, N_HEAD * V_HEAD) * np.float32(0.5))
        add("ffn_norm.weight", 1.0 + rnd(N_EMBD))

        if OWN_INDEXER[il]:
            add("indexer.k_norm.weight", 1.0 + rnd(INDEXER_HEAD_DIM))
            add("indexer.k_norm.bias", rnd(INDEXER_HEAD_DIM))
            add("indexer.proj.weight", rnd(INDEXER_N_HEAD, N_EMBD))
            add("indexer.attn_k.weight", rnd(INDEXER_HEAD_DIM, N_EMBD))
            add("indexer.attn_q_b.weight", rnd(INDEXER_N_HEAD * INDEXER_HEAD_DIM, Q_LORA))

        if il < N_DENSE_LEAD:
            add("ffn_gate.weight", rnd(N_FF, N_EMBD))
            add("ffn_up.weight", rnd(N_FF, N_EMBD))
            add("ffn_down.weight", rnd(N_EMBD, N_FF))
            continue
        add("ffn_gate_inp.weight", rnd(N_EXPERT, N_EMBD))
        if not tied:
            add("exp_probs_b.bias", rnd(N_EXPERT))
        add("ffn_gate_exps.weight", rnd(N_EXPERT, N_FF_EXP, N_EMBD))
        add("ffn_up_exps.weight", rnd(N_EXPERT, N_FF_EXP, N_EMBD))
        add("ffn_down_exps.weight", rnd(N_EXPERT, N_EMBD, N_FF_EXP))
        add("ffn_gate_shexp.weight", rnd(N_FF_EXP, N_EMBD))
        add("ffn_up_shexp.weight", rnd(N_FF_EXP, N_EMBD))
        add("ffn_down_shexp.weight", rnd(N_EMBD, N_FF_EXP))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0], "--tied" in sys.argv)
