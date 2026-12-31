"""Generate the tiny synthetic `mistral-large4` (Mistral Large 4) GGUFs behind
its libllama-golden tests (#1152).

Every key and tensor name is the converter's
(`conversion/mistral4.py::MistralLarge4Model`), as
`src/models/mistral-large4.cpp:6-141` reads them. The shapes are small and
chosen so that no two readings of the graph agree:

- layers 0 to 5; 2 and 4 rotate nothing (`rope_pattern`), so their whole head
  goes through `attn_k_b`;
- layers 0, 2 and 3 have an indexer of 8 heads that keeps 4 positions, and
  layers 1, 4 and 5 read the choice of the one before them, across a layer
  that rotates and one that does not;
- layer 3 reads the rows of layer 1 and layer 4 those of layer 2
  (`kv_source_map`): never the layer just before, and one with an indexer of
  its own beside another layer's rows;
- 8 rotated channels with learned divisors from 0.5 to 2.5, and YaRN by 4 over
  a context of 128;
- a gain a head whose scale and bias both have a size and a sign;
- the index keys are small enough that the LayerNorm's epsilon of 1e-3 moves
  the choice;
- the logits are capped at 1.5, which their spread reaches.

  (default)   all of it.
  --plain     three layers and what the keys leave out: every layer rotates and has an indexer
              and rows of its own, no YaRN and no cap.

Usage:
  PYTHONPATH=<llama.cpp>/gguf-py python3 scripts/make_mistral_large4_fixture.py \\
      crates/frink-models/tests/fixtures/mistral_large4_tiny.gguf
"""

import sys

import numpy as np

import gguf

N_LAYER = 6
TURNS = [True, True, False, True, False, True]
OWN_INDEXER = [True, False, True, True, False, False]
ROWS_FROM = [0, 1, 2, 1, 2, 5]
N_DENSE_LEAD = 1
N_EMBD = 32
N_HEAD = 4
KV_LORA = 12
K_HEAD = 20
V_HEAD = 6
N_ROT = 8
INDEXER_N_HEAD = 8
INDEXER_HEAD_DIM = 64
INDEXER_TOP_K = 4
N_EXPERT = 6
N_EXPERT_USED = 2
N_FF = 40
N_FF_EXP = 16
N_VOCAB = 48


def main(out_path: str, plain: bool) -> None:
    # A seed on which the choice of positions is clear-cut: with four kept and
    # f16 rows, most others let rounding alone choose another one, and
    # libllama then parts from itself when only the prompt's cut changes. On
    # this one its cuts and its Metal build stay within 1.2e-4 of each other
    # (which runs the attention of rows this narrow on the CPU).
    rng = np.random.default_rng(0x314ce)

    def rnd(*shape: int) -> np.ndarray:
        return (rng.standard_normal(shape) * 0.25).astype(np.float32)

    n_layer = 3 if plain else N_LAYER
    turns = [True] * n_layer if plain else TURNS
    own_indexer = [True] * n_layer if plain else OWN_INDEXER
    rows_from = list(range(n_layer)) if plain else ROWS_FROM

    w = gguf.GGUFWriter(out_path, "mistral-large4")
    w.add_name("frink-mistral-large4-fixture")
    w.add_block_count(n_layer)
    w.add_context_length(512)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(1)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_layer_norm_eps(1e-3)
    w.add_rope_freq_base(10000.0)
    w.add_expert_count(N_EXPERT)
    w.add_expert_used_count(N_EXPERT_USED)
    w.add_expert_gating_func(gguf.ExpertGatingFuncType.SOFTMAX)
    w.add_leading_dense_block_count(N_DENSE_LEAD)
    w.add_vocab_size(N_VOCAB)
    w.add_kv_lora_rank(KV_LORA)
    w.add_key_length(KV_LORA + N_ROT)
    w.add_value_length(KV_LORA)
    w.add_key_length_mla(K_HEAD)
    w.add_value_length_mla(V_HEAD)
    w.add_expert_feed_forward_length(N_FF_EXP)
    w.add_expert_shared_count(1)
    w.add_expert_weights_scale(1.5)
    w.add_expert_weights_norm(True)
    w.add_rope_dimension_count(N_ROT)
    w.add_indexer_head_count(INDEXER_N_HEAD)
    w.add_indexer_key_length(INDEXER_HEAD_DIM)
    w.add_indexer_top_k(INDEXER_TOP_K)
    if not plain:
        # mistral.py:99-108, without `apply_scale`.
        w.add_rope_scaling_type(gguf.RopeScalingType.YARN)
        w.add_rope_scaling_factor(4.0)
        w.add_rope_scaling_yarn_beta_fast(32.0)
        w.add_rope_scaling_yarn_beta_slow(1.0)
        w.add_rope_scaling_yarn_log_mul(1.0)
        w.add_rope_scaling_orig_ctx_len(128)
        w.add_indexer_types(own_indexer)
        w.add_rope_pattern(turns)
        w.add_kv_source_map(rows_from)
        w.add_final_logit_softcapping(1.5)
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
    w.add_tensor("output.weight", rnd(N_VOCAB, N_EMBD))
    # mistral4.py:92-95.
    w.add_tensor("rope_freqs.weight", np.array([2.5, 0.5, 1.75, 0.8], dtype=np.float32))

    def gain(heads: int) -> tuple[np.ndarray, np.ndarray]:
        return (0.3 + rnd(heads), 0.8 + rnd(heads))

    for il in range(n_layer):
        def add(name: str, data: np.ndarray) -> None:
            w.add_tensor(f"blk.{il}.{name}", data)

        n_rot = N_ROT if turns[il] else 0
        add("attn_norm.weight", 1.0 + rnd(N_EMBD))
        add("attn_q.weight", rnd(N_HEAD * K_HEAD, N_EMBD))
        if rows_from[il] == il:
            add("attn_kv_a_mqa.weight", rnd(KV_LORA + n_rot, N_EMBD))
            add("attn_kv_a_norm.weight", 1.0 + rnd(KV_LORA))
        # mistral4.py:111-127.
        add("attn_k_b.weight", rnd(N_HEAD, KV_LORA, K_HEAD - n_rot))
        add("attn_v_b.weight", rnd(N_HEAD, V_HEAD, KV_LORA))
        add("attn_output.weight", rnd(N_EMBD, N_HEAD * V_HEAD))
        s, b = gain(N_HEAD)
        add("attn_ssmax.weight", s)
        add("attn_ssmax.bias", b)
        add("ffn_norm.weight", 1.0 + rnd(N_EMBD))

        if own_indexer[il]:
            add("indexer.q_norm.weight", 1.0 + rnd(N_EMBD))
            add("indexer.q_norm.bias", rnd(N_EMBD))
            add("indexer.k_norm.weight", 1.0 + rnd(INDEXER_HEAD_DIM))
            add("indexer.k_norm.bias", rnd(INDEXER_HEAD_DIM))
            add("indexer.proj.weight", rnd(INDEXER_N_HEAD, N_EMBD))
            add("indexer.attn_k.weight", rnd(INDEXER_HEAD_DIM, N_EMBD) * np.float32(0.03))
            add("indexer.attn_q_b.weight", rnd(INDEXER_N_HEAD * INDEXER_HEAD_DIM, N_EMBD))
            s, b = gain(INDEXER_N_HEAD)
            add("indexer.ssmax.weight", s)
            add("indexer.ssmax.bias", b)

        if il < N_DENSE_LEAD:
            add("ffn_gate.weight", rnd(N_FF, N_EMBD))
            add("ffn_up.weight", rnd(N_FF, N_EMBD))
            add("ffn_down.weight", rnd(N_EMBD, N_FF))
            continue
        # Wide enough that a softmax is not near uniform.
        add("ffn_gate_inp.weight", rnd(N_EXPERT, N_EMBD) * np.float32(3.0))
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
    main(args[0], "--plain" in sys.argv)
