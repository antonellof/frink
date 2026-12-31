"""Generate the tiny synthetic `dots3note` (dots3-note) GGUFs behind its
libllama-golden tests (#1152).

Every key and tensor name is the converter's
(`conversion/dots3.py::Dots3NoteModel` on `deepseek.py::DeepseekV2Model`),
as `src/models/dots3note.cpp:9-167` reads them. The shapes are small and
chosen so that no two readings of the graph agree:

- layers 0 and 2 read a window of 5 positions, layers 1 and 3 the 4 that an
  indexer of 8 heads keeps;
- the two kinds differ in heads (2 and 4), latent (4 and 12), head width
  (20 and 16), value width (6 and 8) and rope base (500 and 10000);
- 8 rotated channels, so an indexer head paired in split halves is not one
  paired in neighbours;
- the index keys are small enough that the LayerNorm's epsilon of 1e-6
  moves the choice.

  (default)   the head is a tensor of its own.
  --mtp       the same with an MTP block past the trunk, which has the
              window's widths and an embedding of its own (dots3.py:37-40).
  --tied      no `output.weight` (dots3note.cpp:64-67).

Usage:
  PYTHONPATH=<llama.cpp>/gguf-py python3 scripts/make_dots3note_fixture.py \\
      crates/frink-models/tests/fixtures/dots3note_tiny.gguf
"""

import sys

import numpy as np

import gguf

N_LAYER = 4
SLIDES = [True, False, True, False]
WINDOW = 5
N_DENSE_LEAD = 1
N_EMBD = 32
Q_LORA = 16
N_ROT = 8
# heads, latent, channels of a head that are not rotated, value width. A row,
# the latent and N_ROT, is a multiple of 4: ggml's flash attention aborts on
# any other (ggml.c:5570).
FULL = (4, 12, 8, 8)
SWA = (2, 4, 12, 6)
INDEXER_N_HEAD = 8
INDEXER_HEAD_DIM = 64
INDEXER_TOP_K = 4
N_EXPERT = 6
N_EXPERT_USED = 2
N_FF = 40
N_FF_EXP = 16
N_VOCAB = 48


def main(out_path: str, mtp: bool, tied: bool) -> None:
    rng = np.random.default_rng(0xD0753)

    def rnd(*shape: int) -> np.ndarray:
        return (rng.standard_normal(shape) * 0.25).astype(np.float32)

    # dots3.py:69-73: the block past the trunk has the window's widths.
    slides = SLIDES + [True] * mtp
    kinds = [SWA if s else FULL for s in slides]

    w = gguf.GGUFWriter(out_path, "dots3note")
    w.add_name("frink-dots3note-fixture")
    w.add_block_count(len(slides))
    w.add_context_length(512)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(N_FF)
    w.add_head_count([k[0] for k in kinds])
    w.add_head_count_kv(1)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_rope_freq_base(10000.0)
    w.add_rope_freq_base_swa(500.0)
    w.add_expert_count(N_EXPERT)
    w.add_expert_used_count(N_EXPERT_USED)
    w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
    w.add_leading_dense_block_count(N_DENSE_LEAD)
    w.add_vocab_size(N_VOCAB)
    w.add_q_lora_rank(Q_LORA)
    w.add_kv_lora_rank(FULL[1])
    w.add_key_length(FULL[1] + N_ROT)
    w.add_value_length(FULL[1])
    w.add_key_length_mla(FULL[2] + N_ROT)
    w.add_value_length_mla(FULL[3])
    w.add_expert_feed_forward_length(N_FF_EXP)
    w.add_expert_shared_count(1)
    w.add_expert_weights_scale(2.5)
    w.add_expert_weights_norm(True)
    w.add_rope_dimension_count(N_ROT)
    w.add_sliding_window(WINDOW)
    w.add_sliding_window_pattern(SLIDES)
    w.add_kv_lora_rank_swa(SWA[1])
    w.add_key_length_swa(SWA[1] + N_ROT)
    w.add_value_length_swa(SWA[1])
    w.add_key_length_mla_swa(SWA[2] + N_ROT)
    w.add_value_length_mla_swa(SWA[3])
    if mtp:
        w.add_nextn_predict_layers(1)
    w.add_indexer_head_count(INDEXER_N_HEAD)
    w.add_indexer_key_length(INDEXER_HEAD_DIM)
    w.add_indexer_top_k(INDEXER_TOP_K)
    w.add_indexer_types([not s for s in SLIDES])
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
    head = rnd(N_VOCAB, N_EMBD)
    if not tied:
        w.add_tensor("output.weight", head)

    for il, (n_head, latent, nope, v_head) in enumerate(kinds):
        def add(name: str, data: np.ndarray) -> None:
            w.add_tensor(f"blk.{il}.{name}", data)

        add("attn_norm.weight", 1.0 + rnd(N_EMBD))
        add("attn_q_a.weight", rnd(Q_LORA, N_EMBD))
        add("attn_q_a_norm.weight", 1.0 + rnd(Q_LORA))
        add("attn_q_b.weight", rnd(n_head * (nope + N_ROT), Q_LORA))
        add("attn_kv_a_mqa.weight", rnd(latent + N_ROT, N_EMBD))
        add("attn_kv_a_norm.weight", 1.0 + rnd(latent))
        add("attn_k_norm.weight", 1.0 + rnd(N_ROT))
        # dots3.py:175-195.
        add("attn_k_b.weight", rnd(n_head, latent, nope))
        add("attn_v_b.weight", rnd(n_head, v_head, latent))
        add("attn_output.weight", rnd(N_EMBD, n_head * v_head))
        # Wide enough that a gate is not near a half everywhere.
        add("attn_gate.weight", rnd(n_head, N_EMBD) * np.float32(4.0))
        add("ffn_norm.weight", 1.0 + rnd(N_EMBD))

        if not slides[il]:
            add("indexer.k_norm.weight", 1.0 + rnd(INDEXER_HEAD_DIM))
            add("indexer.k_norm.bias", rnd(INDEXER_HEAD_DIM))
            add("indexer.proj.weight", rnd(INDEXER_N_HEAD, N_EMBD))
            add("indexer.attn_k.weight", rnd(INDEXER_HEAD_DIM, N_EMBD) * np.float32(1e-3))
            add("indexer.attn_q_b.weight", rnd(INDEXER_N_HEAD * INDEXER_HEAD_DIM, Q_LORA))

        if il < N_DENSE_LEAD or il >= N_LAYER:
            add("ffn_gate.weight", rnd(N_FF, N_EMBD))
            add("ffn_up.weight", rnd(N_FF, N_EMBD))
            add("ffn_down.weight", rnd(N_EMBD, N_FF))
        else:
            add("ffn_gate_inp.weight", rnd(N_EXPERT, N_EMBD))
            add("exp_probs_b.bias", rnd(N_EXPERT) * np.float32(2.4))
            add("ffn_gate_exps.weight", rnd(N_EXPERT, N_FF_EXP, N_EMBD))
            add("ffn_up_exps.weight", rnd(N_EXPERT, N_FF_EXP, N_EMBD))
            add("ffn_down_exps.weight", rnd(N_EXPERT, N_EMBD, N_FF_EXP))
            add("ffn_gate_shexp.weight", rnd(N_FF_EXP, N_EMBD))
            add("ffn_up_shexp.weight", rnd(N_FF_EXP, N_EMBD))
            add("ffn_down_shexp.weight", rnd(N_EMBD, N_FF_EXP))

        if il >= N_LAYER:
            add("nextn.embed_tokens.weight", rnd(N_VOCAB, N_EMBD))
            add("nextn.eh_proj.weight", rnd(N_EMBD, 2 * N_EMBD))
            for name in ("enorm", "hnorm", "shared_head_norm"):
                add(f"nextn.{name}.weight", 1.0 + rnd(N_EMBD))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0], mtp="--mtp" in args, tied="--tied" in args)
