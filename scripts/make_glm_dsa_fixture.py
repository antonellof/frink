#!/usr/bin/env python3
"""Generate the tiny synthetic `glm-dsa` (GLM-5.2) GGUFs behind the
GLM-5.2 engine's libllama-golden tests (#660), and the `deepseek32`
(DeepSeek-V3.2) ones (#1152), whose tensors have the same names.

Every metadata key and tensor name is what llama.cpp's own converter
writes for `GlmMoeDsaForCausalLM`: `conversion/glm.py::GlmMoeDsaModel`
(:362-379) on top of `conversion/deepseek.py::DeepseekV2Model.
set_gguf_parameters` (:319-386) and `conversion/base.py`'s common keys
(:1600-1712), read back by `src/models/glm-dsa.cpp:31-70`. In
particular:

  * there is no `qk_nope_head_dim` or `qk_rope_head_dim` key. The
    per-head widths are `attention.key_length_mla` (qk_nope + qk_rope)
    and `attention.value_length_mla` (v_head_dim), and the rope width is
    `rope.dimension_count`; `glm-dsa.cpp:87-88` derives qk_nope as
    `key_length_mla - rope.dimension_count`. `attention.key_length` /
    `value_length` are the COMPRESSED widths (deepseek.py:349-350).
  * the indexer keys are `attention.indexer.head_count`,
    `attention.indexer.key_length`, `attention.indexer.top_k` and
    `attention.indexer.types` (glm.py:373-378, llama-arch.cpp:309-314).
  * routing is `expert_weights_scale` / `expert_weights_norm`
    (deepseek.py:367-372) and `expert_gating_func` (base.py:1704-1710).

The indexer key width is 64 so libllama builds its 64-wide Hadamard
rotation for the indexer cache (llama-kv-cache.cpp:316-331); the
rotation is orthogonal and applied to both q and k, so it leaves the
scores unchanged up to rounding.

Variants:

  (default)        indexer.types = [full, shared, full], top_k 64: the
                   indexer keeps every position of the 38-token parity
                   run, so the selection never binds; layer 1 reuses
                   layer 0's top-k and carries no indexer tensors.
  --top-k K        the same file with `indexer.top_k = K`. At K = 4 the
                   selection binds from the fifth position on.
  --defaults       leaves out `expert_gating_func`, `expert_weights_scale`,
                   `expert_weights_norm` and `indexer.types`, which
                   llama.cpp reads optional (glm-dsa.cpp:37-38, 54-57,
                   66): sigmoid gating, no scale, no renormalisation and,
                   with `context_length` < 2^20, every layer full (so
                   every layer carries indexer tensors).
  --softmax        `expert_gating_func = 1` (softmax) on the default file.
  --hf-names       writes the HF `config.json` spellings frink's loader
                   used to require (`attention.qk_nope_head_dim`,
                   `attention.qk_rope_head_dim`) INSTEAD of the `_mla`
                   keys. llama.cpp throws "GLM_DSA architecture requires
                   MLA" (glm-dsa.cpp:89-91), and frink refuses it by name.

DeepSeek-V3.2 (`conversion/deepseek.py::DeepseekV32Model`), read back by
`src/models/deepseek32.cpp:6-38`:

  --deepseek32     every layer has an indexer that keeps 4 positions; 8
                   rotated channels, so an indexer head paired in split
                   halves is not one paired in neighbours; YaRN by 4 from
                   128 positions with `yarn_log_multiplier` 0.08, which is
                   `mscale_all_dim` 0.8, so its two magnitudes are both
                   other than 1; index keys small enough that the
                   LayerNorm's epsilon of 1e-6 moves the choice.
  --deepseek32 --plain
                   no YaRN, no `exp_probs_b`, and the head tied to the
                   embedding, which `deepseek32.cpp:75-79,115` allow.
  --deepseek32 --mtp
                   the first file with an MTP block past the trunk. The
                   trunk's tensors are the same.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_glm_dsa_fixture.py OUT.gguf [--top-k K] [--defaults] [--softmax] [--hf-names]
"""

import sys

import numpy as np

import gguf

ARCH = "glm-dsa"

N_LAYER = 3
N_DENSE_LEAD = 1
N_EMBD = 32
N_HEAD = 4
Q_LORA_RANK = 16
KV_LORA_RANK = 12
QK_NOPE_HEAD_DIM = 8
QK_ROPE_HEAD_DIM = 4
V_HEAD_DIM = 8
INDEXER_N_HEAD = 8
INDEXER_HEAD_DIM = 64
INDEXER_TOP_K = 64
INDEXER_TYPES = [True, False, True]
N_EXPERT = 6
N_EXPERT_USED = 2
N_EXPERT_SHARED = 1
N_FF = 40
N_FF_EXP = 16
N_VOCAB = 48
CTX = 64
ROPE_BASE = 10000.0
RMS_EPS = 1e-5
EXPERT_WEIGHTS_SCALE = 2.5


def main(
    out_path: str,
    top_k: int = INDEXER_TOP_K,
    defaults: bool = False,
    softmax: bool = False,
    hf_names: bool = False,
    v32: bool = False,
    plain: bool = False,
    mtp: bool = False,
) -> None:
    arch = "deepseek32" if v32 else ARCH
    n_rot = 8 if v32 else QK_ROPE_HEAD_DIM
    k_mla = QK_NOPE_HEAD_DIM + n_rot
    n_block = N_LAYER + mtp
    ctx = 512 if v32 else CTX
    rng = np.random.default_rng(0x61D5A)

    def rnd(*shape: int) -> np.ndarray:
        return (rng.standard_normal(shape) * 0.25).astype(np.float32)

    indexer_types = [True] * n_block if defaults or v32 else INDEXER_TYPES

    w = gguf.GGUFWriter(out_path, arch)
    w.add_name(f"frink-{arch}-fixture")
    w.add_block_count(n_block)
    w.add_context_length(ctx)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    # deepseek.py:325: every MLA export is MQA over one latent.
    w.add_head_count_kv(1)
    w.add_layer_norm_rms_eps(RMS_EPS)
    w.add_rope_freq_base(ROPE_BASE)
    w.add_expert_used_count(N_EXPERT_USED)
    w.add_expert_count(N_EXPERT)
    if not defaults:
        w.add_expert_gating_func(
            gguf.ExpertGatingFuncType.SOFTMAX if softmax else gguf.ExpertGatingFuncType.SIGMOID
        )
    w.add_leading_dense_block_count(N_DENSE_LEAD)
    w.add_vocab_size(N_VOCAB)
    w.add_q_lora_rank(Q_LORA_RANK)
    w.add_kv_lora_rank(KV_LORA_RANK)
    w.add_key_length(KV_LORA_RANK + n_rot)
    w.add_value_length(KV_LORA_RANK)
    if hf_names:
        w.add_uint32(f"{ARCH}.attention.qk_nope_head_dim", QK_NOPE_HEAD_DIM)
        w.add_uint32(f"{ARCH}.attention.qk_rope_head_dim", QK_ROPE_HEAD_DIM)
    else:
        w.add_key_length_mla(k_mla)
        w.add_value_length_mla(V_HEAD_DIM)
    w.add_expert_feed_forward_length(N_FF_EXP)
    w.add_expert_shared_count(N_EXPERT_SHARED)
    if not defaults:
        w.add_expert_weights_scale(EXPERT_WEIGHTS_SCALE)
        w.add_expert_weights_norm(True)
    # deepseek.py:374, then glm.py:366-368 again (partial_rotary_factor 1).
    w.add_rope_dimension_count(n_rot)
    if v32 and not plain:
        w.add_rope_scaling_type(gguf.RopeScalingType.YARN)
        w.add_rope_scaling_factor(4.0)
        w.add_rope_scaling_orig_ctx_len(128)
        # deepseek.py:376-380: 0.1 * mscale_all_dim.
        w.add_rope_scaling_yarn_log_mul(0.1 * 0.8)
    if mtp:
        w.add_nextn_predict_layers(1)
    w.add_indexer_head_count(INDEXER_N_HEAD)
    w.add_indexer_key_length(INDEXER_HEAD_DIM)
    w.add_indexer_top_k(top_k)
    if not defaults and not v32:
        w.add_indexer_types(indexer_types)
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

    w.add_tensor("token_embd.weight", rnd(N_VOCAB, N_EMBD))

    for il in range(n_block):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", 1.0 + rnd(N_EMBD))
        w.add_tensor(p + "attn_q_a.weight", rnd(Q_LORA_RANK, N_EMBD))
        w.add_tensor(p + "attn_q_a_norm.weight", 1.0 + rnd(Q_LORA_RANK))
        w.add_tensor(p + "attn_q_b.weight", rnd(N_HEAD * k_mla, Q_LORA_RANK))
        w.add_tensor(
            p + "attn_kv_a_mqa.weight",
            rnd(KV_LORA_RANK + n_rot, N_EMBD),
        )
        w.add_tensor(p + "attn_kv_a_norm.weight", 1.0 + rnd(KV_LORA_RANK))
        # deepseek.py:420-427: per head, k half transposed
        # (ne = [qk_nope, kv_lora, n_head]) and v half as is
        # (ne = [kv_lora, v_head, n_head]).
        kv_b = rnd(N_HEAD * (QK_NOPE_HEAD_DIM + V_HEAD_DIM), KV_LORA_RANK)
        per_head = kv_b.reshape(N_HEAD, QK_NOPE_HEAD_DIM + V_HEAD_DIM, KV_LORA_RANK)
        k_b = np.ascontiguousarray(per_head[:, :QK_NOPE_HEAD_DIM, :].transpose(0, 2, 1))
        v_b = np.ascontiguousarray(per_head[:, QK_NOPE_HEAD_DIM:, :])
        w.add_tensor(p + "attn_k_b.weight", k_b)
        w.add_tensor(p + "attn_v_b.weight", v_b)
        w.add_tensor(p + "attn_output.weight", rnd(N_EMBD, N_HEAD * V_HEAD_DIM))
        w.add_tensor(p + "ffn_norm.weight", 1.0 + rnd(N_EMBD))

        if indexer_types[il]:
            # glm-dsa.cpp:133-137. A shared layer's indexer tensors are
            # TENSOR_NOT_REQUIRED and absent from the HF checkpoint.
            w.add_tensor(p + "indexer.k_norm.weight", 1.0 + rnd(INDEXER_HEAD_DIM))
            w.add_tensor(p + "indexer.k_norm.bias", rnd(INDEXER_HEAD_DIM))
            w.add_tensor(p + "indexer.proj.weight", rnd(INDEXER_N_HEAD, N_EMBD))
            k = rnd(INDEXER_HEAD_DIM, N_EMBD)
            w.add_tensor(p + "indexer.attn_k.weight", k * np.float32(1e-3) if v32 else k)
            w.add_tensor(
                p + "indexer.attn_q_b.weight",
                rnd(INDEXER_N_HEAD * INDEXER_HEAD_DIM, Q_LORA_RANK),
            )

        if il < N_DENSE_LEAD:
            w.add_tensor(p + "ffn_gate.weight", rnd(N_FF, N_EMBD))
            w.add_tensor(p + "ffn_up.weight", rnd(N_FF, N_EMBD))
            w.add_tensor(p + "ffn_down.weight", rnd(N_EMBD, N_FF))
            continue

        w.add_tensor(p + "ffn_gate_inp.weight", rnd(N_EXPERT, N_EMBD))
        if not plain:
            w.add_tensor(
                p + "exp_probs_b.bias",
                (rng.standard_normal(N_EXPERT) * 0.6).astype(np.float32),
            )
        w.add_tensor(p + "ffn_gate_exps.weight", rnd(N_EXPERT, N_FF_EXP, N_EMBD))
        w.add_tensor(p + "ffn_up_exps.weight", rnd(N_EXPERT, N_FF_EXP, N_EMBD))
        w.add_tensor(p + "ffn_down_exps.weight", rnd(N_EXPERT, N_EMBD, N_FF_EXP))
        n_ff_sh = N_FF_EXP * N_EXPERT_SHARED
        w.add_tensor(p + "ffn_gate_shexp.weight", rnd(n_ff_sh, N_EMBD))
        w.add_tensor(p + "ffn_up_shexp.weight", rnd(n_ff_sh, N_EMBD))
        w.add_tensor(p + "ffn_down_shexp.weight", rnd(N_EMBD, n_ff_sh))

        if il >= N_LAYER:
            w.add_tensor(p + "nextn.eh_proj.weight", rnd(N_EMBD, 2 * N_EMBD))
            for name in ("enorm", "hnorm", "shared_head_norm"):
                w.add_tensor(p + f"nextn.{name}.weight", 1.0 + rnd(N_EMBD))

    # From a generator of their own: an MTP block leaves them as they are.
    rng = np.random.default_rng(0x32) if v32 else rng
    w.add_tensor("output_norm.weight", 1.0 + rnd(N_EMBD))
    if not plain:
        w.add_tensor("output.weight", rnd(N_VOCAB, N_EMBD))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    args = sys.argv[1:]
    k = 4 if "--deepseek32" in args else INDEXER_TOP_K
    if "--top-k" in args:
        k = int(args[args.index("--top-k") + 1])
    main(
        args[0] if args and not args[0].startswith("--") else "glm-dsa-fixture.gguf",
        top_k=k,
        defaults="--defaults" in args,
        softmax="--softmax" in args,
        hf_names="--hf-names" in args,
        v32="--deepseek32" in args,
        plain="--plain" in args,
        mtp="--mtp" in args,
    )
