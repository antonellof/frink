#!/usr/bin/env python3
"""Generate the small Q8_0 `glm4moe` and `qwen3` GGUFs with a bias and a norm
on Q and K that `crates/frink-models/tests/qk_bias_norm_metal.rs` holds to
libllama's Metal.

`create_tensor_qkv` at the pin reads `attn_{q,k,v}.bias` where the file has
them, and both graphs norm Q and K after it. GLM-4.5 has both; no published
`qwen3` is known to, and the file is here for a model of dense layers alone,
which Frink decodes on another path than one with experts. `glm4moe` has a
dense layer and a routed one with a shared expert.

The widths are those ggml-metal has its kernels for: a stream of 128 channels
and two heads of 64. The matrices are Q8_0; the norms, the biases and the router
are F32, as `llama-quantize` leaves them. A bias is about as large as what it is
added to, so that norming first gives another answer.

The weights are pseudo-random from a fixed seed, so the files are byte-stable.
libllama's Metal alone chooses seeds and prompts, before Frink reads a file: the
first seed from `FIRST` on for which `tools/oracle/first_prompt.py` finds a
prompt of 12 and of 40 tokens.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_qk_bias_norm_fixture.py OUT.gguf glm4moe|qwen3
"""

import sys

import numpy as np

import gguf

FIRST = {"glm4moe": 0xA300, "qwen3": 0xA400}

N_VOCAB, N_LAYER, N_HEAD, HEAD_DIM, N_FF = 48, 2, 2, 64, 256
N_EMBD = N_HEAD * HEAD_DIM
N_EXPERT, N_EXPERT_USED, N_FF_EXP = 6, 2, 64


def main(out_path: str, arch: str) -> None:
    rng = np.random.default_rng(FIRST[arch])
    routed = arch == "glm4moe"

    def rnd(*shape: int, scale: float) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def norm(width: int = N_EMBD) -> np.ndarray:
        return rnd(width, scale=0.25) + np.float32(1.0)

    w = gguf.GGUFWriter(out_path, arch)
    w.add_name(f"frink-{arch}-qk-bias-norm-fixture")
    w.add_block_count(N_LAYER)
    w.add_context_length(1024)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD)
    w.add_key_length(HEAD_DIM)
    w.add_value_length(HEAD_DIM)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_rope_freq_base(10000.0)
    if routed:
        w.add_rope_dimension_count(HEAD_DIM // 2)
        w.add_leading_dense_block_count(1)
        w.add_expert_count(N_EXPERT)
        w.add_expert_used_count(N_EXPERT_USED)
        w.add_expert_shared_count(1)
        w.add_expert_feed_forward_length(N_FF_EXP)
        w.add_expert_weights_scale(1.5)
        w.add_expert_weights_norm(True)
        w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
    w.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0)
    w.add_quantization_version(gguf.GGML_QUANT_VERSION)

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

    def matrix(name: str, *shape: int, scale: float) -> None:
        kind = gguf.GGMLQuantizationType.Q8_0
        w.add_tensor(name, gguf.quants.quantize(rnd(*shape, scale=scale), kind), raw_dtype=kind)

    matrix("token_embd.weight", N_VOCAB, N_EMBD, scale=1.0)
    w.add_tensor("output_norm.weight", norm())
    matrix("output.weight", N_VOCAB, N_EMBD, scale=0.6)
    for il in range(N_LAYER):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", norm())
        for name, scale in (("q", 0.2), ("k", 0.2), ("v", 0.5)):
            matrix(f"{p}attn_{name}.weight", N_EMBD, N_EMBD, scale=scale)
            w.add_tensor(f"{p}attn_{name}.bias", rnd(N_EMBD, scale=2.0))
        matrix(p + "attn_output.weight", N_EMBD, N_EMBD, scale=0.5)
        w.add_tensor(p + "attn_q_norm.weight", norm(HEAD_DIM))
        w.add_tensor(p + "attn_k_norm.weight", norm(HEAD_DIM))
        # glm4moe's name for the norm ahead of the FFN.
        w.add_tensor(p + ("post_attention_norm" if routed else "ffn_norm") + ".weight", norm())
        parts = [("", (), N_FF)]
        if routed and il > 0:
            w.add_tensor(p + "ffn_gate_inp.weight", rnd(N_EXPERT, N_EMBD, scale=0.5))
            w.add_tensor(p + "exp_probs_b.bias", rnd(N_EXPERT, scale=0.3))
            parts = [("_exps", (N_EXPERT,), N_FF_EXP), ("_shexp", (), N_FF_EXP)]
        for suffix, bank, width in parts:
            matrix(f"{p}ffn_gate{suffix}.weight", *bank, width, N_EMBD, scale=0.4)
            matrix(f"{p}ffn_up{suffix}.weight", *bank, width, N_EMBD, scale=0.4)
            matrix(f"{p}ffn_down{suffix}.weight", *bank, N_EMBD, width, scale=0.3)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[2] not in FIRST:
        raise SystemExit("usage: make_qk_bias_norm_fixture.py OUT.gguf glm4moe|qwen3")
    main(*sys.argv[1:])
