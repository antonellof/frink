#!/usr/bin/env python3
"""Generate the tiny synthetic ZAYA1 GGUFs used by frink's `zaya1` coverage
(`crates/frink-models/tests/zaya1_graphs.rs`, `zaya1_int_dot.rs`,
`zaya1_metal.rs`).

The keys and the tensors are those `conversion/zaya1.py` writes at the pin,
read back by `src/models/zaya1.cpp`. Each form the graph can take is made
visible, so a wrong form moves the logits:

  * both convolutions have taps of the same size, so a token sees two before
    it, and the second value head reads the token before: a state that starts
    over, or is one token late, shows at once;
  * the key temperatures of the two K/V heads are 0.6 and 1.7;
  * half of each head rotates;
  * the router's state goes from layer to layer with weights around 0.8, and
    its two hidden layers see values of order 1, where the two GELUs differ;
  * the selection bias is of the size of the gaps between probabilities and
    lifts the skip class, so some tokens skip their expert and some take one
    that is not the most probable: an expert's weight is its probability
    without the bias, over all classes, the skip class among them;
  * every residual scale and bias has its own values.

`--wide` has 6 heads, so that the keys' residual is a mean over three, turns
the whole head, has the fused `attn_qkv`, a head of its own and the router
weight of layer 0 that the graph never reads. `--q8` is a file of two layers as
`llama-quantize` writes it for Q8_0: the convolutions, the router and every
vector stay F32.

`--three-taps` declares a convolution of three taps and `--two-experts` two
experts a token; libllama refuses both, and so does frink.

The weights are pseudo-random from a fixed seed, so the files are byte-stable.
libllama alone chooses the seeds, in the order 0x7100, 0x7101, ... for the
first file, from 0x7200 for `--wide` and 0x7300 for `--q8`, before frink reads
one. Each file has the first seed from which 64 copies, every F32 tensor moved
by one last bit, do not part: the same 32 tokens, KL at most 1e-5. The
conditions are GRAPH_PROMPT and @APERIODIC (230 tokens) over an F32 cache
without flash attention and over an F16 cache with it, and @APERIODIC over the
F16 cache in batches of 100, 1, 40 and 89. `--q8` is asked with GRAPH_PROMPT
over the F16 cache, which is what its golden records. Asked @APERIODIC too, none
of 60 seeds passed: a last bit sometimes turns one rounding of a Q8_0
activation, the answer then jumps at that token (KL 1e-5 to 1e-2) and is the
same to the bit elsewhere, and 230 tokens have seven times the roundings.
Those are 0x7100, 0x7200 and 0x7302, the first two at once.

`--gpu` and `--gpu-q8` are for Metal: 3 layers at widths ggml-metal has its
kernels for, a stream of 128 channels, 4 heads of 64 of which half rotates, 4
experts of 128 and a router of 64, its weights halved so that its softmax stays
soft. The matrices are F16 in the one and Q8_0 in
the other; what the converter and `llama-quantize` leave in F32 (both
convolutions, the router, every vector) is F32 in both.

libllama's Metal alone chooses their seeds, in the order 0x7500, 0x7501, ...
for each file, and for each seed a prompt (`aperiodic_prompt`, seeds 1 to 4),
before frink reads one: the first pair where

  * no 64 copies, every F32 tensor moved by one last bit, move it to another
    token or by a KL above 1e-4, with tensor units and without, for the first
    12 (also in batches of 5), 20, 40 (also in two batches of 20) and 600
    tokens, 32 greedy steps each, and the batches write the tokens that one
    writes;
  * `choice_margin.py` passes its choices, of an expert and of whether to skip
    it, for 12, 20 and 40 tokens, and with `--answers` for 600;
  * over the 40 tokens and their steps a token skips its expert, and at least
    three experts run.

The cache is F16 and flash attention is on auto.
Those are 0x7502 and, for Q8_0, 0x7503, each with prompt 1.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_zaya1_fixture.py OUT.gguf \\
        [--wide|--q8|--gpu|--gpu-q8|--three-taps|--two-experts]
"""

import sys

import numpy as np

import gguf

ARCH = "zaya1"
SEED = {
    "": 0x7100,
    "--wide": 0x7200,
    "--q8": 0x7302,
    "--gpu": 0x7502,
    "--gpu-q8": 0x7503,
}

N_VOCAB = 48
N_KV = 2
RMS_EPS = 1e-5


def main(out_path: str, flag: str) -> None:
    rng = np.random.default_rng(SEED.get(flag, SEED[""]))
    n_layer, n_embd, n_ff, n_head, head_dim, n_expert, n_router = 4, 32, 24, 4, 8, 6, 16
    rope_dim = head_dim // 2
    if flag == "--wide":
        n_layer, n_head, rope_dim, n_expert = 3, 6, head_dim, 4
    elif flag == "--q8":
        n_layer, n_embd, n_ff, head_dim = 2, 64, 64, 16
        rope_dim = head_dim // 2
    elif flag.startswith("--gpu"):
        n_layer, n_embd, n_ff, head_dim, n_expert, n_router = 3, 128, 128, 64, 4, 64
        rope_dim = head_dim // 2
    n_qk = (n_head + N_KV) * head_dim
    soft = (16 / n_router) ** 0.5

    def rnd(*shape: int, scale: float = 0.25) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def around(n: int, mean: float = 1.0, scale: float = 0.25) -> np.ndarray:
        return rnd(n, scale=scale) + np.float32(mean)

    w = gguf.GGUFWriter(out_path, ARCH)
    w.add_name("frink-zaya1-fixture")
    w.add_block_count(n_layer)
    w.add_context_length(1024)
    w.add_embedding_length(n_embd)
    w.add_feed_forward_length(n_ff)
    w.add_head_count(n_head)
    w.add_head_count_kv(N_KV)
    w.add_key_length(head_dim)
    w.add_value_length(head_dim)
    w.add_rope_dimension_count(rope_dim)
    w.add_rope_freq_base(500.0)
    w.add_layer_norm_rms_eps(RMS_EPS)
    w.add_expert_count(n_expert)
    w.add_expert_used_count(2 if flag == "--two-experts" else 1)
    w.add_expert_feed_forward_length(n_ff)
    w.add_ssm_conv_kernel(3 if flag == "--three-taps" else 2)
    w.add_router_hidden_size(n_router)
    q8, f16 = flag.endswith("q8"), flag == "--gpu"
    kinds = gguf.LlamaFileType
    w.add_file_type(kinds.MOSTLY_Q8_0 if q8 else kinds.MOSTLY_F16 if f16 else kinds.ALL_F32)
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

    def matrix(name: str, data: np.ndarray) -> None:
        if q8:
            kind = gguf.GGMLQuantizationType.Q8_0
            w.add_tensor(name, gguf.quants.quantize(data, kind), raw_dtype=kind)
        elif f16:
            w.add_tensor(name, data.astype(np.float16))
        else:
            w.add_tensor(name, data)

    matrix("token_embd.weight", rnd(N_VOCAB, n_embd, scale=1.0))
    w.add_tensor("res_scale_in.weight", around(n_embd))
    w.add_tensor("res_scale_in.bias", rnd(n_embd))
    w.add_tensor("output_norm.weight", around(n_embd))
    if flag == "--wide":
        matrix("output.weight", rnd(N_VOCAB, n_embd, scale=0.6))

    for il in range(n_layer):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", around(n_embd))
        q = rnd(n_head * head_dim, n_embd)
        k = rnd(N_KV * head_dim, n_embd)
        v = rnd(N_KV * head_dim, n_embd)
        if flag == "--wide":
            matrix(p + "attn_qkv.weight", np.concatenate([q, k, v]))
        else:
            matrix(p + "attn_q.weight", q)
            matrix(p + "attn_k.weight", k)
            matrix(p + "attn_v.weight", v)
        taps = 3 if flag == "--three-taps" else 2
        w.add_tensor(p + "ssm_conv1d.weight", rnd(n_qk, taps, scale=0.8))
        w.add_tensor(p + "ssm_conv1d.bias", rnd(n_qk))
        w.add_tensor(p + "cca_conv_grp.weight", rnd(taps, n_head + N_KV, head_dim, head_dim))
        w.add_tensor(p + "cca_conv_grp.bias", rnd(n_qk))
        w.add_tensor(p + "cca_temp.weight", np.array([0.6, 1.7], dtype=np.float32) * around(N_KV, scale=0.1))
        matrix(p + "attn_output.weight", rnd(n_embd, n_head * head_dim))
        w.add_tensor(p + "attn_res_scale_hs.weight", around(n_embd))
        w.add_tensor(p + "attn_resid_scale.weight", around(n_embd, 0.8))
        w.add_tensor(p + "attn_resid_scale.bias", rnd(n_embd, scale=0.1))

        w.add_tensor(p + "ffn_norm.weight", around(n_embd))
        w.add_tensor(p + "ffn_gate_inp.weight", rnd(n_router, n_embd, scale=0.3))
        w.add_tensor(p + "ffn_gate_inp.bias", rnd(n_router))
        if il > 0 or flag == "--wide":
            w.add_tensor(p + "ffn_router_eda.weight", around(n_router, 0.8))
        w.add_tensor(p + "ffn_router_norm.weight", around(n_router))
        w.add_tensor(p + "ffn_router_fc1.weight", rnd(n_router, n_router, scale=0.4 * soft))
        w.add_tensor(p + "ffn_router_fc1.bias", rnd(n_router))
        w.add_tensor(p + "ffn_router_fc2.weight", rnd(n_router, n_router, scale=0.5 * soft))
        w.add_tensor(p + "ffn_router_fc2.bias", rnd(n_router))
        w.add_tensor(p + "ffn_router_out.weight", rnd(n_expert + 1, n_router, scale=0.6 * soft))
        bias = rnd(n_expert + 1, scale=0.08)
        bias[n_expert] += 0.08
        w.add_tensor(p + "exp_probs_b.bias", bias)
        matrix(p + "ffn_gate_up_exps.weight", rnd(n_expert, 2 * n_ff, n_embd, scale=0.5))
        matrix(p + "ffn_down_exps.weight", rnd(n_expert, n_embd, n_ff, scale=0.5))
        w.add_tensor(p + "ffn_res_scale_hs.weight", around(n_embd))
        w.add_tensor(p + "ffn_resid_scale.weight", around(n_embd, 0.8))
        w.add_tensor(p + "ffn_resid_scale.bias", rnd(n_embd, scale=0.1))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main(
        sys.argv[1] if len(sys.argv) > 1 else "zaya1-fixture.gguf",
        sys.argv[2] if len(sys.argv) > 2 else "",
    )
