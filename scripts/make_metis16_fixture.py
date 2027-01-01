#!/usr/bin/env python3
"""Generate the tiny synthetic Metis16 GGUFs used by frink's `metis16`
coverage (`crates/frink-models/tests/metis16_graphs.rs`, `metis16_int_dot.rs`,
`metis16_metal.rs`).

The keys and the tensors are those `conversion/metis.py` writes at the pin,
read back by `src/models/metis16.cpp`. Each form the graph can take is made
visible, so a wrong form moves the logits:

  * the stored layers are Mamba-2, attention, Mamba-2, run three times. The
    first layer finds the memory empty, and what a pass leaves as entropy and
    confidence is a Mamba-2 layer's;
  * every table that has a row a pass has rows that differ: the mixes (not
    symmetric), what is read and written, the low-rank term's gate. So has the
    bias of each entry of the memory;
  * the streams start apart and the memory gives each its own, so the mean
    before a read, after it, and the mean of what was read are three rows;
  * the selection bias is of the size of the gaps between the router's logits,
    so the experts chosen are not the best ones, and their order is not that
    of their weights;
  * the continuation's logit is of order 1 and its limit 0.8, which binds for
    some tokens and not for others;
  * the epsilon of Mamba-2's group norm is not the one of the other norms.

`--wide` starts and ends its stored layers with attention, so that two entries
of the memory follow each other, and runs them twice. It has three streams,
two groups of B and C, heads that are not `n_embd / n_head` wide, a head of
its own and two experts of five. `--q8` is a file of an attention and a
Mamba-2 layer with a head of its own, run twice, as `llama-quantize` writes it for Q8_0: the memory,
the router, the streams' tables, the low-rank term, the convolution and every
vector stay F32.

`--uneven` declares seven layers in three passes, `--unlike` a second pass
with the layers in another order and `--no-attention` no attention at all;
libllama refuses all three, and so does frink.

The weights are pseudo-random from a fixed seed, so the files are byte-stable.
libllama alone chooses the seeds, in the order 0x7420, 0x7421, ... for the
first file, from 0x7520 for `--wide` and 0x7700 for `--q8`, before frink reads
one. Each file has the first seed that passes all of:

  1. over GRAPH_PROMPT the limit of the continuation binds at least once and
     leaves at least one value, and the bias changes which experts are chosen
     at least once, both read from libllama's own nodes;
  2. 64 copies, every F32 tensor moved by one last bit, do not part: the same
     32 tokens, KL at most 1e-5;
  3. the 32 tokens after GRAPH_PROMPT are at least 8 different ones.

Two earlier orders had other weights, and frink had read none of their files.
From 0x7400 every continuation was at its limit, which hid the head that made
it. From 0x7410 the layers that remember were so weak that the answers repeated
one or two tokens. For `--q8` none of 0x7620 to 0x765F passed: with the
embedding for its head it repeated itself, or a last bit turned one rounding of
a Q8_0 activation. It has a head of its own since.

The conditions of the second test are GRAPH_PROMPT and @APERIODIC (230 tokens)
over an F32 cache without flash attention and over an F16 cache with it, and
@APERIODIC over the F16 cache in batches of 100, 1, 40 and 89. `--q8` is asked
with GRAPH_PROMPT over the F16 cache, which is what its golden records. The
seeds are 0x742D, 0x7522 and 0x770C.

`--gpu` and `--gpu-q8` are for Metal: a stream of 128 channels, 4 heads of 64,
a latent of 64, experts of 64 and a memory and routing features of 32, the
widths from which ggml-metal takes its batched products. Weights are scaled
down by the root of what their input grew by. The first is in F16, has the
layers and the streams of the first file and runs them twice, with four experts
of six, as ggml-metal has no batched product for three (`kernel_mul_mm_id_map0`);
the second is in Q8_0, stores an attention and a Mamba-2 layer and runs them three
times, over three streams, with two groups of B and C and two experts of five.
Both have a head of their own. What `--q8` has in F32 is F32 in both: the converter would
write `stream_embd` in F16, which ggml's CPU cannot add.

libllama's Metal alone chooses their seeds, in the order 0x7900, 0x7901, ...
for each file, and for each seed a prompt (`aperiodic_prompt`, seeds 1 to 4),
before frink reads one: the first pair where

  * no 64 copies, every F32 tensor moved by one last bit, move it to another
    token or by a KL above 1e-4, with tensor units and without, for the first
    12 (also in batches of 5), 20, 40 (also in two batches of 20) and 600
    tokens, 32 greedy steps each, and the batches write the tokens that one
    writes;
  * `choice_margin.py` passes its choices of experts for 12, 20 and 40 tokens,
    and with `--answers` for 600;
  * over the 40 tokens the limit of the continuation binds at least once and
    leaves at least one value, and over them and their steps the bias changes
    which experts are chosen at least once, every expert runs, and the 32
    tokens are at least 8 different ones.

From 0x7800 the F16 file had the embedding for its head and wrote one token
over and over; frink had read none of its files. The cache is F16 and flash
attention is on auto. Those are 0x7903 with prompt 3 and, for Q8_0, 0x7900
with prompt 2.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_metis16_fixture.py OUT.gguf \\
        [--wide|--q8|--gpu|--gpu-q8|--uneven|--unlike|--no-attention]
"""

import sys

import numpy as np

import gguf

ARCH = "metis16"
SEED = {
    "": 0x742D,
    "--wide": 0x7522,
    "--q8": 0x770C,
    "--gpu": 0x7903,
    "--gpu-q8": 0x7900,
}

N_VOCAB = 48
N_HEAD = 4
N_KV = 2
D_CONV = 4
D_STATE = 8
N_SSM_HEAD = 4
LORA_RANK = 3


def main(out_path: str, flag: str) -> None:
    rng = np.random.default_rng(SEED.get(flag, SEED[""]))
    # Whether each stored layer is an attention one.
    layout, n_pass, n_stream, n_group = [False, True, False], 3, 4, 1
    n_embd, head_dim, d_inner = 32, 8, 64
    n_latent, n_ff, n_ff_shexp, n_expert, n_used = 16, 24, 20, 6, 3
    n_mem, n_route = 12, 8
    gpu = flag.startswith("--gpu")
    if flag == "--wide":
        layout, n_pass, n_stream, n_group = [True, False, True], 2, 3, 2
        head_dim, n_expert, n_used = 16, 5, 2
    elif flag == "--q8":
        layout, n_pass = [True, False], 2
        n_embd, head_dim, d_inner = 64, 16, 64
        n_latent, n_ff, n_ff_shexp = 32, 64, 32
    elif gpu:
        n_pass, n_embd, head_dim, d_inner = 2, 128, 64, 128
        n_latent, n_ff, n_ff_shexp, n_mem, n_route, n_used = 64, 64, 64, 32, 32, 4
        if flag == "--gpu-q8":
            layout, n_pass, n_stream, n_group = [True, False], 3, 3, 2
            n_expert, n_used = 5, 2
    elif flag == "--no-attention":
        layout = [False] * 3
    kinds = layout * n_pass
    if flag == "--uneven":
        kinds = kinds[:7]
    elif flag == "--unlike":
        kinds[3:6] = [True, False, False]
    q8, f16 = flag.endswith("q8"), flag == "--gpu"

    def rnd(*shape: int, scale: float = 0.25) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def mat(*shape: int, width: int, scale: float = 0.25) -> np.ndarray:
        """A matrix whose scale was chosen for inputs of `width`."""
        return rnd(*shape, scale=scale * (width / shape[-1]) ** 0.5 if gpu else scale)

    def around(n: int, mean: float = 1.0, scale: float = 0.25) -> np.ndarray:
        return rnd(n, scale=scale) + np.float32(mean)

    def softmax(x: np.ndarray) -> np.ndarray:
        # In f64: NumPy's f32 exp has other last bits on another machine.
        e = np.exp(x.astype(np.float64) - x.max(axis=-1, keepdims=True))
        return (e / e.sum(axis=-1, keepdims=True)).astype(np.float32)

    def mixes() -> np.ndarray:
        """A doubly stochastic matrix a pass, as the converter's Sinkhorn gives."""
        m = np.exp(rng.standard_normal((n_pass, n_stream, n_stream)))
        for _ in range(20):
            m /= m.sum(axis=2, keepdims=True)
            m /= m.sum(axis=1, keepdims=True)
        return m.astype(np.float32)

    w = gguf.GGUFWriter(out_path, ARCH)
    w.add_name("frink-metis16-fixture")
    w.add_block_count(len(kinds))
    w.add_context_length(1024)
    w.add_embedding_length(n_embd)
    w.add_feed_forward_length(n_ff)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv([N_KV if attn else 0 for attn in kinds])
    w.add_key_length(head_dim)
    w.add_value_length(head_dim)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_expert_count(n_expert)
    w.add_expert_used_count(n_used)
    w.add_expert_feed_forward_length(n_ff)
    w.add_expert_shared_feed_forward_length(n_ff_shexp)
    w.add_expert_shared_count(1)
    w.add_moe_latent_size(n_latent)
    w.add_ssm_conv_kernel(D_CONV)
    w.add_ssm_inner_size(d_inner)
    w.add_ssm_state_size(D_STATE)
    w.add_ssm_time_step_rank(N_SSM_HEAD)
    w.add_ssm_group_count(n_group)
    w.add_ssm_norm_epsilon(1e-2)
    w.add_hyper_connection_count(n_stream)
    w.add_metis_pass_count(n_pass)
    w.add_metis_memory_length(n_mem)
    w.add_metis_route_length(n_route)
    w.add_metis_continuation_logit_limit(0.8)
    w.add_attention_pass_lora_rank(LORA_RANK)
    kind = gguf.LlamaFileType
    w.add_file_type(kind.MOSTLY_Q8_0 if q8 else kind.MOSTLY_F16 if f16 else kind.ALL_F32)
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
    w.add_tensor("output_norm.weight", around(n_embd))
    if flag == "--wide" or q8 or gpu:
        matrix("output.weight", mat(N_VOCAB, n_embd, width=32, scale=0.6))
    w.add_tensor("stream_embd.weight", rnd(n_embd, n_stream, scale=0.4))

    d, m, r = n_embd, n_mem, n_route
    entries = n_pass * (sum(layout) + 1)
    w.add_tensor("depth_mem_state_write.weight", mat(m, d, width=32))
    w.add_tensor("depth_mem_meta_write.weight", mat(m, r + 3, width=11, scale=0.5))
    w.add_tensor("depth_mem_entry_bias.weight", rnd(entries, m, scale=0.6))
    w.add_tensor("depth_mem_query.weight", mat(m, d, width=32, scale=0.4))
    w.add_tensor("depth_mem_query.bias", rnd(m))
    w.add_tensor("depth_mem_key.weight", mat(m, m, width=12, scale=0.5))
    w.add_tensor("depth_mem_key.bias", rnd(m))
    w.add_tensor("depth_mem_value.weight", mat(m, m, width=12, scale=0.3))
    w.add_tensor("depth_mem_value.bias", rnd(m))
    w.add_tensor("depth_mem_out.weight", mat(d, m, width=12, scale=0.12))
    w.add_tensor("depth_mem_out.bias", rnd(d, scale=0.1))
    w.add_tensor("depth_mem_route_state.weight", mat(r, d, width=32, scale=0.06))
    w.add_tensor("depth_mem_route_retr.weight", mat(r, d, width=32, scale=0.15))
    w.add_tensor("depth_mem_route_diff.weight", mat(r, d, width=32, scale=0.08))
    w.add_tensor("depth_mem_route_hist.weight", mat(r, r, width=8, scale=0.5))
    w.add_tensor("depth_mem_route.bias", rnd(r))
    w.add_tensor("depth_mem_stream_gate.weight", mat(n_stream, d, width=32, scale=0.12))
    w.add_tensor("depth_mem_stream_gate.bias", rnd(n_stream, scale=0.5))

    w.add_tensor("cont_hidden_state.weight", mat(r, d, width=32, scale=0.06))
    w.add_tensor("cont_hidden_retr.weight", mat(r, d, width=32, scale=0.15))
    w.add_tensor("cont_hidden_diff.weight", mat(r, d, width=32, scale=0.08))
    w.add_tensor("cont_hidden_route.weight", mat(r, r, width=8, scale=0.5))
    w.add_tensor("cont_hidden.bias", rnd(r))
    w.add_tensor("cont_output.weight", mat(1, r, width=8, scale=0.6))
    w.add_tensor("cont_output.bias", rnd(1, scale=0.1))

    conv_w = d_inner + 2 * n_group * D_STATE
    for il, attn in enumerate(layout):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", around(d))
        w.add_tensor(p + "ffn_norm.weight", around(d))
        for site in ("attn", "ffn"):
            w.add_tensor(p + f"hc_{site}_mix.weight", mixes())
            w.add_tensor(p + f"hc_{site}_read.weight", softmax(rnd(n_pass, n_stream, scale=1.0)))
            w.add_tensor(p + f"hc_{site}_write.weight", softmax(rnd(n_pass, n_stream, scale=1.0)))

        if attn:
            n_qkv = head_dim * (N_HEAD + 2 * N_KV)
            matrix(p + "attn_qkv.weight", mat(n_qkv, d, width=32))
            matrix(p + "attn_output.weight", mat(d, N_HEAD * head_dim, width=32, scale=0.2))
            w.add_tensor(p + "attn_pass_lora_down.weight", mat(LORA_RANK, d, width=32))
            w.add_tensor(p + "attn_pass_lora_up.weight", rnd(n_qkv, LORA_RANK, scale=0.5))
            gates = np.array([0.7, -0.5, 0.3], dtype=np.float32)[:n_pass]
            w.add_tensor(p + "attn_pass_gate.weight", gates * around(n_pass, scale=0.1))
        else:
            matrix(p + "ssm_in.weight", mat(d_inner + conv_w + N_SSM_HEAD, d, width=32))
            w.add_tensor(p + "ssm_conv1d.weight", rnd(conv_w, D_CONV, scale=0.6))
            w.add_tensor(p + "ssm_conv1d.bias", rnd(conv_w))
            w.add_tensor(p + "ssm_dt.bias", rnd(N_SSM_HEAD, scale=0.5) - np.float32(1.0))
            a = -np.exp(rng.uniform(0.0, 1.5, (N_SSM_HEAD, 1)))
            w.add_tensor(p + "ssm_a", a.astype(np.float32))
            w.add_tensor(p + "ssm_d", around(N_SSM_HEAD).reshape(N_SSM_HEAD, 1))
            w.add_tensor(p + "ssm_norm.weight", around(d_inner).reshape(n_group, d_inner // n_group))
            matrix(p + "ssm_out.weight", mat(d, d_inner, width=64, scale=0.15))

        matrix(p + "ffn_latent_down.weight", mat(n_latent, d, width=32, scale=0.18))
        matrix(p + "ffn_latent_up.weight", mat(d, n_latent, width=16, scale=0.12))
        w.add_tensor(p + "ffn_gate_inp.weight", mat(n_expert, n_latent + r, width=24, scale=0.4))
        w.add_tensor(p + "ffn_gate_inp.bias", rnd(n_expert))
        w.add_tensor(p + "exp_probs_b.bias", rnd(n_expert, scale=0.6))
        w.add_tensor(p + "ffn_exp_embd.weight", rnd(n_expert, r, scale=1.0))
        matrix(p + "ffn_gate_up_exps.weight", mat(n_expert, 2 * n_ff, n_latent, width=16))
        matrix(p + "ffn_down_exps.weight", mat(n_expert, n_latent, n_ff, width=24))
        matrix(p + "ffn_gate_shexp.weight", mat(n_ff_shexp, n_latent, width=16))
        matrix(p + "ffn_up_shexp.weight", mat(n_ff_shexp, n_latent, width=16))
        matrix(p + "ffn_down_shexp.weight", mat(n_latent, n_ff_shexp, width=20, scale=0.3))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main(
        sys.argv[1] if len(sys.argv) > 1 else "metis16-fixture.gguf",
        sys.argv[2] if len(sys.argv) > 2 else "",
    )
