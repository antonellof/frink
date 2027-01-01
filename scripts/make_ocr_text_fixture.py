#!/usr/bin/env python3
"""Generate the tiny synthetic GGUFs of the text halves of three
vision-language models: `paddleocr`, `deepseek2-ocr` and `cogvlm`
(`crates/frink-models/tests/ocr_text_graphs.rs`, `ocr_text_int_dot.rs`,
`ocr_text_metal.rs`).

The keys and the tensors are those `conversion/ernie.py`,
`conversion/deepseek.py` and `conversion/cogvlm.py` write at the pin, read
back by `src/models/{ernie4-5,deepseek2ocr,cogvlm}.cpp`. Each form the graph
can take is made visible, so a wrong form moves the logits:

  * `paddleocr`: M-RoPE sections of 2, 3, 2 and 1 bands. A text token stands at
    [p, p, p, 0], so the eighth band does not turn, where plain NEOX turns it.
    Q, K, V and the output projection have a bias of order 0.3;
  * `deepseek2-ocr`: `rope.dimension_count` is half the head, which the graph
    turns whole; the top-k weights are renormalised and scaled by 1.5; the
    selection bias is of the order of the scores; layer 0 is dense and the
    shared experts are two wide;
  * `cogvlm`: `rope.freq_base` is 500 and there is a `rope_freqs` tensor, both
    of which the graph leaves unread: it rotates at 10000. Every layer has the
    image's own Q/K/V, output projection and FFN, with other weights.

`--plain` is each file without what is optional: no bias, sections of 3, 3, 2
and 0 and the fused `attn_qkv` for `paddleocr`; no lead, no renormalisation, no
scale and no selection bias for `deepseek2-ocr`; neither base nor factors for
`cogvlm`. All three leave the head to the embeddings.

`--gpu` and `--gpu-q8` are the first form at widths ggml-metal has its kernels
for, a stream of 128 channels and two heads of 64. The matrices are F16 in the
one and Q8_0 in the other; what the converter and `llama-quantize` leave in F32
is F32 in both.

The refusals, each of which libllama refuses or aborts on: `--no-sections`
(paddleocr), `--base`, `--kv`, `--no-shared-count` (deepseek2-ocr),
`--no-visexp` (cogvlm). `--kv` on `cogvlm` runs there, and reads K and V of
fewer heads from the front of each third of `attn_qkv`.

The weights are pseudo-random from a fixed seed, so the files are byte-stable.
libllama alone chooses the seeds, before frink reads a file. For the first two
forms it takes the first seed, in the order of `FIRST`, from which 64 copies,
every F32 tensor moved by one last bit, do not part: the same 32 tokens and a
KL of at most 1e-5, over GRAPH_PROMPT, @APERIODIC whole and in batches of 100,
1, 40 and 89, and @APERIODIC1_600, and whose answer has at least 8 different
tokens. For the other two libllama's Metal takes the first seed and prompt
(`aperiodic_prompt`, seeds 1 to 4) from which the copies do not part either, by
a KL of at most 1e-4, with tensor units and without, for the first 12 (also in
batches of 5), 20, 40 (also in two of 20) and 600 tokens, and which writes the
same tokens in those batches as in one. `deepseek2-ocr`'s choices of experts
must pass `tools/oracle/choice_margin.py` for 12, 20 and 40 tokens as well.

The Q8_0 files are read on the CPU's integer kernels too, over a run's f16
cache. libllama's CPU takes the first prompt there on which the copies do not
part by more than a KL of 1e-4, in this order: GRAPH_PROMPT, then the first 12
tokens of `aperiodic_prompt` with seeds 1 to 4, then the first 20. On @APERIODIC,
which was tried before this order was written, they part by up to 1.2e-2.

The order of the wide files was begun once before, with Q and K of scale 0.5 as
in the small ones: libllama took 0x9301 with prompt 2 for `paddleocr`'s F16 file
and none of five pairs for its Q8_0 one. With scores that large a layer attends
to nearly one row. The scale was lowered to 0.2 and the order begun again for
all six, before frink read any of them.

libllama's answer for `cogvlm` is always taken with every row of the prompt asked
for. Its graph does not pick the rows asked for (`cogvlm.cpp` has no
`inp_out_ids`), so libllama returns the prompt's first row for its last.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_ocr_text_fixture.py OUT.gguf ARCH [FLAG]
"""

import sys

import numpy as np

import gguf

# The first seed of each order; the seed taken, where it is another.
FIRST = {
    ("paddleocr", ""): 0x9100,
    ("paddleocr", "--plain"): 0x9200,
    ("paddleocr", "--gpu"): 0x9300,
    ("paddleocr", "--gpu-q8"): 0x9400,
    ("deepseek2-ocr", ""): 0x9500,
    ("deepseek2-ocr", "--plain"): 0x9600,
    ("deepseek2-ocr", "--gpu"): 0x9700,
    ("deepseek2-ocr", "--gpu-q8"): 0x9800,
    ("cogvlm", ""): 0x9900,
    ("cogvlm", "--plain"): 0x9A00,
    ("cogvlm", "--gpu"): 0x9B00,
    ("cogvlm", "--gpu-q8"): 0x9C00,
}
TAKEN = {("deepseek2-ocr", "--gpu"): 0x9702}

REFUSED = {
    "paddleocr": ["--no-sections"],
    "deepseek2-ocr": ["--base", "--kv", "--no-shared-count"],
    "cogvlm": ["--no-visexp", "--kv"],
}

N_VOCAB = 48
N_EXPERT, N_EXPERT_USED = 6, 2


def main(out_path: str, arch: str, flag: str) -> None:
    form = (arch, "" if flag in REFUSED[arch] else flag)
    rng = np.random.default_rng(TAKEN.get(form, FIRST[form]))
    paddle, ocr, cog = (arch == a for a in ("paddleocr", "deepseek2-ocr", "cogvlm"))
    plain, gpu, q8 = flag == "--plain", flag.startswith("--gpu"), flag.endswith("q8")
    n_head, head_dim, n_ff, n_ff_exp = (2, 64, 256, 64) if gpu else (4, 16, 96, 24)
    n_layer = 2 if gpu else 3
    # Only paddleocr's heads are free of the stream's width.
    n_embd = 48 if paddle and not gpu else n_head * head_dim
    n_kv = n_head // 2 if paddle or flag == "--kv" else n_head
    lead = 0 if plain else 1
    n_shared = 1 if plain else 2

    def rnd(*shape: int, scale: float = 0.25) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def norm() -> np.ndarray:
        return rnd(n_embd) + np.float32(1.0)

    w = gguf.GGUFWriter(out_path, arch)
    w.add_name(f"frink-{arch}-fixture")
    w.add_block_count(n_layer)
    w.add_context_length(1024)
    w.add_embedding_length(n_embd)
    w.add_feed_forward_length(n_ff)
    w.add_head_count(n_head)
    w.add_head_count_kv(n_kv)
    w.add_layer_norm_rms_eps(1e-5)
    if paddle:
        w.add_key_length(head_dim)
        w.add_value_length(head_dim)
        w.add_rope_dimension_count(head_dim)
        w.add_rope_freq_base(500.0)
        eighth = head_dim // 16
        if flag != "--no-sections":
            bands = (3, 3, 2, 0) if plain else (2, 3, 2, 1)
            w.add_rope_dimension_sections([n * eighth for n in bands])
    if ocr:
        w.add_rope_dimension_count(head_dim // 2)
        w.add_rope_freq_base(500.0 if flag == "--base" else 10000.0)
        w.add_expert_count(N_EXPERT)
        w.add_expert_used_count(N_EXPERT_USED)
        w.add_expert_feed_forward_length(n_ff_exp)
        if flag != "--no-shared-count":
            w.add_expert_shared_count(n_shared)
        if not plain:
            w.add_leading_dense_block_count(lead)
            w.add_expert_weights_scale(1.5)
            w.add_expert_weights_norm(True)
    if cog:
        w.add_rope_dimension_count(head_dim)
        if not plain:
            w.add_rope_freq_base(500.0)
    kinds = gguf.LlamaFileType
    w.add_file_type(kinds.MOSTLY_Q8_0 if q8 else kinds.MOSTLY_F16 if gpu else kinds.ALL_F32)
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
        else:
            w.add_tensor(name, data.astype(np.float16) if gpu else data)

    matrix("token_embd.weight", rnd(N_VOCAB, n_embd, scale=1.0))
    w.add_tensor("output_norm.weight", norm())
    if not plain:
        matrix("output.weight", rnd(N_VOCAB, n_embd, scale=0.6))

    def ffn(p: str, suffix: str, width: int) -> None:
        matrix(f"{p}ffn_gate{suffix}.weight", rnd(width, n_embd, scale=0.4))
        matrix(f"{p}ffn_up{suffix}.weight", rnd(width, n_embd, scale=0.4))
        matrix(f"{p}ffn_down{suffix}.weight", rnd(n_embd, width, scale=0.3))

    for il in range(n_layer):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", norm())
        # The scores grow with both widths; at 0.5 the wide files' attention is
        # nearly one row, and the last bit of a norm picks another.
        qk = 0.2 if gpu else 0.5
        q = rnd(n_head * head_dim, n_embd, scale=qk)
        # The three parts of cogvlm's tensor are of one size, and the other
        # two's K and V have a row for each channel of their heads.
        kv = (n_head if cog or flag == "--kv" else n_kv) * head_dim
        k, v = rnd(kv, n_embd, scale=qk), rnd(kv, n_embd, scale=0.5)
        if cog or (paddle and plain):
            matrix(p + "attn_qkv.weight", np.concatenate([q, k, v]))
        else:
            for name, m in (("q", q), ("k", k), ("v", v)):
                matrix(f"{p}attn_{name}.weight", m)
                if paddle:
                    w.add_tensor(f"{p}attn_{name}.bias", rnd(m.shape[0], scale=0.3))
        matrix(p + "attn_output.weight", rnd(n_embd, n_head * head_dim, scale=0.5))
        if paddle and not plain:
            w.add_tensor(p + "attn_output.bias", rnd(n_embd, scale=0.3))
        w.add_tensor(p + "ffn_norm.weight", norm())
        if cog and flag != "--no-visexp":
            matrix(p + "vis_attn_qkv.weight", rnd(3 * n_embd, n_embd, scale=0.5))
            matrix(p + "vis_attn_output.weight", rnd(n_embd, n_embd, scale=0.5))
            matrix(p + "vis_gate.weight", rnd(n_ff, n_embd, scale=0.4))
            matrix(p + "vis_up.weight", rnd(n_ff, n_embd, scale=0.4))
            matrix(p + "vis_down.weight", rnd(n_embd, n_ff, scale=0.3))
        if not ocr or il < lead:
            ffn(p, "", n_ff)
            continue
        w.add_tensor(p + "ffn_gate_inp.weight", rnd(N_EXPERT, n_embd, scale=0.5))
        if not plain:
            w.add_tensor(p + "exp_probs_b.bias", rnd(N_EXPERT, scale=0.2))
        matrix(p + "ffn_gate_exps.weight", rnd(N_EXPERT, n_ff_exp, n_embd, scale=0.4))
        matrix(p + "ffn_up_exps.weight", rnd(N_EXPERT, n_ff_exp, n_embd, scale=0.4))
        matrix(p + "ffn_down_exps.weight", rnd(N_EXPERT, n_embd, n_ff_exp, scale=0.4))
        ffn(p, "_shexp", n_shared * n_ff_exp)
    if cog and not plain:
        w.add_tensor("rope_freqs.weight", np.linspace(1.0, 4.0, head_dim // 2, dtype=np.float32))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    out, arch, *flags = sys.argv[1:]
    flag = flags[0] if flags else ""
    if len(flags) > 1 or ((arch, flag) not in FIRST and flag not in REFUSED.get(arch, [])):
        raise SystemExit(f"unknown form: {arch} {flags}")
    main(out, arch, flag)
