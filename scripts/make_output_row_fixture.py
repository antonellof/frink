#!/usr/bin/env python3
"""Generate the small `llama` and `deepseek` GGUFs that
`crates/frink-models/tests/output_row_metal.rs` holds to libllama's Metal.

Both graphs gather the output row between the last layer's attention and its
FFN (`inp_out_ids`), so that a prompt's last logits come out of one-row kernels
there. `llama` has two dense layers, which Frink's Metal runs as one stack.
With `--q8-bias` its FFN has the three biases that `llama.cpp` reads where the
file has them, which that stack has no site for; with `--one-layer` the layer
that gathers is the only one. `deepseek` has a dense layer and a routed one with a shared expert, which it
runs a layer at a time.

The widths are those ggml-metal has its kernels for: a stream of 128 channels
and two heads of 64. The matrices are F16, and with `--q8` or `--q8-bias` Q8_0; the norms and
the router are F32 in both, as the converter and `llama-quantize` leave them.

The weights are pseudo-random from a fixed seed, so the files are byte-stable.
libllama's Metal alone chooses the seeds, before Frink reads a file: the first
seed in the order of `FIRST`, and the first prompt (`aperiodic_prompt`, seeds 1
to 4), from which 64 copies, every F32 tensor moved by one last bit, do not
part (the same 32 tokens and a KL of at most 1e-4), with tensor units and
without, over the first 12 tokens (also in batches of 5), 20, 40 (also in two
of 20) and 600, whose answer has at least 8 different tokens and is the same in
those batches as in one. `deepseek`'s choices of experts must pass
`tools/oracle/choice_margin.py` for 12, 20 and 40 tokens as well.

`--q8-bias` has its prompts of 12 and 40 tokens from the later rule of
`tools/oracle/first_prompt.py` (12:5,5,2 20 40 600): on GitHub's virtual GPU one
token of the 40-token answer fell the other way, where libllama's own two best
logits are 3.7e-4 apart.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_output_row_fixture.py OUT.gguf llama|deepseek [FLAG]
"""

import sys

import numpy as np

import gguf

# The first seed of each order, which is the one taken in all six.
FIRST = {
    ("llama", ""): 0x9D00,
    ("llama", "--q8"): 0x9E00,
    ("llama", "--q8-bias"): 0x9F00,
    ("deepseek", ""): 0xA000,
    ("deepseek", "--q8"): 0xA100,
    ("llama", "--one-layer"): 0xA200,
}

N_VOCAB, N_HEAD, HEAD_DIM, N_FF = 48, 2, 64, 256
N_EMBD = N_HEAD * HEAD_DIM
N_EXPERT, N_EXPERT_USED, N_FF_EXP = 6, 2, 64


def main(out_path: str, arch: str, flag: str) -> None:
    rng = np.random.default_rng(FIRST[(arch, flag)])
    routed, q8 = arch == "deepseek", flag.startswith("--q8")
    n_layer = 1 if flag == "--one-layer" else 2

    def rnd(*shape: int, scale: float) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def norm() -> np.ndarray:
        return rnd(N_EMBD, scale=0.25) + np.float32(1.0)

    w = gguf.GGUFWriter(out_path, arch)
    w.add_name(f"frink-{arch}-output-row-fixture")
    w.add_block_count(n_layer)
    w.add_context_length(1024)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_rope_dimension_count(HEAD_DIM)
    w.add_rope_freq_base(10000.0)
    if routed:
        w.add_leading_dense_block_count(1)
        w.add_expert_count(N_EXPERT)
        w.add_expert_used_count(N_EXPERT_USED)
        w.add_expert_feed_forward_length(N_FF_EXP)
        w.add_expert_shared_count(1)
    kinds = gguf.LlamaFileType
    w.add_file_type(kinds.MOSTLY_Q8_0 if q8 else kinds.MOSTLY_F16)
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
        data = rnd(*shape, scale=scale)
        if q8:
            kind = gguf.GGMLQuantizationType.Q8_0
            w.add_tensor(name, gguf.quants.quantize(data, kind), raw_dtype=kind)
        else:
            w.add_tensor(name, data.astype(np.float16))

    matrix("token_embd.weight", N_VOCAB, N_EMBD, scale=1.0)
    w.add_tensor("output_norm.weight", norm())
    matrix("output.weight", N_VOCAB, N_EMBD, scale=0.6)
    for il in range(n_layer):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", norm())
        for name, scale in (("q", 0.2), ("k", 0.2), ("v", 0.5), ("output", 0.5)):
            matrix(f"{p}attn_{name}.weight", N_EMBD, N_EMBD, scale=scale)
        w.add_tensor(p + "ffn_norm.weight", norm())
        parts = [("", (), N_FF)]
        if routed and il > 0:
            w.add_tensor(p + "ffn_gate_inp.weight", rnd(N_EXPERT, N_EMBD, scale=0.5))
            parts = [("_exps", (N_EXPERT,), N_FF_EXP), ("_shexp", (), N_FF_EXP)]
        for suffix, bank, width in parts:
            matrix(f"{p}ffn_gate{suffix}.weight", *bank, width, N_EMBD, scale=0.4)
            matrix(f"{p}ffn_up{suffix}.weight", *bank, width, N_EMBD, scale=0.4)
            matrix(f"{p}ffn_down{suffix}.weight", *bank, N_EMBD, width, scale=0.3)
        if flag.endswith("bias"):
            for name, width in (("gate", N_FF), ("up", N_FF), ("down", N_EMBD)):
                w.add_tensor(f"{p}ffn_{name}.bias", rnd(width, scale=0.3))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    out, arch, *flags = sys.argv[1:]
    flag = flags[0] if flags else ""
    if len(flags) > 1 or (arch, flag) not in FIRST:
        raise SystemExit(f"unknown form: {arch} {flags}")
    main(out, arch, flag)
