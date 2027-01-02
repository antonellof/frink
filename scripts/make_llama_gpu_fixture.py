#!/usr/bin/env python3
"""Generate the small `llama` GGUF with biases in its FFN that
`crates/frink-models/tests/ffn_bias_metal.rs` holds to libllama's Metal.

`llama.cpp` at the pin reads `ffn_{gate,up,down}.bias` where the file has them
and adds them in `build_ffn`. No stack of Frink's Metal has a site for them.

The widths are those ggml-metal has its kernels for: a stream of 128 channels
and two heads of 64. The matrices are Q8_0; the norms and the biases are F32, as
`llama-quantize` leaves them.

The weights are pseudo-random from a fixed seed, so the file is byte-stable.
libllama's Metal alone chose the seed, before Frink read the file: the first one
from 0x9f00, and the first prompt (`aperiodic_prompt`, seeds 1 to 4), from which
64 copies, every F32 tensor moved by one last bit, do not part (the same 32
tokens and a KL of at most 1e-4), with tensor units and without, over the first
12 tokens (also in batches of 5), 20, 40 (also in two of 20) and 600, whose
answer has at least 8 different tokens and is the same in those batches as in
one. It took the first of both.

Its prompts were chosen anew after that, by the rule of
`tools/oracle/first_prompt.py` (12:5,5,2 20 40 600): on GitHub's virtual GPU one
token of the 40-token answer fell the other way, where libllama's own two best
logits are 3.7e-4 apart.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_llama_gpu_fixture.py OUT.gguf --q8-bias
"""

import sys

import numpy as np

import gguf

SEED = 0x9F00

N_VOCAB, N_LAYER, N_HEAD, HEAD_DIM, N_FF = 48, 2, 2, 64, 256
N_EMBD = N_HEAD * HEAD_DIM


def main(out_path: str) -> None:
    rng = np.random.default_rng(SEED)

    def rnd(*shape: int, scale: float) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def norm() -> np.ndarray:
        return rnd(N_EMBD, scale=0.25) + np.float32(1.0)

    w = gguf.GGUFWriter(out_path, "llama")
    w.add_name("frink-llama-output-row-fixture")
    w.add_block_count(N_LAYER)
    w.add_context_length(1024)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_rope_dimension_count(HEAD_DIM)
    w.add_rope_freq_base(10000.0)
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
        data = gguf.quants.quantize(rnd(*shape, scale=scale), kind)
        w.add_tensor(name, data, raw_dtype=kind)

    matrix("token_embd.weight", N_VOCAB, N_EMBD, scale=1.0)
    w.add_tensor("output_norm.weight", norm())
    matrix("output.weight", N_VOCAB, N_EMBD, scale=0.6)
    for il in range(N_LAYER):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", norm())
        for name, scale in (("q", 0.2), ("k", 0.2), ("v", 0.5), ("output", 0.5)):
            matrix(f"{p}attn_{name}.weight", N_EMBD, N_EMBD, scale=scale)
        w.add_tensor(p + "ffn_norm.weight", norm())
        matrix(f"{p}ffn_gate.weight", N_FF, N_EMBD, scale=0.4)
        matrix(f"{p}ffn_up.weight", N_FF, N_EMBD, scale=0.4)
        matrix(f"{p}ffn_down.weight", N_EMBD, N_FF, scale=0.3)
        for name, width in (("gate", N_FF), ("up", N_FF), ("down", N_EMBD)):
            w.add_tensor(f"{p}ffn_{name}.bias", rnd(width, scale=0.3))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[2] != "--q8-bias":
        raise SystemExit(__doc__)
    main(sys.argv[1])
