#!/usr/bin/env python3
"""Generate the tiny synthetic Gemma 3n GGUFs used by frink's `gemma3n`
coverage (`crates/frink-models/tests/gemma3n_graphs.rs`).

The keys and the tensors are those `conversion/gemma.py` writes at the pin,
read back by `src/models/gemma3n.cpp`. Each form the graph can take is made
visible, so a wrong form moves the logits:

  * 22 layers, because the graph fixes what these files cannot state: the
    first 20 layers have K and V of their own, and the first 10 a sparse
    feed-forward gate. Layer 20 slides and reads layer 18's cache, layer 21
    is full and reads layer 19's;
  * the sliding layers are not the period of 5 a file without the array
    gets, and their window of 4 is narrower than the oracle's prompt;
  * sliding and full layers rotate by different bases;
  * the router of the four streams is wide enough for its tanh to bend;
  * the feed-forward is 64 wide, of which the sparse gate leaves about 3;
  * the head is the token embedding, large enough for the logit cap to bend.

Keys the graph never reads have a value it does not use: a cap of 20 (30 is
used), 5 shared layers (2), and an active stream of 1 (0).

The widths of the per-layer embedding (256) and of the Laurel branch (64) are
fixed in the graph too, which is most of the file. So the matrices are F16, as
the converter writes them; the two coefficient matrices of a layer stay F32.
`--q8` is a file of the first 4 layers, three sliding and one full, as
`llama-quantize` writes it for Q8_0: what has `altup`, `laurel` or
`per_layer_model_proj` in its name keeps its type. It holds the integer
kernels; K/V sharing and where the sparse gate ends are the F16 file's.

The weights are pseudo-random from a fixed seed, so the files are byte-stable.
libllama alone chooses the seeds, in the order 0x3F00, 0x3F01, ... for the F16
file and 0x4000, 0x4001, ... for the Q8_0 file, before frink reads one:

  * the F16 file has the first seed from which 64 copies, every F32 tensor
    moved by one last bit, do not part (the same 32 tokens, KL at most 1e-5)
    for GRAPH_PROMPT and @APERIODIC, each over an F32 cache and over an F16
    one with flash attention;
  * the Q8_0 file has the first seed with four prompts of `prompts()` that
    pass #1212's sieve: 64 copies moved by up to two last bits, and a build
    with ggml's generic kernels. The first four, in order, go to CI's oracle,
    and the golden is the first on which x86 and arm64 agree to 1e-5.

An earlier order, 0x3E00 to 0x3E3F, gave no F16 file: one last bit moved the
logits of each seed by 2e-2 or more. The weights were the cause. Mixes of
0.25 and branch norms around 1 let the four streams feed each other and grow
a rounding over the 22 layers. They are 0.05 and 0.3 since, found on the seeds
0x100 to 0x105, which are not candidates.

A Q8_0 file of all 22 layers, 0x3F00 to 0x3F3F, had no seed with four such
prompts. After 22 layers a rounding is large enough to move a Q8_0 activation
by a step, and the prompts that passed still moved a logit by 3e-2 or more.
With 4 layers, on 0x100 to 0x105, 42 of 48 prompts pass, at 2e-6.

Two more files hold Metal (`crates/frink-models/tests/gemma3n_metal.rs`).
ggml-metal has its kernels for a few rows of f16 or f32 from 64 columns on, and
frink its flash attention from heads of 64, which the files above are too
narrow for. So these have streams and heads 64 wide and a feed-forward of 128.
`--wide-q8` is all 22 layers as a Q8_0 release stores them, and `--wide` the
first 4 layers in F16. libllama's own Metal alone chooses their weights and
prompts. Written before it ran on any of them: file seeds 0x5000, 0x5001, ...
and for each the prompts of `aperiodic_prompt` in `tools/oracle/goldens.py`
from seeds 1 to 4, 230 tokens long. For each file the first pair is taken on
which 64 copies, every F32 tensor moved by one last bit, keep all 32 tokens
with KL at most 1e-4, on tensor units and without them, for the prompt's first
12, 20 and 40 tokens, for the 40 in batches of 20 and for all 230. The 230 in
sevens, whose products round nothing to half, were measured the same way
afterwards, on the pair taken. So is a prompt longer than one batch of 512: 600
tokens of `aperiodic_prompt` from the first of seeds 1 to 4 that passes the same
test in both modes. The limits are twice what those copies move, and are set before frink runs there.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_gemma3n_fixture.py OUT.gguf [--q8 | --wide | --wide-q8]
"""

import sys

import numpy as np

import gguf

ARCH = "gemma3n"
SEED = {"": 0x3F00, "--q8": 0x4000, "--wide": 0x5000, "--wide-q8": 0x5000}

WIDTH = 32
N_HEAD = 2
N_HEAD_KV = 1
# The least ggml-metal has flash attention for.
HEAD_WIDTH = 32
FF_WIDTH = 64
N_VOCAB = 48
CTX = 64
SWA_WINDOW = 4
ROPE_BASE = 1_000_000.0
ROPE_BASE_SWA = 10_000.0
RMS_EPS = 1e-5

# Fixed in `llama-hparams.h:344-347`.
N_ALTUP = 4
N_EMBD_ALTUP = 256
LAUREL_RANK = 64

# How far a layer's answer reaches the streams: the centre of the norms that
# close its branches, and the size of the mixes. Small, or a rounding grows.
BRANCH = 0.3
MIX = 0.05

# Full layers at 3, 7, 11, 15, 19 and 21.
IS_SWA = [il % 4 != 3 and il != 21 for il in range(22)]


def prompts() -> list[list[int]]:
    """The Q8_0 file's candidate prompts, in the order they are tried."""
    return np.random.default_rng(0x3F).integers(3, N_VOCAB, (32, 6)).tolist()


def main(out_path: str, flag: str = "") -> None:
    q8 = flag.endswith("q8")
    is_swa = IS_SWA[:4] if flag in ("--q8", "--wide") else IS_SWA
    by = 2 if flag.startswith("--wide") else 1
    N_EMBD, HEAD_DIM, N_FF = (n * by for n in (WIDTH, HEAD_WIDTH, FF_WIDTH))
    n_layer = len(is_swa)
    rng = np.random.default_rng(SEED[flag])

    def rnd(*shape: int, scale: float = 0.25) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def norm(n: int, centre: float = 1.0) -> np.ndarray:
        return (centre + rng.standard_normal(n) * 0.1).astype(np.float32)

    w = gguf.GGUFWriter(out_path, ARCH)
    w.add_name("frink-gemma3n-fixture")
    w.add_block_count(n_layer)
    w.add_context_length(CTX)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    w.add_key_length(HEAD_DIM)
    w.add_value_length(HEAD_DIM)
    w.add_layer_norm_rms_eps(RMS_EPS)
    w.add_rope_freq_base(ROPE_BASE)
    w.add_rope_freq_base_swa(ROPE_BASE_SWA)
    w.add_sliding_window(SWA_WINDOW)
    w.add_sliding_window_pattern(is_swa)
    w.add_embedding_length_per_layer_input(N_EMBD_ALTUP)
    w.add_altup_num_inputs(N_ALTUP)
    w.add_altup_active_idx(1)
    w.add_shared_kv_layers(5)
    w.add_final_logit_softcapping(20.0)
    w.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0 if q8 else gguf.LlamaFileType.MOSTLY_F16)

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

    def half(name: str, arr: np.ndarray) -> None:
        w.add_tensor(name, arr.astype(np.float16))

    def matrix(name: str, arr: np.ndarray) -> None:
        if q8:
            kind = gguf.GGMLQuantizationType.Q8_0
            w.add_tensor(name, gguf.quants.quantize(arr, kind), raw_dtype=kind)
        else:
            half(name, arr)

    matrix("token_embd.weight", rnd(N_VOCAB, N_EMBD, scale=0.6))
    ple = N_EMBD_ALTUP * n_layer
    matrix("per_layer_token_embd.weight", rnd(N_VOCAB, ple, scale=0.06))
    half("per_layer_model_proj.weight", rnd(ple, N_EMBD))
    w.add_tensor("per_layer_proj_norm.weight", norm(N_EMBD_ALTUP))
    half("altup_proj.weight", rnd(N_ALTUP - 1, N_EMBD, N_EMBD))
    half("altup_unembd_proj.weight", rnd(N_ALTUP - 1, N_EMBD, N_EMBD))

    for il in range(n_layer):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", norm(N_EMBD))
        # The converter writes K and V of every layer, and the loader asks
        # for them where the graph never reads them.
        matrix(p + "attn_q.weight", rnd(N_HEAD * HEAD_DIM, N_EMBD))
        matrix(p + "attn_k.weight", rnd(N_HEAD_KV * HEAD_DIM, N_EMBD))
        matrix(p + "attn_v.weight", rnd(N_HEAD_KV * HEAD_DIM, N_EMBD))
        matrix(p + "attn_output.weight", rnd(N_EMBD, N_HEAD * HEAD_DIM))
        # Small, as the scores are not divided: a softmax that peaked on one
        # key would hide which keys the window let in.
        w.add_tensor(p + "attn_q_norm.weight", norm(HEAD_DIM, 0.3))
        w.add_tensor(p + "attn_k_norm.weight", norm(HEAD_DIM, 0.6))
        w.add_tensor(p + "post_attention_norm.weight", norm(N_EMBD, BRANCH))
        w.add_tensor(p + "ffn_norm.weight", norm(N_EMBD))
        matrix(p + "ffn_gate.weight", rnd(N_FF, N_EMBD))
        matrix(p + "ffn_up.weight", rnd(N_FF, N_EMBD))
        matrix(p + "ffn_down.weight", rnd(N_EMBD, N_FF))
        w.add_tensor(p + "post_ffw_norm.weight", norm(N_EMBD, BRANCH))
        matrix(p + "inp_gate.weight", rnd(N_EMBD_ALTUP, N_EMBD))
        matrix(p + "proj.weight", rnd(N_EMBD, N_EMBD_ALTUP))
        w.add_tensor(p + "post_norm.weight", norm(N_EMBD, BRANCH))
        w.add_tensor(p + "altup_correct_coef.weight", rnd(N_ALTUP, N_ALTUP, scale=MIX))
        w.add_tensor(p + "altup_correct_scale.weight", norm(N_EMBD))
        w.add_tensor(p + "altup_predict_coef.weight", rnd(N_ALTUP * N_ALTUP, N_ALTUP, scale=MIX))
        half(p + "altup_router.weight", rnd(N_ALTUP, N_EMBD, scale=4.0))
        w.add_tensor(p + "altup_router_norm.weight", norm(N_EMBD))
        half(p + "laurel_l.weight", rnd(LAUREL_RANK, N_EMBD))
        half(p + "laurel_r.weight", rnd(N_EMBD, LAUREL_RANK))
        w.add_tensor(p + "laurel_post_norm.weight", norm(N_EMBD, BRANCH))

    w.add_tensor("output_norm.weight", norm(N_EMBD))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] not in SEED):
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    main(*sys.argv[1:])
