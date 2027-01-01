#!/usr/bin/env python3
"""Generate the tiny synthetic `gemma4` GGUF that holds frink's
dedicated Gemma-4 engine to libllama across the sliding window (#634).

Gemma-4 runs on `frink_models::gemma4_engine`, not the generic decoder,
and until this file no libllama answer covered it below a real
checkpoint. A real checkpoint cannot arbitrate a long prompt: on
Gemma-4-E2B Q4_K_M a 1343-token prose prompt reads KL 0.12 against
libllama at the pin, while on the same file dequantized to f32 the two
engines agree to 2.8e-6 in prefill and 8.2e-5 over 16 decode steps.
The quantized distance is the 8-bit activation quantizers: an input
an ulp apart (from a different summation order) moves a whole quant
step, and `attention_scale = 1` amplifies each flip layer by layer.
This fixture is f32 throughout, so what it compares is the graph.

What `src/models/gemma4.cpp` reads, and how this fixture makes each
one bind:

  * `sliding_window_pattern`, a per-layer BOOL array (`:6`), and a
    window of 4 (`:16`), narrower than the oracle's six-token prompt,
    so prefill already masks keys and every one of the 32 decode steps
    reads past the window (`is_masked_swa`, STANDARD).
  * `shared_kv_layers` (`:8-11`): the last three layers own no KV and
    read the cache of `n_layer_kv_from_start - (is_swa ? 2 : 1)`
    (`llama-model.cpp`, the `reuse` callback): layers 3 and 4
    (sliding) read layer 1, layer 5 (full) reads layer 2. A reader
    sent to the wrong slot reads a different head width and refuses,
    or the same width and moves the logits.
  * different head widths for sliding and full layers
    (`key_length_swa`, `:19-20`), 8 against 16.
  * `rope_freqs` on the full layers only (`:94-97`, `:210-213`), with
    factors that are not all one, and `rope.freq_base_swa` (`:14`)
    different from `rope.freq_base`.
  * the Q/K RMS norms with weights, V's weightless RMS norm (`:264`),
    and `f_attention_scale = 1` (`:12`).
  * per-layer embeddings (`:59-61`, `:137-139`, `:375-396`): the token's
    `per_layer_token_embd` row, `per_layer_model_proj`, its norm, and
    each layer's `inp_gate` / `proj` / `post_norm`.
  * `layer_output_scale` (`:400-403`) and `final_logit_softcapping`.

`--no-full-attn-v` leaves `attn_v` out of the full layer that owns a
cache (layer 2), which `load_arch_tensors` allows (`TENSOR_NOT_REQUIRED`)
and the graph then reads K's projection as V, ahead of K's norm and
RoPE (`Vcur = Kcur`, `:253-255`). The host body used K after both.

Every head width is also the RoPE width (`rope.dimension_count` and
`_swa`), unless `--rope-dim N` is given (#635). It writes
`rope.dimension_count = N` and NO `_swa` key, so llama.cpp rotates the
first N channels of every head: `n_rot_full = N`, and `n_rot_swa`
defaults to `n_rot_full` (`llama-model.cpp`, `load_hparams`), not to
the sliding head width. At N = 4 the full layers rotate 4 of 16 and the
sliding ones 4 of 8, so a body that rotates whole heads, defaults the
sliding width to its head, or reads the wrong `rope_freqs` bands (ggml
reads the first N/2) moves the logits.

`--kv-heads-full N` gives the full layers N K/V heads and the sliding
ones their 1, as an array in `attention.head_count_kv`: what the
converter writes for a checkpoint with `num_global_key_value_heads`.

`--wide` is 64 wide with heads of 64 and 32, a feed-forward of 128 and 32
values a layer in the per-layer embedding (#1192). ggml-metal has flash
attention for listed head sizes only, 32 the least, and multiplies a matrix
under 32 columns a row at a time. On the other files libllama turns flash
attention off and multiplies the attention out, on the GPU; on this one it
runs its flash kernel. `--q8` is that file with
what a quantized release quantizes in Q8_0; the per-layer embedding's own
matrices stay F32, as Gemma 4 E2B's are. Both take contexts of 1024, so that a
prompt can pass one ubatch. `--seed N` replaces the weights' seed.

How the seeds of those two are chosen, written before libllama ran on any of
them but the first: file seeds 0x6E4A4, 1, 2 .. 8, and for each the prompts of
`aperiodic_prompt` in `tools/oracle/goldens.py` from seeds 1 .. 8. The first
pair is taken on which libllama's own Metal keeps all 32 tokens for 64 copies
with the last bit of every F32 weight moved, with tensor units and without, at
12, 20, 40, 40 in batches of 20, and 600 tokens. One file seed serves both
files; the prompt is chosen for each. The Q8_0 file's copies are made from its
twin with the same values stored as F32, since an F32's last bit is what can
be moved, and the twin's own answer is compared with the file's. Frink had run
on the files of seed 0x6E4A4, with 64 positions, before this was written.
`--wide --no-full-attn-v` (#1198) has its seeds by the same rule, over the same
file seeds, prompts and lengths, and Frink had not run on any such file.

`--no-rope-freqs` leaves `rope_freqs.weight` out. `:73,101-104` create
it with flag `0` on the first full-attention layer (layer 2 here), so
libllama refuses the file (`check_tensor_dims`); frink loaded it and
rotated the full layers by no factors before #729.

Weights are pseudo-random from a fixed seed so the file is byte-stable.

Usage:
    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_gemma4_fixture.py OUT.gguf [--no-full-attn-v] [--rope-dim N] \\
        [--no-rope-freqs] [--kv-heads-full N] [--wide | --q8] [--seed N]
"""

import sys

import numpy as np

import gguf

ARCH = "gemma4"

N_EMBD = 32
N_HEAD = 2
N_HEAD_KV = 1
HEAD_DIM_FULL = 16
HEAD_DIM_SWA = 8
N_FF = 48
N_VOCAB = 48
N_EMBD_PER_LAYER = 4
CTX = 64
CTX_WIDE = 1024
SEED = 0x6E4A4
SWA_WINDOW = 4
ROPE_BASE = 1_000_000.0
ROPE_BASE_SWA = 10_000.0
RMS_EPS = 1e-6
SOFTCAP = 30.0

# sliding, sliding, full, twice; the last three share KV.
IS_SWA = [True, True, False, True, True, False]
SHARED_KV_LAYERS = 3


def main(
    out_path: str,
    no_full_attn_v: bool = False,
    rope_dim: int | None = None,
    rope_freqs: bool = True,
    kv_heads_full: int | None = None,
    widths: str | None = None,
    seed: int = SEED,
) -> None:
    q8 = widths == "--q8"
    n_embd, head_full, head_swa, n_ff, n_pl = (
        (64, 64, 32, 128, 32)
        if widths
        else (N_EMBD, HEAD_DIM_FULL, HEAD_DIM_SWA, N_FF, N_EMBD_PER_LAYER)
    )
    n_layer = len(IS_SWA)
    n_kv_from_start = n_layer - SHARED_KV_LAYERS
    rng = np.random.default_rng(seed)
    kv_heads = [N_HEAD_KV if s else kv_heads_full or N_HEAD_KV for s in IS_SWA]

    def rnd(*shape: int, scale: float = 0.25) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def norm(n: int, centre: float = 1.0) -> np.ndarray:
        return (centre + rng.standard_normal(n) * 0.1).astype(np.float32)

    w = gguf.GGUFWriter(out_path, ARCH)
    w.add_name("frink-gemma4-fixture")
    w.add_block_count(n_layer)
    w.add_context_length(CTX_WIDE if widths else CTX)
    w.add_embedding_length(n_embd)
    w.add_feed_forward_length(n_ff)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(kv_heads if kv_heads_full else N_HEAD_KV)
    w.add_key_length(head_full)
    w.add_value_length(head_full)
    w.add_key_length_swa(head_swa)
    w.add_value_length_swa(head_swa)
    if rope_dim is None:
        w.add_rope_dimension_count(head_full)
        w.add_uint32(f"{ARCH}.rope.dimension_count_swa", head_swa)
    else:
        w.add_rope_dimension_count(rope_dim)
    w.add_layer_norm_rms_eps(RMS_EPS)
    w.add_rope_freq_base(ROPE_BASE)
    w.add_rope_freq_base_swa(ROPE_BASE_SWA)
    w.add_sliding_window(SWA_WINDOW)
    w.add_sliding_window_pattern(IS_SWA)
    w.add_shared_kv_layers(SHARED_KV_LAYERS)
    w.add_embedding_length_per_layer_input(n_pl)
    w.add_final_logit_softcapping(SOFTCAP)
    w.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0 if q8 else gguf.LlamaFileType.ALL_F32)

    def matrix(name: str, arr: np.ndarray) -> None:
        if q8:
            kind = gguf.GGMLQuantizationType.Q8_0
            w.add_tensor(name, gguf.quants.quantize(arr, kind), raw_dtype=kind)
        else:
            w.add_tensor(name, arr)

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

    matrix("token_embd.weight", rnd(N_VOCAB, n_embd))
    ple = n_pl * n_layer
    w.add_tensor("per_layer_token_embd.weight", rnd(N_VOCAB, ple))
    w.add_tensor("per_layer_model_proj.weight", rnd(ple, n_embd))
    w.add_tensor("per_layer_proj_norm.weight", norm(n_pl))
    # Half the bands rotate at their own rate and half three times
    # slower: a body that drops the factors, or hands them to a sliding
    # layer, rotates differently.
    if rope_freqs:
        w.add_tensor(
            "rope_freqs.weight",
            np.array(
                [1.0 if i % 2 == 0 else 3.0 for i in range(head_full // 2)], dtype=np.float32
            ),
        )

    for il in range(n_layer):
        p = f"blk.{il}."
        hd = head_swa if IS_SWA[il] else head_full
        w.add_tensor(p + "attn_norm.weight", norm(n_embd))
        matrix(p + "attn_q.weight", rnd(N_HEAD * hd, n_embd))
        # Small Q norm: with `attention_scale = 1` a unit-RMS Q.K scores
        # ~sqrt(head_dim), and a softmax that peaked on one key would
        # hide which keys the window let in.
        w.add_tensor(p + "attn_q_norm.weight", norm(hd, 0.3))
        if il < n_kv_from_start:
            matrix(p + "attn_k.weight", rnd(kv_heads[il] * hd, n_embd))
            if not (no_full_attn_v and not IS_SWA[il]):
                matrix(p + "attn_v.weight", rnd(kv_heads[il] * hd, n_embd))
            w.add_tensor(p + "attn_k_norm.weight", norm(hd, 0.6))
        matrix(p + "attn_output.weight", rnd(n_embd, N_HEAD * hd))
        w.add_tensor(p + "post_attention_norm.weight", norm(n_embd))
        w.add_tensor(p + "ffn_norm.weight", norm(n_embd))
        matrix(p + "ffn_gate.weight", rnd(n_ff, n_embd))
        matrix(p + "ffn_up.weight", rnd(n_ff, n_embd))
        matrix(p + "ffn_down.weight", rnd(n_embd, n_ff))
        w.add_tensor(p + "post_ffw_norm.weight", norm(n_embd))
        w.add_tensor(p + "inp_gate.weight", rnd(n_pl, n_embd))
        w.add_tensor(p + "proj.weight", rnd(n_embd, n_pl))
        w.add_tensor(p + "post_norm.weight", norm(n_embd))
        w.add_tensor(p + "layer_output_scale.weight", np.array([0.6 + 0.05 * il], dtype=np.float32))

    w.add_tensor("output_norm.weight", norm(n_embd))
    matrix("output.weight", rnd(N_VOCAB, n_embd))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


def parse(argv: list[str]) -> tuple[bool, int | None, bool, int | None, str | None, int]:
    no_full_attn_v = False
    rope_dim = None
    rope_freqs = True
    kv_heads_full = None
    widths = None
    seed = SEED
    i = 0
    while i < len(argv):
        if argv[i] == "--no-full-attn-v":
            no_full_attn_v = True
            i += 1
        elif argv[i] == "--rope-dim" and i + 1 < len(argv):
            rope_dim = int(argv[i + 1])
            i += 2
        elif argv[i] == "--kv-heads-full" and i + 1 < len(argv):
            kv_heads_full = int(argv[i + 1])
            i += 2
        elif argv[i] == "--no-rope-freqs":
            rope_freqs = False
            i += 1
        elif argv[i] in ("--wide", "--q8"):
            widths = argv[i]
            i += 1
        elif argv[i] == "--seed" and i + 1 < len(argv):
            seed = int(argv[i + 1], 0)
            i += 2
        else:
            raise ValueError(argv[i])
    return no_full_attn_v, rope_dim, rope_freqs, kv_heads_full, widths, seed


if __name__ == "__main__":
    try:
        if len(sys.argv) < 2:
            raise ValueError("no output path")
        flags = parse(sys.argv[2:])
    except ValueError:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    main(sys.argv[1], *flags)
