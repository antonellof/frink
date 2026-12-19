#!/usr/bin/env python3
"""Generate the tiny synthetic Pixtral vision fixtures: a Pixtral mmproj
(`clip.projector_type = pixtral`) in Mistral Small 3.1's shape and in
Pixtral 12B's, and the `mistral3` and `llama` text models mtmd pairs
them with (docs/plans/multimodal.md, step 7).

    PYTHONPATH=/path/to/llama.cpp/gguf-py python3 scripts/make_pixtral_mmproj_fixture.py OUT.gguf
    ... OUT.gguf --f16          # the same tower as `--outtype f16` writes it
    ... OUT.gguf --no-merger    # Pixtral 12B's shape: no patch merger
    ... OUT.gguf --text         # the mistral3 text model (Mistral Small 3.1)
    ... OUT.gguf --text-llama   # the llama text model (Pixtral 12B)

The images are the Qwen fixtures' (`fixtures/mmproj_images/*.ppm`,
`scripts/make_qwen2vl_mmproj_fixture.py --images`), none of them square.

What the mmproj has, read off `tools/mtmd/models/pixtral.cpp`,
`mtmd-graph.cpp` (`build_inp`, `build_vit`, `build_rope_2d`),
`mtmd-model.cpp` (`load_hparams`, `load_tensors`), `mtmd-image.cpp`
(`mtmd_image_preprocessor_dyn_size`) and `conversion/llava.py`
(`LlavaVisionModel`) at the pin:

  * one patch kernel `v.patch_embd.weight`, no bias, the patches in
    raster order, and no position table (the 2D RoPE is the position);
  * Pixtral blocks: RMS norms with a weight, split Q/K/V and `attn_out`
    without biases, the SiLU-gated FFN (`clip.use_silu`, the converter's
    answer to `hidden_act = silu`), a `v.pre_ln` RMS norm, no
    `v.post_ln`; every Q and K turned by the 2D RoPE, the patch row on
    the first half of each head and the column on the second at the odd
    frequencies;
  * Mistral Small 3.1's patch merger (default): `clip.vision.
    spatial_merge_size = 2`, `mm.input_norm.weight` (an RMS norm) and
    `mm.patch_merger.weight` over each 2x2 window's patches, channel
    major; then `mm.1`, GELU, `mm.2` without biases (the converter
    writes what the checkpoint has: Mistral Small's projector has none,
    Pixtral 12B's has both);
  * `v.token_embd.img_break`, the text model's `[IMG_BREAK]` row, put
    after every row of merged tokens but the last.

What makes the candidate forms differ:

  * mean and std differ per channel, so a swapped mean and std, or
    swapped channels, moves every pixel;
  * the preprocessor sizes each image to a multiple of `patch * merge`
    (10) with `std::round` (105x68 is 110x70, where Qwen's half to even
    gives 100x70) within `[8, 1024]` tokens, then letterboxes the image
    into that box with the bicubic filter (`PAD_CEIL`, the default the
    Pixtral arm leaves): 31x19 into 40x30 is a 40x25 image two rows
    down, so a stretch to the box gives other pixels;
  * no image is square and the head is 16 wide, so the 2D RoPE's row
    and column, its pair layout (adjacent pairs, two NORM ropes) and its
    interleaved frequencies each move the answer;
  * the merger's windows are 2x2 over grids of 8x6, 22x14 and 8x20
    patches, so a patch-major unfold or a column-major window moves it,
    and the `[IMG_BREAK]` rows sit between merged rows of 4, 11 and 4;
  * a patch of 5 makes the im2col row 75 long: not a multiple of 32 (the
    Metal GEMM's K block), nor of 8, where an F16 patch kernel takes
    ARM's FP16 `tinyBLAS` and the golden is one ISA's answer only.

The merger and the projector's weights keep their gain near 1 (step 3:
the GELU's f16 table turns a large input's spread into a large output
spread).

The text models have two layers, GQA (four query heads, two KV heads),
NORM RoPE at a low base so a position off by a few rows turns every
band, and vocabularies holding `[IMG_BREAK]` and `[IMG_END]` (libmtmd
puts `[IMG_END]` after a Pixtral image, and nothing before it). `llama`
and `mistral3` differ by name here, as a `mistral3` file with no
temperature or YaRN key is a `llama` file.

Weights are pseudo-random from fixed seeds so every file is
byte-stable. The goldens are libmtmd's answer
(tools/oracle/mtmd_embd.cpp and mtmd_decode.cpp via
tools/oracle/goldens.tsv), never this script's.
"""

import sys

import numpy as np

import gguf

PATCH = 5
MERGE = 2
# Only the warmup reads it for Pixtral: the preprocessor sizes each image.
IMAGE_SIZE = 64
N_EMBD = 32
N_HEAD = 2
N_FF = 48
N_LAYER = 2
EPS = 1e-5
# The vision blocks' Q and K: softer than Gemma's 0.8, whose sharp attention
# amplified the Metal encoder's half rounding past its bound on the tall image.
VISION_QK_SCALE = 0.5
# The text model's width: what `mm.2` writes.
N_EMBD_TEXT = 24
IMAGE_MEAN = [0.48, 0.46, 0.41]
IMAGE_STD = [0.27, 0.26, 0.28]

TEXT_VOCAB = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[IMG]", "[IMG_BREAK]", "[IMG_END]"]
N_VOCAB = 48


def rng_for(seed):
    rng = np.random.default_rng(seed)

    def rnd(*shape, scale=0.25):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    return rnd


def write_mmproj(out_path, f16=False, merger=True):
    """`f16` stores every 2-D weight F16 as `--outtype f16` does, the
    patch kernel and the patch merger included
    (`MmprojModel.tensor_force_quant` pins those two to F16 under
    `--outtype f16` and F32 otherwise). 1-D tensors are F32 always."""
    rnd = rng_for(0x9147 if merger else 0x9148)
    w = gguf.GGUFWriter(out_path, "clip")
    w.add_type(gguf.GGUFType.MMPROJ)
    w.add_name("frink-pixtral-mmproj-fixture")
    w.add_file_type(gguf.LlamaFileType.MOSTLY_F16 if f16 else gguf.LlamaFileType.ALL_F32)
    w.add_clip_has_vision_encoder(True)
    w.add_clip_projector_type("pixtral")
    w.add_vision_projection_dim(N_EMBD_TEXT)
    w.add_vision_image_size(IMAGE_SIZE)
    w.add_vision_patch_size(PATCH)
    w.add_vision_embedding_length(N_EMBD)
    w.add_vision_feed_forward_length(N_FF)
    w.add_vision_block_count(N_LAYER)
    w.add_vision_head_count(N_HEAD)
    w.add_vision_attention_layernorm_eps(EPS)
    w.add_vision_image_mean(IMAGE_MEAN)
    w.add_vision_image_std(IMAGE_STD)
    # What `LlavaVisionModel.set_gguf_parameters` writes for Pixtral.
    w.add_vision_use_silu(True)
    if merger:
        w.add_vision_spatial_merge_size(MERGE)

    def mat(name, data):
        w.add_tensor(name, data.astype(np.float16) if f16 else data)

    def vec(name, data):
        w.add_tensor(name, data)

    def norm_w(n):
        return (1.0 + rnd(n, scale=0.4)).astype(np.float32)

    # [c_out, c_in, kh, kw]: ggml's conv kernel ne = [kw, kh, c_in, c_out].
    mat("v.patch_embd.weight", rnd(N_EMBD, 3, PATCH, PATCH, scale=0.5))
    vec("v.pre_ln.weight", norm_w(N_EMBD))
    for il in range(N_LAYER):
        p = f"v.blk.{il}."
        vec(p + "ln1.weight", norm_w(N_EMBD))
        mat(p + "attn_q.weight", rnd(N_EMBD, N_EMBD, scale=VISION_QK_SCALE))
        mat(p + "attn_k.weight", rnd(N_EMBD, N_EMBD, scale=VISION_QK_SCALE))
        mat(p + "attn_v.weight", rnd(N_EMBD, N_EMBD))
        mat(p + "attn_out.weight", rnd(N_EMBD, N_EMBD))
        vec(p + "ln2.weight", norm_w(N_EMBD))
        mat(p + "ffn_gate.weight", rnd(N_FF, N_EMBD))
        mat(p + "ffn_up.weight", rnd(N_FF, N_EMBD))
        mat(p + "ffn_down.weight", rnd(N_EMBD, N_FF))
    mm_in = N_EMBD
    if merger:
        vec("mm.input_norm.weight", norm_w(N_EMBD))
        # HF's `merging_layer` is [n_embd, n_embd * merge^2] (out, in).
        mat("mm.patch_merger.weight",
            rnd(N_EMBD, N_EMBD * MERGE * MERGE, scale=1.0 / np.sqrt(N_EMBD * MERGE * MERGE)))
    # `LlavaMultiModalProjector`: linear_1 [text, vision], linear_2 [text, text].
    # Without the merger's RMS norm the blocks' rows reach `mm.1` at their
    # own scale, larger than a normed row: half the gain keeps the rows
    # near the merged tower's.
    mat("mm.1.weight", rnd(N_EMBD_TEXT, mm_in, scale=0.18 if merger else 0.09))
    mat("mm.2.weight", rnd(N_EMBD_TEXT, N_EMBD_TEXT, scale=0.2))
    if not merger:
        vec("mm.1.bias", rnd(N_EMBD_TEXT, scale=0.2))
        vec("mm.2.bias", rnd(N_EMBD_TEXT, scale=0.2))
    vec("v.token_embd.img_break", rnd(N_EMBD_TEXT, scale=0.5))
    finish(w, out_path)


# The head's scale is the other fixtures' (the Metal decode bounds are
# absolute). Q and K are small: at 0.4 the attention was sharp enough that
# the Metal encoder's rounding moved a logit by most of one. The seeds were
# searched so that no step of any decode golden has its top two logits
# within 0.05 of each other, three times the Metal encoder's worst move.
OUTPUT_SCALE = 0.25
QK_SCALE = 0.1
TEXT_SEEDS = {"mistral3": 0x91A0, "llama": 0x915B}


def write_text(out_path, arch, owner="pixtral", seed=None, vocab=TEXT_VOCAB, plain=(),
               n_embd=N_EMBD_TEXT, head_dim=None, n_ctx=256):
    """`mistral3` or `llama` as `conversion/llama.py` writes them: NORM
    RoPE, GQA, SwiGLU, an untied output head; or `qwen2` as
    `conversion/qwen.py` does, the same with Q/K/V biases, or `qwen3`,
    with none and a norm on each head's Q and K. `vocab` is the special
    entries, control tokens but for the `plain` ones (another projector's
    fixture script passes its own). `head_dim` is written out when it is
    not the width over the heads. A wider model's matrices are drawn smaller,
    for the gain the default width has."""
    rnd = rng_for(TEXT_SEEDS[arch] if seed is None else seed)
    n_head, n_head_kv = 4, 2
    own_head_dim = head_dim is not None
    head_dim = head_dim or n_embd // n_head
    n_ff = 40
    gain = float(np.sqrt(N_EMBD_TEXT / n_embd))
    n_layer = 2
    w = gguf.GGUFWriter(out_path, arch)
    w.add_name(f"frink-{owner}-{arch}-text-fixture")
    w.add_block_count(n_layer)
    w.add_context_length(n_ctx)
    w.add_embedding_length(n_embd)
    w.add_feed_forward_length(n_ff)
    w.add_head_count(n_head)
    w.add_head_count_kv(n_head_kv)
    w.add_rope_dimension_count(head_dim)
    if own_head_dim:
        w.add_key_length(head_dim)
        w.add_value_length(head_dim)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_rope_freq_base(100.0 if arch == "mistral3" else 300.0)
    w.add_file_type(gguf.LlamaFileType.ALL_F32)
    add_vocab(w, vocab, plain)

    def norm_w(n):
        return (1.0 + rnd(n)).astype(np.float32)

    w.add_tensor("token_embd.weight", rnd(N_VOCAB, n_embd))
    for il in range(n_layer):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", norm_w(n_embd))
        w.add_tensor(p + "attn_q.weight", rnd(n_head * head_dim, n_embd, scale=QK_SCALE * gain))
        w.add_tensor(p + "attn_k.weight", rnd(n_head_kv * head_dim, n_embd, scale=QK_SCALE * gain))
        w.add_tensor(p + "attn_v.weight", rnd(n_head_kv * head_dim, n_embd, scale=0.25 * gain))
        if arch == "qwen2":
            w.add_tensor(p + "attn_q.bias", rnd(n_head * head_dim))
            w.add_tensor(p + "attn_k.bias", rnd(n_head_kv * head_dim))
            w.add_tensor(p + "attn_v.bias", rnd(n_head_kv * head_dim))
        if arch == "qwen3":
            w.add_tensor(p + "attn_q_norm.weight", norm_w(head_dim))
            w.add_tensor(p + "attn_k_norm.weight", norm_w(head_dim))
        w.add_tensor(p + "attn_output.weight", rnd(n_embd, n_head * head_dim, scale=0.25 * gain))
        w.add_tensor(p + "ffn_norm.weight", norm_w(n_embd))
        w.add_tensor(p + "ffn_gate.weight", rnd(n_ff, n_embd, scale=0.25 * gain))
        w.add_tensor(p + "ffn_up.weight", rnd(n_ff, n_embd, scale=0.25 * gain))
        w.add_tensor(p + "ffn_down.weight", rnd(n_embd, n_ff, scale=0.25 * gain))
    w.add_tensor("output_norm.weight", norm_w(n_embd))
    w.add_tensor("output.weight", rnd(N_VOCAB, n_embd, scale=OUTPUT_SCALE * gain))
    finish(w, out_path)


def add_vocab(w, vocab, plain):
    tokens = vocab + [f"tok{i}" for i in range(len(vocab), N_VOCAB)]
    w.add_tokenizer_model("llama")
    w.add_token_list(tokens)
    w.add_token_scores([0.0] * N_VOCAB)
    types = [gguf.TokenType.CONTROL if t in vocab and t not in plain else gguf.TokenType.NORMAL
             for t in tokens]
    types[0] = gguf.TokenType.UNKNOWN
    w.add_token_types([int(t) for t in types])
    w.add_unk_token_id(0)
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_add_bos_token(True)
    w.add_add_eos_token(False)


def finish(w, out_path):
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


def main(argv):
    out = argv[0]
    if "--text" in argv:
        write_text(out, "mistral3")
        return
    if "--text-llama" in argv:
        write_text(out, "llama")
        return
    write_mmproj(out, f16="--f16" in argv, merger="--no-merger" not in argv)


if __name__ == "__main__":
    main(sys.argv[1:])
