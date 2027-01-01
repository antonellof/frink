#!/usr/bin/env python3
"""Generate the tiny synthetic Qwen-VL vision fixtures: a Qwen2-VL
mmproj (`clip.projector_type = qwen2vl_merger`), a Qwen2.5-VL one
(`qwen2.5vl_merger`), a Qwen3-VL one (`qwen3vl_merger`), the text
models mtmd pairs them with, and the test images.

    PYTHONPATH=/path/to/llama.cpp/gguf-py python3 scripts/make_qwen2vl_mmproj_fixture.py OUT.gguf [--f16]
    ... OUT.gguf --q8_0                            # the same tower as --outtype q8_0 writes it
    ... OUT.gguf --bf16                            # the same tower as --outtype bf16 writes it
    ... OUT.gguf --bf16 --head64                   # one head of 64, for libmtmd on Metal
    ... OUT.gguf --qwen25vl                        # the Qwen2.5-VL mmproj
    ... OUT.gguf --qwen25vl --head64               # one head of 64, for libmtmd on Metal
    ... OUT.gguf --qwen3vl                         # the Qwen3-VL mmproj
    ... OUT.gguf --qwen3vl --plain                 # the same without deepstack, 32 wide:
                                                   # what the converter writes for Qwen4
    ... OUT.gguf --projector qwen2.5o              # the refused negative fixture
    ... OUT.gguf --text                            # the qwen2vl text model
    ... OUT.gguf --text-qwen3vl                    # the qwen3vl text model
    ... OUT.gguf --text-qwen3vlmoe                 # the qwen3vlmoe text model
    ... OUT.gguf --text-qwen3vlmoe --q8            # the same in Q8_0, 64 wide with 64
                                                   # wide experts, for Metal
    ... OUT.gguf --text --sections 1,2,1,1 --freq-base 100
    ... OUT.gguf --text-qwen3vl --sections 3,1,1,0 --freq-base 100
    ... OUT.gguf --text-qwen3vlmoe --sections 3,1,1,0 --freq-base 100 --no-expert-width
                                                   # text models whose sections put
                                                   # bands on the fourth stream
    ... --images DIR                               # small, large, wide, grid, tall, strip and square .ppm

What the mmproj has, read off `tools/mtmd/models/qwen2vl.cpp`,
`mtmd-model.cpp` (`load_hparams`, `load_tensors`) and
`conversion/qwenvl.py` at the pin (docs/plans/multimodal.md):

  * `v.patch_embd.weight` and `v.patch_embd.weight.1`: the converter
    splits Qwen2-VL's Conv3D (temporal kernel 2) into two Conv2Ds, and
    a still image goes through BOTH (`build_inp_temporal_merge`, one
    frame: conv0(img) + conv1(img)). Two independent kernels, so a
    frink that ran only one is wrong.
  * no `v.patch_embd.bias` (the graph asserts it is absent), no
    `v.pre_ln`, a `v.post_ln` (the merger's `ln_q`), LayerNorm (not
    RMS: that is Qwen2.5-VL) with weights and biases everywhere.
  * split Q/K/V with biases (the converter splits `qkv`), `attn_out`
    with bias, and `ffn_up` / `ffn_down` (fc1 / fc2) with biases; no
    `clip.use_gelu` / `clip.use_silu`, so the block FFN is
    `FFN_GELU_QUICK` (Qwen2-VL's `quick_gelu`).
  * `mm.0` and `mm.2`: the merger MLP over 2x2 merged patches, GELU
    between them.

What makes the candidate forms differ:

  * mean and std are CLIP's (what Qwen2-VL ships), three different
    values per channel each, so swapping mean and std, or channels,
    moves every pixel;
  * the patch grid is not square (8x6 and 14x10 patches), so the 2x2
    merge's permutation is not a transpose of itself and rotating on
    the wrong axis moves the answer;
  * Q and K are drawn wide so the attention is far from uniform, and
    `d_head = 16` gives the vision M-RoPE two sections of two bands:
    y on bands 0-1, x on bands 2-3 (rotating half against half);
  * the small image is below the minimum pixel count (scaled up by
    smart_resize's min branch, Pillow bicubic upsampling), the large
    one above `clip.vision.image_max_pixels` (the max branch,
    Pillow's widened downsampling filter).

The Qwen2.5-VL mmproj (`--qwen25vl`, `write_qwen25vl`) is the same
tower with what `conversion/qwenvl.py` writes for `qwen2_5_vl`:
`clip.use_silu` and `clip.vision.n_wa_pattern`, RMS norms (weights, no
biases), and a gated FFN (`ffn_gate`, `ffn_up`, `ffn_down`, each with a
bias). What makes its features bind:

  * a patch of 14, Qwen2.5-VL's own, so upstream's window (112 pixels,
    `attn_window_size` is never read for 2.5) is 4 merged tokens a side,
    smaller than both images' merged grids: the window permutation is
    not the identity, and windows clipped by the edge are uneven;
  * three layers with `n_wa_pattern = 2`: layers 0 and 2 windowed,
    layer 1 full, so a full layer read as windowed (or the reverse)
    moves the answer;
  * a gate as wide as `up`, drawn independently, so dropping it (an
    ungated SiLU) or swapping it with `up` is seen;
  * RMS weights away from 1 and inputs with a non-zero mean, so a
    LayerNorm in place of RMS norm moves every row.

The Qwen3-VL mmproj (`--qwen3vl`, `write_qwen3vl`) is what
`conversion/qwen3vl.py` writes, read by `tools/mtmd/models/qwen3vl.cpp`:
`clip.use_gelu` (an ungated tanh-GELU block FFN), a fused
`attn_qkv` with its bias, `v.patch_embd.bias`, a learned
`v.position_embd.weight` of `N_POS_SIDE`^2 rows, the merger's norm as
`v.post_ln`, and `v.deepstack.<il>.{norm,fc1,fc2}` for each layer in
`deepstack_visual_indexes`. What makes its features bind:

  * the position table is 10x10 and the images' patch grids are 8x6
    (small.ppm) and 14x10 (large.ppm): the bilinear resize shrinks both
    axes of one and stretches one axis of the other, so neither the
    identity nor the other corner convention gives the same rows, and
    the grids are not square;
  * a patch bias drawn as wide as the weights;
  * three layers with deepstack on 0 and 2, not adjacent, so a feature
    taken one layer off (or before the layer instead of after) moves
    the answer, and so does dropping either merger;
  * the deepstack norms and the final merger read different widths
    (4 * n_embd against n_embd), so swapping them does not even load.

The text model is `qwen2vl` (the arch whose `rope.dimension_sections`
make mtmd use M-RoPE positions) with `n_embd = projection width`, a
vocabulary holding Qwen's vision marker tokens, and random weights.
The image oracle (`tools/oracle/mtmd_embd.cpp`) needs it to tokenize
the markers and to check the width; the decode-with-image step will
run it.

Weights are pseudo-random from fixed seeds so every file is
byte-stable. The goldens are libmtmd's answer
(tools/oracle/mtmd_embd.cpp via tools/oracle/goldens.tsv), never this
script's.
"""

import os
import sys

import numpy as np

import gguf

# Vision tower. A patch of 6 makes the im2col row 3*6*6 = 108 long, not
# a multiple of 8, as Qwen2-VL's 14 (588) is not: ggml then multiplies
# an F16 patch kernel by `ggml_vec_dot_f16_f32` on ARM and by the f32
# `tinyBLAS` on x86, which agree to f32 rounding. With 4 (48), ARM's
# FP16 `tinyBLAS` would accumulate in f16, and a golden from one ISA
# would not be an answer for the other (docs/plans/multimodal.md).
PATCH = 6
N_EMBD = 32
N_HEAD = 2  # d_head 16: four M-RoPE sections of 4 dims (2 bands) each
N_FF = 48
N_LAYER = 2
EPS = 1e-6
MERGE = 2
# The text model's width: mm.2's output.
N_EMBD_TEXT = 24
# Above this many pixels smart_resize scales down (KEY_IMAGE_MAX_PIXELS);
# 40 merged tokens of (6*2)^2 pixels.
MAX_PIXELS = 40 * (PATCH * MERGE) ** 2

# CLIP's mean and std (Qwen2-VL's preprocessor_config.json).
IMAGE_MEAN = [0.48145466, 0.4578275, 0.40821073]
IMAGE_STD = [0.26862954, 0.26130258, 0.27577711]

TEXT_VOCAB = ["<unk>", "<s>", "</s>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>"]
N_VOCAB = 48


def rng_for(seed):
    rng = np.random.default_rng(seed)

    def rnd(*shape, scale=0.25):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    return rnd


# What `convert_hf_to_gguf.py --outtype` writes for each type it is
# given, read off `conversion/base.py` at the pin: the file type, and
# the type a 2-D weight is stored in.
FTYPES = {
    "f32": (gguf.LlamaFileType.ALL_F32, gguf.GGMLQuantizationType.F32),
    "f16": (gguf.LlamaFileType.MOSTLY_F16, gguf.GGMLQuantizationType.F16),
    "q8_0": (gguf.LlamaFileType.MOSTLY_Q8_0, gguf.GGMLQuantizationType.Q8_0),
    "bf16": (gguf.LlamaFileType.MOSTLY_BF16, gguf.GGMLQuantizationType.BF16),
}


def write_mmproj(out_path, projector, ftype="f32", n_embd=N_EMBD, n_head=N_HEAD):
    """The Qwen2-VL tower in `ftype`. The weights are drawn the same
    for every type (one seed, one order), so the F16, Q8_0 and BF16
    files are the F32 one stored as the converter stores it:

      * 1-D tensors stay F32 (`n_dims <= 1`);
      * the patch kernels are F16 under F16 and F32 under every other
        type (`MmprojModel.tensor_force_quant`: im2col cannot take a
        Q8_0 or BF16 kernel);
      * a weight Q8_0 cannot hold (a row of 48, not whole 32-wide
        blocks: `ffn_down`) falls back to F16 (`gguf.QuantError`), so
        the Q8_0 file has F32, F16 and Q8_0 tensors, as a real one
        with such a width does.

    `--head64` is one head of 64, a width ggml-metal has a flash attention
    kernel for, as it has for the real towers' 72 and 80 and not for 16. Its
    matrices are drawn narrower by the root of their longer rows, so that the
    activations keep their size.
    """
    rnd = rng_for(0x51C0)
    file_type, weight_type = FTYPES[ftype]
    w = gguf.GGUFWriter(out_path, "clip")
    w.add_type(gguf.GGUFType.MMPROJ)
    w.add_name("frink-qwen2vl-mmproj-fixture")
    w.add_file_type(file_type)
    w.add_clip_has_vision_encoder(True)
    w.add_clip_projector_type(projector)
    w.add_vision_projection_dim(N_EMBD_TEXT)
    w.add_vision_image_size(PATCH * 8)
    w.add_vision_patch_size(PATCH)
    w.add_vision_embedding_length(n_embd)
    w.add_vision_feed_forward_length(N_FF)
    w.add_vision_block_count(N_LAYER)
    w.add_vision_head_count(n_head)
    w.add_vision_attention_layernorm_eps(EPS)
    w.add_vision_image_mean(IMAGE_MEAN)
    w.add_vision_image_std(IMAGE_STD)
    w.add_vision_max_pixels(MAX_PIXELS)

    def store(name, data, qtype):
        if qtype == gguf.GGMLQuantizationType.F32:
            w.add_tensor(name, data)
        elif qtype == gguf.GGMLQuantizationType.F16:
            w.add_tensor(name, data.astype(np.float16))
        else:
            try:
                w.add_tensor(name, gguf.quants.quantize(data, qtype), raw_dtype=qtype)
            except gguf.quants.QuantError:
                store(name, data, gguf.GGMLQuantizationType.F16)

    fan_in = (N_EMBD / n_embd) ** 0.5

    def mat(name, data):
        store(name, data if fan_in == 1 else (data * fan_in).astype(np.float32), weight_type)

    def patch(name, data):
        f16 = weight_type == gguf.GGMLQuantizationType.F16
        store(name, data, gguf.GGMLQuantizationType.F16 if f16 else gguf.GGMLQuantizationType.F32)

    def vec(name, data):
        w.add_tensor(name, data)

    # [c_out, c_in, kh, kw]: ggml's conv kernel ne = [kw, kh, c_in, c_out].
    patch("v.patch_embd.weight", rnd(n_embd, 3, PATCH, PATCH, scale=0.5))
    patch("v.patch_embd.weight.1", rnd(n_embd, 3, PATCH, PATCH, scale=0.5))
    for il in range(N_LAYER):
        p = f"v.blk.{il}."
        vec(p + "ln1.weight", (1.0 + rnd(n_embd)).astype(np.float32))
        vec(p + "ln1.bias", rnd(n_embd))
        # Q and K wide: an attention that is nearly uniform cannot see
        # a rotation on the wrong axis.
        mat(p + "attn_q.weight", rnd(n_embd, n_embd, scale=0.8))
        vec(p + "attn_q.bias", rnd(n_embd))
        mat(p + "attn_k.weight", rnd(n_embd, n_embd, scale=0.8))
        vec(p + "attn_k.bias", rnd(n_embd))
        mat(p + "attn_v.weight", rnd(n_embd, n_embd))
        vec(p + "attn_v.bias", rnd(n_embd))
        mat(p + "attn_out.weight", rnd(n_embd, n_embd))
        vec(p + "attn_out.bias", rnd(n_embd))
        vec(p + "ln2.weight", (1.0 + rnd(n_embd)).astype(np.float32))
        vec(p + "ln2.bias", rnd(n_embd))
        mat(p + "ffn_up.weight", rnd(N_FF, n_embd))
        vec(p + "ffn_up.bias", rnd(N_FF))
        mat(p + "ffn_down.weight", rnd(n_embd, N_FF))
        vec(p + "ffn_down.bias", rnd(n_embd))
    vec("v.post_ln.weight", (1.0 + rnd(n_embd)).astype(np.float32))
    vec("v.post_ln.bias", rnd(n_embd))
    hidden = n_embd * MERGE * MERGE
    mat("mm.0.weight", rnd(hidden, hidden))
    vec("mm.0.bias", rnd(hidden))
    mat("mm.2.weight", rnd(N_EMBD_TEXT, hidden))
    vec("mm.2.bias", rnd(N_EMBD_TEXT))
    finish(w, out_path)


# Qwen2.5-VL: the real patch, so the default 112-pixel window is
# 112 / 14 / 2 = 4 merged tokens a side. 3 * 14 * 14 = 588, not a
# multiple of 8, like the Qwen2-VL fixture's 108 (see PATCH).
PATCH_25 = 14
N_LAYER_25 = 3
N_WA_PATTERN = 2


def write_qwen25vl(out_path, n_embd=N_EMBD, n_head=N_HEAD):
    """`--head64` as in [`write_mmproj`]: one head of 64."""
    rnd = rng_for(0x525C)
    w = gguf.GGUFWriter(out_path, "clip")
    w.add_type(gguf.GGUFType.MMPROJ)
    w.add_name("frink-qwen25vl-mmproj-fixture")
    w.add_file_type(gguf.LlamaFileType.ALL_F32)
    w.add_clip_has_vision_encoder(True)
    w.add_clip_projector_type("qwen2.5vl_merger")
    w.add_vision_projection_dim(N_EMBD_TEXT)
    w.add_vision_image_size(PATCH_25 * 8)
    w.add_vision_patch_size(PATCH_25)
    w.add_vision_embedding_length(n_embd)
    w.add_vision_feed_forward_length(N_FF)
    w.add_vision_block_count(N_LAYER_25)
    w.add_vision_head_count(n_head)
    w.add_vision_attention_layernorm_eps(EPS)
    w.add_vision_image_mean(IMAGE_MEAN)
    w.add_vision_image_std(IMAGE_STD)
    # What conversion/qwenvl.py writes for qwen2_5_vl.
    w.add_vision_use_silu(True)
    w.add_vision_n_wa_pattern(N_WA_PATTERN)

    fan_in = (N_EMBD / n_embd) ** 0.5

    def mat(name, data):
        w.add_tensor(name, data if fan_in == 1 else (data * fan_in).astype(np.float32))

    def norm_w(n):
        return (1.0 + rnd(n, scale=0.4)).astype(np.float32)

    w.add_tensor("v.patch_embd.weight", rnd(n_embd, 3, PATCH_25, PATCH_25, scale=0.2))
    w.add_tensor("v.patch_embd.weight.1", rnd(n_embd, 3, PATCH_25, PATCH_25, scale=0.2))
    for il in range(N_LAYER_25):
        p = f"v.blk.{il}."
        w.add_tensor(p + "ln1.weight", norm_w(n_embd))
        mat(p + "attn_q.weight", rnd(n_embd, n_embd, scale=0.8))
        w.add_tensor(p + "attn_q.bias", rnd(n_embd))
        mat(p + "attn_k.weight", rnd(n_embd, n_embd, scale=0.8))
        w.add_tensor(p + "attn_k.bias", rnd(n_embd))
        mat(p + "attn_v.weight", rnd(n_embd, n_embd))
        w.add_tensor(p + "attn_v.bias", rnd(n_embd))
        mat(p + "attn_out.weight", rnd(n_embd, n_embd))
        w.add_tensor(p + "attn_out.bias", rnd(n_embd))
        w.add_tensor(p + "ln2.weight", norm_w(n_embd))
        mat(p + "ffn_gate.weight", rnd(N_FF, n_embd, scale=0.5))
        w.add_tensor(p + "ffn_gate.bias", rnd(N_FF))
        mat(p + "ffn_up.weight", rnd(N_FF, n_embd))
        w.add_tensor(p + "ffn_up.bias", rnd(N_FF))
        mat(p + "ffn_down.weight", rnd(n_embd, N_FF))
        w.add_tensor(p + "ffn_down.bias", rnd(n_embd))
    w.add_tensor("v.post_ln.weight", norm_w(n_embd))
    hidden = n_embd * MERGE * MERGE
    mat("mm.0.weight", rnd(hidden, hidden))
    w.add_tensor("mm.0.bias", rnd(hidden))
    mat("mm.2.weight", rnd(N_EMBD_TEXT, hidden))
    w.add_tensor("mm.2.bias", rnd(N_EMBD_TEXT))
    finish(w, out_path)


# Qwen3-VL: the Qwen2-VL fixture's patch (108-long im2col rows) and
# widths, a 10x10 position table, deepstack on layers 0 and 2 of 3.
N_LAYER_3 = 3
N_POS_SIDE = 10
DEEPSTACK = [0, 2]
MERGER_SCALE = 0.1


# `qwen4exp`'s fixture width (make_qwen4exp_fixture.py).
N_EMBD_QWEN4 = 32


def write_qwen3vl(out_path, deepstack=DEEPSTACK, n_text=N_EMBD_TEXT):
    rnd = rng_for(0x53C3)
    w = gguf.GGUFWriter(out_path, "clip")
    w.add_type(gguf.GGUFType.MMPROJ)
    w.add_name("frink-qwen3vl-mmproj-fixture")
    w.add_file_type(gguf.LlamaFileType.ALL_F32)
    w.add_clip_has_vision_encoder(True)
    w.add_clip_projector_type("qwen3vl_merger")
    w.add_vision_projection_dim(n_text)
    # What the converter computes: sqrt(num_position_embeddings) * patch.
    w.add_vision_image_size(N_POS_SIDE * PATCH)
    w.add_vision_patch_size(PATCH)
    w.add_vision_embedding_length(N_EMBD)
    w.add_vision_feed_forward_length(N_FF)
    w.add_vision_block_count(N_LAYER_3)
    w.add_vision_head_count(N_HEAD)
    w.add_vision_attention_layernorm_eps(EPS)
    w.add_vision_image_mean([0.5, 0.45, 0.4])
    w.add_vision_image_std([0.5, 0.55, 0.6])
    w.add_vision_max_pixels(MAX_PIXELS)
    # What conversion/qwen3vl.py writes.
    w.add_vision_use_gelu(True)
    w.add_vision_spatial_merge_size(MERGE)
    w.add_vision_is_deepstack_layers([il in deepstack for il in range(N_LAYER_3)])

    def norm_w(n):
        return (1.0 + rnd(n, scale=0.4)).astype(np.float32)

    w.add_tensor("v.patch_embd.weight", rnd(N_EMBD, 3, PATCH, PATCH, scale=0.5))
    w.add_tensor("v.patch_embd.weight.1", rnd(N_EMBD, 3, PATCH, PATCH, scale=0.5))
    w.add_tensor("v.patch_embd.bias", rnd(N_EMBD, scale=1.0))
    w.add_tensor("v.position_embd.weight", rnd(N_POS_SIDE * N_POS_SIDE, N_EMBD, scale=1.0))
    for il in range(N_LAYER_3):
        p = f"v.blk.{il}."
        w.add_tensor(p + "ln1.weight", norm_w(N_EMBD))
        w.add_tensor(p + "ln1.bias", rnd(N_EMBD))
        # Q and K rows wide, V as the others: [q; k; v] rows.
        qkv = np.concatenate([rnd(N_EMBD, N_EMBD, scale=0.8), rnd(N_EMBD, N_EMBD, scale=0.8),
                              rnd(N_EMBD, N_EMBD)])
        w.add_tensor(p + "attn_qkv.weight", qkv)
        w.add_tensor(p + "attn_qkv.bias", rnd(3 * N_EMBD))
        w.add_tensor(p + "attn_out.weight", rnd(N_EMBD, N_EMBD))
        w.add_tensor(p + "attn_out.bias", rnd(N_EMBD))
        w.add_tensor(p + "ln2.weight", norm_w(N_EMBD))
        w.add_tensor(p + "ln2.bias", rnd(N_EMBD))
        w.add_tensor(p + "ffn_up.weight", rnd(N_FF, N_EMBD))
        w.add_tensor(p + "ffn_up.bias", rnd(N_FF))
        w.add_tensor(p + "ffn_down.weight", rnd(N_EMBD, N_FF))
        w.add_tensor(p + "ffn_down.bias", rnd(N_EMBD))
    w.add_tensor("v.post_ln.weight", norm_w(N_EMBD))
    w.add_tensor("v.post_ln.bias", rnd(N_EMBD))
    hidden = N_EMBD * MERGE * MERGE
    # The mergers' weights at 0.1, a gain near 1 over their 128 inputs.
    # ggml's GELU rounds its input to f16 on every ISA, so a last-bit
    # split between ggml's arm64 and x86 builds (each of which frink
    # follows) can flip a GELU input by one f16 step. At rnd's 0.25 each
    # merger layer gained about 2.8, and those flips moved large.ppm's
    # embeddings by 1.04e-2 between the two builds' libmtmd
    # (docs/plans/multimodal.md, step 3).
    w.add_tensor("mm.0.weight", rnd(hidden, hidden, scale=MERGER_SCALE))
    w.add_tensor("mm.0.bias", rnd(hidden))
    w.add_tensor("mm.2.weight", rnd(n_text, hidden, scale=MERGER_SCALE))
    w.add_tensor("mm.2.bias", rnd(n_text))
    for il in deepstack:
        p = f"v.deepstack.{il}."
        w.add_tensor(p + "norm.weight", norm_w(hidden))
        w.add_tensor(p + "norm.bias", rnd(hidden))
        w.add_tensor(p + "fc1.weight", rnd(hidden, hidden, scale=MERGER_SCALE))
        w.add_tensor(p + "fc1.bias", rnd(hidden))
        w.add_tensor(p + "fc2.weight", rnd(n_text, hidden, scale=MERGER_SCALE))
        w.add_tensor(p + "fc2.bias", rnd(n_text))
    finish(w, out_path)


# The text models' rotation, unless `--sections` / `--freq-base` say
# otherwise. [2, 2, 2, 0] over 6 bands leaves no band on the fourth
# (`e`) position stream in either mode, so on text positions both are
# NEOX band for band. The `_sections` fixtures pick sections that do
# put a band there (docs/plans/multimodal.md, "Step 4a as landed"):
#   qwen2vl [1, 2, 1, 1], MROPE: sectors k % 5 are t h h w e, band 5
#     wraps to t, so band 4 stays at position 0 (the IMROPE rule would
#     leave band 3 there instead, and plain NEOX none);
#   qwen3vl [3, 1, 1, 0], IMROPE: sectors t h w t e, band 5 wraps to
#     t, so band 4 stays at 0 (the MROPE rule would leave none), the
#     shape of the real [24, 20, 20, 0] whose sectors 61 and 62 fall
#     past 3 * 20.
# A base of 100 turns those middle bands far enough over a few
# positions that a band left at 0 moves the logits.
TEXT_SECTIONS = [2, 2, 2, 0]
TEXT_FREQ_BASE = 10000.0


# `qwen3vlmoe`'s experts: five, two a token, narrower than
# `feed_forward_length` says (40), so an expert sized by either that or its
# default, 40 / 2 = 20, does not load where the file gives a width.
N_EXPERT = 5
N_EXPERT_USED = 2
N_FF_EXP = 28
# Weights that do not blow up a small difference in an image's rows. With a
# router at 1.0 and experts at `rnd`'s 0.25, the Metal encoder's own
# rounding (tests/mmproj_metal_graphs.rs) moved the logits by 0.043.
ROUTER_SCALE = 0.5
EXPERT_SCALE = 0.15


def write_qwen3vl_text(out_path, sections=TEXT_SECTIONS, freq_base=TEXT_FREQ_BASE,
                       moe=False, q8=False, expert_width=True):
    """`qwen3vl`: `n_deepstack_layers` makes `llama_model_n_embd_inp`
    `n_embd * (1 + 2)`, the width mtmd checks the mmproj's rows
    against (the main merger's 24 and one 24 per deepstack layer).

    Three layers, one more than the deepstack layers: the graph adds
    deepstack slice `il + 1` after layer `il`, and after the last layer
    the rows are already reduced to the output ids, so libllama asserts
    `ggml_can_repeat` in `llm_build_qwen3vl` when every layer, the last
    included, takes a deepstack add.

    `moe` writes `qwen3vlmoe`: the same model with `N_EXPERT` routed
    experts for the FFN. `expert_width=False` leaves
    `expert_feed_forward_length` out, which makes an expert
    `feed_forward_length / expert_used_count` wide."""
    # The experts' seed: one whose greedy answers, through text and through
    # images, have no two top logits a build's rounding could swap.
    rnd = rng_for(482 if moe else 0x7E53)
    arch = "qwen3vlmoe" if moe else "qwen3vl"
    n_embd = 64 if q8 else N_EMBD_TEXT
    n_head = 2
    head_dim = n_embd // n_head
    n_ff = 40
    n_ff_exp = 64 if q8 else N_FF_EXP if expert_width else n_ff // N_EXPERT_USED
    w = gguf.GGUFWriter(out_path, arch)
    w.add_name(f"frink-{arch}-text-fixture")

    def mat(name, data):
        """A weight, in Q8_0 with `q8`."""
        if q8:
            kind = gguf.GGMLQuantizationType.Q8_0
            w.add_tensor(name, gguf.quants.quantize(data, kind), raw_dtype=kind)
        else:
            w.add_tensor(name, data)

    n_layer = len(DEEPSTACK) + 1
    w.add_block_count(n_layer)
    w.add_context_length(256)
    w.add_embedding_length(n_embd)
    w.add_feed_forward_length(n_ff)
    w.add_head_count(n_head)
    w.add_head_count_kv(n_head)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_freq_base(freq_base)
    w.add_rope_dimension_sections(sections)
    w.add_uint32(f"{arch}.n_deepstack_layers", len(DEEPSTACK))
    if moe:
        w.add_expert_count(N_EXPERT)
        w.add_expert_used_count(N_EXPERT_USED)
        if expert_width:
            w.add_expert_feed_forward_length(n_ff_exp)
    w.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0 if q8 else gguf.LlamaFileType.ALL_F32)
    add_vocab(w)

    w.add_tensor("token_embd.weight", rnd(N_VOCAB, n_embd))
    for il in range(n_layer):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", (1.0 + rnd(n_embd)).astype(np.float32))
        for m in ("q", "k", "v"):
            mat(p + f"attn_{m}.weight", rnd(n_embd, n_embd))
        w.add_tensor(p + "attn_q_norm.weight", (1.0 + rnd(head_dim)).astype(np.float32))
        w.add_tensor(p + "attn_k_norm.weight", (1.0 + rnd(head_dim)).astype(np.float32))
        mat(p + "attn_output.weight", rnd(n_embd, n_embd))
        w.add_tensor(p + "ffn_norm.weight", (1.0 + rnd(n_embd)).astype(np.float32))
        if moe:
            # The router wide, so the two chosen experts are far apart.
            w.add_tensor(p + "ffn_gate_inp.weight", rnd(N_EXPERT, n_embd, scale=ROUTER_SCALE))
            mat(p + "ffn_gate_exps.weight", rnd(N_EXPERT, n_ff_exp, n_embd, scale=EXPERT_SCALE))
            mat(p + "ffn_up_exps.weight", rnd(N_EXPERT, n_ff_exp, n_embd, scale=EXPERT_SCALE))
            mat(p + "ffn_down_exps.weight", rnd(N_EXPERT, n_embd, n_ff_exp, scale=EXPERT_SCALE))
        else:
            w.add_tensor(p + "ffn_gate.weight", rnd(n_ff, n_embd))
            w.add_tensor(p + "ffn_up.weight", rnd(n_ff, n_embd))
            w.add_tensor(p + "ffn_down.weight", rnd(n_embd, n_ff))
    w.add_tensor("output_norm.weight", (1.0 + rnd(n_embd)).astype(np.float32))
    w.add_tensor("output.weight", rnd(N_VOCAB, n_embd))
    finish(w, out_path)


def add_vocab(w):
    tokens = TEXT_VOCAB + [f"tok{i}" for i in range(len(TEXT_VOCAB), N_VOCAB)]
    w.add_tokenizer_model("llama")
    w.add_token_list(tokens)
    w.add_token_scores([0.0] * N_VOCAB)
    types = [gguf.TokenType.CONTROL if i < len(TEXT_VOCAB) else gguf.TokenType.NORMAL
             for i in range(N_VOCAB)]
    w.add_token_types([int(t) for t in types])
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)
    w.add_add_bos_token(False)
    w.add_add_eos_token(False)


def write_text(out_path, sections=TEXT_SECTIONS, freq_base=TEXT_FREQ_BASE):
    rnd = rng_for(0x7E47)
    n_head = 2
    head_dim = N_EMBD_TEXT // n_head
    n_ff = 40
    w = gguf.GGUFWriter(out_path, "qwen2vl")
    w.add_name("frink-qwen2vl-text-fixture")
    w.add_block_count(2)
    w.add_context_length(256)
    w.add_embedding_length(N_EMBD_TEXT)
    w.add_feed_forward_length(n_ff)
    w.add_head_count(n_head)
    w.add_head_count_kv(n_head)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_freq_base(freq_base)
    # M-RoPE sections over head_dim / 2 = 6 bands.
    w.add_rope_dimension_sections(sections)
    w.add_file_type(gguf.LlamaFileType.ALL_F32)
    add_vocab(w)

    w.add_tensor("token_embd.weight", rnd(N_VOCAB, N_EMBD_TEXT))
    for il in range(2):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", (1.0 + rnd(N_EMBD_TEXT)).astype(np.float32))
        for m in ("q", "k", "v"):
            w.add_tensor(p + f"attn_{m}.weight", rnd(N_EMBD_TEXT, N_EMBD_TEXT))
            w.add_tensor(p + f"attn_{m}.bias", rnd(N_EMBD_TEXT))
        w.add_tensor(p + "attn_output.weight", rnd(N_EMBD_TEXT, N_EMBD_TEXT))
        w.add_tensor(p + "ffn_norm.weight", (1.0 + rnd(N_EMBD_TEXT)).astype(np.float32))
        w.add_tensor(p + "ffn_gate.weight", rnd(n_ff, N_EMBD_TEXT))
        w.add_tensor(p + "ffn_up.weight", rnd(n_ff, N_EMBD_TEXT))
        w.add_tensor(p + "ffn_down.weight", rnd(N_EMBD_TEXT, n_ff))
    w.add_tensor("output_norm.weight", (1.0 + rnd(N_EMBD_TEXT)).astype(np.float32))
    w.add_tensor("output.weight", rnd(N_VOCAB, N_EMBD_TEXT))
    finish(w, out_path)


def finish(w, out_path):
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


def image(width, height, seed):
    """Smooth gradients plus a fixed pattern: an image whose resize is
    not the identity on any channel, with each channel different."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    r = 128 + 100 * np.sin(x / 3.1 + y / 5.3)
    g = 255 * x / max(1, width - 1)
    b = 255 * ((x * 7 + y * 13) % 17) / 16
    rgb = np.stack([r, g, b], axis=-1) + rng.integers(-20, 21, size=(height, width, 3))
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def write_ppm(path, rgb):
    h, w, _ = rgb.shape
    with open(path, "wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode())
        f.write(rgb.tobytes())
    print(f"wrote {path}")


def main(argv):
    if argv[:1] == ["--images"]:
        out = argv[1]
        os.makedirs(out, exist_ok=True)
        # 31x19: below the minimum pixels (8 merged tokens), scaled UP to
        # 48x36 (8x6 patches).
        write_ppm(os.path.join(out, "small.ppm"), image(31, 19, 0x1111))
        # 105x68: above MAX_PIXELS, scaled DOWN to 84x60 (14x10 patches).
        write_ppm(os.path.join(out, "large.ppm"), image(105, 68, 0x2222))
        # For the Qwen2.5-VL mmproj (28-pixel alignment, 4-token
        # windows). 170x60 rounds to 168x56: 12x4 patches, 48 tokens
        # (ggml's one-chunk attention kernel), merged 6x2, two windows
        # (4x2 and the clipped 2x2).
        write_ppm(os.path.join(out, "wide.ppm"), image(170, 60, 0x3333))
        # 165x143 rounds to 168x140: 12x10 patches, 120 tokens (the
        # tiled kernel), merged 6x5, four windows clipped on both edges
        # (4x4, 2x4, 4x1, 2x1).
        write_ppm(os.path.join(out, "grid.ppm"), image(165, 143, 0x4444))
        # 40x95 rounds to 36x96: 6x16 patches, merged 3x8, the one image
        # TALLER than wide. A later image's position is `max(nx, ny)`
        # past an earlier one's start (`mtmd_image_tokens_get_n_pos`);
        # every other image is wider than tall, where `nx` alone gives
        # the same advance (docs/plans/multimodal.md, step 8).
        write_ppm(os.path.join(out, "tall.ppm"), image(40, 95, 0x5555))
        # 150x12, for a projector that scales the longer side to a fixed
        # length and cuts tiles: 108x8, one row of tiles.
        write_ppm(os.path.join(out, "strip.ppm"), image(150, 12, 0x6666))
        # 60x60, for LLaVA 1.6: it fits whole in two pinpoints of one
        # area, 72x108 and 108x72, so only their order decides.
        write_ppm(os.path.join(out, "square.ppm"), image(60, 60, 0x7777))
        # 800x1, for MiniCPM-V: an overview and slices past the pixel cap,
        # more patches across than the position table has columns.
        write_ppm(os.path.join(out, "thread.ppm"), image(800, 1, 0x8888))
        return
    out = argv[0]
    rope = {}
    if "--sections" in argv:
        rope["sections"] = [int(v) for v in argv[argv.index("--sections") + 1].split(",")]
    if "--freq-base" in argv:
        rope["freq_base"] = float(argv[argv.index("--freq-base") + 1])
    if "--text" in argv:
        write_text(out, **rope)
        return
    if "--text-qwen3vlmoe" in argv:
        write_qwen3vl_text(out, moe=True, q8="--q8" in argv,
                           expert_width="--no-expert-width" not in argv, **rope)
        return
    if "--text-qwen3vl" in argv:
        write_qwen3vl_text(out, **rope)
        return
    wide = {"n_embd": 64, "n_head": 1} if "--head64" in argv else {}
    if "--qwen25vl" in argv:
        write_qwen25vl(out, **wide)
        return
    if "--qwen3vl" in argv:
        plain = {"deepstack": [], "n_text": N_EMBD_QWEN4} if "--plain" in argv else {}
        write_qwen3vl(out, **plain)
        return
    projector = "qwen2vl_merger"
    if "--projector" in argv:
        projector = argv[argv.index("--projector") + 1]
    ftype = next((t for t in ("f16", "q8_0", "bf16") if f"--{t}" in argv), "f32")
    write_mmproj(out, projector, ftype, **wide)


if __name__ == "__main__":
    main(sys.argv[1:])
