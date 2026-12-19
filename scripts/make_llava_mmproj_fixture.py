#!/usr/bin/env python3
"""Generate the tiny synthetic LLaVA vision fixtures: an mmproj with
`clip.projector_type = mlp` in LLaVA 1.5's shape, one in Yi-VL's and one
in LLaVA 1.6's (docs/plans/multimodal.md, step 7).

    PYTHONPATH=/path/to/llama.cpp/gguf-py python3 scripts/make_llava_mmproj_fixture.py OUT.gguf
    ... OUT.gguf --f16     # the same tower as the converter writes it by default
    ... OUT.gguf --norm    # Yi-VL's projector (mm.3 present: upstream's MLP_NORM)
    ... OUT.gguf --anyres  # LLaVA 1.6 (image_grid_pinpoints: tiles)

The text model is Pixtral 12B's fixture (`pixtral12b_text_tiny.gguf`,
`scripts/make_pixtral_mmproj_fixture.py --text-llama`): LLaVA 1.5's and
Yi-VL's text models are plain `llama` files too, and libmtmd puts no
marker around an `mlp` image, so nothing in the vocabulary is LLaVA's.
The images are the Qwen fixtures' (`fixtures/mmproj_images/*.ppm`),
none square but the one named so.

What the files have, read off `tools/mtmd/models/llava.cpp`,
`mtmd-model.cpp` (`load_hparams`, `load_tensors`),
`mtmd-subcontext.cpp` (the `positions` and `patches` inputs) and
`tools/mtmd/legacy-models/convert_image_encoder_to_gguf.py` (the only
script at the pin that writes `mlp`):

  * default, CLIP as LLaVA 1.5 has it: `v.class_embd`, `v.pre_ln`, no
    patch bias, no `v.post_ln`, the quick GELU (`clip.use_gelu` false),
    `clip.vision.feature_layer`, and `fc1` and `fc2` under the script's
    swapped names (`ffn_down`, `ffn_up`). The patch kernel and the
    projector's matrices are F16 in every file the script writes; with
    `--f16` (its default) every other 2-D weight is too, the position
    table included;
  * `--norm`, what the default leaves out: `mm.0`, LayerNorm `mm.1`,
    GELU, `mm.3`, LayerNorm `mm.4`; and a SigLIP-like tower: no class
    token, a patch bias, a `v.post_ln`, `clip.use_gelu`, no
    `feature_layer`, all F32;
  * `--anyres`, the default's shape with what the script adds for LLaVA
    1.6: `clip.vision.image_grid_pinpoints` and the keys beside it that
    no loader reads, no `feature_layer`, and the row-end embedding under
    the script's name, `model.image_newline`.

What makes the candidate forms differ:

  * the class row is drawn as wide as the patches, and the position
    table has its own row for it, so where the class token sits, which
    position it takes and which rows reach the projector all show;
  * `feature_layer = [3]` of 3 blocks runs all three, where no key runs
    two (`n_layer - 1`): the default file goes wrong if the key is
    ignored, the `--norm` file if the last block is not skipped;
  * `--anyres`'s tiles are 36 pixels and its pinpoints, as `(columns,
    rows)`, are 1x2, 3x3, 2x3, 3x2 and 5x1: `large` (105x68) takes 3x2,
    neither the first nor the largest; `square` fits whole in 2x3 and in
    3x2 and takes the first; `strip` takes the last, which has no
    transpose in the list, so pairs read as `(height, width)` miss it
    and `square`; `small` is under a tile and is stretched into one, not
    padded as LLaVA 1.5 pads it. The tiles are padded with black, and the
    rows of the parts show which comes first;
  * no image of the other two is square, mean and std differ per channel,
    and the pad is (122, 116, 104), so a stretch, a black pad or a
    bilinear filter gives other pixels;
  * the two files name different activations;
  * `--norm`'s 40-pixel square is 6 patches of 6 and 4 pixels the
    convolution drops; the default's 48 is 8 patches, 65 rows with the
    class token (the tiled attention kernel; the other takes the
    one-chunk one);
  * a patch of 6 makes the im2col row 108 long, not a multiple of 8, for
    the reason `make_qwen2vl_mmproj_fixture.py` gives (`--anyres`'s
    patch of 9 makes it 243).

Weights are pseudo-random from fixed seeds so every file is
byte-stable. The seeds were searched for: no step of a decode golden has
its top two logits within 0.06 of each other in libmtmd's answer, since
the Metal encoder's rounding would flip a near tie, and the decodes are
not one token repeated. The goldens are libmtmd's answer
(tools/oracle/mtmd_embd.cpp and mtmd_decode.cpp via
tools/oracle/goldens.tsv), never this script's.
"""

import sys

import numpy as np

import gguf

PATCH = 6
# LLaVA 1.6's: 16 rows a tile, so seven chunks fit the oracle's context.
ANYRES_SIZE, ANYRES_PATCH = 36, 9
ANYRES_SEED = 0x1600A
ANYRES_GRIDS = [(1, 2), (3, 3), (2, 3), (3, 2), (5, 1)]
N_EMBD = 32
N_HEAD = 2
N_FF = 48
N_LAYER = 3
EPS = 1e-5
# The text model's width: what the projector writes.
N_EMBD_TEXT = 24
IMAGE_MEAN = [0.48, 0.46, 0.41]
IMAGE_STD = [0.27, 0.26, 0.28]
# Pixtral's: a sharper attention amplifies the Metal encoder's half rounding.
QK_SCALE = 0.5


def write_mmproj(out_path, f16=False, norm=False, anyres=False, seed=ANYRES_SEED):
    rng = np.random.default_rng(0xCEAA2 if norm else seed if anyres else 0x868A1)
    patch = ANYRES_PATCH if anyres else PATCH

    def rnd(*shape, scale=0.25):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def norm_w(n):
        return (1.0 + rnd(n, scale=0.4)).astype(np.float32)

    image_size = 40 if norm else ANYRES_SIZE if anyres else 48
    w = gguf.GGUFWriter(out_path, "clip")
    w.add_bool("clip.has_text_encoder", False)
    w.add_bool("clip.has_vision_encoder", True)
    w.add_bool("clip.has_llava_projector", True)
    w.add_file_type(1 if f16 else 0)
    w.add_name("frink-llava-mmproj-fixture")
    w.add_string("clip.projector_type", "mlp")
    w.add_uint32("clip.vision.image_size", image_size)
    w.add_uint32("clip.vision.patch_size", patch)
    w.add_uint32("clip.vision.embedding_length", N_EMBD)
    w.add_uint32("clip.vision.feed_forward_length", N_FF)
    # CLIP's own `projection_dim` (768 in LLaVA 1.5), not the text width.
    w.add_uint32("clip.vision.projection_dim", 20)
    w.add_uint32("clip.vision.attention.head_count", N_HEAD)
    w.add_float32("clip.vision.attention.layer_norm_epsilon", EPS)
    w.add_uint32("clip.vision.block_count", N_LAYER)
    if anyres:
        w.add_array("clip.vision.image_grid_pinpoints",
                    [n * image_size for grid in ANYRES_GRIDS for n in grid])
        w.add_string("clip.vision.image_aspect_ratio", "anyres")
        w.add_string("clip.vision.mm_patch_merge_type", "spatial_unpad")
    elif not norm:
        w.add_array("clip.vision.feature_layer", [N_LAYER])
    w.add_array("clip.vision.image_mean", IMAGE_MEAN)
    w.add_array("clip.vision.image_std", IMAGE_STD)
    w.add_bool("clip.use_gelu", norm)

    def mat(name, data, half=f16):
        w.add_tensor(name, data.astype(np.float16) if half else data)

    def vec(name, data):
        w.add_tensor(name, data)

    # The script writes the projector first, its matrices always F16.
    half = not norm
    mat("mm.0.weight", rnd(N_EMBD_TEXT, N_EMBD, scale=0.09), half)
    vec("mm.0.bias", rnd(N_EMBD_TEXT, scale=0.2))
    if norm:
        vec("mm.1.weight", norm_w(N_EMBD_TEXT))
        vec("mm.1.bias", rnd(N_EMBD_TEXT))
        mat("mm.3.weight", rnd(N_EMBD_TEXT, N_EMBD_TEXT, scale=0.2), half)
        vec("mm.3.bias", rnd(N_EMBD_TEXT, scale=0.2))
        vec("mm.4.weight", norm_w(N_EMBD_TEXT))
        vec("mm.4.bias", rnd(N_EMBD_TEXT))
    else:
        mat("mm.2.weight", rnd(N_EMBD_TEXT, N_EMBD_TEXT, scale=0.2), half)
        vec("mm.2.bias", rnd(N_EMBD_TEXT, scale=0.2))

    if anyres:
        vec("model.image_newline", rnd(N_EMBD_TEXT))
    n_pos = (image_size // patch) ** 2
    if not norm:
        n_pos += 1
        vec("v.class_embd", rnd(N_EMBD, scale=1.5))
    mat("v.patch_embd.weight", rnd(N_EMBD, 3, patch, patch, scale=0.3 * PATCH / patch), half)
    if norm:
        vec("v.patch_embd.bias", rnd(N_EMBD, scale=1.0))
    mat("v.position_embd.weight", rnd(n_pos, N_EMBD, scale=1.0))
    if not norm:
        vec("v.pre_ln.weight", norm_w(N_EMBD))
        vec("v.pre_ln.bias", rnd(N_EMBD))
    # The script names `mlp.fc1` ffn_down and `mlp.fc2` ffn_up; the
    # loader swaps them back.
    fc1, fc2 = ("ffn_up", "ffn_down") if norm else ("ffn_down", "ffn_up")
    for il in range(N_LAYER):
        p = f"v.blk.{il}."
        for proj, scale in (("attn_k", QK_SCALE), ("attn_v", 0.25), ("attn_q", QK_SCALE),
                            ("attn_out", 0.25)):
            mat(p + proj + ".weight", rnd(N_EMBD, N_EMBD, scale=scale))
            vec(p + proj + ".bias", rnd(N_EMBD))
        vec(p + "ln1.weight", norm_w(N_EMBD))
        vec(p + "ln1.bias", rnd(N_EMBD))
        mat(p + fc1 + ".weight", rnd(N_FF, N_EMBD))
        vec(p + fc1 + ".bias", rnd(N_FF))
        mat(p + fc2 + ".weight", rnd(N_EMBD, N_FF))
        vec(p + fc2 + ".bias", rnd(N_EMBD))
        vec(p + "ln2.weight", norm_w(N_EMBD))
        vec(p + "ln2.bias", rnd(N_EMBD))
    if norm:
        vec("v.post_ln.weight", norm_w(N_EMBD))
        vec("v.post_ln.bias", rnd(N_EMBD))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    write_mmproj(sys.argv[1], f16="--f16" in sys.argv, norm="--norm" in sys.argv,
                 anyres="--anyres" in sys.argv)
