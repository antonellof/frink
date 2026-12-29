#!/usr/bin/env python3
"""Generate the tiny synthetic Muse Glimmer vision fixtures: the
`muse-glimmer-1.5` and `muse-glimmer` mmprojs (docs/plans/multimodal.md,
step 7). The text model mtmd pairs them with is
`make_muse_glimmer_fixture.py OUT --vision`.

    PYTHONPATH=/path/to/llama.cpp/gguf-py python3 scripts/make_muse_glimmer_mmproj_fixture.py OUT.gguf
    ... OUT.gguf --q4-1    # the same tower in the released file's types
    ... OUT.gguf --v1      # muse-glimmer (1.0), its two kernels folded into one

The images are the Qwen fixtures' (`fixtures/mmproj_images/*.ppm`), none
of them square.

What the mmproj has, read off `tools/mtmd/models/muse-glimmer.cpp`,
`mtmd-graph.cpp` (`build_inp_temporal_merge`, `build_vit`,
`build_rope_2d`), `mtmd-subcontext.cpp` (the graph's index inputs),
`mtmd-model.cpp`, `mtmd-image.cpp` (`muse_glimmer_grid_size`) and the
header of the released 1.5 mmproj:

  * two patch kernels, one for each frame of a pair, both fed the still
    image; a file from before the split has one;
  * a learned position table, resized to the patch grid at pixel centres
    (no `ALIGN_CORNERS`); 1.0 exchanges the grid's sides when it does;
  * blocks with LayerNorms, biases throughout and the erf GELU; `v.pre_ln`
    and `v.post_ln`; the 2D RoPE with the column on the first half of
    each head, the row on the second, both from 1 and at the same
    frequencies;
  * attention within windows of `side` by `side` patches, `side` being
    the position table's, but for every fourth block and the last;
  * a 2x2 pixel shuffle, channel major, and three matrices without
    biases with the erf GELU between.

What makes the candidate forms differ:

  * the table's side is 4, so every image here is several windows, cut at
    the right and bottom edges, and the table is stretched;
  * six blocks: the fourth is whole by the count and the sixth by being
    last, and the fifth is not;
  * no image is square, so exchanged sides, axes or window orders move
    the answer;
  * the image is stretched with the Lanczos filter to whole cells of 10
    pixels: 105x68 (10.5 by 6.8 cells) is 110x70, 31x19 is 30x20;
  * a patch of 5 makes the im2col row 75 long, as in the Pixtral
    fixture; every other row is whole 32-value blocks, for Q4_1.

Weights are pseudo-random from fixed seeds so every file is byte-stable.
The goldens are libmtmd's answer (tools/oracle/goldens.tsv), never this
script's.
"""

import sys

import numpy as np

import gguf
from gguf import quants

PATCH = 5
MERGE = 2
# Only the warmup reads it: the preprocessor sizes each image.
IMAGE_SIZE = 40
POS_SIDE = 4
N_EMBD = 32
N_HEAD = 2
N_FF = 64
N_LAYER = 6
EPS = 1e-5
# The text model's width: what `mm.2` writes.
N_EMBD_TEXT = 32

Q = gguf.GGMLQuantizationType
# The released `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`'s types.
RELEASED = {
    "attn_q": Q.Q4_1, "attn_k": Q.Q4_1, "attn_out": Q.Q4_1, "ffn_up": Q.Q4_1,
    "attn_v": Q.Q8_0, "ffn_down": Q.Q8_0, "mm": Q.BF16,
}


def main(argv):
    out, v1, released = argv[0], "--v1" in argv, "--q4-1" in argv
    rng = np.random.default_rng(0x6115 if not v1 else 0x6110)

    def rnd(*shape, scale=0.25):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    w = gguf.GGUFWriter(out, "clip")
    w.add_type(gguf.GGUFType.MMPROJ)
    w.add_name("frink-muse-glimmer-mmproj-fixture")
    w.add_file_type(gguf.LlamaFileType.ALL_F32)
    w.add_clip_has_vision_encoder(True)
    w.add_string("clip.vision.projector_type", "muse-glimmer" if v1 else "muse-glimmer-1.5")
    w.add_vision_projection_dim(N_EMBD_TEXT)
    w.add_vision_image_size(IMAGE_SIZE)
    w.add_vision_patch_size(PATCH)
    w.add_vision_embedding_length(N_EMBD)
    w.add_vision_feed_forward_length(N_FF)
    w.add_vision_block_count(N_LAYER)
    w.add_vision_head_count(N_HEAD)
    w.add_vision_attention_layernorm_eps(EPS)
    w.add_vision_image_mean([0.48, 0.46, 0.41])
    w.add_vision_image_std([0.27, 0.26, 0.28])
    w.add_vision_use_gelu(True)
    w.add_vision_spatial_merge_size(MERGE)

    def mat(name, data, kind):
        dtype = RELEASED[kind] if released else Q.F32
        w.add_tensor(name, quants.quantize(data, dtype), raw_dtype=dtype)

    def norm(name):
        w.add_tensor(name + ".weight", rnd(N_EMBD, scale=0.4) + np.float32(1.0))
        w.add_tensor(name + ".bias", rnd(N_EMBD, scale=0.2))

    # [c_out, c_in, kh, kw]: ggml's conv kernel ne = [kw, kh, c_in, c_out].
    w.add_tensor("v.patch_embd.weight", rnd(N_EMBD, 3, PATCH, PATCH, scale=0.3))
    if not v1:
        w.add_tensor("v.patch_embd.weight.1", rnd(N_EMBD, 3, PATCH, PATCH, scale=0.3))
    w.add_tensor("v.position_embd.weight", rnd(POS_SIDE * POS_SIDE, N_EMBD, scale=2.0))
    norm("v.pre_ln")
    for il in range(N_LAYER):
        p = f"v.blk.{il}."
        norm(p + "ln1")
        norm(p + "ln2")
        for name, shape, scale in [
            ("attn_q", (N_EMBD, N_EMBD), 0.3),
            ("attn_k", (N_EMBD, N_EMBD), 0.3),
            ("attn_v", (N_EMBD, N_EMBD), 0.2),
            ("attn_out", (N_EMBD, N_EMBD), 0.2),
            ("ffn_up", (N_FF, N_EMBD), 0.2),
            ("ffn_down", (N_EMBD, N_FF), 0.15),
        ]:
            mat(p + name + ".weight", rnd(*shape, scale=scale), name)
            w.add_tensor(p + name + ".bias", rnd(shape[0], scale=0.1))
    norm("v.post_ln")
    shuffled = N_EMBD * MERGE * MERGE
    mat("mm.0.weight", rnd(64, shuffled, scale=0.1), "mm")
    mat("mm.1.weight", rnd(64, 64, scale=0.15), "mm")
    mat("mm.2.weight", rnd(N_EMBD_TEXT, 64, scale=0.15), "mm")

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
