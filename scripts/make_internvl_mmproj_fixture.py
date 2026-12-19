#!/usr/bin/env python3
"""Generate the tiny synthetic InternVL vision fixtures: an mmproj with
`clip.projector_type = internvl` and the `qwen2` text model mtmd pairs it
with (docs/plans/multimodal.md, step 7).

    PYTHONPATH=/path/to/llama.cpp/gguf-py python3 scripts/make_internvl_mmproj_fixture.py OUT.gguf
    ... OUT.gguf --f16       # the same tower as `--outtype f16` writes it,
                             # without the tile counts, as files converted
                             # from a config that has none
    ... OUT.gguf --qk-norm   # Q and K normed, and at least two tiles a side
    ... OUT.gguf --6b        # a tower of the 6B ViT's width and depth (25
                             # MB: not checked in)
    ... OUT.gguf --text      # the qwen2 text model

The images are the Qwen fixtures' (`fixtures/mmproj_images/*.ppm`,
`scripts/make_qwen2vl_mmproj_fixture.py --images`).

What the mmproj has, read off `tools/mtmd/models/internvl.cpp`,
`mtmd-model.cpp` (`load_hparams`, `load_tensors`,
`set_internvl_dhr_res_candidates`), `mtmd-image.cpp`
(`mtmd_image_preprocessor_internvl`) and `conversion/internvl.py` at the
pin:

  * one patch kernel with its bias, a class token in front of the
    patches, a learned position per row (the class token's first), split
    Q/K/V with biases (the converter splits `attn.qkv`), LayerNorms, the
    GELU (`clip.use_gelu`), a layer scale on each block's two outputs,
    no `pre_ln` and no `post_ln`;
  * the projector: the class token dropped, each `scale_factor` square
    block of patches end to end as one row, `mm.model.mlp.0` (a
    LayerNorm with eps 1e-5), `.1`, GELU, `.3`;
  * `clip.vision.preproc_min_tiles` and `preproc_max_tiles`.

What makes the candidate forms differ:

  * the class token is as large as a patch's row and the position table
    is drawn at random, so a token kept, put last, or given another
    row's position moves every row;
  * 6x6 patches a tile shuffled by 2, the block's four patches weighted
    and normed differently by `mm.model.mlp.0`, so a block read column
    by column, or the blocks transposed, moves the rows;
  * the tower's eps is 0.1 and the projector's 1e-5, and the layer
    scales are far from 1;
  * at most 6 tiles of 36 pixels: `large` is cut 3 across and 2 down,
    `tall` 2 across and 3 down, `strip` (150x12) in one row, and `small`
    (31x19) is under a tile on both sides, so it is its overview alone;
  * `--qk-norm` norms Q and K, each over its whole row, and asks for at least 2 tiles, which upstream reads as 2 a side.

The text model is the Pixtral script's with Q/K/V biases, as `qwen2`
(`make_pixtral_mmproj_fixture.py`), and InternVL's markers.

Weights are pseudo-random from fixed seeds so every file is
byte-stable. The text seed, then each decode golden's prompt, was
searched for as `make_idefics3_mmproj_fixture.py` says. The goldens are
libmtmd's answer (tools/oracle/mtmd_embd.cpp and mtmd_decode.cpp via
tools/oracle/goldens.tsv), never this script's.
"""

import sys

import numpy as np

import gguf

from make_pixtral_mmproj_fixture import N_EMBD_TEXT, finish, rng_for, write_text

PATCH = 6
IMAGE_SIZE = 6 * PATCH
SCALE_FACTOR = 2
# Far from the projector norm's 1e-5, and large enough against rows of
# about 1 that either norm taking the other's shows.
EPS = 0.1
IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]
# Pixtral's: a sharper attention amplifies the Metal encoder's half rounding.
QK_SCALE = 0.5

TEXT_SEED = 0x30070
TEXT_VOCAB = [
    "<unk>", "<s>", "</s>", "<|im_start|>", "</img>", "<|im_end|>", "<IMG_CONTEXT>", "<img>",
]


def write_mmproj(out_path, f16=False, qk_norm=False, six_b=False):
    n_embd, n_head, d_head, n_ff, n_layer = (3200, 2, 8, 8, 45) if six_b else (32, 2, 16, 48, 2)
    attn = n_head * d_head
    rnd = rng_for(0x1E71)
    w = gguf.GGUFWriter(out_path, "clip")
    w.add_type(gguf.GGUFType.MMPROJ)
    w.add_name("frink-internvl-mmproj-fixture")
    w.add_file_type(gguf.LlamaFileType.MOSTLY_F16 if f16 else gguf.LlamaFileType.ALL_F32)
    w.add_clip_has_vision_encoder(True)
    w.add_clip_projector_type("internvl")
    w.add_vision_projection_dim(N_EMBD_TEXT)
    w.add_vision_image_size(IMAGE_SIZE)
    w.add_vision_patch_size(PATCH)
    w.add_vision_embedding_length(n_embd)
    w.add_vision_feed_forward_length(n_ff)
    w.add_vision_block_count(n_layer)
    w.add_vision_head_count(n_head)
    if six_b:
        w.add_uint32("clip.vision.attention.head_dim", d_head)
    w.add_vision_attention_layernorm_eps(EPS)
    w.add_vision_image_mean(IMAGE_MEAN)
    w.add_vision_image_std(IMAGE_STD)
    w.add_vision_use_gelu(True)
    w.add_vision_projector_scale_factor(SCALE_FACTOR)
    if not f16:
        w.add_vision_preproc_min_tiles(2 if qk_norm else 1)
        w.add_vision_preproc_max_tiles(6)

    def mat(name, data, half=f16):
        w.add_tensor(name, data.astype(np.float16) if half else data)

    def vec(name, data):
        w.add_tensor(name, data)

    def around_one(n):
        return (1.0 + rnd(n, scale=0.4)).astype(np.float32)

    mm_in = n_embd * SCALE_FACTOR * SCALE_FACTOR
    hidden = 40
    vec("mm.model.mlp.0.weight", around_one(mm_in))
    vec("mm.model.mlp.0.bias", rnd(mm_in))
    mat("mm.model.mlp.1.weight", rnd(hidden, mm_in, scale=1.4 / np.sqrt(mm_in)))
    vec("mm.model.mlp.1.bias", rnd(hidden))
    mat("mm.model.mlp.3.weight", rnd(N_EMBD_TEXT, hidden, scale=1.4 / np.sqrt(hidden)))
    vec("mm.model.mlp.3.bias", rnd(N_EMBD_TEXT))
    vec("v.class_embd", rnd(n_embd, scale=1.0))
    mat("v.patch_embd.weight", rnd(n_embd, 3, PATCH, PATCH, scale=0.1))
    vec("v.patch_embd.bias", rnd(n_embd, scale=0.5))
    # The converter forces the position table F32.
    mat("v.position_embd.weight",
        rnd((IMAGE_SIZE // PATCH) ** 2 + 1, n_embd, scale=1.0), False)
    for il in range(n_layer):
        p = f"v.blk.{il}."
        for proj, scale in (("attn_q", QK_SCALE), ("attn_k", QK_SCALE), ("attn_v", 0.25)):
            mat(p + proj + ".weight", rnd(attn, n_embd, scale=scale * np.sqrt(32 / n_embd)))
            # The 6B's attention has no QKV bias.
            if not six_b:
                vec(p + proj + ".bias", rnd(attn))
        mat(p + "attn_out.weight", rnd(n_embd, attn))
        vec(p + "attn_out.bias", rnd(n_embd))
        if qk_norm or six_b:
            vec(p + "attn_q_norm.weight", around_one(attn))
            vec(p + "attn_k_norm.weight", around_one(attn))
        vec(p + "ls1.weight", rnd(n_embd, scale=0.8))
        vec(p + "ls2.weight", rnd(n_embd, scale=0.8))
        for ln in ("ln1", "ln2"):
            vec(p + ln + ".weight", around_one(n_embd))
            # An RMS norm has no bias.
            if not six_b:
                vec(p + ln + ".bias", rnd(n_embd))
        mat(p + "ffn_up.weight", rnd(n_ff, n_embd, scale=0.25 * np.sqrt(32 / n_embd)))
        vec(p + "ffn_up.bias", rnd(n_ff))
        mat(p + "ffn_down.weight", rnd(n_embd, n_ff))
        vec(p + "ffn_down.bias", rnd(n_embd))
    finish(w, out_path)


def main(argv):
    if "--text" in argv:
        write_text(argv[0], "qwen2", owner="internvl", seed=TEXT_SEED, vocab=TEXT_VOCAB)
        return
    write_mmproj(argv[0], f16="--f16" in argv, qk_norm="--qk-norm" in argv, six_b="--6b" in argv)


if __name__ == "__main__":
    main(sys.argv[1:])
