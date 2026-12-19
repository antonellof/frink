#!/usr/bin/env python3
"""Generate the tiny synthetic Idefics3 (SmolVLM) vision fixtures: an
mmproj with `clip.projector_type = idefics3` and the `llama` text model
mtmd pairs it with (docs/plans/multimodal.md, step 7).

    PYTHONPATH=/path/to/llama.cpp/gguf-py python3 scripts/make_idefics3_mmproj_fixture.py OUT.gguf
    ... OUT.gguf --f16       # the same tower as `--outtype f16` writes it
    ... OUT.gguf --no-edge   # no clip.vision.preproc_image_size, as files
                             # converted before the key existed
    ... OUT.gguf --text      # the llama text model

The images are the Qwen fixtures' (`fixtures/mmproj_images/*.ppm`,
`scripts/make_qwen2vl_mmproj_fixture.py --images`).

What the mmproj has, read off `tools/mtmd/models/siglip.cpp`,
`mtmd-model.cpp` (`load_hparams`, `load_tensors`), `mtmd-image.cpp`
(`mtmd_image_preprocessor_idefics3`) and `conversion/smolvlm.py` at the
pin:

  * Gemma 3's SigLIP tower: one patch kernel with its bias, a learned
    position per patch, LayerNorms, split Q/K/V with biases, the tanh
    GELU (`clip.use_gelu`, which the converter always writes), a
    `v.post_ln`;
  * the projector: each `scale_factor` by `scale_factor` block of patches
    end to end as one row, times `mm.model.fc.weight`, no bias;
  * `clip.vision.preproc_image_size`, the longest edge every image is
    scaled to before it is cut into `image_size` tiles. The converter
    forces every `.embeddings.` tensor F32.

What makes the candidate forms differ:

  * 6x6 patches a tile shuffled by 2: 3x3 blocks of 4 patches, and
    `mm.model.fc` is drawn at random, so a block read column by column,
    or the grid transposed, moves every row;
  * the longest edge is 108, three tiles of 36: `large` and `small` are
    cut 3 across and 2 down, `tall` 2 across and 3 down, so rows and
    columns swapped give another grid or another order, and `strip`
    (150x12, scaled to 108x8) one row stretched more than fourfold;
  * `--no-edge` cuts the image at about its own size: `small` is one
    tile and its overview, the tile letterboxed on black and the
    overview squeezed, both bicubic, where the other path is Lanczos
    throughout;
  * mean and std differ per channel, and a patch of 6 makes the im2col
    row 108 long, not a multiple of 8, for the reason
    `make_qwen2vl_mmproj_fixture.py` gives.

The text model is Pixtral 12B's `llama` shape
(`make_pixtral_mmproj_fixture.py`) with a vocabulary of its own: the two
newline entries as plain tokens (as SmolVLM's BPE vocabulary has them),
`<fake_token_around_image>`, `<global-img>` and the nine
`<row_R_col_C>` of a 3x3 grid, in an order in which no marker's id is
its neighbour's in the prompt.

Weights are pseudo-random from fixed seeds so every file is
byte-stable. The text seed, then each decode golden's prompt, was
searched for: no step has its top two logits within 0.06 of each other in
libmtmd's answer, since the Metal encoder's rounding would flip a near
tie, the decodes are not one token repeated, and none holds an end of
generation or a newline. The goldens are
libmtmd's answer (tools/oracle/mtmd_embd.cpp and mtmd_decode.cpp via
tools/oracle/goldens.tsv), never this script's.
"""

import sys

import numpy as np

import gguf

from make_pixtral_mmproj_fixture import N_EMBD_TEXT, finish, rng_for, write_text

PATCH = 6
IMAGE_SIZE = 6 * PATCH
LONGEST_EDGE = 3 * IMAGE_SIZE
SCALE_FACTOR = 2
N_EMBD = 32
N_HEAD = 2
N_FF = 48
N_LAYER = 2
EPS = 1e-6
IMAGE_MEAN = [0.48, 0.46, 0.41]
IMAGE_STD = [0.27, 0.26, 0.28]
# Pixtral's: a sharper attention amplifies the Metal encoder's half rounding.
QK_SCALE = 0.5

TEXT_SEED = 0x3000D
TEXT_VOCAB = (
    ["<unk>", "<s>", "</s>", "<|im_start|>", "<global-img>", "\n", "<end_of_utterance>"]
    + [f"<row_{r}_col_{c}>" for c in (2, 1, 3) for r in (3, 1, 2)]
    + ["\n\n", "<fake_token_around_image>"]
)


def write_mmproj(out_path, f16=False, edge=True):
    rnd = rng_for(0x1DE3)
    w = gguf.GGUFWriter(out_path, "clip")
    w.add_type(gguf.GGUFType.MMPROJ)
    w.add_name("frink-idefics3-mmproj-fixture")
    w.add_file_type(gguf.LlamaFileType.MOSTLY_F16 if f16 else gguf.LlamaFileType.ALL_F32)
    w.add_clip_has_vision_encoder(True)
    w.add_clip_projector_type("idefics3")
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
    w.add_vision_use_gelu(True)
    w.add_vision_projector_scale_factor(SCALE_FACTOR)
    if edge:
        w.add_vision_preproc_image_size(LONGEST_EDGE)

    def mat(name, data, half=f16):
        w.add_tensor(name, data.astype(np.float16) if half else data)

    def vec(name, data):
        w.add_tensor(name, data)

    def norm_w(n):
        return (1.0 + rnd(n, scale=0.4)).astype(np.float32)

    mm_in = N_EMBD * SCALE_FACTOR * SCALE_FACTOR
    mat("mm.model.fc.weight", rnd(N_EMBD_TEXT, mm_in, scale=1.4 / np.sqrt(mm_in)))
    # `.embeddings.` tensors stay F32 whatever `--outtype` asks.
    mat("v.patch_embd.weight", rnd(N_EMBD, 3, PATCH, PATCH, scale=0.3), False)
    vec("v.patch_embd.bias", rnd(N_EMBD, scale=1.0))
    mat("v.position_embd.weight", rnd((IMAGE_SIZE // PATCH) ** 2, N_EMBD, scale=1.0), False)
    for il in range(N_LAYER):
        p = f"v.blk.{il}."
        for proj, scale in (("attn_q", QK_SCALE), ("attn_k", QK_SCALE), ("attn_v", 0.25),
                            ("attn_out", 0.25)):
            mat(p + proj + ".weight", rnd(N_EMBD, N_EMBD, scale=scale))
            vec(p + proj + ".bias", rnd(N_EMBD))
        vec(p + "ln1.weight", norm_w(N_EMBD))
        vec(p + "ln1.bias", rnd(N_EMBD))
        mat(p + "ffn_up.weight", rnd(N_FF, N_EMBD))
        vec(p + "ffn_up.bias", rnd(N_FF))
        mat(p + "ffn_down.weight", rnd(N_EMBD, N_FF))
        vec(p + "ffn_down.bias", rnd(N_EMBD))
        vec(p + "ln2.weight", norm_w(N_EMBD))
        vec(p + "ln2.bias", rnd(N_EMBD))
    vec("v.post_ln.weight", norm_w(N_EMBD))
    vec("v.post_ln.bias", rnd(N_EMBD))
    finish(w, out_path)


def main(argv):
    if "--text" in argv:
        write_text(argv[0], "llama", owner="idefics3", seed=TEXT_SEED, vocab=TEXT_VOCAB,
                   plain=("\n", "\n\n"))
        return
    write_mmproj(argv[0], f16="--f16" in argv, edge="--no-edge" not in argv)


if __name__ == "__main__":
    main(sys.argv[1:])
