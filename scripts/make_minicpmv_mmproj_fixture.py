#!/usr/bin/env python3
"""Writes tiny MiniCPM-V mmproj fixtures (SigLIP's tower and the
`resampler` projector) and the text model their decodes run through.

    PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_minicpmv_mmproj_fixture.py OUT
        [--v25 | --v40 [--head72] | --text | --text-qwen2 | --text-qwen3]

The mmproj has the keys and tensor names
`tools/mtmd/legacy-models/minicpmv-convert-image-encoder-to-gguf.py`
writes at the pin, and what `mtmd-model.cpp` and `models/minicpmv.cpp`
read:

  * SigLIP's tower with the two FFN matrices under each other's names, as
    the old converters have them, every two-dimensional `.weight` and the
    patch kernel F16, and the rest F32;
  * `v.position_embd.weight`: 70x70 rows whatever the image size;
  * `resampler.*`: the queries, `kv`, the attention's four biased
    matrices, three norms and `proj`, all of the text model's width.
    `resampler.pos_embed_k` is a row here where the converter writes 4900:
    the pin requires the tensor and never reads it.

The three files, one version of each kind upstream tells apart:

  * no flag: version 3 (MiniCPM-V 2.6), which states six queries and at
    most six slices. Few queries reach ggml's one-chunk attention kernel;
  * `--v25`: version 2 (MiniCPM-Llama3-V 2.5) with no query count, so 96,
    and its own markers;
  * `--v40`: version 5 (MiniCPM-V 4.0) with no query count, so 64.

`--head72` gives the tower one head of 72, the real tower's width, and a
feed-forward of 96 (#1199). ggml-metal has flash attention for it and not for 8, and a tower
that has one head it cannot take runs the resampler's 128 without it too; and
it multiplies a matrix under 32 columns a row at a time. The tower's matrices
are drawn narrower by the root of their longer rows, so that the activations
keep their size.

What makes the candidate forms differ:

  * slices of about 48x48 in patches of 6. Of at most six, `grid` is cut 3
    across and 2 down, `wide` 4 by 1 and `square` (60x60) is a tie of 1 by
    2 and 2 by 1, the first listed winning; all keep slices that are not
    square, and no slice is 70 patches a side, so a patch's own index,
    the nearest row of the table and the floor upstream takes differ;
  * two heads of 128 in the resampler, so a wrong head split shows;
  * mean and std differ per channel.

The text models are `llama`, as versions 2 and 5 have, `qwen2`, as
MiniCPM-V 2.6 and MiniCPM-o 2.6 have, and `qwen3`, as MiniCPM-V 4.5 and
MiniCPM-o 4.5 have, with one vocabulary holding both
sets of markers; their context takes three slices of 96.

Weights are pseudo-random from fixed seeds so every file is byte-stable.
The text seed, then each decode golden's prompt, was searched for as
`make_idefics3_mmproj_fixture.py` says. The goldens are libmtmd's answer
(tools/oracle/mtmd_embd.cpp and mtmd_decode.cpp via
tools/oracle/goldens.tsv), never this script's.
"""

import sys

import numpy as np

import gguf

from make_pixtral_mmproj_fixture import finish, rng_for, write_text

PATCH = 6
IMAGE_SIZE = 8 * PATCH
POSITIONS = 70 * 70
N_EMBD_TEXT = 256
# The converter's constant for every version.
EPS = 1e-6
IMAGE_MEAN = [0.5, 0.45, 0.4]
IMAGE_STD = [0.5, 0.4, 0.45]
# Pixtral's: a sharper attention amplifies the Metal encoder's half rounding.
QK_SCALE = 0.5

TEXT_SEEDS = {"llama": 0x3D28, "qwen2": 0x3E5A, "qwen3": 0x3D1E}
TEXT_VOCAB = [
    "<unk>", "<s>", "</s>", "</slice>", "<image>", "\n", "<slice>", "<|im_start|>",
    "</image>", "<|im_end|>",
]


def write_mmproj(out_path, version, n_query, stated, head72=False):
    n_embd, n_head, n_ff, n_layer = (72, 1, 96, 2) if head72 else (16, 2, 24, 2)
    from_embd, from_ff = (16 / n_embd) ** 0.5, (24 / n_ff) ** 0.5
    rnd = rng_for(0x3C90 + version)
    w = gguf.GGUFWriter(out_path, "clip")
    w.add_name(f"frink-minicpmv-{version}-mmproj-fixture")
    w.add_bool("clip.has_text_encoder", False)
    w.add_bool("clip.has_vision_encoder", True)
    w.add_bool("clip.has_minicpmv_projector", True)
    w.add_file_type(gguf.LlamaFileType.MOSTLY_F16)
    w.add_string("clip.projector_type", "resampler")
    w.add_int32("clip.minicpmv_version", version)
    w.add_uint32("clip.vision.image_size", IMAGE_SIZE)
    w.add_uint32("clip.vision.patch_size", PATCH)
    w.add_uint32("clip.vision.embedding_length", n_embd)
    w.add_uint32("clip.vision.feed_forward_length", n_ff)
    w.add_uint32("clip.vision.projection_dim", 0)
    w.add_uint32("clip.vision.attention.head_count", n_head)
    w.add_float32("clip.vision.attention.layer_norm_epsilon", EPS)
    w.add_uint32("clip.vision.block_count", n_layer)
    if stated:
        w.add_uint32("clip.minicpmv_query_num", n_query)
        # Not the converter's, but a key the loader reads.
        w.add_uint32("clip.vision.max_slice_nums", 6)
    w.add_array("clip.vision.image_mean", IMAGE_MEAN)
    w.add_array("clip.vision.image_std", IMAGE_STD)
    w.add_bool("clip.use_gelu", True)

    def mat(name, data):
        w.add_tensor(name, data.astype(np.float16))

    def vec(name, data):
        w.add_tensor(name, data)

    def norm(name, n):
        vec(name + ".weight", (1.0 + rnd(n, scale=0.4)).astype(np.float32))
        vec(name + ".bias", rnd(n))

    d = N_EMBD_TEXT
    vec("resampler.query", rnd(n_query, d, scale=1.0))
    vec("resampler.pos_embed_k", np.zeros((1, d), dtype=np.float32))
    mat("resampler.proj.weight", rnd(d, d, scale=1.0 / np.sqrt(d)))
    mat("resampler.kv.weight", rnd(d, n_embd, scale=1.0 / np.sqrt(n_embd)))
    # Sharp enough that the queries tell the patches apart: a row's
    # scores are a sum of 128 products over sqrt(128).
    for proj, scale in (("q", 1.4), ("k", 1.4), ("v", 1.0), ("out", 1.0)):
        mat(f"resampler.attn.{proj}.weight", rnd(d, d, scale=scale / np.sqrt(d)))
        vec(f"resampler.attn.{proj}.bias", rnd(d))
    for ln in ("q", "kv", "post"):
        norm(f"resampler.ln_{ln}", d)

    mat("v.patch_embd.weight", rnd(n_embd, 3, PATCH, PATCH, scale=0.1))
    vec("v.patch_embd.bias", rnd(n_embd, scale=0.5))
    mat("v.position_embd.weight", rnd(POSITIONS, n_embd, scale=1.0))
    for il in range(n_layer):
        p = f"v.blk.{il}."
        for proj, scale in (("attn_q", QK_SCALE), ("attn_k", QK_SCALE),
                            ("attn_v", 0.35), ("attn_out", 0.35)):
            mat(p + proj + ".weight", rnd(n_embd, n_embd, scale=scale * from_embd))
            vec(p + proj + ".bias", rnd(n_embd))
        norm(p + "ln1", n_embd)
        norm(p + "ln2", n_embd)
        # The old converters' names: `ffn_down` is the widening matrix.
        mat(p + "ffn_down.weight", rnd(n_ff, n_embd, scale=0.35 * from_embd))
        vec(p + "ffn_down.bias", rnd(n_ff))
        mat(p + "ffn_up.weight", rnd(n_embd, n_ff, scale=0.35 * from_ff))
        vec(p + "ffn_up.bias", rnd(n_embd))
    norm("v.post_ln", n_embd)
    finish(w, out_path)


def write_minicpmv_text(out, arch, seed):
    # `qwen2.cpp` sizes Q, K and V by the width, so its heads are 64 wide.
    head_dim = None if arch == "qwen2" else 8
    write_text(out, arch, owner="minicpmv", seed=seed, vocab=TEXT_VOCAB, plain=("\n",),
               n_embd=N_EMBD_TEXT, head_dim=head_dim, n_ctx=512)


def main(argv):
    out = argv[0]
    text = {"--text": "llama", "--text-qwen2": "qwen2", "--text-qwen3": "qwen3"}
    arch = next((arch for flag, arch in text.items() if flag in argv), None)
    if arch:
        write_minicpmv_text(out, arch, TEXT_SEEDS[arch])
    elif "--v25" in argv:
        write_mmproj(out, 2, 96, stated=False)
    elif "--v40" in argv:
        write_mmproj(out, 5, 64, stated=False, head72="--head72" in argv)
    else:
        write_mmproj(out, 3, 6, stated=True)


if __name__ == "__main__":
    main(sys.argv[1:])
