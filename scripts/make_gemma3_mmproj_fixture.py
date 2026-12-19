#!/usr/bin/env python3
"""Generate the tiny synthetic Gemma 3 vision fixtures: a Gemma 3
mmproj (`clip.projector_type = gemma3`) and the `gemma3` text model
mtmd pairs it with (docs/plans/multimodal.md, step 7).

    PYTHONPATH=/path/to/llama.cpp/gguf-py python3 scripts/make_gemma3_mmproj_fixture.py OUT.gguf
    ... OUT.gguf --f16        # the same tower as `--outtype f16` writes it
    ... OUT.gguf --text       # the gemma3 text model

The images are the Qwen fixtures' (`fixtures/mmproj_images/*.ppm`,
`scripts/make_qwen2vl_mmproj_fixture.py --images`): Gemma 3 resizes
every image to one square, so any image will do, and those three are
not square (31x19 and 105x68 wider than tall, 40x95 taller than wide).

What the mmproj has, read off `tools/mtmd/models/siglip.cpp`,
`mtmd-graph.cpp` (`build_inp`, `build_vit`), `mtmd-model.cpp`
(`load_hparams`, `load_tensors`) and `conversion/gemma.py`
(`Gemma3VisionModel`) at the pin:

  * one patch kernel `v.patch_embd.weight` with its bias, the patches
    in raster order, and a learned `v.position_embd.weight` of one row
    per patch, added as it is (Gemma 3 is not in
    `resize_position_embeddings`' list: the image is always the
    table's square);
  * SigLIP blocks: LayerNorm with weight and bias, split Q/K/V and
    `attn_out` with biases, `ffn_up` / `ffn_down` with biases and the
    tanh GELU (`clip.use_gelu`, which the converter always writes); no
    RoPE, no `v.pre_ln`, a `v.post_ln`;
  * the projector: the patch grid average-pooled by
    `clip.vision.projector.scale_factor` (4 when absent, and the
    converter writes it only when it is not 4), an RMS norm times
    `mm.soft_emb_norm.weight` (the converter has already added
    Gemma's 1), then `mm.input_projection.weight` transposed: the
    file stores it `[n_embd_text, n_embd]` (ggml `ne`), and
    `n_mmproj_embd` is its `ne[0]`. The converter forces it F16 and
    every `.embeddings.` tensor F32 whatever `--outtype` asks.

What makes the candidate forms differ:

  * mean and std differ per channel (Gemma 3 ships 0.5 everywhere), so
    a swapped mean and std, or swapped channels, moves every pixel;
  * the images are not square and the preprocessor letterboxes them
    (`PAD_CEIL`, black, centred) with Pillow's bilinear filter: a
    stretch to the square, the bicubic filter or a pad of another
    colour gives other pixels;
  * a patch of 6 makes the im2col row 108 long, not a multiple of 8,
    for the reason `make_qwen2vl_mmproj_fixture.py` gives;
  * the default pool of 4 over 16x16 patches leaves 4x4 tokens, so a
    pool read across columns instead of rows, or a pool of 2, moves the
    answer; the patch bias and the position table are drawn as wide
    as the weights;
  * Q and K are drawn wide so the attention is far from uniform.

The text model is `gemma3` with three layers, a sliding window of 4
on layers 0 and 2 (`sliding_window_pattern = 2`), layer 1 dense, one
KV head for two query heads, and Gemma's final logit softcap. Its
vocabulary holds `<start_of_image>` and `<end_of_image>`, the markers
libmtmd puts around a Gemma 3 image, and adds BOS. The window is
shorter than an image's 16 rows, so libmtmd's mask for an image
decoded with `llama_set_causal_attn(false)` (every row of the batch
sees every other, past rows only within the window) differs from both
the causal mask and an unwindowed one.

Weights are pseudo-random from fixed seeds so every file is
byte-stable. The goldens are libmtmd's answer
(tools/oracle/mtmd_embd.cpp and mtmd_decode.cpp via
tools/oracle/goldens.tsv), never this script's.
"""

import sys

import numpy as np

import gguf

PATCH = 6
# 16x16 patches; the default pool of 4 leaves 4x4 tokens.
IMAGE_SIZE = 16 * PATCH
N_EMBD = 32
N_HEAD = 2
N_FF = 48
N_LAYER = 2
EPS = 1e-6
# The text model's width: what the input projection writes.
N_EMBD_TEXT = 24
IMAGE_MEAN = [0.5, 0.45, 0.4]
IMAGE_STD = [0.5, 0.55, 0.6]
# The projection's weights at this scale keep its gain near 1 over its
# 32 inputs (an RMS-normed row): see step 3's GELU-table finding.
PROJ_SCALE = 0.18

TEXT_VOCAB = ["<pad>", "<eos>", "<bos>", "<unk>", "<start_of_image>", "<end_of_image>",
              "<start_of_turn>", "<end_of_turn>"]
N_VOCAB = 48


def rng_for(seed):
    rng = np.random.default_rng(seed)

    def rnd(*shape, scale=0.25):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    return rnd


def write_mmproj(out_path, f16=False):
    """`f16` stores every 2-D weight F16 as `--outtype f16` does, except
    what `Gemma3VisionModel.tensor_force_quant` pins: the `.embeddings.`
    tensors (the patch kernel, its bias, the position table) F32 and the
    input projection F16 either way. 1-D tensors are F32 always."""
    rnd = rng_for(0x6E3A)
    w = gguf.GGUFWriter(out_path, "clip")
    w.add_type(gguf.GGUFType.MMPROJ)
    w.add_name("frink-gemma3-mmproj-fixture")
    w.add_file_type(gguf.LlamaFileType.MOSTLY_F16 if f16 else gguf.LlamaFileType.ALL_F32)
    w.add_clip_has_vision_encoder(True)
    w.add_clip_projector_type("gemma3")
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
    # What `Gemma3VisionModel.set_gguf_parameters` writes; no scale
    # factor, since the fixture's is the default 4.
    w.add_vision_use_gelu(True)

    def mat(name, data):
        w.add_tensor(name, data.astype(np.float16) if f16 else data)

    def vec(name, data):
        w.add_tensor(name, data)

    def norm_w(n):
        return (1.0 + rnd(n, scale=0.4)).astype(np.float32)

    n_pos = (IMAGE_SIZE // PATCH) ** 2
    # [c_out, c_in, kh, kw]: ggml's conv kernel ne = [kw, kh, c_in, c_out].
    vec("v.patch_embd.weight", rnd(N_EMBD, 3, PATCH, PATCH, scale=0.5))
    vec("v.patch_embd.bias", rnd(N_EMBD, scale=1.0))
    vec("v.position_embd.weight", rnd(n_pos, N_EMBD, scale=1.0))
    for il in range(N_LAYER):
        p = f"v.blk.{il}."
        vec(p + "ln1.weight", norm_w(N_EMBD))
        vec(p + "ln1.bias", rnd(N_EMBD))
        mat(p + "attn_q.weight", rnd(N_EMBD, N_EMBD, scale=0.8))
        vec(p + "attn_q.bias", rnd(N_EMBD))
        mat(p + "attn_k.weight", rnd(N_EMBD, N_EMBD, scale=0.8))
        vec(p + "attn_k.bias", rnd(N_EMBD))
        mat(p + "attn_v.weight", rnd(N_EMBD, N_EMBD))
        vec(p + "attn_v.bias", rnd(N_EMBD))
        mat(p + "attn_out.weight", rnd(N_EMBD, N_EMBD))
        vec(p + "attn_out.bias", rnd(N_EMBD))
        vec(p + "ln2.weight", norm_w(N_EMBD))
        vec(p + "ln2.bias", rnd(N_EMBD))
        mat(p + "ffn_up.weight", rnd(N_FF, N_EMBD))
        vec(p + "ffn_up.bias", rnd(N_FF))
        mat(p + "ffn_down.weight", rnd(N_EMBD, N_FF))
        vec(p + "ffn_down.bias", rnd(N_EMBD))
    vec("v.post_ln.weight", norm_w(N_EMBD))
    vec("v.post_ln.bias", rnd(N_EMBD))
    vec("mm.soft_emb_norm.weight", norm_w(N_EMBD))
    # HF's `mm_input_projection_weight` is [n_embd, n_embd_text] (`x @ W`);
    # gguf-py writes numpy's shape reversed, so ne = [n_embd_text, n_embd].
    w.add_tensor("mm.input_projection.weight",
                 rnd(N_EMBD, N_EMBD_TEXT, scale=PROJ_SCALE).astype(np.float16))
    finish(w, out_path)


def write_text(out_path):
    """`gemma3` as `conversion/gemma.py` writes it: norms already
    shifted by 1, `key_length` / `value_length`, the sliding window and
    the softcap. No `output.weight`: the head is tied to the embedding,
    as Gemma 3's is."""
    rnd = rng_for(0x6E37)
    n_head, n_head_kv = 2, 1
    head_dim = N_EMBD_TEXT // n_head
    n_ff = 40
    n_layer = 3
    w = gguf.GGUFWriter(out_path, "gemma3")
    w.add_name("frink-gemma3-text-fixture")
    w.add_block_count(n_layer)
    w.add_context_length(256)
    w.add_embedding_length(N_EMBD_TEXT)
    w.add_feed_forward_length(n_ff)
    w.add_head_count(n_head)
    w.add_head_count_kv(n_head_kv)
    w.add_key_length(head_dim)
    w.add_value_length(head_dim)
    w.add_layer_norm_rms_eps(1e-6)
    # A low base on the dense layer and another on the windowed ones,
    # so a position off by a few rows turns every band.
    w.add_rope_freq_base(100.0)
    w.add_rope_freq_base_swa(1000.0)
    w.add_sliding_window(4)
    w.add_sliding_window_pattern(2)
    w.add_final_logit_softcapping(30.0)
    w.add_file_type(gguf.LlamaFileType.ALL_F32)
    add_vocab(w)

    def norm_w(n):
        return (1.0 + rnd(n)).astype(np.float32)

    w.add_tensor("token_embd.weight", rnd(N_VOCAB, N_EMBD_TEXT))
    for il in range(n_layer):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", norm_w(N_EMBD_TEXT))
        w.add_tensor(p + "attn_q.weight", rnd(n_head * head_dim, N_EMBD_TEXT))
        w.add_tensor(p + "attn_k.weight", rnd(n_head_kv * head_dim, N_EMBD_TEXT))
        w.add_tensor(p + "attn_v.weight", rnd(n_head_kv * head_dim, N_EMBD_TEXT))
        w.add_tensor(p + "attn_q_norm.weight", norm_w(head_dim))
        w.add_tensor(p + "attn_k_norm.weight", norm_w(head_dim))
        w.add_tensor(p + "attn_output.weight", rnd(N_EMBD_TEXT, n_head * head_dim))
        w.add_tensor(p + "post_attention_norm.weight", norm_w(N_EMBD_TEXT))
        w.add_tensor(p + "ffn_norm.weight", norm_w(N_EMBD_TEXT))
        w.add_tensor(p + "ffn_gate.weight", rnd(n_ff, N_EMBD_TEXT))
        w.add_tensor(p + "ffn_up.weight", rnd(n_ff, N_EMBD_TEXT))
        w.add_tensor(p + "ffn_down.weight", rnd(N_EMBD_TEXT, n_ff))
        w.add_tensor(p + "post_ffw_norm.weight", norm_w(N_EMBD_TEXT))
    w.add_tensor("output_norm.weight", norm_w(N_EMBD_TEXT))
    finish(w, out_path)


def add_vocab(w):
    tokens = TEXT_VOCAB + [f"tok{i}" for i in range(len(TEXT_VOCAB), N_VOCAB)]
    w.add_tokenizer_model("llama")
    # `Gemma3Model.set_vocab`.
    w.add_add_space_prefix(False)
    w.add_token_list(tokens)
    w.add_token_scores([0.0] * N_VOCAB)
    types = [gguf.TokenType.CONTROL if i < len(TEXT_VOCAB) else gguf.TokenType.NORMAL
             for i in range(N_VOCAB)]
    w.add_token_types([int(t) for t in types])
    w.add_pad_token_id(0)
    w.add_eos_token_id(1)
    w.add_bos_token_id(2)
    w.add_unk_token_id(3)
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
        write_text(out)
        return
    write_mmproj(out, f16="--f16" in argv)


if __name__ == "__main__":
    main(sys.argv[1:])
