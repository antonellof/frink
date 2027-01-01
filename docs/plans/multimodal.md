# Multimodal: image input through an mmproj

Issue #407. Read from llama.cpp at the pin
(`tools/llama_cpp_pin`): `tools/mtmd/` (the library, `models/*.cpp`
for each projector's graph), `convert_hf_to_gguf.py`'s mmproj writers,
`tools/mtmd/mtmd-helper.cpp` (how the text model consumes the
embeddings) and `tools/server/server-common.cpp` (how llama-server
takes an image).

## What upstream does

An image reaches the text model in four stages, each a step below.

1. **Load an mmproj.** A separate GGUF of architecture `clip`
   (`general.type = mmproj`). `clip.projector_type` (or, in files
   that also carry audio, `clip.vision.projector_type`) names one of
   105 projector types (`PROJECTOR_TYPE_NAMES` in `mtmd-impl.h`);
   `clip.vision.*` holds the tower's shape, `v.*` its tensors and
   `mm.*` the projector into the text model's width. The text model
   is a normal GGUF; the mmproj's `clip.vision.projection_dim` must be
   its `n_embd`.
2. **Decode and preprocess.** The server turns an `image_url` into
   bytes (`handle_media`: a `data:image/...;base64,` URI, raw base64,
   `http(s)://` fetched with a 10 MB and 10 s limit to public
   addresses unless `--media-allow-private-urls`, or `file://` only
   under `--media-path`). `mtmd_helper_bitmap_init_from_buf` decodes
   them with Wuffs (`wuffs_image_load_rgb_from_memory`, Wuffs' drop-in
   for `stbi_load_from_memory`; step 5 below) to 8-bit RGB.
   `mtmd_tokenize` then preprocesses per projector: for Qwen,
   `smart_resize` to a multiple of `patch_size * n_merge` within
   `clip.vision.image_{min,max}_pixels`, Pillow-compatible bicubic
   resampling, and per-channel `(x/255 - mean) / std`.
3. **Encode.** `mtmd_encode_chunk` runs the vision tower and the
   projector: one row of `projection_dim` floats per image token.
4. **Decode with the image.** `mtmd_helper_eval_chunk_single` feeds
   those rows to `llama_decode` as embeddings in place of token ids, in
   batches of `n_batch`, between the projector's marker tokens. For
   Qwen-VL the prompt holds `<|vision_start|>`, the image's rows,
   `<|vision_end|>`; the model's own `<__media__>` placeholder marks
   where they go. With M-RoPE (`MTMD_POS_TYPE_MROPE`), image token `i`
   of an `nx` by `ny` grid at position `p0` is at `t = p0`,
   `x = p0 + i % nx`, `y = p0 + i / nx`, and the image advances the
   text position by `max(nx, ny)`, not by its token count.

## Which projector first, and why

**`qwen2vl_merger`** (Qwen2-VL). Its graph (`models/qwen2vl.cpp`) is
the smallest that still has every piece the Qwen family shares:

- the patch embedding is two convolutions summed (a still image is
  Qwen's temporal patch of two identical frames);
- each layer is LayerNorm, Q/K/V with biases, vision M-RoPE (rows on
  the first quarter of each head, columns on the second), full
  bidirectional attention, and a quick-GELU MLP;
- 2x2 patches are merged into one token, then projected by
  `mm.0` (+bias), GELU, `mm.2` (+bias).

The same upstream file serves `qwen2.5vl_merger` (Qwen2.5-VL, the most
used): it adds RMS norm, a SiLU-gated MLP and windowed attention with
its own token permutation, each a parameter of the one tower here
(ADR 0004; step 2, landed). `qwen3vl_merger` has its own upstream graph
(`models/qwen3vl.cpp`): a fused QKV, a patch bias, a learned position
embedding resized per image, and deepstack features fed into the text
model's layers; it is its own tower here, built from the same blocks
(step 3, landed).

### After Qwen (step 7)

The projectors whose text model frink already serves, ranked by the
models that ship an mmproj for them (ggml-org's own conversions and the
most used community ones), and by what each adds:

1. **`gemma3`** (Gemma 3 4B, 12B and 27B; text `gemma3`). Landed
   (below). Gemma 3 is the most used open vision model family after
   Qwen-VL, every size ships an mmproj, and its text tower already
   runs here. Its graph is the smallest left (`models/siglip.cpp`: a
   SigLIP ViT with no rotation and no windows, an average pool, an RMS
   norm and one matrix), and its decode is where the next projectors
   part from Qwen: rows at text positions, one per row, decoded with
   causal attention off (`mtmd_decode_use_non_causal`, which Gemma 4's
   towers share). Landing those two rules here is what later Gemma
   towers reuse.
2. **`pixtral`** (Mistral Small 3.1 and 3.2, Pixtral 12B; text
   `mistral3` and `llama`). A 2D RoPE ViT at the image's own aspect,
   `[IMG_BREAK]` rows between image rows, a patch merger. Landed
   (below).
3. **`mlp`** (LLaVA 1.5 and 1.6 and their fine-tunes; text `llama`).
   The oldest and most fine-tuned family, but its users have largely
   moved to the two above; CLIP with a class token. LLaVA 1.5 and Yi-VL
   landed (below), then LLaVA 1.6 with its tiles (below).
4. **`idefics3`** (SmolVLM, SmolVLM2; text `llama`): the SigLIP tower
   Gemma 3 uses, with a pixel shuffle and image tiling. Landed (below),
   the first projector whose image is several chunks.
5. **`internvl`** (InternVL 2.5 and 3; text `qwen2`): the same ViT with
   a class token and layer scales, and a grid of tiles chosen per image.
   Landed (below).
6. **`resampler`** (MiniCPM-V 2.5 to 4.5 and MiniCPM-o; text `llama`,
   `qwen2` and `qwen3`): SigLIP over slices that are not square, and
   learned queries that make every slice the same number of rows. Landed
   (below).
7. **`muse-glimmer`** and **`muse-glimmer-1.5`** (Muse Glimmer; text
   `muse-glimmer`): a ViT whose blocks look within windows but for every
   fourth. Landed (below).

## Steps

1. **The Qwen2-VL vision tower, held to libmtmd (this step, #407).**
   The mmproj loader, preprocessing on an already decoded RGB buffer,
   and the encoder on the host CPU, with mtmd goldens. No image input
   anywhere yet: the CLI and server refuse it and name this file.
2. **Qwen2.5-VL's merger** (landed, below): RMS norm, the SiLU-gated
   MLP, window attention (`n_wa_pattern`, the window permutation and
   its inverse).
3. **Qwen3-VL's merger** (landed, below): patch bias, the resized
   learned position embedding, deepstack.
4. **Decode with an image**: the `qwen2vl` and `qwen3vl` text
   architectures served as text models first (4a, landed, below;
   Qwen2.5-VL's text tower is `qwen2vl`), then M-RoPE positions for
   embedding rows, the marker tokens and batching, held to libmtmd +
   libllama through an image (4b, landed, below; the oracle feeds the
   same image through `mtmd_helper_eval_chunks`).
5. **Image decoding and the front ends**: a PNG and JPEG decoder held
   to Wuffs' bytes and `--mmproj` and `--image` on the CLI (5a, landed,
   below), then `image_url` on chat completions, Responses and Messages
   with upstream's URL rules (5b, landed, below).
6. **The GPU backends**: decoding through an image on the device
   bodies, Metal first (6a, landed, below), then CUDA, ROCm and Vulkan;
   then the vision encoder on the GPU, Metal first (6b, landed, below),
   then CUDA, each against the CPU encoder.
7. **The other projectors**, ranked by the models that use them
   ("After Qwen" above): Gemma 3 first, then Pixtral, LLaVA 1.5 and,
   with images cut into tiles, Idefics3, InternVL, LLaVA 1.6 and
   MiniCPM-V, then Muse Glimmer (all landed, below).
8. **Several images per prompt** (landed, below): the oracle takes N
   images interleaved with text, and the library, the CLI and the
   server decode them on the CPU and on Metal.

## What is refused

Every projector string the pin names, other than `qwen2vl_merger`,
`qwen2.5vl_merger`, `qwen3vl_merger`, `gemma3`, `pixtral`, `mlp`,
`idefics3`, `internvl`, `resampler`, `muse-glimmer` and `muse-glimmer-1.5`,
is refused with that string and this file named
(`frink_models::mmproj::projector`, held to upstream's table by its
tests). `qwen2.5o` (Qwen2.5-Omni) is listed as upstream writes it;
upstream renames it to `qwen2.5vl_merger` for the vision tower, but an
Omni file also carries the audio tower, and it stays refused by its own
string. A string the pin does not name is refused as unknown.

`ldp`, `ldpv2`, `adapter`, `ling3vl`, `step3vl`, `gemma3nv`,
`gemma3na`, `gemma4v`, `gemma4a`, `gemma4uv`, `gemma4ua`, `phi4`,
`ultravox`, `llama4`, `qwen2a`,
`qwen3a`, `fish_rt_a`, `glma`, `higgs_audio`, `vibevoice_asr`,
`qwen2.5o`, `voxtral`, `voxtral_rt`, `meralion`, `musicflamingo`,
`lfm2`, `lfm3vl`, `d1omni_v`, `kimivl`, `paddleocr`, `lightonocr`,
`cogvlm`, `janus_pro`, `dots_ocr`, `dots3note_v`, `dots3note_a`,
`deepseekocr`, `deepseekocr2`, `deepseek4v`, `deepseek41v`, `lfm2a`,
`d1omni_a`, `lfm3a`, `glm4v`, `glm5v`, `youtuvl`, `yasa2`, `kimik25`,
`kimik31`, `nemotron_v2_vl`, `nemotron_omni`, `exaone4_5`,
`hunyuanvl`, `hy_v4_flash`, `minicpmv4_6`, `minicpmv4_7`,
`minicpm_ocr_1_0`, `granite_speech`, `nemotron_transcribe`,
`cohere_asr_v2`, `mimovl`, `magevl`, `minimax_m3`, `granite4_vision`,
`mimo_audio`, `parakeet`, `qwen3tts_spkenc`, `qwen3tts_gen`,
`pockettts_spkenc`, `pockettts_gen`, `moshi`, `moshi_gen`, `soprano`,
`kokoro`, `tiny_voca`, `lfm3a_gen`, `drama3_gen`, `zonos3_gen`,
`zonos3_spkenc`, `yue2_gen`, `voxcpm2_gen`, `voxcpm2_spkenc`,
`reverb_gen`, `reverb_spkenc`, `minimax_music3_gen`, `fish_s2_gen`,
`fish_s2_spkenc`, `sensenova_u1`, `cohere2v`,
`muse-spark-audio`, `chatterbox`, `chatterbox_spkenc`, `inkling2v`.

`dots3note_v` and `dots3note_a` are the images and audio of dots3-note, whose
text model runs (#1152, [`mla-dsa.md`](mla-dsa.md)). So do the text models of
`paddleocr`, `deepseekocr`, `deepseekocr2` and `cogvlm` (#1254).

Within a `qwen2vl_merger` file, what upstream's Qwen2-VL graph never
reads, or reads for a variant not built, is refused by name rather
than ignored: `clip.vision.n_wa_pattern` above 0 (upstream's input
setter writes no window index for Qwen2-VL), `use_gelu` or `use_silu`
(the MLP is quick-GELU), grouped K/V heads, a head width not divisible
by 4, a patch bias, a class embedding, a fused QKV, a gated MLP, a
weight type other than F32, F16, BF16 or Q8_0, a patch kernel other
than F32 or F16 (the converter never writes one; see "Q8_0 and BF16
mmprojs as landed"), and any tensor the tower does not consume. Within a `qwen2.5vl_merger` file the same, except that the
FFN must be what the converter writes: `clip.use_silu` with an
`ffn_gate` in every block (`use_gelu`, neither key, or a block without
its gate are graphs not built and refused by name), and
`clip.vision.n_wa_pattern` is required, as upstream requires it. Keys
that are dead upstream stay dead: for Qwen2.5-VL that includes
`clip.vision.window_size` and `clip.vision.wa_layer_indexes`, which its
loader never reads (the window is always upstream's 112 pixels).

Within a `qwen3vl_merger` file: the block FFN must be the ungated GELU
the converter writes (`clip.use_gelu`; neither key, `use_silu`, or an
`ffn_gate` are refused by name), the QKV must be fused (a split
`attn_q` is an unread tensor, a missing `attn_qkv` invalid), the heads
must tile the width (the graph views the fused QKV at multiples of
`n_embd`), `clip.vision.n_wa_pattern` above 0 is refused (the graph has
no window code), a deepstack block must carry all six of its tensors,
and a deepstack tensor for a block without `fc1`, or past the last
block, is an unread tensor. The patch bias and the position table are
required (the graph asserts both), the table F32 (`ggml_interpolate`
takes nothing else) and square. `clip.vision.is_deepstack_layers` is
dead upstream (libmtmd finds deepstack blocks by their tensors) and
stays dead.

Within a `gemma3` file: the block FFN must be the ungated GELU the
converter writes (`clip.use_gelu`; neither key or `use_silu` are
refused by name, and so is an `ffn_gate`), the Q, K and V must be
split (a fused `attn_qkv` is refused by name), grouped K/V heads, a
class embedding and a second patch kernel are refused, and so is a
`clip.vision.projector.scale_factor` that does not tile the patch grid
(upstream's pool would drop the patches past the last whole window
while its token count still counts them). `mm.input_projection.weight`
must be F32 or F16 (the converter pins it to F16; any other type is
refused by name), and it and `mm.soft_emb_norm.weight` are required, as
upstream requires them. The patch bias, the position table, `pre_ln`,
`post_ln` and every block's biases are optional, as upstream's loader
reads them. Any tensor the tower does not consume is refused.

Within a `pixtral` file: the block FFN must be the SiLU-gated one the
converter writes (`clip.use_silu` and an `ffn_gate` in every block;
`use_gelu`, neither key, or a block without its gate are refused by
name), the Q, K and V split (a fused `attn_qkv` is refused), no grouped
K/V heads, no class embedding, no position table (the graph adds none:
an unread tensor), and the head width a multiple of 4 (two NORM ropes of
`d_head / 2`). `clip.vision.preproc_image_size` selects upstream's
longest-edge preprocessor (`mtmd-model.cpp:510-518`, written only by the
Nemotron embedding conversion) and is refused by name. A
`clip.vision.spatial_merge_size` above 1 without `mm.patch_merger.weight`
is refused (upstream's graph would emit every patch while its token
count divides by the merge), and a merge of 0 is invalid. With the
merger, `mm.input_norm.weight` is required (the graph multiplies by it
unchecked); `v.token_embd.img_break`, `mm.1.weight` and `mm.2.weight`
are required, as upstream requires them; `v.patch_embd.bias`,
`v.pre_ln`, `v.post_ln`, every block's biases and the `mm.1` and `mm.2`
biases are optional, as upstream reads them. Any tensor the tower does
not consume (`mm.patch_merger.bias`, which the loader never reads) is
refused.

Within an `mlp` file: a `clip.vision.image_grid_pinpoints` entry that is
not whole tiles or is larger than an image may be ("Step 7 as landed:
LLaVA 1.6"), more than one `clip.vision.feature_layer`
(upstream stacks their hidden states side by side, Granite Vision's
form), `clip.use_silu`, an `ffn_gate`, a fused `attn_qkv`, grouped K/V
heads and a second patch kernel are refused by name, and so is any
tensor the tower does not consume. The row-end embedding is the one
exception, as `v.image_newline` (the loader reads it and no `mlp` graph
uses it) or in the script's own spelling, `model.image_newline`: it is
accepted and not read. With `mm.3.weight` in the file the
projector is Yi-VL's (`PROJECTOR_TYPE_MLP_NORM`, which has no string of
its own) and `mm.0`, `mm.1`, `mm.3` and `mm.4` are required, weight and
bias; without it `mm.0` and `mm.2` are, as upstream requires them. The
position table is required (the graph adds it unchecked), F32, F16 or
BF16 (`ggml_get_rows` widens it), with a row per patch and one for the
class token. `v.class_embd`, the patch bias, `v.pre_ln`, `v.post_ln` and
the blocks' biases are optional. A feature layer past `block_count` is
invalid.

Within an `idefics3` file: see "Step 7 as landed: Idefics3". Within an
`internvl` file: see "Step 7 as landed: InternVL", and within a
`resampler` one "Step 7 as landed: MiniCPM-V". Within a Muse Glimmer
file: see "Step 7 as landed: Muse Glimmer".

## Step 1 as landed

- `crates/frink-models/src/mmproj/`: `projector.rs` (the 105 names),
  `config.rs` (the loader and its refusals; upstream's legacy swap of
  `ffn_up` and `ffn_down` when `ffn_down`'s input is the embedding
  width), `preprocess.rs` (`smart_resize`, Pillow's bicubic in its
  22-bit fixed point, normalisation), `ops.rs` (LayerNorm, the F16
  products, GELU, quick GELU and the vision M-RoPE, each in ggml's
  per-ISA order), `qwen2vl.rs` (the encoder).
- `frink_core::attention::ggml_fa::bidirectional`: ggml's CPU flash
  attention with no mask (K and V cast to f16, the one-chunk kernel
  below 64 query rows and the tiled one from 64), sharing the causal
  kernels' code through a `Visible` parameter.
- `--image`, `--mmproj` and the rest of llama.cpp's media flags did not
  parse (until step 5a); the error names this file. An `image_url` part is a 501 that
  names it. The text-only load of a model whose directory holds an
  mmproj warns and names it.

### The oracle

`tools/oracle/mtmd_embd.cpp`, built by `tools/oracle/llama_build.sh`
against libmtmd at the pin, prints `mtmd_encode_chunk`'s rows for one
image through the public path (`mtmd_tokenize` on the default marker,
then encode). `tools/oracle/goldens.tsv` rows of kind `mtmd` make
`scripts/oracle.sh` regenerate the goldens in
`crates/frink-models/tests/common/mmproj_qwen2vl_goldens.rs` with the
rest.

The fixtures come from `scripts/make_qwen2vl_mmproj_fixture.py`:
an F32 mmproj, the same in F16, a refused mmproj (Qwen2.5-VL at
step 1, Qwen3-VL at step 2, Qwen2.5-Omni's `qwen2.5o` since step 3),
the `qwen2vl` text model mtmd needs
beside it, and two PPM images, one through `smart_resize`'s minimum branch and one through its
maximum branch (140 patches: the tiled attention kernel). The patch is
6 so the im2col row (108) is not a multiple of 8, as Qwen2-VL's (588)
is not; at a multiple of 8 an F16 patch kernel takes ARM's FP16
`tinyBLAS`, which accumulates in f16, while x86 takes the f32 one, and
the goldens would be one ISA's answer only. The text model is listed in
`tools/oracle/fixtures.tsv` as `match` since step 4a served `qwen2vl`
(it was `refused` until then); the mmproj files as `both-fail`, since
libllama does not load a `clip` file.

### Golden match

On an M5 Max (arm64 macOS), against libmtmd built there at the pin,
every value of all three goldens matches bit for bit (max |delta| 0),
and so does every intermediate tapped along the way (`MTMD_EMBD_TENSOR`:
im2col, the patch sum, the first LayerNorm, rotated Q, attention out,
each layer's output). That needed ggml's LayerNorm as macOS builds it
(Accelerate's `vDSP_sve`, `vDSP_vsadd`, `vDSP_measqv`, which frink
calls by name there) and the F16 product forms per ISA.

The committed goldens are CI's answer (x86-64 AVX2 Linux). frink
follows that build's forms on x86, but a macOS run is then held to an
x86 answer: their LayerNorm variances are summed in different orders
(Accelerate against `ggml_vec_cvar_f32`'s eight lanes). Running frink
on the M5 Max with the portable variance in place of Accelerate's
moves the embeddings (values up to about 27) by up to 6.7e-4 (small
image), 3.0e-5 (F16) and 2.2e-3 (large image, where a few K values
round to the other f16 neighbour and attention amplifies it). The
test tolerance is 5e-3, about twice the worst of those. Each sabotage
of the tower's structure moves the answer by 7 or more, and dropping
the f16 cast of K and V in the tiled kernel by 2.5 times the
tolerance:

| sabotage | largest difference from the golden |
|---|---|
| mean and std swapped | 13.7 |
| the 2x2 merge permutation skipped (raster order) | 19.2 |
| rows and columns swapped in the vision M-RoPE | 7.2 |
| the second patch kernel dropped | 20.4 |
| K and V not cast to f16 (tiled kernel, large image) | 1.3e-2 |

### Deviations

Listed in ADR 0009's table: on an aarch64 build without FP16 vector
arithmetic ggml multiplies F16 by F16 with `vec_dot`, where frink
takes the FP16 `tinyBLAS` on every aarch64 host; and `gelu_quick` runs
in 16 lanes on AVX-512 where frink uses 8.

## Step 2 as landed

Qwen2.5-VL is the Qwen2-VL tower with parameters
(`frink_models::mmproj::config`), read off `models/qwen2vl.cpp`,
`mtmd-model.cpp` and `mtmd-subcontext.cpp` at the pin:

| upstream | frink |
|---|---|
| `norm_t = NORM_TYPE_RMS` for `PROJECTOR_TYPE_QWEN25VL`, every norm (ln1, ln2, the merger's `ln_q`) | `VisionHparams::norm`, `NormKind::Rms`: `ggml_rms_norm`'s in-order f64 sum of squares (`frink_core::matmul::rms_scale`, the text path's), then weight and bias |
| `build_ffn` with `ffn_gate` and `FFN_SILU` (`clip.use_silu`): `ggml_swiglu_split(gate, up)` | `BlockFfn::SwiGlu { gate }` in each `VisionLayer`, so a gate and the op cannot disagree; `frink_core::matmul::swiglu` |
| `n_wa_pattern > 0`: layer `il` attends fully when `(il + 1) % n_wa_pattern == 0`, through a window mask otherwise | `VisionHparams::window` (`WindowAttention::is_full`) |
| the window: `attn_window_size` (never read for 2.5, so 112) `/ patch_size / 2` merged tokens a side, windows from the top left in raster order, the edge ones clipped, each window's tokens in raster order (`window_idx`, `inv_window_idx`) | `WindowOrder` in `mmproj/qwen2vl.rs`, its unit test a transcription of upstream's loop and position table |
| after `pre_ln`, `ggml_get_rows(inpL as rows of 4 * n_embd, inv_window_idx)`; the positions written at the gathered index | `WindowOrder::gather`; each token's M-RoPE position is the patch it came from |
| the mask: f16, `0` inside the token's window and `-inf` (f32 lowest) elsewhere, into `ggml_flash_attn_ext` | `bidirectional_attention(..., Some(window_ends))`: `Visible::Blocks` in the same two kernels, chosen by the total row count as ggml chooses; the one-chunk kernel folds only the window's keys (ggml skips a `-inf` key), the tiled one masks per key with its 64-key tiles still aligned to row 0 |
| after the merger, `ggml_get_rows(embeddings, window_idx)` | `WindowOrder::scatter`, the rows back in raster order |

The fixture (`--qwen25vl`) has a patch of 14 (Qwen2.5-VL's), so a
window is 4 merged tokens a side; three layers with `n_wa_pattern = 2`
(0 and 2 windowed, 1 full); RMS weights away from 1; and an
independent gate. Two images: `wide.ppm` (to 168x56: 48 rows, the
one-chunk kernel, two windows) and `grid.ppm` (to 168x140: 120 rows, the
tiled kernel, four windows clipped on both edges).

### Golden match

On the M5 Max, against libmtmd built there at the pin, both goldens
match bit for bit (max |delta| 0 over values up to 18.5). The committed
goldens were written from that arm64 build; CI's oracle (x86-64 AVX2
Linux) will rewrite them, as it did step 1's, by up to about 2e-3 (its
tolerance rewrites anything over 3e-5), and the rewritten values are
the ones to keep (ADR 0011). The x86 spread should be smaller than step
1's: no LayerNorm (the variance order was most of step 1's spread), and
the RMS sum is scalar f64 on every build. What remains per ISA is the
F32 products, the tiled softmax's exponential sum (ADR 0009's x86
attention row) and SwiGLU's lanes (its SwiGLU row; the fixture's FFN of
48 has no tail). The test tolerance stays 5e-3. Each sabotage moves the
answer by 4.6 or more:

| sabotage | wide | grid |
|---|---|---|
| windows not gathered (positions and mask as before) | 21.0 | 17.9 |
| the inverse reorder skipped (rows left in window order) | 19.4 | 18.0 |
| the full-attention layer windowed too | 4.6 | 8.0 |
| the gate dropped (`silu(up)`) | 14.6 | 16.7 |
| LayerNorm in place of RMS norm | 12.9 | 16.1 |

Positions taken in the gathered order instead of from their source
patch fail the goldens too; the window order's own unit tests fail on a
window read column by column, and the kernel's on a query that sees past
its window's start or a one-chunk query that sees every key.

## Step 3 as landed

Qwen3-VL is its own tower (`frink_models::mmproj::qwen3vl`,
`Qwen3VlVision`), as upstream builds it in its own graph, from blocks it
shares with Qwen2-VL (`frink_models::mmproj::graph`, the blocks of
`mtmd-graph.cpp`): the temporal-merge patch embedding and its 2x2 merge
order, one ViT block (`VisionLayer::forward`, its QKV a `Qkv::Split`
or `Qkv::Fused`, its FFN a `BlockFfn`), the GELU merger MLP and
`resize_position_embeddings`. The loader is the Qwen2-VL one
(`load_tower`), parameterised by projector. Read off
`models/qwen3vl.cpp`, `mtmd-graph.cpp`, `mtmd-model.cpp`,
`mtmd-subcontext.cpp`, ggml's `ggml_compute_forward_upscale_f32` and
`conversion/qwen3vl.py` at the pin:

| upstream | frink |
|---|---|
| `build_inp_temporal_merge` (both halves of the Conv3D), the 2x2 merge permutation, then `+ patch_bias` | `temporal_merge_patches`, then the bias per channel |
| `resize_position_embeddings(BILINEAR \| ALIGN_CORNERS)`: the `(int) sqrt(ne[1])`-sided table as is when the patch grid is its square, else `ggml_interpolate` to `nx` by `ny` patches; F32 only | `graph::resize_position_embeddings`, `ops::interpolate_bilinear_align_corners`: step `(out-1)/(in-1)` in f32 (`out/in` when a side is 1), source `i / step` with no half-pixel offset, floor and neighbour clamped, weight clamped to [0, 1], the four taps contracted as clang does |
| the resized table put in the merge order (`cont_4d`, `reshape_4d`, `permute(0, 2, 1, 3)`) and added after the bias | `PatchGrid::to_merge_order`, then added |
| the vision M-RoPE still applied (`ggml_rope_multi`, `GGML_ROPE_TYPE_VISION`, sections of `d_head / 4`), positions written by the same input setter case as Qwen2-VL | the same `VisionRope` and rope positions (`rope_positions`): the learned table is added once at the input, the rotation runs in every block |
| `attn_qkv` + `qkv_b`, Q, K, V viewed at offsets 0, `n_embd`, `2 * n_embd` | `Qkv::Fused`, split per row; a file whose heads do not tile `n_embd` refused |
| LayerNorm everywhere (`NORM_TYPE_NORMAL`), no `pre_ln` in the converter's output | `NormKind::Layer` |
| `build_ffn(up, up_b, NULL, NULL, down, down_b, hparams.ffn_op)` with `FFN_GELU` from `clip.use_gelu`; Qwen3-VL is not in the legacy up/down swap | `BlockFfn::Gelu` (`ggml_gelu`, the f16 table); no swap |
| deepstack: block `il` with `v.deepstack.il.fc1.weight`; its output (before any final norm) viewed as rows of `4 * n_embd`, LayerNorm with its own weight and bias, `fc1`, GELU, `fc2`; concatenated in block order | `Deepstack { layer, norm, mlp }`, run right after its block |
| `post_ln` (HF's `merger.norm`), `mm.0`, GELU, `mm.2`, then `ggml_concat(embeddings, deepstack_features, 0)` | the shared merger; each row the main merger's values, then each deepstack block's |
| `n_mmproj_embd = mm_1_b->ne[0] * (1 + n_deepstack_layers)`, checked against the text model's `llama_model_n_embd_inp` (`n_embd * (1 + n_deepstack_layers)`) | `Qwen3VlVision::n_embd_out`; a deepstack `fc2` of another width is invalid |

The image preprocessing is Qwen2-VL's (`mtmd_image_preprocessor_qwen3vl`
inherits `dyn_size` for still images; only video frames differ).

The fixture (`--qwen3vl`) keeps the Qwen2-VL fixture's patch of 6 and
widths, with three blocks, deepstack on blocks 0 and 2 (not adjacent,
so a feature taken one block off is seen), a 10x10 position table, a
patch bias as wide as the weights, and merger weights (main and
deepstack) at 0.1 for the reason below. Its text model
(`--text-qwen3vl`) is a `qwen3vl` with `n_deepstack_layers = 2`, so
libmtmd accepts rows of 72, and three layers. It needs more layers than
deepstack layers. The graph adds deepstack slice `il + 1` after layer
`il`, and after the last layer the rows are already reduced to the
output ids, so with two layers libllama aborts in
`llm_build_qwen3vl` (`GGML_ASSERT(ggml_can_repeat(b, a))`,
`ggml.c:2145`). Step 4's text side has to keep that shape in mind.
The images are step 1's: `small.ppm` goes to 8x6 patches (the table
shrunk on both axes, by different factors) and `large.ppm` to 14x10
(stretched across, resized down to its own height: the resize runs
unless both sides match).

### Golden match

On the M5 Max, against libmtmd built there at the pin, both goldens
match bit for bit (max |delta| 0). The committed goldens are CI's (x86-64
AVX2 Linux, gcc), as ADR 0011 requires.

The first fixture had its merger weights at the generator's default
0.25, and there the two libmtmd builds disagreed with each other by
1.78e-3 on `small.ppm` and 1.04e-2 on `large.ppm`. x86 frink tracked
x86 libmtmd through that split. CI's x86 test compared it with the arm64
goldens then committed and reported max |delta| 1.0411739e-2 at value
443. The x86 oracle's rewrite moved that same value by the same
1.0411739e-2. So frink was not following the wrong ggml path on either
host. The arm64 and x86 builds of ggml are each followed (the
LayerNorm variance order, the softmax lanes, the tinyBLAS forms, ADR
0009), and the split comes from how this graph amplifies their last
bits:

- `ggml_gelu` rounds its input to f16 and reads a table, on every ISA
  (`GGML_GELU_FP16`).
- A last-bit difference that crosses an f16 rounding boundary moves
  that GELU output by a whole f16 step, 2^-8 for an input between 2
  and 4.
- At 0.25, each merger layer then multiplied the jump by about 2.8.

Measured on the M5 Max by running frink with one of the real x86
forms, the portable LayerNorm variance order in place of Accelerate's,
on the 0.25 fixture:

| GELU | main merger | deepstack 0 | deepstack 2 |
|---|---|---|---|
| `ggml_gelu`, the f16 table | 3.8e-3 | 9.9e-4 | 2.6e-3 |
| the same expression in f32, input not rounded | 1.5e-5 | 5.2e-6 | 2.8e-5 |

The same last-bit change, 250 times larger through the f16 table. No
frink form can remove it: frink must take each host's ggml form, and
the jump is ggml's. With the merger weights at 0.1 (a gain near 1),
that same LayerNorm change moves the embeddings by 3.5e-4 and 7.7e-4.
The two libmtmd builds now differ by 4.3e-4 (small) and 1.7e-3
(large): arm64 frink against CI's x86 goldens, held by the same 5e-3
as every other mtmd golden.

If a fixture or a real checkpoint (step 4's logits) needs a gain that
puts the hosts' split past the tolerance, the next step is per-host
goldens, not a looser tolerance:

- `goldens.tsv` would grow a host column.
- The test would pick the golden for its `target_arch`.
- An arm64 oracle job would keep the arm64 rows honest.

That is a CI change, outside this step.

The bilinear taps' contraction is the one form frink does not follow
per host. gcc may contract the expression otherwise (ADR 0009). Summed
with no fused multiply-add, the taps move the 0.25 fixture's small-image
embeddings by 1.9e-3; the large image's resize keeps its height, so
there it moves nothing. Each sabotage moves the answer by 1.26 or more,
over 250 times the tolerance:

| sabotage | small | large |
|---|---|---|
| the table not resized (its first rows read as is) | 1.75 | panics: 100 rows for 140 patches |
| half-pixel centres (aligned corners off) | 1.26 | 1.48 |
| deepstack rows left zero | 4.38 | 4.75 |
| deepstack from the block's input (one block early) | 2.18 | 2.23 |
| deepstack from the next block's output (one block late) | 1.74 | 1.56 |
| deepstack norm over `n_embd` rows instead of merged rows | 1.94 | 2.29 |
| the patch bias dropped | 1.59 | 3.05 |
| a gated FFN (`gelu(up) * up`) | 2.76 | 2.29 |

`interpolate_bilinear_align_corners`'s unit test fails with half-pixel
centres, and the variant test with the Qwen3-VL window refusal or the
deepstack completeness check removed.

## Step 4a as landed

`qwen2vl` (Qwen2-VL and Qwen2.5-VL: `conversion/qwenvl.py:14-22`
writes both text towers as this one architecture, so there is no
`qwen25vl` text architecture upstream and no fixture for one) and
`qwen3vl` are served as text models on the generic path
(`frink_models::models::qwen2vl`, `frink_models::models::qwen3vl`),
each with libllama goldens and a 32-step greedy decode. No image
input, no embedding rows, no new flags. Read off `src/models/qwen2vl.cpp`,
`src/models/qwen3vl.cpp`, `llama-batch.cpp`, `llama-graph.cpp`
(`build_inp_embd`, `build_rope_impl`, `llm_graph_input_pos`) and
ggml's `ggml_mrope_cache_init` at the pin:

| upstream | frink |
|---|---|
| `qwen2vl`: MROPE, `qwen3vl`: IMROPE, whatever the file says (`llama-model.cpp:4070-4082`); `rope.dimension_sections` REQUIRED, read by `get_key_or_arr(..., 4, true)` | `crate::mrope::MROPE_READERS` rows; `read_sections` reads the array of four or the repeated scalar and refuses every throw; a file without the key is refused |
| a token's position streams are `[p, p, p, 0]` (`llama-batch.cpp:205-216`); `rope_section_order` only permutes embedding rows (`llama-graph.cpp:270-302`) | text positions only |
| `ggml_mrope_cache_init`: band `k` takes stream `t`, `h`, `w` or `e` by `k % (s0 + s1 + s2 + s3)` (contiguous for MROPE, interleaved for IMROPE), each stream's angle the same running product as NEOX's | `crate::mrope::band_stream` (the one table, step 4b): a band on `t`, `h` or `w` is NEOX's band at `p`; a band on `e` is at position 0, unrotated, spelled as a per-band divisor of `+inf` folded into `ModelConfig::rope_freqs` (`MropeRotation::text_divisors`), `angle / inf = 0` on every body |
| `GGML_ASSERT` that one of the first three sections is nonzero and that they sum to at most the head; `GGML_ASSERT(n_embd_head == n_rot)` in both graphs | refused by name |
| `qwen3vl`: per-head Q and K RMS norms before RoPE, both REQUIRED | `QkNormStyle::PerHead`, as `qwen3` |
| `qwen3vl` deepstack: the input row is the embedding padded with zeros to `n_embd * (1 + n_deepstack_layers)` (`ggml_pad`, `llama-graph.cpp:2955-2957`), slice `il + 1` added after layer `il` (`qwen3vl.cpp:150-154`) | no add for a token: `x + 0.0` is `x` |
| `qwen3vl`: `n_deepstack_layers` at least the layer count aborts on a multi-token prompt; an `output.weight` narrower than the vocabulary gets `-inf` logits PREPENDED (the TTS and aligner heads), a wider one throws | refused by name |
| `qwen2vl`: `output.bias` created and never added (`qwen2vl.cpp:16,125`) | no converter writes one; a file carrying it is refused as an unread tensor |

Whether a band lands on `e` depends on the sections. Qwen2-VL's and
Qwen2.5-VL's `[16, 24, 24, 0]` put none there, and neither do
Qwen3.5's `[11, 11, 10, 0]` over 32 bands, so for them the rotation is
NEOX bit for bit. Qwen3-VL's `[24, 20, 20, 0]` under the interleave
puts bands 61 and 62 of 64 there: their sectors are past `3 * 20` in
the `h` and `w` slots. Hugging Face rotates them on `t`; libllama
leaves them unrotated on a text prompt, and frink follows libllama. At
Qwen3-VL's base of 5e6 those two bands turn by `p * 5e6^(-61/64)`, about
4e-7 rad per position, so the two forms are close on short prompts
and drift apart with length.

### Proof

On the M5 Max, against libllama built there at the pin:

- **M-RoPE with no band on `e` is NEOX bit for bit.**
  `qwen2vl_text_tiny`'s `[2, 2, 2, 0]` and the same file with `[6, 0,
  0, 0]` (every band on `t`) give byte-identical first-token logits.
- **A band on `e` is unrotated.** Two new fixtures put one there in a
  band that turns (a base of 100 over 6 bands):
  `qwen2vl_sections_tiny` (`[1, 2, 1, 1]`, MROPE: sectors `t h h w e`,
  band 4) and `qwen3vl_sections_tiny` (`[3, 1, 1, 0]`, IMROPE: sectors
  `t h w t e`, band 4, the shape of the real Qwen3-VL case). frink
  matches both (KL 1e-14 on the first token, a 32-step decode MATCH).
  With that band rotated (plain NEOX), or with the other mode's rule
  (the IMROPE rule leaves band 3 of `[1, 2, 1, 1]` at 0, the MROPE
  rule none of `[3, 1, 1, 0]`), the decode goes WRONG within the 32
  steps, and the logits move by 0.12 to 0.61.
- **The deepstack adds of a text prompt are a bitwise no-op in
  libllama.** `qwen3vl_text_tiny` (`n_deepstack_layers = 2`) and the
  same file without the key give byte-identical first-token logits and
  32-step decodes.

| fixture | KL(llama \|\| frink), first token | max \|delta\| | 32-step decode |
|---|---|---|---|
| `qwen2vl_text` | 7.8e-14 | 1.1e-6 | MATCH |
| `qwen2vl_sections` | 7.1e-14 | 9.5e-7 | MATCH |
| `qwen3vl_text` | 3.2e-13 | 2.1e-6 | MATCH |
| `qwen3vl_sections` | 1.3e-13 | 1.3e-6 | MATCH |

The committed goldens are CI's (ADR 0011).

`qwen3vlmoe` (`frink_models::models::qwen3vlmoe`) is `qwen3vl` with
`qwen3moe`'s routed FFN, one row in `MROPE_READERS` and no code of its own.
Its two fixtures (`--text-qwen3vlmoe`, one with a band on `e`) match on the
first token and over 32 steps (worst 1.4e-6).

The divisor is a text-only device: an image row's `t`, `h` and `w`
differ. Step 4b rotates those rows per stream from the same table.

## Step 4b as landed

A prompt holding `<__media__>` and one image is decoded through the
`qwen2vl` or `qwen3vl` text tower from the library
(`frink_models::mmproj::decode`: `VisionTower::encode_image`,
`tokenize`, `eval_chunks`; `Decoder::forward_embd_batch` under them),
on the host CPU, and held to libmtmd + libllama. No flag reached it at
this step (the CLI's `--image` came with step 5a). Read off `mtmd.cpp`,
`mtmd-helper.cpp`, `mtmd-helper-common.h`, `llama-batch.cpp`,
`llama-graph.cpp`, `llama-kv-cache.cpp`, `llama-model.cpp` and ggml's
`ggml_mrope_cache_init` at the pin:

| upstream | frink |
|---|---|
| `mtmd_tokenize`: the prompt split at the marker, empty pieces dropped, each text piece tokenized on its own (`add_special` off); the image wrapped in `img_beg` / `img_end` (`<|vision_start|>`, `<|vision_end|>` for all three Qwen mergers, `mtmd.cpp:1120-1136`), tokenized with specials parsed and joined to the neighbouring text chunks; BOS in front where the vocabulary adds one | `mmproj::decode::tokenize`, the chunks compared line for line with the dumper's |
| `mtmd_image_tokens_get_decoder_pos` (`MTMD_POS_TYPE_MROPE`): row `i` of an `nx` by `ny` merged grid at `p0` is `t = p0`, `y = p0 + i / nx`, `x = p0 + i % nx`, `z = 0`; `set_position_mrope_2d` writes the streams `[t, y, x, z]`; the text resumes at `p0 + max(nx, ny)` (`mtmd_image_tokens_get_n_pos`) | `ImageRows::positions`, `ImageRows::n_pos` |
| a token's streams are `[p, p, p, 0]`; an embedding row's are taken as given (`llama-batch.cpp:205-216`) | a token keeps step 4a's folded divisors; an image row turns band `k` by the stream `band_stream` gives it (`frink_core::attention::apply_mrope`: four running angles, each multiplied by `theta_scale` every band, as `ggml_mrope_cache_init` keeps them), so the two agree on a token bit for bit (`mrope::tests`) |
| `rope.section_order` (`{arch}.rope.section_order`, `llama-model.cpp:1752-1757`): `tyxz` (the default) passes the streams through, `zyxt` reverses an embedding row's (`llama-graph.cpp:270-302`), anything else throws, and a non-default order on a graph without M-RoPE throws (`:1847-1849`) | `tyxz` or absent is served; `zyxt` is refused by name (only `conversion/minicpm.py` writes it, for a projector not built), and the throws are refused |
| the KV mask (`llama-kv-cache.cpp:1840-1853`): a cell is hidden if its `t` is later, or, at the same `t`, if its `(y, x)` is later; Qwen is causal (`mtmd_decode_use_non_causal`) | the cache's row order: an image's rows are raster order and every earlier token has a smaller `t`, so frink's causal attention over the rows is the same mask |
| `mtmd_helper_eval_chunks`: text in batches of `n_batch` with logits only on the last token, image rows in batches of `n_batch` (`mtmd_helper_decode_image_chunk`), no logits | `eval_chunks`; `Decoder::forward_embd_batch` runs the prefill body (`forward_hidden_batch_tapped`) with `BatchRows::Embd` in place of token ids |
| `build_inp_embd`: an embedding row is layer 0's input as it is, its first `n_embd` floats | `EmbdRows::leading`; a model whose token path scales, norms or adds to the embedding is refused for rows (none is a Qwen-VL tower) |
| `qwen3vl.cpp:150-154`: slice `il + 1` of the input row added after layer `il` for `il < n_deepstack_layers` | `EmbdRows::add_deepstack`, at the top of layer `il + 1` |

Positions and cache rows part after an image: 35 rows advance the
position by 7. `KvCache` already keeps the two apart (`positions()`
for RoPE, `rows()` for attention); the caller passes the position
(`n_past`) and the host bodies attend over the rows. The device bodies
assumed the two equal in places; step 6a parts them on Metal, and
`eval_chunks` still refuses on a CUDA, ROCm or Vulkan build.

### Proof

`tools/oracle/mtmd_decode.cpp` (built by `tools/oracle/llama_build.sh`,
run by `goldens.py` as the new `mtmd_decode` kind) prints the prompt,
the batch size, `mtmd_tokenize`'s chunks, the position after
`mtmd_helper_eval_chunks`, then 32 greedy tokens and the logits before
each, with F32 KV and flash attention off.
`tests/mtmd_decode_graphs.rs` runs the same prompt and image through
`mmproj::decode` and checks the chunks, the position and the tokens
exactly and the logits within 5e-3 (the mmproj's own line: the rows
carry the encoder's spread into the text model). The test helper and
not `frink parity`, because `frink parity` drives the CLI's prompt
path and no image flag parses before step 5 (ADR 0005).

The prompt is `<|image_pad|><__media__><|image_pad|><|image_pad|>`: the
fixtures' vocabulary has no byte tokens, so `mtmd_tokenize` throws on
ordinary text. The grids are not square: 4 by 3 (`small`), 7 by 5
(`large`, 35 rows: three batches of 16, and seven of 5 in one row),
6 by 2 (Qwen2.5-VL's `wide`). The mmproj fixtures' output width is
already the text towers' `n_embd_inp` (24, and 72 for `qwen3vl_text`'s
two deepstack layers), so no fixture was regenerated.

On the M5 Max, against libllama and libmtmd built there at the pin:

| golden | max \|delta\| over 32 steps | max KL | tokens |
|---|---|---|---|
| `qwen2vl_small` | 2.1e-6 | 5.2e-13 | MATCH |
| `qwen2vl_large` | 2.4e-6 | 8.9e-13 | MATCH |
| `qwen2vl_sections` | 3.0e-6 | 5.0e-13 | MATCH |
| `qwen25vl_wide` (the prompt of #1160; 5.1e-4 from the committed golden, CI's x86 answer) | 0 | 0 | MATCH |
| `qwen3vl_small` | 3.0e-6 | 9.7e-13 | MATCH |
| `qwen3vl_large` | 2.6e-6 | 8.1e-13 | MATCH |
| `qwen3vl_large_b5` | 4.5e-6 | 1.2e-12 | MATCH |
| `qwen3vl_sections` | 3.1e-6 | 7.1e-13 | MATCH |

Across hosts: the same decodes fed CI's x86 libmtmd embeddings (the
step 1 to 3 goldens) in place of frink's arm64 ones move the logits by
at most 1.0e-3, inside the line; against the committed goldens (CI's
x86 libllama and libmtmd) frink on the M5 Max is within 1.03e-3 (KL
9e-8) with every token matching. Each rule is load-bearing: with `y`
and `x` swapped, the text resumed `nx * ny` on, image rows at text
positions, the deepstack add dropped or shifted a layer, or the IMROPE
`h` and `w` arms swapped, the suite goes red (a swapped or flat
position moves the first logits by 0.04 to 1.1). The committed goldens
are CI's (ADR 0011).

## Step 5a as landed

An image reaches the text model from the command line:
`frink -m qwen2-vl.gguf --mmproj mmproj.gguf --image cat.jpg -p "What is
this?"`. Read off `tools/mtmd/mtmd-helper.cpp`, `vendor/wuffs/`,
`common/arg.cpp`, `tools/mtmd/mtmd-cli.cpp` and `tools/cli/cli-context.cpp`
at the pin.

### The decoder

Upstream does not decode with stb_image any more: at the pin
`mtmd-helper.cpp` includes `wuffs/wuffs-image.h`, and
`vendor/wuffs/wuffs-image.c` calls Wuffs' drop-in for
`stbi_load_from_memory` with four channels (non-premultiplied RGBA,
`WUFFS_BASE__QUIRK_IGNORE_CHECKSUM`, the first frame) and drops the
alpha byte. The config compiles in BMP, GIF, JPEG, Netpbm, PNG and TGA.
WebP and video go to ffmpeg after Wuffs fails; audio is tried first.

`frink_models::mmproj::image` decodes PNG with `png` and JPEG with
`zune-jpeg` (both pure Rust; MIT or Apache-2.0, `zune-jpeg` also Zlib,
and every crate they bring is MIT, Apache-2.0, Zlib or 0BSD). They were
chosen by measurement over `image`, which is a wrapper over the same
two crates plus colour management frink does not want, and over
`jpeg-decoder`, which is off Wuffs by up to 2 in 227 of 3219 bytes on a
4:2:0 baseline file (stb_image's IDCT and upsampler). `zune-jpeg`'s
IDCT, chroma upsampling (h2v1, h1v2, h2v2 and the rest) and YCbCr
conversion are libjpeg-turbo's, as Wuffs' are, so its bytes are Wuffs'
on every file tried: the 21 committed fixtures and 60 more (ADR 0009,
the image decoding row). Upstream's one image call is followed where a
plain decode differs from it:

| upstream (Wuffs drop-in) | frink |
|---|---|
| 16-bit samples to 8: the high byte | `STRIP_16` |
| RGBA non-premultiplied, alpha dropped | an alpha channel or a palette's tRNS dropped, the colour kept |
| a grey or RGB tRNS colour key: alpha 0 through a premultiplied form, so the keyed pixels come out black | the same, after `EXPAND` (`a_colour_keyed_pixel_is_black_...`; 87 and 522 pixels of two fixtures) |
| checksums ignored | `ignore_checksums(true)` |
| JPEG: 16-bit quantisation tables, lossless, hierarchical and arithmetic coding, a precision other than 8, two components, sampling mixing 3 with 2 or 4, a height of 0 refused | the same refusals, by Wuffs' reasons, before `zune-jpeg` sees the file (it decodes several of them: every `cjpeg -quality 5` file has 16-bit tables) |
| a side above `0xFFFFFF` refused | the same |

`tools/oracle/image_rgb.c` (built by `tools/oracle/llama_build.sh` from
the pin's own `vendor/wuffs`) prints Wuffs' bytes as a PPM; the
`goldens.tsv` rows of kind `rgb` keep `fixtures/images/wuffs/*.ppm` its
answer, compared byte for byte (`tests/image_decode.rs`). The fixtures
come from `scripts/make_image_fixtures.py`: PNGs written with the
standard library in every colour type and depth, Adam7, 4- and 8-bit
palettes with tRNS, tRNS keys; JPEGs from libjpeg-turbo's `cjpeg` on an
odd-sized (37 by 29) picture of gradients, hard edges and noise,
baseline 4:4:4, 4:2:2 and 4:2:0, progressive 4:2:0 and 4:2:2,
greyscale and restart markers; and `small.png`, `large.png` and
`wide.png`, the step 1 to 4 PPMs stored losslessly.

Refused by name: GIF, BMP, Netpbm and TGA (Wuffs decodes them; frink
decodes PNG and JPEG only), WebP and video (upstream's ffmpeg
fallback), audio (item 10b, #855), four-component JPEGs (CMYK and
YCCK, whose conversion is not held to Wuffs here), and an image past
2^26 pixels (8192 by 8192): a header can declare far more pixels than
its file holds, and the decoded image is held whole. A PNG whose rows
need more data than deflate can produce from the file (1032 bytes per
byte) is invalid before anything is allocated. Where frink parts from
Wuffs on a corrupt JPEG it is listed in ADR 0009.

### The CLI

| upstream | frink |
|---|---|
| `-mm, --mmproj FILE` (`common/arg.cpp:2599`) | `--mmproj`, `-mm`; the projector is loaded and checked whenever given |
| `--image, --audio, --video FILE`, one option: each occurrence's value split by `parse_csv_row` (quotes, `""`), appended (`:2650-2657`) | `--image`, the same split (`media::parse_csv_row`); `--audio` and `--video` do not parse |
| `llama-mtmd-cli` without `--mmproj`: "Missing --mmproj argument" (`mtmd-cli.cpp:576`) | `--image` without `--mmproj` refused, naming that message |
| single turn, a prompt with no `<__media__>`: one prepended per image (`mtmd-cli.cpp:644-649`); `llama-cli` puts the media parts before the text, which for a string-content template renders the same | `media::with_markers`, before the chat template (and with `--no-cnv`, where frink takes the prompt raw) |
| the user message rendered by the template, split at the markers, text tokenized with special tokens parsed, BOS (and EOS) as the vocabulary adds them (`eval_message`, `mtmd_tokenize`) | `mmproj::decode::tokenize` with `SpecialTokens::Parse`, BOS by `should_add_bos_token`, EOS where `add_eos_token` is set |
| chunks evaluated at the context's `n_batch`, 2048 by default (`mtmd_helper_eval_chunk_single`) | `eval_chunks` at 2048; `frink run` has no `-b` |
| the banner's `modalities : text, vision` | the same when `--mmproj` is given |

`frink run` is `llama-cli`, which at the pin sends the image through
llama-server's chat path; its single-turn rule is `llama-mtmd-cli`'s,
and that is the one followed. The context check counts cache rows (an
image's rows) where the position counts `max(nx, ny)` per image, and
decoding resumes at the position (`forward_token` at `n_past`). The
repetition penalty's window is the prompt's text tokens.

Refused by name (more than one image was too, until step 8): an
image on a CUDA, ROCm or Vulkan build
(`mmproj::decode::image_backend_refusal`, the one predicate
`eval_chunks` asks too; step 6), an image with a
draft model, `--mmproj` or `--image` on the dedicated engines other than
Qwen4 ([`qwen4exp.md`](qwen4exp.md#images)), a projector whose rows are not the text
model's width, and a marker count that is not the image count
(`mtmd_tokenize`'s own error).

### Proof

`frink-cli`'s `tests/image_cli.rs` runs the binary on four step 4
goldens (`qwen2vl_sections`, `qwen25vl_wide`, `qwen3vl_small`,
`qwen3vl_sections`): the golden's prompt raw, its image as the PNG,
greedy, 32 tokens, at the CLI's batch of 2048 where the goldens took 16.
Each prints the golden's 32 tokens. With the decode resumed at the
cache's row count instead of the position, all three cases go red.

## Step 5b as landed

An image reaches the model through the server: `frink-server -m
qwen2-vl.gguf --mmproj mmproj.gguf`, then an `image_url` part on
`/v1/chat/completions`, an `input_image` on `/v1/responses` or an
`image` block on `/v1/messages`. Read off `tools/server/server-common.cpp`,
`server-chat.cpp`, `common/chat.cpp`, `common/common.cpp` and
`common/arg.cpp` at the pin. The code is `frink-server/src/media.rs`.

| upstream | frink |
|---|---|
| `-mm, --mmproj FILE`, `LLAMA_ARG_MMPROJ` (`common/arg.cpp:2599`) | the same flag and variable; sets `FRINK_MMPROJ_PATH` |
| `--media-path DIR`: refused if not a directory (`arg.cpp:3753`) | the same; sets `FRINK_MEDIA_PATH` |
| `oaicompat_content_load_media` (`server-common.cpp:1462`): every `image_url` part loaded through `handle_media` and replaced by a marker part; `input_audio`, `input_video` and `video_url` the other media parts; any other type but `text` "unsupported content[].type" | the same, in a message that holds a media part (`media::take_images`); a text-only message is rendered as before |
| no projector: "image input is not supported - hint: ... you may need to provide the mmproj" (a 500) | a 501 naming `--mmproj` |
| a marker drawn per request, `<__media_` + random + `__>` (`get_media_marker(false)`, `:199`, `:1617`), so client text cannot spell one | `media::new_marker`, drawn from the standard library's randomly keyed hasher |
| a message holding media is one string: parts joined with `"\n"`, none before or after a marker (`common/chat.cpp:170`, `concat_content_parts` at `:584`) | `media::join_parts` |
| Responses: `input_text` a `text` part, `input_image` an `image_url` part whose URL is its `image_url`, any other part an error (`server-chat.cpp:97-117`; a `function_call_output`'s `output` list, `:230-250`) | the same for a message or an output holding an `input_image` (`responses::input_parts`); others as before |
| Messages: an `image` block an `image_url` part, base64 as `data:<media_type>;base64,<data>` with `image/jpeg` when no type is named, a `url` source as it is, any other source nothing (`server-chat.cpp:461-485`) | the same (`anthropic::image_part`) |
| Messages: a `tool_result`'s blocks kept as parts in order when one is an image, else its text in one string (`server-chat.cpp:496-590`) | the same (`anthropic::tool_result_parts`). On an assistant turn, which frink renders as prose, the images follow `Tool result:` in the turn |
| `/completion`: `{"prompt_string", "multimodal_data"}`, each entry raw base64, the text split at the process's one marker (`tokenize_input_subprompt`, `server-common.cpp:1245`; `get_media_marker()`, `:199`, `LLAMA_MEDIA_MARKER` or drawn once; on `/props`) | `media::raw_prompt`, `media::server_marker`. A list of prompts stays refused |
| `/v1/completions`: with a projector `prompt.get<std::string>()`, so an object is a type error and a marker in the string has no file; without one the key is refused (`handle_completions_impl`, `server-context.cpp:5591`) | a 400 naming `/completion` for the object, and for a marker when there is a projector |
| as many markers as files, else `invalid_argument` (`tokenize_chat_prompt`, `:1207`); `/completion`'s own miscount is "Failed to tokenize prompt" | `media::check_markers`: the first message, a 400, on both, before a stream opens |
| `count_tokens`: the chat prompt tokenized with placeholder bitmaps (`handle_count_tokens`, `server-context.cpp:7554`) | `media::prompt_size`, the chunks a decode plans before it encodes |
| `n_predict: -1` runs to the end of the context, image rows counted | the ceiling minus `prompt_size`'s rows |
| `handle_media` (`server-common.cpp:1387`): a URL starting `http` downloaded | refused (below) |
| `file://` only under `--media-path`, after `fs_validate_filename(name, true)` (`common/common.cpp:824`), read from `media_path + name` | the same checks and messages |
| `data:` split at `,` into exactly two parts, the head `data:image/`, `data:video/` or `data:audio/` and ending `base64`; the declared type is not checked against the bytes | the same; the decoder reads what the bytes are |
| anything else raw base64, empty a failure | the same |
| `base64_decode` (`:377`): standard alphabet, stops at the first `=` or other character, a final group of `k` characters gives `k - 1` bytes | `media::base64_decode`, the same |
| `tokenize_chat_prompt` (`:1152`): with `chat_input_special` (default on, `common/common.h:713`) the whole render is one part, split at the marker, special tokens parsed, BOS and EOS as `mtmd_tokenize_from_parts` adds them | `mmproj::decode::tokenize` with the request's marker, `SpecialTokens::Parse` and the model's BOS. No EOS, as the server's text prompts get none; the Qwen-VL vocabularies add none |
| chunks evaluated at the context's `n_batch` | `eval_chunks` at `-b` (`FRINK_LOGICAL_BATCH`, default 2048) |
| `/props` `modalities.vision` true with a projector | the same |

Status codes follow upstream's split: what upstream throws as
`invalid_argument` (a malformed `data:` URI, a refused `file://` name,
an unknown part type) is a 400. Where upstream throws a runtime error,
a 500, frink answers by whose fault it is: raw base64 that decodes to
nothing and bytes that are not an image are the client's (400); an
image format frink does not decode, audio and video are frink's gaps
(501). A second image was one too until step 8.

Refused by name, and why:

- **A remote URL** (`http...`) is a 501. llama-server downloads it
  (10 MB, 10 s, public addresses only unless
  `--media-allow-private-urls`). A server that fetches what a request
  names can be pointed at hosts its client cannot reach; upstream's
  guard resolves the host and checks the answer, and a second lookup
  then connects, which a short-lived DNS record can change in between.
  frink does not fetch, so there is nothing to configure (and
  `--media-allow-private-urls` does not parse); the client sends the
  bytes as a `data:` URI, or names a file under `--media-path`.
- **More than one media part** in a request was a 501 until step 8;
  several images are served now.
- **Audio and video** parts (501; audio is #855).
- **No projector for the model** (501): a projector is checked against
  the model it is named for and serves that model only. `--mmproj` names
  the startup model's; `mmproj` in `/admin/models/load` names the loaded
  one's.
- **At startup**: `--mmproj` on a CUDA, ROCm or Vulkan build (step 6), on
  a dedicated engine other than Qwen4, an encoder or the synthetic demo, beside a draft
  model (below), and a projector whose rows are not the text model's width.
- **Per request**: `truncate_prompt_tokens` and `prompt_logprobs` with
  an image.

An image prompt skips the response cache (its text carries a marker
drawn for the request; the prefix cache knows its images by their files,
see "Images in the prefix cache") and does not draft (a rejected draft is rolled back to a position, and after an image the
positions run behind the rows; llama.cpp does draft there, a gap listed in
[`qwen4exp.md`](qwen4exp.md#next)), none of which changes its tokens.

### Proof

`frink-server/src/media/tests.rs` serves the `qwen3vl_text` fixture
with the Qwen3-VL projector and a template that renders each message's
content and nothing else, and sends the `qwen3vl_large` golden's image
(`large.png`) as a `data:` URI between the golden's two pieces of text,
through the HTTP layer of `/v1/chat/completions`, `/v1/messages` and
`/v1/responses`. Each answers with the golden's 32 tokens and reports
its 40 cache rows as the prompt. Every golden the chat routes are held
to also goes through a `tool_result`, a `function_call_output` and
`/completion`, to the same tokens and rows, and through `count_tokens`
to the same rows (`media/tests/served/other_routes.rs`), on the CPU and
on Metal. The URL rules, `base64_decode`,
`fs_validate_filename`, the part joining and the startup refusals have
their own tests.

## Step 6a as landed

An image decodes on a Metal build, on the device: `frink -m
qwen3-vl.gguf --mmproj mmproj.gguf --image cat.png -ngl all`, and the
server's chat routes the same. With `-ngl 0`, `-dev none` or layers
left on the host, the host bodies of step 4b run, as on a CPU build.
The vision encoder stayed on the CPU in this step (6b moved it); its
rows are uploaded as the batch's input like a token's embedding.

The position and row model. After an image the cache holds `nx * ny`
rows where the position advanced by `max(nx, ny)`, so the rows run
ahead of the positions from then on, by the same amount for every later
token. The Metal bodies take the two apart:

| what | where it comes from |
|---|---|
| the KV row a token or image row lands at, and the attention prefix | the device store's own row count (`MetalKvBuffers::seq_len`), as the host bodies take the cache's rows |
| a token's RoPE angle | the position the caller passes (`RopePositions::Run(start)`: row `b` at `start + b`, the kernel's old form) |
| an image row's RoPE angle | its four streams and the band table (`RopePositions::Streams`): band `i` turns by stream `band_stream[i]`, as `frink_core::attention::apply_mrope` turns it on the host. The `rope_pairs` kernel reads both from buffers; for a token run it binds none and computes `start + b` as before |
| how far the rows ran ahead | `KvCache::position_lag`, set by `KvCache::resume_at(n_past)` after each image in `eval_chunks` and kept through `truncate` |

A device arm checks that its store holds the rows the host expects
(`seq_len == KvCache::positions()`, which counts slots) and that the
caller's position is the one those rows continue to: for a token
`start_pos + lag == positions()` (`BatchRows::continues`) on the
prefill arms, `seq_len == pos + lag` (`Decoder::device_row`) on the
decode arms. An image batch continues by construction (its streams are
given). A check that fails declines the device, and the host body runs
after the host cache is caught up, as before. Windowed and hybrid
layers carry no lag (an image is refused for those towers, step 4b),
and the Gated DeltaNet bodies still check `seq_len == pos` themselves.

Qwen3-VL's deepstack adds stay on the host between layers: a fused run
of device layers (the dense stack, the one-command-buffer layer) ends
before each layer that takes an add (`BatchRows::run_end`), so the add
lands on the host hidden state and the next run uploads it.

Refused by name: an image on a CUDA, ROCm or Vulkan build
(`mmproj::decode::image_backend_refusal`; their bodies still rotate row
`b` at `start_pos + b`), and everything steps 4b and 5 refuse.

### Proof

Against libmtmd + libllama, on the M5 Max (2026-12-19), with no
deviation beyond the f16 KV store and the GEMM's `half` staging that
ADR 0009 already lists:

- `tests/mtmd_decode_graphs.rs`'s
  `metal::metal_decodes_through_an_image_as_libmtmd_does` (`#[ignore]`,
  in CI's Metal job) runs all eight step 4b goldens through the Metal
  decode, the prompt at the golden's batch and the 32 steps through the
  single-token body: every token is libmtmd's, the worst logit 4.2e-3
  (p50 1.9e-3, `METAL_TOL` 1e-2), and every layer's host K rows for
  the image are the Metal prefill's placeholders, so the device served
  them. With `resume_at` dropped the device declines the text after the
  image and the placeholder check goes red; with every band read from
  stream 0 the goldens go red. `metal_image_positions_are_not_interchangeable`
  holds that the goldens tell the image's `h` and `w` streams apart on
  Metal (0.04 to 1.1 past them with the two swapped or flattened).
- The goldens are 24-wide F32 towers, which the Metal GEMMs do not
  take, so their image rows reach the per-layer attention arm only.
  `tests/metal_image_stack.rs` writes a 64-wide Qwen3-VL tower with
  Q8_0 projections, two deepstack layers and interleaved sections, and
  runs one image prompt through the fused dense stack (batches of 16)
  and the per-layer arm (batches of 3) against the host in a child
  process: 3.2e-4 and 2.1e-4. A fused run that steps over the deepstack
  adds misses by 0.52, the fused arms with every image row at its `t`
  by 0.27, and the lag dropped by 0.79.
- `frink-metal`'s `rope_positions` tests hold the kernel: streams that
  agree are the token run bit for bit, and each band is the token
  kernel's rotation at its own stream's position.
- `frink-cli`'s `tests/image_cli.rs` runs each golden again with `-dev
  metal -ngl all` on a Metal build: the same 32 tokens.
  `frink-server`'s `on_metal_an_image_reaches_libmtmds_tokens_through_every_chat_route`
  (`#[ignore]`) switches the device on as `-ngl` does, sends the image
  through the three chat routes and checks that Metal encoded the work.
  With the lag dropped both go red.
- The text suites (CI's Metal list, `decode_step_graphs` and the rest,
  and `frink-metal`'s own) print the same deltas as before the change.

## Step 6b as landed

The vision encoder runs on Metal on a Metal build: `frink -m
qwen3-vl.gguf --mmproj mmproj.gguf --image cat.png` encodes the image on
the device whatever `-ngl` says, and `--no-mmproj-offload` or `-dev cpu`
keeps it on the host. `frink run` prints `frink: vision encoder on
Metal` (or `CPU`) when it encodes an image; the server logs the same
at startup.

Placement is llama.cpp's (`common/arg.cpp:2621`, `:914`,
`tools/mtmd/mtmd-subcontext.cpp:59` at the pin): `--mmproj-offload`
(`LLAMA_ARG_MMPROJ_OFFLOAD` on the server) is on by default and
`--no-mmproj-offload` turns it off; with it on, a `-dev` list names the
projector's device and `-dev none` (frink's `cpu` too) turns the GPU
off for it; with no `-dev`, `mtmd_select_device` takes the first GPU.
`-ngl` is never read. `mmproj::placement::EncoderDevice::resolve` is
that rule; `frink run` and the server both call it. A CUDA, ROCm or
Vulkan build has no GPU encoder, and it does not decode an image either
(6a), so there the question does not arise. `-mmdev` /
`--mmproj-device` stays refused: frink has one device per build to
name.

The graph is the CPU encoder's, written once (ADR 0004):
`mmproj::backend::VisionOps` is the ops a tower asks for (patch
embedding, norm, linear, QKV, the M-RoPE table and rotation,
attention, add, GELU, quick GELU, SwiGLU), and `graph.rs`, `qwen2vl.rs`
and `qwen3vl.rs` are generic over it. `backend::Host` is the step 1 to
3 arithmetic, call for call, so the CPU goldens still match bit for
bit; `mmproj::metal::MetalOps` runs the same calls on the device. The
whole tower is one command buffer (`frink_metal::vision::VisionSession`);
the host reads back only what it permutes (Qwen2.5-VL's window order
before the blocks and its inverse after the merger), the deepstack rows
and the answer. Taps (`encode_tapped`) read back only when a tap is
set.

Each op is an existing `frink-metal` kernel where one fits (ADR 0010):

| op | kernel |
|---|---|
| patch embedding, every linear, the fused QKV (as three row ranges) | the kernel ggml-metal's rule names for the rows and the width (`frink_metal::few_row`, #1200, below), for most products the GEMM: `f32_mul_mm_sg_f16`, `kernel_mul_mm`'s staging: both sides half, f32 accumulation (`f16_`, `bf16_` and `q8_0_mul_mm_sg_f16` for the other weight types, below). The weight is uploaded once, every row zero-padded to a multiple of 32; the activations are converted to half rows padded the same way. A tower's K of 588 (a 14-pixel patch) or 3420 (Qwen2.5-VL's FFN) is no whole number of the GEMM's blocks, and ggml-metal zero-fills the same tail |
| biases, residuals, the Qwen3-VL patch bias and position add | `vec_add_f32`, `vec_add_rows_f32` |
| RMS norm (Qwen2.5-VL) | `rms_norm_f32` |
| SwiGLU (Qwen2.5-VL) | `silu_mul_f32` |
| the vision M-RoPE | `rope_neox_pairs` over 6a's four position streams: bands below `d/4` turn by the patch row, the rest by the column, and a per-band divisor `10000^((4 (i mod d/4) - 2i) / d)` restarts the second section's exponent as `ggml_mrope_cache_init` does for vision |
| attention, whole or in windows | `gqa_prefill`, which takes any head width (80 for Qwen2-VL and 2.5-VL, 72 or 64 for Qwen3-VL), with a new per-query key range (`AttnMask::visible`): Qwen2.5-VL's block-diagonal windows are each query's `[start, end)`. K and V cast to f16 first (`build_attn`) |

Four small kernels are new, each ggml-metal's at the pin: LayerNorm
(`kernel_norm_f32`'s two passes, then weight and bias), GELU and quick
GELU (`unary.metal`'s tanh and sigmoid forms, in f32: ggml-metal does
not use the CPU's f16 table), and the half conversion with zero padding
above.

What real mmprojs ship: ggml-org's and Qwen's Qwen-VL projectors come
in F32, F16, BF16 and Q8_0. All four load and encode on both the CPU
and Metal (the next section).

### Proof

On the M5 Max (2026-12-19; the table without its tensor units,
2027-01-01). The libmtmd goldens are the CPU's (steps 1
to 3); libmtmd's own Metal run is not an oracle here, so the bound is
the device arithmetic's rounding, measured:

- `tests/mmproj_metal_graphs.rs`'s
  `every_golden_on_metal_is_libmtmds_within_rounding` (`#[ignore]`, in
  CI's Metal job) encodes all seven step 1 to 3 goldens on Metal and
  holds each to libmtmd and to the CPU encoder:

  | golden | max \|Metal - libmtmd\| | mean |
  |---|---|---|
  | qwen2vl_small | 2.19e-2 | 4.70e-3 |
  | qwen2vl_large | 3.99e-2 | 6.11e-3 |
  | qwen2vl_f16 | 1.54e-2 | 3.76e-3 |
  | qwen25vl_wide | 5.03e-2 | 7.79e-3 |
  | qwen25vl_grid | 8.41e-2 | 9.28e-3 |
  | qwen3vl_small | 1.95e-2 | 1.73e-3 |
  | qwen3vl_large | 1.88e-2 | 1.81e-3 |

  on values up to about 27, and against the CPU encoder the same to
  three digits (the CPU is libmtmd bit for bit). The bounds are 0.12
  on the max and 0.015 on the mean, without tensor units; with them the
  distances are printed and two other towers judge (#1199, below). Each sabotage misses them: GELU
  without its cubic term (max 0.10 to 0.54, mean 0.020 to 0.043 on
  every golden), the attention windows ignored (8.1), the M-RoPE's row
  and column swapped (7.2), its per-section divisor dropped (6.6),
  LayerNorm's bias dropped (5.5), quick GELU's 1.702 made 1 (0.73).
  Where the distance comes from: the GEMM's half staging, which the
  tower meets five times between the image and a row (half's relative
  step is 2^-11), and GELU in f32 where the CPU looks it up in an f16
  table.
- `encoding_on_metal_runs_the_metal_encoder` holds that
  `encode_image_on(Metal)`, the call `frink run` and the server make,
  is the Metal encoder bit for bit and not the CPU's; routing it to
  the host turns it red.
- `frink-metal`'s `vision::tests` hold each op to a scalar twin in f64
  (`#[ignore]`, in CI's `frink-metal --ignored` run): the GEMM at K of
  108, 588, 128 and 32 against ggml-metal's sum, the products the GEMM does not
  take against the exact one, the activations rounded to
  half, or cut to 11 bits on tensor units (2e-3; F16 weights
  give the F32 weights' bits), LayerNorm at widths 32 to 4304 on rows
  with a mean of 40 (1e-4), GELU and quick GELU (2e-6), the vision
  M-RoPE at head widths 16, 72 and 80 (1e-4) and the ranged attention
  whole and in uneven windows at the same widths (1e-3). Sabotaged once
  each: both pads non-zero, LayerNorm's bias, GELU's cubic term, the
  rope's sections swapped or its divisor dropped, the key ranges
  ignored.
- The step 4b goldens through Metal: `tests/mtmd_decode_graphs.rs`'s
  `metal_decodes_through_an_image_as_libmtmd_does` now runs every golden
  twice, the encoder on the host (6a's bound, `METAL_TOL` 1e-2: worst
  4.2e-3) and on Metal (`METAL_ENCODER_TOL` 3e-2: worst 2.02e-2, p50
  1.50e-2, max KL 2.8e-5), every token libmtmd's both times. Since #1160,
  over every golden: 5.3e-3 with the encoder on the host, and on Metal
  2.8e-2 with tensor units and 2.3e-2 without. Since #1199 the 3e-2
  judges without tensor units only; with them the worst is 3.6e-2. #1160 also gave
  `qwen25vl_wide` another prompt: the old one's top two logits were 0.004
  apart at step 27, and libmtmd with its encoder on Metal left its CPU's
  tokens at step 22 with tensor units and at step 27 without;
  `metal_image_positions_are_not_interchangeable` misses by 0.041 to
  1.09 with either encoder. The rope sabotage above turns the Metal
  encoder run red at the first step (1.75).
- `frink-cli`'s `tests/image_cli.rs` runs the host engine with
  `--no-mmproj-offload` and the Metal engine with the default, each
  printing where it encoded and libmtmd's 32 tokens; the server's
  `on_metal_an_image_reaches_libmtmds_tokens_through_every_chat_route`
  encodes on Metal by the default. The flags are held by
  `the_encoder_goes_where_mmproj_offload_and_dev_put_it`,
  `mmproj_offload_reads_its_flags_then_its_variable` and
  `the_encoder_goes_where_mtmd_select_device_puts_it`, each sabotaged
  once.

## Q8_0 and BF16 mmprojs as landed

An mmproj written with `--outtype q8_0` or `--outtype bf16` loads and
encodes on the CPU and on Metal. What the converter writes (`MmprojModel`
in `conversion/base.py` at the pin): the 2-D weights in the type asked
for, except a Q8_0 row that is no whole number of 32-value blocks,
which falls back to F16 (`QuantError`); every 1-D tensor F32; and the
patch kernels F32 whatever the type (`tensor_force_quant` makes them F16
only under `--outtype f16`). So a Q8_0 file holds F32, F16 and Q8_0
tensors. A BF16 or Q8_0 patch kernel is refused by name: `ggml_conv_2d`
takes an F32 im2col for a BF16 kernel, a graph not built, and none for
a Q8_0 one.

### The CPU forms

`type_traits_cpu[...].vec_dot_type` is the weight's own type for both,
so `ggml_compute_forward_mul_mat` converts the activations first, and
libmtmd's weights sit in the CPU's default buffer type (`mtmd.cpp`,
`mtmd_model_load`), so no repacked form runs:

| weight | activation | product |
|---|---|---|
| BF16 | rounded to bf16 (`GGML_FP32_TO_BF16`, to nearest even) | `tinyBLAS<8, bf16>` on x86 from two columns when the rows are a multiple of 4, else `ggml_vec_dot_bf16` (NEON has no BF16 branch: every product into one f64 sum). This is `frink_core::ggml_bf16::mul_mat_col`, the text model's BF16 product, reused |
| Q8_0 | quantized to Q8_0 (`quantize_row_q8_0`, `frink_quant::quantize_activations_q8`) | `llamafile_sgemm` from two columns, after the quantization (its first call, with f32 activations, declines): on x86 `tinyBLAS_Q0_AVX`, whose cell is `ggml_vec_dot_q8_0_q8_0`'s; on ARM with DotProd `tinyBLAS_Q0_ARM`, each block two `vdotq_s32` into four lanes fused into one accumulator with `d_w * d_a`, closed by `vaddvq_f32`. One column takes `ggml_vec_dot_q8_0_q8_0` (on NEON, blocks in pairs into two accumulators). `frink_quant::ggml_q8_0_mul_mat` picks the cell (`takes_sgemm`); the x86 and one-column cells are `frink_quant::dot_q8_0_q8`, reused, and the ARM `tinyBLAS` cell is new, a NEON body held to its scalar twin |

`mmproj::ops::Matrix` gains `Bf16` (held widened, exact) and `Q8_0`
(the file's blocks), and `Matrix::mul` sends each to its form.

### Metal

ggml-metal's `kernel_mul_mm` stages the weight in a half tile for
`q8_0` (each weight `half(q * d)`) and `f16`, and in a bfloat tile with
a bfloat activation for `bf16`. Here:

- **Q8_0** runs the existing `q8_0_mul_mm_sg_f16` (`Q8_0Dequant`, the
  text model's) on the file's blocks, resident as they are. The
  activation is half, NOT quantized to Q8_0: ggml-metal never
  quantizes it, so its answer is not the CPU's.
- **F16** stays half on the device (`f16_mul_mm_sg_f16`, and `f16_mul_mm_sg`
  over f32 activations on tensor units, a new
  `F16Dequant`), half the bytes of step 6b's widened copy and the same
  bits (the tile rounded the f32 back to the same half).
- **BF16** (`bf16_mul_mm_sg`, `BF16Dequant`): both sides on bfloat
  tiles, over f32 activations, as ggml-metal's (#1160). On tensor units
  the activation is read in place, as there, which cuts it to 11
  significant bits and not to bf16's 8. ggml-metal takes no BF16
  operand on a device without bfloat, so a tower with a BF16 tensor is
  encoded on the CPU there (`VisionTower::place`), and `frink run` and the
  server say so.
- **A patch embedding's F32 kernel**: `ggml_conv_2d` multiplies with the
  patches as `src0` and the kernel as `src1`, the operands the other way
  round from here. Half tiles do not tell. A tensor unit rounds `src0`
  to half and cuts `src1` to 11 bits, so there the kernel is cut before
  upload (`VisionSession::conv`).

Which kernel a linear takes is `few_row::path_for`'s answer, the rule every
other matrix has (#1200): the GEMM from nine rows over a matrix at least 32
wide; before it, to 16 rows and where the width is a multiple of 64 (of 32 for
Q8_0 to eight rows), the few-row kernels; the matvec a row at a time for the
rest, which is every product of a matrix narrower than 32. The last two round
nothing. F16 has both forms (`F16Dequant`, `f16_matvec`); a BF16 matrix takes
the F32 ones over its widened rows. A projector of a small image, or a
resampler with few queries, has such a batch. A patch embedding stays the
GEMM's: the rows the rule counts there are the kernel's channels, not the
patches.

Against libmtmd's Metal over the 54 images, this took 37 nearer with tensor
units and 3 farther, by 3% at most, and 33 nearer without them and none
farther; 14 images have no such product. What is left is mostly
attention: libmtmd has no flash kernel for the small heads of these files and
multiplies them out, rounding. With a build that has one, 40 are nearer and
none farther in both modes, and the four MiniCPM-V images, whose every layer is
narrower than 32, go from 8.6e-4 to 1.2e-3 rms to at most 5.4e-5. The towers'
limits are too wide to see this; `frink-metal`'s
`a_product_the_gemm_does_not_take_rounds_nothing` holds it.

### Proof

Goldens: four `mtmd` rows in `tools/oracle/goldens.tsv`,
`QWEN2VL_Q8_0_SMALL_GOLDEN`, `_LARGE_`, `QWEN2VL_BF16_SMALL_GOLDEN`
and `_LARGE_`, over two new fixtures,
`qwen2vl_mmproj_q8_0_tiny.gguf` and `qwen2vl_mmproj_bf16_tiny.gguf`
(`scripts/make_qwen2vl_mmproj_fixture.py --q8_0` / `--bf16`: the F32
fixture's weights, stored as the converter stores them; every existing
fixture regenerates byte for byte). libmtmd's F32 answer is 0.1 to 0.2
from both, so a tower that multiplied the widened weights in f32 is
caught.

- `tests/mmproj_qwen2vl_graphs.rs`'s
  `the_q8_0_and_bf16_mmprojs_match_libmtmd`: max |delta| 0 on all four
  on an M5 Max against the arm64 libmtmd at the pin. CI's x86 oracle,
  which owns the committed goldens, agrees with arm64 within 2.3e-6 on
  three and rewrote BF16 small (2.53e-4: x86 sums the BF16 products in
  `tinyBLAS`'s f32 lanes where ARM's `vec_dot` sums in f64, and a
  last-bit split that crosses a bf16 rounding boundary in a later
  activation becomes a whole bf16 step), so on this host the test reads 0, 0,
  2.53e-4 and 0 under the 5e-3 `TOL`. Sabotaged: the
  one-column `vec_dot` order in place of `tinyBLAS_Q0_ARM` (1.9e-6, so
  bit-exactness is what pins it on this host), the Q8_0 weights
  dequantized and multiplied in f32 (0.23), the BF16 activations left
  at f32 (0.12).
  `q8_0_and_bf16_weights_load_as_stored_and_patch_kernels_stay_float`
  holds the types each tensor loads as and the BF16 patch kernel's
  refusal.
- `frink-quant`'s `ggml_q8_0_mul_mat` tests: the NEON cell is its
  scalar twin bit for bit over 1 to 9 blocks, the cell rounds apart
  from both one-column orders, and the batch width picks the cell.
- Metal, on the M5 Max (2026-12-19):
  - `a_bf16_tower_on_metal_is_libmtmds_own_metal` holds a BF16 tower
    to libmtmd's Metal, a golden for each image and kind of GPU (#1160).
    The BF16 tower was held to libmtmd's CPU before, within 0.16, but
    libmtmd's own Metal is 0.24 from that on tensor units. The fixture
    (`--bf16 --head64`) has one head of 64, a width ggml-metal has a flash
    attention kernel for, so every op of the reference ran on Metal. Each
    limit is twice what the last bit of the f32 weights moves libmtmd by
    (`tools/oracle/image_margin.py`). Max over the image:

    | image | tensor units | libmtmd's last bits | limit | Frink |
    |---|---|---|---|---|
    | small | on | 1.07e-2 | 2.14e-2 | 1.22e-2 |
    | large | on | 3.63e-2 | 7.26e-2 | 6.8e-3 |
    | small | off | 5.08e-2 | 1.02e-1 | 5.22e-2 |
    | large | off | 6.29e-2 | 1.26e-1 | 4.98e-2 |

    `a_qwen25vl_tower_on_metal_is_libmtmds_own_metal` holds the Qwen2.5-VL
    tower the same way (`--qwen25vl --head64`, 64 seeds, #1199):

    | image | tensor units | libmtmd's last bits | limit | Frink |
    |---|---|---|---|---|
    | wide | on | 8.53e-2 | 1.71e-1 | 2.03e-2 |
    | grid | on | 4.81e-2 | 9.62e-2 | 1.49e-2 |
    | wide | off | 1.39e-1 | 2.77e-1 | 7.0e-3 |
    | grid | off | 7.08e-2 | 1.42e-1 | 1.30e-2 |

    `a_minicpmv_tower_on_metal_is_libmtmds_own_metal` holds a MiniCPM-V tower
    the same way (`--v40 --head72`), and
    `towers_with_a_flash_kernel_decode_as_libmtmds_own_metal` the logits of 32
    greedy steps through both towers, the text model on the host:

    | image | tensor units | libmtmd's last bits | limit | Frink |
    |---|---|---|---|---|
    | MiniCPM-V, tall | on | 9.45e-3 | 1.89e-2 | 2.3e-3 |
    | small | on | 7.99e-3 | 1.60e-2 | 1.6e-3 |
    | tall | off | 3.45e-3 | 6.90e-3 | 2.1e-3 |
    | small | off | 3.16e-3 | 6.32e-3 | 1.1e-3 |
    | logits, Qwen2.5-VL, `wide` | on | 2.00e-2 | 4.00e-2 | 5.2e-3 |
    | `adjacent` | on | 1.18e-2 | 2.36e-2 | 3.6e-3 |
    | `wide` | off | 2.39e-2 | 4.78e-2 | 4.9e-3 |
    | `adjacent` | off | 2.40e-2 | 4.80e-2 | 3.7e-3 |
    | logits, MiniCPM-V, `two` | on | 2.89e-3 | 5.78e-3 | 5.3e-4 |
    | `two` | off | 4.71e-4 | 9.42e-4 | 4.7e-4 |

    Sabotaged: GELU without its cubic term misses every limit on MiniCPM-V
    and every one on the logits, and `grid`'s on the Qwen2.5-VL embedding, but
    not `wide`'s (0.15). Activations staged in half with tensor units, which is
    what #1199 removed, go past `grid`'s limit alone (0.23): on MiniCPM-V they
    are 1.1e-2 away and on the logits at most 2.0e-2, inside the limits.

    The towers of step 6b have heads of 8 and 16, for which ggml-metal has no
    flash attention, so libmtmd turns it off for the whole tower and runs two
    plain products and a softmax, on the GPU. Frink runs the flash form.

    **Which golden judges an image with tensor units** (#1199). Decided
    before libmtmd was run with a flash kernel for these heads. It holds for every image, at the embedding and at the
    logits:

    1. Without tensor units nothing changes: libmtmd's CPU golden, 0.12 on an
       embedding and 0.03 on a logit.
    2. A tower whose head widths ggml-metal all has a flash kernel for is held
       to libmtmd's own Metal, in both modes. Each image's limit is twice what
       the last bit of the F32 weights moves libmtmd by, over 64 copies.
    3. A tower with another head width is held to libmtmd's CPU golden, with
       one limit for all embeddings and one for all logits: the farthest that
       libmtmd's Metal is from those goldens over every such image and 64
       copies of each, run with ggml-metal's flash kernel made for heads of 8
       and 16 as well, which is the form Frink runs (ADR 0009). No factor on
       it. Qwen4's images, the BF16 tower and the Q8_0 one keep the tests of
       their own.
    4. If a limit of 3 is not under the smallest miss of the sabotages with
       tensor units, it cannot tell a fault: the distances are then printed and
       only the towers of 2 judge.
    5. The tokens, chunks, positions and the rows on the device are exact for
       every image, as now. An image over its limit is a finding, not a reason
       to change the limit.

    Clarified after the limits were measured and before Frink was compared with
    them or sabotaged: the limit on an embedding's mean (0.015 without tensor
    units) follows 3 and 4 as the max does, by libmtmd's own worst mean. Qwen4's
    three images have no other test of their rows, so they count at the
    embedding; only its decodes keep a test of their own. An F16 tower's copies
    move too little, since only its F32 tensors can be moved by an F32's last
    bit: its limits under 2 come from a twin with the same values stored as F32,
    whose unmoved answer must be the F16 file's.

    The limits of 3, over 52 images at the embedding and 49 at the logits, by
    libmtmd alone with tensor units: 1.41e-1 (max) and 1.38e-2 (mean) on an
    embedding, 4.14e-2 on a logit. The shipped libmtmd, whose attention there is the
    plain one, is at most 1.32e-1, 1.29e-2 and 3.02e-2 from the same goldens.

    Rule 4 then leaves all of them to the towers of 2. GELU without its
    cubic term misses an embedding by as little as 5.6e-3 (max) and 1.1e-3
    (mean), on Muse Glimmer, and is over the limits on 14 and on 24 of the 52
    images; on the logits its smallest miss seen is 3.73e-2, and that of a wrong
    position rule 4.17e-2. So with tensor units a fault in a family's own
    ops shows in the distances printed, not in a limit: the run with
    `FRINK_METAL_TENSOR=0` judges those, on any Mac.

    The kernel of 3 is `tools/oracle/flash_narrow.patch`, which goes onto a
    copy of the pin's sources, never the oracle's (`patch -p1 <
    flash_narrow.patch`), and acts only with `FLASH_NARROW=1`. It is ggml-metal's
    own flash kernel for two more widths, reading Q in f32 there as Frink does.
    `MTMD_GPU=1` puts `mtmd_decode`'s encoder on Metal, `MTMD_EMBD_GPU=1`
    `mtmd_embd`'s.

    Two towers are enough for 2. The attention differs between the families in
    whether it is cut in windows and whether the queries are the keys' own
    rows, and the products in the type of the weights. `--qwen25vl --head64`
    has windows, whole layers and F32 weights. MiniCPM-V's `--v40 --head72`
    has a resampler, whose 64 queries read another number of keys, F16
    weights, and the width of SigLIP's heads, which takes another of Frink's
    kernels than 64 does (`gqa_prefill`, as 80 does). With one head neither has
    the work for the tensor units' attention kernel (`fa_tensor::selected`),
    which the text models' tests hold. A Q8_0 tower is its F32 twin to the bit,
    and a rotation, a norm or a pool does not touch what #1199 changed.

    Sabotaged, the BF16 tower: half tiles go past the limit without tensor units (0.28 on
    the large image) and change nothing with them, since a BF16 weight is
    exact in half and the activation is read in place; there
    `frink-metal`'s `a_bf16_matrix_is_staged_as_bfloat` sees them. The
    patch kernel not cut goes past it with them (2.98e-2 on the small one).
  - `a_q8_0_tower_on_metal_is_its_dequantized_f32_tower`: libmtmd's
    Q8_0 goldens are the CPU's, whose activation quantization ggml-metal
    does not do, and they are 0.24 to 0.57 (max), 0.06 to 0.08 (mean)
    from the Metal answer, more than any op sabotage. So the Metal Q8_0
    tower is held bit for bit to the same tower with every Q8_0 weight
    stored as the F32 it holds (the Q8_0 GEMM is its dequantized F32
    one), and that, on Metal, to the CPU encoder of the same file within
    the F32 bounds: max 1.90e-2 and 4.00e-2, mean 4.13e-3 and 5.75e-3
    without tensor units.
    The activation rounded to bf16 for Q8_0 too misses (0.11 in the op
    test below); GELU without its cubic term misses (0.16).
  - `frink-metal`'s `a_bf16_or_q8_0_product_is_ggml_metals_tile`: both
    GEMMs at K of 128, 588 (BF16, ragged) and 96 against ggml-metal's
    tile in f64 (2e-3), and the refusal of a BF16 matrix where the device
    has no bfloat. Sabotaged: the
    BF16 activation unrounded (0.11), the Q8_0 activation bf16-rounded
    (0.11), the refusal removed. `a_product_of_any_width_is_ggml_metals_sum`
    now holds the half-resident F16 path to the F32 one bit for bit; a
    misread F16 row turns it red.

## Step 8 as landed

A prompt holds any number of images, in any order, with or without
text between them: `frink -m qwen3-vl.gguf --mmproj mmproj.gguf --image
a.png --image b.png,c.png -p "..."`, and several `image_url` (or
`input_image`, or `image`) parts in one request, in one message or
across messages. Upstream sets no limit on the count, in the library,
`llama-mtmd-cli` or llama-server, and neither does frink. On the CPU
and on Metal; a CUDA, ROCm or Vulkan build still refuses any image
(step 6).

The library needed no change: `mmproj::decode::tokenize` already split
at every marker, and `eval_chunks` already advanced `n_past` per chunk
and called `KvCache::resume_at` after each image. What was missing was
an oracle that could say whether that was right, and the front ends'
refusals of a second image.

### The position rules, as upstream keeps them

Read off `tools/mtmd/mtmd.cpp`, `mtmd-helper.cpp`, `mtmd-cli.cpp`,
`src/llama-kv-cache.cpp` and `tools/server/server-common.cpp` at the
pin:

| upstream | frink |
|---|---|
| `mtmd_tokenize` with N bitmaps: the prompt split at every marker (`split_text`, `mtmd.cpp:2559-2577`, empty pieces dropped), the i-th marker the i-th bitmap; a count that differs either way throws (`:1793-1813`) | `tokenize`, the same split and the same error text |
| each image wrapped in its own `img_beg` and `img_end` (`:2027`, `:2244`), joined to the text chunk on either side, so two adjacent images are image, `<|vision_end|><|vision_start|>`, image | the same join (`add_text`) |
| two adjacent bitmaps merge into one temporal patch only if both are `mergeable` and of one size (`can_merge_with`, `:260-265`; `mtmd_group_mergeable_bitmaps`, `:1688-1704`); `mergeable` is false by default (`:205`) and only video frames set it (`mtmd-helper.cpp:791`) | still images never merge: two of one size are two chunks (`qwen3vl_same_adjacent`) |
| each image encoded alone: `mtmd_batch_add_chunk` puts a second chunk in a batch only for a graph that `support_batch`es (`mtmd.cpp:4854`), and no Qwen graph does (`models/models.h:61-69`) | one `encode_image_on` per image |
| `mtmd_helper_eval_chunks` (`mtmd-helper.cpp:275-301`): one running `n_past` across every chunk; a text chunk advances it by its tokens (`:207-247`), an image is decoded at it (`mtmd_helper_image_get_decoder_pos(..., n_past, ...)`, `:146-149`) and advances it by `mtmd_input_chunk_get_n_pos` (`:201-202`), which for M-RoPE is `max(nx, ny)` (`mtmd_image_tokens_get_n_pos`, `mtmd.cpp:5507-5510`) | `eval_chunks`: `n_past += batch.len()` per text batch, `image.positions(n_past)`, then `n_past += image.n_pos()` |
| so image `k` starts at `t0_k` = every earlier text token plus every earlier image's `max(nx, ny)`; its row `i` is at `t = t0_k`, `y = t0_k + i / nx`, `x = t0_k + i % nx` (`:5440-5446`), each image's streams from its own `t0` | `ImageRows::positions(t0)`; the dumper prints each image's `t0` as the last field of its `chunk image` line, and the tests hold it |
| the KV mask (`llama-kv-cache.cpp:1840-1856`): hidden if the cell's `t` is later, or at the same `t` if its `(y, x)` is later. Across chunks `t` only grows (every chunk starts past the last position of the one before), so the mask is causal in cache order | the host and Metal bodies' causal attention over the rows |
| llama-server's next position after a prompt holding media is its cache entries plus, per media chunk, `n_pos - n_tokens` (`server_tokens::pos_next`, `server-common.cpp:538-556`): the rows run ahead of the position by the sum over the images of `nx * ny - max(nx, ny)` | `KvCache::position_lag`, set by `resume_at(n_past)` after each image as `slots - n_past`: an absolute difference, so it is that sum after any number of images, not the last image's share |

The CLI follows `llama-mtmd-cli` (`mtmd-cli.cpp`): every `--image`
value appended in order (`common/arg.cpp:2650`), a marker prepended per
image when the prompt holds none (`:644-649`), every image loaded
(`:655-659`), and a marker count that is not the image count refused
(`:393-397`; frink's message is `mtmd_tokenize`'s). The server follows
`oaicompat_chat_params_parse` (`server-common.cpp:1616-1640`): one
marker drawn per request, every message's media parts loaded in order
into one list (`oaicompat_content_load_media`, `:1462-1517`).

### The oracle

`tools/oracle/mtmd_decode.cpp` takes `<mmproj> <text model>
<image.ppm>... <prompt>`: every bitmap goes to one `mtmd_tokenize`,
then `mtmd_helper_eval_chunks` and the greedy decode as before. Each
`chunk image` line now ends with the image's first position. The
eight single-image goldens gained that field (the position each was
already decoded at; nothing else moved). Five goldens are new
(`tools/oracle/goldens.tsv`):

| golden | text tower | images (merged grid) | prompt |
|---|---|---|---|
| `qwen2vl_two` | `qwen2vl_sections` | `tall` (3 by 8), `small` (4 by 3) | text, image, text, image, text |
| `qwen25vl_adjacent` | `qwen2vl_text` (Qwen2.5-VL merger) | `wide` (6 by 2), `grid` (6 by 5) | two adjacent images, then text |
| `qwen3vl_three` | `qwen3vl_text` | `tall`, `large` (7 by 5), `small` | image, text, two adjacent images, text |
| `qwen3vl_three_b5` | the same at `n_batch` 5 | | |
| `qwen3vl_same_adjacent` | `qwen3vl_sections` | `large`, `large` | text, two adjacent images of one size, text |

`tall.ppm` (40 by 95, to 36 by 96) is new
(`scripts/make_qwen2vl_mmproj_fixture.py --images`; every other image
regenerates byte for byte), as are `tall.png` and `grid.png`, its and
`grid.ppm`'s pixels stored losslessly (`scripts/make_image_fixtures.py`)
with their Wuffs goldens. `tall` is the only image taller than wide:
with every other image `nx` is `max(nx, ny)`, so a decode advancing by
`nx` would pass. It opens `qwen2vl_two` and `qwen3vl_three`, so their
next image starts `ny = 8` past it. Each prompt is chosen
so that no step's top two logits in the oracle's answer are within
0.03 of each other (`no_step_of_a_golden_is_a_near_tie`, which names five
older single-image prompts that are, #1178): the Metal encoder's rounding moves the logits by up
to that much, and a near tie would flip a token there (the first
three-image prompt tried had a gap of 1e-4 at step 9).

### Proof

On the M5 Max (2026-12-19). The committed goldens are CI's x86 oracle's
answer (ADR 0011); against libmtmd + libllama built on this Mac at the
pin, the host decode matched within 4e-6 on every new golden, so what
the table shows is the arm64 against x86 spread.

- `tests/mtmd_decode_graphs.rs`, on the host: every chunk line (each
  image's grid, rows, `n_pos` and first position), `n_past` and all 32
  tokens exactly, and the logits:

  | golden | max \|delta\| over 32 steps | max KL | tokens |
  |---|---|---|---|
  | `qwen2vl_two` | 1.4e-4 | 1.3e-9 | MATCH |
  | `qwen25vl_adjacent` | 8.4e-4 | 6.1e-8 | MATCH |
  | `qwen3vl_three` | 6.1e-4 | 3.3e-8 | MATCH |
  | `qwen3vl_three_b5` | 6.1e-4 | 3.3e-8 | MATCH |
  | `qwen3vl_same_adjacent` | 6.6e-4 | 2.7e-8 | MATCH |

  Through the routed `qwen3vlmoe` tower: `qwen3vlmoe_large` 3.3e-4, and
  `qwen3vlmoe_three_b5` (three images in batches of five) 5.1e-4, tokens
  MATCH. On Metal 9.9e-3 at worst, with the encoder there too. The
  fixture's router and experts are drawn small on purpose: with a sharper
  router the Metal encoder's own rounding moved the logits by 0.043, past
  `METAL_ENCODER_TOL`. `tests/metal_image_stack.rs` runs a Q8_0 routed tower
  against the host.

  `a_later_image_starts_after_the_earlier_ones_longer_side`: the text
  resumed `nx * ny` or `nx` past each image misses by 0.71 to 1.56 on
  the first logits (`qwen2vl_two`, `qwen3vl_three`). Sabotaged:
  `ImageRows::n_pos` returning `nx` turns every golden holding `tall`
  red at its chunk lines; a marker not joined to the text before it
  turns both adjacent goldens red.
- On Metal (`metal::metal_decodes_through_an_image_as_libmtmd_does`,
  now 13 goldens; every token libmtmd's): with the host encoder, the
  new goldens' worst logit is 1.1e-3 to 4.4e-3 (the 13: worst 4.4e-3,
  `qwen25vl_adjacent`, p50 1.9e-3, under `METAL_TOL` 1e-2); with the
  Metal encoder the 13's worst is 2.26e-2 (`qwen2vl_two`, p50 1.21e-2,
  under `METAL_ENCODER_TOL` 3e-2). Every image's rows are
  placeholders in every layer's host cache, so the device served each
  one. With `resume_at` called after the first image only, the text
  after the second image is declined and the placeholder check goes
  red. The advance sabotages miss by 0.71 to 1.56 on Metal too, either
  encoder.
- `tests/metal_image_stack.rs`'s
  `metal_rows_of_several_images_through_the_fused_arms_match_the_host`:
  the 64-wide Q8_0 Qwen3-VL tower, three images (4 by 3, a token, then
  a 2 by 5 and a 5 by 2 with nothing between them), through the fused
  dense stack and the per-layer arm against the host in a child: 2.7e-4
  (batches of 16) and 2.1e-4 (batches of 3), every cache's lag the sum
  of the three (18), and every image's rows placeholders. With
  `resume_at` after the first image only, the lag assertion goes red,
  and without it the placeholder check.
- `frink-core`'s `the_lag_after_several_images_is_their_sum`: after
  images of 12, 24, 10 and 10 rows (two adjacent) the lag is 34, the
  sum; an accumulating `resume_at` (`+=`) reads 32 after the second.
- `frink-cli`'s `tests/image_cli.rs`: `qwen2vl_two` and `qwen3vl_three`
  through `--image` given twice and as a comma list, on the host and
  on Metal: libmtmd's 32 tokens. `qwen25vl_adjacent`'s prompt with its
  two markers left out gets them back in front and prints the same.
  Sabotaged: the occurrences reversed; one marker prepended for two
  images.
- `frink-server`: `qwen2vl_two` through all three chat routes, on the
  host and with the Metal decode switched on, libmtmd's 32 tokens and
  the prompt's 44 cache rows as its usage (the three-image goldens
  decode an end of generation within 32 tokens, so the server would
  stop there). `several_image_parts_share_the_requests_marker_in_order`
  holds one marker per request and the part order across messages.

## Step 7 as landed: Gemma 3

`frink -m gemma-3-4b-it.gguf --mmproj mmproj-gemma-3-4b-it-f16.gguf
--image cat.png -p "..."`, and the same projector on the server: the
`gemma3` projector is served on the CPU and on Metal, encoder and
decode. F32 and F16 mmprojs are held to libmtmd; the blocks load BF16
and Q8_0 through the readers the Qwen towers use, with no Gemma 3
golden of their own, and the input projection is F32 or F16, as the
converter writes it. Why Gemma 3 first: "After Qwen" above.

### The encoder, as upstream builds it

`mtmd_graph_siglip` (`models/siglip.cpp:3-37`) over the shared ViT
(`mtmd-graph.cpp:107`, `build_vit`), in its own file here
(`mmproj/gemma3.rs`) over the blocks the Qwen towers use:

| upstream | frink |
|---|---|
| `build_inp` (`mtmd-graph.cpp:342`): one convolution of the patch kernel over the image, raster order, plus `v.patch_embd.bias` when present | `graph::conv_patches`, the convolution the Qwen towers' temporal pair is built from, with the identity order; the bias optional |
| the learned table `v.position_embd.weight` added as it is (Gemma 3 is not among the projectors that resize it, `siglip.cpp:6-8`) | added as it is, `side * side` rows required when present |
| `build_vit` with `NORM_TYPE_NORMAL`: optional `pre_ln`; per block LayerNorm, split Q, K and V with optional biases, no rotation (`rope` is null for siglip), attention at `1/sqrt(d_head)` over every patch, the output projection, LayerNorm, the ungated FFN `hparams.ffn_op` (`FFN_GELU`, `clip.use_gelu`, which the converter always writes, `conversion/gemma.py:273`); optional `post_ln` | `graph::block` with `BlockInputs { rope: None, window_ends: None }` (the Qwen towers pass their rotation; a block with no rotation taps `Qcur`/`Kcur` where the rotated ones would be), `BlockFfn::Gelu` |
| `GGML_ASSERT(n_patches_x == n_patches_y)`, then `ggml_pool_2d(AVG, n_merge)` over the `side x side` grid (`siglip.cpp:18-30`): the f32 CPU kernel sums each window's rows, then its columns, and divides by `k * k`; the output raster order | `gemma3::avg_pool`, the same sums in the same order, on the host on either backend |
| `ggml_rms_norm(eps)` times `mm.soft_emb_norm.weight` (the converter stores `1 + w`) | `NormKind::Rms` with that weight |
| `ggml_mul_mat(cont(transpose(mm.input_projection.weight)), cur)`: the weight is `[n_embd_text, n_embd]` in ggml order, so its transpose is the projection; an F16 weight rounds the activation to f16 on the CPU (`vec_dot_type`) | the weight transposed at load into a `Linear` of `n_embd_text` rows, F32 or F16, through the same `Matrix` products |
| `n_merge` 4, or `clip.vision.projector.scale_factor` when present (`mtmd-model.cpp:651-660`; the converter writes it only when it is not 4, `conversion/gemma.py:275-283`); `n_mmproj_embd` the input projection's `ne[0]` (`mtmd-model.cpp:5542-5544`) | the same, and `side % n_merge != 0` refused (above) |

Preprocessing is `mtmd_image_preprocessor_fixed_size`
(`mtmd-image.cpp:848-860`, chosen at `mtmd.cpp:1192-1199`): the image
letterboxed into the `image_size` square, `RESIZE_ALGO_BILINEAR`
(`mtmd-model.cpp:658`), `PAD_CEIL`: scale by `min(side / w, side / h)`
in f32, each side `ceil` of its product capped at the square, the
Pillow bilinear filter (support 1, `1 - |x|`), centred on black at
`((side - w') / 2, (side - h') / 2)`. `preprocess::Resize::Letterbox`
is that, sharing the Qwen towers' Pillow resampler (`Resample::Bilinear`
beside their `Bicubic`).

### The decode rules

Two rules part Gemma 3's decode from Qwen's. Each is a parameter of
the one decode path (ADR 0004): `decoder::RowLayout` and
`decoder::RowAttention` on `mmproj::decode::eval_chunks`,
`Decoder::forward_embd_batch` and the 6a device arms.

| upstream | frink |
|---|---|
| positions follow the TEXT model's rope type, not the projector (`mtmd.cpp:917-933`): a NEOX `gemma3` text model is `MTMD_POS_TYPE_NORMAL`, so image row `i` at `p0` is at `p0 + i` in every stream and the image advances `n_past` by its row count (`mtmd_image_tokens_get_n_pos`); the dumper's `chunk image` line prints the rows twice where M-RoPE prints the grid | `Decoder::embedding_rows()` answers `RowLayout::Text` for a model whose facts say so (`TopologyFacts::text_position_embedding_rows`, set on `gemma3`, citing `gemma3.cpp:88`, and since Pixtral on `llama` and `mistral3`); each batch is `EmbdPositions::Run(n_past + i * n_batch)`; `ImageRows::n_pos(Text)` is `n_tokens`, so no position lag |
| the image rows are not scaled: `build_inp_embd` multiplies the token lookup by `sqrt(n_embd)` and leaves `ubatch.embd` alone (`llama-graph.cpp:3021-3045`) | the rows reach the first block as they are; the `embedding_scale` refusal stays for M-RoPE rows only |
| `mtmd_decode_use_non_causal` is true for `gemma3` (`mtmd.cpp:4955-4975`), so `mtmd_helper_eval_chunk_single` sets `llama_set_causal_attn(false)` around each image batch and back after (`mtmd-helper.cpp:88-104,171-172`) | `VisionTower::decode_attention()` answers `RowAttention::NonCausal` for Gemma 3 and `Causal` for the Qwen towers; `ImageRows.attention` carries it to every batch |
| with causal attention off, a query sees every cached cell of its sequence, the batch's later rows included; the sliding window still hides a cell `n_swa` or more positions behind (`llama-kv-cache.cpp:1716-1880`, `llama_hparams::is_masked_swa`, `llama-hparams.h:573-585`); each batch is one `llama_decode`, so batch `k` sees itself and batches `0..k`, never `k + 1` | the host: `BatchRows::keys_for_query` gives query `b` the batch's end and a window widened by the rows ahead of it (the blocked attention declines a non-causal batch); Metal: `frink_metal::attn::BatchAttention::NonCausal` hands `launch_prefill_attn_block` per-query key ranges (`non_causal_ranges`), and the one-command-buffer layer and the fused dense stack decline a non-causal batch, so it runs on the per-layer arm |
| the markers are `<start_of_image>` and `<end_of_image>` (`mtmd.cpp:1195-1197`) | `VisionTower::image_markers` |

A chunked window (`swa_chunked`, Llama 4) and ALiBi with a non-causal
batch are refused by name: neither is reachable from a served
projector, and neither mask is built for it.

### Fixtures and the oracle

`scripts/make_gemma3_mmproj_fixture.py` writes the tower (patches of 6
over a 96 square: 16 by 16 patches, pooled by the default 4 to 16 rows
of 24; two blocks of width 32 with every bias, a `post_ln`, the table)
in F32 and with `--f16` the converter's mix, and with `--text` a
three-layer `gemma3` text model whose sliding window of 4 (layers 0
and 2) is shorter than the image, so the window and the non-causal
mask meet inside it. The merger's gain is near 1, as step 3 explains.
The text fixture matches libllama on its own (`frink parity`: first
token and 32 greedy steps MATCH, worst KL 6.8e-8;
`tools/oracle/fixtures.tsv`).

New goldens (`tools/oracle/goldens.tsv`): `GEMMA3_SMALL`, `_LARGE`,
`_TALL` and `_F16` (kind `mtmd`, `tests/common/mmproj_gemma3_goldens.rs`)
and four decode goldens:

| golden | images | `n_batch` | what it holds |
|---|---|---|---|
| `gemma3_small` | `small` (31 by 19, letterboxed with 18 and 19 black rows) | 16 | the image in one batch, all of it visible to every row within the window |
| `gemma3_tall` | `tall` (40 by 95, letterboxed across) | 16 | the only image whose tokens change with the markers swapped |
| `gemma3_large_b5` | `large` | 5 | four batches, each non-causal within itself and causal across |
| `gemma3_two_b5` | `tall`, `small`, text between | 5 | the second image at the first's start plus its 16 rows plus the text |

Each golden's top two logits are at least 0.04 apart at every step
in the oracle's answer, over the Metal encoder's rounding. The
committed goldens are CI's x86 oracle's answer (ADR 0011), which moved
this Mac's by 2.5e-5 to 1.95e-4 (embeddings) and 1.1e-4 to 1.7e-4
(decode logits), every token and chunk line the same.

### Proof

On the M5 Max (2026-12-19), against the committed (x86) goldens.

- `tests/mmproj_gemma3_graphs.rs`: the four embeddings within 2.5e-5
  to 1.94e-4 (bit for bit against libmtmd built on this Mac: the
  spread is arm64 against x86). Stretching the image to the square instead of
  letterboxing it, or leaving the table out, misses by far more than
  the 5e-3 tolerance. `scale_factor` 4 written out is the default's
  answer, 2 pools to 8 by 8, and 3 is refused. Every refusal above
  is reached by an edited copy of the fixture; a missing input
  projection or norm is invalid. Sabotaged: the pool dividing by
  `k * k + 1` (its unit test and every golden red), the letterbox one
  row lower (`small`, `large` and the F16 golden red; `tall` fills the
  square's height, so it has no vertical offset to get wrong), the
  tiling refusal removed (red).
- `tests/mtmd_decode_graphs.rs`, on the host: every chunk line,
  `n_past` and all 32 tokens exactly, and the logits:

  | golden | max \|delta\| over 32 steps | max KL | tokens |
  |---|---|---|---|
  | `gemma3_small` | 7.0e-6 | 6.3e-12 | MATCH |
  | `gemma3_tall` | 3.0e-4 | 1.1e-8 | MATCH |
  | `gemma3_large_b5` | 6.5e-5 | 3.3e-10 | MATCH |
  | `gemma3_two_b5` | 3.4e-5 | 8.6e-11 | MATCH |

  They were 8.1e-4 to 1.25e-3 while frink's gated GELU was the tanh formula
  and not ggml's f16 table (#969), so most of the spread was the text
  tower's and not the image's.
  `gemma3_rows_are_non_causal_unscaled_and_one_position_each`: the
  image decoded causally misses by 0.031 to 0.091 on the first logits,
  its rows scaled by `sqrt(n_embd)` by 0.46 to 0.56, and the text
  resumed at the pooled side by 0.13 to 0.44. Sabotaged:
  `decode_attention` answering `Causal` for Gemma 3 turns all four
  goldens red; the non-causal window one key wider
  (`keys_for_query`) turns them red too, and its unit test.
- On Metal (`metal::metal_decodes_through_an_image_as_libmtmd_does`,
  now 17 goldens, every token libmtmd's): with the host encoder the
  four Gemma 3 goldens' worst logit is 6.9e-4 to 1.36e-3, with the
  Metal encoder 1.22e-3 to 1.62e-3 (the 17's worst stays 2.26e-2,
  `qwen2vl_two`). The three sabotages miss by 0.091, 0.46 and 0.13 on
  Metal, either encoder
  (`metal_gemma3_rows_are_non_causal_unscaled_and_one_position_each`).
  Sabotaged: `BatchRows::metal_attention` answering `Causal`; red at
  `gemma3_small` step 0 (0.091). `frink-metal`'s
  `a_non_causal_query_sees_the_whole_batch_within_its_window` holds
  the ranges (a window one key wider: red).
- `tests/mmproj_metal_graphs.rs`: the Gemma 3 tower on Metal against
  libmtmd, max 4.7e-3 to 7.3e-3, mean 6.6e-4 to 1.2e-3 over the four
  goldens, and `encode_image_on(Metal)` is the Metal encoder's answer.
- `frink-cli`'s `tests/image_cli.rs` (`gemma3_small`, `gemma3_tall`)
  and `frink-server`'s `a_gemma3_image_reaches_libmtmds_tokens_through_every_chat_route`
  (`gemma3_tall`, all three chat routes), on the host and on Metal:
  libmtmd's 32 tokens. Greedy tokens alone do not tell the attention
  rule apart on these fixtures (a causal image keeps every argmax);
  they hold the wiring. Sabotaged: the two markers swapped; red.

## Step 7 as landed: Pixtral

`frink -m Mistral-Small-3.1-24B-Instruct-2503-Q4_K_M.gguf --mmproj
mmproj-Mistral-Small-3.1-24B-Instruct-2503-f16.gguf --image cat.png -p
"..."`, Pixtral 12B the same way, and the same projector on the server:
the `pixtral` projector is served on the CPU and on Metal, encoder and
decode, with Mistral Small's patch merger and without it (Pixtral 12B).
F32 and F16 mmprojs are held to libmtmd; the blocks load BF16 and Q8_0
through the readers the other towers use, with no Pixtral golden of
their own. Both text towers were already served: Mistral Small 3.1 and
3.2 convert to `mistral3` (`conversion/mistral3.py:15-34`), Pixtral 12B
to `llama` (`conversion/__init__.py:212`).

### The encoder, as upstream builds it

`mtmd_graph_pixtral` (`models/pixtral.cpp:1-90`) over the shared ViT,
in its own file here (`mmproj/pixtral.rs`) over the blocks the other
towers use:

| upstream | frink |
|---|---|
| `build_inp` (`mtmd-graph.cpp:342`): the patch convolution, raster order, plus `v.patch_embd.bias` when present; no position table | `graph::conv_patches` with the identity order, the bias optional |
| `build_vit(NORM_TYPE_RMS, hparams.ffn_op)`: optional `pre_ln`, per block RMS norm, split Q, K and V with optional biases, the 2D RoPE on Q and K, attention over every patch, RMS norm, `build_ffn` with the gate (`FFN_SILU`, `clip.use_silu`, which the converter writes for `hidden_act = silu`, `conversion/llava.py`); Pixtral is not in the legacy up/down swap (`mtmd-model.cpp:1838-1853`) | `graph::block` with `BlockInputs { rope: Some(..), window_ends: None }`, `BlockFfn::SwiGlu` |
| `build_rope_2d(pos_h, pos_w, 10000, interleave_freq = true)` (`mtmd-graph.cpp:631-679`): two NORM `ggml_rope_ext` of `d_head / 2` dims, the first over dims `[0, d/2)` by the patch row, the second at offset `d/2` by the column with `freq_scale = powf(10000, -2/d)`; on the CPU each is `ggml_rope_cache_init` (`theta *= theta_scale` per pair) and `rope_yarn`'s `freq_scale * theta`, pairs `(2i, 2i + 1)`. So band `i` of the row half turns at `10000^(-4i/d)`, band `j` of the column half at `10000^(-(4j+2)/d)` | `ops::VisionRope::two_d`: Qwen's table with a column scale and `RopePairs::Adjacent` (one rotation type, two parameters, ADR 0004); on Metal `VisionRopeLayout::TwoD` builds the divisors and runs the NORM kernel where Qwen runs NEOX |
| with `mm.patch_merger.weight` (`pixtral.cpp:40-62`): `ggml_rms_norm(eps)` times `mm.input_norm.weight`, the grid viewed `[n_embd, px, py]` and permuted to an `n_embd`-channel image, `ggml_im2col` with an `n_merge` kernel at stride `n_merge` (each merged token its window's values channel-major, `c * m * m + ky * m + kx`), then the merger's product | `PatchMerger`: the norm on the backend, the grid read back, `pixtral::unfold` (a gather, so exact on either backend), the product on the backend |
| `build_ffn(mm.1, mm.2, FFN_GELU)`, each bias optional (`LlavaMultiModalProjector`) | `MergerMlp` with optional biases |
| `[IMG_BREAK]` (`v.token_embd.img_break`) concatenated after every row of merged tokens, the last row's cut off (`pixtral.cpp:65-84`): `nx * ny + ny - 1` rows (`mtmd-model.cpp:5231-5241`) | `pixtral::with_breaks`, on the host after the read-back |
| `n_merge` from `clip.vision.spatial_merge_size`, 1 when absent (`mtmd-model.cpp:496-528`); `n_mmproj_embd` is `mm.2`'s `ne[1]` (`mtmd-model.cpp:5502`) | the same |

Preprocessing is `mtmd_image_preprocessor_dyn_size`
(`mtmd-image.cpp:867-891`): `calc_size_preserved_ratio`
(`mtmd-image.cpp:192-233`) sizes the image to a multiple of
`patch * n_merge` within `set_limit_image_tokens(8, 1024)` and
`set_default_max_patches` (`mtmd-model.h:272-315`), each side by
`std::round` (`image_round_half_even` stays false for Pixtral, where
Qwen's arm sets it: 105 by 68 is 104 by 72 here, 104 by 64 under
half-to-even), then `img_tool::resize` with the default `PAD_CEIL`
(`mtmd-image.cpp:98-150`) letterboxes the image into that box, bicubic,
centred on black. `preprocess::Resize::SmartLetterbox` is that: Qwen's
`SmartResize` (with the rounding now a field, `round_half_even`) and
Gemma's letterbox, generalised to a box that is not square.

### The decode

No rule of its own. A `mistral3` or `llama` text model ropes NORM, so
the rows are `MTMD_POS_TYPE_NORMAL` (`mtmd.cpp:917-933`), one position
each, the image advancing `n_past` by its row count;
`build_inp_embd(model.tok_embd)` (`mistral3.cpp:137`, `llama.cpp:108`)
scales nothing; `mtmd_decode_use_non_causal` (`mtmd.cpp:4955-4975`) does
not name Pixtral, so the batches are causal; and the markers are none
before the image and `[IMG_END]` after (`mtmd.cpp:1210-1219`). So
`text_position_embedding_rows` is now set on `llama` and `mistral3`
(their facts cite those lines), and `VisionTower` answers `Causal` and
`("", "[IMG_END]")` for Pixtral; an empty marker adds no text. A
`mistral3` file with `attention.temperature_scale` (Ministral 3,
`conversion/mistral3.py:27-33`) refuses embedding rows by name, as
before: the temperature would turn the image rows' queries too, and no
golden holds that.

### Fixtures and the oracle

`scripts/make_pixtral_mmproj_fixture.py` writes the tower in Mistral
Small's shape (patches of 5, merge 2, two SiLU-gated blocks of width 32
with heads of 16, a `pre_ln`, the merger, `mm.1` and `mm.2` without
biases), with `--f16` the converter's mix (the patch kernel and the
merger F16 too, `MmprojModel.tensor_force_quant`), with `--no-merger`
Pixtral 12B's shape (merge 1, the projector's biases), and with `--text`
and `--text-llama` the two text towers: two layers, GQA, NORM RoPE, an
SPM vocabulary holding `[IMG_BREAK]` and `[IMG_END]`. The merger's and
projector's gain is near 1, as step 3 explains. Three choices came from
measurements:

- The patch is 5, so the im2col row (75) is not a multiple of 8. A first
  cut used 4 (a row of 48): an F16 patch kernel, which the converter
  always writes under `--outtype f16`, then takes ARM's FP16 `tinyBLAS`
  (accumulating in f16) on a Mac and the f32 one on x86 (step 1, ADR
  0009), and CI's x86 oracle put the F16 golden 4.3e-2 from this Mac's.
  At 5 the align is 10, so 105 is a half step (10.5): `std::round` and
  half-to-even part there.
- The vision blocks' Q and K are at 0.5, not Gemma's 0.8: at 0.8 the
  attention amplified the Metal encoder's half rounding to 0.135 on the
  tall image, past its 0.12 bound. Pixtral 12B's `mm.1` is at half the
  merged tower's gain, as its rows reach it without a norm.
- The text towers' Q and K are 0.1 and the head 0.25, the other
  fixtures' value: with Q and K at 0.4 the attention was sharp enough
  that the Metal encoder's rounding moved a logit by most of one.

Each text fixture matches libllama on its own (`frink parity`: first
token and 32 greedy steps MATCH, worst KL 7.1e-13 and 2.8e-13;
`tools/oracle/fixtures.tsv`).

New goldens (`tools/oracle/goldens.tsv`): `PIXTRAL_SMALL`, `_LARGE`,
`_TALL`, `_F16`, `PIXTRAL12B_SMALL` and `PIXTRAL12B_TALL` (kind `mtmd`,
`tests/common/mmproj_pixtral_goldens.rs`) and five decode goldens:

| golden | images | `n_batch` | what it holds |
|---|---|---|---|
| `pixtral_small` | `small` (31 by 19, scaled up to the 8-token floor, boxed to 40 by 30, the image 40 by 25 two rows down) | 16 | 4 by 3 merged tokens and two breaks, 14 rows at positions 2 to 15 |
| `pixtral_tall` | `tall` (40 by 95, boxed to 40 by 100) | 16 | 4 by 10, nine breaks: a grid taller than wide |
| `pixtral_large_b5` | `large` (105 by 68, boxed to 110 by 70) | 5 | 11 by 7 and six breaks, 83 rows over 17 causal batches |
| `pixtral_two_b5` | `tall`, `small`, `[IMG]` between | 5 | the second image as many positions past the first as it has rows |
| `pixtral12b_small` | `small` (boxed to 30 by 20) | 16 | no merger: 6 by 4 patches and three breaks through the `llama` tower |

`PIXTRAL12B_TALL` (8 by 19 patches, 170 rows) has no decode golden of
its own. The text towers' seeds were chosen so that each golden's top
two logits are at least 0.059 apart at every step in the oracle's
answer, over three times the Metal encoder's worst. The committed
goldens are CI's x86 oracle's answer (ADR 0011), which moved this Mac's
by 5.1e-4 to 3.6e-3 (embeddings) and 7.6e-5 to 6.4e-4 (decode logits),
every token and chunk line the same.

### Proof

On the M5 Max (2026-12-19), against the committed (x86) goldens.

- `tests/mmproj_pixtral_graphs.rs`: the six embeddings within 5.1e-4 to
  3.6e-3 (`PIXTRAL12B_TALL` the widest, under the 5e-3 tolerance), and
  bit for bit against libmtmd built on this Mac: the spread is arm64
  against x86.
  The image stretched to its box instead of letterboxed misses by 2.44.
  Every refusal above is reached by an edited copy of the fixture; a
  missing `[IMG_BREAK]` row or input norm, or a merge of 0, is invalid.
  Sabotaged: Qwen's rope (`VisionRope::new`) in place of `two_d` (every
  golden red, 2.7 to 5.8 off), the column scale left at 1 (every golden
  red, 2.6 to 5.3 off),
  the unfold patch-major (every merger golden red, and its unit test), a
  break after the last row too (every golden red, and its unit test),
  half-to-even rounding (`large` and the F16 golden red, and the loader
  test).
- `tests/mtmd_decode_graphs.rs`, on the host: every chunk line, `n_past`
  and all 32 tokens exactly, the logits within 7.6e-5 to 6.4e-4, max KL
  3.4e-8 (3.3e-6 and 7.6e-13 against this Mac's libllama). `pixtral_rows_are_causal_and_unscaled`: the image decoded
  non-causally misses by 0.16 to 1.0 on the first logits, its rows
  scaled by `sqrt(n_embd)` by 1.23 to 1.35. Sabotaged:
  `decode_attention` answering `NonCausal` for Pixtral turns all five
  goldens red.
- On Metal (`metal::metal_decodes_through_an_image_as_libmtmd_does`, now
  22 goldens, every token libmtmd's): with the host encoder the five
  Pixtral goldens' worst logit is 4.8e-4 to 1.2e-3, with the Metal
  encoder 5.5e-3 to 1.7e-2 (the 22's worst stays 2.26e-2,
  `qwen2vl_two`). The two sabotages miss by 1.0 and 1.23 on Metal,
  either encoder (`metal_pixtral_and_llava_rows_are_causal_and_unscaled`).
- `tests/mmproj_metal_graphs.rs`: the Pixtral tower on Metal against
  libmtmd, max 8.0e-3 to 4.8e-2, mean 1.2e-3 to 3.7e-3 over the six
  goldens (Pixtral 12B's the widest: no merger, so every patch's rounding
  reaches the projector). `frink-metal`'s
  `the_vision_rope_turns_rows_then_columns` runs both layouts against an
  f64 reference, and `the_two_d_rope_divisors_interleave_the_frequencies`
  holds the divisors.
- `frink-cli`'s `tests/image_cli.rs` (`pixtral_tall`,
  `pixtral12b_small`) and `frink-server`'s
  `a_pixtral_image_reaches_libmtmds_tokens_through_every_chat_route`
  (`pixtral_tall`), on the host and on Metal: libmtmd's 32 tokens.
  Sabotaged: the end marker dropped; red.

## Step 7 as landed: LLaVA 1.5

The `mlp` projector is served on the CPU and on Metal, encoder and
decode, from the CLI, the server and the library: LLaVA 1.5, and Yi-VL's
normed form of the same type. F32 and F16 mmprojs are held to libmtmd;
the blocks load BF16 and Q8_0 through the readers the other towers use,
with no LLaVA golden of their own. The text model is a plain `llama`,
already served through embedding rows for Pixtral 12B.

**No real LLaVA file has been run** (agents download no models). The run
still to do, against `llama-mtmd-cli` built at the pin, with the files of
upstream's own test (`second-state/Llava-v1.5-7B-GGUF`, `tools/mtmd/tests.sh`):

```bash
llama-mtmd-cli -m llava-v1.5-7b-Q4_K_M.gguf \
  --mmproj llava-v1.5-7b-mmproj-model-f16.gguf --image cat.png \
  --chat-template vicuna -p "What is in this picture?" -n 64 --temp 0

frink -m llava-v1.5-7b-Q4_K_M.gguf \
  --mmproj llava-v1.5-7b-mmproj-model-f16.gguf --image cat.png \
  --no-cnv --repeat-penalty 1.0 -n 64 --temp 0 \
  -p $'USER: <__media__>What is in this picture?\nASSISTANT:'
```

The GGUF carries no chat template and frink takes no built-in template
name but `chatml`, so the second command passes what `vicuna` renders.

### The encoder, as upstream builds it

`mtmd_graph_llava` (`models/llava.cpp`), in its own file here
(`mmproj/llava.rs`) over the blocks the other towers use:

| upstream | frink |
|---|---|
| `build_inp`: the patch convolution, raster order, plus `v.patch_embd.bias` when present; the square need not be a multiple of the patch (the convolution drops the rest) | `graph::conv_patches`, `LlavaVision::side` |
| `ggml_concat(inp, class_embedding, 1)` when the file has `v.class_embd`: the class token AFTER the patches | the rows read back, the class row appended |
| `+ ggml_get_rows(position_embeddings, 0..n_pos)` | the table, widened to f32 when the script wrote it F16 (`Reader::row_table`) |
| `max_feature_layer` (`llava.cpp:11-32`): the deepest of `clip.vision.feature_layer`, counted in blocks run, or `n_layer - 1` when the key is absent: the last block is skipped | `llava::blocks_to_run`; the skipped blocks are read and dropped |
| per block: LayerNorm, split Q, K and V with optional biases, no rotation, `build_ffn` ungated with `FFN_GELU` (`clip.use_gelu`) or `FFN_GELU_QUICK` (neither key, CLIP's) | `VisionLayer::forward`, `BlockFfn::{Gelu, GeluQuick}` |
| the legacy swap of `ffn_up` and `ffn_down`, which lists `mlp` (the script names `fc1` `ffn_down`) | `BlockShape::legacy_ffn_swap` |
| `post_ln` when present, then `ggml_get_rows(embeddings, patches)` with `patches[i] = i + 1` when there is a class token (`mtmd-subcontext.cpp:2107-2114`) | the rows read back, the first dropped |
| `mm.0`, `ggml_gelu`, `mm.2`; or, with `mm.3.weight` (`PROJECTOR_TYPE_MLP_NORM`), `mm.0`, LayerNorm `mm.1`, GELU, `mm.3`, LayerNorm `mm.4` | `LlavaProjector` |

**The class token is not where the Hugging Face model has it.** There it
is row 0 and the projector takes rows 1 on, every patch. At the pin it is
the last row, and the selection still skips row 0: the first patch never
reaches the text model, the class row does, in the last place, and each
patch is added the position of the one before it (patch `i` takes table
row `i`, which the checkpoint trained as patch `i - 1`'s, row 0 being the
class token's). This was read in the graph and then confirmed on the
fixture: frink's rows in that order equal libmtmd's bit for bit, and the
Hugging Face positions miss by 4.6. frink follows libmtmd (ADR 0001); it
is not a deviation, but it is what to look at first if a real LLaVA
answers worse than its Hugging Face original in both engines.

Preprocessing is `mtmd_image_preprocessor_fixed_size`, Gemma 3's, with
the defaults `PAD_CEIL` and bicubic and the pad colour (122, 116, 104)
the `mlp` arm sets (`mtmd-model.cpp:297-316`): `Resize::Letterbox` now
carries its filter and pad colour.

The block loader is now one function (`Reader::vit_blocks`, with a
`BlockShape` for the fused QKV, the required biases and the legacy swap)
where the Qwen, Gemma 3 and Pixtral loaders each had a loop of their own.

### The decode

No rule of its own: rows at text positions, one each, unscaled
(`MTMD_POS_TYPE_NORMAL`, `llama` ropes NORM), causal
(`mtmd_decode_use_non_causal` does not name it), and no marker on either
side (`mtmd.cpp:1053-1067`). So two images with no text between them are
two image chunks with nothing at all between.

### Fixtures and the oracle

`scripts/make_llava_mmproj_fixture.py` writes LLaVA 1.5's shape (class
token, `pre_ln`, quick GELU, the swapped FFN names, `feature_layer = [3]`
of 3 blocks, 65 rows), the same with `--f16` as the script writes it by
default, and with `--norm` Yi-VL's projector over the opposite of each
option (no class token, a patch bias, a `post_ln`, GELU, no
`feature_layer`, a 40-pixel square in patches of 6). The text model is
Pixtral 12B's `llama` fixture. Seeds were searched for, so that no decode
step's top two logits are within 0.06 in libmtmd's answer.

New goldens (`tools/oracle/goldens.tsv`): `LLAVA_SMALL`, `_LARGE`,
`_TALL`, `_F16`, `LLAVA_NORM_SMALL` and `LLAVA_NORM_TALL` (kind `mtmd`,
`tests/common/mmproj_llava_goldens.rs`) and four decode goldens:
`llava_small`, `llava_large_b5` (`n_batch` 5), `llava_two_b5` (`tall`,
`small`, adjacent, the prompt opening on them) and `llava_norm_small`.

### Proof

On an M5 Max (2026-12-19). The committed goldens are CI's x86 oracle's
answer (ADR 0011), which rewrote this Mac's by up to 2.6e-3 (embeddings)
and 2.9e-4 (decode logits), every token and chunk line the same.

- `tests/mmproj_llava_graphs.rs`: all six embeddings within 2.6e-3, and
  bit for bit against libmtmd built on this Mac. The
  image stretched to the square misses by 5.4, padded with black by 6.8,
  resampled bilinearly by 2.2, the last block skipped by 3.6.
- `tests/mtmd_decode_graphs.rs`, on the host: every chunk line, `n_past`
  and all 32 tokens exactly, the logits within 2.9e-4, max KL 7.2e-9
  (3.7e-6 and 8.2e-13 against this Mac's libmtmd).
  Decoded non-causally the image misses by 0.026 to 0.24 on the first
  logits, scaled by `sqrt(n_embd)` by 0.88 to 1.09.
- On Metal, every token libmtmd's: the four goldens' worst logit is
  6.6e-4 with the host encoder and 6.7e-3 with the Metal encoder; the
  tower alone (`tests/mmproj_metal_graphs.rs`) is within max 2.8e-2,
  mean 3.0e-3 of libmtmd.
- `frink-cli`'s `llava_through_the_cli` (all four decode goldens) and `frink-server`'s
  `a_llava_image_reaches_libmtmds_tokens_through_every_chat_route`, on
  the host and on Metal: libmtmd's 32 tokens.
- Sabotaged, each red: row 0 kept and the class row dropped (the Hugging
  Face selection), the feature layer ignored, the last block not skipped,
  a black pad, the bilinear filter, `mm.1`'s norm dropped, the legacy FFN
  swap off, an F16 position table misread, causal attention off, each
  refusal removed. An `[IMG_END]` after the image reds the chunk lines and
  the server's test, but of the greedy tokens only `llava_large_b5`'s,
  which is why the CLI test runs that one.

## Step 7 as landed: tiled images

One image may become several image chunks. Upstream's preprocessors
return a list (`mtmd_image_preproc_out`: an overview, the entries, and
`grid_x` by `grid_y`), and `add_media` (`mtmd.cpp`) lays it out with the
projector's slice markers. Here:

| what | where |
|---|---|
| what one image becomes: itself, or an overview and a grid of tiles | `mmproj::tiles::ImageParts` |
| how a projector cuts it, from sizes alone or with the pixels | `Resize::{plan, apply}`, `TileResize` |
| the text between the parts, overview first or last, rows ended or not | `mmproj::markers::{ImageMarkers, TileMarkers}` |
| the chunks of the prompt | `decode::tokenize`, over planned or encoded parts |
| encoding them, one at a time and in order | `VisionTower::encode_chunks` |

`mtmd_helper_eval_chunks` does nothing between two chunks, and neither
does `eval_chunks`, which did not change: a tile is an image chunk like
any other, at the running position.

- **The context is checked first.** `VisionTower::plan` works out every
  part from the image's size, so the CLI and the server know a prompt's
  rows before a pixel is resized. A prompt that does not fit gets the
  refusal a long text prompt gets, and nothing is encoded.
- **Memory.** The pixels of one image's parts are held at a time.
- **Bounds.** A resized side must be 1 to 65536, as upstream throws on
  anything else, and an image's tiles together may hold no more pixels
  than the largest image frink decodes (2^26). Upstream has no such
  second bound. Both are refused by name, before any allocation.
- **The server's caches.** An image prompt skips the response cache. In
  the prefix cache a tile is known by its image's file, its index and its
  grid, so tiles of two images cannot meet there.
- **A marker the vocabulary does not hold is refused by its text.**
  `lookup_token` returns -1 for it and upstream goes on with that id.

The other projectors did not move: every embedding and decode golden
they have holds with its bytes and its tolerance unchanged, on the CPU
and on Metal, and each still yields one chunk per image.

## Step 7 as landed: Idefics3 (SmolVLM)

The `idefics3` projector is served on the CPU and on Metal, encoder and
decode, from the CLI, the server and the library, through a plain
`llama` text model: SmolVLM and SmolVLM2, still images only. F32 and F16
mmprojs are held to libmtmd; BF16 and Q8_0 blocks load through the
readers the other towers use, with no Idefics3 golden of their own.

**A real SmolVLM has been run**: `ggml-org/SmolVLM-500M-Instruct-GGUF`
(a model of upstream's own test, `tools/mtmd/tests.sh`), Q8_0 text and
Q8_0 mmproj, one 996x1000 JPEG (five image chunks of 64 rows), 48 greedy
tokens, against libmtmd + libllama at the pin on the CPU
(`tools/oracle/mtmd_decode.cpp` with a larger `MTMD_N_CTX`):

- The CPU, with an f32 and with an f16 KV, and the Metal encoder with the
  decode on the CPU: the reference's text.
- The decode on Metal, with either encoder, parts from it at generated
  token 18, where the reference's top two are 0.037 apart, the closest of
  the 48.
- The cause is the precision of Q8_0 activations, not the image path.
  `frink parity` on text alone (20 tokens, 32 steps) is at KL 0 on the
  CPU, at worst 3.135e-3 on Metal, and at worst 3.112e-3 on the CPU with
  `FRINK_CPU_INT_DOT=0`, at the same steps ([CLI](../CLI.md)).

Still to do, against `llama-mtmd-cli` itself:

```bash
llama-mtmd-cli -m SmolVLM-500M-Instruct-Q8_0.gguf \
  --mmproj mmproj-SmolVLM-500M-Instruct-Q8_0.gguf --image cat.png \
  -p "What is in this picture?" -n 64 --temp 0

frink -m SmolVLM-500M-Instruct-Q8_0.gguf \
  --mmproj mmproj-SmolVLM-500M-Instruct-Q8_0.gguf --image cat.png \
  -p "What is in this picture?" -n 64 --temp 0 --repeat-penalty 1.0
```

Run the second with `-dev none` too, on an image wider than tall and on
one taller than wide.

### The encoder, as upstream builds it

`mtmd_graph_siglip` (`models/siglip.cpp`), the file Gemma 3 uses. The
tower is now `mmproj/siglip.rs`, loaded and run by both; the arm is
`mmproj/idefics3.rs`:

| upstream | frink |
|---|---|
| the patches, the learned positions, the blocks, `post_ln` | `Siglip::forward` |
| `build_patch_merge_permute`: each `scale_factor` square block of patches one row, its patches end to end, row by row inside the block; asserts a factor above 1 | `idefics3::pixel_shuffle`; a factor of 1 (the loader's default) is invalid |
| `mm.model.fc`, no bias | `Idefics3Vision::fc` |

`mtmd_image_preprocessor_idefics3` (`mtmd-image.cpp:1316`) has two ways:

- **With `clip.vision.preproc_image_size`**: the image is scaled, up or
  down, until its longer side is that size, the other side truncated and
  made even; then stretched to whole tiles; then the overview is made
  from THAT image, not the original. Three Lanczos resizes.
- **Without it** (files converted before the key): each side is rounded
  to whole tiles, at least one; the tiles are cut from the image
  letterboxed on black and the overview is stretched from the original,
  both bicubic.

So every image is tiled. A small one in a file with the key is scaled
up; in a file without it, it is one tile beside its overview.

### The decode

Causal, at text positions, unscaled. Each tile is
`<fake_token_around_image><row_R_col_C>` and its rows, R and C from 1,
with a newline between the rows of tiles and none after the last. The
overview comes last: `"\n\n"`, `<fake_token_around_image>`,
`<global-img>`, its rows, `<fake_token_around_image>`. The markers are
looked up as whole vocabulary entries (`Tokenizer::find_piece`), not
tokenized.

### What is refused

A bias on `mm.model.fc`, a class embedding, a fused QKV, an FFN that is
not the ungated GELU, a `scale_factor` that does not tile the patch
grid, a `preproc_image_size` over 65536, and any tensor the tower does
not consume, by name. A missing or misshapen `mm.model.fc` and a factor
of 1 are invalid, as they are upstream.

### Fixtures and the oracle

`scripts/make_idefics3_mmproj_fixture.py`: tiles of 36 pixels in patches
of 6, a longest edge of 108 and a shuffle of 2, so nine rows a tile; the
same with `--f16`; `--no-edge` without the longest edge; and `--text`,
a `llama` model whose vocabulary holds the markers. `large` is cut 3
across and 2 down, `tall` 2 across and 3 down, `strip` (150x12, new) 3
by 1, and `small` without the longest edge is one tile. The text seed
and the prompts were searched for, so that no decode step's top two
logits are within 0.06 in libmtmd's answer.

`tools/oracle/mtmd_embd.cpp` now prints the rows of every image chunk
in prompt order. New goldens (`tools/oracle/goldens.tsv`): six
embeddings (`tests/common/mmproj_idefics3_goldens.rs`) and four decodes,
`idefics3_large`, `idefics3_two_b5` (two images, 14 image chunks,
`n_batch` 5), `idefics3_strip` and `idefics3_noedge_small`.

### Proof

On an M5 Max (2026-12-19). The committed goldens are CI's x86 oracle's
answer (ADR 0011), which rewrote this Mac's by up to 9.5e-4 (embeddings)
and 7.2e-5 (decode logits), every token and chunk line the same.

- `tests/mmproj_idefics3_graphs.rs`: all six embeddings, every tile and
  overview, within 9.5e-4, and bit for bit against libmtmd built on this
  Mac.
- `tests/mtmd_decode_graphs.rs`, on the host: every chunk line, `n_past`
  and all 32 tokens of the four goldens exactly, the logits within
  7.3e-5, max KL 3.2e-10 (5.9e-6 and 3.8e-12 against this Mac's
  libmtmd). Decoded non-causally
  the first logits miss by 0.03 to 0.13, scaled by `sqrt(n_embd)` by 1.6
  to 1.8.
- On Metal, every token libmtmd's: the worst logit is 2.0e-3 with the
  host encoder and 8.4e-3 with the Metal encoder. The tower alone
  (`tests/mmproj_metal_graphs.rs`) is within max 1.1e-2, mean 1.2e-3.
- `frink-cli`'s `idefics3_through_the_cli` (the four decode goldens) and
  `frink-server`'s
  `idefics3_images_reach_libmtmds_tokens_through_every_chat_route` (two
  images, 14 image chunks), on the host and on Metal.
- The context: `every_tile_counts_against_the_context` (CLI) and
  `a_prompt_past_the_context_is_refused_before_its_tiles_are_encoded`
  (server).
- Sabotaged, each red: tiles cut column by column, the resized side not
  made even, the older files' tiles stretched, a Lanczos support of 2,
  the shuffle's order, the overview first, row and column swapped, a
  newline before the first row, causal attention off, an image counted
  as one row, the plan's grid swapped, the pixel bound loosened, the
  markers looked up among special tokens only, each refusal removed.

## Step 7 as landed: InternVL

The `internvl` projector is served on the CPU and on Metal, encoder and
decode, from the CLI, the server and the library, through a `qwen2` text
model: InternVL 2.5 and 3. F32 and F16 mmprojs are held to libmtmd; BF16
and Q8_0 blocks load through the readers the other towers use, with no
InternVL golden of their own.

The sizes whose text model is InternLM (`internlm2`) are refused when
the image reaches the text model, by that model's name: only `qwen2` is
held to libmtmd here.

**A real InternVL3 has been run**: `ggml-org/InternVL3-1B-Instruct-GGUF`
(a model of upstream's own test, `tools/mtmd/tests.sh`), Q8_0 text and
Q8_0 mmproj, 48 greedy tokens, against libmtmd + libllama at the pin on
the CPU. The images are upstream's `tools/mtmd/test-1.jpeg` as it is
(640x488, four tiles and the overview), turned a quarter (the same
count), and at 400x305 (the overview alone). Both engines run llama.cpp's
defaults: f16 KV, flash attention
(`MTMD_CTK=f16 MTMD_CTV=f16 MTMD_FLASH_ATTN=1 MTMD_N_BATCH=512
MTMD_N_CTX=4096` for `tools/oracle/mtmd_decode.cpp`).

**On the CPU frink is libllama on one thread**: all 48 tokens of all three
images, every step within KL 5.4e-12, and the encoder's rows (2,523,136
values) bit for bit.

libllama's own text changes with its thread count, since from 512 cells up
it merges one accumulator per thread (split-KV, ADR 0009): between one
thread (`MTMD_THREADS=1`) and its default four it is up to KL 7.4e-3 from
itself. So each run is held to both; a cell names the first generated
token that differs, counted from 0, and how far apart the reference's top
two are there:

| run | reference | 640x488 | 488x640 | 400x305 |
|---|---|---|---|---|
| libllama, 4 threads | 1 thread | 35 (0.017) | 38 (0.100) | 15 (0.017) |
| CPU | 1 thread | same | same | same |
| CPU | 4 threads | 35 (0.068) | 38 (0.038) | 15 (0.032) |
| Metal encoder, CPU decode | 1 thread | 35 (0.017) | 21 (0.024) | same |
| Metal encoder, CPU decode | 4 threads | same | 21 (0.020) | 15 (0.032) |
| CPU encoder, Metal decode | 1 thread | same | 46 (0.045) | same |
| CPU encoder, Metal decode | 4 threads | 35 (0.068) | 38 (0.038) | 15 (0.032) |
| Metal both | 1 thread | same | 1 (0.019) | 25 (0.098) |
| Metal both | 4 threads | 35 (0.068) | 1 (0.153) | 15 (0.032) |

Metal multiplies f32 activations where the CPU rounds them to Q8_0
([CLI](../CLI.md)). That alone, on the CPU with `FRINK_CPU_INT_DOT=0`,
moves the first token of 488x640 by KL 9.2e-3.

An f32 KV is not a like-for-like comparison: libllama casts it to f16
before flash attention and frink keeps it f32 (ADR 0009), which on this
model moves frink's text decode by up to KL 1.3e-2.

Still to do, against `llama-mtmd-cli` itself:

```bash
llama-mtmd-cli -m InternVL3-1B-Instruct-Q8_0.gguf \
  --mmproj mmproj-InternVL3-1B-Instruct-Q8_0.gguf --image cat.png \
  -p "What is in this picture?" -n 64 --temp 0

frink -m InternVL3-1B-Instruct-Q8_0.gguf \
  --mmproj mmproj-InternVL3-1B-Instruct-Q8_0.gguf --image cat.png \
  -p "What is in this picture?" -n 64 --temp 0 --repeat-penalty 1.0
```

Run the second with `-dev none` too.

### The encoder, as upstream builds it

`mtmd_graph_internvl` (`models/internvl.cpp`) is the `build_inp` and
`build_vit` SigLIP uses, so the tower is `mmproj/siglip.rs` with a class
token, and the arm is `mmproj/internvl.rs`:

| upstream | frink |
|---|---|
| `ggml_concat(cls, inp, 1)`: the class token in FRONT of the patches (LLaVA's graph puts it after them), each row its own position, row 0 dropped after the blocks | `Siglip::class_embd` |
| `ls1` and `ls2`, what a block's attention and FFN output are multiplied by | `VisionLayer::{ls1, ls2}`, `VisionOps::mul_rows` |
| `attn_q_norm` and `attn_k_norm` over a whole row, in the 6B ViT | `VisionLayer::{q_norm, k_norm}` |
| RMS norms when the tower is 3200 wide and 45 blocks deep (the 6B ViT of the 26B, 38B and 78B models), LayerNorm otherwise | `internvl::norm_kind` |
| a reshape and `permute(0, 2, 1, 3)`, twice | `graph::pixel_shuffle`, Idefics3's |
| `mm.model.mlp.0`, a LayerNorm with eps 1e-5 whatever the tower's; `.1`, GELU, `.3` | `InternVlVision::{norm, mlp}` |

**The pixel shuffle is Idefics3's.** This plan said InternVL's was of
another order. The two graphs spell it differently, and on the square
grid both give each block's patches end to end, row by row, the blocks in
raster order: one function serves both, bit for bit.

`mtmd_image_preprocessor_internvl` (`mtmd-image.cpp:1482`) is
`llava_uhd`'s with a list of grids:

- An image with no side over `image_size` is not cut. It is the overview
  alone, STRETCHED to the square: one chunk.
- Any other is cut by the grid, of `preproc_min_tiles` to
  `preproc_max_tiles` (1 and 12 when the file has neither), that keeps
  the most of its own pixels and then wastes the least
  (`select_best_resolution`); the image is letterboxed into it on black,
  bicubic, and cut row by row. The overview is added even when the grid
  is a single tile.
- `set_internvl_dhr_res_candidates` bounds each SIDE of a grid by the
  least number of tiles, not only the product: from a least of 2 there is
  no 1 by N grid.

### The decode

Causal, at text positions, unscaled. `<img>`, the tiles row by row, the
overview, `</img>`, with no token between two of them.

`llama-mtmd-cli` and llama-server may put several tiles in one encoder
graph (`support_batch`); `mtmd_helper_eval_chunks`, which the goldens run,
and frink encode them one at a time. Each tile attends to itself only, so
the rows are the same up to rounding. That batched path was read, not run.

### What is refused

An FFN that is not the ungated GELU, a fused QKV, a Q or K norm as long as
one head, a `scale_factor` that does not tile the patch grid, a
non-empty `image_grid_pinpoints` (the common loader would put those grids
in front), a `preproc_max_tiles` whose largest grid passes 65536 pixels a
side or 2^26 in all, and any tensor the tower does not consume, by name.
Invalid, as upstream fails on them: no class token, a position table
without its row, a missing `mm.model.mlp` weight or bias, and tile
counts that allow no grid.

### Fixtures and the oracle

`scripts/make_internvl_mmproj_fixture.py`: tiles of 36 pixels in patches
of 6, a shuffle of 2, at most 6 tiles, so nine rows a tile; with `--f16`
and no tile counts; with `--qk-norm` and at least 2 tiles; and `--text`, a
`qwen2` model with the markers. The tower's eps is 0.1, so that the
projector norm's own 1e-5 shows. `large` is cut 3 across and 2 down, `tall`
2 across and 3 down, `strip` (150x12) 5 by 1, or 3 by 2 from a least of 2,
and `small` (31x19) is not cut. The text seed and the prompts were
searched for, so that no decode step's top two logits are within 0.06 in
libmtmd's answer.

New goldens (`tools/oracle/goldens.tsv`): six embeddings
(`tests/common/mmproj_internvl_goldens.rs`) and four decodes,
`internvl_large`, `internvl_two_b5` (a tiled image and a whole one,
`n_batch` 5), `internvl_small` and `internvl_qknorm_strip`.

**The 6B ViT has no golden in the repository.** libmtmd knows it only by
its real width and depth, and the smallest such file is 25 MB. The
script's `--6b` writes one, and `mtmd_embd` on it was compared by hand
(below).

### Proof

- `tests/mmproj_internvl_graphs.rs`: all six embeddings, bit for bit
  against libmtmd built on the same Mac (the tolerance is the other
  towers', for CI's x86 libmtmd, which is at most
  2.8e-3 off); the class token's place, the shuffle's
  order and the layer scales each shown to decide the rows; and every
  refusal above.
- `tests/mtmd_decode_graphs.rs`: the four decodes on the host CPU, all 32
  greedy tokens equal, logits within 3.6e-6 of the same Mac's libmtmd.
- On Metal (Apple GPU, `--ignored`): the tower within 2.0e-2 of libmtmd
  (mean at most 3.0e-3); the decodes within 1.9e-3 with the host encoder
  and 1.5e-2 with the Metal encoder, every token equal.
- `frink-cli`'s `internvl_through_the_cli` (the four decode goldens) and
  `frink-server`'s
  `internvl_images_reach_libmtmds_tokens_through_every_chat_route` (two
  images, three routes), each also on Metal.
- The 6B tower by hand, once, on a `--6b` file with `large` and `small`:
  bit for bit on the CPU, within 4.8e-3 on Metal. In CI only the rule
  that picks the RMS norm is tested.

## Step 7 as landed: LLaVA 1.6

An `mlp` mmproj with `clip.vision.image_grid_pinpoints` is served on the
CPU and on Metal, encoder and decode, from the CLI, the server and the
library. The tower, the projector and the text model are LLaVA 1.5's
(above); only how an image is cut is new.

**A real LLaVA 1.6 has been run**: `cjpais/llava-1.6-mistral-7b-gguf`
(the repository upstream's `tools/mtmd/tests.sh` uses), `Q3_K_M` text and
F16 mmproj, 48 greedy tokens, on an M5 Max. The images are InternVL's
(above): 640x488 and 488x640 (four tiles and the overview), 400x305 (two),
and the first scaled to 900x250 (three) and to 300x240 (the overview
alone). Both engines run llama.cpp's defaults, f16 KV and flash attention,
with the settings InternVL's run lists, and the prompt
`[INST] <__media__>\nWhat is in this picture? [/INST]`.

Every reference here is libmtmd at the pin built NATIVE
(`GGML_NATIVE=ON`), not CI's portable build: on this K-quant text model
the two builds give different answers with no image at all (ADR 0009,
"Known deviations"). Text only, frink is at KL 0 from the native one.

**On the CPU frink is native libmtmd on one thread**, on all five images:
the encoder's rows (42,467,328 values) bit for bit, KL 0 at each of the 48
steps. libmtmd at four threads, its default, is up to KL 3.0e-3 from
itself at one (split-KV, ADR 0009), and so is frink from it.

The text, against both thread counts and against llama.cpp's own Metal
build (encoder and decode on the GPU). A cell names the first generated
token that differs, counted from 0, and how far apart the reference's top
two are there:

| Image | frink CPU, against 4 threads | frink Metal, against 1 thread | against 4 threads | against llama.cpp Metal | llama.cpp Metal, against 1 thread |
|---|---|---|---|---|---|
| 640x488 | 7 (0.041) | same | 7 (0.041) | same | same |
| 488x640 | same | 29 (0.013) | 29 (0.016) | 29 (0.020) | same |
| 400x305 | same | same | same | same | same |
| 900x250 | same | 22 (0.061) | 22 (0.078) | same | 22 (0.061) |
| 300x240 | 5 (0.101) | 5 (0.052) | 5 (0.101) | 5 (0.008) | 5 (0.052) |

frink's two Metal placements (the encoder on the CPU or on the GPU) give the
same text on every image. The CPU column is the library's KL run, forced
along the reference's tokens; the CLI's own CPU text was run on 400x305 and
300x240 only, and is the one-thread text on both. At 900x250 the words are equal
and the tokens are not: both Metal builds spell "ASTRONAUTS" from `STR` at
token 22 where the CPU takes `ST`.

**300x240 is a three-way tie at token 5** ("front", "page",
"clipping"). One-thread libmtmd has its top two 0.052 apart and takes
"front"; frink's Metal decode takes "page" by 0.072. Between frink's Metal
and CPU logits at that step the largest difference is 0.174 and that gap
moves by 0.124, more than its size. llama.cpp's Metal build moves as much:
0.193 from its own one-thread CPU answer, "clipping" over "page" by 0.008.
frink's Metal logits are KL 2.6e-4 from that build (0.111 at most), closer
than either is to the CPU (1.5e-3 for frink).

### The preprocessor, as upstream builds it

`mtmd_image_preprocessor_llava_uhd` (`mtmd-image.cpp:591-735`) with
pinpoints is InternVL's preprocessor with the file's own grids
(`TileRule::Pinpoints`):

- An image with no side over `image_size` is not cut. It is the overview
  alone, STRETCHED to the square, where LLaVA 1.5 letterboxes it.
- Any other takes the pinpoint that keeps the most of its own pixels and
  then wastes the least (`select_best_resolution`), the earlier of two
  that tie. The pairs are `(width, height)`.
- The image is letterboxed into it, bicubic, on BLACK: the `mlp` arm sets
  CLIP's mean as the refined pad only in its branch without pinpoints
  (`mtmd-model.cpp:305-315`). It is cut row by row.

What the pin does not do, though the Hugging Face model does:

- **No unpadding.** `mm_patch_merge_type = spatial_unpad` is parsed and
  no `mlp` graph reads it: the rows of the black bars reach the text
  model.
- **No `image_newline`.** No `mlp` graph reads it, and the script writes
  it as `model.image_newline`, which the loader does not look up.
- **The overview comes LAST.** The arm sets no marker and leaves
  `ov_img_first` at its default, false (`mtmd.cpp:878`, `:1053-1067`).
  The Hugging Face model has it first, and so did this plan until the
  goldens were built.

### The decode

Causal, at text positions, unscaled: the tiles row by row, then the
overview, with no token around or between them.

### What is refused

A pinpoint that is not whole tiles of `image_size`: upstream cuts smaller
tiles at the right and bottom edges beside a grid counted without them,
and then asserts on the number of chunks (`mtmd.cpp:2122`). A pinpoint
past 65536 pixels a side or 2^26 in all. Both at load, by name. Invalid: a
list of odd length, and a value that is no size.

### Fixtures and the oracle

`scripts/make_llava_mmproj_fixture.py --anyres`: tiles of 36 pixels in
patches of 9, so 16 rows a tile, and the pinpoints 1x2, 3x3, 2x3, 3x2 and
5x1 as columns by rows. `large` takes 3x2, neither the first nor the
largest; `strip` takes the last; `square` (60x60) fits whole in 2x3 and in
3x2, a tie, and takes 2x3; `small` is not cut. The seed and the prompts
were searched for, so that no decode step's top two logits are within 0.06
in libmtmd's answer.

Goldens: four embeddings (`tests/common/mmproj_llava16_goldens.rs`) and
three decodes, `llava16_large`, `llava16_two_b5` (a tiled image and a
whole one, `n_batch` 5) and `llava16_square`.

### Proof

- `tests/mmproj_llava16_graphs.rs`: all four embeddings bit for bit
  against libmtmd built on the same Mac, within 2.2e-3 of CI's x86
  goldens;
  the pad colour, a stretched refined image, a letterboxed overview and
  the overview in front each shown to miss; and every refusal above.
- `tests/mtmd_decode_graphs/tiled.rs`: the three decodes on the host
  CPU, all 32 greedy tokens equal, logits within 1.4e-4.
- On Metal (Apple GPU, `--ignored`): the tower within 2.5e-2 of libmtmd
  (mean at most 3.1e-3); the decodes within 4.2e-4 with the host encoder
  and 7.8e-3 with the Metal encoder, every token equal.
- `frink-cli`'s `llava16_through_the_cli` (two of the decode goldens) and
  `frink-server`'s
  `llava16_tiles_reach_libmtmds_tokens_through_every_chat_route`, each
  also on Metal.

## Step 7 as landed: MiniCPM-V

`resampler` (`PROJECTOR_TYPE_MINICPMV`; `models/minicpmv.cpp`, here
`mmproj::minicpmv`) is served on the CPU and on Metal, for every
`clip.minicpmv_version` the pin takes:

| `clip.minicpmv_version` | Model | Text model | Queries when the file does not say | Markers |
|---|---|---|---|---|
| 2, 0 or absent | MiniCPM-Llama3-V 2.5 | `llama` | 96 | 2.5's |
| 3 | MiniCPM-V 2.6 | `qwen2` | 64 | 2.6's |
| 4 | MiniCPM-o 2.6 (images only) | `qwen2` | 64 | 2.6's |
| 5 | MiniCPM-V 4.0 | `llama` | 64 | 2.6's |
| 6 | MiniCPM-o 4.0 as the converter numbers it, MiniCPM-V 4.5 as the loader's comments do | `qwen3` for V 4.5 | 64 | 2.6's |
| 100045 | MiniCPM-o 4.5 (images only) | `qwen3` | 64 | 2.6's |

The version decides those two columns and nothing else: the graph and the
preprocessor are one. The text models are what the published files' own
metadata says, but **MiniCPM-o 4.0's published text model was not
checked** (its repository was not readable). The text model's own
architecture check decides whether any of them loads.

Two levels of evidence:

- **Held to libmtmd on synthetic fixtures**: all six versions. The
  goldens are of version 3 (with a stated query count), version 2 and
  version 5 (each with none). 4, 6 and 100045 are held by a test to be
  version 3's tower row for row, with its markers and version 5's count,
  as upstream's switch has them.
- **Run on a real file**: version 5 only.

**MiniCPM-V 4.0 has been run**: `openbmb/MiniCPM-V-4-gguf` at revision
60090eec, the `Q4_K_M` text and F16 mmproj, 48 greedy tokens, on an M5 Max.
Its mmproj says version 5 and states neither a query count nor
`max_slice_nums`, so both defaults are exercised. The images are LLaVA 1.6's
(above): 640x488 and 488x640 (two slices and the overview), 400x305 (the
overview alone) and 900x250 (three), and the first scaled to 1280x976
(six). Both engines run f16 KV and flash attention. The prompt is the
file's own chat turn around `<__media__>\nWhat is in this picture?`.

The references are libmtmd at the pin built NATIVE (`GGML_NATIVE=ON`), as
a K-quant text model needs (ADR 0009, "Known deviations"). Text only, frink
on the CPU is at KL 0 from it over three prompts of 6, 12 and 98 tokens.

**On the CPU frink is native libmtmd on one thread**, on all five images:
every text chunk and `n_past` equal, the encoder's rows (2,949,120 values)
bit for bit, KL 0 at each of the 48 steps. libmtmd at four threads is up to
KL 1.8e-2 from itself at one (split-KV, ADR 0009), and so is frink from it:
its tokens part at 13 on 1280x976 and at 39 on 900x250, and nowhere on the
other three. This run needs `FRINK_CPU_INT_DOT=1` in a test binary, which
the CLI and the server set themselves: without it frink takes the float
product and is up to KL 0.96 away.

`llama-mtmd-cli`, native, gives the dumper's text on 640x488 and 400x305 at
one and at four threads, and frink's CLI on the CPU gives it on 400x305.

On Metal the text parts from the CPU reference early, and llama.cpp's own
Metal build (`llama-mtmd-cli -ngl 99`) parts with it. Metal multiplies a
K-quant by the float activations, where the CPU first rounds them to Q8_K;
with that rounding off, frink's CPU parts at the same tokens on the first
four rows below. A cell names the first generated token that differs,
counted from 0, and how far apart the reference's top two are there:

| Image | frink Metal, against 1 thread | against 4 threads | against llama.cpp Metal |
|---|---|---|---|
| 640x488 | 1 (0.290) | 1 (0.290) | same |
| 488x640 | 2 (0.018) | 2 (0.018) | same |
| 400x305 | 1 (0.218) | 1 (0.218) | same |
| 1280x976 | 27 (0.0001) | 13 (0.140) | same as with its encoder on the CPU |
| 900x250 | 43 (0.087) | 39 (0.170) | 43, with its encoder on the CPU |

llama.cpp's Metal build gives two different texts on each of the last two
images, one for each place its encoder runs. On 1280x976 frink has one of
them. On 900x250 frink has neither: the build with its encoder on the CPU
gives the one-thread reference's text, and frink leaves it at token 43.
frink's own encoder was run on the CPU and the GPU for 640x488 and 400x305,
with the same text from both.
### The preprocessor, as upstream builds it

`mtmd_image_preprocessor_llava_uhd` without pinpoints
(`mtmd-image.cpp:585-900`; `TileRule::Uhd`), the class LLaVA 1.6's grids
take too, with `clip.vision.image_size` as the slice size `s`:

- An image with no side over `s` is its overview alone, stretched to
  `s` by `s`.
- Any other is an overview and a grid. `n` is the image's area over
  `s * s`, rounded up, at most `clip.vision.max_slice_nums` (9 when
  absent or 0). Of every way to split `n - 1`, `n` and `n + 1` slices into
  columns and rows, the grid whose log aspect is nearest the image's wins,
  the first of two that tie: a square image of up to two slices' area is
  cut 1 across and 2 down. One slice is never a candidate, so 50x40 with
  slices of 48 is cut in two.
- A slice keeps its cell's aspect at about `s * s` pixels, and the
  overview the image's, each side snapped to a whole patch. A thin one has
  its long edge cut to a pixel cap. So slices are not square, and the
  overview has a size of its own.
- The overview is stretched; the refined image is letterboxed on black
  and cut row by row.

### The encoder, as upstream builds it

SigLIP's tower (`mmproj::siglip`, with the old converters' swapped FFN
names) on the slice's own `nx` by `ny` patches. Its position table is 70 by
70 whatever the image size, and patch `(y, x)` takes row
`floor(70 y / ny) * 70 + floor(70 x / nx)` (`Positions::Buckets`).

Then one cross-attention. The queries (`resampler.query`) are normed; the
patches go through `kv` and a norm; a 2D sin-cos position (the column's
half, then the row's) is added **to the keys only**; heads are 128 wide
whatever the width; and the output is normed and multiplied by `proj`. The
positions are computed, in f32 on the host for both backends.
`resampler.pos_embed_k`, the converter's table of them, must be in the file
and is not read.

The attention takes a query count and a key count of its own
(`bidirectional_attention`, `VisionOps::attention`, `VisionSession`'s):
ggml picks the CPU kernel by the number of queries, so a file of 64 takes
the tiled one.

### The decode

Causal, at text positions, the overview first. An image that is its
overview alone has the overview's markers too.

- 2.6's: `<image>` overview `</image>`, then each slice in `<slice>` and
  `</slice>`, a newline between rows and not after the last.
- 2.5's: each slice in `<image>` and `</image>` as the overview is, and
  one `<slice>` and `</slice>` around the whole grid.

They are looked up in the vocabulary as tokens; a text model without one is
refused by the marker's name.

### What is refused

Version 1 (MiniCPM-V 2) and any the pin does not know, as upstream throws;
pinpoints; an `image_size` that is not whole patches; a width that is not
whole heads of 128; `max_slice_nums` past an int32; and any tensor the
graph does not read, by name. Invalid: a query tensor that does not hold
the count the file's keys give.

### Fixtures and the oracle

`scripts/make_minicpmv_mmproj_fixture.py`: slices of about 48x48 in
patches of 6, and a resampler of two heads. `grid` (165x143) is cut 3
across and 2 down of at most six, in slices of 7 by 9 patches with an
overview of 8 by 7, so the floor upstream takes, the nearest row and the
patch's own index are three different rows of the table. `square` is the
tie; `thread` (800x1) meets the pixel cap in its slices and its overview,
whose 86 patches across are more than the table's 70; `small` is not cut. The version
3 file states six queries, which is ggml's one-chunk kernel; 96 and 64 are
the tiled one.

Goldens: four embeddings, all of version 3
(`tests/common/mmproj_minicpmv_goldens.rs`), and six decodes:
`minicpmv26_grid` and `minicpmv26_two_b5` (version 3: six slices; a sliced
image and a whole one, `n_batch` 5), `minicpmv25_tall` (version 2: its
markers and 96 queries) and `minicpmv40_two` (version 5: 64 queries), all
through a `llama` text model. `minicpmv26_qwen2_grid` and
`minicpmv26_qwen3_grid` take the first through the text models of
MiniCPM-V 2.6 and o 2.6 (`qwen2`) and of MiniCPM-V 4.5 and o 4.5 (`qwen3`,
which decodes image rows since this step).

### Proof

On an M5 Max (2026-12-19). The goldens are CI's x86 oracle's answer (ADR
0011), which moved this Mac's by up to 2.9e-4 in the embeddings it was
compared on and 1.2e-4 in the decode logits, no token or chunk line among
them.

- `tests/mmproj_minicpmv_graphs.rs`: all four embeddings bit for bit
  against libmtmd built on this Mac, and within 5e-3 of CI's. The nearest
  row of the position table instead of the floor, the patch's own index,
  one query for all and a wrong norm each miss by 2.8 or more. Adding the
  positions to the values as well as the keys turns the embeddings and the
  decodes red.
- `tests/mtmd_decode_graphs/tiled.rs`: the six decodes on the host CPU,
  every chunk line, `n_past` and all 32 greedy tokens equal, the logits
  within 1.2e-4.
- On Metal (`--ignored`), with the tensor API's kernels and with
  `FRINK_METAL_TENSOR=0`: the tower within 4.2e-3 of libmtmd (mean at most
  5.8e-4); the decodes within 1.5e-3 with the host encoder and 2.3e-3 with
  the Metal encoder, every token equal.
- `frink-cli`'s `minicpmv_through_the_cli` (the six decode goldens) and
  `frink-server`'s MiniCPM-V case through every chat route, each also on
  Metal.

## Step 7 as landed: Muse Glimmer

`muse-glimmer` (1.0) and `muse-glimmer-1.5` are one graph upstream
(`tools/mtmd/models/muse-glimmer.cpp`) and one file here
(`crates/frink-models/src/mmproj/muse_glimmer.rs`). The text model is
`muse-glimmer`, unchanged between the two versions.

| libmtmd | frink |
|---|---|
| sizing: the aspect kept, each side a whole number of `patch_size * n_merge` cells, at most 1024 cells | `Resize::Cells` (`mmproj/preprocess.rs`) |
| `v.patch_embd.weight` and `.weight.1` summed (a still image is two equal frames); a file with one kernel holds their sum | `conv_patches` over one or two kernels |
| the learned position table resized bilinearly at pixel centres; 1.0 exchanges the grid's width and height first (`swap_pos_wh`) | `interpolate_bilinear(.., GridAlign::PixelCentres)`, `position_rows` |
| patches in window order, windows as wide as the position table's side; every fourth block and the last see the whole image | `windows`, `BlockInputs::window_ends` |
| `build_rope_2d` without interleaving: column on the first half of a head, row on the second, both from 1 and at the same frequencies | `VisionRope::two_d_same_frequencies` |
| `ggml_gelu_erf` in the blocks and between `mm.0`, `mm.1` and `mm.2` | `VisionOps::gelu_erf` (`vision_gelu_erf_f32` on Metal) |
| the released 1.5 file: Q4_1 and Q8_0 blocks, a BF16 projector | `Matrix::Q4_1` (`mul_mat_col` on the CPU, `q4_1_mul_mm_sg` on Metal) |
| `<\|image_start\|>`, the rows, `<\|image_end\|>`; causal, one text position a row | `mmproj/markers.rs` |
| `muse-glimmer.cpp:69`: the weightless RMS norm runs on an image's rows as on tokens | `Decoder::normed_rows` |

**Evidence.** `tests/mmproj_muse_glimmer_graphs.rs` holds six encoder
goldens: the F32 towers of both versions are within 6e-4 of libmtmd. The
file in the released types is equal on every value to a libmtmd built for
the same host (Apple M5 Max), and 3.5e-2 from CI's baseline x86 build, as
that libmtmd is: Q8 activations turn a last bit into a step, and each
instruction set rounds its own way. `tests/mtmd_decode_graphs.rs` decodes 32 tokens through one
image, two images and batches of five, with every token libmtmd's.

**On Metal** the encoder runs on the device (worst 6.5e-3 in F32, 8.4e-2
in the released types). The text model's attention does not: its output
gate and its post-norm epsilon have no kernel yet, so it decodes on the
CPU, and the load says so.

**Refused:** video (upstream pools two frames' patches 2 by 2; no front
end here takes a video), two patch kernels with an odd merge, a position
table that is not square, and any tensor the tower does not read.

No released file has been run: the evidence is synthetic files.

## Images on the batch scheduler as landed

`--mmproj` beside `--parallel` / `-cb`, over contiguous KV. llama-server
does the same by default: every slot takes images, and an image is
decoded in batches of its own (`process_mtmd_chunk`,
`server-context.cpp:983`).

- **One cursor.** `mmproj/cursor.rs` holds where a prompt of chunks has
  got to, as two types: `CacheRows` (what the KV holds, a reservation
  covers and a truncation cuts to) and `RopePos` (where the next token is
  rotated). They part at an M-RoPE image. `ChunkRun` cuts the prompt and
  holds the one image step, which `eval_chunks` (the CLI and the private
  loop) and the scheduler's `PrefillState` both run.
- **Budget.** Text and a causal image keep to the tick's budget. A
  non-causal image is cut at `n_batch` only, as upstream cuts it, so it
  may run past the budget. Cutting it there would hide its later rows
  from its earlier ones.
- **Encoding** runs on the request's own thread, after the request has
  taken its queue slot and before its job is sent. The prompt's rows are
  known from the plan, so a full queue, the context ceiling and the whole
  KV budget refuse it with no image encoded
  (`ContinuousBatcher::reserve`). The slot is a guard: a cancel, an
  encoder error or a panic gives it back, and the send makes it the
  job's. One prompt encodes at a time, in order of arrival
  (`media/encode.rs`), on the private loop too; the wait ends when the
  client leaves. Nothing else bounded it: encoders would share the CPU's
  threads, or one Metal queue. llama-server also encodes one at a time,
  on the slot loop, where every slot waits for it; here the batch runs
  on. A waiting request still holds its decoded pixels, from the parse of
  its body.
- **KV.** Admission counts rows. A preempted row is computed again from
  its tokens, which do not hold the image, so an image row is never
  evicted. Nothing could then relieve a block fault of its own, so it
  reserves its whole answer when it is admitted. A row that is short all
  the same ends with the KV pool's refusal, not a panic.
- **Clients that leave.** The reader of a stream is watched, not only
  written to, and a buffered request's handler cancels when it is
  dropped. So a request whose client left during the encode stops at the
  next tile, and is not queued unless the encode was already on its last.
- **Not drafted**, as on the private loop.

Proof: every server golden of libmtmd + libllama through every route, at
prefill budgets of 3, 7 and 512 rows, on the host and on Metal
(`media/tests/served/batched.rs`); and made-up image rows held to the
private loop, alone, beside a text row and beside the same text with
another image (`serving/batch/tests/images.rs`).

### Images in the prefix cache

With `FRINK_PREFIX_CACHE_ENTRIES` set, a follow-up turn on the private
loop neither encodes nor prefills the images an entry already holds.
**Without it an image chat encodes every image again each turn**: the
cache is off by default, where llama-server reuses a slot's last prompt
by default (#940).

- **The key.** An entry is found by its tokens and its image parts
  (`prefix_cache/key.rs`). A part is the SHA-256 of the image file's
  bytes, which is what llama-server hashes, with the part's index and its
  grid. A part is shared whole or not at all. The same picture saved as
  another file is another image.
- **What else would change the rows** is in the entry's `Scope`: the
  loaded model, whose projector and resize limits are fixed while it is
  loaded, and the LoRA scales, which upstream compares too
  (`are_lora_equal`). The scope holds for text entries as well: before,
  an entry outlived a model swap and ignored a request's `lora`, and could
  answer from another model's KV. A swap now also empties the cache.
- **The position.** It is worked out from the key (`cursor_at`): under
  M-RoPE an image's rows outnumber its positions, so the row count is not
  where the next token goes. `KvCache` keeps the lag of each image, and
  `truncate` undoes the lag of every image it cuts off; before, a cache
  cut back to before an image kept it, and a Metal mirror, which compares
  its rows with that position, read the wrong one.
- **The lookup** comes before the encoder. It takes a reference to the
  entry and lets the lock go, so others use the cache while the request
  waits its turn and encodes; the KV is copied only when the decode
  starts. A prompt with no image left to encode does not wait for a turn.
- **Refused as for text**: a sliding window that has moved past the match
  (Gemma 3 on the host store; counted as `refused_windowed`), and a
  recurrent state.
- **Slot files** hold text tokens only, so `/slots` refuses a prompt with
  `multimodal_data` by name. Upstream writes its media chunks to the file
  (`server_tokens::serialize`).

Proof (`media/tests/served/prefix.rs`, on the host and on Metal): every
server golden, then a follow-up turn and the same prompt again, held to
the tokens of a server with nothing stored and run while another holder
has the encoder; a prompt cut back to before its second image under
M-RoPE; another image of the same size, alone and as the second image.

### Images on the KV pool

With `FRINK_KV_POOL_BLOCKS` or `FRINK_KV_BYTE_BUDGET`, an image prompt
reserves blocks for every row it may hold, its images' rows included, as
a text prompt does for its tokens (`generate/kv_pool.rs`).

- **Never fits**: refused by arithmetic before an image is encoded. The
  context ceiling and this are one function (`fitted_max_tokens`), asked
  before the encode and again by `generate`.
- **Blocks held by others**: they are taken after the encode, where a
  text prompt takes its own, so a request that waits out
  `FRINK_KV_POOL_QUEUE_TIMEOUT_MS` gets its 503 with its images already
  encoded. Taken before, they would be held idle through the wait for the
  encoder and for the LoRA lease, which another request may hold while it
  waits for those blocks.
- The prefix cache is not read under a pool, as for text.

Proof (`media/tests/served/pooled.rs`, on the host and on Metal): every
server golden through every route, on a pool of exactly the blocks it
needs, all of them given back. On the host: the refusal one block short
while another holds the encoder, and the 503 and its retry.

### Images on the paged store

With `FRINK_PAGED_KV_BLOCKS`, on the private loop and the batch
scheduler, an image's rows are pages like any other.

- **The tree** (`policy/radix/rows.rs`) spells rows. An image's row is
  its image (file, part, grid) and its place in it, kept beside the token
  ids and never made into one. A text sequence has no such list: it is
  compared as plain ids, after one check that both lists are empty, and
  costs 24 bytes more per node and per page key (an empty `Vec`).
- **A match ends at a whole page that cuts no image**
  (`Rows::whole_pages`): an image is encoded whole, and one whose rows
  attend to each other must be decoded whole.
- **The forward** runs on a contiguous copy of the pages, as a text
  prefill does, through one function (`Decoder::on_contiguous_copy`). The
  position lag an image leaves travels with the copy and back.
- **Looked up before the encode, matched at admission.** A request that
  waits for the encoder pins no page: pinned, they could not be evicted
  for the requests ahead of it. So the pages may be gone when it is
  admitted. Then nothing has been sent, the images it had skipped are
  encoded as well, those already encoded are kept, and it is admitted
  again (`DecodeError::PrefixEvicted`, caught in `run_generation_emit`).
  It then holds every row itself, so this happens once at most.
- **Never fits**: a 400 before the encode (`PagedRoom`), for text too. A
  batched text row that takes its pages as it decodes
  (`FRINK_CB_PREEMPT_AFTER_TICKS`) is refused only when its prompt alone
  could not fit.

Proof: every decode golden on pages of five rows
(`mtmd_decode_graphs/paged.rs`), and on the host
(`media/tests/served/paged.rs`), on both loops, every server golden
through every route, a later turn, another image of the same size, an
eviction between the lookup and the admission, and the 400.

## What remains

- **The rest of the server's media surface**: images in a
  list of `/completion` prompts (a list is refused whatever it holds).
  A remote fetch is not planned (step 5b says why).
- **The rest of step 6.** CUDA, ROCm and Vulkan: their bodies rotate
  row `b` at `start_pos + b` and take the KV row from the position, so
  those builds refuse to decode an image. Each needs step 6a's
  positions and rows and a run on its hardware, and a CUDA encoder
  (`VisionOps` over its kernels) held to the CPU encoder as 6b holds
  Metal's.
- **The Metal encoder's leftovers.** The Q8_0 tower on Metal is held
  to the CPU encoder over its dequantized weights, not to an oracle
  answer: the oracle runs libmtmd on the CPU, whose Q8_0 activation
  quantization ggml-metal does not do. A golden for an F32 file holding
  the dequantized weights would close that. Attention runs the scalar `gqa_prefill` kernel, since no simdgroup
  attention kernel takes head widths of 80 or 72 or a per-query key
  range. The four new kernels are untuned, and nothing here was
  measured for speed (ADR 0006).
- **Step 7**, the other projectors, in the order "After Qwen" ranks
  them. An image may now be several chunks ("Step 7 as landed: tiled
  images"). What the next ones still need, read at the pin:
  - MiniCPM-V 4.6 and 4.7 and MiniCPM-OCR (`minicpmv4_6`, `minicpmv4_7`,
    `minicpm_ocr_1_0`) are other graphs than `resampler`'s.
  - `lightonocr` builds Pixtral's graph (`mtmd-graph.cpp:778`) with the
    longest-edge preprocessor and its own markers, both refused today.

  Gemma 3's image batches take the per-layer arm on Metal (the fused
  arms are causal) and the per-query host attention. Nothing here was
  run on a real Gemma 3, Mistral Small, Pixtral 12B or LLaVA 1.5 file: a
  run of each with its mmproj against libmtmd at the pin is still to do.
  SmolVLM's, InternVL3's, LLaVA 1.6's and MiniCPM-V 4.0's are recorded
  under their "as landed".
- **Pixtral's leftovers.** Ministral 3 (`mistral3` with
  `attention.temperature_scale`) refuses an image: the per-position
  temperature on the image rows' queries needs a golden of its own.
  The longest-edge preprocessor (`clip.vision.preproc_image_size`) is
  refused. On Metal the merger's unfold and the `[IMG_BREAK]` rows run
  on the host between device runs.
