# Multimodal: image input through an mmproj

North-star item 10, issue #407. Read from llama.cpp at the pin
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
   103 projector types (`PROJECTOR_TYPE_NAMES` in `mtmd-impl.h`);
   `clip.vision.*` holds the tower's shape, `v.*` its tensors and
   `mm.*` the projector into the text model's width. The text model
   is a normal GGUF; the mmproj's `clip.vision.projection_dim` must be
   its `n_embd`.
2. **Decode and preprocess.** The server turns an `image_url` into
   bytes (`handle_media`: a `data:image/...;base64,` URI, raw base64,
   `http(s)://` fetched with a 10 MB and 10 s limit to public
   addresses unless `--media-allow-private-urls`, or `file://` only
   under `--media-path`). `mtmd_helper_bitmap_init_from_buf` decodes
   them with wuffs (`wuffs_image_load_rgb_from_memory`) to 8-bit RGB.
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
4. **Decode with an image**: M-RoPE positions for embedding rows, the
   marker tokens, batching, the `qwen2vl` / `qwen25vl` / `qwen3vl`
   text architectures served with `frink parity` evidence through an
   image (the oracle feeds the same image through `mtmd_helper_eval_chunks`).
5. **Image decoding and the front ends**: a PNG and JPEG decoder (a
   pure-Rust crate, `png` plus `zune-jpeg` or `image` with only those
   features, chosen then and checked against wuffs's RGB on the same
   files), `--mmproj` and `--image` on the CLI, `image_url` on chat
   completions, Responses and Messages with upstream's URL rules. Only
   here do the flags start to parse (ADR 0005).
6. **GPU encoders** (Metal, CUDA), each against the CPU encoder.
7. **The other projectors**, ranked by the models that use them.

## What is refused

Every projector string the pin names, other than `qwen2vl_merger`,
`qwen2.5vl_merger` and `qwen3vl_merger`, is refused with that string and this file named
(`frink_models::mmproj::projector`, held to upstream's table by its
tests). `qwen2.5o` (Qwen2.5-Omni) is listed as upstream writes it;
upstream renames it to `qwen2.5vl_merger` for the vision tower, but an
Omni file also carries the audio tower, and it stays refused by its own
string. A string the pin does not name is refused as unknown.

`mlp`, `ldp`, `ldpv2`, `resampler`, `adapter`, `ling3vl`, `step3vl`, `gemma3`, `gemma3nv`,
`gemma3na`, `gemma4v`, `gemma4a`, `gemma4uv`, `gemma4ua`, `phi4`,
`idefics3`, `pixtral`, `ultravox`, `internvl`, `llama4`, `qwen2a`,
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
`fish_s2_spkenc`, `muse-glimmer`, `sensenova_u1`, `cohere2v`,
`muse-spark-audio`, `chatterbox`, `chatterbox_spkenc`, `inkling2v`.

Within a `qwen2vl_merger` file, what upstream's Qwen2-VL graph never
reads, or reads for a variant not built, is refused by name rather
than ignored: `clip.vision.n_wa_pattern` above 0 (upstream's input
setter writes no window index for Qwen2-VL), `use_gelu` or `use_silu`
(the MLP is quick-GELU), grouped K/V heads, a head width not divisible
by 4, a patch bias, a class embedding, a fused QKV, a gated MLP, a
weight type other than F32 or F16, and any tensor the tower does not
consume. Within a `qwen2.5vl_merger` file the same, except that the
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

## Step 1 as landed

- `crates/frink-models/src/mmproj/`: `projector.rs` (the 103 names),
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
- `--image`, `--mmproj` and the rest of llama.cpp's media flags do not
  parse; the error names this file. An `image_url` part is a 501 that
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
`tools/oracle/fixtures.tsv` as `refused` (frink defers `qwen2vl` until
step 4); the mmproj files as `both-fail`, since libllama does not load
a `clip` file.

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
| the vision M-RoPE still applied (`ggml_rope_multi`, `GGML_ROPE_TYPE_VISION`, sections of `d_head / 4`), positions written by the same input setter case as Qwen2-VL | the same `VisionRope` and `rope_caches`: the learned table is added once at the input, the rotation runs in every block |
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
so a feature taken one block off is seen), a 10x10 position table and
a patch bias as wide as the weights. Its text model (`--text-qwen3vl`)
is a `qwen3vl` with `n_deepstack_layers = 2`, so libmtmd accepts rows of
72. The images are step 1's: `small.ppm` goes to 8x6 patches (the table
shrunk on both axes, by different factors) and `large.ppm` to 14x10
(stretched across, resized down to its own height: the resize runs
unless both sides match).

### Golden match

On the M5 Max, against libmtmd built there at the pin, both goldens
match bit for bit (max |delta| 0 over values up to about 30). The
committed goldens are that arm64 build's; CI's oracle (x86-64 AVX2
Linux, gcc) will rewrite them, and the rewritten values are the ones to
keep (ADR 0011). Steps 1 and 2's goldens come back from this arm64
build 1.1e-3 to 2.8e-3 from their committed x86 values, inside the
tolerance, and are unchanged. Two sources of x86 spread were measured
here by running frink with the x86 form on the M5 Max:

| x86 form | small | large |
|---|---|---|
| LayerNorm with the portable variance order (no Accelerate) | 4.9e-4 | 3.8e-3 |
| the bilinear taps summed with no fused multiply-add | 1.9e-3 | 0 |
| both | 1.9e-3 | 3.8e-3 |

frink follows the first per ISA; the second it does not know (gcc may
contract the expression otherwise, ADR 0009). The deepstack norms over
`4 * n_embd` and a third block make this fixture more sensitive to the
variance order than step 1's (3.8e-3 against 2.2e-3). The test
tolerance stays 5e-3, the existing one, with the worst measured spread
under it; if CI's rewrite moves a macOS run past it, that is this
section's number to revisit, not the tolerance to loosen silently. Each
sabotage moves the answer by 5.3 or more:

| sabotage | small | large |
|---|---|---|
| the table not resized (rows clamped to the grid) | 11.3 | 15.0 |
| half-pixel centres (aligned corners off) | 5.4 | 7.4 |
| deepstack rows left zero | 23.8 | 29.4 |
| deepstack from the block's input (one block early) | 13.4 | 13.7 |
| deepstack from the next block's output (one block late) | 11.0 | 10.4 |
| deepstack norm over `n_embd` rows instead of merged rows | 12.8 | 13.9 |
| the patch bias dropped | 10.1 | 18.1 |
| a gated FFN (`gelu(up) * up`) | 16.9 | 14.9 |

`interpolate_bilinear_align_corners`'s unit test fails with half-pixel
centres, and the variant test with the Qwen3-VL window refusal or the
deepstack completeness check removed.

## What remains

Steps 4 to 7. Step 4 (decoding with an image) needs:

- **An oracle.** A second dumper that runs `mtmd_tokenize` and
  `mtmd_helper_eval_chunks` on a prompt holding the media marker, then
  prints the next-token logits and a greedy decode, so `frink parity`
  holds an image prompt the way it holds text; goldens of a new kind
  from it, over the fixtures here and their text models
  (`qwen2vl_text_tiny`, `qwen3vl_text_tiny`, a `qwen25vl` one).
- **The text architectures.** `qwen2vl`, `qwen25vl` and `qwen3vl` are
  deferred (`DeferredMultimodal`): each served as a text model first,
  with its M-RoPE (`rope.dimension_sections`; Qwen3-VL's is the
  interleaved `LLAMA_ROPE_TYPE_IMROPE`, and its attention has Q and K
  norms).
- **Embedding rows as input.** `llama_decode` with `batch.embd` in
  place of token ids, in batches of `n_batch`, between the marker
  tokens (`<|vision_start|>`, `<|vision_end|>`).
- **M-RoPE positions for image rows.** Token `i` of an `nx` by `ny`
  grid at `p0` sits at `t = p0`, `x = p0 + i % nx`, `y = p0 + i / nx`,
  and the image advances the text position by `max(nx, ny)`
  (`MTMD_POS_TYPE_MROPE`).
- **Deepstack (Qwen3-VL).** The input rows are `n_embd * (1 +
  n_deepstack_layers)` wide (`n_embd_inp`): the first `n_embd` is the
  token's embedding, and slice `j + 1` is added to the hidden state
  after text layer `j` for `j < n_deepstack_layers`
  (`src/models/qwen3vl.cpp`, `deepstack_out`). A text token's row is
  zero past its embedding (`ggml_pad`), so its deepstack add is zero.

The CLI and server keep refusing images until step 5.

