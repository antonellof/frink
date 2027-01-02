# 0009. Numerics follow ggml unless a deviation is written down

Status: Accepted
Date: 2026-10-28

## Context

"Same tokens" depends on more than the graph. Frink has diverged from
llama.cpp through choices that each looked harmless: an f32 host KV
cache where llama.cpp keeps f16, a repetition penalty applied per
occurrence instead of once per candidate, temperature applied before
the truncation filters, and penalties that did not see the prompt over
HTTP. Each produced different tokens from the same file and seed.

An activation quantizer is a staircase, so "within an ulp" does not
carry through it: an input one ulp from a rounding boundary moves a
whole quant step. #476 found frink's `Q8_K` and `Q8_0` quantizers an
ulp (and, for `Q8_0`'s f16 scale, more) away from ggml's, and the RMS
norm in front of them summing in f32 where ggml sums in f64. Fed
llama.cpp's own dumped inputs, frink's Q8_0 matmuls then differed from
libllama's by up to 2e-3 per op; with all three matched they are
bit-identical, and layer 0 up to the attention is bit-identical on
Llama-3.2-1B Q8_0 and gpt-oss-20b. First-token KL could not show
this: past the first quant that flips, the per-layer distance grows to
what two llama.cpp builds measure against each other, whichever form
frink uses.

## Decision

- Quant block layouts, dequantisation and the activation quantisation
  used by integer dots match ggml bit for bit, per ISA where ggml's is
  (`quantize_row_q8_0` has a NEON, an AVX and a scalar body).
- Those activations are quantized for a batch of one exactly as for a
  batch of many, on every host. A kernel's speed picks which kernel
  runs, never whether the activations are quantized: x86_64 decode ran
  f32 activations against quantized rows until #721 because its integer
  GEMV measured slower. Where ggml's GEMV and GEMM share one per-block
  arithmetic (on x86 every kind but a repacked Q4_K weight; on ARM every
  kind but Q4_K, Q5_K and Q6_K with i8mm, and Q4_1 on an even batch with
  i8mm), a decode token's projection has the bits of its row in a
  prefill batch. Where they do not, frink runs each form where ggml
  does: a token in a full quad of activations takes the GEMM, the tokens
  past it the GEMV, as `forward_mul_mat_one_chunk` splits them (#838).
- A caller that wants only the last row's logits runs the last
  layer's FFN on that row alone, as llama.cpp's graphs gather
  `inp_out_ids` after the last layer's attention, so that FFN takes
  the one-row kernels (#838; on Metal since #1260). `cogvlm.cpp`
  gathers nothing, so its last FFN and its head run on every row here
  too (`TopologyFacts::keeps_every_row`). Not under a tensor dump, a tap after the
  stack, or per-row side state (adapter slots, skip stream, HRM
  streams, a router or FFN operand taken before attention).
- The RMS norm, the input of every layer's first quantizer, follows
  `ggml_compute_forward_rms_norm_f32`'s arithmetic: squares summed in
  order in f64.
- KV cache precision defaults to llama.cpp's (f16), and the sampler
  chain runs in llama.cpp's order with its semantics. A grammar comes
  after the draw, as in `common_sampler_sample`: the one token is
  checked, and only a refusal masks the vocabulary and runs the chain
  again (`frink_models::sampling::constrained`, #913).
- At temperature 0 the first of equal maxima wins, on the CPU and in the
  Metal fold, as in `llama_sampler_greedy_apply`
  (`frink_models::sampling::argmax`, #914). With a top-k below the
  vocabulary size, llama.cpp leaves the order of a tie to
  `std::partial_sort`, which does not define it; frink still takes the
  first.
- A Qwen3-Coder argument ends where llama.cpp's parser ends it, at a
  newline, `</parameter>` and a newline (#898). Two deviations, for calls
  sampled without the grammar. When the reply finishes without that
  ending, the value ends at its first `</parameter>`, where llama.cpp
  takes the rest of the reply into the value or drops the call. And a
  call is kept where llama.cpp drops all of it for one argument: one the
  tool does not declare, text that is not of the declared type, or
  whitespace around a value that cannot be a string. Nothing of a value
  is streamed before its end is certain.
- A reply cut off inside a tool call reads as in llama.cpp at every
  character (#924), but for four cuts: where llama.cpp's tag ends with
  the newline after it, frink's has ended without it; a MiniMax-M2 key is
  sent once its tag is whole, not once its name is; a muse-glimmer call is
  whole at `</atem:invoke>`, not at the tag around it; and a first
  `<|channel|>` of gpt-oss that is cut in two, which is one token, stays
  text.
- gpt-oss's tool calls run under llama.cpp's grammar and are read as its
  parser reads them (#898), with two deviations. A named `tool_choice`
  allows only that tool, where llama.cpp's rule takes any offered one.
  And a reply its parser fails comes back without a call: one to a tool
  that was not offered is dropped, a message to another recipient or one
  with no channel is text.
- Gemma 4's tool calls run under llama.cpp's grammar, which does not hold
  a scalar to its type, and are read as its parser reads them (#898), with
  three deviations. A named `tool_choice` allows only that tool. A call
  sampled without the grammar is kept where llama.cpp drops it for its
  arguments (out of order, missing, undeclared, a string without quotes)
  or for what stands between it and the call before. And text from a
  channel other than `thought`, or from a stray `<channel|>`, on is kept.
- A grammar that llama.cpp would expand without end, or with ever more
  work, is refused or ends its reply with an error. `docs/API.md` lists the
  limits. Below them a grammar takes the same text as there.
- CPU attention is ggml's flash attention for the shape llama.cpp picks,
  over an f16 cache and over an f32 one, whose K and V it casts to f16
  first (#908): under 64 query rows (every decode step) the
  one-chunk kernel, the K·Q dot in the host ggml's
  `ggml_vec_dot_f16_f32` form and the V accumulator in f32
  (`frink_core::attention::ggml_fa`); from
  64 rows the tiled f32 kernel (`ggml_fa::tiled`). RoPE's angles are
  `ggml_rope_cache_init`'s, rotated with clang's fused multiply-adds.
- Small F32 products, softmaxes and sums a graph computes outside the
  matmul kernels follow `frink_core::ggml_f32`: each `ggml_mul_mat` of
  two F32 tensors takes the kernel ggml picks for its shape (`tinyBLAS`
  when `llamafile_sgemm` accepts it, else `ggml_vec_dot_f32`), so a
  router's kernel differs between a prompt ubatch and a decode token;
  `ggml_soft_max` runs whole groups of four (eight on x86 AVX2) through
  `ggml_v_expf`, its scaled path included, so a masked cell's `-inf`
  weighs exactly 0;
  `ggml_sum_rows` is `vDSP_sve` on macOS (lane `i % 4`, then
  `vaddvq_f32`) and an f64 loop on Linux, per `target_os`. Plain C
  loops in ggml's CPU code (`ggml_vec_dot_f32`'s leftovers, the
  `ggml_ssm_conv` window) are rounded as the reference's compiler
  builds them: whole groups of four vectorized with the products
  rounded and added in order, the last `n % 4` fused. That is Apple
  clang on arm64 and GCC on CI's x86 oracle (eight lanes, then one
  epilogue of four, then scalar); clang's x86 width of eight is not
  what the oracle runs (#759). Measured against libllama
  at the pin on Apple silicon: Inkling-2-Mini Q8_0 is bit for bit on the
  first token and a 16-step decode (#693).
- CPU attention with `-fa off`, over an f32 cache, is llama.cpp's graph
  without flash attention (`frink_core::attention::ggml_kq`):
  `ggml_vec_dot_f32` over every cell of the cache's `n_kv`, which `get_n_kv` pads to a multiple of
  256 (the empty cells zero and masked), `soft_max_ext` with the bias
  as the mask and the zero sink in its max, then `v^T` times the
  weights by the kernel the ubatch selects. The padding is part of the
  answer: it moves where `ggml_vec_dot_f32`'s fused body ends. Before
  #759 frink took its f32 online kernel there, which left the
  `inkling2_loop_metal_tiny` fixture (128-wide heads) at decode KL
  1.6e-5 on Apple silicon and WRONG on x86; it is KL 0 on both now.
  A key's cell picks its lane, so a layer whose window has dropped rows
  passes the cell its first row would have in a cache that never dropped
  one (`KvCache::first_cell`). That is llama.cpp's cell until its own
  window cache wraps, after the window plus one ubatch, padded to 256
  cells. Past that llama.cpp reuses freed cells from the front, which
  frink does not follow: the same keys take part, and the products and
  the sums may add them in another order. With a 256-cell window cache
  on an M5 Max, over f32, 248 steps stop short of the wrap and 1000 go
  past it. The worst KL goes from 4.56e-5 to 4.99e-4 on
  `smallthinker_swa2`, with two tie flips, both after the wrap, and from
  1.8e-11 to 1.6e-10 on `granite_swa`. The wrap is the likely cause and
  has not been isolated.
- A Q8_0 row against Q8_0 activations on x86 AVX2 is
  `ggml_vec_dot_q8_0_q8_0`'s sum (`frink_quant::ggml_x86_q8_0`): eight
  `i32` lanes of four products a block, fused as f32 into eight lanes
  with `d_w * d_a`, closed by `hsum_float_8`. The pin repacks no Q8_0
  weight on x86, and `tinyBLAS_Q0_AVX` closes a batch's cell the same
  way, so a decode row and its prompt twin agree. Before #759 frink
  summed each block to one integer and fused it with the scale, which
  left first-token logits 2.4e-7 off libllama on x86.
- On ARM a Q8_0 weight is repacked only when four divides its row count
  (`ggml_repack_get_optimal_repack_type`). Any other one runs the plain
  product over all its rows: `tinyBLAS` from two columns, `vec_dot` for
  one and under `ggml_mul_mat_id` (`frink_quant::q8_0x4_groups`). On x86
  the pin repacks none, and frink's row groups stand in for the plain
  product only with AVX2 and FMA, where they have its bits. An
  MXFP4 or IQ4_NL weight is repacked in eights on AVX2 and in fours on
  NEON, and that kernel fuses one whole integer sum a block
  (`frink_quant::q8_lut_repacked`). Before #885 frink ran row groups and
  a tail for the first, and its own closing for the second.
- A MoE router's scores and weights are ggml's bits on the CPU (#918).
  An F32 weight's product takes the kernel `ggml_mul_mat` picks for its
  shape and build (`ggml_f32::mul_mat_dot`): `tinyBLAS`, one register of
  fused lanes, from two columns on x86 with AVX and from four on ARM
  without i8mm or SVE; else `ggml_vec_dot_f32`, four registers. So where
  `tinyBLAS` fits (a weight of a multiple of 4 rows), a prompt batch is
  not its tokens one at a time to the bit, in ggml and here: in libggml's
  AVX2 answers, 7 of 8 rows of one weight differ between 1 and 3 columns,
  and none of 11 do. A test that holds the two runs equal uses other
  shapes. The shared experts and a latent layer's projections are batch
  products from 2 tokens on, as in ggml's graph
  (`Decoder::moe_ffn_few_rows`); under 32 tokens they used to run one row
  at a time. The softmax is `ggml_soft_max`, whose groups close in one
  order per ISA: eight lanes on AVX2, four on NEON, and on SSE2 four
  whose `ggml_v_expf` is unfused. Both are held to libggml's answers for
  four builds (`ggml_f32::libggml_tests`). With them, the 32 prompts
  above are all bit-exact against a native libllama. Before, the
  product was one register for every shape and the softmax an f32 sum
  of libm `expf`s.
  Every fixture with F32 weights takes the same product: with it and the
  LayerNorm and SiLU below, under the default cache and flash attention, 147
  fixtures are bit-exact against that libllama at 6 tokens and 166 at
  one, against 13 and 19 before.
- On x86 with AVX but no FMA (Sandy and Ivy Bridge) the eight-lane F32
  and BF16 kernels round each product before adding it, as the pin's
  `madd` and `GGML_F32x8_FMA` do without `__FMA__`. No libggml answer
  holds this: it is written from the source (#918).
- A shared expert's gate is ggml's on the CPU (`frink_models::shared_gate`,
  #918): `ggml_vec_dot_f32` for the logit, then the graph's own sigmoid,
  `ggml_sigmoid` everywhere but `qwen2moe`, which divides `ggml_silu(x)`
  by `x`. `qwen2moe_tiny` is bit-exact against a native libllama with the
  default cache and flash attention. At a logit of exactly 0 that division
  is NaN in ggml; frink keeps the limit, one half.
- The state-space scan of the Mamba blocks
  (`frink_core::mamba2::scan_rows`, #945) and the window of their conv
  are rounded as the reference's compiler builds them. The source has
  plain products and sums, so the compiler picks what fuses, and the
  claim is for the builds read: Apple clang on arm64, and GCC 13.3 on
  x86 with AVX2 and FMA and with SSE4.2 only (CI's oracle), at the pin
  with its own flags. A libllama built otherwise may round differently.
  The softplus of `dt` and the decays come from the C library's `expf`
  and `log1pf`, in ggml and here, and `log1pf` is not the same in two
  releases: between glibc 2.39 (Ubuntu 24.04) and 2.43 (26.04) it moves
  14 of the 156 softplus values in libggml's answers, and through them 49
  of the 1884 decays, by up to 3 ulp. `expf` is the same in both, at every
  float from -104 to 89. The gated delta net's gate has the same softplus:
  Qwen4's fixtures, bit exact against the oracle on 24.04, are up to
  1.5e-4 off on 26.04 with the same CPU, and rounding `log1pf` correctly on
  24.04 gives those same distances (#1086).
  So the answers (`frink-quant/src/ggml_vectors/`) hold both as that
  build's library gave them, and the test feeds them to the scan: it pins
  the scan's rounding on any host of the ISA.
  Clang fuses the state update in the scalar loops and not in Mamba-2's
  whole steps of 16 states; GCC fuses both where the build has FMA, the
  AVX intrinsics included. On arm64 the sum of a batch's first token is
  rounded apart from that of its later tokens, because ggml scans those
  in place and clang's loop takes another path then. So there a decode
  is not its prefill to the bit, in libllama either: on `mamba2_tiny`
  both are 6.258e-6 apart over 32 steps. `mamba_tiny`,
  `mamba_dtbcrms_tiny` and `mamba2_tiny` are bit for bit a native
  libllama's at every node, for one token and for six, and over the
  decode steps, on an M5 Max. An arm64 build with SVE has another scan,
  which frink does not run.
- A SiLU that a recurrent block runs is `ggml_vec_silu_f32` on the CPU
  (`frink_core::ggml_f32::vec_silu`, #927): `ggml_v_silu` for whole
  groups of the host's lanes and libm `expf` for the values left over,
  over one row of the graph's node. The row decides which values those
  are: a conv output is the whole row, and the `z` gate is one head in
  the delta net, Mamba-2 and PLaMo-2 but the full width in Mamba-1.
  Nemochonk's delta product takes the same routine. The
  gated delta net's query and key norm is `build_gdn_l2_norm`
  (`gdn_l2_norm`), with `eps` inside the root, on the CPU, Metal and
  Vulkan. KDA takes it too, at the model's RMS epsilon as
  `kimi-linear.cpp` does. The place of `eps` is not a rounding detail: a
  Vulkan shader that still clamped by it was 1.6e-3 from the CPU on
  `qwen35_q8_tiny`, against 2.1e-4 when the two agreed. The SiLU is held to libggml's answers for four builds, in the
  same files as the softmax.
  With both, every `qwen35`, `qwen35moe`, `qwen3next` and `clover_moe`
  fixture is bit-exact against a native libllama at 1 and 6 tokens and
  over 8 decode steps; `qwen35_tiny` was 6.4e-4 off in a logit.
- A LayerNorm is `ggml_norm` on the CPU (`frink_core::ggml_f32::norm`,
  #918), in every decoder, encoder and vision tower. The mean comes from
  an f64 sum and the variance from squares closed a register at a time
  into an f64; a macOS build takes Accelerate's three routines for both.
  Each form (Accelerate, NEON, AVX2, SSE2) is held to libggml's answers
  in the same files as the softmax. On ARM, `aarch64.txt` comes from the
  default build and has Accelerate's, and `aarch64_i8mm.txt` from one
  with `GGML_ACCELERATE=OFF` and has NEON's; regenerate it only that way
  (`tools/oracle/mul_mat_vectors.sh`). The decoders used to sum both in
  f32. `cohere2` over an f16 cache showed it: on x86
  its prefill and its decode parted by 2.4e-4, where libllama's part by
  1.9e-7.
- The attention score scale is applied where the graph applies it (#970).
  Gemma 1 to 3, Phi-2, Phi-3 and Phi-MoE multiply Q by it and pass
  `kq_scale = 1` (`ScalingFacts::scales_query`); every other decoder hands
  it to the kernel, and the CPU kernels take it as an operand
  (`frink_core::attention::Score`). They used to apply `1/sqrt(head_dim)`
  always, with any other scale folded into Q. Over an f16 K the order moves
  last bits. A q8_0 K quantizes the Q it meets, with an f16 scale per
  block, so there the order changes the values: on `gemma_kv_q8_tiny`
  (96-wide heads) the 32-step decode read WRONG (KL 4.1e-2) and is now
  libllama's to the bit. The CUDA attention kernels still apply
  `1/sqrt(head_dim)` themselves and get any other scale through Q.
- On Metal the query is rounded where ggml-metal rounds it (#1157,
  `frink_metal::attn::Score`). Its flash attention copies Q to `half`
  whatever the cache's type but f32, and scales the score after the dot; a
  scale the graph puts on Q itself comes before the rounding. ggml's CPU
  reads Q in f32, so Q is rounded only for the head widths ggml-metal has a
  kernel for: any other, an attention with a bias, and a graph without flash
  attention keep f32. The lightning indexer's query is rounded in the same
  way for keys 128 wide, the one width ggml-metal's kernel takes
  (`frink_metal::block_index`). The angle of RoPE is `pos * pow(theta, -2i / n_dims)`,
  in ggml-metal's order. On `deepseek4_tiny` flash attention moves libllama's
  own Metal by up to 1.6, and Frink is within 8.0e-3 of the result. On four
  real files (Llama 3.2 1B, MiniCPM5 1B, LFM2.5 1.2B, Gemma 4 E2B; 8 prompts
  each, tensor units on and off) the distance from libllama's Metal is what it
  was, 3.6e-3 to 8.2e-3 a logit on average: what is left there has another
  cause, not looked for yet.
- On Metal a product or a sum that is an operation of its own in ggml-metal is
  rounded by itself, and what one of its kernels does in one expression stays
  one (#1212). Fast math contracts `a * b + c` to one rounding and regroups
  `a + (b + c)`; the GEMMs round their rows to half, which can make 2^-11 of
  that last bit. `rounded` and `added` (`rounded_msl!`) keep the two apart, and
  `row_order_msl!` has a softmax and a row's sum in the order of the kernel
  ggml-metal takes for that width. Two models showed it. ZAYA1's whole
  prompts of 40 and 600 tokens went from up to 2.7e-2 to 8e-6 or less from
  libllama's Metal (one of 20 is still at 1.0e-2), and those of Metis 1.6 of
  20 tokens and more, without tensor units, from up to 7.8e-3 to 1e-6 or
  less. In Metis 1.6 the cause was mostly in kernels that other models share: a
  matrix narrower than 32 was summed over the lanes of a simdgroup, and the
  state-space scan fused the input's product where ggml-metal's compiled
  kernel fuses the decay's. The residual streams of DeepSeek-V4, GLM-5.3-Flash,
  Xing 4.0, Hy4 and Hy4 Flash, Gemma 3n's and Qwen4's follow the same rule
  (#1245). The distance from libllama's Metal on their small files, as the
  geometric mean of after over before: Hy4 0.72, DeepSeek-V4 0.84, Hy4 Flash
  0.89, Gemma 3n 0.90, GLM-5.3-Flash 0.91, Xing 4.0 1.03 and Qwen4 1.06, with
  every golden inside the limit it had. Left as they were: the order within a row
  of 32 or more in the f32 and f16 matvecs, and the lookup of Hy4 Flash and
  DeepSeek-V4.1, one kernel for several of ggml's (#1245).
- On Metal a batch of fewer than 20 queries attends as ggml-metal's vector
  kernel does (`crates/frink-metal/src/attn/fa_batch.rs`, #1239), for heads
  32, 64, 96, 128, 256 or 512 wide: 32 threadgroups share out a query's keys,
  and a second kernel adds up what they have. The order of the sums goes by
  how many keys a simdgroup scores at once, which from 1024 cells on is
  ggml-metal's table of measurements for the GPU family, the cache's type, the
  head's width and the batch (`tools/oracle/fa_vec_table.py` copies it from
  the pin). The cells are the positions in use in steps of 256, as libllama's
  view of its cache has them, so the table counts from position 769; they are
  numbered by position, so that a store which dropped its oldest rows adds up
  in the same order. In libllama the cell of a single sequence is its position
  too, also for a key that has left the window, until a windowed cache is
  full: it has the window and `n_ubatch` cells, in steps of 256, and uses them
  again in a ring from there on, which Frink does not follow. 406 attentions
  over every width, both sides of every step of the table, three cache types,
  a softcap, sinks and a window have ggml-metal's bits on the GPU family they
  were recorded on (`tools/oracle/fa_vec_bits.sh`); on every GPU another test
  holds each order to the host's answer within a bound. Two more differences
  stay: a token by itself, and a batch in which each query has keys of its
  own, which ggml-metal takes through the same kernel and Frink through its
  older ones.
- A test holds such a kernel to the bit on every GPU only where all of its
  steps go through `rounded` and `added`. What upstream leaves to fast math is
  held within a bound everywhere, and to the bit where ggml-metal multiplies
  (`close_and_upstreams`): on GitHub's virtual GPU the same line gave the next
  float (#1247).
- A GELU, plain or gated, is `ggml_gelu` on the CPU (`frink_core::ggml_gelu`, #969):
  the input rounded to f16 and looked up in a table of the tanh form, 0 at
  or below -10 and the input itself at or above 10. Every decoder with a
  tanh GELU takes it, gated (Gemma, Grok) or not, and so do Gemma 4's
  per-layer gate, the BERT encoders and the vision towers. Each ggml build fills its table with its own contraction
  and the host's `tanhf`, so all 65536 f16 inputs are held to libggml's
  answers per build (`tools/oracle/gelu_vectors.sh`); on Apple's libm the
  contraction moves one entry. Against a native arm64 libllama under the
  default cache and flash attention, the first-token KL of 14 fixtures went
  from at most 3.8e-6 to at most 1.4e-10. The rounding makes it a step: an
  input next to the middle of two f16 values reads the other entry when its
  last bits differ, so an arm64 host without i8mm moves `falcon_40b`'s
  logits by 5.9e-5 where the products alone move them by 1e-6. The gated
  form, on eight Gemma and Grok fixtures, went from at most 1.6e-6 to at most
  1.5e-10. On Gemma-4-E2B Q4_0 it changes nothing that can be told from the
  quantized activations' own spread (first-token KL 6.4e-5 before and
  3.8e-4 after on 6 tokens, 3.8e-7 and 5.6e-7 on 64). Metal and CUDA run
  the formula, as ggml's kernels do.
- A BERT-family encoder's attention is `ggml_flash_attn_ext` over K and V
  cast to f16, as in libllama's cache-less graph (`build_attn_mha` casts an
  F32 K and V), through the kernels the vision towers take
  (`frink_core::attention::ggml_fa::bidirectional`, #974), with ALiBi's
  `-|i - j|` as its mask for `jina-bert-v2`. The encoder used to run its own
  softmax over f32 K and V: on `nomic_bert_tiny` `kqv_out-0` was the first
  tensor off by more than rounding (1.3e-3 from inputs within 4.8e-7), and
  the pooled vectors of the five F32 fixtures were 4.5e-4 to 1.8e-3 off.
  Rounding only K or only V leaves 2.7e-4 to 1.1e-3. The rest follows the
  graph's nodes too: the SwiGLU is `ggml_vec_swiglu_f32` a row at a time,
  the token type is added before the position, and MEAN pooling is a
  `ggml_mul_mat` by a column of `1 / n`. All five fixtures at 4 and 64
  tokens (both kernels), and bge-small-en-v1.5 Q8_0 on eight texts, have a
  native libllama's bits on an M5 Max.
  The cast is a staircase, and so is the f16 input of the GELU table, so a
  golden can belong to one build: on "hello world" libllama's native and
  portable arm64 builds part by 1.5e-4 (`nomic`), 1.0e-4 (`jina-v3`) and
  5.4e-5 (`neo-bert`). Those three goldens are taken on other texts, where
  both arm64 builds and an x86 AVX2 one (GCC 13.3, CI's flags) agree within
  1e-6. No text is far from every tie, since a run rounds about a thousand
  values: of 3905 texts for `jina-v3`, ranked on arm64 and the best 80 run
  on x86, the best keeps every value 0.4 of the builds' spread from one. So
  the texts are chosen by running the builds, x86 included. The first one for `jina-v3` was chosen on arm64 by K and V
  alone, and CI's x86 job moved its golden by 2.6e-4: a GELU input of
  0.941162 is a tie there.
- A parallel-residual layer adds its three terms in its graph's order
  (`parallel_residual::SumOrder`, #932): `(ffn + x) + attn` in `cohere2`,
  `cohere2moe`, `command-r` and `gptneox`, `(ffn + attn) + x` in
  `falcon`, `phi2` and `plamo`, `ffn + (attn + x)` in `stablelm`. Every
  host body used to add in the last one, the sequential layer's.
- `ggml_vec_mad_f32` is fused on arm64 and x86 alike (`ggml_f32::vec_mad`),
  unlike a running sum (below). Softplus is `log1pf(expf(x))`.
- Off ARM, a Q2_K to Q6_K, Q4_1 or Q5_1 product adds as the host's ggml
  does (#895), but for the two x86 hosts the table below names (AVX
  without AVX2, and Q2_K on AVX-512): `frink_quant::kquant_vec_dot` and `q8_1_x86_order` write
  ggml's AVX2 order and its generic C one, and
  `frink-quant/src/ggml_vectors/` holds libggml's own answers at the pin
  for both, regenerated by the oracle job. `tinyBLAS` has no x86 arm for
  these kinds, and without AVX-512 the pin repacks only Q4_K there, so
  one column and many are the same `vec_dot`, except for a Q4_K weight
  whose row count eight divides, on AVX2: `q4_K_8x8` gives whole quads of columns to a GEMM that
  fuses four times a super-block, and the rest, and every token of a
  `ggml_mul_mat_id`, to a GEMV that fuses once. GCC 13 contracts Q5_K's
  scalar `summs += dmin * sum` into a fused instruction, read from its
  disassembly; the running sums of `ggml_f32::running_sum` it does not.
  Before, `frink parity` on the Q4_1 fixture read WRONG on x86 (decode
  KL 2.3e-2) and Q5_1 DRIFT (2.5e-3); both are KL 0 now.
- Q1_0, Q2_0 and TQ2_0 products add as each host's ggml does (#1093,
  `frink_quant::low_bit` and `iq_q8k`), held to libggml's answers in the
  same files. Q1_0 is repacked on ARM where four divides its row count and
  the CPU has DotProd, and then fuses once a run of 32 where its `vec_dot`
  keeps four lanes; x86 has an AVX2 order and an SSSE3 one. TQ2_0's NEON
  `sumf += d * sumi` is fused, as clang contracts it.
  Its AVX2 body dots the codes one too high and subtracts `bsums`, whose
  lanes are not the products' own, so its f32 lanes differ from a plain
  dot's though their total does not.
- NVFP4 products add as each host's ggml does (#1093,
  `frink_quant::nvfp4`): a block's four integer sums are exact, and NEON,
  AVX2 and the generic C add them in f32 in three orders, held to libggml's
  answers in the same files. A weight's `.scale` is multiplied into the
  finished f32 product and not into the block scales, as `ggml_mul_mat_ext`
  does on the CPU and ggml-metal in a kernel after the product. The two
  round apart, so `WeightMatrix::Scaled` holds the factor beside the matrix.
- That Q4_K GEMM has three x86 bodies at the pin, and all add in one
  order, so frink's one AVX2 kernel stands for each (#895, read in
  `arch/x86/repack.cpp`; only the AVX2 body was run). The AVX-512 body
  (AVX512BW and AVX512DQ) is the AVX2 one over sixteen output lanes, two
  groups of eight rows side by side: every lane fuses the codes and the
  mins into their own accumulators once per pair of sub-blocks, with the
  same `d_w * d_a` product, and subtracts them at the store. It takes
  sixteen columns at a time, then each quad left over in a loop with the
  same steps, and leaves an odd last group of eight rows to the AVX2
  body. The AVX-VNNI body (no AVX-512) differs in its integer sums'
  instructions alone. The GEMV has only the AVX2 body.
- On ARM a Q4_K, Q5_K or Q6_K weight is repacked where ggml repacks it,
  with eight dividing its rows and DotProd or i8mm on the host; any other
  runs its `vec_dot` for every cell, closed once a super-block
  (`kquant_vec_dot::close_q4_k` and its siblings, #899). clang fuses both
  products of Q4_K, the codes' product of Q5_K into the rounded mins, and
  Q6_K's one product. ggml's two-row i8mm `vec_dot`s fuse the same
  products, so they need no body here: on a weight of ten rows the i8mm
  and DotProd builds give the same bits. A routed expert takes the GEMV's
  order for every token, through the i8mm GEMM's tiles for a full quad
  (`gemv_q4_kx8_group_x4_on` and its siblings), and Q4_1's one-row body.
  Both ARM builds' answers are checked in (`aarch64.txt`,
  `aarch64_i8mm.txt`), since ggml's `8x4` and `8x8` kernels add Q4_K and
  Q5_K in different orders. Against a native libllama on an M5 Max, 20 of
  32 prompts over small Mixtral-shaped Q4_K, Q5_K, Q6_K and Q4_1 files
  are bit-exact (11 before, the worst 1.9e-2 off in a logit), and the
  other 12 were within 4.2e-7, the router's share (#918, below).
  Qwen3-4B `Q4_K_M` is at KL 0 before and after. A DotProd-only host
  runs Q6_K through frink's row kernel, which closes as `q6_K_8x4` does.
- Q5_1 on ARM is ggml's NEON `ggml_vec_dot_q5_1_q8_1` (#895): blocks in
  pairs, a lane register and an `m * s` scalar for each parity
  (`frink_quant::q5_1_q8_1`).
- A CPU matmul over a BF16 weight rounds its activations to bf16 first
  (`GGML_FP32_TO_BF16`, round to nearest even), because the BF16 type's
  `vec_dot_type` is BF16 at the pin, and dots them as
  `ggml_vec_dot_bf16`: every product into an f64 sum in order on NEON,
  which has no BF16 branch in it; four 8-lane registers closed by
  `hsum` with f64 leftovers on x86 AVX2, or the BF16 `tinyBLAS` cell for
  a prompt batch that `llamafile_sgemm` accepts. A routed expert
  (`ggml_mul_mat_id`) never takes `tinyBLAS`
  (`frink_core::ggml_bf16`, `WeightMatrix::Bf16`). An F16 weight's
  activations stay f32: its `vec_dot_type` is F32. Until #726 frink
  widened a BF16 weight to an F32 one and kept the activations f32.
  Measured against libllama at the pin on Apple silicon:
  `inkling2_bf16_tiny` is bit for bit on the first token and a 32-step
  decode with an f16 cache, and KL 0 with an f32 one; with the rounding
  taken out it is WRONG (first-token KL 5.5e-2, top-1 moved on 5 of
  32 decode steps). GPU launches read the widened rows as before.
- Tokenisation follows `llama-vocab.cpp` at the pin, including its
  pre-tokenizer regexes.
- Accumulation order and fused kernels may differ when the result stays
  inside the reference spread `frink parity` measures between two
  llama.cpp builds.
- Any other deviation is listed below, with its reason and measured
  effect. An unlisted deviation is a bug.

## Consequences

Some optimisations that change rounding are off the table unless they
stay inside the reference spread. A user switching from llama.cpp gets
the same output at the same seed.

`frink parity --dump-tensors` compares the two engines tensor by
tensor. A numerics change is judged by where the first difference
enters and against the spread between two llama.cpp builds, not by one
first-token KL.

## Known deviations

Measured with `frink parity --dump-tensors` against libllama at the
pin, CPU, BLAS off, on an M2 Pro (#476) and an M5 Max (#584).

With the attention, RoPE and Q2_K/Q3_K rows of this table closed
(#584), a pure Q2_K, Q3_K or Q8_0 Llama-3.2-1B-Instruct matches
libllama bit for bit on the CPU: every per-layer tensor, the first
token and an 8-step decode at KL 0, at 6 and at 80 prompt tokens. The
cause was the f32 attention: 5.5e-4 relative at `kqv_out-0`, which a
2-bit file amplifies through each Q8_K rounding it flips into a decode
KL of 1.8e-2. With attention matched, RoPE's angles (2-5e-7) and the
Q2_K dot's f32 close (8e-8 at `Qcur-0`) were each still enough to keep
the file over the WRONG line, so all three follow ggml now.

**Which libllama a K-quant figure is against decides it.** CI's oracle is
a portable build (`GGML_NATIVE=OFF`), which on an i8mm Mac repacks a
K-quant differently from a native one. LLaVA 1.6 Mistral 7B `Q3_K_M`
(Q3_K, Q4_K, Q5_K and Q6_K tensors), text only, on an M5 Max: KL 0 over
32 decode steps on two prompts against the pin built native; against the
portable build of the same commit, DRIFT (up to KL 4.9e-3) on one and a
changed top-1 at step 2 on the other. At the first token the two builds
are KL 6.2e-4 apart. So a K-quant on such a host is judged against a
native build (`tools/build_llama_logits.sh` says how to make one), and a
figure names its build and its thread count.

The `ee467158` pin moved the one-chunk kernel itself: the F16 type's
`vec_dot_type` became F32 (Q is no longer rounded to f16, and the K·Q
dot is `ggml_vec_dot_f16_f32`, which on NEON sums 64-element f32
chunks in f64) and the V accumulator became f32 (`VKQ32`,
`ggml_vec_mad_f16_f32`). The old f16 form left first-token KL at 3e-8
on `qwen3moe_tiny` and a WRONG 32-step decode (KL 6.8e-3) on
Qwen3-1.7B Q8_0; following the pin brings both to `kqv_out-0` bit for
bit and the Qwen3-1.7B decode to KL 0 over 32 steps (#722).

On x86 without AVX, ggml built with SSE3 still defines `GGML_SIMD`,
so that dot takes the same 64-element chunks through the SSE3
`ggml_vec_dot_f32` (eight registers of four unfused lanes, two
`hadd`s, an unfused f32 tail; `frink_core::ggml_f32::vec_dot_sse3`).
frink took the f64 scalar sum there until #786, whose libggml vectors
from an SSE4.2-only build, run as a Nehalem, caught it on an f16 K.
`frink_core::ggml_f32::vec_dot`, the plain F32 dot, takes the same
SSE3 body on such a host since #801, held to the same libggml.
A scalar float loop (`ggml_ssm_conv`'s window, `ggml_vec_dot_f32`'s
leftovers) contracts its remainder into an FMA only where the build
targets FMA; a host without it adds every product unfused (#811).
A running sum (`sum += a*b`) whose steps are separate scalar expressions is
fused by Apple clang on arm64 and not by GCC 13 on x86, FMA or no FMA:
`ggml_dsv4_hc_pre`/`_post` over the streams and `ggml_lightning_indexer`
over the heads go through `frink_core::ggml_f32::running_sum`. Fusing on
x86 too made `deepseek41_mxfp4_tiny` WRONG there (2.3e-2 nats) while every
F32 fixture matched (#538).
GCC does fuse the sum of `ggml_conv_2d_dw_whcn`, whose loop skips taps
outside the row, so Qwen4's n-gram convolution takes `contracted`. With the
product rounded first its fixtures were up to 7.5e-5 off on the oracle's
image, and with it they are bit exact there (#1086).

DeepSeek-V4.1's layers past the last owner of compressed rows run only the
end of a `llama_decode`, so its logits depend on `-b`. frink follows the
pin's defaults (`LLAMA_DSV41_SPARSE` unset, `-b` 2048), cuts at the same
batch, and is held there at three splits of one prompt. `-ub` does not
enter: the pin gives the same logits at 64 and 512
([`deepseek4.md`](../plans/deepseek4.md#deepseek-v41-deepseek41)).

| Where | llama.cpp | frink | Measured |
|---|---|---|---|
| CPU decode over 512 or more cells | split-KV flash attention: one chunk per thread, each with its own f32 accumulator, merged in f32 | the one-chunk kernel over the whole range | on DeepSeek-V4, whose padded raw and block caches make 512 cells from the first token: `deepseek4_tiny` over 290 decode steps is at most 2.4e-8 nats from a four-thread libllama and KL 0 from a one-thread one. `deepseek41` pads to 256 cells, so it starts once a decode passes 256: on an M5 Max its F32 fixture is at most 4.9e-8 nats off over 32 steps, but an int8 activation can turn that last bit into a whole step, up to 0.59 nats on `deepseek41_mxfp4_tiny` from 260 tokens. Against a one-thread libllama (`LLAMA_LOGITS_THREADS=1`) its three fixtures are KL 0 at all 56 prompt lengths tried from 1 to 300 tokens, so llama.cpp's answers at two thread counts are as far apart. On InternVL3-1B Q8_0 through a tiled image (1297 positions) libllama at four threads is up to KL 7.4e-3 from itself at one, and frink within 5.4e-12 of one (docs/plans/multimodal.md, step 7). Not measured elsewhere. The chunk boundaries follow llama.cpp's thread count, which frink cannot know |
| CPU attention with sinks, or a chunked window, from 64 query rows, outside DeepSeek-V4, V4.1, Hy4 and Hy4 Flash | the tiled f32 kernel | the per-query f32 online kernel | not measured on those. The DeepSeek engine runs the tiled kernel (`ggml_fa::tiled::attend_cells`): with the online one `deepseek41_mxfp4_tiny` was 0.44 nats from libllama at 64 tokens, an output difference of 1e-6 that the next int8 activation turned into a step |
| CPU products of a quantized 3D weight, outside DeepSeek-V4 and V4.1 (the MLA `attn_k_b` and `attn_v_b` of `deepseek2` and its relatives) | ggml repacks 2D weights only, so these run the generic product: `tinyBLAS` from two columns where it has the type, else `vec_dot` | the kernels of a 2D weight | not measured on those. DeepSeek-V4's `attn_output_a` runs the generic product (`WeightMatrix::apply_unpacked`): with the repacked one `deepseek41_q8_tiny` was 6e-2 nats off at 99 tokens on an M5 Max, and is at KL 0 now. Its Q4_0 rows still take the 2D kernel |
| Grok on the CPU over a cache that is not f32 | turns flash attention off whatever `-fa` says (`llama_init_from_model`) and runs its `mul_mat` graph over f16 K and V | the flash kernels, with a warning; over `-ctk f32 -ctv f32` the `mul_mat` graph, as llama.cpp (`ggml_kq` is written for f32 rows) | at most 2.75e-8 nats over 32 steps on the three Grok fixtures |
| CPU attention on AVX-512 | the one-chunk `ggml_vec_dot_f16_f32` in 16-lane registers | the one-chunk dot in AVX's 8-lane form | not measured: CI's oracle build has AVX-512 off. The tiled kernel's softmax is `ggml_vec_soft_max_f32` per ISA since #407 (`ggml_f32::vec_soft_max`: four lanes closed by `vaddvq_f32` on NEON, eight by `hsum8` on AVX2), where it had kept the NEON form on x86; `the_tiled_kernel_reproduces_libllamas_kqv_out_bit_for_bit` goes red with eight lanes on aarch64 |
| CPU one-chunk flash attention on x86 (AVX2) | `ggml_compute_forward_flash_attn_ext_f16_one_chunk` as GCC 13 builds it | `ggml_fa`'s online kernel | under 64 query rows over an f16 cache, up to 1.7e-7 relative on a few output rows of the DeepSeek fixtures (20 tokens, GCC 13.3 build of the pin under QEMU); the cause is not found. No fixture's decode moves. Other architectures not measured |
| The masked-diffusion loop (`frink_models::diffusion`, #1261) | `diffusion.cpp` as its compiler and C++ library have it. A build with FMA (clang on arm64, GCC 15.2 on Ubuntu 26.04, which targets x86-64-v3) rounds `1 - q * (1 - eps)` of the timestep schedule once. libc++'s `uniform_real_distribution<float>` can return 1.0 | the oracle's on every host, GCC 13.3 on Ubuntu 24.04 for baseline x86-64: product and difference each rounded, and libstdc++'s largest `f32` below 1 in place of 1.0 | of the sweep of transfer counts (`eps` 0.001, 0.01, 0.1, 0.5; eight step numbers up to 256; 1 to 512 masks) 12 of 32 lines part, in 1 to 73 counts each: for `eps` 0.1 in 73 of 1536 at 3 steps and 20 of 131072 at 256, for 0.001 in one count at 256 steps, which is how llama.cpp's README runs Dream, and none up to 128: the same seed can give another answer than a llama-diffusion-cli built on a Mac. A draw rounds to 1.0 once in 2^25; on a table of logits with a seed chosen for it, libc++'s build leaves one token masked. 280 other runs over that table, and 20 on each of two small models, are the same on an M5 Max and on 26.04 |
| CPU SwiGLU | `ggml_v_silu` lanes (AVX-512, AVX2, SSE2 or NEON, per build) with `ggml_v_expf`'s overflow branch, and libm `expf` for the last `n mod lanes` elements | the same polynomial on NEON, AVX2 and SSE2, a two-sided clamp with a select in place of the overflow branch, and the tail computed as one lane of the body | not measured |
| CPU BF16 matmuls on AVX-512 | `ggml_vec_dot_bf16` and the BF16 `tinyBLAS` in 16-lane registers, or `_mm512_dpbf16_ps` with AVX512-BF16 | the AVX2 forms (`frink_core::ggml_bf16`) that CI's oracle build runs | not measured |
| RoPE with YaRN or an attention factor | `rope_yarn` mixes interpolated and extrapolated angles and scales cos and sin by `mscale` | per-band divisors (`yarn_freq_factors`) and a separate scale of Q and K; DeepSeek-V4 runs `rope_yarn` itself (`attention::Yarn`), and so does GLM-5.2's family on Metal (`MetalYarn`) | meant to be the same values in exact arithmetic. The last bit is enough to move an int8 activation by a step: with the divisors DeepSeek-V4's Q8_0 fixture was up to 4.2e-3 nats from libllama at one decode step, with `rope_yarn` KL 0. Not measured on the architectures that still use them |
| A patch embedding of up to 16 channels on Metal (`frink_metal::vision`'s `conv`) | by the kernel's channels, which are the rows ggml's rule counts there: the matvec to 8, and for an F32 kernel whose width is a multiple of 64 the few-row kernel to 16 | the GEMM at any number of channels, as ggml-metal from 17 (from 9 for most widths) | not measured: no tower Frink reads has so few. The smallest test file has 16, over a width of 108, where both take the GEMM |
| Inkling 2's attention on Metal in a batch of 3 to 16 tokens (`frink_metal::inkling`) | the few-row MMA kernels, for K·Q and P·V | the decode kernel, a query at a time (`frink_metal::fa_vec_decode`). From 17 tokens on both products are the GEMM's, as ggml-metal's (`inkling::attend`) | the order of the f32 sums. `inkling2_loop_wide_tiny` gives libllama's Metal tokens on prompts of 12, 20, 40 and 600 tokens and 31 steps after, and its logits within what libllama's own move when the last bit of every F32 weight does (#1191) |
| BF16 matrices and experts on a Mac GPU without bfloat, and only there (`frink_metal::has_bfloat` false, or `FRINK_METAL_BF16=0`) | ggml-metal takes no BF16 operand there, so libllama's CPU computes the product. That product is NOT exact: ggml's CPU rounds every activation to bf16, eight bits, at every batch size, one token included | the exact f32 product on Metal, the activations not rounded: what ggml-metal itself computes in small batches on a GPU with bfloat | the two part: on two small Kimi Linear files and a Kimi K3 one, libllama with `GGML_METAL_BF16_DISABLE=1` leaves its own f32 answer (its Metal fed eight tokens at a time) after 23, 11 and 0 tokens. Frink is within 1.2e-3, 8.2e-3 and 9.7e-3 of that f32 answer (#1160). MXFP4 and NVFP4 experts are on half tiles there in both. A vision tower with a BF16 tensor runs on the CPU, whole, where libmtmd moves only those products |
| The row that answers a CogVLM prompt (`cogvlm`) | the first row of the last batch, where only the last is asked for: the graph has no `inp_out_ids`, and `llama_context::decode` copies its logits from the first row on. On four synthetic files, two on its CPU and two on its Metal, that is the answer to the first token alone, to 8e-6 | the row that was asked for. It is libllama's own with every row asked for, or token by token | 15 to 27 between libllama's two answers to one prompt, whose own paths with the right row agree to 3e-4 (#1254). `frink parity` asks libllama for every row of this architecture, says so, and refuses a dumper that did not |
| F32, F16 and BF16 matrices of a layer no fused stack takes, on Metal, in batches where ggml-metal's rule names an f32 kernel: up to 8 rows, up to 16 where the width is a multiple of 64, and any count where the matrix is narrower than 32 | `kernel_mul_mv_*` or the few-row kernel on the GPU, in f32, the activations not rounded | the same f32 product on the host (`weight_matrix/plain_metal.rs`), so that a small product costs no command buffer. A BF16 matrix too: only a run without Metal rounds its activations to bf16, as ggml's CPU does | the order of the sum alone. The host sums every row by `vec_dot` whatever the batch (`matmul::matmul_f32_for_metal`), since those kernels multiply each row by itself; until #1184 a batch of 4 rows or more took `tinyBLAS`'s order on a CPU without i8mm, as ggml's own CPU does there. Above those counts the product runs on the GPU by the same rule as the stacks' (`few_row::mat_path`), on half tiles. F16 weights are widened to F32 at load and take the F32 kernel: a half tile holds them without loss. BF16 weights take bfloat tiles, and the f32 product on a GPU without bfloat (#1181) |
| The pre-norms of a layer that the Metal prefill stack declines (`Decoder::pre_norm_residual`) | `kernel_rms_norm` on the GPU | on the host, as ggml's CPU computes them, and then sent | up to 4 last bits on a row 128 wide. Where such an element sits at the edge of the next GEMM's rounding its whole row moves: on `llama_gpu_q8_bias`, whose FFN biases the stack has no site for, the last row of a 40-token prompt is 1.9e-3 from libllama's Metal, where libllama's own spread allows 9.1e-6, and 1.9e-6 with the norm on the GPU. The tokens are libllama's. To be closed by #1264, which lists the architectures |
| MiniMax-01's lightning attention on Metal (`crate::lightning`) | whole on the GPU. Its four products of computed tensors take their kernel by the rule every matrix has: the GEMM, on half tiles, from heads 32 wide or 32 tokens on | `attn_qkv`, `attn_gate`, `attn_output` and those four products by the same rule (`few_row::mat_path`), the GEMMs on the GPU and what the rule leaves in f32 on the host, with the activations, the norm and the decays. Where all four are f32 the per-token recurrence stands in for them (`frink_core::lightning`) | the order of the f32 sums. On six synthetic files, prompts of 12, 20 and 40 tokens and 20 or 24 steps after, 34 of 36 runs give libllama's tokens, the worst of them at KL 7.6e-3; the other two are one prompt on two files of the same weights and a tie, on which 35 of 64 copies with the last bit of every weight moved give libllama other tokens too. libllama with only those f32 sums left to its own CPU is up to 2.4e-3 from itself. Row by row, as before #1184, 23 of the 36 had other tokens |
| The encoders' attention, activations and norms on Metal (BERT's family, the Gemma embedding models, T5) | on the GPU. Where flash attention is off, as in T5 and at a head width ggml-metal has no flash kernel for, the products inside the attention take the half-staged GEMM too | on the host, as ggml's CPU computes them. Only the products of the weight matrices are sent | libllama with those operations left to its own CPU moves by up to 2.2e-3 from its Metal on an element of the pooled vector, over five small F32 files, and Frink is up to 2.2e-3 from its Metal. From libllama split that way Frink's T5 is 4e-8 (`encoder_plain_metal.rs`, `tools/oracle/host_ops.patch`). To be closed by #1188 |
| Attention on Metal at a head width ggml-metal has no flash kernel for: any but 32, 40, 48, 64, 72, 80, 96, 112, 128, 192, 256, 320, 512 and 576, with values as wide as the keys or one of the pairs 96/64, 128/96, 192/128, 320/256 and 576/512 (the decoders and the vision tower, #1199) | by default (`-fa auto`) flash attention goes off for the whole model or tower, and the attention runs on the GPU as two `mul_mat`s and a `soft_max_ext`, whose products take the GEMM and its rounding. With `-fa on` the flash operation stays and runs on ggml's CPU | the flash form on the GPU at every width, over f16 K and V, with Q in f32 at these widths | images only, on an M5 Max, the worst logit over up to 32 steps against the shipped libmtmd with its encoder on Metal: over the 49 image decodes, whose towers all have heads of 8 or 16, at most 3.0e-2 with tensor units (median 4.4e-3) and 1.5e-2 without (4.2e-3). Most of it is the attention: against a libmtmd given the flash kernel for these heads (`tools/oracle/flash_narrow.patch`) it is at most 1.4e-2 with tensor units (median 2.3e-3) and 1.1e-2 without (1.9e-3), and Frink is nearer that one on 41 and on 38 of the 49. With tensor units the worst is `qwen25vl_adjacent`, 3.0e-2 from the shipped libmtmd and 1.0e-2 from the patched one; that 1.0e-2 is not explained. The last bit of libmtmd's own weights moves it by 7.6e-3; with one head of 64 in the same tower Frink is 3.6e-3 away and libmtmd's last bits move it by 1.2e-2. On the decoders measured apart for SmallThinker alone (#1193, the others #1201): two files with heads of 8, a prompt of 40 and 32 steps give libllama's tokens, and the worst row is 1.1e-3 to 1.4e-3 from its default run, where libllama's own last bits move it by 4.6e-4 to 8.2e-4. Against a libllama given the flash kernel for these heads it is at most 1.6e-4; on MiniMax-01's two files with narrow heads Frink's median row is 9.3e-3 to 2.1e-2 from libllama's default run and at most 2.8e-3 from the one with flash attention forced (#1217). No real tower read needs such a width: `config.json` gives Muse Glimmer 1.5 30B 96, Qwen4-35B-A3B 72, Qwen2-VL 7B 80, Qwen3-VL 4B 64 and 8B 72, SmolVLM 72 and its 256M 64, Pixtral 12B 64, LLaVA 1.5 7B 64, InternVL3 8B 64 and 78B 128, MiniCPM-V 4.5 72, and the header of a Qwen2.5-VL 3B file 80. Gemma 3's was not read, since its repository asks for a login: 72 is taken from the shape of SigLIP so400m, its tower. Other sizes of these families were not read |
| Attention on Metal at a head width that is not a multiple of 4 | none with flash attention: `ggml_flash_attn_ext` asserts on it while the graph is built, on every backend, so such a model runs only with flash attention off | the flash form over the f16 cache, as at any other width | on 57 synthetic files with heads 6 or 10 wide, against libllama's Metal with flash attention off, 24 steps after a batch of 12 tokens: worst KL 1.2e-5 with tensor units off and 8.7e-6 on. It was 2.1e-4 and 8.4e-4 while F32 matrices were multiplied on the host (#1181) |
| The mix of Xing 4.0's residual streams (`frink_models::mla_dsa::streams::Sinkhorn`) | two graphs that are two functions. By default `ggml_dsv4_hc_comb`, which takes the logits as they are and adds the epsilon after the softmax. When that op would run on another device than its layer, `resolve_fused_ops` (`llama-context.cpp:828-833`) falls back to single ops, which clamp the logits to 30 on either side and add nothing. The fields behind it (`cparams.fused_dsv4_hc_comb`, `auto_fhc`) are internal: no flag and no API sets them | the default one, on every backend | every golden's log reads `fused DeepSeek V4 HC comb enabled`, on the CPU and on Metal, where the op ran on MTL0. The fixture has logits of 38 and 45 in one mix: with its base cut to 30 Frink's logits move by 17 |
| TQ1_0 and PTQ1_0 on Metal | no kernel for either at the pin | a matvec per row to 8 rows and the half-staged GEMM from 9: the rule ggml gives a kind without a few-row kernel | against the exact product at 4 to 8 rows, TQ1_0 8.4e-8 and PTQ1_0 2.7e-6 |
| Q2_K products on AVX-512 | a weight whose rows eight divides is repacked (`q2_K_8x8_q8_K`, `ggml_cpu_has_avx512()`): whole quads of columns take a GEMM that fuses codes and mins into two accumulators twice a super-block, the rest and every routed token a GEMV that fuses once | `ggml_vec_dot_q2_K_q8_K`'s AVX2 order on every AVX2 host, which is ggml's there without AVX-512, and with it for any other row count | not measured: CI's oracle build has AVX-512 off |
| K-quant and MXFP4 GEMMs, Q4_1 | the build's repack kernel (`q4_K_8x4` portable, `8x8` with i8mm), and Q4_1's `vec_dot` (two rows by two activations with i8mm) | ggml's ARM order for Q4_K, Q5_K, Q6_K and Q4_1 (#838): clang contracts `vmlaq_f32` and `vmlsq_f32` into fused instructions, so the Kx8 NEON kernels fuse where ggml's do (`repack/tests/ggml_order.rs` holds every GEMV and GEMM output to a twin of ggml's order, bit for bit), a partial quad takes the GEMV, Q8_1's `s` is the f16 of the f32 scale times the code sum, and Q4_1 runs ggml's one-row body for decode and its two-row SMMLA body for a batch whose rows and size are both even on an i8mm host (`frink_quant::q4_1_q8_1`) | pure Q4_K, Q5_K, Q6_K and Q4_1 Llama-3.2-1B on an M5 Max (i8mm) read MATCH at KL 0 against libllama at the pin built native, first token and 8 decode steps, at 6 and 8 prompt tokens (before #838: DRIFT, decode KL 1.2e-3 to 4.1e-3). Q8_0 rows are bit-identical, and so are Q2_K and Q3_K on ARM (`q2_k_block_close`, `q3_k_block_close`). Off ARM and for Q5_1, see #895 above. What remains: an x86 host with AVX and no AVX2 runs a third set of ggml bodies, where frink takes the generic order; an MXFP4 or IQ4_NL weight ggml does not repack, and Q5_0 on ARM, close blocks in frink's order, and so does a Q4_0 weight whose rows four does not divide (unmeasured); Q4_1's two-row body is per chunk in ggml, so a small matrix ggml re-chunks to an odd row count (`nchunk < 4 * nth`) takes the one-row body there and the two-row body here |
| `frink quantize`'s Q4_K, Q5_K and Q6_K encoders, and Q4_0 with an imatrix | `ggml-quants.c`'s fits, whose `a*b + c` clang may fuse (`-ffp-contract=on` emits an optional fused multiply-add); whether it does is the vectorizer's choice per loop, so two builds of the same source write different blocks | the contraction of Homebrew's `ggml` 0.29.0 bottle, site by site (`frink-quant`'s `encode/fit.rs`) | on a synthetic Qwen3.5 (20576 super-blocks per format), 0 blocks differ from that bottle in Q4_K, Q5_K and Q6_K; against the pin built with Apple clang 21 (`-O3 -DNDEBUG`, the release flags) 184, 32 and 81 differ, the same flags without `-DNDEBUG` 42, 11 and 0, and with `-ffp-contract=off` 205, 33 and 353. Those builds differ from each other by as much (release against `-ffp-contract=off`: 309 Q6_K blocks). A differing block is a near tie: its reconstruction error is within 0.26% of the block's RMS of the other build's. The fitting functions are textually unchanged from b7650 to the pin (#750). Q4_0's weighted fit (`make_qx_quants`, #768): on 4096 f16-rounded rows of 256, 0 of 32768 blocks differ from the bottle and 34 from the pin's release build; without an imatrix Q4_0 has no such site and matches every build |
| The vision tower's F16 products (`frink_models::mmproj`, #407) | an F16 weight times F16 activations of a length divisible by 8 takes the FP16 `tinyBLAS` (accumulating in f16) only in a build with ARM FP16 vector arithmetic (Apple clang's default; an arm64 Linux build without `+fp16` takes `ggml_vec_dot_f16_f32`); `gelu_quick` in 16 lanes on AVX-512; Qwen3-VL's bilinear position resize (`ggml_compute_forward_upscale_f32`) sums its four taps as the compiler contracts the expression | the FP16 `tinyBLAS` on every aarch64 host; `gelu_quick` in 8 lanes on any AVX2 host; the four taps contracted as clang does (`-ffp-contract=on`, three fused multiply-adds) on every host, where the oracle's x86 build is gcc | the mtmd goldens (Qwen2-VL, Qwen2.5-VL and Qwen3-VL) match bit for bit on an M5 Max; the taps summed unfused move the Qwen3-VL embeddings by up to 1.9e-3, under the 5e-3 tolerance; the fixtures' patches of 6 and 14 (im2col rows of 108 and 588) keep the FP16 `tinyBLAS` out of them, so that row is held only by `the_half_tinyblas_cell_accumulates_in_f16`. Qwen2.5-VL's SwiGLU follows the CPU SwiGLU row above. `ggml_gelu` rounds its input to f16 on every ISA, so a last-bit split between ggml's arm64 and x86 builds that crosses an f16 boundary becomes a whole f16 step: one x86 form (the portable LayerNorm order) moved a Qwen3-VL fixture with merger gains of about 2.8 by 3.8e-3 through the table and 1.5e-5 with the input unrounded, and the two libmtmd builds by 1.04e-2. Its mergers are at a gain near 1 for that reason (docs/plans/multimodal.md, step 3) |
| The vision tower's Q8_0 products (`frink_quant::ggml_q8_0_mul_mat`, #407) | from two columns, `tinyBLAS_Q0_ARM` only in a build with DotProd (an arm64 build without it, ARMv8.0, takes `ggml_vec_dot_q8_0_q8_0`) | the `tinyBLAS_Q0_ARM` order on every aarch64 host (the NEON body where DotProd is, its scalar twin elsewhere) | the Q8_0 mtmd goldens match bit for bit on an M5 Max; the one-column order in its place moves them by 1.9e-6 |
| The vision tower on Metal (`frink_models::mmproj::metal`, `frink_metal::vision`, #407) | ggml-metal: `kernel_mul_mm` for each product (both sides staged as half, f32 accumulation; on tensor units only the weight is, and `matmul2d`'s relaxed precision cuts the f32 activations to 11 significant bits; `kernel_mul_mv` in f32 when the batch is under its threshold), `kernel_flash_attn_ext` with K and V in f16, `kernel_rope_vision` computing each band's angle in f32 as `pos * pow(10000, -2p / n_dims)`, `p` the band's index within its section, the tanh GELU in f32 | the same GEMM at every batch, with the same operands rounded, an F16 weight resident as half; a BF16 product on bfloat tiles as ggml-metal's, and the whole tower on the CPU on a device without bfloat, where ggml-metal takes no BF16 operand; a patch embedding's F32 kernel cut to 11 bits on tensor units, what they make of ggml's `src1` (`ggml_conv_2d` multiplies with the patches as `src0`); the per-query `gqa_prefill` kernel (f32 Q, f16 K and V, online softmax); the NEOX kernel over four position streams with a per-band divisor computed in f64 and rounded to f32; the same tanh GELU and `kernel_norm`'s two-pass LayerNorm | against libmtmd's CPU goldens on an M5 Max, max 1.8e-2 to 8.5e-2 on values up to 27, mean 1.8e-3 to 9.6e-3 over the seven (docs/plans/multimodal.md, step 6b); a BF16 tower with a head of 64 against libmtmd's own Metal, max 1.2e-2 on tensor units and 5.2e-2 without them, each under twice what the last bit of its f32 weights moves libmtmd by (#1160); a Q8_0 tower bit for bit its dequantized F32 tower, which ggml-metal's `kernel_mul_mm_q8_0_f32` computes too (it never quantizes the activation, the CPU does), not held to libmtmd's CPU Q8_0 golden ("Q8_0 and BF16 mmprojs as landed"); the same against frink's CPU encoder, which matches libmtmd bit for bit. Against libmtmd's own Metal run on tensor units, as it runs by default, six images of the F32 Qwen2-VL, Qwen2.5-VL and Qwen3-VL towers are max 1.5e-2 to 7.3e-2 off, where libmtmd's Metal is 1.7e-2 to 0.13 from its CPU. Through the text tower the step 4b goldens keep libmtmd's tokens, worst logit 2.0e-2 |
| MiniCPM-V's resampler positions on Metal (`frink_models::mmproj::minicpmv`, #407) | `ggml_sin` and `ggml_cos` over `pos * omega` run on the backend, so on the GPU with Metal's `sin` and `cos`; on the CPU they are libm's `sinf` and `cosf` | computed on the host for both backends, with libm's, and uploaded | the CPU embeddings are libmtmd's bit for bit on an M5 Max; Metal's difference is the encoder's own (docs/plans/multimodal.md, "Step 7 as landed: MiniCPM-V"). Not measured against libmtmd's own Metal run |
| Image decoding (`frink_models::mmproj::image`, #407) | `mtmd_helper_bitmap_init_from_buf` decodes with Wuffs' drop-in for `stbi_load_from_memory`: a JPEG whose entropy-coded data is corrupt is decoded anyway, to whatever its damaged blocks give; a progressive JPEG whose scans leave AC bits unsent gets libjpeg-turbo's block smoothing | `zune-jpeg` in strict mode: a corrupt entropy stream is refused (rarely it decodes to other bytes); no block smoothing | every committed fixture (21 files: PNG in every colour type and depth, Adam7, palettes and tRNS keys; JPEG baseline 4:4:4, 4:2:2, 4:2:0, progressive, greyscale, restart markers) gives Wuffs' bytes exactly (`tests/image_decode.rs`), and so did 60 more `cjpeg` files at qualities 100 to 30 in every sampling factor libjpeg-turbo writes (2x2, 2x1, 1x2, 4x1, 1x4, 4x2, 1x1), baseline and progressive, RGB-model, float DCT and smoothed, on an M5 Max through both `zune-jpeg`'s NEON and scalar paths (its AVX2 path is CI's). Of 12 single-bit flips in JPEG entropy data, 5 decoded to Wuffs' bytes, 2 were refused by both, 4 Wuffs decoded and frink refused, and 1 both decoded to different bytes; 6 flips in a PNG gave Wuffs' bytes (both ignore checksums); files cut short are refused by both, but for a PNG cut inside its IEND chunk, which both decode alike. Block smoothing only acts on a progressive file whose scans never complete; `cjpeg`'s never do that, and it is not measured |
| A row of logits that holds a NaN or +infinity, or nothing finite (`frink_models::sampling::usable_row`) | the sampler draws from it and generation goes on | the request ends with an error that names the position, the token and the backend, a refusal in the sense of ADR 0002. -infinity is a score like any other. A drafter's row is held to the same, and the vector or score of an embedding model to being finite throughout | no answer where llama.cpp gives tokens that mean nothing. `mamba_tiny` on Metal without tensor units, at 40 tokens, is the known case (#1205, #1206) |
| Ties among the last blocks of MiniMax-M3 (`minimax-m3`) | each of the last `indexer.local_blocks` blocks scores 1e30, which absorbs its own score, and `ggml_top_k` leaves their order to `std::partial_sort`, or on Metal to its sort kernels. One token gathers its rows in that order | the lower block first | the order of a sum, never which blocks are read: a file whose `indexer.top_k` is below `local_blocks`, where it would be, is refused by name. The op-level test that takes both orders finds 1.8e-7 between them (`mla_dsa/grouped_tests.rs`, #1212) |
| Ties in the DSA lightning indexer's top-k (`glm-dsa`, `glm-loop`, `deepseek32`, `dots3note`, `mistral-large4`, `deepseek4`, `deepseek41`, whose candidate runs are chosen the same way, `hy_v4`, `hy_v4_flash`, `nemochonk`, `qwen4exp` and `glm5-next`, which rank blocks) | on the CPU `ggml_top_k` orders tied scores as `std::partial_sort` leaves them, which the C++ standard does not specify | keeps the lower position. On Metal there is no deviation in the order: ggml-metal sorts up to 128 columns, which leaves equal scores in an order of its own, and keeps the lower of more, and Frink follows both (`frink_quant::tie_order::Columns`, #1220). Only rankings of blocks have so few columns: those of `qwen4exp`, `glm5-next` and `hy_v4_flash`, and `deepseek41`'s candidate runs. Positions and compressed rows are ranked over 256 cells at least | a key every indexer head scores below zero scores exactly 0. On a two-head synthetic fixture such a tie fell on the top-k boundary at position 20 and the engines kept different keys (that step's logits moved 3.7); the checked fixtures use eight heads, where no tie reaches the boundary (#660). On `deepseek4_q8_tiny` with an f16 cache the first such tie falls at position 200 of a 290-step decode (3.2e-2 nats at that step); with llama.cpp's choice made there, every step is KL 0. `deepseek4_tiny` has one at step 8 from 80 tokens (1.3e-2 nats at worst) and three from 137 (2.0e-2). `deepseek41`'s first fixture, with eight heads, tied among the candidate runs (logits moved 14); the checked one has sixteen heads of both signs, and none of its 2282 choices ties at the cut. `hy_v4`'s first fixture had two heads, and 120 of 452 choices from 230 tokens tied at the cut (logits moved 18); the checked one has sixteen and none. A cut nearer than a rounding is as good as a tie: on one of 40 prompts of 48 tokens `hy_v4_tiny`'s second indexer has two positions 2e-5 to 1e-4 of their score apart at the last token, and which one is kept, and with it an answer 5.4 away, depends on the batch size and the GPU. libllama's own Metal is 5.34 from itself on that prompt, one batch against sevens; on a prompt of four `<unk>` its CPU and its Metal end a 12-token answer with different tokens, and Frink's CPU and Metal do as they do; `near_tie` in the tests' `common/index_choice.rs` says what counts as such a cut. The `nemochonk` fixtures use sixteen heads for the same reason: with four, the first tie fell at position 21. A tie need not be at 0: on `nemochonk_mxfp4_tiny` a 230-token prompt that repeats every 45 tokens gives two positions the same key, and over an f16 cache 61 of its 878 choices in four steps tie at the cut; the first token is 5.2e-3 nats off and the worst of 32 steps 2.0e-2. Four random prompts of 60 to 230 tokens never tie. The real Nano file (4 indexer heads, top-k 2048) ties at 0 on a 2,786-token prompt: in one of its eight attention blocks, 152 of 738 choosing rows, up to 162 positions chosen otherwise, for 1.1e-4 nats on the first token and 7.9e-4 at worst over 8 steps; with libc++'s `std::partial_sort` order in a scratch build every step is KL 0 (#885) |
| Equal scores at the cut of a router's experts, on the CPU (`frink_quant::tie_order`, #1193) | `ggml_compute_forward_argsort_f32` is a `std::sort` that compares the values alone, so the C++ library decides which equal score comes first. libc++ keeps index order up to 23 experts and not from 24 (run on macOS, through ggml's CPU); libstdc++ up to 16 (read in GCC 13.2's `stl_algo.h`, not run) | the lowest index, at any number of experts: Frink's own rule, not a library's sort. On Metal there is no deviation where ggml-metal sorts: where it fuses the router (`ggml_metal_fusion_check_topk_moe`) it takes the lowest index, where it does not, the order of its argsort, and Frink follows both. On a GPU without simdgroup reduction (`has_simdgroup_reduction`, as GitHub's virtual Mac GPU) libllama computes the router, sort included, on its CPU, and Frink keeps the GPU's order | `tie_order/ggml_metal.txt` holds 104 rows sorted by ggml-metal itself. Of the fixtures' CPU goldens only the three SmallThinker ones have equal scores at the cut, and they have 6 experts, where both libraries keep index order |
| One golden for every host | libllama's own answers differ by host where an int8 step amplifies a kernel's summation order: on the usual 6-token prompt, `nemochonk_mxfp4_tiny`'s x86 and arm64 decodes agree to 4.8e-7 for three steps, part by 0.12 at step 3 and choose another token at step 16 | each host's own kernels, so frink follows the libllama beside it | on that prompt frink equals an x86 AVX2 build of the pin bit for bit over all 32 steps (both under emulation). `tools/oracle/parity.py` compares the prompt with the host's own libllama; the golden is taken on one of the 153 in 200 random prompts where the two hosts agree over 32 steps (#885). The NVFP4 fixtures choose their weights instead: on 82 of 102 random routed files frink's NEON and x86 bodies, run on one host, part by 1e-6 to 9e-4 in KL, because an activation lies within a last bit of a Q8_0 rounding tie (#1093). `raon1_q8_tiny` chooses its weights and its golden's prompt, by libllama's answers alone (#901, #1159). That a last bit of every weight moves nothing does not show that two hosts agree: on a prompt of `hy_v4_flash_engram_q8_tiny` it moved no bit in 64 copies, and libllama's x86 and arm64 answers part by 6.6e-2 at step 27. Moved by up to 2, 4 and 8 last bits a weight, 3, 21 and 38 of 64 copies show it. None of the 196 further prompts on the list passes at 8 or at 4, so its golden is on the first that passes at 2, and with ggml's generic kernels too. Both checks are stand-ins: x86's own answer, from CI's oracle, is what counts (#1159) |
| BF16, F16 and Q8_0 `tinyBLAS` on an ARM host with i8mm or SVE | never: `ggml-cpu.c` undefines `GGML_USE_LLAMAFILE` in such a build, so these products are `vec_dot`s or repacked kernels | the default Apple build's choice on every ARM host (`ggml_q8_0_mul_mat::takes_sgemm`, the vision tower's `HalfTinyBlas`), which is what CI's oracle runs. F32 products follow the host (`ggml_f32::takes_sgemm`, #918), and no ARM build has a BF16 arm | not measured |
| `ggml_soft_max` and `ggml_vec_dot_f32` on AVX-512 and SVE, `ggml_norm` on AVX-512 | sixteen lanes, or the SVE vector length, with the last scores under a predicate; `ggml_norm`'s variance in sixteen lanes with AVX512F and AVX512DQ (its ARM form is NEON on SVE builds too) | the AVX2 and NEON forms (`ggml_f32::SoftMaxBody`) | not measured: no build here has either |
| CPU dense FFN of a 2 or 3 token prefill, and every FFN of a continuous batch or verify block | one batch product from 2 rows, so `tinyBLAS` for an F32 weight where it fits and the repacked GEMM for a K-quant from 4 rows | row by row (`dense_ffn_batch`'s floor of 4, `BatchedFfnKernels::PerRow`), so the one-column kernels | not measured. The floors are speed choices, so changing them needs a benchmark (#928) |
| `deepseek41`'s indexer scores over an f32 cache (`--ctk f32`) | with flash attention off, separate `mul_mat`, `relu` and `ggml_sum_rows` nodes | the fused `ggml_lightning_indexer` fold, which llama.cpp runs over its default f16 cache | the f32-cache goldens, which take the unfused nodes, match bit for bit over 32 steps on an M5 Max, so no selection there depended on it |
