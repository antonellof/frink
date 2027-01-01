//! frink-metal: Apple Silicon GPU capability detection (always
//! compiled, always tested) plus an optional, feature-gated Metal
//! compute execution path.
//!
//! Build without any GPU support (the default): `cargo build -p frink-metal`.
//! Build with the Metal scaffolding included (macOS only):
//! `cargo build -p frink-metal --features metal`.
//!
//! Unlike `frink-cuda`'s CUDA path (which had to be verified against
//! rented hardware since this development machine has no NVIDIA GPU),
//! the `metal` feature's kernels have been run directly on the real
//! Apple Silicon GPU this project is developed on -- see `gpu.rs`'s
//! module docs for exactly what's been verified and against what.

#![warn(clippy::undocumented_unsafe_blocks)]

pub mod capability;

/// The gate of a residual stream by how well an n-gram's key matches it:
/// the sigmoid of the match's signed root. `at_zero` is the sign of a match
/// of exactly 0, which `qwen4exp.cpp` has as 0 and Engram as 1.
#[cfg(feature = "metal")]
macro_rules! signed_root_gate_msl {
    () => {
        r#"
static inline float signed_root_gate(float s, float at_zero) {
    const float sign = s > 0.0f ? 1.0f : s < 0.0f ? -1.0f : at_zero;
    return 1.0f / (1.0f + exp(-(sign * sqrt(max(fabs(s), 1e-6f)))));
}
"#
    };
}

/// A product that upstream has in a kernel of its own, so that it is rounded
/// before the sum or the product it goes into. Written in one expression the
/// compiler contracts it to one rounding, and the GEMMs, which round their rows
/// to half, can make 2^-11 of that last bit. Where upstream has both in one
/// kernel, it contracts them too: leave those as they are.
#[cfg(feature = "metal")]
macro_rules! rounded_msl {
    () => {
        r#"
static inline float rounded(float a, float b) {
    #pragma clang fp reassociate(off) contract(off)
    return a * b;
}

// A sum that is an ADD of its own: fast math takes `a + (b + c)` as
// `(a + b) + c` where the order is free, and a sum with this pragma is not.
static inline float added(float a, float b) {
    #pragma clang fp reassociate(off) contract(off)
    return a + b;
}

static inline float4 rounded(float4 a, float4 b) {
    #pragma clang fp reassociate(off) contract(off)
    return a * b;
}

static inline float4 added(float4 a, float4 b) {
    #pragma clang fp reassociate(off) contract(off)
    return a + b;
}
"#
    };
}

/// What a softmax divides by, and a row's sum, in the order of the kernel
/// ggml-metal has for a row of `n`: one by one in a single thread up to 8,
/// by fours over the lanes, or by one over them. `lane` is the simdgroup's.
/// Upstream takes more simdgroups for a row above 32 fours (or ones), and its
/// order is then another. After `rounded_msl!`, which it uses.
#[cfg(feature = "metal")]
macro_rules! row_order_msl {
    () => {
        r#"
// A term before the division. The kernel of short rows keeps `x * scale`, and
// the two others contract it with the difference.
static inline float softmax_term(float x, float scale, float most, uint n) {
    return n <= 8u ? exp(added(rounded(x, scale), -most)) : exp(x * scale - most);
}

// The sum of a row's terms.
template <typename Row>
static inline float softmax_sum(Row row, uint n, float scale, float most, uint lane) {
    float all = 0.0f;
    if (n <= 8u) {
        for (uint i = 0u; i < n; ++i) all += softmax_term(row[i], scale, most, n);
        return all;
    }
    if (n % 4u == 0u) {
        float4 by4 = 0.0f;
        for (uint i = lane; i < n / 4u; i += 32u) {
            by4 += exp(float4(row[4u * i], row[4u * i + 1u], row[4u * i + 2u], row[4u * i + 3u]) * scale - most);
        }
        return simd_sum(by4[0] + by4[1] + by4[2] + by4[3]);
    }
    for (uint i = lane; i < n; i += 32u) all += softmax_term(row[i], scale, most, n);
    return simd_sum(all);
}

// SUM_ROWS: its fours are added up after the lanes.
template <typename Row>
static inline float row_sum(Row row, uint n, uint lane) {
    float all = 0.0f;
    if (n <= 8u) {
        for (uint i = 0u; i < n; ++i) all += row[i];
        return all;
    }
    if (n % 4u == 0u) {
        float4 by4 = 0.0f;
        for (uint i = lane; i < n / 4u; i += 32u) {
            by4 += float4(row[4u * i], row[4u * i + 1u], row[4u * i + 2u], row[4u * i + 3u]);
        }
        by4 = simd_sum(by4);
        return by4[0] + by4[1] + by4[2] + by4[3];
    }
    for (uint i = lane; i < n; i += 32u) all += row[i];
    return simd_sum(all);
}
"#
    };
}

/// The end of `kernel_sum_rows_impl` (reduce.metal) for a row over several
/// simdgroups, which [`crate::bind::each_summed_row`] gives the threads: the sum of
/// every thread's own.
#[cfg(feature = "metal")]
macro_rules! sum_across_msl {
    () => {
        r#"
static float sum_across(
    float4 own,
    threadgroup float4* shared,
    ushort sgitg,
    ushort tiisg
) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) shared[tiisg] = 0.0f;
    own = simd_sum(own);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) shared[sgitg] = own;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    own = simd_sum(shared[tiisg]);
    return own.x + own.y + own.z + own.w;
}
"#
    };
}

/// `gelu_erf` as `OP_UNARY_NUM_GELU_ERF` has it (unary.metal at the pin),
/// over `erf_approx` (common.h): Abramowitz and Stegun 7.1.26, within
/// 1.5e-7 of erf.
#[cfg(feature = "metal")]
macro_rules! gelu_erf_msl {
    () => {
        r#"
static inline float erf_approx(float x) {
    const float s = sign(x);
    x = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * x);
    const float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
        - 0.284496736f) * t + 0.254829592f) * t * exp(-x * x);
    return s * y;
}

static inline float gelu_erf(float x) {
    return 0.5f * x * (1.0f + erf_approx(0.70710678118654752440084436210484f * x));
}
"#
    };
}

#[cfg(feature = "metal")]
pub mod gpu;

/// PrismML's folded Hadamard rotation as a device kernel.
#[cfg(feature = "metal")]
pub mod hadamard;

/// The blocks of positions a sparse attention keeps, scored and chosen.
#[cfg(feature = "metal")]
mod block_index;
#[cfg(feature = "metal")]
mod choice_trace;

/// A block's key, pooled from its positions' rows.
#[cfg(feature = "metal")]
mod block_pool;

/// One matrix a head over a batch.
#[cfg(feature = "metal")]
mod by_head;

/// Rows a sequence adds to batch by batch.
#[cfg(feature = "metal")]
mod row_store;

/// The hyper-connected residual streams of DeepSeek-V4 and GLM-5.3-Flash.
#[cfg(feature = "metal")]
mod streams;

/// Copies between host slices and buffers, and what binding an argument
/// may assume.
#[cfg(feature = "metal")]
mod host_copy;

/// The gated delta-net recurrence as a device kernel.
#[cfg(feature = "metal")]
pub mod gdn;

/// The gated delta-net recurrence a CHUNK of rows at a time, which is
/// what makes it worth putting on the device at all.
#[cfg(feature = "metal")]
pub mod gdn_chunk;

/// The HEAD of a recurrent layer -- convolution, l2 norms, gates --
/// which is what the host still does between the QKV projection and
/// the recurrence, and so what keeps a layer from being one submission.
#[cfg(feature = "metal")]
pub mod gdn_head;

/// A recurrent layer's whole branch in ONE command buffer: the head,
/// the recurrence, the gated norm and the output projection.
#[cfg(feature = "metal")]
pub mod gdn_branch;

/// A run of recurrent PREFILL layers in one command buffer: the batch
/// twin of `gdn_branch`, GEMMs and the chunked recurrence.
#[cfg(feature = "metal")]
pub mod gdn_prefill;

/// An attention layer whole inside that run, against the sequence's
/// device KV mirror (#540).
#[cfg(feature = "metal")]
pub mod gdn_prefill_attn;

/// An attention layer whole inside a DECODE run, so a hybrid token
/// waits once (#540).
#[cfg(feature = "metal")]
pub mod gdn_decode_attn;

/// The routed experts of a hybrid's MoE layer inside that run (#540).
#[cfg(feature = "metal")]
pub mod gdn_moe;

/// Shared-storage buffers reused across launches, because allocating
/// them per launch is host time the GPU ledger cannot see.
#[cfg(feature = "metal")]
pub(crate) mod scratch_pool;

/// PrismML's PTQ1_0 trit format on Metal (`ternary::PTQ1_0Dequant`).
pub mod ternary;

/// `Q2_K` on Metal: the matvec and the GEMM functor.
#[cfg(feature = "metal")]
pub mod q2_k;

/// `Q3_K` on Metal: the matvec and the GEMM functor.
#[cfg(feature = "metal")]
pub mod q3_k;

/// The kernel-vs-CPU-dequant check `q2_k` and `q3_k` share.
#[cfg(all(test, feature = "metal"))]
mod k_quant_check;

#[cfg(feature = "metal")]
mod argmax;

#[cfg(feature = "metal")]
pub mod attn;

/// IQ4_NL and MXFP4: the two 32-element codebook formats, one body.
#[cfg(feature = "metal")]
pub mod codebook4;

/// IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S and IQ1_M: one
/// `group` / `affine` pair per kind, every kernel generated from it.
#[cfg(feature = "metal")]
pub mod iq;

/// Q4_1, Q5_1, TQ1_0, Q1_0, Q2_0, TQ2_0 and NVFP4: the decode matvec built on
/// each kind's GEMM dequant functor.
#[cfg(feature = "metal")]
pub mod dq_mv;

/// The one table of kinds whose every entry point is generated.
#[cfg(feature = "metal")]
mod gen_kinds;

/// The IQ grid and sign tables as MSL, from `frink_quant::iq_tables`.
#[cfg(feature = "metal")]
mod iq_grids;

#[cfg(feature = "metal")]
mod moe_matmul;
/// The MoE id matvecs generated from a kind's decode matvec `_impl`.
#[cfg(feature = "metal")]
mod moe_mv_id;

/// The Q5_K, Q6_K and IQ4_XS decode matvecs, as `_impl` functions.
#[cfg(feature = "metal")]
mod k_quant_mv;

/// The KV wire format: dtypes, append and dequant kernels. Split from
/// `attn` so the store and the softmax are separate concepts.
#[cfg(feature = "metal")]
pub mod kv_wire;

#[cfg(feature = "metal")]
pub mod rope;

/// A batch's RoPE positions apart from its KV rows: a text run, or an
/// image's four M-RoPE streams per row (docs/plans/multimodal.md, step 6).
#[cfg(feature = "metal")]
pub mod rope_positions;

#[cfg(feature = "metal")]
mod fa_vec_decode;

#[cfg(feature = "metal")]
pub mod decode_dense;

/// A vision encoder's ops on the device, one command buffer until the
/// host reads (docs/plans/multimodal.md, step 6b).
#[cfg(feature = "metal")]
pub mod vision;

/// LFM2's short convolution, a token mixer the dense decode stack runs
/// in place of attention on a conv layer.
#[cfg(feature = "metal")]
pub mod shortconv;

/// Joining a block beside attention to it, one weight a channel.
#[cfg(feature = "metal")]
mod beside_attention;

/// The factors of a layer's residual adds.
#[cfg(feature = "metal")]
pub mod residual;

/// Quark's value residual, which carries layer 0's values through a launch.
#[cfg(feature = "metal")]
pub mod value_anchor;

/// The Mamba selective scan over a prompt's rows, both generations.
#[cfg(feature = "metal")]
pub mod ssm_scan;

/// The Mamba-1 and Mamba-2 blocks over any number of rows: a token
/// mixer of the dense decode stack, and a prefill run's layers.
#[cfg(feature = "metal")]
pub mod ssm_decode;

/// A prefill run: consecutive layers of every kind in one command
/// buffer.
#[cfg(feature = "metal")]
pub mod prefill_run;

/// The Mamba and short-conv layers of a prefill run (`prefill_run`).
#[cfg(feature = "metal")]
pub mod ssm_prefill;

/// Gemma-4's per-layer embeddings, encoded into the dense stacks.
#[cfg(feature = "metal")]
pub mod ple;

/// Gemma 3n's residual streams, encoded into the dense stacks.
#[cfg(feature = "metal")]
pub mod altup;

#[cfg(feature = "metal")]
pub mod resident_act;
#[cfg(feature = "metal")]
mod score_order;

#[cfg(feature = "metal")]
mod resident_cache;

/// One Shared buffer holding a pool of routed-expert slots, aliased by
/// the weight cache so unified memory holds each streamed expert once.
#[cfg(feature = "metal")]
pub mod expert_slab;

/// The byte ranges of a mapped checkpoint wrapped in no-copy buffers:
/// what the GPU reads, without the experts a store streams.
#[cfg(feature = "metal")]
pub mod weight_mmap;

#[cfg(feature = "metal")]
pub mod greedy_fold;

#[cfg(feature = "metal")]
mod dispatch;

#[cfg(feature = "metal")]
mod tensor_mm;

/// ggml-metal's few-row matmul and the rule for which matmul kernel a
/// batch of rows takes.
#[cfg(feature = "metal")]
pub mod few_row;

#[cfg(feature = "metal")]
mod act_plane;

/// Prefill flash attention through the Metal 4 tensor API (M5).
#[cfg(feature = "metal")]
mod fa_tensor;

#[cfg(all(test, feature = "metal"))]
mod attn_mask_tests;
#[cfg(all(test, feature = "metal"))]
mod failed_launch_tests;

#[cfg(feature = "metal")]
mod mem_ranges;

#[cfg(feature = "metal")]
pub(crate) mod timing;

#[cfg(feature = "metal")]
pub(crate) mod kernel_timing;

#[cfg(all(test, feature = "metal"))]
mod kernel_bench;

#[cfg(feature = "metal")]
mod moe_ids;

/// gpt-oss's routed FFN additions (router and expert biases, the
/// clamped SwiGLU), encoded by the MoE decode and prefill stacks.
#[cfg(feature = "metal")]
pub mod moe_oai;

/// Routed-expert ids rewritten to the slab slots of a streamed layer,
/// so the packed MoE kernels read a store's slot slab as their plane.
#[cfg(feature = "metal")]
pub mod moe_slot_map;
#[cfg(feature = "metal")]
pub mod routed_log;

/// Inkling 2's decode step whole on the device: its K/V and conv state
/// resident, one command buffer and one wait a token (#746).
#[cfg(feature = "metal")]
pub mod inkling;

/// Qwen4 whole on the device: its streams, both recurrences, the sparse
/// attention and the n-gram convolution in one command buffer and one
/// wait a batch (#1086).
#[cfg(feature = "metal")]
pub mod qwen4exp;

/// Kimi's delta attention, one layer of a batch at a time.
#[cfg(feature = "metal")]
pub mod delta_attn;

/// GLM-5.3-Flash whole on the device: the residual streams, the delta
/// attention and the latent attention over chosen blocks in one command
/// buffer and one wait a batch (#1100).
#[cfg(feature = "metal")]
pub mod glm5_next;

#[cfg(all(test, feature = "metal"))]
mod error_bound;
/// Latent attention with a lightning indexer, one layer of a batch at a
/// time: GLM-5.3-Flash's and GLM-5.2's.
#[cfg(feature = "metal")]
pub mod latent_attn;
/// Metis 1.6 whole in one command buffer a batch.
#[cfg(feature = "metal")]
pub mod metis16;
/// RWKV-7 whole in one command buffer a batch.
#[cfg(feature = "metal")]
pub mod rwkv7;
/// ZAYA1 whole in one command buffer a batch.
#[cfg(feature = "metal")]
pub mod zaya1;

/// Grouped-query attention whose K/V heads each choose the blocks they read,
/// one layer of a batch at a time: MiniMax-M3's.
#[cfg(feature = "metal")]
pub mod grouped_attn;

/// A model that is latent attention with an indexer under plain residual
/// blocks (GLM-5.2), whole on the device in one command buffer and one
/// wait a batch.
#[cfg(feature = "metal")]
pub mod mla_dsa;

/// DeepSeek-V4 on the device: the residual streams, the attention over a
/// window and compressed blocks of the history, and the routed experts
/// (#1110).
#[cfg(feature = "metal")]
pub mod deepseek4;

#[cfg(feature = "metal")]
#[doc(hidden)]
pub use choice_trace::{traced, Choice};
#[cfg(feature = "metal")]
#[doc(hidden)]
pub use gpu::f32_tiles::tiles_as_f32;
/// For tests that hold a GEMM's rounding to libllama's: whether this
/// process multiplies on the GPU's tensor units, whose rounding is another.
#[cfg(feature = "metal")]
#[doc(hidden)]
pub fn gemm_on_tensor_units() -> bool {
    tensor_mm::has_tensor()
}

/// For tests that hold Frink to libllama's own Metal: whether ggml-metal
/// multiplies on this GPU at all.
#[cfg(feature = "metal")]
#[doc(hidden)]
pub fn ggml_multiplies_here() -> bool {
    tensor_mm::ggml_multiplies_here()
}

#[cfg(feature = "metal")]
pub use tensor_mm::has_bfloat;

/// Argument binding for the model runs' own kernels.
#[cfg(feature = "metal")]
mod bind;

#[cfg(all(test, feature = "metal"))]
mod msl_tests;

#[cfg(feature = "metal")]
pub use dispatch::{
    metal_encode_stats, metal_encode_stats_reset, metal_waits, metal_waits_on_this_thread,
    take_attention_ran, EncodeStats,
};

#[cfg(feature = "metal")]
mod copy_cols;
#[cfg(feature = "metal")]
pub mod elem;
/// The n-gram memory of Hy4 Flash.
#[cfg(feature = "metal")]
pub mod engram;
#[cfg(feature = "metal")]
pub mod glu;
#[cfg(feature = "metal")]
mod head_gain;
#[cfg(feature = "metal")]
mod head_gate;
#[cfg(feature = "metal")]
mod index_rotation;

#[cfg(feature = "metal")]
pub mod norm;

#[cfg(feature = "metal")]
pub mod embd;

/// Which kinds [`embd`] gathers, compiled on every build.
pub mod embd_kinds;

pub use capability::MetalProfile;
