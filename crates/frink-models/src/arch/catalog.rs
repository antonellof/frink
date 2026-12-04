//! The architecture catalog (`crate::arch`), in registration order: the
//! Norm-RoPE group here, the no-RoPE and NEOX groups in
//! `catalog_neox`, the dedicated, hybrid and deferred rows in
//! `catalog_dedicated`. One `Vec`, filled by the three in order.

use super::triage::{NEOX_ROPE_TRIAGED, NORM_ROPE_TRIAGED};
use super::{ArchPath, ArchProfile, ArchScope, DecoderFamily, MemoryKind, QkNormStyle};
use crate::config::RopeLayout;

/// Full inventory keyed by GGUF `general.architecture` string.
/// Kept in sync with `.scratch/llama.cpp/src/llama-arch.cpp` `LLM_ARCH_NAMES`.
pub fn architecture_catalog() -> &'static [ArchProfile] {
    use std::sync::OnceLock;

    static CAT: OnceLock<Vec<ArchProfile>> = OnceLock::new();
    CAT.get_or_init(|| {
        let mut v = Vec::with_capacity(160);
        norm_rope(&mut v);
        super::catalog_neox::no_rope_and_neox(&mut v);
        super::catalog_dedicated::dedicated_and_deferred(&mut v);
        v
    })
    .as_slice()
}

pub(super) fn prof(
    name: &'static str,
    scope: ArchScope,
    fam: DecoderFamily,
    mem: MemoryKind,
    rope: RopeLayout,
    path: ArchPath,
    qk: QkNormStyle,
) -> ArchProfile {
    ArchProfile {
        gguf_name: name,
        scope,
        family: fam,
        memory: mem,
        rope,
        path,
        qk_norm: qk,
        triage: None,
    }
}

pub(super) fn gqa_norm(name: &'static str) -> ArchProfile {
    prof(
        name,
        ArchScope::TextGeneration,
        DecoderFamily::StandardGqa,
        MemoryKind::KvGqa,
        RopeLayout::Norm,
        ArchPath::GenericGqa {
            rope: RopeLayout::Norm,
        },
        QkNormStyle::WholeVector,
    )
}

pub(super) fn gqa_neox(name: &'static str) -> ArchProfile {
    prof(
        name,
        ArchScope::TextGeneration,
        DecoderFamily::StandardGqa,
        MemoryKind::KvGqa,
        RopeLayout::Neox,
        ArchPath::GenericGqa {
            rope: RopeLayout::Neox,
        },
        QkNormStyle::WholeVector,
    )
}

pub(super) fn dedicated(name: &'static str, reason: &'static str) -> ArchProfile {
    prof(
        name,
        ArchScope::TextGeneration,
        DecoderFamily::Dedicated,
        MemoryKind::KvGqa,
        RopeLayout::Norm,
        ArchPath::DedicatedOnly { reason },
        QkNormStyle::WholeVector,
    )
}

pub(super) fn deferred_scope(
    name: &'static str,
    scope: ArchScope,
    reason: &'static str,
) -> ArchProfile {
    prof(
        name,
        scope,
        DecoderFamily::StandardGqa,
        MemoryKind::None,
        RopeLayout::Neox,
        ArchPath::Deferred { reason },
        QkNormStyle::WholeVector,
    )
}

/// The generic Norm-RoPE group, audited and triaged.
pub(super) fn norm_rope(v: &mut Vec<ArchProfile>) {
    use crate::config::RopeLayout::*;
    use ArchScope::*;
    use QkNormStyle::*;

    // --- Verified / standard GQA (Norm RoPE) ---
    //
    // `llama` is the only untriaged name left in this group: it is
    // audited, so it runs and needs no verdict. Every other
    // Norm-RoPE row moved into `NORM_ROPE_TRIAGED` below when it was
    // read against llama.cpp's graph.
    v.push(gqa_norm("llama"));
    // `llama-embed` is NOT here, though its decoder BODY is
    // `llama`'s (`models.h:175-182`: same hparams loader, same
    // tensor loader). Its graph is `graph<true>`
    // (`llama-embed.cpp:3-5`), which skips the output head
    // (`llama.cpp:238-244`, no `t_logits`) and attends through
    // `build_attn_inp_no_cache`, whose mask follows
    // `attention.causal` -- false for the bidirectional checkpoint
    // the converter registers it for (`LlamaBidirectionalModel`,
    // `nvidia/llama-embed-nemotron-8b`; `conversion/base.py:1629`).
    // llama.cpp therefore computes no logits for it at all, and
    // generating from it computed something llama.cpp never does
    // (#421). It is an embedding model, deferred with the others
    // below until the embedding path serves it checked against
    // llama.cpp's `t_embd`.
    // Audited too, each by a libllama-golden fixture -- see
    // `AUDITED_GENERIC_GQA` for the arm each one needed and
    // `tests/one_match_arm_graphs.rs` for the evidence.
    for n in ["bailingmoe", "deepseek", "maincoder"] {
        v.push(gqa_norm(n));
    }
    // Were FIXTURE-AWAY in this group and now have the fixture:
    // `tests/fixture_away_graphs.rs`, same evidence standard.
    for n in ["baichuan", "ernie4_5", "internlm2", "xverse"] {
        v.push(gqa_norm(n));
    }
    // `ernie4_5-moe` was ONE MATCH ARM in `NORM_ROPE_TRIAGED` and is
    // audited now: the step every real checkpoint carries has a
    // libllama-golden fixture (`tests/one_match_arm_graphs.rs`) and
    // any other step is refused by name (`crate::moe_interleave`).
    v.push(gqa_norm("ernie4_5-moe"));
    // `chatglm` was the LAST ONE MATCH ARM row anywhere in this
    // file. Its arm -- the fused `attn_qkv.bias` -- landed in
    // `crate::qkv_fused` and has a libllama-golden fixture
    // (`tests/one_match_arm_graphs.rs`), so the class is empty now.
    v.push(gqa_norm("chatglm"));
    // `nanbeige` was NEW CODE in `NORM_ROPE_TRIAGED` on the layer
    // loop (`nanbeige.cpp:19-31`), audited now on
    // `crate::layer_loops` (`tests/layer_loop_graphs.rs`). NORM RoPE:
    // its converter is `LlamaModel` (`conversion/nanbeige.py:8`) and
    // `LLM_ARCH_NANBEIGE` sits in the NORM group, which
    // `tests/rope_layout.rs` pins.
    v.push(gqa_norm("nanbeige"));
    // The Granite family. All three were NEW CODE in
    // `NORM_ROPE_TRIAGED` on the four scalar multipliers, which
    // `crate::scalar_multipliers` now implements once for all of
    // them (`tests/granite_family_graphs.rs`). `granite-moe` is a
    // frink-only alias -- `llama-arch.cpp:101` spells it
    // `granitemoe` -- and is here rather than anywhere else so it
    // cannot be given a different path from the row it aliases.
    for n in ["granite", "granitemoe", "granite-moe"] {
        v.push(gqa_norm(n));
    }
    // `graniteswitch` was NEW CODE in `NORM_ROPE_TRIAGED` on its
    // per-token adapter selection, and is audited now
    // (`crate::models::granite_switch`, `crate::adapter_switch`). NORM
    // RoPE: `llama-model.cpp`'s GRANITE_SWITCH row, which
    // `tests/rope_layout.rs` pins; plain KV with one router layer past
    // the last block.
    v.push(gqa_norm("graniteswitch"));
    // Granite 4.0 (`granitehybrid`; `granite-hybrid` is the frink
    // alias every Granite row carries). `granite-hybrid.cpp` is the
    // Granite graph with a Mamba-2 block where `head_count_kv` is 0
    // (`crate::mamba2`, `AttnShape::Mamba2`), and its converter
    // writes `rope.scaling.finetuned = false` for every export with
    // a Mamba layer, so the attention layers rotate NOTHING
    // (`crate::rope_finetuned`, `RopeLayers::Never`). Audited on
    // tests/granite_hybrid_graphs.rs.
    for n in ["granitehybrid", "granite-hybrid"] {
        v.push(prof(
            n,
            TextGeneration,
            DecoderFamily::Hybrid,
            MemoryKind::Hybrid,
            Norm,
            ArchPath::GenericGqa { rope: Norm },
            WholeVector,
        ));
    }
    // Nemotron-H (`nemotron_h`: Nemotron-H 8B / 47B / 56B, Nemotron-3
    // Nano dense). One block per layer -- Mamba-2, attention or an
    // ungated ReLU-squared FFN -- under ONE `attn_norm` and one
    // residual add (`nemotron-h.cpp:143-158`; `layer_shapes::
    // BLOCK_WITHOUT_FFN_KEEPS_ITS_OUTPUT`, `ZeroKvLayer::
    // Mamba2UnlessFfn`, `crate::models::nemotron_h`). Its
    // attention never calls `ggml_rope_ext` (`:181-193`): the NEOX
    // group entry (llama-model.cpp:2671) is a filler and
    // `rope_layers` answers `Never`. Audited on
    // tests/nemotron_h_graphs.rs. `nemotron_h_moe` (Nemotron-3 Nano
    // 30B-A3B) is the same graph with a sigmoid MoE of UNGATED
    // ReLU-squared experts and an ungated shared expert on the FFN
    // layers (`:206-231`); its latent variant (`moe_latent_size`,
    // Nemotron-3 Super) is refused by name
    // (`unsupported_feature_keys`).
    for n in ["nemotron_h", "nemotron_h_moe"] {
        v.push(prof(
            n,
            TextGeneration,
            DecoderFamily::Hybrid,
            MemoryKind::Hybrid,
            Neox,
            ArchPath::GenericGqa { rope: Neox },
            WholeVector,
        ));
    }
    // Falcon-H1 (`falcon-h1`: 0.5B / 1.5B / 3B / 7B / 34B): attention
    // AND the Mamba-2 block on EVERY layer, in parallel on the same
    // `attn_norm` output, summed before the residual
    // (`falcon-h1.cpp:137-161`; `crate::mamba2::
    // parallel_with_attention`, `ModelConfig::parallel_ssm`). NEOX
    // RoPE (llama-model.cpp:2615). Audited on
    // tests/falcon_h1_graphs.rs.
    v.push(prof(
        "falcon-h1",
        TextGeneration,
        DecoderFamily::Hybrid,
        MemoryKind::Hybrid,
        Neox,
        ArchPath::GenericGqa { rope: Neox },
        WholeVector,
    ));
    // OLMo-1 was NEW CODE in `NORM_ROPE_TRIAGED` on its
    // non-parametric LayerNorm, which `crate::norm::NormOp` now
    // implements (`tests/olmo_graphs.rs`). NORM RoPE:
    // `llama_model_rope_type` puts LLM_ARCH_OLMO in the
    // consecutive-pairs group (llama-model.cpp:2585), which is also
    // why `conversion/olmo.py:33-36` permutes q_proj and k_proj the
    // way `LlamaModel` does. Its `olmo.attention.clamp_kqv` was
    // refused by name and is applied now (`crate::clamp_kqv`),
    // since `dbrx` needed the same clamp.
    v.push(gqa_norm("olmo"));
    // `smollm3` was refused OUTRIGHT, in the "No RoPE at all" group
    // below, and it was the only row there whose graph is the plain
    // pre-norm llama one. What it needed was a way to say WHICH
    // LAYERS ROTATE: `smollm3.cpp:5,69` skip `(il + 1) % 4 == 0`,
    // nine layers of a 36-layer SmolLM3-3B, with no GGUF key.
    // `crate::rope_layers` says it now, once, for the six
    // architectures llama.cpp gates per layer, and
    // `tests/no_rope_layer_graphs.rs` is the libllama-golden
    // evidence. NORM RoPE: llama-model.cpp puts LLM_ARCH_SMOLLM3 in
    // the consecutive-pairs group (:2600).
    v.push(gqa_norm("smollm3"));
    // `arcee` was NEW CODE in `NORM_ROPE_TRIAGED` on the ungated
    // ReLU-squared FFN, which `FfnActivation::ReluSqr` implements
    // (`tests/ungated_ffn_graphs.rs`). NORM RoPE: LLM_ARCH_ARCEE is
    // in the consecutive-pairs group (llama-model.cpp:2600).
    v.push(gqa_norm("arcee"));
    // `deci` was NEW CODE in `NORM_ROPE_TRIAGED` on per-layer
    // shapes, which `crate::layer_shapes` implements
    // (`tests/per_layer_shape_graphs.rs`). NORM RoPE: LLM_ARCH_DECI
    // is in the consecutive-pairs group (llama-model.cpp:2576).
    v.push(gqa_norm("deci"));
    // `mistral3` was NEW CODE in `NORM_ROPE_TRIAGED` on the
    // per-position attention temperature, which
    // `crate::attn_temperature` implements
    // (`tests/attn_temperature_graphs.rs`). NORM RoPE:
    // LLM_ARCH_MISTRAL3 is in the consecutive-pairs group
    // (llama-model.cpp:2604), which `tests/rope_layout.rs` pins.
    v.push(gqa_norm("mistral3"));
    // `arctic` was NEW CODE in `NORM_ROPE_TRIAGED` on the parallel
    // dense + MoE layer, audited now (`crate::parallel_dense_ffn`,
    // `RouterInput::NormedLayerInput`, tests/parallel_dense_ffn_graphs.rs).
    // NORM RoPE: llama-model.cpp:2588.
    v.push(gqa_norm("arctic"));
    // `glm4` was a `dedicated` refusal sent to the GLM-5.2 MLA loader;
    // audited now on the generic NORM path (tests/glm4_graphs.rs).
    // NORM RoPE: llama-model.cpp:2699 (M-RoPE files refused,
    // `crate::mrope`).
    v.push(gqa_norm("glm4"));
    // `orion` and `nemotron` were DedicatedOnly on their REQUIRED
    // LayerNorm biases; audited now on `NormOp::LayerNormBias`
    // (tests/biased_layer_norm_graphs.rs). NEOX RoPE:
    // llama-model.cpp:2653-2654.
    v.push(gqa_neox("orion"));
    v.push(gqa_neox("nemotron"));
    // The three whose LAST blocker was the projection biases
    // (`crate::proj_bias`, tests/proj_bias_graphs.rs). NEOX RoPE:
    // llama-model.cpp:2649 (starcoder2), :2652 (codeshell), :2662
    // (jais2).
    v.push(gqa_neox("starcoder2"));
    v.push(gqa_neox("codeshell"));
    v.push(gqa_neox("jais2"));
    // `stablelm` was DedicatedOnly on its REQUIRED LayerNorm biases;
    // audited now for the sequential shape, its parallel residual
    // (`crate::parallel_residual`) and per-head LayerNorm QK norm
    // (`crate::qk_layer_norm`) refused by name from fixtures libllama
    // runs (tests/stablelm_graphs.rs). NEOX RoPE: llama-model.cpp:2624.
    v.push(gqa_neox("stablelm"));
    // The parallel residual's two arms, each on a real graph
    // (`crate::parallel_residual`, tests/parallel_residual_graphs.rs):
    // `gptneox` (Pythia, GPT-NeoX-20B) under `use_parallel_residual`
    // with two norms, `plamo` (PLaMo-13B) with the one shared norm.
    // NEOX RoPE: llama-model.cpp:2651 (gptneox), :2639 (plamo).
    v.push(gqa_neox("gptneox"));
    v.push(gqa_neox("plamo"));
    // `command-r` (Command-R 35B, Aya-23): the shared-norm parallel
    // residual over the weighted LayerNorm WITHOUT a bias
    // (`WEIGHTED_LAYER_NORM`'s second caller) and a `logit_scale`
    // multiply (tests/command_r_graphs.rs). NORM RoPE:
    // llama-model.cpp:2582.
    v.push(gqa_norm("command-r"));
    // `falcon` (Falcon-7B / 40B / 180B): the shared-norm parallel
    // residual at 7B and the two-norm one at 40B, whose second norm
    // is `attn_norm_2` FOR ATTENTION (`norm_sites::
    // ATTN_NORM_2_FEEDS_ATTENTION`), over the biased LayerNorm, a
    // fused `attn_qkv` with no bias, the ungated GELU FFN
    // (tests/falcon_graphs.rs). NEOX RoPE: llama-model.cpp:2651.
    v.push(gqa_neox("falcon"));
    // `phi2` (Phi-2, Phi-1.5): the shared-norm parallel residual
    // over the biased LayerNorm, Q/K/V biases, `attn_output.bias`
    // and the FFN biases, the ungated GELU, and an `output.bias` on
    // the LM head (`proj_bias::output_presence`); partial NEOX
    // rotary (tests/phi2_graphs.rs). NEOX RoPE: llama-model.cpp:2636.
    v.push(gqa_neox("phi2"));
    // `cohere2` (Command-R7B, Command-A): `command-r`'s graph with a
    // REQUIRED window whose sliding layers alone are rotated
    // (`crate::rope_layers::RopeLayers::SlidingOnly`), the
    // `logit_scale` REQUIRED (tests/cohere2_graphs.rs). NORM RoPE:
    // llama-model.cpp:2583.
    v.push(gqa_norm("cohere2"));
    // `phimoe` (Phi-3.5-MoE): `phi3`'s graph on routed experts with
    // the biased RMSNorm (`BIASED_RMS_NORM`), `attn_output.bias`
    // and `output.bias` (`crate::proj_bias`), LongRoPE, its window
    // key dead metadata as `phi3`'s (tests/phimoe_graphs.rs). NEOX
    // RoPE: llama-model.cpp:2638.
    v.push(gqa_neox("phimoe"));
    // `gpt2` and `starcoder` (GPT-2, StarCoder / SantaCoder): one
    // graph, the `gptneox` sequential layer with a learned position
    // table added to the embeddings and NO rotation
    // (`crate::position_embd`, `rope_layers::RopeLayers::Never`;
    // tests/position_embd_graphs.rs). The layout here is a filler
    // nothing reads: `llama_model_rope_type` answers NONE for `gpt2`
    // and NORM for `starcoder`, and neither graph calls `ggml_rope`.
    v.push(gqa_norm("gpt2"));
    v.push(gqa_norm("starcoder"));
    // The ALiBi rows (`crate::alibi`; tests/alibi_graphs.rs): no
    // rotation, the bias added to every score. The layout is a
    // filler nothing reads. `refact` (Refact-1.6B): RMSNorm, split
    // Q/K/V, SwiGLU, multi-query, the literal 8. `bloom` (BLOOM):
    // the biased LayerNorm on the embeddings too
    // (`norm_sites::EMBEDDING_NORM_ARCHITECTURES`), fused `attn_qkv`
    // with bias, the required projection biases, the ungated GELU,
    // the literal 8. `mpt` (MPT-7B / 30B): the weighted LayerNorm
    // (its biases are all optional and MPT has none), fused
    // `attn_qkv`, optional projection biases, the ungated GELU,
    // `attention.max_alibi_bias` from the key with `clamp_kqv` and
    // an optional `position_embd`. `jais` (Jais-13B / 30B): the
    // biased LayerNorm, fused `attn_qkv` with bias, the required
    // projection biases INCLUDING `ffn_gate.bias`, SwiGLU, the key.
    v.push(gqa_norm("refact"));
    v.push(gqa_norm("bloom"));
    v.push(gqa_norm("mpt"));
    v.push(gqa_norm("jais"));
    // Same generic Norm-RoPE path, but READ against llama.cpp's own
    // graph -- see [`TriageClass`]. Each row below refuses with its
    // class and its blocker instead of the generic
    // "nobody has checked this" paragraph.
    for (n, class, blocker) in NORM_ROPE_TRIAGED {
        v.push(gqa_norm(n).triaged(*class, blocker));
    }
    for n in [
        "olmoe",
        "qwen2",
        "qwen2moe",
        // llama-model.cpp `llama_model_rope_type`: LLM_ARCH_OPENAI_MOE
        // falls in the `return LLAMA_ROPE_TYPE_NEOX` group, and a live
        // load of a gpt-oss GGUF prints `rope type = 2` (= NEOX).
        // frink had it on the interleaved (NORM) list, which rotates
        // the wrong pairs of every Q/K head.
        "gpt-oss",
        // Same audit, run over every arch at once against
        // `llama_model_rope_type`'s NEOX group
        // (llama-model.cpp:2613-2683). These 24 were on frink's
        // interleaved (NORM) list and reach the generic GQA decoder,
        // so every one of them rotated the wrong pairs of every Q/K
        // head and answered fluently and wrongly. Pinned by
        // `rope_layout_matches_llama_cpp` below; dots1 additionally
        // checked end-to-end against llama.cpp's own logits in
        // `tests/moe_routing_bias.rs`.
        "dots1",
        // Audited by libllama-golden fixtures in
        // `tests/one_match_arm_graphs.rs`: `hunyuan-moe` needed the
        // post-RoPE QK-norm order, `seed_oss` the gpt-oss pre-FFN
        // norm slot.
        "hunyuan-moe",
        "seed_oss",
        // `hunyuan-dense` was ONE MATCH ARM in `NEOX_ROPE_TRIAGED`
        // and is audited now: the NTK-alpha RoPE base rescale
        // (`crate::rope_ntk_alpha`) plus the post-RoPE QK-norm order
        // it shares with `hunyuan-moe`, both against libllama's own
        // logits.
        "hunyuan-dense",
        // Were FIXTURE-AWAY and now have the fixture
        // (`tests/fixture_away_graphs.rs`). EXAONE 3.x only:
        // `exaone4` and `exaone-moe` are different graphs and stay
        // in `NEOX_ROPE_TRIAGED` below. `bailingmoe2` is Ling-2.0
        // and is unrelated to the NORM-RoPE `bailingmoe` row above.
        "exaone",
        "bailingmoe2",
        "plamo3",
        // Were NEW CODE in `NEOX_ROPE_TRIAGED` and are audited now.
        // One residual topology, `crate::norm`, shared by both:
        // no pre-attention norm and no pre-FFN norm, each branch's
        // OUTPUT normed before its residual add. The evidence is
        // `tests/post_norm_only_graphs.rs`, one libllama-golden
        // fixture each. `olmo2` with a sliding window AND a RoPE
        // scaling (Olmo-3) and `exaone4` with 64 layers (the 32B)
        // are refused by name in `loader.rs` and are NOT covered by
        // these two rows.
        "olmo2",
        "exaone4",
        // Was NEW CODE in `NEOX_ROPE_TRIAGED` on ONE blocker: its
        // GLOBAL layers get no RoPE (`exaone-moe.cpp:136,155-161`).
        // That is the SAME RULE as `exaone4`'s -- :4 pins
        // `swa_type` to STANDARD, which makes `exaone4.cpp:116`'s
        // second disjunct false and the two predicates identical --
        // so both rows take one implementation,
        // `crate::rope_layers`, with a libllama-golden fixture each
        // in `tests/no_rope_layer_graphs.rs`. Everything else it
        // needed (leading dense, `exp_probs_b`, shared expert,
        // sigmoid gating from metadata, a per-head QK-norm) frink
        // already had, and its fixture carries all of it rather
        // than asserting so. The two things a REAL export carries
        // on top -- K-EXAONE's one NextN block inside `block_count`
        // (`exaone.py:132,146`) and the window pattern as a bool
        // ARRAY (`:84`) that `exaone-moe.cpp:7` never reads -- are
        // `crate::mtp_blocks` and `crate::swa_layers`, with a
        // fixture carrying both (`tests/window_array_graphs.rs`).
        "exaone-moe",
        // Was a `DedicatedOnly` bias refusal, not an unaudited row:
        // its only dropped bias was the FUSED `attn_qkv.bias`, which
        // `crate::qkv_fused` applies now. Qwen-1 only; qwen2 and
        // later store the split spelling and were already audited.
        "qwen",
        // Were NEW CODE in `NEOX_ROPE_TRIAGED` and are audited now,
        // each on seams that landed the day before: `dbrx` on the
        // weighted LayerNorm (`crate::norm`), the QKV clamp
        // (`crate::clamp_kqv`) and the `attn_output_norm` slot
        // (`crate::norm_sites`); `grok` on the defaults hook
        // (`scalar_multipliers::MultiplierDefaults::Grok`), the
        // scale-inside-softcap attention and the same `norm_sites`
        // table. NEOX RoPE: llama-model.cpp:2616-2617 put both in
        // the `n_rot/2`-offset group. `tests/dbrx_graphs.rs`,
        // `tests/grok_graphs.rs`.
        "dbrx",
        "grok",
        // Was NEW CODE in `NEOX_ROPE_TRIAGED` on per-layer shapes,
        // audited now with `deci` on `crate::layer_shapes`
        // (`tests/per_layer_shape_graphs.rs`). NEOX RoPE:
        // llama-model.cpp:2650.
        "openelm",
        // Were NEW CODE in `NEOX_ROPE_TRIAGED` on the gated
        // attention, audited now on `crate::attn_gate`
        // (`tests/gated_attention_graphs.rs`). NEOX RoPE:
        // llama-model.cpp:2676-2677.
        "afmoe",
        "laguna",
        // Was NEW CODE in `NEOX_ROPE_TRIAGED` on the sliding-window
        // ARRAY (`mellum.cpp:12-17`), audited now on
        // `crate::swa_layers` (`tests/window_array_graphs.rs`); its
        // window-with-YaRN half stays refused by name. NEOX RoPE:
        // llama-model.cpp:2682.
        "mellum",
        // Was NEW CODE in `NEOX_ROPE_TRIAGED` on xIELU's per-layer
        // parameter arrays, audited now on `crate::act_layers`
        // (`tests/per_layer_activation_graphs.rs`). NEOX RoPE:
        // llama-model.cpp:2671.
        "apertus",
        "step35",
        // Was ONE MATCH ARM in `NEOX_ROPE_TRIAGED` for one PR on
        // the per-head attention gate, audited now on
        // `crate::attn_gate` (`tests/gated_attention_graphs.rs`).
        // NEOX RoPE: `llama_model_rope_type` puts
        // LLM_ARCH_SPARK2_5 in the NEOX group, which
        // `tests/rope_layout.rs` pins.
        "spark2_5",
        // Was NEW CODE in `NEOX_ROPE_TRIAGED` on the router
        // operand (`smallthinker.cpp:111`), audited now on
        // `crate::router_input` (`tests/router_input_graphs.rs`).
        // NEOX RoPE: llama-model.cpp puts LLM_ARCH_SMALLTHINKER in
        // the `LLAMA_ROPE_TYPE_NEOX` group, which
        // `tests/rope_layout.rs` pins.
        "smallthinker",
        // Was NEW CODE in `NEOX_ROPE_TRIAGED` on the two norms
        // INSIDE the blocks (`bitnet.cpp:24,36`), audited now on
        // `crate::sub_norms` (`tests/sub_norm_graphs.rs`). NEOX
        // RoPE: llama-model.cpp:2625.
        "bitnet",
        // Was NEW CODE in `NEOX_ROPE_TRIAGED` on the split K/V head
        // width (`mimo2.cpp:47-48`), audited now on
        // `crate::kv_head_dims` (`tests/split_kv_head_dim_graphs.rs`).
        // NEOX RoPE: `LLM_ARCH_MIMO2` is in the NEOX group,
        // `tests/rope_layout.rs` pins it.
        "mimo2",
        // Was NEW CODE in `NEOX_ROPE_TRIAGED` on its weightless norms,
        // per-head scalar Q gain, skip stream and projection gains,
        // audited now (`crate::skip_stream`,
        // `tests/skip_stream_graphs.rs`). NEOX RoPE:
        // llama-model.cpp:2681.
        "talkie",
        // Was a `dedicated` refusal on its pre-FFN norm slot; audited
        // now (`crate::models::glm4moe`,
        // tests/glm4moe_graphs.rs). NEOX RoPE: llama-model.cpp:2700
        // (M-RoPE when `rope.dimension_sections` says so, which on
        // text positions is the same rotation; `crate::mrope`).
        "glm4moe",
    ] {
        v.push(gqa_neox(n));
    }
    // `minimax-01` (MiniMax-Text-01, 456B-A45B) was NEW CODE in
    // `NEOX_ROPE_TRIAGED` and is audited now. Its recurrent mask is
    // the Qwen3.5 one -- the same two keys, read by
    // `crate::gdn::recurrent_layers`, with the interval defaulting
    // to 8 instead of 4 -- and the BLOCK those layers run is
    // lightning attention (`crate::lightning`, `AttnShape::
    // Lightning`), whose state is one `head_dim x head_dim` KV per
    // head. Two things the tensor shapes do not show, both from
    // `minimax-01.cpp:303-309`: the fused `attn_qkv` runs through
    // SiLU BEFORE it is split, and it is HEAD-major (`[q|k|v]` per
    // head) rather than three blocks. And the residual topology is
    // its own (`crate::normed_residual`): each sublayer's pre-norm
    // output, times a REQUIRED `residual_scale`, REPLACES the
    // stream its branch joins, so the layer input is discarded.
    // `tests/minimax_01_graphs.rs`.
    v.push(prof(
        "minimax-01",
        TextGeneration,
        DecoderFamily::Hybrid,
        MemoryKind::Hybrid,
        Neox,
        ArchPath::GenericGqa { rope: Neox },
        QkNormStyle::WholeVector,
    ));
    // Triaged NEOX-RoPE rows; see `NORM_ROPE_TRIAGED` above.
    for (n, class, blocker) in NEOX_ROPE_TRIAGED {
        v.push(gqa_neox(n).triaged(*class, blocker));
    }
}
