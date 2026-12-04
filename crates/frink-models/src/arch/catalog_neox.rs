//! The no-RoPE and NEOX-RoPE groups of the architecture catalog
//! (`crate::arch`), audited and triaged.

use super::catalog::{gqa_neox, gqa_norm, prof};
use super::triage::TriageClass;
use super::{ArchPath, ArchProfile, ArchScope, DecoderFamily, MemoryKind, QkNormStyle};
use crate::config::RopeLayout;

/// The no-RoPE and NEOX-RoPE groups.
pub(super) fn no_rope_and_neox(v: &mut Vec<ArchProfile>) {
    use crate::config::RopeLayout::*;
    use ArchScope::*;
    use DecoderFamily::*;
    use MemoryKind::*;
    use QkNormStyle::*;

    // --- No RoPE at all -------------------------------------------
    //
    // `llama_model_rope_type` opens with a `LLAMA_ROPE_TYPE_NONE`
    // group, and five of its rows sat on frink's NEOX list once:
    // each loaded, ran at full speed, and answered fluently from
    // positions the checkpoint never encodes that way. They were
    // refused by name here until the position they DO encode was
    // served: `gpt2`'s learned table (`crate::position_embd`) and
    // the ALiBi bias of `mpt`, `refact`, `bloom` and `jais`
    // (`crate::alibi`, whose table also carries Baichuan-13B), with
    // `rope_layers::RopeLayers::Never` as the other half of each.
    // `tests/rope_layout.rs`'s `LLAMA_NO_ROPE` pins that a row of
    // that group reaches the generic path ONLY under `Never`.
    // `hrm_text` was NEW CODE in `NEOX_ROPE_TRIAGED` for one PR on
    // its two-stack schedule and is audited now
    // (`tests/hrm_text_graphs.rs`). NEOX RoPE:
    // `llama_model_rope_type` puts LLM_ARCH_HRM_TEXT in the NEOX
    // group, which `tests/rope_layout.rs` pins.
    v.push(prof(
        "hrm_text",
        TextGeneration,
        StandardGqa,
        KvGqa,
        Neox,
        ArchPath::GenericGqa { rope: Neox },
        WholeVector,
    ));
    // `muse-glimmer` was NEW CODE in `NORM_ROPE_TRIAGED` for one
    // PR on its two norm facts and is audited now
    // (`tests/muse_glimmer_graphs.rs`). NORM RoPE:
    // `llama_model_rope_type` puts LLM_ARCH_MUSE_GLIMMER in the
    // NORM group, which `tests/rope_layout.rs` pins. Per-head QK
    // norm: `muse-glimmer.cpp:40-41` stores `{n_embd_head_k}`
    // weights and `:106-107` apply them per head.
    v.push(prof(
        "muse-glimmer",
        TextGeneration,
        StandardGqa,
        KvIswa,
        RopeLayout::Norm,
        ArchPath::GenericGqa {
            rope: RopeLayout::Norm,
        },
        PerHead,
    ));
    // `muse-spark` was NEW CODE in `NORM_ROPE_TRIAGED` on a per-channel
    // residual and a latent MoE normed on both sides, and is audited now
    // (`crate::models::muse_spark`). NORM RoPE: `llama_model_rope_type`
    // puts LLM_ARCH_MUSE_SPARK in the NORM group, which
    // `tests/rope_layout.rs` pins. Per-head QK norm at `{head_dim}`
    // (`muse-spark.cpp:47-48,113-114`), `iswa` KV (`:91`).
    v.push(prof(
        "muse-spark",
        TextGeneration,
        StandardGqa,
        KvIswa,
        RopeLayout::Norm,
        ArchPath::GenericGqa {
            rope: RopeLayout::Norm,
        },
        PerHead,
    ));
    // `granite_swa` was NEW CODE in `NORM_ROPE_TRIAGED` for one PR
    // on its two per-layer tables and is audited now
    // (`tests/granite_swa_graphs.rs`). NORM RoPE:
    // `llama_model_rope_type` puts LLM_ARCH_GRANITE_SWA in the
    // NORM group, which `tests/rope_layout.rs` pins.
    v.push(prof(
        "granite_swa",
        TextGeneration,
        StandardGqa,
        KvIswa,
        RopeLayout::Norm,
        ArchPath::GenericGqa {
            rope: RopeLayout::Norm,
        },
        WholeVector,
    ));
    // `maple` was ONE MATCH ARM in `NEOX_ROPE_TRIAGED` for one PR
    // on the per-layer RoPE gate and is audited now on
    // `crate::rope_layers` (`tests/no_rope_layer_graphs.rs`). It is
    // pushed here rather than in the `gqa_neox` list above because
    // its QK norm is PER HEAD (`maple.cpp:49-50,84-88`, a
    // `{head_dim}` weight applied to each head), and `gqa_neox`
    // hands out `WholeVector` -- which loads, runs and normalises
    // over the whole projection, the silent-wrong shape this
    // column exists to prevent.
    v.push(prof(
        "maple",
        TextGeneration,
        StandardGqa,
        KvIswa,
        Neox,
        ArchPath::GenericGqa { rope: Neox },
        PerHead,
    ));
    // `kolibri1` was NEW CODE in `NEOX_ROPE_TRIAGED` on its router
    // and is audited now (`crate::models::kolibri1`). Per-head QK
    // norm at `{head_dim}` (`kolibri1.cpp:47-48,85-86`), `iswa` KV
    // (`:69`), NEOX (`llama-model.cpp:3667`).
    v.push(prof(
        "kolibri1",
        TextGeneration,
        StandardGqa,
        KvIswa,
        Neox,
        ArchPath::GenericGqa { rope: Neox },
        PerHead,
    ));
    // `beam` was NEW CODE in `NEOX_ROPE_TRIAGED` on three new pieces
    // and is audited now (`crate::models::beam`). Per-head QK norm at
    // `{head_dim}` (`beam.cpp:79-80,153-154`), `iswa` KV (`:132`),
    // NEOX (`llama-model.cpp`'s BEAM row).
    v.push(prof(
        "beam",
        TextGeneration,
        StandardGqa,
        KvIswa,
        Neox,
        ArchPath::GenericGqa { rope: Neox },
        PerHead,
    ));
    // `maion-coder` was NEW CODE in `NEOX_ROPE_TRIAGED` on a latent
    // MoE and is audited now (`crate::models::maion_coder`). Per-head
    // QK norm at `{head_dim}` (`maion-coder.cpp:44-45,93-94`), `iswa`
    // KV (`:79`), NEOX (`llama-model.cpp`'s MAION_CODER row).
    v.push(prof(
        "maion-coder",
        TextGeneration,
        StandardGqa,
        KvIswa,
        Neox,
        ArchPath::GenericGqa { rope: Neox },
        PerHead,
    ));
    // `k2-horizon` was NEW CODE in `NEOX_ROPE_TRIAGED` on a grouped
    // RMS norm, a base-2 softplus gate and value experts, and is audited
    // now (`crate::models::k2_horizon`). Distinct per-head QK norms at
    // `{head_dim, n_head}` (`k2-horizon.cpp:73-74,255-260`), plain KV,
    // NEOX (`llama-model.cpp`'s K2_HORIZON row).
    v.push(prof(
        "k2-horizon",
        TextGeneration,
        StandardGqa,
        KvGqa,
        Neox,
        ArchPath::GenericGqa { rope: Neox },
        PerHeadDistinct,
    ));
    // `flint` was NEW CODE in `NEOX_ROPE_TRIAGED` on five rows and is
    // audited now (`crate::models::flint`). Per-head QK norm at
    // `{head_dim}` (`flint.cpp:38-39,120-121`), `iswa` KV (`:102`),
    // NEOX (`llama-model.cpp`'s FLINT row).
    v.push(prof(
        "flint",
        TextGeneration,
        StandardGqa,
        KvIswa,
        Neox,
        ArchPath::GenericGqa { rope: Neox },
        PerHead,
    ));
    v.push(prof(
        "qwen3",
        TextGeneration,
        Qwen3Family,
        KvGqa,
        Neox,
        ArchPath::GenericGqa { rope: Neox },
        PerHead,
    ));
    v.push(prof(
        "qwen3moe",
        TextGeneration,
        Qwen3Family,
        KvGqa,
        Neox,
        ArchPath::GenericGqa { rope: Neox },
        PerHead,
    ));
    // `gemma` was FIXTURE-AWAY here until it got its fixture
    // (`tests/fixture_away_graphs.rs`); it is audited now and
    // carries no verdict at all.
    v.push(prof(
        "gemma",
        TextGeneration,
        GemmaFamily,
        KvGqa,
        Neox,
        ArchPath::GenericGqa { rope: Neox },
        PerHead,
    ));
    v.push(prof(
        "gemma2",
        TextGeneration,
        GemmaFamily,
        KvIswa,
        Neox,
        ArchPath::GenericGqa { rope: Neox },
        PerHead,
    ));
    v.push(prof(
        "gemma3",
        TextGeneration,
        GemmaFamily,
        KvIswa,
        Neox,
        ArchPath::GenericGqa { rope: Neox },
        PerHead,
    ));
    // Gemma-4 text GGUFs (E2B): per-layer embeddings, shared-KV
    // layers, and split SWA/full head dims -- dedicated
    // [`crate::gemma4_engine::Gemma4Engine`] (not GenericGqa).
    for n in ["gemma4", "gemma4-assistant"] {
        v.push(prof(
            n,
            TextGeneration,
            GemmaFamily,
            KvIswa,
            Neox,
            ArchPath::DedicatedOnly {
                reason: "use load_gemma4_engine_from_path / ServedEngine::Gemma4",
            },
            PerHead,
        ));
    }
    // The parallel residual `x + attn(norm(x)) + ffn(norm(x))` is
    // SERVED (`crate::parallel_residual`), and every row that was
    // refused for it is audited now: `gptneox`, `plamo`
    // (tests/parallel_residual_graphs.rs), `command-r`
    // (tests/command_r_graphs.rs), `falcon` (tests/falcon_graphs.rs),
    // `phi2` (tests/phi2_graphs.rs), `cohere2`
    // (tests/cohere2_graphs.rs), and `cohere2moe`
    // (tests/cohere2moe_graphs.rs, 2026-09-14): the `cohere2` graph
    // with routed experts, on `rope_layers::RopeLayers::
    // SlidingOrLeadingDense`, `parallel_dense_ffn::
    // SHARED_EXPERT_SUM_SCALE`, `norm::NORM_BY_RMS_EPS_KEY`.
    v.push(gqa_norm("cohere2moe"));
    // MiniCPM was the case `unsupported_scaling_keys` cannot catch:
    // `src/models/minicpm.cpp:5-7` *hardcodes* an embedding
    // multiplier of 12.0, a residual multiplier of
    // `1.4/sqrt(n_layer)` and a logit multiplier of `256/n_embd`,
    // and only then (`:12-14`) lets the GGUF override them. An older
    // MiniCPM export carrying none of the three keys is still scaled
    // by all three, so a key-presence gate sees nothing.
    //
    // It is generic now, on the same evidence every other row here
    // has: `scalar_multipliers::MultiplierDefaults` applies the
    // three, and `tests/minicpm_graphs.rs` drives a fixture that
    // declares NONE of them against llama.cpp's own logits. Its RoPE
    // is NORM (`llama_model_rope_type`, llama-model.cpp:2580, the
    // consecutive-pairs group), and it is deliberately NOT in
    // `TopologyFacts::rope_gated_on_finetuned`: it runs Granite's
    // graph, whose RoPE is gated on `hparams.rope_finetuned`, but
    // `minicpm.cpp:17` pins that true with no key read at all, so
    // the switch Granite exposes is unreachable here.
    v.push(gqa_norm("minicpm"));
    v.push(prof(
        "phi3",
        TextGeneration,
        PhiFamily,
        KvGqa,
        Neox,
        ArchPath::GenericGqa { rope: Neox },
        WholeVector,
    ));
    // Phi-4 GGUFs share the phi3 fused-QKV / fused gate+up graph
    // (PhiFamily). Many community checkpoints still tag `phi3`; admit
    // `phi4` the same way so either string can load. Receipts / head-dim
    // FA-vec coverage remain P6 evidence work -- not a speed claim.
    v.push(
        prof(
            "phi4",
            TextGeneration,
            PhiFamily,
            KvGqa,
            Neox,
            ArchPath::GenericGqa { rope: Neox },
            WholeVector,
        )
        .triaged(
            TriageClass::Unknown,
            "there is no llama.cpp graph: `phi4` is not in LLM_ARCH_NAMES \
             (src/llama-arch.cpp:44 lists `phi3`), so the row is a frink-only alias. \
             WHAT WOULD SETTLE IT: a real GGUF declaring `phi4`; `attn_qkv.weight` in \
             blk.0 makes it phi3's graph, split Q/K/V a Llama-shaped one",
        ),
    );
    // Llama 4 (Scout, Maverick): was a `DedicatedOnly` refusal on
    // an engine that never existed, audited now on
    // tests/llama4_graphs.rs. The chunked window is
    // `crate::chunked_swa`, the literal temperature on the unrotated
    // layers `attn_temperature::LITERAL_ATTN_TEMPERATURE`, the
    // weightless post-RoPE QK norm `crate::weightless_qk_norm`, the
    // honoured interleave step `moe_interleave::
    // INTERLEAVE_STEP_HONOURED_BY_LOADER`. NORM RoPE:
    // llama-model.cpp's `LLM_ARCH_LLAMA4` sits in the NORM group,
    // pinned by `tests/rope_layout.rs`.
    v.push(gqa_norm("llama4"));
    // MiniMax M2 and M3 are two DIFFERENT architectures and were
    // wrong to share one reason. Both used to refuse with "256-expert
    // sigmoid MoE + MTP"; neither clause is true.
    //
    // MTP: `minimax-m2.cpp` and `minimax-m3.cpp` create no `nextn.*`
    // tensor at all, and `gguf-py/gguf/constants.py`'s
    // `MODEL_ARCH.MINIMAXM2` / `.MINIMAXM3` tensor lists contain no
    // `NEXTN_*` entry -- so no converter can even emit MTP weights for
    // these files. `minimax-m3.cpp:9` says it outright: "MTP is not
    // in released model weights."
    //
    // Sigmoid MoE: frink HAS it. `loader.rs` reads
    // `{arch}.expert_gating_func` into `GatingFunction::Sigmoid`,
    // loads `blk.N.exp_probs_b.bias`, and reads
    // `expert_weights_scale` / `expert_weights_norm`. Expert count is
    // an hparam, not a ceiling.
    //
    // llama-arch.cpp puts both in the NEOX RoPE group.
    // `minimax-m2` was HERE as "UNAUDITED, not unimplemented" -- plain
    // GQA, whole-vector QK-norm, partial NEOX RoPE, a sigmoid MoE
    // with `exp_probs_b` -- and it is audited now on the fixture that
    // had evidenced the claim (tests/minimax_m2_graphs.rs). NEOX
    // RoPE: llama-model.cpp:2672.
    v.push(gqa_neox("minimax-m2"));
    // `pangu-embedded` is openPangu-Embedded-1B / 7B (Huawei), a
    // DECODER LLM: `PanguEmbeddedForCausalLM`, `conversion/pangu.py`
    // is a `TextModel` with an `lm_head`, and "Embedded" means edge
    // devices. It was filed here as "embedding variant; deferred"
    // and in `embedding_model::NOT_YET` from the name alone.
    // `pangu-embed.cpp` is `llama.cpp`'s graph with one REQUIRED
    // `attn_output.bias` (`:37`; `crate::models::pangu_embedded`),
    // NEOX RoPE (llama-model.cpp:2675). Audited on
    // tests/pangu_embedded_graphs.rs.
    v.push(gqa_neox("pangu-embedded"));
    v.push(prof(
        "minimax-m3",
        TextGeneration,
        Dedicated,
        KvGqa,
        Neox,
        ArchPath::DedicatedOnly {
            reason: "minimax-m3 needs MiniMax Sparse Attention: a per-layer indexer \
                     (index_q_proj/index_k_proj/index_q_norm/index_k_norm, minimax-m3.cpp:76-82) \
                     driving its own MSA KV cache (llama-kv-cache-msa.h) with position<->cell \
                     maps, plus SWIGLU_OAI experts and shared experts. frink has only the \
                     block-selection rule (frink_core::block_sparse), none of the rest",
        },
        // minimax-m3.cpp:53-55 -- `{n_embd_head_k}`, with llama.cpp's
        // own comment "per-head QK-norm: a single head_dim vector
        // applied to every head". M2 and M3 DIFFER here, which is why
        // the shared entry was wrong for M3.
        PerHead,
    ));
    // MiniCPM3 is MLA, not generic GQA, and the catalog said
    // otherwise: it claimed `StandardGqa`/`KvGqa`, which is false
    // about the model rather than merely unaudited.
    // `src/models/minicpm3.cpp:5-6` requires `q_lora_rank` and
    // `kv_lora_rank`, and `:41-46` creates
    // `attn_q_a`/`attn_q_b`/`attn_kv_a_mqa`/`attn_kv_b` -- the
    // DeepSeek-2 tensor set. There is no `attn_q.weight` in any
    // MiniCPM3 checkpoint, so the generic path could never have
    // loaded one whatever the audit said.
    //
    // Reclassified 2026-09-01 by the unaudited-refusal triage. This
    // is a MESSAGE-QUALITY fix, not a correctness one: the old
    // failure was already a clean missing-tensor error. It stops the
    // user being told "unaudited" for something that is not merely
    // unaudited.
    v.push(prof(
        "minicpm3",
        TextGeneration,
        Mla,
        KvMla,
        Neox,
        ArchPath::DedicatedOnly {
            reason: "MiniCPM3 is an MLA model (src/models/minicpm3.cpp:5-6,41-46 -- \
                     q_lora_rank/kv_lora_rank and the attn_q_a/attn_q_b/attn_kv_a_mqa/\
                     attn_kv_b tensor set), so it needs the MLA engine and not the \
                     generic GQA decoder. It ALSO hardcodes MiniCPM's multipliers with \
                     no GGUF key to read them from -- scale_embd = 12.0, \
                     scale_depth = 1.4, n_embd_base = 256 at :65-67, applied at :81 -- \
                     which is the same blind spot `minicpm` is refused for",
        },
        WholeVector,
    ));
    v.push(prof(
        "deepseek2",
        TextGeneration,
        Mla,
        KvMla,
        Norm,
        ArchPath::DedicatedOnly {
            reason: "DeepSeek-2 MLA needs the MLA engine, not generic GQA",
        },
        WholeVector,
    ));
    // PLM-1.8B: `deepseek2.cpp`'s naive MLA branch on a dense
    // ReLU-squared model with a direct `attn_q` and a tied lm_head
    // (`plm.cpp`); the three differences are `crate::mla_arch`'s
    // row. Checked against libllama in tests/plm_graphs.rs, NORM
    // RoPE (llama-model.cpp:2592).
    v.push(prof(
        "plm",
        TextGeneration,
        Mla,
        KvMla,
        Norm,
        ArchPath::DedicatedOnly {
            reason: "PLM is DeepSeek-2 MLA attention on a dense model and runs on the MLA \
                     engine (`mla_gguf_loader`), not generic GQA",
        },
        WholeVector,
    ));
    v.push(prof(
        "deepseek32",
        TextGeneration,
        Mla,
        KvDsa,
        Norm,
        ArchPath::DedicatedOnly {
            reason: "DeepSeek-3.2 DSA/MLA needs the dedicated sparse/MLA stack",
        },
        WholeVector,
    ));
    v.push(prof(
        "mistral4",
        TextGeneration,
        Mla,
        KvMla,
        Norm,
        ArchPath::DedicatedOnly {
            reason: "mistral4 reuses DeepSeek-2 MLA loader/graph in llama.cpp",
        },
        WholeVector,
    ));
}
