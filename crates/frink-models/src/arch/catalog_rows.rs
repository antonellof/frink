//! The catalog rows no `crate::models` definition holds yet
//! (`crate::arch`): the generic rows still refused (`phi4`), the
//! Gemma-4 and MLA engines, frink-only alias strings, the other
//! dedicated, recurrent and encoder-decoder engines, deferred scopes and
//! the test fixtures. A row moves into its definition's
//! `ModelDef::profile` when the architecture is stated in
//! `crate::models`.

use super::triage::{TriageClass, NO_UPSTREAM_ARCH};
use super::ArchScope::*;
use super::DecoderFamily::{Dedicated, EncoderDecoder, GemmaFamily, Mla, PhiFamily, TestFixture};
use super::MemoryKind::{KvDsa, KvGqa, KvIswa, KvMla};
use super::QkNormStyle::*;
use super::{ArchPath, ArchProfile, DecoderFamily, MemoryKind};
use crate::config::RopeLayout::{self, *};

/// `gemma-embedding`'s reason, on one line of its own because the
/// literal is longer than a line and its spaces are part of the
/// refusal text.
#[rustfmt::skip]
const GEMMA_EMBEDDING_REASON: &str =
    "bidirectional encoder (gemma-embedding.cpp:7 sets causal_attn = false),                  so it belongs on the embedding path -- but it runs GEMMA-3's block there,                  not BERT's, with symmetric SWA and two optional dense heads;                  deferred until the encoder path can carry that block";

/// The rows, in catalog order after the registry's and the triaged
/// generic rows.
pub(super) const ROWS: &[ArchProfile] = &[
    // Gemma-4 text GGUFs (E2B): per-layer embeddings, shared-KV
    // layers, and split SWA/full head dims -- dedicated
    // [`crate::gemma4_engine::Gemma4Engine`] (not GenericGqa).
    ArchProfile::new(
        "gemma4",
        TextGeneration,
        GemmaFamily,
        KvIswa,
        Neox,
        ArchPath::DedicatedOnly {
            reason: "use load_gemma4_engine_from_path / ServedEngine::Gemma4",
        },
        PerHead,
    ),
    ArchProfile::new(
        "gemma4-assistant",
        TextGeneration,
        GemmaFamily,
        KvIswa,
        Neox,
        ArchPath::DedicatedOnly {
            reason: "use load_gemma4_engine_from_path / ServedEngine::Gemma4",
        },
        PerHead,
    ),
    // Phi-4 GGUFs share the phi3 fused-QKV / fused gate+up graph
    // (PhiFamily). Many community checkpoints still tag `phi3`; admit
    // `phi4` the same way so either string can load. Receipts / head-dim
    // FA-vec coverage remain P6 evidence work -- not a speed claim.
    ArchProfile::new(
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
    ArchProfile::new(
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
    ),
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
    ArchProfile::new(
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
    ),
    ArchProfile::new(
        "deepseek2",
        TextGeneration,
        Mla,
        KvMla,
        Norm,
        ArchPath::DedicatedOnly {
            reason: "DeepSeek-2 MLA needs the MLA engine, not generic GQA",
        },
        WholeVector,
    ),
    // PLM-1.8B: `deepseek2.cpp`'s naive MLA branch on a dense
    // ReLU-squared model with a direct `attn_q` and a tied lm_head
    // (`plm.cpp`); the three differences are `crate::mla_arch`'s
    // row. Checked against libllama in tests/plm_graphs.rs, NORM
    // RoPE (llama-model.cpp:2592).
    ArchProfile::new(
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
    ),
    ArchProfile::new(
        "deepseek32",
        TextGeneration,
        Mla,
        KvDsa,
        Norm,
        ArchPath::DedicatedOnly {
            reason: "DeepSeek-3.2 DSA/MLA needs the dedicated sparse/MLA stack",
        },
        WholeVector,
    ),
    ArchProfile::new(
        "mistral4",
        TextGeneration,
        Mla,
        KvMla,
        Norm,
        ArchPath::DedicatedOnly {
            reason: "mistral4 reuses DeepSeek-2 MLA loader/graph in llama.cpp",
        },
        WholeVector,
    ),
    // The three frink-only alias rows. Refused as STRINGS, not
    // triaged as architectures: libllama refuses all three outright
    // and every real checkpoint of all three declares `llama`. See
    // `NO_UPSTREAM_ARCH` for the three measurements. Note the
    // `dedicated` helper gives them NORM RoPE, which is at least the
    // layout of the graph they claim to be; they had NEOX while
    // sitting on the generic path.
    ArchProfile::dedicated("mistral", NO_UPSTREAM_ARCH),
    ArchProfile::dedicated("mixtral", NO_UPSTREAM_ARCH),
    ArchProfile::dedicated("yi", NO_UPSTREAM_ARCH),
    ArchProfile::dedicated(
        "glm-dsa",
        "use frink_models::glm52_decoder / glm52_gguf_loader (DSA), not the generic GQA \
         Decoder",
    ),
    ArchProfile::dedicated(
        "glm-loop",
        "GLM-5.4: `glm-dsa` running a range of its layers twice (src/models/glm-dsa.cpp:75-90, \
         351-460), the second visit with its own cache, a sliding window over the first \
         visit's indexer choice and a learned gate at each end of the loop",
    ),
    ArchProfile::dedicated(
        "quark",
        "attention whose values mix in the first layer's through a per-head gate \
         (src/models/quark.cpp:66-67,132-142, `attn_value_res_z` and `attn_value_res_lambda`), and \
         sliding layers that mix in a short convolution (`:72-78,208-212`)",
    ),
    // `glm4` -- GLM-4-0414 9B / 32B, GLM-Z1, GLM-OCR -- was HERE,
    // sent to the GLM-5.2 MLA loader for four keys `glm4.cpp:3-9`
    // never read: the `glm4moe` defect a second time. It is plain
    // GQA with Gemma-2's two post norms in Gemma-2's slots and a
    // fused SwiGLU, audited on the generic NORM path
    // (`tests/glm4_graphs.rs`); see `AUDITED_GENERIC_GQA`.
    // `glm4moe` -- GLM-4.5 / GLM-4.5-Air / GLM-4.6 -- was HERE as a
    // `dedicated` refusal, twice over: first pointing at
    // `glm52_gguf_loader` (which asks for a `q_lora_rank` no glm4moe
    // file carries; it is not MLA), then naming the ONE thing that
    // was missing, its pre-FFN norm stored as
    // `blk.N.post_attention_norm` (`glm4-moe.cpp:75,215`, gpt-oss's
    // slot). That slot is one row in
    // `crate::models::glm4moe` now and the
    // row is audited on the generic NEOX path
    // (`tests/glm4moe_graphs.rs`); see `AUDITED_GENERIC_GQA`.
    ArchProfile::dedicated(
        "deepseek4",
        "use load_deepseek4_engine_from_path / ServedEngine::Deepseek4 (frink_models::models::\
         deepseek4): compressed sparse attention and four residual streams, which the \
         generic GQA Decoder has no form of",
    ),
    ArchProfile::dedicated(
        "deepseek41",
        "use load_deepseek4_engine_from_path / ServedEngine::Deepseek4 (frink_models::models::\
         deepseek41, on deepseek4's engine): compressed rows shared between layers and an \
         Engram n-gram memory, which the generic GQA Decoder has no form of",
    ),
    ArchProfile::dedicated(
        "kimi-linear",
        "use frink_models::kimi_decoder / kimi_loader, not the generic GQA Decoder",
    ),
    // `kimi-k3`, with a HYPHEN. This row spelled it `kimi_k3` until
    // 2026-09-19, and `src/llama-arch.cpp:155` writes
    // `{ LLM_ARCH_KIMI_K3, "kimi-k3" }` -- so the refusal could not
    // fire on any real file, and a Kimi-K3 export fell through to
    // the unknown-architecture message instead of the one naming
    // its loader. frink's own preset and Kimi loader
    // (`frink-cli/src/main.rs:509`, `kimi_gguf_loader.rs:1022`)
    // had the hyphen all along, which is the disagreement this
    // repo keeps paying for: two spellings of one name with
    // nothing comparing them.
    ArchProfile::dedicated(
        "kimi-k3",
        "use frink_models::kimi_decoder / kimi_loader, not the generic GQA Decoder. \
         Upstream's own graph (src/models/kimi-k3.cpp:3-12, new since the 2026-08-04 \
         pin) is kimi-linear's KDA + MLA hybrid plus five things it lists itself: \
         cross-layer residual attention, a latent MoE, a `situ` activation in place of \
         SwiGLU everywhere, a sigmoid gate on the MLA output, and a full-rank KDA gate",
    ),
    // Landed upstream after the pin, each needing an attention this
    // engine does not have; `dedicated` rather than a triaged
    // generic row because the generic decoder is not a candidate.
    ArchProfile::dedicated(
        "bailingmoe3",
        "MLA and KDA in one model (src/models/bailingmoe3.cpp:5-14: the `_mla` key \
         lengths, `attention.kv_lora_rank`, an SSM conv kernel and `kda.head_dim`). \
         The MLA half is frink_models::mla; the KDA half is a linear-attention block \
         the gated-delta-net seam does not cover, and the two alternate by layer",
    ),
    ArchProfile::dedicated(
        "dots3note",
        "a DSA indexer in front of an absorbed MLA (src/models/dots3note.cpp:2-3 \
         includes llama-kv-cache-dsa.h; its own header says it is deepseek32.cpp's \
         indexer with step35.cpp's head-wise output gate). frink's DSA lives in the \
         GLM-5.2 engine and its MLA in frink_models::mla; this needs the pair plus \
         the gate",
    ),
    ArchProfile::dedicated(
        "hy_v4",
        "independent hyper-connections: several residual streams reduced before each \
         layer and redistributed after (src/models/hy-v4.cpp:6-8, the DeepSeek-V4 \
         hyper-connection layout without the comb term), over a DSA cache. Every \
         decoder here carries ONE residual stream",
    ),
    // Landed upstream after the 2026-09-19 pin (`5b59b83`), read on
    // 2026-10-28 against `604cc430`: `glm-dsa`'s family, so the generic
    // decoder is not a candidate.
    ArchProfile::dedicated(
        "glm5-next",
        "GLM-5.3-Flash: a KDA (linear attention) and nope-MLA hybrid with a k-pool DSA \
         indexer and mHC residual streams (src/models/glm5-next.cpp:4-5,15-49). frink's \
         DSA lives in the GLM-5.2 engine and has neither KDA nor k-pool compression nor \
         several residual streams; `llama-graph.cpp:2023,2449` also send it to \
         `ggml_swiglu_clamp` (the gate clamped before the SiLU)",
    ),
    // Landed upstream after the 2026-10-28 pin (`604cc430`), read on
    // 2026-12-02 against `ee467158` (line numbers at that pin). Each
    // needs an attention, residual or recurrence this engine does not
    // have, so the generic decoder is not a candidate.
    //
    // Inkling 2 runs on its own engine (`crate::models::inkling2`,
    // `crate::models::inkling2_loop`): relative attention with no RoPE,
    // a short convolution on K, V and both sublayer outputs, attention
    // over DEPTH for the residual, and (for the loop) a repeated core
    // under low-rank controllers. `engine_factory` selects it by name.
    ArchProfile::dedicated(
        "inkling2",
        "use load_inkling2_engine_from_path / ServedEngine::Inkling2",
    ),
    ArchProfile::dedicated(
        "inkling2_loop",
        "use load_inkling2_engine_from_path / ServedEngine::Inkling2",
    ),
    ArchProfile::dedicated(
        "hy_v4_flash",
        "`hy_v4`'s independent hyper-connections (src/models/hy-v4-flash.cpp:543-626, \
         several residual streams) plus a gated MLA with sinks (`:813-912`), a pooled \
         lightning indexer (`:715-811`), a latent MoE (`:914-955`) and `deepseek41`'s \
         Engram n-gram memory (`:337-391,457-513`). Every decoder here carries ONE residual \
         stream",
    ),
    ArchProfile::dedicated(
        "kimi-k31",
        "Kimi-K3 (refused above) with a gated DSA on its full-attention layers \
         (src/models/kimi-k31.cpp:7-13,563-605): KDA recurrent layers, cross-layer residual \
         attention, `situ`, a sigmoid MLA output gate and a latent MoE, plus a lightning \
         indexer top-k",
    ),
    ArchProfile::dedicated(
        "mistral-large4",
        "an MLA with a DSA lightning indexer (src/models/mistral-large4.cpp:25-33,239-305, \
         `glm-dsa`'s family), a per-head `s * log(pos + 1) + b` scale on Q (`:190-199,345`), \
         learned RoPE frequencies shared across layers (`:90`), NoPE layers by \
         `rope_pattern` and cross-layer KV sharing (`:36-42`). frink's DSA lives in the \
         GLM-5.2 engine, which has none of the rest",
    ),
    ArchProfile::dedicated(
        "metis16",
        "a recurrent-depth hybrid (src/models/metis16.cpp:32-35,117-386): Mamba2 and \
         attention layers run for several passes over shared weights, with multi-stream \
         hyper-connections, a depth-memory bank, per-pass QKV LoRA deltas, a latent MoE \
         routed on extra route features, and a continuation head",
    ),
    ArchProfile::dedicated(
        "raon1",
        "`kimi-k3`'s family (src/models/raon1-mini.cpp:18-28,202-258,264-341): a gated delta \
         net with separate q/k/v short convolutions and a low-rank decay gate on the \
         recurrent layers, a nope MLA with a sigmoid output gate, DeepSeek-V4-style \
         hyper-connections with a Helmert-parametrised comb, and `situ` FFNs",
    ),
    ArchProfile::dedicated(
        "xing4_0",
        "DeepSeek-V3's MLA and MoE (src/models/xing4-0.cpp:641-719) under four \
         hyper-connection residual streams with a Sinkhorn comb (`:440-577`, \
         `deepseek4`'s mHC without its compressed attention), averaged before the head \
         (`:797`). Every decoder here carries ONE residual stream",
    ),
    ArchProfile::dedicated(
        "nemochonk",
        "use load_nemochonk_engine_from_path / ServedEngine::Nemochonk (frink_models::models::\
         nemochonk): three residual streams, gated delta products and indexed attention, which \
         the generic GQA Decoder has no form of",
    ),
    // In llama.cpp's NEOX group: IMROPE on text (`crate::mrope`).
    ArchProfile {
        rope: RopeLayout::Neox,
        ..ArchProfile::dedicated(
            "qwen4exp",
            "use load_qwen4exp_engine_from_path / ServedEngine::Qwen4exp (frink_models::models::\
             qwen4exp): Qwen3.5's layers under gated residual streams, block-sparse attention \
             and an n-gram table, which the generic GQA Decoder has no form of",
        )
    },
    // `zaya1` is in llama.cpp's NEOX group (`llama_model_rope_type`).
    ArchProfile {
        rope: RopeLayout::Neox,
        ..ArchProfile::dedicated(
            "zaya1",
            "a convolutional attention block with a delayed-value KV head and a recurrent \
         conv state (src/models/zaya1.cpp:130-238), an MLP router with a recurrent router \
         state and a skip class (`:240-283`), and learned residual scales; no attention \
         or MoE body here has any of the three",
        )
    },
    ArchProfile::new(
        "rwkv6",
        TextGeneration,
        DecoderFamily::Recurrent,
        MemoryKind::Recurrent,
        Neox,
        ArchPath::DedicatedOnly {
            reason: "recurrent engine not yet on the serve path",
        },
        WholeVector,
    ),
    ArchProfile::new(
        "rwkv6qwen2",
        TextGeneration,
        DecoderFamily::Recurrent,
        MemoryKind::Recurrent,
        Neox,
        ArchPath::DedicatedOnly {
            reason: "recurrent engine not yet on the serve path",
        },
        WholeVector,
    ),
    ArchProfile::new(
        "rwkv7",
        TextGeneration,
        DecoderFamily::Recurrent,
        MemoryKind::Recurrent,
        Neox,
        ArchPath::DedicatedOnly {
            reason: "recurrent engine not yet on the serve path",
        },
        WholeVector,
    ),
    ArchProfile::new(
        "arwkv7",
        TextGeneration,
        DecoderFamily::Recurrent,
        MemoryKind::Recurrent,
        Neox,
        ArchPath::DedicatedOnly {
            reason: "recurrent engine not yet on the serve path",
        },
        WholeVector,
    ),
    ArchProfile::new(
        "t5",
        TextGeneration,
        EncoderDecoder,
        MemoryKind::None,
        Neox,
        ArchPath::DedicatedOnly {
            reason: "T5 encoder-decoder engine not yet on the serve path",
        },
        WholeVector,
    ),
    ArchProfile::deferred(
        "t5encoder",
        DeferredEncoderEmbedding,
        "encoder-only; deferred from text-generation parity",
    ),
    // Deferred from the *decoder* path, and that is still
    // right: a `bert` GGUF has no output head, so
    // `ensure_generic_decoder` must keep refusing it. It is no
    // longer deferred outright -- it loads and embeds through
    // `bert_gguf_loader` / `bert_encoder`, checked against
    // llama.cpp by `tests/bert_llama_cpp_parity.rs`.
    ArchProfile::deferred(
        "bert",
        DeferredEncoderEmbedding,
        "encoder; no output head, so never a decoder -- served by \
             frink_models::EmbeddingModel on /v1/embeddings",
    ),
    // `llama-embed` is NOT a name of `crate::models::llama`, though
    // its decoder BODY is `llama`'s (`models.h:175-182`: same
    // hparams loader, same tensor loader). Its graph is
    // `graph<true>` (`llama-embed.cpp:3-5`), which skips the output
    // head (`llama.cpp:238-244`, no `t_logits`) and attends through
    // `build_attn_inp_no_cache`, whose mask follows
    // `attention.causal` -- false for the bidirectional checkpoint
    // the converter registers it for (`LlamaBidirectionalModel`,
    // `nvidia/llama-embed-nemotron-8b`; `conversion/base.py:1629`).
    // llama.cpp therefore computes no logits for it at all, and
    // generating from it computed something llama.cpp never does
    // (#421). It is an embedding model, deferred until the embedding
    // path serves it checked against llama.cpp's `t_embd`.
    ArchProfile::deferred(
        "llama-embed",
        DeferredEncoderEmbedding,
        "embedding model: llama.cpp builds no output head for it \
             (llama-embed.cpp:3-5 -> llama.cpp:238-244), so there are no logits to \
             generate from; its pooled embedding is not yet checked against llama.cpp",
    ),
    ArchProfile::deferred(
        "modern-bert",
        DeferredEncoderEmbedding,
        "encoder/embedding; deferred",
    ),
    // Served since 2026-09-19 on the SAME encoder as `bert`:
    // its two deltas from that graph are NEOX RoPE on Q/K
    // (`bert.cpp:126-133`) and a gated SiLU FFN (`:195-201`),
    // both read from the architecture through
    // `bert_gguf_loader::ENCODER_ARCHS` and checked against
    // llama.cpp's own pooled embedding
    // (`tests/nomic_bert_graphs.rs`). Deferred from the
    // DECODER path, as `bert` is: neither has an output head.
    ArchProfile::deferred(
        "nomic-bert",
        DeferredEncoderEmbedding,
        "encoder; no output head, so never a decoder -- served by \
             frink_models::EmbeddingModel on /v1/embeddings",
    ),
    ArchProfile::deferred(
        "nomic-bert-moe",
        DeferredEncoderEmbedding,
        "encoder/embedding; deferred",
    ),
    ArchProfile::deferred(
        "neo-bert",
        DeferredEncoderEmbedding,
        "encoder/embedding; deferred",
    ),
    // Served since 2026-09-19 on the same encoder as `bert`
    // (ALiBi, GEGLU and two optional norms);
    // deferred from the DECODER path, which is where the
    // scope column speaks from -- it has no output head.
    ArchProfile::deferred(
        "jina-bert-v2",
        DeferredEncoderEmbedding,
        "encoder; no output head, so never a decoder -- served by \
             frink_models::EmbeddingModel on /v1/embeddings",
    ),
    // Served since 2026-09-19 on the same encoder as `bert`
    // (its rotation with `bert`'s FFN);
    // deferred from the DECODER path, which is where the
    // scope column speaks from -- it has no output head.
    ArchProfile::deferred(
        "jina-bert-v3",
        DeferredEncoderEmbedding,
        "encoder; no output head, so never a decoder -- served by \
             frink_models::EmbeddingModel on /v1/embeddings",
    ),
    ArchProfile::deferred(
        "eurobert",
        DeferredEncoderEmbedding,
        "encoder/embedding; deferred",
    ),
    ArchProfile::deferred(
        "gemma-embedding",
        DeferredEncoderEmbedding,
        // Read against the graph rather than the name, because
        // "embedding variant; deferred" is the wording that
        // cost `pangu-embedded` a year in this column -- that
        // row was a decoder all along. This one is not.
        //
        // `gemma-embedding.cpp:7` sets `causal_attn = false`,
        // so it is a genuine BIDIRECTIONAL encoder and belongs
        // on the embedding path, not the decoder. What it
        // needs there: Gemma-3's block (`:52-65` is
        // attn_norm / attn_post_norm / per-head Q+K norm /
        // ffn_norm / ffn_post_norm around a gated FFN) run
        // non-causally, symmetric SWA at a period of 6
        // (`:4-5`), and the two OPTIONAL sentence-transformers
        // dense heads (`:45-46`, written only by a converter
        // run with `--sentence-transformers-dense-modules`).
        //
        // So it is a real piece of work and not a table row:
        // frink's encoder path runs BERT's block, and this is
        // Gemma-3's.
        GEMMA_EMBEDDING_REASON,
    ),
    // Landed upstream after the 2026-09-19 pin, read on
    // 2026-10-28. `gemma-embedding2.cpp:7` sets `causal_attn =
    // false` exactly as its predecessor does.
    ArchProfile::deferred(
        "gemma-embedding2",
        DeferredEncoderEmbedding,
        "bidirectional encoder (src/models/gemma-embedding2.cpp:4-8: symmetric SWA at \
             a period of 6, causal_attn = false, per-layer embeddings) on Gemma-4's \
             block; deferred with `gemma-embedding`",
    ),
    // Two DECISION models: a qwen backbone whose head emits one
    // score per token instead of logits (`n_embd_out_impl = 1`),
    // read through `llama_batch_ext_set_decision_order`. Scoring
    // models belong with the pooling scope, not the decoder.
    ArchProfile::deferred(
        "clef",
        DeferredEncoderEmbedding,
        "decision model (src/models/clef.cpp:8-24): `qwen35`'s layers under a \
             routing + joint decision head, one score per token and no LM head; deferred \
             with the pooling scope",
    ),
    ArchProfile::deferred(
        "vllm-decision2",
        DeferredEncoderEmbedding,
        "decision model (src/models/vllm-decision2.cpp:7-15): `qwen3`'s layers under \
             an option/query decision head, one score per token and no LM head; deferred \
             with the pooling scope",
    ),
    ArchProfile::deferred(
        "sensenova_u1",
        DeferredMultimodal,
        "vision-language (src/models/sensenova-u1.cpp:3-25 and tools/mtmd): its text \
             positions are [t, 0, 0, 0] across the M-RoPE sections, not the generic \
             [t, t, t, 0], so even a text-only prompt is not NEOX band for band; deferred",
    ),
    // Landed upstream after the 2026-10-28 pin, read on
    // 2026-12-02 (`ee467158`). `clef-omni` is `clef`'s decision
    // head on Qwen3-VL-MoE's layers; the other four are speech
    // models whose decoders live in the mmproj.
    ArchProfile::deferred(
        "clef-omni",
        DeferredEncoderEmbedding,
        "decision model (src/models/clef-omni.cpp:4-9,93): Qwen3-VL-MoE's layers under \
             `clef`'s joint decision head, one score per span and no LM head, with no \
             memory; deferred with `clef`",
    ),
    // Landed upstream after the 2026-12-02 pin, read on 2026-12-18
    // (`752103e9`). `clef2` is `clef`'s decision head on `qwen4exp`'s
    // trunk; `cohere_asr_v2` is a speech decoder whose encoder is in
    // the mmproj.
    ArchProfile::deferred(
        "clef2",
        DeferredEncoderEmbedding,
        "decision model (src/models/clef2.cpp:3-18,90; `has_lm_head()` false, \
             models.h:3334): `qwen4exp`'s trunk without its memory module under `clef`'s \
             decision head, one score per token and no LM head; deferred with `clef`",
    ),
    ArchProfile::deferred(
        "cohere_asr_v2",
        DeferredAudio,
        "speech-to-text decoder (src/models/cohere-asr-v2.cpp:3-4,59-66): every layer \
             cross-attends to audio embeddings that mtmd's encoder hands `llama_encode`; \
             deferred with the audio scope",
    ),
    ArchProfile::deferred(
        "kokoro",
        DeferredAudio,
        "text-to-speech (src/models/kokoro.cpp:32-131): an ALBERT-style phoneme encoder \
             with one shared layer and no LM head; the voice pipeline is in the mmproj; \
             deferred",
    ),
    ArchProfile::deferred(
        "tiny-voca",
        DeferredAudio,
        "text-to-speech (src/models/tiny-voca.cpp:5-8,95): a bidirectional phoneme \
             encoder with no KV cache; deferred",
    ),
    ArchProfile::deferred(
        "zonos3",
        DeferredAudio,
        "text-to-speech backbone (src/models/zonos3.cpp:4): its ten audio heads are in \
             the mmproj; deferred",
    ),
    ArchProfile::deferred(
        "moshi",
        DeferredAudio,
        "speech-to-speech backbone (src/models/moshi.cpp:3-4): the input rows mix text \
             and audio codes built by mtmd; deferred",
    ),
    ArchProfile::deferred("yi-vl", DeferredMultimodal, "Yi vision-language; deferred"),
    ArchProfile::deferred(
        "qwen3vlmoe",
        DeferredMultimodal,
        "vision-language; deferred",
    ),
    ArchProfile::deferred("cogvlm", DeferredMultimodal, "vision-language; deferred"),
    ArchProfile::deferred("chameleon", DeferredMultimodal, "multimodal; deferred"),
    ArchProfile::deferred(
        "hunyuan_vl",
        DeferredMultimodal,
        "vision-language; deferred",
    ),
    ArchProfile::deferred("paddleocr", DeferredMultimodal, "OCR multimodal; deferred"),
    ArchProfile::deferred("hy_v3", DeferredMultimodal, "multimodal; deferred"),
    ArchProfile::deferred(
        "deepseek2-ocr",
        DeferredMultimodal,
        "OCR multimodal; deferred",
    ),
    ArchProfile::deferred("dream", DeferredDiffusion, "diffusion LM; deferred"),
    ArchProfile::deferred("llada", DeferredDiffusion, "diffusion LM; deferred"),
    ArchProfile::deferred("llada-moe", DeferredDiffusion, "diffusion LM; deferred"),
    ArchProfile::deferred("rnd1", DeferredDiffusion, "diffusion LM; deferred"),
    ArchProfile::deferred(
        "wavtokenizer-dec",
        DeferredAudio,
        "audio tokenizer; deferred",
    ),
    // Landed upstream after the 2026-08-04 pin. Both are
    // text-to-speech: `pockettts.cpp` is a small LayerNorm
    // decoder that emits audio codes, `qwen3tts.cpp` is a
    // three-line shim over it. Deferred with the audio scope
    // rather than triaged as text generation, because what
    // they need is an audio OUTPUT path, not a decoder arm.
    ArchProfile::deferred("pockettts", DeferredAudio, "text-to-speech; deferred"),
    ArchProfile::deferred("qwen3tts", DeferredAudio, "text-to-speech; deferred"),
    // Two draft heads, run by `crate::eagle3` and `crate::dflash` behind
    // `-md`; on its own neither has a target to read.
    ArchProfile::deferred(
        "eagle3",
        EnumOnly,
        "speculative draft head; not a standalone decoder target (pass it as -md with \
             its target and --spec-type draft-eagle3)",
    ),
    ArchProfile::deferred(
        "dflash",
        EnumOnly,
        "speculative draft head; not a standalone decoder target (pass it as -md with \
             its target)",
    ),
    ArchProfile::deferred("clip", EnumOnly, "quantize dummy only"),
    ArchProfile::deferred("gptj", EnumOnly, "enum-only in llama.cpp factory gap"),
    ArchProfile::deferred("(unknown)", EnumOnly, "llama.cpp unknown sentinel"),
    ArchProfile::new(
        "gemma3n",
        TextGeneration,
        GemmaFamily,
        KvIswa,
        Neox,
        ArchPath::DedicatedOnly {
            reason: "gemma3n AltUp/Laurel tensors not implemented in the generic decoder",
        },
        PerHead,
    ),
    ArchProfile::new(
        "ferroxtest",
        TextGeneration,
        TestFixture,
        KvGqa,
        Neox,
        ArchPath::TestFixture { rope: Neox },
        WholeVector,
    ),
    ArchProfile::new(
        "ferroxtestmoe",
        TextGeneration,
        TestFixture,
        KvGqa,
        Neox,
        ArchPath::TestFixture { rope: Neox },
        WholeVector,
    ),
    ArchProfile::new(
        "ferroxtestmixed",
        TextGeneration,
        TestFixture,
        KvGqa,
        Neox,
        ArchPath::TestFixture { rope: Neox },
        WholeVector,
    ),
];
