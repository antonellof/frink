//! The catalog rows that never reach the generic decoder
//! (`crate::arch`): frink-only alias strings, dedicated engines,
//! hybrid stacks with their own engine, deferred scopes and the test
//! fixtures.

use super::catalog::{dedicated, deferred_scope, prof};
use super::triage::NO_UPSTREAM_ARCH;
use super::{ArchPath, ArchProfile, ArchScope, DecoderFamily, MemoryKind, QkNormStyle};
use crate::config::RopeLayout;

/// The dedicated, hybrid, deferred and test-fixture rows.
pub(super) fn dedicated_and_deferred(v: &mut Vec<ArchProfile>) {
    use crate::config::RopeLayout::*;
    use ArchScope::*;
    use DecoderFamily::*;
    use MemoryKind::*;
    use QkNormStyle::*;

    // The three frink-only alias rows. Refused as STRINGS, not
    // triaged as architectures: libllama refuses all three outright
    // and every real checkpoint of all three declares `llama`. See
    // `NO_UPSTREAM_ARCH` for the three measurements. Note the
    // `dedicated` helper gives them NORM RoPE, which is at least the
    // layout of the graph they claim to be; they had NEOX while
    // sitting on the generic path.
    for n in ["mistral", "mixtral", "yi"] {
        v.push(dedicated(n, NO_UPSTREAM_ARCH));
    }
    v.push(dedicated(
        "glm-dsa",
        "use frink_models::glm52_decoder / glm52_gguf_loader (DSA), not the generic GQA Decoder",
    ));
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
    v.push(dedicated(
        "deepseek4",
        "DeepSeek V4 needs CSA/HCA + mHC assembly; generic GQA Decoder is not valid",
    ));
    v.push(dedicated(
        "kimi-linear",
        "use frink_models::kimi_decoder / kimi_loader, not the generic GQA Decoder",
    ));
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
    v.push(dedicated(
        "kimi-k3",
        "use frink_models::kimi_decoder / kimi_loader, not the generic GQA Decoder. \
         Upstream's own graph (src/models/kimi-k3.cpp:3-12, new since the 2026-08-04 \
         pin) is kimi-linear's KDA + MLA hybrid plus five things it lists itself: \
         cross-layer residual attention, a latent MoE, a `situ` activation in place of \
         SwiGLU everywhere, a sigmoid gate on the MLA output, and a full-rank KDA gate",
    ));
    // Landed upstream after the pin, each needing an attention this
    // engine does not have; `dedicated` rather than a triaged
    // generic row because the generic decoder is not a candidate.
    v.push(dedicated(
        "bailingmoe3",
        "MLA and KDA in one model (src/models/bailingmoe3.cpp:5-14: the `_mla` key \
         lengths, `attention.kv_lora_rank`, an SSM conv kernel and `kda.head_dim`). \
         The MLA half is frink_models::mla; the KDA half is a linear-attention block \
         the gated-delta-net seam does not cover, and the two alternate by layer",
    ));
    v.push(dedicated(
        "dots3note",
        "a DSA indexer in front of an absorbed MLA (src/models/dots3note.cpp:2-3 \
         includes llama-kv-cache-dsa.h; its own header says it is deepseek32.cpp's \
         indexer with step35.cpp's head-wise output gate). frink's DSA lives in the \
         GLM-5.2 engine and its MLA in frink_models::mla; this needs the pair plus \
         the gate",
    ));
    v.push(dedicated(
        "hy_v4",
        "independent hyper-connections: several residual streams reduced before each \
         layer and redistributed after (src/models/hy-v4.cpp:6-8, the DeepSeek-V4 \
         hyper-connection layout without the comb term), over a DSA cache. Every \
         decoder here carries ONE residual stream",
    ));
    // Landed upstream after the 2026-09-19 pin (`5b59b83`), read on
    // 2026-10-28 against `604cc430`. Both are `deepseek4`'s family
    // or `glm-dsa`'s, so the generic decoder is not a candidate.
    v.push(dedicated(
        "deepseek41",
        "DeepSeek-V4.1-Flash: `deepseek4`'s CSA/HCA compressed attention and mHC residual \
         streams (refused above) plus per-layer KV and top-k SOURCE layers \
         (src/models/deepseek41.cpp:31-66, `attention.kv_source_layers`) and an Engram \
         n-gram hash memory (`:84-149`, qwen4exp's PLE hash with one constant set per \
         layer). It also changes `build_moe_ffn` for itself alone \
         (llama-graph.cpp:2353-2358, `weights / (sum + 1e-20)` in place of the F16 clamp)",
    ));
    v.push(dedicated(
        "glm5-next",
        "GLM-5.3-Flash: a KDA (linear attention) and nope-MLA hybrid with a k-pool DSA \
         indexer and mHC residual streams (src/models/glm5-next.cpp:4-5,15-49). frink's \
         DSA lives in the GLM-5.2 engine and has neither KDA nor k-pool compression nor \
         several residual streams; `llama-graph.cpp:2023,2449` also send it to \
         `ggml_swiglu_clamp` (the gate clamped before the SiLU)",
    ));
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
    for n in ["inkling2", "inkling2_loop"] {
        v.push(dedicated(
            n,
            "use load_inkling2_engine_from_path / ServedEngine::Inkling2",
        ));
    }
    v.push(dedicated(
        "hy_v4_flash",
        "`hy_v4`'s independent hyper-connections (src/models/hy-v4-flash.cpp:543-626, \
         several residual streams) plus a gated MLA with sinks (`:813-912`), a pooled \
         lightning indexer (`:715-811`), a latent MoE (`:914-955`) and `deepseek41`'s \
         Engram n-gram memory (`:337-391,457-513`). Every decoder here carries ONE residual \
         stream",
    ));
    v.push(dedicated(
        "kimi-k31",
        "Kimi-K3 (refused above) with a gated DSA on its full-attention layers \
         (src/models/kimi-k31.cpp:7-13,563-605): KDA recurrent layers, cross-layer residual \
         attention, `situ`, a sigmoid MLA output gate and a latent MoE, plus a lightning \
         indexer top-k",
    ));
    v.push(dedicated(
        "mistral-large4",
        "an MLA with a DSA lightning indexer (src/models/mistral-large4.cpp:25-33,239-305, \
         `glm-dsa`'s family), a per-head `s * log(pos + 1) + b` scale on Q (`:190-199,345`), \
         learned RoPE frequencies shared across layers (`:90`), NoPE layers by \
         `rope_pattern` and cross-layer KV sharing (`:36-42`). frink's DSA lives in the \
         GLM-5.2 engine, which has none of the rest",
    ));
    v.push(dedicated(
        "metis16",
        "a recurrent-depth hybrid (src/models/metis16.cpp:32-35,117-386): Mamba2 and \
         attention layers run for several passes over shared weights, with multi-stream \
         hyper-connections, a depth-memory bank, per-pass QKV LoRA deltas, a latent MoE \
         routed on extra route features, and a continuation head",
    ));
    v.push(dedicated(
        "raon1",
        "`kimi-k3`'s family (src/models/raon1-mini.cpp:18-28,202-258,264-341): a gated delta \
         net with separate q/k/v short convolutions and a low-rank decay gate on the \
         recurrent layers, a nope MLA with a sigmoid output gate, DeepSeek-V4-style \
         hyper-connections with a Helmert-parametrised comb, and `situ` FFNs",
    ));
    v.push(dedicated(
        "xing4_0",
        "DeepSeek-V3's MLA and MoE (src/models/xing4-0.cpp:641-719) under four \
         hyper-connection residual streams with a Sinkhorn comb (`:440-577`, \
         `deepseek4`'s mHC without its compressed attention), averaged before the head \
         (`:797`). Every decoder here carries ONE residual stream",
    ));
    // `zaya1` is in llama.cpp's NEOX group (`llama_model_rope_type`).
    v.push(ArchProfile {
        rope: RopeLayout::Neox,
        ..dedicated(
            "zaya1",
            "a convolutional attention block with a delayed-value KV head and a recurrent \
         conv state (src/models/zaya1.cpp:130-238), an MLP router with a recurrent router \
         state and a skip class (`:240-283`), and learned residual scales; no attention \
         or MoE body here has any of the three",
        )
    });
    // Qwen3.5 dense (`qwen35`: 0.8B / 2B / 4B / 9B / 27B) left the
    // hybrid group on 2026-09-14: the gated delta net is a block
    // where attention would be (`crate::gdn`, `AttnShape::Gdn`,
    // decided by `gdn::recurrent_layers`), its full-attention layers
    // gate through a double-width `wq` (`attn_gate::
    // q_gate_interleaved`), per-head QK norm, partial IMROPE
    // (NEOX on text positions, `crate::mrope`), the pre-FFN norm
    // under `post_attention_norm` (`norm_sites`). Audited on
    // tests/qwen35_graphs.rs.
    // `qwen35moe` (Qwen3.5-35B-A3B, 122B-A10B, 397B-A17B) is the same
    // layers with `qwen2moe`'s FFN (`qwen35moe.cpp:496-538`: softmax,
    // `norm_w = true`, the shared expert scaled by its own sigmoid
    // gate), which the generic path has served since OLMoE.
    // `qwen3next` (Qwen3-Next-80B-A3B) is `qwen35moe`'s layers with
    // the V heads GROUPED over the K heads and beta / alpha in one
    // `ssm_ba` projection (`gdn::GROUPED_HEAD_ARCHITECTURES`,
    // `gdn::split_ba_rows`), plain NEOX RoPE with no sections
    // (llama-model.cpp:2678).
    for n in ["qwen35", "qwen35moe", "qwen3next"] {
        v.push(prof(
            n,
            TextGeneration,
            DecoderFamily::Hybrid,
            MemoryKind::Hybrid,
            Neox,
            ArchPath::GenericGqa { rope: Neox },
            PerHead,
        ));
    }
    // PLaMo-2 (`plamo2`: PLaMo-2 1B / 2B / 8B). Its own SSM block
    // where the KV count is zero (`crate::plamo2_ssm`, `ZeroKvLayer::
    // Plamo2`), attention elsewhere with a fused `attn_qkv`, the
    // per-head QK RMSNorm with a DISTINCT row per head
    // (`QkNormStyle::PerHeadDistinct`, `plamo2.cpp:92-93,163,166`),
    // NEOX RoPE (llama-model.cpp:2640), post-attention and post-FFN
    // norms, the Phi-3 fused `ffn_up`. `kq_scale` is `1/sqrt(v_dim)`
    // (`:171`), which is `1/sqrt(head_dim)` on every export
    // (`conversion/plamo.py:99-100` write one width for both); a file
    // whose two widths differ is refused (`crate::kv_head_dims`).
    // Audited on tests/plamo2_graphs.rs.
    v.push(prof(
        "plamo2",
        TextGeneration,
        DecoderFamily::Hybrid,
        MemoryKind::Hybrid,
        Neox,
        ArchPath::GenericGqa { rope: Neox },
        PerHeadDistinct,
    ));
    // `lfm2` left the hybrid group on 2026-09-14: its recurrent
    // block is a short convolution at the attention site
    // (`crate::shortconv`), served on the generic path with a
    // per-head QK norm (`lfm2.cpp:74-75`) and NEOX RoPE
    // (llama-model.cpp:2666). `lfm2moe` shares its graph
    // (`models.h:1899`) and followed on the same seam.
    // `lfm3` (2026-10-28) is the same layer stack (`llm_build_lfm_
    // base`) with a per-head QK RMS norm (`lfm3.cpp:70-71`) and NEOX
    // RoPE (`llama_model_rope_type` puts LLM_ARCH_LFM3 in the NEOX
    // group, `tests/rope_layout.rs`).
    for n in ["lfm2", "lfm2moe", "lfm3"] {
        v.push(prof(
            n,
            TextGeneration,
            DecoderFamily::Hybrid,
            MemoryKind::Hybrid,
            Neox,
            ArchPath::GenericGqa { rope: Neox },
            PerHead,
        ));
    }
    // `mamba` and `mamba2` (Mamba-130M to 2.8B, FalconMamba-7B;
    // Mamba-Codestral-7B) left the recurrent group on 2026-09-14:
    // every layer is the one block and no FFN
    // (`layer_shapes::pure_recurrent_block`), served by `crate::mamba1` /
    // `crate::mamba2` on the generic path with head_dim 0 and no
    // attention anywhere. `jamba` (AI21 Jamba) left the hybrid
    // group with them: Mamba-1 where `head_count_kv` is 0
    // (`ZeroKvLayer::Mamba1`), attention with NO RoPE elsewhere
    // (`jamba.cpp:98`; `rope_layers` answers `Never`, the NEOX entry
    // below is a filler as `gpt2`'s), dense or MoE per layer by the
    // router's presence (`moe_interleave::
    // DENSE_LAYER_BY_ROUTER_ABSENCE`). Audited on
    // tests/mamba_graphs.rs.
    for n in ["mamba", "mamba2"] {
        v.push(prof(
            n,
            TextGeneration,
            DecoderFamily::Recurrent,
            MemoryKind::Recurrent,
            Neox,
            ArchPath::GenericGqa { rope: Neox },
            WholeVector,
        ));
    }
    v.push(prof(
        "jamba",
        TextGeneration,
        DecoderFamily::Hybrid,
        MemoryKind::Hybrid,
        Neox,
        ArchPath::GenericGqa { rope: Neox },
        WholeVector,
    ));
    for n in ["rwkv6", "rwkv6qwen2", "rwkv7", "arwkv7"] {
        v.push(prof(
            n,
            TextGeneration,
            DecoderFamily::Recurrent,
            MemoryKind::Recurrent,
            Neox,
            ArchPath::DedicatedOnly {
                reason: "recurrent engine not yet on the serve path",
            },
            WholeVector,
        ));
    }
    v.push(prof(
        "t5",
        TextGeneration,
        EncoderDecoder,
        None,
        Neox,
        ArchPath::DedicatedOnly {
            reason: "T5 encoder-decoder engine not yet on the serve path",
        },
        WholeVector,
    ));
    for (n, scope, reason) in [
        (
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
        (
            "bert",
            DeferredEncoderEmbedding,
            "encoder; no output head, so never a decoder -- served by \
             frink_models::EmbeddingModel on /v1/embeddings",
        ),
        (
            "llama-embed",
            DeferredEncoderEmbedding,
            "embedding model: llama.cpp builds no output head for it \
             (llama-embed.cpp:3-5 -> llama.cpp:238-244), so there are no logits to \
             generate from; its pooled embedding is not yet checked against llama.cpp",
        ),
        (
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
        (
            "nomic-bert",
            DeferredEncoderEmbedding,
            "encoder; no output head, so never a decoder -- served by \
             frink_models::EmbeddingModel on /v1/embeddings",
        ),
        (
            "nomic-bert-moe",
            DeferredEncoderEmbedding,
            "encoder/embedding; deferred",
        ),
        (
            "neo-bert",
            DeferredEncoderEmbedding,
            "encoder/embedding; deferred",
        ),
        // Served since 2026-09-19 on the same encoder as `bert`
        // (ALiBi, GEGLU and two optional norms);
        // deferred from the DECODER path, which is where the
        // scope column speaks from -- it has no output head.
        (
            "jina-bert-v2",
            DeferredEncoderEmbedding,
            "encoder; no output head, so never a decoder -- served by \
             frink_models::EmbeddingModel on /v1/embeddings",
        ),
        // Served since 2026-09-19 on the same encoder as `bert`
        // (its rotation with `bert`'s FFN);
        // deferred from the DECODER path, which is where the
        // scope column speaks from -- it has no output head.
        (
            "jina-bert-v3",
            DeferredEncoderEmbedding,
            "encoder; no output head, so never a decoder -- served by \
             frink_models::EmbeddingModel on /v1/embeddings",
        ),
        (
            "eurobert",
            DeferredEncoderEmbedding,
            "encoder/embedding; deferred",
        ),
        (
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
            "bidirectional encoder (gemma-embedding.cpp:7 sets causal_attn = false),                  so it belongs on the embedding path -- but it runs GEMMA-3's block there,                  not BERT's, with symmetric SWA and two optional dense heads;                  deferred until the encoder path can carry that block",
        ),
        // Landed upstream after the 2026-09-19 pin, read on
        // 2026-10-28. `gemma-embedding2.cpp:7` sets `causal_attn =
        // false` exactly as its predecessor does.
        (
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
        (
            "clef",
            DeferredEncoderEmbedding,
            "decision model (src/models/clef.cpp:8-24): `qwen35`'s layers under a \
             routing + joint decision head, one score per token and no LM head; deferred \
             with the pooling scope",
        ),
        (
            "vllm-decision2",
            DeferredEncoderEmbedding,
            "decision model (src/models/vllm-decision2.cpp:7-15): `qwen3`'s layers under \
             an option/query decision head, one score per token and no LM head; deferred \
             with the pooling scope",
        ),
        (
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
        (
            "clef-omni",
            DeferredEncoderEmbedding,
            "decision model (src/models/clef-omni.cpp:4-9,93): Qwen3-VL-MoE's layers under \
             `clef`'s joint decision head, one score per span and no LM head, with no \
             memory; deferred with `clef`",
        ),
        (
            "kokoro",
            DeferredAudio,
            "text-to-speech (src/models/kokoro.cpp:32-131): an ALBERT-style phoneme encoder \
             with one shared layer and no LM head; the voice pipeline is in the mmproj; \
             deferred",
        ),
        (
            "tiny-voca",
            DeferredAudio,
            "text-to-speech (src/models/tiny-voca.cpp:5-8,95): a bidirectional phoneme \
             encoder with no KV cache; deferred",
        ),
        (
            "zonos3",
            DeferredAudio,
            "text-to-speech backbone (src/models/zonos3.cpp:4): its ten audio heads are in \
             the mmproj; deferred",
        ),
        (
            "moshi",
            DeferredAudio,
            "speech-to-speech backbone (src/models/moshi.cpp:3-4): the input rows mix text \
             and audio codes built by mtmd; deferred",
        ),
        ("yi-vl", DeferredMultimodal, "Yi vision-language; deferred"),
        ("qwen2vl", DeferredMultimodal, "vision-language; deferred"),
        ("qwen3vl", DeferredMultimodal, "vision-language; deferred"),
        ("qwen3vlmoe", DeferredMultimodal, "vision-language; deferred"),
        ("cogvlm", DeferredMultimodal, "vision-language; deferred"),
        ("chameleon", DeferredMultimodal, "multimodal; deferred"),
        ("hunyuan_vl", DeferredMultimodal, "vision-language; deferred"),
        ("paddleocr", DeferredMultimodal, "OCR multimodal; deferred"),
        ("hy_v3", DeferredMultimodal, "multimodal; deferred"),
        ("deepseek2-ocr", DeferredMultimodal, "OCR multimodal; deferred"),
        ("dream", DeferredDiffusion, "diffusion LM; deferred"),
        ("llada", DeferredDiffusion, "diffusion LM; deferred"),
        ("llada-moe", DeferredDiffusion, "diffusion LM; deferred"),
        ("rnd1", DeferredDiffusion, "diffusion LM; deferred"),
        (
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
        ("pockettts", DeferredAudio, "text-to-speech; deferred"),
        ("qwen3tts", DeferredAudio, "text-to-speech; deferred"),
        (
            "eagle3",
            EnumOnly,
            "speculative draft head; not a standalone decoder target",
        ),
        // A draft head, run by `crate::dflash` behind `-md`; on
        // its own it has no token table to decode from.
        (
            "dflash",
            EnumOnly,
            "speculative draft head; not a standalone decoder target (pass it as -md with \
             its target)",
        ),
        ("clip", EnumOnly, "quantize dummy only"),
        ("gptj", EnumOnly, "enum-only in llama.cpp factory gap"),
        ("(unknown)", EnumOnly, "llama.cpp unknown sentinel"),
    ] {
        v.push(deferred_scope(n, scope, reason));
    }
    v.push(prof(
        "gemma3n",
        TextGeneration,
        GemmaFamily,
        KvIswa,
        Neox,
        ArchPath::DedicatedOnly {
            reason: "gemma3n AltUp/Laurel tensors not implemented in the generic decoder",
        },
        PerHead,
    ));
    for n in ["ferroxtest", "ferroxtestmoe", "ferroxtestmixed"] {
        v.push(prof(
            n,
            TextGeneration,
            TestFixture,
            KvGqa,
            Neox,
            ArchPath::TestFixture { rope: Neox },
            WholeVector,
        ));
    }
}
