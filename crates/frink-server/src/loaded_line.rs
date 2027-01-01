//! What the log says of a checkpoint once it is loaded.

use crate::model;

pub(crate) fn log(loaded: &model::LoadedModel) {
    match loaded {
        model::LoadedModel::Gguf(g) => tracing::info!(
            "loaded GGUF model '{}' (synthetic={}, tokenizer={})",
            g.decoder.config.name,
            g.is_synthetic,
            g.tokenizer.kind()
        ),
        model::LoadedModel::Kimi(k) => tracing::info!(
            "loaded Kimi K3 checkpoint (tokenizer={} base tokens)",
            k.tokenizer.vocab_size()
        ),
        model::LoadedModel::Mla(m) => tracing::info!(
            "loaded MLA GGUF '{}' (tokenizer={})",
            m.name,
            m.tokenizer.kind()
        ),
        model::LoadedModel::Gemma4(m) => tracing::info!(
            "loaded {} GGUF '{}' (tokenizer={})",
            m.engine.hp.family(),
            m.name,
            m.tokenizer.kind()
        ),
        model::LoadedModel::MlaDsa(g) => tracing::info!(
            "loaded {} GGUF '{}' (tokenizer={})",
            g.engine.hp.name,
            g.name,
            g.tokenizer.kind()
        ),
        model::LoadedModel::Inkling2(m) => tracing::info!(
            "loaded Inkling 2 GGUF '{}' (tokenizer={})",
            m.name,
            m.tokenizer.kind()
        ),
        model::LoadedModel::Deepseek4(m) => tracing::info!(
            "loaded DeepSeek-V4 GGUF '{}' (tokenizer={}, experts {})",
            m.name,
            m.tokenizer.kind(),
            if m.engine.expert_store().is_some() {
                "streamed"
            } else {
                "resident"
            }
        ),
        model::LoadedModel::Zaya1(m) => tracing::info!(
            "loaded ZAYA1 GGUF '{}' (tokenizer={}, experts {})",
            m.name,
            m.tokenizer.kind(),
            if m.engine.expert_store().is_some() {
                "streamed"
            } else {
                "resident"
            }
        ),
        model::LoadedModel::Metis16(m) => tracing::info!(
            "loaded Metis 1.6 GGUF '{}' (tokenizer={}, experts {})",
            m.name,
            m.tokenizer.kind(),
            if m.engine.expert_store().is_some() {
                "streamed"
            } else {
                "resident"
            }
        ),
        model::LoadedModel::Rwkv(m) => tracing::info!(
            "loaded RWKV GGUF '{}' (tokenizer={})",
            m.name,
            m.tokenizer.kind()
        ),
        model::LoadedModel::Nemochonk(m) => tracing::info!(
            "loaded NemoChonk GGUF '{}' (tokenizer={}, experts {})",
            m.name,
            m.tokenizer.kind(),
            if m.engine.expert_store().is_some() {
                "streamed"
            } else {
                "resident"
            }
        ),
        model::LoadedModel::Qwen4exp(m) => tracing::info!(
            "loaded Qwen4 GGUF '{}' (tokenizer={}, experts {})",
            m.name,
            m.tokenizer.kind(),
            if m.engine.expert_store().is_some() {
                "streamed"
            } else {
                "resident"
            }
        ),
        model::LoadedModel::Glm5Next(m) => tracing::info!(
            "loaded GLM-5.3-Flash GGUF '{}' (tokenizer={}, experts {})",
            m.name,
            m.tokenizer.kind(),
            if m.engine.expert_store().is_some() {
                "streamed"
            } else {
                "resident"
            }
        ),
        // `model::load_encoder_checkpoint` has already logged the
        // dimensions, the pooling rule and which endpoint serves it.
        model::LoadedModel::Encoder(_) => {}
    }
}
