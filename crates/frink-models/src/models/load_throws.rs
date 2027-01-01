//! Throws several graphs share, for their `HparamRules::load_checks`.

use frink_gguf::{GgufValue, TensorSource};

/// The `n_expert == 0` / `n_expert_used == 0` throw a MoE graph's
/// `load_arch_tensors` makes (`line`), for `HparamRules::load_checks`.
///
/// Both counts as `LLAMA_LOAD_LOCALS` sees them: the common loader reads
/// `expert_count` and `expert_used_count` OPTIONAL into zero-filled slots
/// (`llama-model.cpp:1413-1415`), so an absent key is 0, and an array
/// `expert_used_count` is read at layer 0 (`hparams.n_expert_used()`,
/// `llama-hparams.cpp:82`). With `n_expert > 0` the common loader's own
/// `GGML_ASSERT(n_expert_used_max > 0)` (`llama-model.cpp:1446`) aborts
/// first (measured on the `*_noused` fixtures), so the message names both.
/// Through `ModelConfig::from_gguf` that assert is
/// `crate::expert_counts` and refuses first there too (#655); this throw
/// is what is left for a file with no experts at all.
pub fn zero_expert_refusal(file: &dyn TensorSource, arch: &str, line: &str) -> Option<String> {
    let count = |suffix: &str| match file.metadata(&format!("{arch}.{suffix}")) {
        Some(frink_gguf::GgufValue::Array(items)) => items.first().and_then(|v| v.as_u64()),
        Some(v) => v.as_u64(),
        None => None,
    };
    let n_expert = count("expert_count").unwrap_or(0);
    let n_expert_used = count("expert_used_count").unwrap_or(0);
    (n_expert == 0 || n_expert_used == 0).then(|| {
        format!(
            "`{arch}.expert_count` is {n_expert} and `{arch}.expert_used_count` is \
             {n_expert_used} (an absent key is 0); {line} throws unless both are > 0, and \
             llama-model.cpp:1446 asserts the used count positive wherever there are experts"
        )
    })
}

/// A graph that views K and V with Q's head count over tensors or a cache
/// sized otherwise (`line`): a file with another K/V head count is one no
/// converter writes, and libllama aborts on it or reads other rows.
pub fn one_kv_head_a_head(file: &dyn TensorSource, arch: &str, line: &str) -> Option<String> {
    let of = |suffix: &str| file.metadata(&format!("{arch}.attention.{suffix}"));
    let counts = |v: &GgufValue| match v {
        GgufValue::Array(items) => items.iter().map(GgufValue::as_u64).collect(),
        one => vec![one.as_u64()],
    };
    let (kv, q) = (counts(of("head_count_kv")?), counts(of("head_count")?));
    let same = |a: usize| kv[a.min(kv.len() - 1)] == q[a.min(q.len() - 1)];
    let all = !kv.is_empty() && !q.is_empty() && (0..kv.len().max(q.len())).all(same);
    (!all).then(|| {
        format!(
            "`{arch}.attention.head_count_kv` is not the head count: the graph reads one K and \
             V head for each Q head ({line})"
        )
    })
}

/// The two softcap files a graph that reads only the FINAL softcap
/// answers differently from the generic loader, for
/// `HparamRules::load_checks`: an attention softcap, which the loader
/// would apply (`ScalingFacts::logit_softcap`) and `graph` never reads,
/// and a negative final cap, which `final_lines` apply (`!= 0.0f`) and
/// the loader drops (it keeps a positive one only). `beam`, `muse-spark`.
pub fn softcap_refusal(
    file: &dyn TensorSource,
    arch: &str,
    graph: &str,
    final_lines: &str,
) -> Option<String> {
    let key = |s: &str| format!("{arch}.{s}");
    for k in ["attention.logit_softcapping", "attn_logit_softcapping"] {
        if file.metadata(&key(k)).is_some() {
            return Some(format!(
                "`{arch}.{k}` is declared; {graph} never reads an attention softcap and frink \
                 would apply it"
            ));
        }
    }
    file.metadata_f32(&key("final_logit_softcapping"))
        .filter(|&c| c < 0.0)
        .map(|cap| {
            format!(
                "final_logit_softcapping is {cap}; {final_lines} applies a negative cap and \
                 frink applies only a positive one"
            )
        })
}

/// The graph's `GGML_ASSERT(n_embd_head == n_embd_head_v())` and
/// `GGML_ASSERT(n_embd_head == n_rot)` (`line`: `flint.cpp:91-92`,
/// `maion-coder.cpp:74-75`), all three at layer 0
/// (`llama-graph.cpp:1770`, `llama-hparams.h:503-512`), with the
/// defaults `llama-model.cpp:1741-1778` gives each key. A sliding
/// layer 0 takes the `_swa` widths.
pub fn head_width_refusal(file: &dyn TensorSource, arch: &str, line: &str) -> Option<String> {
    let key = |s: &str| format!("{arch}.{s}");
    let u = |s: &str| file.metadata_u64(&key(s));
    let n_embd = u("embedding_length")?;
    let n_head = match file.metadata(&key("attention.head_count"))? {
        GgufValue::Array(items) => items.first()?.as_u64()?,
        v => v.as_u64()?,
    };
    if n_head == 0 {
        return None;
    }
    let first_slides = match file.metadata(&key("attention.sliding_window_pattern")) {
        Some(GgufValue::Array(items)) => items.first().is_some_and(|v| {
            matches!(v, GgufValue::Bool(true)) || v.as_u64().is_some_and(|x| x != 0)
        }),
        _ => false,
    };
    let k_full = u("attention.key_length").unwrap_or(n_embd / n_head);
    let v_full = u("attention.value_length").unwrap_or(n_embd / n_head);
    let rot_full = u("rope.dimension_count").unwrap_or(k_full);
    let (k, v, rot) = if first_slides {
        (
            u("attention.key_length_swa").unwrap_or(k_full),
            u("attention.value_length_swa").unwrap_or(v_full),
            u("rope.dimension_count_swa").unwrap_or(rot_full),
        )
    } else {
        (k_full, v_full, rot_full)
    };
    (k != v || v != rot).then(|| {
        format!(
            "layer 0's key width {k}, value width {v} and rotary width {rot} differ: \
             {line} asserts all three equal"
        )
    })
}
