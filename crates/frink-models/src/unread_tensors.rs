//! Tensors llama.cpp CREATES for an architecture and then never reads
//! in its graph, so a file carrying them is served with them ignored --
//! exactly as upstream serves it -- rather than refused as "a term the
//! graph is missing".
//!
//! `assert_every_tensor_consumed` is the loader's last gate, and it is
//! right to be strict: an unread tensor is usually a feature this
//! engine has not implemented. But llama.cpp itself has a few
//! `create_tensor(..., TENSOR_NOT_REQUIRED)` slots that no line of the
//! graph consumes, and for those the honest answer is the one upstream
//! gives: load, ignore, and say so here. Each row names the line
//! that creates the tensor, the line that would have read it and
//! passes `NULL` instead, and the fixture that MEASURED libllama's
//! logits byte-identical with and without it.
//!
//! This is not [`crate::mtp_blocks`]: those are whole blocks llama.cpp
//! skips by design (`TENSOR_SKIP`). These are single slots inside a
//! served layer.

use frink_gguf::ShardedGguf;

/// The suffixes llama.cpp leaves unread for `arch` (after `blk.N.`), or
/// an empty slice. Every row is stated in `crate::models`
/// (`TensorFacts::unread_layer_tensors`): `apertus`, `ernie4_5` and
/// `ernie4_5-moe` (#403 step 9f, with their lines and fixture evidence)
/// and `falcon-h1` (step 9i: `falcon-h1.cpp:91` creates
/// `attn_output.bias` `TENSOR_NOT_REQUIRED` and `build_attn` gets `NULL`
/// for `wo_b`, so a file that carries it loads and never adds it).
/// `cogvlm` is another case: its `vis_*` weights are required and read, but
/// only for image rows, which Frink refuses with the projector (#1254).
pub fn unread_layer_tensors(arch: &str) -> &'static [&'static str] {
    crate::models::ArchFacts::of(arch)
        .tensors
        .unread_layer_tensors
}

/// Marks every such tensor the file carries as deliberately unread, and
/// returns their names so the caller can log what was ignored.
pub fn note_unread_layer_tensors(file: &ShardedGguf, arch: &str, n_layers: usize) -> Vec<String> {
    note_unread_layer_tensors_for(file, unread_layer_tensors(arch), n_layers)
}

/// [`note_unread_layer_tensors`] given the row (`ArchFacts`).
pub(crate) fn note_unread_layer_tensors_for(
    file: &ShardedGguf,
    suffixes: &[&str],
    n_layers: usize,
) -> Vec<String> {
    let mut noted = Vec::new();
    for suffix in suffixes {
        for l in 0..n_layers {
            let name = format!("blk.{l}.{suffix}");
            // `find_tensor` already records the name as consumed; the
            // explicit note is here so the intent survives a change to
            // that accounting.
            if file.find_tensor(&name).is_some() {
                file.note_consumed(&name);
                noted.push(name);
            }
        }
    }
    noted
}

/// The model-level RoPE factor tensors a graph creates and never passes
/// to `ggml_rope_ext` (`crate::rope_factors::RopeFactors::Unread`):
/// `pangu-embed.cpp:91-100`, `falcon-h1.cpp:142-145` and `refact`'s
/// ALiBi graph. `pangu_embedded_rope_tiny.gguf` and
/// `falcon_h1_rope_tiny.gguf` carry nonzero factors, and libllama's
/// logits for each are byte-identical to the file without them
/// (`tests/pangu_embedded_graphs.rs`, `tests/falcon_h1_graphs.rs`).
/// Marks each one the file carries and returns their names.
pub fn note_unread_rope_factors(
    file: &ShardedGguf,
    rule: crate::rope_factors::RopeFactors,
) -> Vec<String> {
    if !matches!(rule, crate::rope_factors::RopeFactors::Unread(..)) {
        return Vec::new();
    }
    crate::rope_factors::ROPE_FACTOR_TENSORS
        .iter()
        .filter(|n| file.find_tensor(n).is_some())
        .map(|n| {
            file.note_consumed(n);
            n.to_string()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The table answers for its rows and for nobody else, and every
    /// suffix is a `.bias` -- a weight llama.cpp ignored would be a
    /// different finding -- or CogVLM's image rows' half of a layer, whole.
    #[test]
    fn only_the_tabled_rows_have_unread_slots_and_each_is_a_bias() {
        assert_eq!(
            unread_layer_tensors("apertus"),
            ["attn_q_norm.bias", "attn_k_norm.bias"]
        );
        for arch in ["ernie4_5", "ernie4_5-moe", "falcon-h1"] {
            assert_eq!(unread_layer_tensors(arch), ["attn_output.bias"], "{arch}");
        }
        for arch in ["llama", "qwen3", "arcee", "olmo2", "step35"] {
            assert!(unread_layer_tensors(arch).is_empty(), "{arch}");
        }
        for def in crate::models::REGISTRY {
            for s in def.facts.tensors.unread_layer_tensors {
                let image_row = def.names == ["cogvlm"] && s.starts_with("vis_");
                assert!(s.ends_with(".bias") || image_row, "{:?}: {s}", def.names);
            }
        }
    }
}
