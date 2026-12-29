//! A file's MTP block as a file of its own, one layer deep.

use frink_gguf::{GgufValue, ShardedGguf};

use crate::config::ModelConfig;
use crate::loader::LoadError;

/// The view: `blk.<trunk>` is `blk.0`, the head's own norm, output head
/// and token table stand where the target's do, every key that has one
/// entry per block has the block's, and every other block is left out.
pub(super) fn one_layer(
    file: &ShardedGguf,
    arch: &str,
    whole: &ModelConfig,
) -> Result<ShardedGguf, LoadError> {
    let trunk = whole.n_layers;
    let block = format!("blk.{trunk}.");
    let own = |part: &str| {
        file.find_tensor(&format!("{block}nextn.{part}.weight"))
            .is_some()
    };
    let own_norm = own("shared_head_norm");
    let own_head = own("shared_head_head");
    let own_table = own("embed_tokens");
    // An output head tied to the target's table stays tied to that one
    // (`model.output`), not to the block's.
    let tied = file.find_tensor("output.weight").is_none();

    let names = |name: &str| -> Vec<String> {
        let one = |name: &str| vec![name.to_string()];
        if let Some(part) = name.strip_prefix(&block) {
            return match part {
                "nextn.shared_head_norm.weight" => one("output_norm.weight"),
                "nextn.shared_head_head.weight" => one("output.weight"),
                "nextn.embed_tokens.weight" => one("token_embd.weight"),
                _ if part.starts_with("nextn.") => Vec::new(),
                _ => one(&format!("blk.0.{part}")),
            };
        }
        match name {
            _ if name.starts_with("blk.") => Vec::new(),
            "output_norm.weight" if own_norm => Vec::new(),
            "output.weight" if own_head => Vec::new(),
            "token_embd.weight" if own_table && tied && !own_head => one("output.weight"),
            "token_embd.weight" if own_table => Vec::new(),
            _ => one(name),
        }
    };

    let key = |name: &str| format!("{arch}.{name}");
    let count = trunk + whole.n_mtp_blocks;
    // RoPE's sections are four whatever the block count is.
    let sections = key("rope.dimension_sections");
    let mut metadata: Vec<(String, GgufValue)> = file
        .metadata_keys()
        .filter(|name| name.starts_with(&key("")) && *name != sections)
        .filter_map(|name| match file.metadata(name)? {
            GgufValue::Array(items) if items.len() == count => Some((
                name.to_string(),
                GgufValue::Array(vec![items[trunk].clone()]),
            )),
            _ => None,
        })
        .collect();
    metadata.push((key("block_count"), GgufValue::U32(1)));
    metadata.push((key("nextn_predict_layers"), GgufValue::U32(0)));
    // The dense lead and the recurrent interval count from layer 0, and an
    // MTP block is past both (`qwen35.cpp:20-22`).
    for (name, value) in [
        ("leading_dense_block_count", 0),
        ("full_attention_interval", 1),
    ] {
        if name == "full_attention_interval" && !whole.has_recurrent_layers() {
            continue;
        }
        if name == "leading_dense_block_count" && file.metadata(&key(name)).is_none() {
            continue;
        }
        metadata.push((key(name), GgufValue::U32(value)));
    }
    // Whether the block slides, where a period or a default says so.
    let pattern = key("attention.sliding_window_pattern");
    if whole.sliding_window.is_some() && !metadata.iter().any(|(name, _)| *name == pattern) {
        let slides = whole.swa_layers.slides(trunk);
        metadata.push((pattern, GgufValue::Array(vec![GgufValue::Bool(slides)])));
    }
    Ok(file.view(names, &metadata)?)
}
