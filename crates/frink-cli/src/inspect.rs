//! `frink inspect`: what a checkpoint is, from its header alone.

use frink_gguf::ShardedGguf;

/// Tensors printed before the rest are only counted, without `--all`.
const SHOWN: usize = 20;

pub(crate) fn run(path: &str, all: bool) -> anyhow::Result<()> {
    let file = ShardedGguf::open(path)?;
    if std::path::Path::new(path).is_dir() {
        // The first "shard" is the metadata and widened tensors; the rest
        // are the safetensors files.
        println!(
            "Hugging Face directory, read as the converter's GGUF: {} safetensors file(s)",
            file.shard_count() - 1
        );
    } else if file.shard_count() > 1 {
        println!("Split GGUF: {} shards", file.shard_count());
        for p in file.shard_paths() {
            println!("  {}", p.display());
        }
    }
    for line in header(&file) {
        println!("{line}");
    }
    println!("Tensor count: {}", file.tensor_count());
    for line in tensors(&file, all) {
        println!("{line}");
    }
    Ok(())
}

/// A line a tensor, and how many are left out.
fn tensors(file: &ShardedGguf, all: bool) -> Vec<String> {
    let shown = if all { usize::MAX } else { SHOWN };
    let listed = file.tensors().take(shown);
    let mut lines: Vec<String> = listed
        .map(|(_, t)| format!("  {:<40} {:?} {:?}", t.name, t.shape, t.dtype))
        .collect();
    let rest = file.tensor_count() - lines.len();
    if rest > 0 {
        lines.push(format!("  ... and {rest} more (--all lists them)"));
    }
    lines
}

/// The lines about the model, one for each key the file has. The
/// architecture is the name a reader looks up in
/// `docs/reference/models.md`.
fn header(file: &ShardedGguf) -> Vec<String> {
    let arch = file.metadata_str("general.architecture");
    let context = arch.and_then(|a| file.metadata_u64(&format!("{a}.context_length")));
    [
        file.metadata_str("general.name")
            .map(|name| format!("Model name: {name}")),
        arch.map(|arch| format!("Architecture: {arch}")),
        context.map(|n| format!("Trained context: {n} tokens")),
    ]
    .into_iter()
    .flatten()
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_lists_every_tensor() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../frink-models/tests/fixtures/deepseek4_tiny.gguf"
        );
        let file = ShardedGguf::open(path).expect("a fixture");
        let (some, all) = (tensors(&file, false), tensors(&file, true));
        assert_eq!(some.len(), SHOWN + 1);
        assert!(some[SHOWN].contains("--all"), "{}", some[SHOWN]);
        assert_eq!(all.len(), file.tensor_count());
        assert!(all.iter().any(|l| l.contains("output_hc_fn")));
    }

    #[test]
    fn the_header_names_the_architecture_and_the_context() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../frink-models/tests/fixtures/qwen35_tiny.gguf"
        );
        let lines = header(&ShardedGguf::open(path).expect("a fixture"));
        assert!(
            lines.contains(&"Architecture: qwen35".to_string()),
            "{lines:?}"
        );
        assert!(
            lines.iter().any(|l| l.starts_with("Trained context: ")),
            "{lines:?}"
        );
    }
}
