//! A copy of a fixture whose numbers leave their range on any backend: a
//! NaN in the embedding of one token, or of all. What a caller makes of
//! such a row is then tested through the real loader and every layer
//! (#1205). Included by path from the server's and the CLI's tests too.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

/// Removed when dropped.
pub struct Poisoned(PathBuf);

impl Poisoned {
    pub fn path(&self) -> &str {
        self.0.to_str().expect("a UTF-8 temporary path")
    }
}

impl Drop for Poisoned {
    fn drop(&mut self) {
        std::fs::remove_file(&self.0).ok();
    }
}

/// `token` `None` for every token. The file's `token_embd.weight` is F32,
/// F16 or Q8_0, each block of which has a scale.
pub fn poisoned(path: &str, token: Option<usize>) -> Poisoned {
    static COPIES: AtomicU64 = AtomicU64::new(0);
    let file = frink_gguf::ShardedGguf::open(path).expect("the fixture opens");
    let info = file.find_tensor("token_embd.weight").expect("an embedding");
    let (nan, every) = match info.dtype {
        frink_gguf::GgmlType::F32 => (f32::NAN.to_le_bytes().to_vec(), 4),
        frink_gguf::GgmlType::F16 => (0x7e00u16.to_le_bytes().to_vec(), 2),
        frink_gguf::GgmlType::Q8_0 => (0x7e00u16.to_le_bytes().to_vec(), 34),
        other => panic!("{path}: {other:?}"),
    };
    let (_, range) = file.tensor_mapped_range("token_embd.weight").unwrap();
    // The tensor's own rows: a padded vocabulary has more than the tokenizer.
    let width = range.len() / info.shape[1] as usize;
    let bad = match token {
        Some(t) => range.start + t * width..range.start + (t + 1) * width,
        None => range,
    };
    let mut bytes = std::fs::read(path).unwrap();
    for value in bytes[bad].chunks_exact_mut(every) {
        value[..nan.len()].copy_from_slice(&nan);
    }
    let n = COPIES.fetch_add(1, Ordering::Relaxed);
    let name = format!("frink-poisoned-{}-{n}.gguf", std::process::id());
    let copy = std::env::temp_dir().join(name);
    std::fs::write(&copy, bytes).unwrap();
    Poisoned(copy)
}
