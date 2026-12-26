//! A model file: its header and tensor table, then what the loader reads
//! from the metadata before any weight.
#![no_main]
use std::io::Write;

use frink_gguf::GgufFile;
use frink_models::{tokenizer::{GgufBpeTokenizer, GgufSpmTokenizer}, ModelConfig};

libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    let mut file = tempfile::NamedTempFile::new().unwrap();
    file.write_all(data).unwrap();
    let Ok(gguf) = GgufFile::open(file.path()) else {
        return;
    };
    for t in &gguf.tensors {
        let _ = (t.element_count(), t.byte_len(), t.ne());
        let _ = gguf.tensor_bytes(&t.name);
    }
    let _ = ModelConfig::from_gguf(&gguf);
    let _ = GgufBpeTokenizer::from_gguf(&gguf);
    let _ = GgufSpmTokenizer::from_gguf(&gguf);
});
