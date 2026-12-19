//! A GGUF as ggml's own writer lays it out: every tensor with four
//! dimensions, the missing ones 1 (`write_tensor_meta`, `gguf.cpp`).
//! `llama-quantize` writes every file that way. The fixtures come from
//! the Python writer, which stores the dimensions a tensor has, so none
//! of them shows it (#891).

mod common;

use std::collections::BTreeMap;

use common::{collect_gguf, graph_fixture_path, load_decoder, load_graph_fixture};
use frink_gguf::writer::{GgufWriter, TensorPlan};
use frink_gguf::{GgufFile, TensorSource, GGML_MAX_DIMS};
use frink_models::ModelConfig;

/// `file` again, every shape padded to four dimensions. `None` when a
/// tensor's size is unknown.
fn padded(file: &GgufFile) -> Option<Vec<u8>> {
    let metadata: BTreeMap<_, _> = file
        .metadata
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let plan = file
        .tensors
        .iter()
        .map(|t| {
            let mut shape = t.shape.clone();
            shape.resize(GGML_MAX_DIMS, 1);
            Some(TensorPlan {
                name: t.name.clone(),
                shape,
                dtype: t.dtype,
                byte_len: t.byte_len()?,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    let mut w = GgufWriter::create(Vec::new(), &metadata, plan).expect("header");
    for t in &file.tensors {
        w.write_tensor(&t.name, file.tensor_bytes(&t.name).unwrap())
            .unwrap();
    }
    Some(w.finish().unwrap())
}

/// Runs `then` on the padded copy of `file`, written to a file of its own.
fn with_padded<T>(file: &GgufFile, tag: &str, then: impl FnOnce(&std::path::Path) -> T) -> T {
    let path = std::env::temp_dir().join(format!("frink-padded-{}-{tag}.gguf", std::process::id()));
    std::fs::write(&path, padded(file).expect("every type has a size")).unwrap();
    let out = then(&path);
    std::fs::remove_file(&path).ok();
    out
}

/// Every fixture's tensors read the same from both layouts: what any
/// loader sees of them is the same.
#[test]
fn every_fixture_reads_the_same_with_its_dimensions_spelled_out() {
    let mut paths = Vec::new();
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    collect_gguf(dir.as_ref(), &mut paths);
    let mut compared = 0;
    for path in &paths {
        // A shard, or a header made to be refused, is not one whole file.
        let Ok(file) = GgufFile::open(path) else {
            continue;
        };
        if file.metadata.contains_key("split.count") {
            continue;
        }
        let name = path.file_stem().unwrap().to_string_lossy();
        with_padded(&file, &name, |p| {
            let again = GgufFile::open(p).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(again.tensors.len(), file.tensors.len(), "{name}");
            for (a, b) in again.tensors.iter().zip(&file.tensors) {
                assert_eq!((&a.name, &a.shape), (&b.name, &b.shape), "{name}");
            }
        });
        compared += 1;
    }
    assert!(compared > 300, "only {compared} fixtures were compared");
}

/// A dense and a routed model load from the padded layout and answer bit
/// for bit the same.
#[test]
fn a_model_with_its_dimensions_spelled_out_answers_the_same() {
    for name in ["dflash_target", "qwen3moe"] {
        let file = GgufFile::open(graph_fixture_path(name)).unwrap();
        let logits = |d: &frink_models::Decoder| {
            d.forward_batch(&common::GRAPH_PROMPT, 0, &mut common::graph_caches(d))
        };
        let got = with_padded(&file, &format!("run-{name}"), |p| {
            let config = ModelConfig::from_gguf(&GgufFile::open(p).unwrap()).unwrap();
            logits(&load_decoder(p, config))
        });
        assert_eq!(got, logits(&load_graph_fixture(name)), "{name}");
    }
}
