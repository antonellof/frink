//! A GGUF's `general.sampling.*` through the real loader: the keys a
//! checkpoint carries become the defaults it is served with, and one
//! this server cannot serve refuses the load by name.

use std::collections::BTreeMap;

use frink_gguf::{GgufFile, GgufValue, GgufWriter, TensorPlan};

/// A tiny llama fixture rewritten with `extra` metadata, at a path of
/// its own.
fn fixture_with(tag: &str, extra: &[(&str, GgufValue)]) -> std::path::PathBuf {
    let source = format!(
        "{}/../frink-models/tests/fixtures/llama_biases_tiny.gguf",
        env!("CARGO_MANIFEST_DIR")
    );
    let file = GgufFile::open(&source).expect("the fixture opens");
    let mut metadata: BTreeMap<String, GgufValue> = file
        .metadata
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    for (k, v) in extra {
        metadata.insert((*k).to_string(), v.clone());
    }
    let plan: Vec<TensorPlan> = file
        .tensors
        .iter()
        .map(|t| TensorPlan {
            name: t.name.clone(),
            shape: t.shape.clone(),
            dtype: t.dtype,
            byte_len: file.tensor_bytes(&t.name).expect("bytes").len(),
        })
        .collect();
    let path =
        std::env::temp_dir().join(format!("frink-sampling-{tag}-{}.gguf", std::process::id()));
    let out = std::fs::File::create(&path).expect("create");
    let mut w = GgufWriter::create(out, &metadata, plan).expect("header");
    for t in &file.tensors {
        w.write_tensor(&t.name, file.tensor_bytes(&t.name).expect("bytes"))
            .expect("tensor");
    }
    w.finish().expect("finish");
    path
}

/// **The file's keys are what the loaded model is served with.**
///
/// Sabotage: serve `flags_only()` from `load_gguf_file` instead of
/// `for_file`; this goes red.
#[test]
fn a_loaded_ggufs_sampling_keys_are_its_defaults() {
    let path = fixture_with(
        "keys",
        &[
            ("general.sampling.temp", GgufValue::F32(0.6)),
            ("general.sampling.top_k", GgufValue::I32(20)),
        ],
    );
    let loaded = crate::model::load_from_path(path.to_str().expect("utf-8")).expect("loads");
    std::fs::remove_file(&path).ok();
    assert_eq!(loaded.sampling.knobs.temperature, Some(0.6));
    assert_eq!(loaded.sampling.knobs.top_k, Some(20));
}

/// **A key this server cannot serve refuses the checkpoint**, naming
/// the file's keys rather than failing a request later.
#[test]
fn a_mirostat_gguf_is_refused_at_load() {
    let path = fixture_with(
        "mirostat",
        &[("general.sampling.mirostat", GgufValue::I32(2))],
    );
    let err = crate::model::load_from_path(path.to_str().expect("utf-8"))
        .err()
        .expect("refused")
        .to_string();
    std::fs::remove_file(&path).ok();
    assert!(err.contains("general.sampling"), "{err}");
    assert!(err.contains("mirostat"), "{err}");
}
