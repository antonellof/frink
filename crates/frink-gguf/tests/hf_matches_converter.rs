//! A Hugging Face directory read by `frink-gguf` against the GGUF the
//! pinned `convert_hf_to_gguf.py` wrote from the same directory.
//!
//! This is the evidence behind every row of `hf::ARCHS`: if the two
//! namespaces agree key for key and byte for byte, then everything
//! frink computes from the directory is what it computes from the
//! oracle's own GGUF, which `frink parity` checks against libllama.
//!
//! Needs a real checkpoint, so it is ignored by default:
//!
//! ```text
//! python convert_hf_to_gguf.py <dir> --outfile <dir>.gguf     # the pin's, defaults
//! FRINK_HF_DIR=<dir> FRINK_HF_GGUF=<dir>.gguf \
//!     cargo test -p frink-gguf --test hf_matches_converter -- --ignored
//! ```

use frink_gguf::ShardedGguf;

/// `general.*` keys the converter writes that only describe the
/// checkpoint (name, licence, tags: from the model card, by heuristic).
/// Every other `general.*` key is compared, because something computes
/// from it.
fn is_provenance(key: &str) -> bool {
    key.starts_with("general.")
        && !matches!(
            key,
            "general.architecture"
                | "general.type"
                | "general.file_type"
                | "general.quantization_version"
        )
        && !key.starts_with("general.sampling.")
}

#[test]
#[ignore = "needs FRINK_HF_DIR and FRINK_HF_GGUF (a checkpoint and the pin's conversion of it)"]
fn a_directory_reads_as_the_gguf_the_pinned_converter_wrote() {
    let dir = std::env::var("FRINK_HF_DIR").expect("FRINK_HF_DIR");
    let gguf = std::env::var("FRINK_HF_GGUF").expect("FRINK_HF_GGUF");
    let ours = ShardedGguf::open(&dir).expect("the directory must open");
    let theirs = ShardedGguf::open(&gguf).expect("the converted GGUF must open");

    // Metadata: the same keys, the same typed values. `Debug` of a
    // `GgufValue` carries the type and the shortest round-tripping
    // spelling of a float, so equal strings are equal values.
    let keys = |f: &ShardedGguf| -> Vec<String> {
        let mut k: Vec<String> = f
            .metadata_keys()
            .filter(|k| !is_provenance(k))
            .map(str::to_string)
            .collect();
        k.sort();
        k
    };
    let (ok, tk) = (keys(&ours), keys(&theirs));
    assert_eq!(ok, tk, "metadata key sets differ");
    for k in &tk {
        let a = format!("{:?}", ours.metadata(k).unwrap());
        let b = format!("{:?}", theirs.metadata(k).unwrap());
        assert!(
            a == b,
            "metadata '{k}' differs:\n ours  {:.200}\n theirs {:.200}",
            a,
            b
        );
    }

    // Tensors: the same names, dtypes, shapes and bytes.
    let mut names: Vec<String> = theirs.tensors().map(|(_, t)| t.name.clone()).collect();
    names.sort();
    let mut our_names: Vec<String> = ours.tensors().map(|(_, t)| t.name.clone()).collect();
    our_names.sort();
    assert_eq!(our_names, names, "tensor name sets differ");
    for n in &names {
        let (a, b) = (ours.find_tensor(n).unwrap(), theirs.find_tensor(n).unwrap());
        assert_eq!((a.dtype, &a.shape), (b.dtype, &b.shape), "tensor '{n}'");
        assert!(
            ours.tensor_bytes(n).unwrap() == theirs.tensor_bytes(n).unwrap(),
            "tensor '{n}' bytes differ"
        );
    }
    let tokenizer_keys = tk.iter().filter(|k| k.starts_with("tokenizer.")).count();
    eprintln!(
        "{} metadata keys ({tokenizer_keys} tokenizer.*) and {} tensors identical",
        tk.len(),
        names.len()
    );
}
