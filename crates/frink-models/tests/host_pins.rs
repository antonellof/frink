//! `pin_host_backend` is for a test binary that runs on the host alone.
//! In a crate's `src` it would turn the devices off for every unit test
//! beside it, for good, and which of them lost its device would depend on
//! the order they ran in (#1203). Those take a `HostScope`.

use std::path::{Path, PathBuf};

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

#[test]
fn no_crate_pins_the_process_to_the_host_from_its_own_source() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut files = Vec::new();
    for entry in std::fs::read_dir(crates).unwrap() {
        let src = entry.unwrap().path().join("src");
        if src.is_dir() {
            rust_files(&src, &mut files);
        }
    }
    let mut definitions = 0;
    let mut calls = Vec::new();
    for path in files {
        let text = std::fs::read_to_string(&path).unwrap();
        for (n, line) in text.lines().enumerate() {
            if line.contains("fn pin_host_backend()") {
                definitions += 1;
            } else if line.contains("pin_host_backend()") {
                calls.push(format!("{}:{}", path.display(), n + 1));
            }
        }
    }
    assert_eq!(definitions, 1, "the scan reads the file that defines it");
    assert!(calls.is_empty(), "take a HostScope instead: {calls:#?}");
}
