//! What is in the model directories, read from headers.

use std::path::{Path, PathBuf};

use frink_api::admin::HubSource;
use frink_gguf::{GgmlType, GgufFile, ShardName};
use frink_models::hub::fetch::Origin;

/// One checkpoint found on disk, described from its header.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Discovered {
    pub(crate) id: String,
    pub(crate) path: PathBuf,
    pub(crate) size_bytes: u64,
    pub(crate) arch: Option<String>,
    pub(crate) quant: Option<String>,
    pub(crate) context_length: Option<u64>,
    pub(crate) param_count: Option<u64>,
    /// Where it was downloaded from, when it has a folder that says so.
    pub(crate) source: Option<HubSource>,
    /// Which parts of a split model are not here, so that it cannot load.
    pub(crate) incomplete: Option<String>,
}

/// The directories `/admin/models` scans: the directory holding
/// `FRINK_MODEL_PATH`, plus `FRINK_MODEL_DIR` when set. Both, not
/// either -- an operator who points the server at one file and a
/// library at another expects to see both listed.
pub(crate) fn model_dirs() -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    let mut push = |dir: PathBuf| {
        if dir.is_dir() && !dirs.contains(&dir) {
            dirs.push(dir);
        }
    };
    if let Ok(dir) = std::env::var("FRINK_MODEL_DIR") {
        push(PathBuf::from(dir));
    }
    if let Ok(path) = std::env::var("FRINK_MODEL_PATH") {
        // The parent either way: for a `.gguf` file that is the library
        // directory, and for a Kimi-style checkpoint -- which *is* a
        // directory -- it is the directory that library sits in, which
        // is the one holding sibling checkpoints.
        if let Some(parent) = PathBuf::from(path).parent().map(Path::to_path_buf) {
            push(parent);
        }
    }
    dirs
}

/// llama.cpp's `general.file_type` enum, for the quantization *mix*
/// name (`Q4_K_M`) that no single tensor dtype can express.
///
/// Only the values whose meaning is unambiguous are mapped. An
/// unrecognized file type falls through to the dominant tensor dtype,
/// which is measured rather than looked up -- coarser (`Q4_K`, not
/// `Q4_K_M`) but never wrong.
fn file_type_name(ft: u64) -> Option<&'static str> {
    Some(match ft {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        _ => return None,
    })
}

/// The ggml name of one tensor dtype, for the fallback above.
fn ggml_type_name(t: GgmlType) -> Option<&'static str> {
    Some(match t {
        GgmlType::F32 => "F32",
        GgmlType::F16 => "F16",
        GgmlType::BF16 => "BF16",
        GgmlType::Q4_0 => "Q4_0",
        GgmlType::Q4_1 => "Q4_1",
        GgmlType::Q5_0 => "Q5_0",
        GgmlType::Q5_1 => "Q5_1",
        GgmlType::Q8_0 => "Q8_0",
        GgmlType::Q8_1 => "Q8_1",
        GgmlType::Q2K => "Q2_K",
        GgmlType::Q3K => "Q3_K",
        GgmlType::Q4K => "Q4_K",
        GgmlType::Q5K => "Q5_K",
        GgmlType::Q6K => "Q6_K",
        GgmlType::IQ4NL => "IQ4_NL",
        GgmlType::IQ4XS => "IQ4_XS",
        GgmlType::IQ1S => "IQ1_S",
        GgmlType::IQ2XXS => "IQ2_XXS",
        GgmlType::IQ3XXS => "IQ3_XXS",
        // Landed on main while this file was on a branch: the decode
        // tiers from `coverage-iq-tiers-published`.
        GgmlType::IQ2XS => "IQ2_XS",
        GgmlType::IQ2S => "IQ2_S",
        GgmlType::IQ3S => "IQ3_S",
        GgmlType::IQ1M => "IQ1_M",
        GgmlType::MXFP4 => "MXFP4",
        // Recognized and sized, no execution path. They still name the
        // checkpoint's quantization honestly, which is exactly what an
        // admin listing is for -- the refusal happens at load, not
        // here.
        GgmlType::TQ1_0 => "TQ1_0",
        GgmlType::TQ2_0 => "TQ2_0",
        GgmlType::NVFP4 => "NVFP4",
        GgmlType::Q1_0 => "Q1_0",
        GgmlType::Q2_0 => "Q2_0",
        GgmlType::PQ2_0 => "PQ2_0",
        GgmlType::PTQ1_0 => "PTQ1_0",
        // I32 is a routing table, not a weight format, and `Other` is
        // a tag this build does not recognize. Neither names the
        // checkpoint's quantization.
        GgmlType::I32 | GgmlType::I64 | GgmlType::Other(_) => return None,
    })
}

/// The quantization of a GGUF: its declared file type when that maps to
/// a name, otherwise the dtype most of its *weight* tensors use.
///
/// "Most" is counted by tensor, not by byte, and norms/embeddings are
/// not excluded -- this is a label for a human, and the dominant dtype
/// of a real checkpoint is unambiguous either way.
fn quant_of(file: &GgufFile) -> Option<String> {
    if let Some(name) = file
        .metadata_u64("general.file_type")
        .and_then(file_type_name)
    {
        return Some(name.to_string());
    }
    let mut counts: std::collections::HashMap<&'static str, usize> =
        std::collections::HashMap::new();
    for t in &file.tensors {
        if let Some(name) = ggml_type_name(t.dtype) {
            *counts.entry(name).or_default() += 1;
        }
    }
    counts
        .into_iter()
        .max_by_key(|(name, n)| (*n, *name))
        .map(|(name, _)| name.to_string())
}

fn file_size(path: &Path) -> u64 {
    std::fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

/// Total on-disk size of a checkpoint directory (a Kimi-style
/// checkpoint), one level deep. Not recursive: the real layout is flat,
/// and walking arbitrary depth from an HTTP handler is an invitation.
fn dir_size(dir: &Path) -> u64 {
    std::fs::read_dir(dir)
        .map(|entries| {
            entries
                .filter_map(|e| e.ok())
                .filter_map(|e| e.metadata().ok())
                .filter(|m| m.is_file())
                .map(|m| m.len())
                .sum()
        })
        .unwrap_or(0)
}

/// The parts of a split model after the one at `path`, those that exist.
fn later_parts(path: &Path) -> Vec<PathBuf> {
    let name = ShardName::parse(path);
    let parts = name
        .iter()
        .flat_map(|n| (2..=n.count).map(|no| n.sibling(no)));
    parts.filter(|part| part.exists()).collect()
}

/// The model at `path` on disk: a file, every part of a split one, or a
/// checkpoint directory.
pub(crate) fn model_size(path: &Path) -> u64 {
    if path.is_dir() {
        return dir_size(path);
    }
    file_size(path) + later_parts(path).iter().map(|p| file_size(p)).sum::<u64>()
}

/// Reads one `.gguf`'s header into a [`Discovered`].
///
/// For a split checkpoint this is called on shard 1 only; sibling
/// shards contribute their size and their tensor counts, and nothing
/// else -- every metadata key is required to agree across shards
/// anyway (see `frink_gguf::ShardedGguf`).
fn describe_gguf(id: String, path: &Path) -> Discovered {
    let siblings = later_parts(path);
    let size_bytes = model_size(path);
    // A stopped download, or files copied by hand.
    let incomplete = ShardName::parse(path).and_then(|name| {
        let missing = name.count.saturating_sub(1 + siblings.len() as u64);
        (missing > 0).then(|| {
            format!(
                "incomplete: {missing} of its {} files are missing",
                name.count
            )
        })
    });

    let Ok(file) = GgufFile::open(path) else {
        // Unreadable header: the file is listed (it exists, and hiding
        // it would leave the user wondering where it went) with every
        // derived field null.
        return Discovered {
            id,
            path: path.to_path_buf(),
            size_bytes,
            arch: None,
            quant: None,
            context_length: None,
            param_count: None,
            source: None,
            incomplete,
        };
    };

    let arch = file
        .metadata_str("general.architecture")
        .map(str::to_string);
    let context_length = arch
        .as_deref()
        .and_then(|a| file.metadata_u64(&format!("{a}.context_length")));
    let param_count = match file.metadata_u64("general.parameter_count") {
        Some(n) => Some(n),
        // The tensors of the missing files are not counted.
        None if incomplete.is_some() => None,
        None => {
            let mut total: u64 = file.tensors.iter().map(|t| t.n_elements() as u64).sum();
            for sibling in &siblings {
                match GgufFile::open(sibling) {
                    Ok(shard) => {
                        total += shard
                            .tensors
                            .iter()
                            .map(|t| t.n_elements() as u64)
                            .sum::<u64>()
                    }
                    // One unreadable shard makes the sum wrong, and a
                    // wrong parameter count is worse than none.
                    Err(_) => {
                        return Discovered {
                            id,
                            path: path.to_path_buf(),
                            size_bytes,
                            arch,
                            quant: quant_of(&file),
                            context_length,
                            param_count: None,
                            source: None,
                            incomplete,
                        }
                    }
                }
            }
            Some(total)
        }
    };

    Discovered {
        id,
        path: path.to_path_buf(),
        size_bytes,
        arch,
        quant: quant_of(&file),
        context_length,
        param_count,
        source: None,
        incomplete,
    }
}

/// True for a directory that looks like a Kimi K3 checkpoint (the one
/// non-GGUF shape `model::load_from_path` accepts).
fn is_checkpoint_dir(dir: &Path) -> bool {
    dir.join("model.safetensors.index.json").is_file()
}

/// Scans `dirs` for `.gguf` files, checkpoint directories, and the folders
/// that downloads of several files are kept in. Not recursive: no other
/// folder is looked into.
///
/// Continuation shards (`…-00002-of-00003.gguf`) are not listed
/// separately: one logical checkpoint is one entry, named by shard 1.
/// Ids collide across directories often enough to matter (two copies of
/// the same download), so a duplicate id is suffixed with the directory
/// it came from rather than silently dropping one of the two files.
pub(crate) fn discover(dirs: &[PathBuf]) -> Vec<Discovered> {
    let mut out: Vec<Discovered> = Vec::new();
    for dir in dirs {
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok()).map(|e| e.path()).collect();
        paths.sort();
        for path in paths {
            let (found, holder) = if !path.is_dir() {
                (gguf_entry(&path), dir.as_path())
            } else if is_checkpoint_dir(&path) {
                (checkpoint_entry(&path), dir.as_path())
            } else if let Some((first, from)) = Origin::read(&path) {
                let entry = gguf_entry(&first).map(|entry| Discovered {
                    source: Some(HubSource {
                        repo: from.repo,
                        file: from.file,
                    }),
                    ..entry
                });
                (entry, path.as_path())
            } else {
                continue;
            };
            if let Some(found) = found {
                let found = disambiguate(found, &out, holder);
                out.push(found);
            }
        }
    }
    out
}

fn checkpoint_entry(path: &Path) -> Option<Discovered> {
    Some(Discovered {
        id: path.file_name()?.to_str()?.to_string(),
        size_bytes: dir_size(path),
        path: path.to_path_buf(),
        arch: None,
        quant: None,
        context_length: None,
        param_count: None,
        source: None,
        incomplete: None,
    })
}

/// The entry of a `.gguf`; `None` for another file, and for shard 2..n of
/// a split checkpoint, which is part of shard 1's entry.
fn gguf_entry(path: &Path) -> Option<Discovered> {
    if path.extension()? != "gguf" {
        return None;
    }
    let shard = ShardName::parse(path);
    if shard.as_ref().is_some_and(|n| n.no != 1) {
        return None;
    }
    // `foo-00001-of-00003` reads badly as an id; use the shard prefix,
    // which is the checkpoint's real name.
    let id = match &shard {
        Some(name) => Path::new(&name.prefix).file_name()?.to_str()?,
        None => path.file_stem()?.to_str()?,
    };
    Some(describe_gguf(id.to_string(), path))
}

/// Keeps ids unique within one response. A collision means the same
/// filename in two scanned directories; suffixing with the directory
/// name keeps both addressable instead of hiding one.
fn disambiguate(mut found: Discovered, existing: &[Discovered], dir: &Path) -> Discovered {
    if !existing.iter().any(|d| d.id == found.id) {
        return found;
    }
    let dir_name = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("dir")
        .to_string();
    let base = format!("{}@{dir_name}", found.id);
    let mut candidate = base.clone();
    let mut n = 2;
    while existing.iter().any(|d| d.id == candidate) {
        candidate = format!("{base}-{n}");
        n += 1;
    }
    found.id = candidate;
    found
}

#[cfg(test)]
mod tests {
    use super::super::test_files::{build_gguf, Kv, TempDir};
    use super::*;

    #[test]
    fn known_file_types_win_over_the_dtype_fallback() {
        assert_eq!(file_type_name(15), Some("Q4_K_M"));
        assert_eq!(file_type_name(1), Some("F16"));
        // Deprecated / unknown enum values must not be invented.
        assert_eq!(file_type_name(4), None);
        assert_eq!(file_type_name(999), None);
    }

    #[test]
    fn tensor_dtype_names_cover_the_formats_this_build_decodes() {
        assert_eq!(ggml_type_name(GgmlType::Q4K), Some("Q4_K"));
        assert_eq!(ggml_type_name(GgmlType::IQ4XS), Some("IQ4_XS"));
        // Not a weight format, so not a quantization label.
        assert_eq!(ggml_type_name(GgmlType::I32), None);
        assert_eq!(ggml_type_name(GgmlType::Other(77)), None);
    }

    #[test]
    fn discovery_reads_arch_quant_context_and_parameters_from_the_header() {
        let dir = TempDir::new("headers");
        std::fs::write(
            dir.0.join("tiny-llama.gguf"),
            build_gguf(
                &[
                    ("general.architecture", Kv::Str("llama")),
                    ("general.file_type", Kv::U32(15)),
                    ("llama.context_length", Kv::U32(8192)),
                ],
                &[("blk.0.attn_q.weight", 64), ("output.weight", 32)],
            ),
        )
        .unwrap();

        let found = discover(std::slice::from_ref(&dir.0));
        assert_eq!(found.len(), 1);
        let m = &found[0];
        assert_eq!(m.id, "tiny-llama");
        assert_eq!(m.arch.as_deref(), Some("llama"));
        // The declared file type beats the dominant tensor dtype: it is
        // the only place the *mix* (`_M`) is stated at all.
        assert_eq!(m.quant.as_deref(), Some("Q4_K_M"));
        assert_eq!(m.context_length, Some(8192));
        assert_eq!(m.param_count, Some(96));
        assert!(m.size_bytes > 0);
    }

    #[test]
    fn a_header_without_a_file_type_falls_back_to_the_measured_dtype() {
        let dir = TempDir::new("nofiletype");
        std::fs::write(
            dir.0.join("plain.gguf"),
            build_gguf(
                &[("general.architecture", Kv::Str("qwen2"))],
                &[("blk.0.attn_q.weight", 32)],
            ),
        )
        .unwrap();
        let found = discover(std::slice::from_ref(&dir.0));
        assert_eq!(found[0].quant.as_deref(), Some("F32"));
        // No `{arch}.context_length` key means no answer, not a guess.
        assert_eq!(found[0].context_length, None);
    }

    #[test]
    fn an_unreadable_gguf_is_listed_with_null_fields_rather_than_hidden() {
        let dir = TempDir::new("corrupt");
        std::fs::write(dir.0.join("broken.gguf"), b"not a gguf at all").unwrap();
        let found = discover(std::slice::from_ref(&dir.0));
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].id, "broken");
        assert_eq!(found[0].arch, None);
        assert_eq!(found[0].quant, None);
        assert_eq!(found[0].param_count, None);
    }

    #[test]
    fn non_gguf_files_and_continuation_shards_are_not_separate_entries() {
        let dir = TempDir::new("shards");
        let header = build_gguf(
            &[("general.architecture", Kv::Str("llama"))],
            &[("blk.0.attn_q.weight", 32)],
        );
        std::fs::write(dir.0.join("big-00001-of-00002.gguf"), &header).unwrap();
        std::fs::write(dir.0.join("big-00002-of-00002.gguf"), &header).unwrap();
        std::fs::write(dir.0.join("notes.txt"), b"ignore me").unwrap();
        std::fs::write(dir.0.join("model.safetensors"), b"ignore me too").unwrap();

        let found = discover(std::slice::from_ref(&dir.0));
        assert_eq!(found.len(), 1, "{found:?}");
        // Named by the checkpoint, not by shard 1's filename.
        assert_eq!(found[0].id, "big");
        // Both shards contribute their bytes and their tensors.
        assert_eq!(found[0].size_bytes, 2 * header.len() as u64);
        assert_eq!(found[0].param_count, Some(64));
        assert_eq!(found[0].incomplete, None);
    }

    #[test]
    fn a_split_model_with_a_file_missing_says_so() {
        let dir = TempDir::new("missing-shards");
        let header = build_gguf(
            &[("general.architecture", Kv::Str("llama"))],
            &[("blk.0.attn_q.weight", 32)],
        );
        let put = |name: &str| std::fs::write(dir.0.join(name), &header).unwrap();
        put("big-00001-of-00003.gguf");
        put("big-00002-of-00003.gguf");
        // What a stopped download leaves is not the file.
        put("big-00003-of-00003.gguf.part");

        let found = discover(std::slice::from_ref(&dir.0));
        assert_eq!(found.len(), 1, "{found:?}");
        let why = found[0].incomplete.as_deref().unwrap();
        assert!(why.contains("1 of its 3 files"), "{why}");
        assert_eq!(found[0].param_count, None);
        assert_eq!(found[0].arch.as_deref(), Some("llama"));

        put("big-00003-of-00003.gguf");
        assert_eq!(discover(std::slice::from_ref(&dir.0))[0].incomplete, None);
    }

    #[test]
    fn a_checkpoint_directory_is_discovered_and_a_plain_one_is_not() {
        let dir = TempDir::new("dirs");
        let kimi = dir.0.join("kimi-k3");
        std::fs::create_dir_all(&kimi).unwrap();
        std::fs::write(kimi.join("model.safetensors.index.json"), b"{}").unwrap();
        std::fs::create_dir_all(dir.0.join("not-a-checkpoint")).unwrap();

        let found = discover(std::slice::from_ref(&dir.0));
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].id, "kimi-k3");
        // A safetensors checkpoint carries no GGUF header to read.
        assert_eq!(found[0].arch, None);
        assert!(found[0].size_bytes > 0);
    }

    #[test]
    fn the_same_filename_in_two_directories_stays_addressable() {
        let a = TempDir::new("dupa");
        let b = TempDir::new("dupb");
        let header = build_gguf(
            &[("general.architecture", Kv::Str("llama"))],
            &[("blk.0.attn_q.weight", 32)],
        );
        std::fs::write(a.0.join("model.gguf"), &header).unwrap();
        std::fs::write(b.0.join("model.gguf"), &header).unwrap();

        let found = discover(&[a.0.clone(), b.0.clone()]);
        assert_eq!(found.len(), 2);
        assert_ne!(found[0].id, found[1].id);
        assert_eq!(found[0].id, "model");
    }

    #[test]
    fn duplicate_ids_are_disambiguated_rather_than_dropped() {
        let first = Discovered {
            id: "model".into(),
            path: PathBuf::from("/a/model.gguf"),
            size_bytes: 1,
            arch: None,
            quant: None,
            context_length: None,
            param_count: None,
            source: None,
            incomplete: None,
        };
        let second = Discovered {
            path: PathBuf::from("/b/model.gguf"),
            ..first.clone()
        };
        let out = disambiguate(second, std::slice::from_ref(&first), Path::new("/b"));
        assert_eq!(out.id, "model@b");
        assert_ne!(out.id, first.id);
    }
}
