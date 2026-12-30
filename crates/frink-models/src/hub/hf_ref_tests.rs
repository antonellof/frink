use super::super::fetch::{check_path, Origin};
use super::super::HubFile;
use super::*;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("frink-hf-{tag}-{}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).unwrap();
        // As the folders in it are named.
        TempDir(dir.canonicalize().unwrap())
    }

    fn with(tag: &str, files: &[&str]) -> Self {
        let dir = Self::new(tag);
        for file in files {
            std::fs::write(dir.0.join(file), body(file)).unwrap();
        }
        dir
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).ok();
    }
}

/// What the stand-in for the Hub has in the file at `path`.
fn body(path: &str) -> Vec<u8> {
    let name = path.rsplit('/').next().unwrap();
    format!("the bytes of {name}").into_bytes()
}

struct Quiet;
impl Watch for Quiet {
    fn observe(&self, _: u64, _: Option<u64>) {}
}

fn files(names: &[&str]) -> Vec<String> {
    names.iter().map(|n| n.to_string()).collect()
}

fn pick(spec: &str, names: &[&str]) -> Result<String, String> {
    HfRef::parse(spec).pick(&files(names))
}

/// llama.cpp's `-hf user/repo:QUANT`. The tag is a quant label, not
/// a git revision, which is the opposite of what `repo:thing` means
/// nearly everywhere else.
#[test]
fn a_quant_tag_is_split_off_the_repo() {
    let r = HfRef::parse("TheBloke/Mixtral-8x7B-Instruct-v0.1-GGUF:Q4_K_M");
    assert_eq!(r.repo, "TheBloke/Mixtral-8x7B-Instruct-v0.1-GGUF");
    assert_eq!(r.quant.as_deref(), Some("Q4_K_M"));
    // Sent to the Hub whole it came back a bare 401.
    let r = HfRef::parse("bartowski/Llama-3.2-3B-Instruct-GGUF");
    assert_eq!(r.repo, "bartowski/Llama-3.2-3B-Instruct-GGUF");
    assert_eq!(r.quant, None);
    // A stray colon is not a tag.
    assert_eq!(HfRef::parse("owner/repo:").quant, None);
    assert_eq!(HfRef::parse("owner/repo:").repo, "owner/repo");
    assert_eq!(HfRef::parse(":Q4_K_M").quant, None);
}

#[test]
fn a_tag_is_a_whole_word_of_the_path_in_any_case() {
    let repo = [
        "BF16/m-BF16-00001-of-00002.gguf",
        "BF16/m-BF16-00002-of-00002.gguf",
        "m-F16.gguf",
        "m-UD-Q4_K_M.gguf",
        "m-q4_k_s.gguf",
        "m-Q8_0-v2.gguf",
    ];
    for (tag, want) in [
        ("f16", "m-F16.gguf"),
        ("BF16", "BF16/m-BF16-00001-of-00002.gguf"),
        ("Q4_K_M", "m-UD-Q4_K_M.gguf"),
        ("UD-Q4_K_M", "m-UD-Q4_K_M.gguf"),
        ("Q4_K_S", "m-q4_k_s.gguf"),
        ("Q8_0", "m-Q8_0-v2.gguf"),
    ] {
        assert_eq!(pick(&format!("a/b:{tag}"), &repo).unwrap(), want, "{tag}");
    }
    let error = pick("a/b:Q4_K", &repo).unwrap_err();
    assert!(
        error.contains(":Q4_K.") && error.contains("m-UD-Q4_K_M.gguf"),
        "{error}"
    );
    // A later part without the first is no model.
    assert!(pick("a/b", &["m-Q8_0-00002-of-00002.gguf"]).is_err());
    // The folder alone does not carry the tag: `(^|[-./])TAG[.-]`.
    assert!(pick("a/b:Q5_K_M", &["Q5_K_M/model.gguf"]).is_err());
}

/// `find_best_model` with no tag: Q4_K_M, Q4_K, Q8_0, then what comes first.
#[test]
fn without_a_tag_the_choice_is_llama_cpps() {
    let mut repo = vec!["m-BF16.gguf", "m-Q8_0.gguf", "m-Q4_K.gguf", "m-Q4_K_M.gguf"];
    for want in ["m-Q4_K_M.gguf", "m-Q4_K.gguf", "m-Q8_0.gguf", "m-BF16.gguf"] {
        assert_eq!(pick("a/b", &repo).unwrap(), want);
        repo.retain(|name| *name != want);
    }
    assert!(pick("a/b", &repo).unwrap_err().contains("no GGUF at all"));
}

#[test]
fn projectors_drafts_and_matrices_are_not_the_model() {
    let helpers = [
        "Q4_K_M/mtp-m-Q4_K_M.gguf",
        "dflash-m-Q4_K_M.gguf",
        "dspark-m-Q4_K_M.gguf",
        "eagle3-m-Q4_K_M.gguf",
        "m-imatrix-Q4_K_M.gguf",
        "mmproj-m-Q4_K_M.gguf",
    ];
    assert!(pick("a/b:Q4_K_M", &helpers).is_err());
    assert!(pick("a/b", &helpers).is_err());
    let mut repo = helpers.to_vec();
    repo.push("z-Q4_K_M.gguf");
    assert_eq!(pick("a/b:Q4_K_M", &repo).unwrap(), "z-Q4_K_M.gguf");
}

#[test]
fn a_named_file_wins_and_any_part_stands_for_the_model() {
    let mut r = HfRef::parse("owner/repo:Q4_K_M");
    r.file = Some("exact-name.gguf".into());
    assert_eq!(r.resolve().unwrap(), "exact-name.gguf");
    r.file = Some("Q8/m-00002-of-00002.gguf".into());
    assert_eq!(r.resolve().unwrap(), "Q8/m-00001-of-00002.gguf");
}

/// What frink 0.89 left in a cache: whole files, a download that stopped,
/// and one part of a split model alone.
#[test]
fn offline_answers_from_whole_models_only() {
    let dir = TempDir::with(
        "offline",
        &[
            "m-Q4_K_M.gguf",
            "m-Q8_0.gguf",
            "m-Q5_K_M.gguf.partial",
            "m-Q6_K-00001-of-00002.gguf",
            "s-Q2_K-00001-of-00002.gguf",
            "s-Q2_K-00002-of-00002.gguf",
        ],
    );
    let find = |spec: &str| HfRef::parse(spec).resolve_in_dir(&dir.0);
    assert_eq!(
        find("org/repo:q4_k_m").unwrap(),
        dir.0.join("m-Q4_K_M.gguf")
    );
    assert_eq!(
        find("org/repo:Q2_K").unwrap(),
        dir.0.join("s-Q2_K-00001-of-00002.gguf")
    );
    let mut exact = HfRef::parse("org/repo");
    exact.file = Some("m-Q8_0.gguf".into());
    assert_eq!(
        exact.resolve_in_dir(&dir.0).unwrap(),
        dir.0.join("m-Q8_0.gguf")
    );
    for tag in ["Q5_K_M", "Q6_K", "Q3_K_M"] {
        let error = find(&format!("org/repo:{tag}")).unwrap_err();
        assert!(error.contains("--offline"), "{error}");
        assert!(error.contains(&format!("org/repo:{tag}")), "{error}");
        assert!(
            error.contains(&dir.0.display().to_string()),
            "{tag}: {error}"
        );
    }
    let missing = dir.0.join("nope");
    assert!(HfRef::parse("org/repo").resolve_in_dir(&missing).is_err());
}

/// Fetches `file` as `ensure_in` does, from the stand-in, and says which
/// files were asked for and from which byte.
fn fetch(dir: &TempDir, file: &str, strays: Strays) -> (Result<PathBuf, String>, Vec<String>) {
    let asked = std::cell::RefCell::new(Vec::new());
    let got = fetch_model(&Quiet, "a/b", file, &dir.0, strays, &|path, from| {
        asked.borrow_mut().push(format!("{path}@{from}"));
        let bytes = body(path);
        Ok(HubFile {
            total_bytes: Some(bytes.len() as u64),
            body: Box::new(std::io::Cursor::new(bytes[from as usize..].to_vec())),
            resumed: from > 0,
        })
    });
    (got, asked.into_inner())
}

#[test]
fn a_model_in_a_folder_is_found_again_by_its_path_in_the_repo() {
    let dir = TempDir::new("folder");
    let part = |no| format!("Q4_K_M/m-Q4_K_M-0000{no}-of-00002.gguf");
    let first = fetch(&dir, &part(2), Strays::Adopt).0.unwrap();
    assert!(first.ends_with("m-Q4_K_M-00001-of-00002.gguf"));
    let find = |spec: &str| HfRef::parse(spec).resolve_in_dir(&dir.0);
    assert_eq!(find("a/b").unwrap(), first);
    assert_eq!(find("a/b:Q4_K_M").unwrap(), first);
    assert_eq!(
        find_local(&dir.0, "a/b", &part(2)).as_ref(),
        Some(&first),
        "asked for again it is there"
    );
    assert_eq!(find_local(&dir.0, "c/b", &part(2)), None);

    // Someone deletes a part: neither way may hand out what is left.
    std::fs::remove_file(first.with_file_name("m-Q4_K_M-00002-of-00002.gguf")).unwrap();
    assert!(find("a/b:Q4_K_M").is_err());
    assert_eq!(find_local(&dir.0, "a/b", &part(1)), None);
}

/// frink 0.89 fetched one part of a split model into the cache.
#[test]
fn a_part_an_older_version_fetched_is_taken_over() {
    let parts = ["m-Q8_0-00001-of-00002.gguf", "m-Q8_0-00002-of-00002.gguf"];
    let dir = TempDir::with("stray", &parts[..1]);
    assert_eq!(find_local(&dir.0, "a/b", parts[0]), None);
    let (got, _) = fetch(&dir, parts[0], Strays::Refuse);
    assert!(got.unwrap_err().contains("already exists"));
    assert!(dir.0.join(parts[0]).is_file());

    let (got, asked) = fetch(&dir, parts[0], Strays::Adopt);
    let first = got.unwrap();
    // Both sizes, and then the second part alone.
    let size_of = |part: &str| format!("{part}@0");
    assert_eq!(
        asked,
        [size_of(parts[0]), size_of(parts[1]), size_of(parts[1])]
    );
    assert!(!dir.0.join(parts[0]).exists());
    for part in parts {
        let saved = std::fs::read(first.with_file_name(part)).unwrap();
        assert_eq!(saved, body(part), "{part}");
    }

    // One of another size is not that part.
    let dir = TempDir::new("stray-other");
    std::fs::write(dir.0.join(parts[0]), b"other").unwrap();
    let first = fetch(&dir, parts[0], Strays::Adopt).0.unwrap();
    assert_eq!(std::fs::read(first).unwrap(), body(parts[0]));
    assert_eq!(std::fs::read(dir.0.join(parts[0])).unwrap(), b"other");
}

#[test]
fn a_download_an_older_version_left_half_done_goes_on() {
    let dir = TempDir::new("partial");
    std::fs::write(dir.0.join("m.gguf.partial"), &body("m.gguf")[..5]).unwrap();
    let (got, asked) = fetch(&dir, "m.gguf", Strays::Adopt);
    assert_eq!(asked, ["m.gguf@5"]);
    assert_eq!(std::fs::read(got.unwrap()).unwrap(), body("m.gguf"));
    let left: Vec<_> = std::fs::read_dir(&dir.0).unwrap().collect();
    assert_eq!(left.len(), 1, "{left:?}");
}

/// `frink download` takes what is not a model too, from the top of a repo.
#[test]
fn another_kind_of_file_keeps_its_name() {
    let dir = TempDir::new("kinds");
    let (got, _) = fetch(&dir, "model.safetensors", Strays::Refuse);
    assert!(got.unwrap().ends_with("model.safetensors"));
    let find = |file| find_local(&dir.0, "a/b", file);
    assert!(find("model.safetensors").is_some());
    for bad in ["onnx/model.onnx", "../model.safetensors", ".netrc"] {
        assert!(fetch(&dir, bad, Strays::Refuse).0.is_err(), "{bad}");
        assert_eq!(find(bad), None, "{bad}");
    }
}

/// The file in a download's folder is data: a path in it that leads out
/// of the folder is no model.
#[test]
fn a_folder_that_names_a_file_outside_it_is_not_a_model() {
    let dir = TempDir::with("origin", &["evil.gguf"]);
    let folder = dir.0.join("m-12345678");
    std::fs::create_dir(&folder).unwrap();
    let origin = r#"{"repo":"a/b","file":"../evil.gguf","bytes":[1]}"#;
    std::fs::write(folder.join(Origin::FILE), origin).unwrap();
    assert!(check_path("../evil.gguf").is_err());
    let names: Vec<_> = cached_models(&dir.0).into_iter().map(|m| m.0).collect();
    assert_eq!(names, ["evil.gguf"], "the one beside the folder");
}
