use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::Path;
use std::sync::Mutex;

use super::super::discover::discover;
use super::super::test_files::{build_gguf, Kv, TempDir};
use super::*;
use crate::tasks::TaskRegistry;
use frink_models::hub::fetch::{file_name, Destination, MAX_FILENAME_LEN};
use frink_models::hub::HubFile;

const REPO: &str = "owner/name-GGUF";
const PARTS: [&str; 3] = [
    "Q4/big-Q4-00001-of-00003.gguf",
    "Q4/big-Q4-00002-of-00003.gguf",
    "Q4/big-Q4-00003-of-00003.gguf",
];

/// Stands in for the Hub.
struct Hub {
    files: BTreeMap<String, Vec<u8>>,
    /// Every file asked for, and from which byte.
    asked: RefCell<Vec<(String, u64)>>,
    /// The connection to this file drops after so many bytes.
    drops: Option<(String, usize)>,
}

impl Hub {
    fn with(files: &[(&str, Vec<u8>)]) -> Self {
        Hub {
            files: files
                .iter()
                .map(|(path, bytes)| (path.to_string(), bytes.clone()))
                .collect(),
            asked: RefCell::default(),
            drops: None,
        }
    }

    /// The three parts, each telling itself from the others.
    fn split() -> Self {
        Self::with(&PARTS.map(|p| (p, part(p.as_bytes()[p.len() - 15]))))
    }

    fn open(&self, path: &str, from: u64) -> Result<HubFile, String> {
        self.asked.borrow_mut().push((path.to_string(), from));
        let bytes = self.files.get(path).ok_or(format!("no {path}: 404"))?;
        let mut rest = bytes[from as usize..].to_vec();
        if let Some((_, at)) = self.drops.as_ref().filter(|(of, _)| of == path) {
            rest.truncate(*at);
        }
        Ok(HubFile {
            body: Box::new(std::io::Cursor::new(rest)),
            total_bytes: Some(bytes.len() as u64),
            resumed: from > 0,
        })
    }

    fn fetch(&self, file: &str, dir: &TempDir) -> Result<(), String> {
        self.fetch_as(&task(), REPO, file, dir)
    }

    fn fetch_as(&self, task: &Task, repo: &str, file: &str, dir: &TempDir) -> Result<(), String> {
        let open = |path: &str, from| self.open(path, from);
        fetch_model(task, repo, file, &dir.0, Strays::Refuse, &open).map(drop)
    }
}

fn task() -> Arc<Task> {
    TaskRegistry::new().create(TaskKind::Download, "test")
}

/// A header that says how many tensors its part has, by the part's number.
fn part(no: u8) -> Vec<u8> {
    build_gguf(
        &[("general.architecture", Kv::Str("llama"))],
        &[("blk.0.attn_q.weight", 32 * usize::from(no - b'0'))],
    )
}

fn names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

fn listed(dir: &TempDir) -> Vec<super::super::Discovered> {
    discover(std::slice::from_ref(&dir.0))
}

#[test]
fn a_path_that_could_leave_the_model_directory_is_refused() {
    for bad in [
        "../evil.gguf",
        "/etc/evil.gguf",
        "Q4/../../evil.gguf",
        "Q4/./m.gguf",
        "Q4//m.gguf",
        "..\\evil.gguf",
        "C:model.gguf",
        ".hidden.gguf",
        ".hidden/m.gguf",
        "m.gguf?x=.gguf",
        "m#.gguf",
        "%2e%2e/m.gguf",
        "a\nb.gguf",
        "a\0b.gguf",
        "",
        "/",
        ".gguf",
    ] {
        assert!(check_path(bad).is_err(), "{bad:?} should have been refused");
    }
    assert_eq!(check_path("Q4/m.gguf").unwrap(), "Q4/m.gguf");
}

#[test]
fn only_gguf_targets_are_accepted() {
    for bad in ["model.safetensors", "model.gguf.sh", "model.gguf/x.sh"] {
        assert!(check_path(bad).is_err(), "{bad}");
    }
    // Case-insensitive extension, name preserved verbatim.
    assert_eq!(check_path("M.GGUF").unwrap(), "M.GGUF");
}

#[test]
fn any_part_stands_for_the_whole_model() {
    for file in PARTS {
        assert_eq!(parts_of(file).unwrap(), PARTS);
    }
    assert_eq!(parts_of("m.gguf").unwrap(), ["m.gguf"]);
    for bad in [
        "m-00000-of-00002.gguf",
        "m-00003-of-00002.gguf",
        "m-00001-of-00000.gguf",
        "m-00001-of-01000.gguf",
    ] {
        assert!(parts_of(bad).is_err(), "{bad}");
    }
}

/// What a request can name lands directly in the model directory, whatever
/// folders the repo has, and two builds never on one another.
#[test]
fn every_build_has_a_place_of_its_own_in_the_model_directory() {
    let dir = TempDir::new("places");
    let root = dir.0.canonicalize().unwrap();
    let place = |repo: &str, file: &str| {
        let to = Destination::of(&dir.0, repo, &parts_of(file).unwrap()).unwrap();
        assert_eq!(to.path().parent(), Some(root.as_path()), "{file}");
        to
    };
    assert_eq!(
        place(REPO, "m.gguf"),
        Destination::File(root.join("m.gguf"))
    );
    let places = [
        place(REPO, "m.gguf"),
        place(REPO, "Q4/m.gguf"),
        place(REPO, "Q8/m.gguf"),
        place(REPO, "a/Q8/m.gguf"),
        place("other/name-GGUF", "Q8/m.gguf"),
        place(REPO, "m-00001-of-00002.gguf"),
    ];
    let distinct: BTreeSet<_> = places.iter().map(|p| p.path().to_path_buf()).collect();
    assert_eq!(distinct.len(), places.len(), "{places:?}");
    // Asked for again it is the same one, or nothing would be resumed.
    assert_eq!(place(REPO, PARTS[2]), place(REPO, PARTS[0]));

    // A name of the greatest length leaves room for what is added to it.
    let long = format!("Q4/{}{}.gguf", "x".repeat(234), "é".repeat(8));
    let name = place(REPO, &check_path(&long).unwrap());
    let name = name.path().file_name().unwrap().len();
    assert!(name + ".part".len() <= MAX_FILENAME_LEN, "{name}");
}

#[test]
fn a_split_model_in_a_folder_arrives_as_one_entry() {
    let dir = TempDir::new("split");
    let hub = Hub::split();
    let task = task();
    hub.fetch_as(&task, REPO, PARTS[1], &dir).unwrap();

    let bytes: u64 = hub.files.values().map(|f| f.len() as u64).sum();
    let progress = task.view().progress;
    assert_eq!(progress.bytes_done, bytes);
    assert_eq!(progress.bytes_total, Some(bytes));

    let found = listed(&dir);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0].id, "big-Q4");
    assert_eq!(found[0].size_bytes, bytes);
    assert_eq!(found[0].param_count, Some(32 + 64 + 96));
    assert!(found[0].path.ends_with("big-Q4-00001-of-00003.gguf"));
    let source = found[0].source.as_ref().unwrap();
    assert_eq!((&*source.repo, &*source.file), (REPO, PARTS[0]));

    let folder = found[0].path.parent().unwrap();
    assert_eq!(names(folder).len(), 4, "{:?}", names(folder));
    for path in PARTS {
        let saved = std::fs::read(folder.join(file_name(path))).unwrap();
        assert_eq!(saved, hub.files[path], "{path}");
    }
}

/// The bar never goes back at a part's end, and its total is the whole
/// from the first byte on.
#[test]
fn the_progress_is_of_all_the_parts() {
    /// Notes how far the task says it is whenever more is read.
    struct Noting(Box<dyn Read + Send>, Arc<Task>, Arc<Mutex<Vec<u64>>>, u64);
    impl Read for Noting {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let progress = self.1.view().progress;
            assert_eq!(progress.bytes_total, Some(self.3));
            self.2.lock().unwrap().push(progress.bytes_done);
            self.0.read(buf)
        }
    }
    let dir = TempDir::new("progress");
    let hub = Hub::split();
    let task = task();
    let whole: u64 = hub.files.values().map(|f| f.len() as u64).sum();
    let seen = Arc::new(Mutex::new(Vec::new()));
    fetch_model(
        &*task,
        REPO,
        PARTS[0],
        &dir.0,
        Strays::Refuse,
        &|path, from| {
            let file = hub.open(path, from)?;
            let body = Noting(file.body, Arc::clone(&task), Arc::clone(&seen), whole);
            Ok(HubFile {
                body: Box::new(body),
                ..file
            })
        },
    )
    .unwrap();
    // Each part is read once, and once more for its end.
    let [a, b, c] = PARTS.map(|p| hub.files[p].len() as u64);
    assert_eq!(*seen.lock().unwrap(), [0, a, a, a + b, a + b, a + b + c]);
}

#[test]
fn an_interrupted_model_is_not_listed_and_goes_on_where_it_stopped() {
    let dir = TempDir::new("resume");
    let mut hub = Hub::split();
    hub.drops = Some((PARTS[1].to_string(), 100));
    let error = hub.fetch(PARTS[0], &dir).unwrap_err();
    assert!(error.contains("truncated"), "{error}");
    assert!(listed(&dir).is_empty(), "{:?}", listed(&dir));

    hub.drops = None;
    hub.asked.borrow_mut().clear();
    hub.fetch(PARTS[0], &dir).unwrap();
    let asked = hub.asked.borrow()[3..].to_vec();
    assert_eq!(
        asked,
        [(PARTS[1].to_string(), 100), (PARTS[2].to_string(), 0)]
    );
    let found = listed(&dir);
    assert_eq!(found.len(), 1);
    let folder = found[0].path.parent().unwrap();
    for path in PARTS {
        let saved = std::fs::read(folder.join(file_name(path))).unwrap();
        assert_eq!(saved, hub.files[path], "{path}");
    }
}

#[test]
fn parts_of_an_older_version_are_not_kept_beside_new_ones() {
    let dir = TempDir::new("changed");
    let mut hub = Hub::split();
    hub.drops = Some((PARTS[2].to_string(), 10));
    hub.fetch(PARTS[0], &dir).unwrap_err();

    hub.drops = None;
    let last = hub.files.get_mut(PARTS[2]).unwrap();
    last.extend([0; 32]);
    hub.asked.borrow_mut().clear();
    hub.fetch(PARTS[0], &dir).unwrap();
    let asked = hub.asked.borrow()[3..].to_vec();
    assert_eq!(asked, PARTS.map(|p| (p.to_string(), 0)));
}

#[test]
fn a_cancel_stops_the_whole_model() {
    let dir = TempDir::new("cancel");
    let hub = Hub::split();
    let task = task();
    let error = fetch_model(
        &*task,
        REPO,
        PARTS[0],
        &dir.0,
        Strays::Refuse,
        &|path, from| {
            // While the first part is on its way.
            if hub.asked.borrow().len() == 3 {
                assert!(task.request_cancel());
            }
            hub.open(path, from)
        },
    )
    .unwrap_err();
    assert_eq!(error, "cancelled");
    assert_eq!(hub.asked.borrow().len(), 4);
    assert!(listed(&dir).is_empty());
}

#[test]
fn a_part_the_repo_lacks_fails_before_anything_is_written() {
    let dir = TempDir::new("missing");
    let mut hub = Hub::split();
    hub.files.remove(PARTS[2]);
    let error = hub.fetch(PARTS[0], &dir).unwrap_err();
    assert!(error.contains(PARTS[2]), "{error}");
    assert!(names(&dir.0).is_empty(), "{:?}", names(&dir.0));
}

#[test]
fn a_file_at_the_top_is_saved_as_it_always_was() {
    let dir = TempDir::new("flat");
    let hub = Hub::with(&[("m.gguf", part(b'1'))]);
    // What an earlier server left half done.
    std::fs::write(dir.0.join("m.gguf.part"), &hub.files["m.gguf"][..50]).unwrap();
    hub.fetch("m.gguf", &dir).unwrap();
    assert_eq!(hub.asked.borrow()[..], [("m.gguf".to_string(), 50)]);
    assert_eq!(names(&dir.0), ["m.gguf"]);
    let saved = std::fs::read(dir.0.join("m.gguf")).unwrap();
    assert_eq!(saved, hub.files["m.gguf"]);
    assert_eq!(listed(&dir)[0].source, None);
}

/// Both builds call their file the same.
#[test]
fn builds_of_one_name_live_side_by_side() {
    let dir = TempDir::new("same-name");
    let hub = Hub::with(&[
        ("m.gguf", part(b'1')),
        ("Q4/m.gguf", part(b'2')),
        ("Q8/m.gguf", part(b'3')),
    ]);
    for file in hub.files.keys() {
        hub.fetch(file, &dir).unwrap();
    }
    let mut counts: Vec<_> = listed(&dir).iter().map(|d| d.param_count).collect();
    counts.sort();
    assert_eq!(counts, [Some(32), Some(64), Some(96)]);
    let ids: BTreeSet<_> = listed(&dir).into_iter().map(|d| d.id).collect();
    assert_eq!(ids.len(), 3, "{ids:?}");
}

#[test]
fn nothing_that_is_there_is_written_over() {
    let dir = TempDir::new("exists");
    let hub = Hub::with(&[("m.gguf", part(b'1')), ("Q4/m.gguf", part(b'1'))]);
    let refused = |file: &str| {
        let error = hub.fetch(file, &dir).unwrap_err();
        assert!(error.contains("already exists"), "{file}: {error}");
    };
    std::fs::write(dir.0.join("m.gguf"), b"mine").unwrap();
    refused("m.gguf");
    assert_eq!(std::fs::read(dir.0.join("m.gguf")).unwrap(), b"mine");
    hub.fetch("Q4/m.gguf", &dir).unwrap();
    refused("Q4/m.gguf");

    // Parts that lie in the model directory by themselves.
    let hub = Hub::with(&[
        ("s-00001-of-00002.gguf", part(b'1')),
        ("s-00002-of-00002.gguf", part(b'2')),
    ]);
    std::fs::write(dir.0.join("s-00001-of-00002.gguf"), b"mine").unwrap();
    let error = hub.fetch("s-00002-of-00002.gguf", &dir).unwrap_err();
    assert!(error.contains("already exists"), "{error}");
}

/// A link in the place of the target, or of the folder being filled, leads
/// out of the model directory.
#[cfg(unix)]
#[test]
fn a_link_is_not_followed_out_of_the_model_directory() {
    let dir = TempDir::new("links");
    let out = TempDir::new("links-out");
    let hub = Hub::split();
    let link = |name: String, to: &Path| {
        let at = dir.0.join(name);
        std::os::unix::fs::symlink(to, &at).unwrap();
        at
    };
    let parts = parts_of(PARTS[0]).unwrap();
    let to = Destination::of(&dir.0, REPO, &parts).unwrap();
    let name = to.path().file_name().unwrap().to_str().unwrap();

    let at = link(format!("{name}.part"), &out.0);
    let error = hub.fetch(PARTS[0], &dir).unwrap_err();
    assert!(error.contains("in the way"), "{error}");
    std::fs::remove_file(at).unwrap();

    // It leads nowhere, so a look through it finds nothing.
    link(name.to_string(), &out.0.join("nothing"));
    let error = hub.fetch(PARTS[0], &dir).unwrap_err();
    assert!(error.contains("already exists"), "{error}");
    assert!(names(&out.0).is_empty(), "{:?}", names(&out.0));
}

#[test]
fn one_destination_has_one_download() {
    let dir = TempDir::new("claims");
    let hub = Hub::with(&[("m.gguf", part(b'1'))]);
    let inner = RefCell::new(None);
    fetch_model(
        &*task(),
        REPO,
        "m.gguf",
        &dir.0,
        Strays::Refuse,
        &|path, from| {
            // Another repo's file of that name, while this one is written.
            let second = hub.fetch_as(&task(), "other/repo", "m.gguf", &dir);
            *inner.borrow_mut() = Some(second);
            hub.open(path, from)
        },
    )
    .unwrap();
    let error = inner.take().unwrap().unwrap_err();
    assert!(error.contains("already downloading"), "{error}");
    // Given back at the end.
    std::fs::remove_file(dir.0.join("m.gguf")).unwrap();
    hub.fetch("m.gguf", &dir).unwrap();
}

#[test]
fn repo_ids_must_be_owner_slash_name() {
    assert_eq!(
        sanitize_repo("unsloth/gemma-3-4b").unwrap(),
        "unsloth/gemma-3-4b"
    );
    for bad in [
        "",
        "single",
        "a/b/c",
        "../../etc",
        "owner/name?x=1",
        "owner/na me",
        "owner//name",
    ] {
        assert!(sanitize_repo(bad).is_err(), "{bad:?} should be rejected");
    }
}

#[test]
fn globs_match_the_patterns_people_actually_type() {
    assert!(frink_models::hub::glob_matches(
        "*.gguf",
        "model-Q4_K_M.gguf"
    ));
    assert!(!frink_models::hub::glob_matches(
        "*.gguf",
        "model.safetensors"
    ));
    assert!(frink_models::hub::glob_matches(
        "*Q4_K_M*.gguf",
        "llama-3.2-3B-Q4_K_M-v2.gguf"
    ));
    assert!(!frink_models::hub::glob_matches(
        "*Q4_K_M*.gguf",
        "llama-3.2-3B-Q8_0.gguf"
    ));
    assert!(frink_models::hub::glob_matches("exact.gguf", "exact.gguf"));
    assert!(!frink_models::hub::glob_matches("exact.gguf", "other.gguf"));
    assert!(frink_models::hub::glob_matches("*", "anything"));
}
