//! The profile on disk: `<cache>/expert-profiles/<model's path,
//! hashed>.json`, one per model file.
//!
//! ```json
//! {"version":1,"model":"9c1f…","layers":[
//!   {"layer":3,"tokens":5120,"selections":[17,0,402]}]}
//! ```
//!
//! `selections[e]` is how many of the `tokens` that layer routed chose
//! expert `e`. That is all it holds: no text, no token, no path.
//!
//! `model` is [`fingerprint`]'s, so a profile left by other bytes under
//! the same path is told apart. The file is somebody else's input, since
//! any program of the user may have written it: it is read up to a size,
//! refused unless its shape is exactly the model's, and every number in
//! it is bounded by another. The worst a well-formed lie can do is have
//! the wrong experts read first.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use frink_gguf::ShardedGguf;
use serde::{Deserialize, Serialize};

const VERSION: u32 = 1;

/// Several times what the largest model's counts take.
const MAX_BYTES: u64 = 4 << 20;

/// Profiles kept; a new one beyond them replaces the one unused longest.
const MAX_FILES: usize = 64;

/// Tokens a layer's counts stand for before they are halved, so that the
/// numbers stay small and last month's use fades.
const MAX_TOKENS: u64 = 1 << 18;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Profile {
    version: u32,
    model: String,
    pub(super) layers: Vec<Layer>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Layer {
    pub(super) layer: usize,
    pub(super) tokens: u64,
    pub(super) selections: Vec<u64>,
}

impl Layer {
    /// What was counted after `before`, an earlier reading of the same
    /// counters.
    pub(super) fn since(&self, before: &Layer) -> Layer {
        let pairs = self.selections.iter().zip(&before.selections);
        Layer {
            layer: self.layer,
            tokens: self.tokens.saturating_sub(before.tokens),
            selections: pairs.map(|(now, then)| now.saturating_sub(*then)).collect(),
        }
    }

    pub(super) fn add(&mut self, new: &Layer) {
        self.tokens = self.tokens.saturating_add(new.tokens);
        for (total, new) in self.selections.iter_mut().zip(&new.selections) {
            *total = total.saturating_add(*new);
        }
        while self.tokens > MAX_TOKENS {
            self.tokens /= 2;
            self.selections.iter_mut().for_each(|s| *s /= 2);
        }
        // A token selects an expert once.
        let tokens = self.tokens;
        self.selections.iter_mut().for_each(|s| *s = tokens.min(*s));
    }
}

impl Profile {
    /// No use yet of a model with `shape`'s `(layer, experts)`.
    pub(super) fn empty(model: String, shape: &[(usize, usize)]) -> Self {
        let layer = |&(layer, experts): &(usize, usize)| Layer {
            layer,
            tokens: 0,
            selections: vec![0; experts],
        };
        Profile {
            version: VERSION,
            model,
            layers: shape.iter().map(layer).collect(),
        }
    }

    fn check(&self, model: &str, shape: &[(usize, usize)]) -> Result<(), String> {
        if self.version != VERSION {
            return Err(format!("it is of format {}, not {VERSION}", self.version));
        }
        if self.model != model {
            return Err("it was made with another file, or this one has changed since".into());
        }
        let layers = self.layers.iter().map(|l| (l.layer, l.selections.len()));
        if !layers.eq(shape.iter().copied()) {
            return Err("its layers are not the ones this model streams".into());
        }
        let sound =
            |l: &Layer| l.tokens <= MAX_TOKENS && l.selections.iter().all(|&s| s <= l.tokens);
        if !self.layers.iter().all(sound) {
            return Err("its counts are impossible".into());
        }
        Ok(())
    }
}

/// FNV-1a: the same on every machine and in every release, as the
/// standard library's hasher is not promised to be.
struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Fnv(0xcbf2_9ce4_8422_2325)
    }

    /// Length first, so that two fields never read as one.
    fn field(&mut self, bytes: &[u8]) {
        for b in (bytes.len() as u64).to_le_bytes().iter().chain(bytes) {
            self.0 = (self.0 ^ u64::from(*b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

/// What tells this model file from another and from itself once changed:
/// every tensor's name, type, shape and place, and every shard's size and
/// time of change. Not the weights, which would mean reading them all.
pub(super) fn fingerprint(file: &ShardedGguf) -> std::io::Result<String> {
    let mut h = Fnv::new();
    for path in file.shard_paths() {
        let meta = std::fs::metadata(path)?;
        let changed = meta.modified()?.duration_since(UNIX_EPOCH);
        h.field(&meta.len().to_le_bytes());
        h.field(&changed.map_or(0, |d| d.as_nanos()).to_le_bytes());
    }
    let mut tensors: Vec<_> = file.tensors().collect();
    tensors.sort_unstable_by(|(_, a), (_, b)| a.name.cmp(&b.name));
    for (shard, t) in tensors {
        h.field(t.name.as_bytes());
        h.field(format!("{shard} {:?} {:?} {}", t.dtype, t.shape, t.offset).as_bytes());
    }
    Ok(format!("{:016x}", h.0))
}

/// The profile of the model at `shards`, named by a hash of where it is:
/// the name says nothing about the user's folders, and a file that
/// changed in place finds its old profile and can say so.
pub(super) fn path_for(dir: &Path, shards: &[PathBuf]) -> PathBuf {
    let mut h = Fnv::new();
    if let Some(first) = shards.first() {
        let at = std::fs::canonicalize(first).unwrap_or_else(|_| first.clone());
        h.field(at.as_os_str().as_encoded_bytes());
    }
    dir.join(format!("{:016x}.json", h.0))
}

/// The profile at `path`: `None` if there is none, and why not if it is
/// not one of `model` with `shape`.
pub(super) fn read(
    path: &Path,
    model: &str,
    shape: &[(usize, usize)],
) -> Result<Option<Profile>, String> {
    let meta = match std::fs::metadata(path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.to_string()),
    };
    // Asked before it is opened: opening a pipe waits for its writer.
    if !meta.is_file() {
        return Err("it is not a file".into());
    }
    let mut text = Vec::new();
    std::fs::File::open(path)
        .and_then(|f| f.take(MAX_BYTES + 1).read_to_end(&mut text))
        .map_err(|e| e.to_string())?;
    if text.len() as u64 > MAX_BYTES {
        return Err(format!("it is over {MAX_BYTES} bytes"));
    }
    let profile: Profile =
        serde_json::from_slice(&text).map_err(|e| format!("it does not read as one ({e})"))?;
    profile.check(model, shape)?;
    Ok(Some(profile))
}

/// Puts `profile` at `path` whole or not at all.
pub(super) fn write(path: &Path, profile: &Profile) -> std::io::Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let text = serde_json::to_vec(profile)?;
    if text.len() as u64 > MAX_BYTES {
        return Err(std::io::Error::other(format!(
            "it would take {} bytes, over the {MAX_BYTES} it may",
            text.len()
        )));
    }
    let dir = path.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(dir)?;
    if !path.exists() {
        make_room(dir);
    }
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let part = path.with_extension(format!("{}-{n}.part", std::process::id()));
    let written = std::fs::File::create(&part)
        .and_then(|mut f| {
            f.write_all(&text)?;
            f.sync_all()
        })
        .and_then(|()| std::fs::rename(&part, path));
    if written.is_err() {
        std::fs::remove_file(&part).ok();
    }
    written
}

/// Deletes the oldest of this folder's profiles, and of the parts a crash
/// left, until one more keeps it within [`MAX_FILES`].
fn make_room(dir: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut ours: Vec<(SystemTime, PathBuf)> = entries
        .flatten()
        .filter(|e| is_ours(&e.file_name().to_string_lossy()))
        .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
        .collect();
    ours.sort_unstable();
    let over = (ours.len() + 1).saturating_sub(MAX_FILES);
    for (_, path) in &ours[..over] {
        std::fs::remove_file(path).ok();
    }
}

/// A name [`path_for`] or [`write`] makes.
fn is_ours(name: &str) -> bool {
    name.split_once('.').is_some_and(|(stem, rest)| {
        stem.len() == 16
            && stem.bytes().all(|b| b.is_ascii_hexdigit())
            && (rest == "json" || rest.ends_with(".part"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHAPE: [(usize, usize); 2] = [(1, 3), (4, 2)];

    fn dir(tag: &str) -> PathBuf {
        let name = format!("frink-expert-profile-{}-{tag}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn sample() -> Profile {
        let mut p = Profile::empty("m".into(), &SHAPE);
        p.layers[0].add(&Layer {
            layer: 1,
            tokens: 10,
            selections: vec![7, 0, 3],
        });
        p
    }

    #[test]
    fn a_profile_reads_back_and_leaves_nothing_beside_it() {
        let dir = dir("roundtrip");
        let path = dir.join("0123456789abcdef.json");
        assert_eq!(read(&path, "m", &SHAPE), Ok(None));
        write(&path, &sample()).unwrap();
        write(&path, &sample()).unwrap();
        assert_eq!(read(&path, "m", &SHAPE), Ok(Some(sample())));
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        std::fs::remove_dir_all(dir).ok();
    }

    /// Whatever is wrong with the file, it is one refusal and no panic.
    ///
    /// Sabotage: drop the `sound` check, or the size limit, and its row
    /// is accepted.
    #[test]
    fn what_is_not_this_models_profile_is_refused_by_name() {
        let dir = dir("bad");
        let path = dir.join("p.json");
        let good = serde_json::to_string(&sample()).unwrap();
        assert!(good.starts_with(r#"{"version":1,"model":"m","layers":[{"layer":1,"tokens":10,"#));
        let huge = format!("{good}{}", " ".repeat(MAX_BYTES as usize));
        for (text, why) in [
            (String::new(), "does not read"),
            (good[..good.len() / 2].to_string(), "does not read"),
            ("\u{0}\u{1}".into(), "does not read"),
            ("[".repeat(100_000), "does not read"),
            (good.replace("[7,0,3]", "[7,-1,3]"), "does not read"),
            (
                good.replace("\"model\"", "\"text\":\"x\",\"model\""),
                "does not read",
            ),
            (good.replace("\"version\":1", "\"version\":2"), "format 2"),
            (good.replace("\"m\"", "\"other\""), "another file"),
            (good.replace("[7,0,3]", "[7,0]"), "layers"),
            (good.replace("\"layer\":4", "\"layer\":5"), "layers"),
            (good.replace("[7,0,3]", "[11,0,3]"), "impossible"),
            (
                good.replace("\"tokens\":10", "\"tokens\":18446744073709551615"),
                "impossible",
            ),
            (huge, "over"),
        ] {
            std::fs::write(&path, &text).unwrap();
            let refused = read(&path, "m", &SHAPE).unwrap_err();
            let shown: String = text.chars().take(80).collect();
            assert!(refused.contains(why), "{shown}: {refused}");
        }
        assert!(read(&dir, "m", &SHAPE).unwrap_err().contains("not a file"));
        std::fs::remove_dir_all(dir).ok();
    }

    /// Old use fades, and a count read between two of a token's updates
    /// does not write a file the next run would refuse.
    #[test]
    fn counts_stay_bounded_and_possible() {
        let mut l = sample().layers.remove(0);
        l.add(&Layer {
            layer: 1,
            tokens: MAX_TOKENS,
            selections: vec![0, MAX_TOKENS + 5, 0],
        });
        assert!(l.tokens <= MAX_TOKENS && l.tokens > MAX_TOKENS / 4);
        assert!(l.selections.iter().all(|&s| s <= l.tokens), "{l:?}");
        assert_eq!(l.selections[0], 3);
    }

    /// Sabotage: call `make_room` nowhere and 65 files are left.
    #[test]
    fn the_folder_keeps_a_bounded_number_of_profiles_and_other_files() {
        let dir = dir("room");
        std::fs::write(dir.join("notes.json"), "mine").unwrap();
        for i in 0..MAX_FILES + 1 {
            write(&dir.join(format!("{i:016x}.json")), &sample()).unwrap();
        }
        let left = std::fs::read_dir(&dir).unwrap().count();
        assert_eq!(left, MAX_FILES + 1, "64 profiles and the user's file");
        assert!(dir.join("notes.json").exists());
        std::fs::remove_dir_all(dir).ok();
    }
}
