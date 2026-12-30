//! `-hf user/repo[:QUANT]`: which model of a repo it names, as llama.cpp's
//! `common/download.cpp` picks it, and where it is kept.

use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use frink_gguf::ShardName;

use super::fetch::{
    fetch_model, find_local, is_gguf, parts_of, sanitize_repo, whole, Strays, Watch,
};
use super::{list_files, open_file};

/// Where a `-hf` download lands, and where a second run finds it
/// already there.
///
/// `FRINK_CACHE`, else `$XDG_CACHE_HOME/frink`, else `~/.cache/frink`.
/// llama.cpp does the same thing with `LLAMA_CACHE`, and for the same
/// reason: a model fetched by `-hf` is not part of the project you are
/// standing in, so it does not belong in `./models`.
pub fn cache_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("FRINK_CACHE") {
        return PathBuf::from(dir);
    }
    if let Some(dir) = std::env::var_os("XDG_CACHE_HOME") {
        return PathBuf::from(dir).join("frink");
    }
    match std::env::var_os("HOME") {
        Some(home) => PathBuf::from(home).join(".cache").join("frink"),
        // No HOME is a real case in a container. A relative path is a
        // worse cache than an absolute one and a better failure than a
        // panic.
        None => PathBuf::from(".frink-cache"),
    }
}

/// Files llama.cpp never takes for the model (`gguf_filename_is_model`):
/// projectors, drafts and importance matrices, told by the file's own name.
const HELPERS: [&str; 6] = ["imatrix", "mmproj", "mtp-", "dflash-", "eagle3-", "dspark-"];

/// Whether the file at `path` in a repo can be a model.
pub(super) fn is_model(path: &str) -> bool {
    let name = path.rsplit('/').next().unwrap_or(path);
    is_gguf(path) && !HELPERS.iter().any(|helper| name.contains(helper))
}

/// The quantisations taken when none is named, in this order.
const DEFAULT_TAGS: [&str; 3] = ["Q4_K_M", "Q4_K", "Q8_0"];

/// Whether `tag` stands in `path` as a whole word (`(^|[-./])TAG[.-]`), so
/// that `F16` is not found in `BF16` nor `Q4_K` in `Q4_K_M`.
fn has_tag(path: &str, tag: &str) -> bool {
    let (path, tag) = (path.to_ascii_lowercase(), tag.to_ascii_lowercase());
    path.match_indices(&tag).any(|(at, _)| {
        let before = path[..at].chars().next_back();
        let after = path[at + tag.len()..].chars().next();
        before.is_none_or(|c| matches!(c, '-' | '.' | '/')) && matches!(after, Some('-' | '.'))
    })
}

/// `find_best_model`: the first model, in the list's order, with the tag;
/// without one, by [`DEFAULT_TAGS`], and then the first model there is.
fn best_model<'a>(files: &'a [String], tag: Option<&str>) -> Option<&'a String> {
    let models = || {
        files.iter().filter(|f| {
            is_model(f) && ShardName::parse(Path::new(f)).is_none_or(|part| part.no == 1)
        })
    };
    let tagged = |tag: &str| models().find(|f| has_tag(f, tag));
    match tag {
        Some(tag) => tagged(tag),
        None => DEFAULT_TAGS
            .iter()
            .find_map(|tag| tagged(tag))
            .or_else(|| models().next()),
    }
}

/// Says what the repo does publish: the usual cause is a quantisation it
/// does not have, and its file list cannot be seen from a command line.
pub(super) fn nothing_matches(repo: &str, wanted: &str, files: &[String]) -> String {
    let ggufs: Vec<&str> = files
        .iter()
        .filter(|f| is_gguf(f))
        .filter(|f| ShardName::parse(Path::new(f)).is_none_or(|part| part.no == 1))
        .map(String::as_str)
        .collect();
    if ggufs.is_empty() {
        return format!("nothing in {repo} matches {wanted}, and the repo holds no GGUF at all");
    }
    format!(
        "nothing in {repo} matches {wanted}. That repo publishes: {}",
        ggufs.join(", ")
    )
}

/// A `-hf` argument: `user/repo`, optionally `:QUANT`.
///
/// llama.cpp's spelling, so a command copied off a model card runs
/// unchanged: `-hf TheBloke/Mixtral-8x7B-Instruct-v0.1-GGUF:Q4_K_M`.
/// The tag after the colon is a QUANT LABEL, not a git revision, which
/// is worth saying because the same `repo:thing` shape means a revision
/// almost everywhere else.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfRef {
    pub repo: String,
    /// An exact path in the repo, llama.cpp's `-hff`. When set it wins over
    /// `quant`: the user named the file, so there is nothing left to
    /// resolve and nothing to guess.
    pub file: Option<String>,
    /// The quant label, upper-cased for reporting. Matching is
    /// case-insensitive: repos spell it `Q4_K_M` and `q4_k_m` about
    /// equally often.
    pub quant: Option<String>,
}

impl HfRef {
    /// Splits on the LAST colon, so a repo id containing one is still
    /// parsed the way the user meant.
    pub fn parse(spec: &str) -> Self {
        let (repo, quant) = match spec.rsplit_once(':') {
            // A TRAILING colon is a typo, not a tag, and the colon is
            // dropped rather than carried into the repo id. Keeping it
            // sent `owner/repo:` to the Hub and came back a 404 about a
            // repo the user can see exists.
            Some((repo, quant)) if !repo.is_empty() => (repo, quant),
            _ => (spec, ""),
        };
        HfRef {
            repo: repo.to_string(),
            file: None,
            quant: (!quant.is_empty()).then(|| quant.to_ascii_uppercase()),
        }
    }

    /// Where this repo's files live in [`cache_dir`].
    ///
    /// Under `hub/` rather than directly in the cache root, which
    /// already holds `instances/` (the running-instance registry). A
    /// repo named `instances` would otherwise land on top of it.
    pub fn cache_path(&self) -> PathBuf {
        cache_dir().join("hub").join(self.repo.replace('/', "__"))
    }

    /// The first file, as a path in the repo, of the model this names among
    /// `files`.
    pub fn pick(&self, files: &[String]) -> Result<String, String> {
        if let Some(file) = &self.file {
            return Ok(parts_of(file)?.swap_remove(0));
        }
        let tag = self.quant.as_deref();
        best_model(files, tag).cloned().ok_or_else(|| {
            let wanted = tag.map_or("a model".to_string(), |tag| format!(":{tag}"));
            nothing_matches(&self.repo, &wanted, files)
        })
    }

    /// [`Self::pick`] in the Hub's list. A named file is taken at its word:
    /// asking which files exist would only add a way to fail.
    pub fn resolve(&self) -> Result<String, String> {
        let files = match self.file {
            Some(_) => Vec::new(),
            None => list_files(&self.repo)?,
        };
        self.pick(&files)
    }

    /// The cached model this names, from `dir` alone. It is picked as from
    /// the Hub's list, among the models of which every part is there.
    pub fn resolve_in_dir(&self, dir: &Path) -> Result<PathBuf, String> {
        let cached = cached_models(dir);
        let files: Vec<String> = cached.iter().map(|(file, _)| file.clone()).collect();
        self.pick(&files)
            .ok()
            .and_then(|file| cached.into_iter().find(|(name, _)| *name == file))
            .map(|(_, path)| path)
            .ok_or_else(|| {
                format!(
                    "--offline: {}{} is not in the cache ({}); run once without --offline to \
                     fetch it",
                    self.repo,
                    match (&self.file, &self.quant) {
                        (Some(file), _) => format!(" / {file}"),
                        (None, Some(quant)) => format!(":{quant}"),
                        (None, None) => String::new(),
                    },
                    dir.display()
                )
            })
    }

    /// The model in `dir`, a directory of this repo's own, fetched when it
    /// is not there. The flag is whether it was fetched.
    ///
    /// `offline` is llama.cpp's `--offline` (`common/arg.cpp`: "forces use
    /// of cache, prevents network access"). Without it too, a repo that
    /// cannot be listed is answered from the cache when that can, as
    /// `common_download_get_hf_plan` does.
    pub fn ensure_in(
        &self,
        dir: &Path,
        offline: bool,
        watch: &dyn Watch,
    ) -> Result<(PathBuf, bool), String> {
        let repo = sanitize_repo(&self.repo)?;
        if offline {
            return self.resolve_in_dir(dir).map(|path| (path, false));
        }
        let files = match self.file {
            Some(_) => Ok(Vec::new()),
            None => list_files(&repo),
        };
        let file = match files {
            Ok(files) => self.pick(&files)?,
            Err(error) => {
                let path = self.resolve_in_dir(dir).map_err(|_| error.clone())?;
                eprintln!("frink: {error}");
                return Ok((path, false));
            }
        };
        if let Some(path) = find_local(dir, &repo, &file) {
            return Ok((path, false));
        }
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let open = |path: &str, from| open_file(&repo, path, from);
        let path = fetch_model(watch, &repo, &file, dir, Strays::Adopt, &open)?;
        Ok((path, true))
    }
}

/// The whole models in a repo's cache directory: the path each has in the
/// repo, sorted, and its first file here.
fn cached_models(dir: &Path) -> Vec<(String, PathBuf)> {
    let mut out: Vec<(String, PathBuf)> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            if path.is_dir() {
                return whole(&path).map(|(first, origin)| (origin.file, first));
            }
            let name = path.file_name()?.to_str()?.to_string();
            let parts = parts_of(&name).ok()?;
            let all = is_gguf(&name) && parts.iter().all(|part| dir.join(part).is_file());
            (all && name == parts[0]).then_some((name, path))
        })
        .collect();
    out.sort();
    out
}

/// A download's progress on stderr: stdout carries a run's text, and the
/// `frink.server.ready` line a supervising process parses.
pub struct Bar(Cell<Option<Instant>>);

impl Bar {
    pub fn new() -> Self {
        Bar(Cell::new(None))
    }
}

impl Default for Bar {
    fn default() -> Self {
        Self::new()
    }
}

impl Watch for Bar {
    fn observe(&self, done: u64, total: Option<u64>) {
        // A fast link should spend its time on bytes, not on formatting a
        // line nobody can read at 300 Hz.
        let recent = |at: Instant| at.elapsed() < Duration::from_millis(200);
        if self.0.get().is_some_and(recent) && Some(done) != total {
            return;
        }
        self.0.set(Some(Instant::now()));
        let mib = done as f64 / 1024.0 / 1024.0;
        match total {
            Some(t) if t > 0 => {
                eprint!(
                    "\r  {mib:>9.1} MiB  {:5.1}%",
                    done as f64 / t as f64 * 100.0
                )
            }
            _ => eprint!("\r  {mib:>9.1} MiB"),
        }
    }
}

/// `-hf SPEC`, with `-hff FILE` and `--offline`, for a command: the local
/// path, fetched into the cache once, and what happens told on stderr.
pub fn for_command(spec: &str, file: Option<&str>, offline: bool) -> Result<PathBuf, String> {
    let mut hf = HfRef::parse(spec);
    hf.file = file.map(str::to_string);
    eprintln!(
        "frink: resolving {} {}{}",
        hf.repo,
        if offline {
            "in the cache"
        } else {
            "on the Hub"
        },
        hf.quant
            .as_deref()
            .map(|q| format!(" ({q})"))
            .unwrap_or_default()
    );
    let (path, fetched) = hf.ensure_in(&hf.cache_path(), offline, &Bar::new())?;
    if fetched {
        eprintln!();
        eprintln!("frink: downloaded {}", path.display());
    } else {
        eprintln!("frink: using cached {}", path.display());
    }
    Ok(path)
}

#[cfg(test)]
#[path = "hf_ref_tests.rs"]
mod tests;
