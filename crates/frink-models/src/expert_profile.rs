//! Which experts of a streamed model its earlier runs used, kept between
//! runs so that a restart does not begin with an empty expert cache.
//!
//! The router's selections ([`RoutingCounts`]) of every streamed layer
//! are added to one small file per model ([`file`]), and the next load
//! reads it: the experts rank as if the model had been running
//! ([`RoutingCounts::seed_recent`]), and the most used of them are read
//! into the cache's empty slots in the background
//! (`ExpertStore::warm`). It changes which bytes are read when, never
//! which experts a token runs.
//!
//! Only a program that called [`keep`] or [`keep_from_env`] has profiles:
//! `frink` and `frink-server` do, a program using the crates as a library
//! does not find files it never asked for in its user's cache. A model
//! whose experts are all resident gets none: nothing of it is read from
//! disk, so the file would serve only a later run that streams, and that
//! run writes its own.
//!
//! The file is written when the model is unloaded (the [`Keeper`] is
//! dropped with the expert store), every [`WRITE_EVERY`] while it runs,
//! and when the program ends ([`write_all`], [`at_signal`]). Never by a
//! decode: the counters are the ones the router bumps anyway, read from a
//! thread of the keeper's own. A write that fails says so once and
//! changes nothing else.
//!
//! Processes that share a model share its file. Each adds what it counted
//! since its last write to what the file holds by then and renames a new
//! file into place, so a reader always finds a whole one. Two that write
//! in the same instant lose one of the two additions, which costs a
//! little of the ranking and nothing else, and is not worth a lock.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::time::Duration;

use frink_core::expert_store::ExpertKey;
use frink_gguf::ShardedGguf;

use crate::routing_counts::RoutingCounts;

#[cfg(unix)]
mod at_signal;
mod file;

use file::{Layer, Profile};

/// How often a running model's counts are written.
const WRITE_EVERY: Duration = Duration::from_secs(300);

/// Where profiles are, and whether to begin by forgetting a model's.
#[derive(Clone, Debug)]
struct Kept {
    dir: PathBuf,
    reset: bool,
}

static KEPT: OnceLock<Kept> = OnceLock::new();

/// Keeps the profiles of every model this process streams from now on in
/// `dir`. The first call decides.
pub fn keep(dir: PathBuf) {
    let _ = KEPT.set(Kept { dir, reset: false });
}

/// [`keep`] in `expert-profiles/` of frink's cache directory, as
/// `FRINK_EXPERT_PROFILE` says: `1` or unset, yes; `0`, no profile is
/// read or written; `reset`, the profile of each model loaded is deleted
/// first. Anything else is refused.
#[cfg(feature = "hub")]
pub fn keep_from_env() -> Result<(), String> {
    let set = match std::env::var("FRINK_EXPERT_PROFILE") {
        Ok(v) => Some(v),
        Err(std::env::VarError::NotPresent) => None,
        Err(e) => return Err(format!("FRINK_EXPERT_PROFILE: {e}")),
    };
    if let Some(reset) = parse_setting(set.as_deref())? {
        let dir = crate::hub::hf_ref::cache_dir().join("expert-profiles");
        let _ = KEPT.set(Kept { dir, reset });
    }
    Ok(())
}

/// `None` is off, `Some(reset)` on.
#[cfg(any(feature = "hub", test))]
fn parse_setting(v: Option<&str>) -> Result<Option<bool>, String> {
    match v.map(str::trim) {
        None | Some("" | "1") => Ok(Some(false)),
        Some("reset") => Ok(Some(true)),
        Some("0") => Ok(None),
        Some(v) => Err(format!(
            "FRINK_EXPERT_PROFILE={v:?} is not `1`, `0` or `reset`"
        )),
    }
}

/// Each layer's live counts, `None` where nothing is streamed.
pub(crate) type LayerCounts = Vec<Option<Arc<RoutingCounts>>>;

/// A model's profile while it is loaded. Dropping it writes the file.
pub(crate) struct Keeper(Arc<Keeping>);

struct Keeping {
    path: PathBuf,
    /// [`file::fingerprint`] of the model.
    model: String,
    counts: LayerCounts,
    written: Mutex<Written>,
    stopped: Mutex<bool>,
    stop: Condvar,
}

struct Written {
    /// The counts already in the file, this run's part of them.
    counts: Vec<Layer>,
    /// A failure is said once.
    said: bool,
}

static LIVE: Mutex<Vec<Weak<Keeping>>> = Mutex::new(Vec::new());

/// Writes the profile of every model loaded now. For the end of a
/// program, which drops no model.
pub fn write_all() {
    let live: Vec<_> = {
        let live = LIVE.lock().unwrap_or_else(|p| p.into_inner());
        live.iter().filter_map(Weak::upgrade).collect()
    };
    live.iter().for_each(|k| k.write());
}

/// `file`'s profile, if this process keeps any: its experts' scores are
/// put in `counts`, the experts to read first are returned, and the
/// profile is kept up to date for as long as the [`Keeper`] lives.
pub(crate) fn open(file: &ShardedGguf, counts: &LayerCounts) -> Option<(Keeper, Vec<ExpertKey>)> {
    open_in(KEPT.get()?, file, counts)
}

fn open_in(
    kept: &Kept,
    file: &ShardedGguf,
    counts: &LayerCounts,
) -> Option<(Keeper, Vec<ExpertKey>)> {
    let model = match file::fingerprint(file) {
        Ok(model) => model,
        Err(e) => {
            eprintln!("frink: no expert profile is kept for this model: {e}");
            return None;
        }
    };
    let path = file::path_for(&kept.dir, file.shard_paths());
    if kept.reset {
        forget(&path);
    }
    let hot = match file::read(&path, &model, &shape(counts)) {
        Ok(Some(profile)) => seed(&profile, counts),
        Ok(None) => Vec::new(),
        Err(why) => {
            eprintln!(
                "frink: the expert profile {} is ignored: {why}. A new one is started",
                path.display()
            );
            Vec::new()
        }
    };
    if !hot.is_empty() {
        eprintln!(
            "frink: expert profile: the experts earlier runs used most are read first, in the \
             background (FRINK_EXPERT_PROFILE=0 turns this off)"
        );
    }
    let keeping = Arc::new(Keeping {
        path,
        model,
        counts: counts.clone(),
        written: Mutex::new(Written {
            counts: snapshot(counts),
            said: false,
        }),
        stopped: Mutex::new(false),
        stop: Condvar::new(),
    });
    let mut live = LIVE.lock().unwrap_or_else(|p| p.into_inner());
    live.retain(|k| k.strong_count() > 0);
    live.push(Arc::downgrade(&keeping));
    drop(live);
    #[cfg(unix)]
    at_signal::write_before_dying();
    let ticking = Arc::clone(&keeping);
    let ticker = std::thread::Builder::new()
        .name("frink-expert-profile".to_string())
        .spawn(move || ticking.write_until_stopped(WRITE_EVERY));
    if let Err(e) = ticker {
        eprintln!("frink: the expert profile is written only at the end: no thread ({e})");
    }
    Some((Keeper(keeping), hot))
}

fn forget(path: &Path) {
    match std::fs::remove_file(path) {
        Ok(()) => eprintln!("frink: expert profile {} deleted", path.display()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => eprintln!("frink: could not delete {}: {e}", path.display()),
    }
}

/// `(layer, experts)` of every streamed layer: what a profile must match.
fn shape(counts: &LayerCounts) -> Vec<(usize, usize)> {
    let streamed = counts.iter().enumerate();
    streamed
        .filter_map(|(l, c)| Some((l, c.as_ref()?.n_experts())))
        .collect()
}

fn snapshot(counts: &LayerCounts) -> Vec<Layer> {
    let streamed = counts.iter().enumerate();
    streamed
        .filter_map(|(layer, c)| {
            let c = c.as_ref()?;
            Some(Layer {
                layer,
                // Read first, and the router bumps it last, so a token
                // being counted now shows as selections without their
                // token. `Layer::add` clips those.
                tokens: c.tokens(),
                selections: c.totals(),
            })
        })
        .collect()
}

/// Gives every expert the score its use in the profile stands for, and
/// returns those used at all, the hottest first.
fn seed(profile: &Profile, counts: &LayerCounts) -> Vec<ExpertKey> {
    let mut hot = Vec::new();
    for l in &profile.layers {
        let Some(live) = counts.get(l.layer).and_then(Option::as_ref) else {
            continue;
        };
        for (e, &selections) in l.selections.iter().enumerate() {
            let score = live.seed_recent(e, selections, l.tokens);
            if score > 0 {
                let key = ExpertKey {
                    layer: l.layer as u32,
                    expert: e as u32,
                };
                hot.push((std::cmp::Reverse(score), key));
            }
        }
    }
    hot.sort_unstable();
    hot.into_iter().map(|(_, key)| key).collect()
}

impl Keeping {
    fn write_until_stopped(&self, every: Duration) {
        let mut stopped = self.stopped.lock().unwrap_or_else(|p| p.into_inner());
        while !*stopped {
            let (guard, wait) = self
                .stop
                .wait_timeout(stopped, every)
                .unwrap_or_else(|p| p.into_inner());
            stopped = guard;
            if !*stopped && wait.timed_out() {
                drop(stopped);
                self.write();
                stopped = self.stopped.lock().unwrap_or_else(|p| p.into_inner());
            }
        }
    }

    /// Adds what was counted since the last write to the file. Nothing
    /// new, nothing written.
    fn write(&self) {
        let mut written = self.written.lock().unwrap_or_else(|p| p.into_inner());
        let now = snapshot(&self.counts);
        let new: Vec<Layer> = now
            .iter()
            .zip(&written.counts)
            .map(|(now, before)| now.since(before))
            .collect();
        if new.iter().all(|l| l.tokens == 0) {
            return;
        }
        // Another process may have replaced the file since. One that does
        // not read is replaced: whoever loaded it said why.
        let mut profile = file::read(&self.path, &self.model, &shape(&self.counts))
            .ok()
            .flatten()
            .unwrap_or_else(|| Profile::empty(self.model.clone(), &shape(&self.counts)));
        for (total, new) in profile.layers.iter_mut().zip(&new) {
            total.add(new);
        }
        match file::write(&self.path, &profile) {
            Ok(()) => written.counts = now,
            Err(e) if !written.said => {
                written.said = true;
                eprintln!(
                    "frink: the expert profile {} was not written: {e}. The model runs on",
                    self.path.display()
                );
            }
            Err(_) => {}
        }
    }
}

impl Drop for Keeper {
    fn drop(&mut self) {
        *self.0.stopped.lock().unwrap_or_else(|p| p.into_inner()) = true;
        self.0.stop.notify_all();
        self.0.write();
    }
}

#[cfg(test)]
mod tests;
