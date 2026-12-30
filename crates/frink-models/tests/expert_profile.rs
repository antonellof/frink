//! A streamed model that remembers which experts earlier runs used
//! (`frink_models::expert_profile`) answers as the resident one does, bit
//! for bit on the host: whether the profile is there, missing, damaged or
//! another file's, at every budget, while the warm-up races the decode
//! and after it. And a restart really begins with those experts.
//!
//! CPU: `cargo test -p frink-models --test expert_profile`.
//! Metal: the same with `--features metal -- --ignored` (needs a device).

mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use frink_core::cache::KvCache;
use frink_core::expert_store::{ExpertKey, ExpertStore};
use frink_models::decoder::Decoder;
use frink_models::loader::GgufExpertSource;

#[path = "common/streamed_moe.rs"]
mod streamed_moe;
use streamed_moe::{config, write_fixture, write_split_fixture, N_EXPERT, N_LAYER};

const PROMPT: [usize; 5] = [3, 41, 59, 26, 88];
const STEPS: usize = 16;
const N: usize = N_LAYER * N_EXPERT;

/// Slots of the full, half, quarter and one-slot budgets.
const SLOTS: [usize; 4] = [N, N / 2, N / 4, 1];

/// Every profile of this process goes here, never to the user's cache.
fn profiles() -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("expert-profiles-{}", std::process::id()));
    frink_models::expert_profile::keep(dir.clone());
    dir
}

type Run = (Vec<usize>, Vec<Vec<f32>>);

fn greedy(d: &Decoder) -> Run {
    let argmax = |l: &[f32]| (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap();
    let mut caches: Vec<KvCache> = d.config.new_kv_caches();
    let mut logits = vec![d.forward_batch(&PROMPT, 0, &mut caches).pop().unwrap()];
    let mut tokens = vec![argmax(&logits[0])];
    for step in 0..STEPS {
        let out = d.forward_token(*tokens.last().unwrap(), PROMPT.len() + step, &mut caches);
        tokens.push(argmax(&out));
        logits.push(out);
    }
    (tokens, logits)
}

fn load(path: &PathBuf, slots: usize) -> Decoder {
    // One expert: three Q4_0 matrices of 128 x 256.
    let budget = slots * 3 * 128 * 256 / 32 * 18;
    let d = Decoder::from_gguf_with_expert_cache(path, config(path), Some(budget as u64))
        .expect("streamed load");
    assert_eq!(store(&d).slot_count(), Some(slots));
    d
}

fn store(d: &Decoder) -> &ExpertStore<GgufExpertSource> {
    d.expert_store().expect("a streamed model")
}

/// Waits until the warm-up has filled `n` slots.
fn warmed(d: &Decoder, n: usize) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while (store(d).stats().warmed as usize) < n {
        assert!(Instant::now() < deadline, "{:?}", store(d).stats());
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// The one profile that `before` did not have.
fn new_profile(dir: &Path, before: &[PathBuf]) -> PathBuf {
    let new: Vec<_> = list(dir)
        .into_iter()
        .filter(|p| !before.contains(p))
        .collect();
    assert_eq!(new.len(), 1, "{new:?}");
    new.into_iter().next().unwrap()
}

fn list(dir: &Path) -> Vec<PathBuf> {
    std::fs::read_dir(dir)
        .map(|d| d.flatten().map(|e| e.path()).collect())
        .unwrap_or_default()
}

/// One test at a time, so that `new_profile` sees only its own.
fn alone() -> std::sync::MutexGuard<'static, ()> {
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    ONE.lock().unwrap_or_else(|p| p.into_inner())
}

/// Every state a profile can be in, at every budget, against the resident
/// run: tokens always, logits within `tolerance` (`None`: not compared).
fn assert_no_profile_changes_the_answer(tag: &str, tolerance: Option<f32>) {
    let _alone = alone();
    let dir = profiles();
    let path = write_fixture(tag, 256);
    let resident = Decoder::from_gguf(&path, config(&path)).expect("resident load");
    let want = greedy(&resident);
    let before = list(&dir);
    drop(greedy(&load(&path, N / 2)));
    let profile = new_profile(&dir, &before);
    let good = std::fs::read(&profile).unwrap();
    let text = String::from_utf8(good.clone()).unwrap();
    let at = text.find("\"model\":\"").unwrap() + 9;
    let mut other = good.clone();
    other[at] = if other[at] == b'0' { b'1' } else { b'0' };

    for slots in SLOTS {
        for (state, bytes, wait) in [
            ("warm, racing the decode", Some(&good[..]), false),
            ("warm", Some(&good[..]), true),
            ("cold", None, false),
            ("corrupt", Some(&good[..good.len() / 2]), false),
            ("of another file", Some(&other[..]), false),
        ] {
            match bytes {
                Some(bytes) => std::fs::write(&profile, bytes).unwrap(),
                None => std::fs::remove_file(&profile).unwrap(),
            }
            let d = load(&path, slots);
            if wait {
                warmed(&d, 1);
            }
            let got = greedy(&d);
            assert_eq!(got.0, want.0, "{slots} slots, {state}: tokens");
            for (step, (g, w)) in got.1.iter().zip(&want.1).enumerate() {
                let gaps = g.iter().zip(w).map(|(a, b)| (a - b).abs());
                let gap = gaps.fold(0f32, common::nan_max);
                let ok = tolerance.is_none_or(|t| if t == 0.0 { g == w } else { gap <= t });
                assert!(ok, "{slots} slots, {state}: step {step} is out by {gap}");
            }
            let st = store(&d).stats();
            assert!(st.peak_resident_bytes <= store(&d).budget_bytes() as u64);
            if !state.starts_with("warm") {
                assert_eq!(st.warmed, 0, "{slots} slots, {state}: {st:?}");
            }
            drop(d);
            // Whatever was there, the run leaves a profile the next reads.
            let left = std::fs::read(&profile).expect("a profile");
            serde_json::from_slice::<serde_json::Value>(&left).expect("a whole one");
        }
    }
    std::fs::remove_file(&path).ok();
    std::fs::remove_file(&profile).ok();
}

/// Sabotage: have `ExpertStore::place` accept a warmed expert's bytes for
/// the wrong key (`keys` shifted by one in `warm_all`) and the logits of
/// the warm runs are wrong.
#[test]
fn no_profile_changes_the_answer_on_the_host() {
    // A Metal build's streamed layers take Metal launches the resident
    // host run does not; the test below holds those.
    let tolerance = (!cfg!(feature = "metal")).then_some(0.0);
    assert_no_profile_changes_the_answer("profile", tolerance);
}

/// The tolerance is `out_of_core_moe.rs`'s, for the same reason: which
/// launch serves a layer depends on what is resident.
#[test]
#[ignore = "needs a Metal device"]
#[cfg(feature = "metal")]
fn no_profile_changes_the_answer_on_metal() {
    // SAFETY: the ignored tests of a Metal build run by themselves, and
    // this is set before anything is loaded.
    unsafe {
        std::env::set_var("FRINK_METAL", "1");
        std::env::set_var("FRINK_METAL_ATTN", "1");
    }
    assert_no_profile_changes_the_answer("profile-metal", Some(4e-3));
}

/// A restart holds the experts the last run chose most, before a token
/// has asked for any, and evicts none of them to get there.
///
/// Sabotage: sort `seed`'s experts the other way and the coldest are
/// resident.
#[test]
fn a_restart_begins_with_the_experts_the_last_run_used_most() {
    let _alone = alone();
    let dir = profiles();
    let path = write_fixture("profile-restart", 256);
    let before = list(&dir);
    let d = load(&path, N / 4);
    greedy(&d);
    let mut used: Vec<(u64, ExpertKey)> = Vec::new();
    for (layer, l) in d.layers.iter().enumerate() {
        for (expert, n) in l.moe.activation_counts.totals().into_iter().enumerate() {
            let (layer, expert) = (layer as u32, expert as u32);
            used.push((n, ExpertKey { layer, expert }));
        }
    }
    drop(d);
    used.sort_by_key(|&(n, _)| std::cmp::Reverse(n));
    let least = used[N / 4 - 1].0;
    assert!(least > used[N - 1].0, "every expert is as hot: {used:?}");

    let d = load(&path, N / 4);
    warmed(&d, N / 4);
    for &(n, key) in &used {
        let resident = store(&d).is_resident(key);
        assert!(
            resident || n <= least,
            "{key:?}, chosen {n} times, is not there"
        );
        assert!(!resident || n >= least, "{key:?}, chosen {n} times, is");
    }
    let st = store(&d).stats();
    assert_eq!((st.misses, st.evictions), (0, 0));
    drop(d);
    std::fs::remove_file(new_profile(&dir, &before)).ok();
    std::fs::remove_file(&path).ok();
}

/// A model in several files has one profile, and a change to any of its
/// files is a change of the model. The weights are not read for it.
///
/// Sabotage: hash only the first shard in `fingerprint` and the second
/// half goes red.
#[test]
fn a_split_model_is_one_model_and_every_part_counts() {
    let _alone = alone();
    let dir = profiles();
    let parts = write_split_fixture("profile-split", 256);
    let before = list(&dir);
    drop(greedy(&load(&parts[0], N / 2)));
    let profile = new_profile(&dir, &before);
    let kept = std::fs::read(&profile).unwrap();

    let d = load(&parts[0], N / 2);
    warmed(&d, 1);
    drop(d);
    let second = std::fs::File::options()
        .write(true)
        .open(&parts[1])
        .unwrap();
    second
        .set_modified(SystemTime::now() + Duration::from_secs(60))
        .unwrap();
    std::fs::write(&profile, kept).unwrap();
    let d = load(&parts[0], N / 2);
    std::thread::sleep(Duration::from_millis(200));
    assert_eq!(store(&d).stats().warmed, 0, "an old profile was used");
    drop(d);
    for file in parts.iter().chain([&profile]) {
        std::fs::remove_file(file).ok();
    }
}

/// A profile that cannot be written costs the profile, not the answer,
/// neither during the run nor at unload.
#[test]
fn a_profile_that_cannot_be_written_fails_nothing() {
    let _alone = alone();
    let dir = profiles();
    let path = write_fixture("profile-unwritable", 256);
    let before = list(&dir);
    let want = greedy(&load(&path, N / 2));
    let profile = new_profile(&dir, &before);
    // A folder in the file's place: it neither reads as a profile nor can
    // a file be renamed over it.
    std::fs::remove_file(&profile).unwrap();
    std::fs::create_dir(&profile).unwrap();
    let d = Arc::new(load(&path, N / 2));
    frink_models::expert_profile::write_all();
    assert_eq!(greedy(&d).0, want.0);
    frink_models::expert_profile::write_all();
    assert_eq!(greedy(&d).0, want.0);
    drop(d);
    assert!(profile.is_dir());
    let left: Vec<_> = list(&dir);
    assert!(
        left.iter().all(|p| p.extension().unwrap() == "json"),
        "{left:?}"
    );
    std::fs::remove_dir(&profile).ok();
    std::fs::remove_file(&path).ok();
}

/// Ctrl-C and SIGTERM end a run after its profile is written, and still
/// end it as the signal does. The test runs itself as the program.
#[cfg(unix)]
#[test]
fn a_run_ended_by_a_signal_leaves_its_profile() {
    use std::io::BufRead;
    use std::os::unix::process::ExitStatusExt;
    use std::process::{Command, Stdio};

    const CHILD: &str = "FRINK_TEST_PROFILE_CHILD";
    let _alone = alone();
    if let Some(path) = std::env::var_os(CHILD) {
        profiles();
        let d = load(&PathBuf::from(path), N / 2);
        greedy(&d);
        println!("\nready");
        std::thread::sleep(Duration::from_secs(60));
        return;
    }
    let path = write_fixture("profile-signal", 256);
    for signal in [libc_signal("TERM"), libc_signal("INT")] {
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "a_run_ended_by_a_signal_leaves_its_profile"])
            .arg("--nocapture")
            .env(CHILD, &path)
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let out = std::io::BufReader::new(child.stdout.take().unwrap());
        assert!(out.lines().map_while(Result::ok).any(|l| l == "ready"));
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("expert-profiles-{}", child.id()));
        assert!(list(&dir).is_empty(), "written before the signal");
        let sent = Command::new("kill")
            .args([format!("-{}", signal.0), child.id().to_string()])
            .status();
        assert!(sent.unwrap().success());
        assert_eq!(child.wait().unwrap().signal(), Some(signal.1));
        assert_eq!(list(&dir).len(), 1, "no profile after {}", signal.0);
        std::fs::remove_dir_all(dir).ok();
    }
    std::fs::remove_file(&path).ok();
}

#[cfg(unix)]
fn libc_signal(name: &str) -> (&str, i32) {
    (name, if name == "INT" { 2 } else { 15 })
}
