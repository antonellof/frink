//! Models from the Hugging Face Hub: the transport here, which files make
//! a model and where they go in [`fetch`], and `-hf` in [`hf_ref`].
//!
//! ## Why a client dependency at all
//!
//! `axum`/`hyper` are the server side, and the `huggingface_hub` CLI is
//! not installed on most machines, is not resumable under our control, and
//! reports progress only to its own terminal. A download the UI can show a
//! real progress bar for needs the byte counter in-process, so `ureq` (blocking, rustls) is
//! added -- deliberately with `default-features = false` so it brings
//! rustls and webpki-roots, most of which the TLS-serving side already
//! pulled in, and not a second async runtime.
//!
//! Blocking on purpose: every call here runs on `spawn_blocking`
//! alongside the file writes it feeds, so the Tokio reactor is never
//! parked on a socket read.
//!
//! ## Redirects and resume
//!
//! `…/resolve/main/<file>` redirects to a CDN host. Whether a `Range`
//! header survives that hop is not something this code assumes: it asks
//! for a range and then believes the *status*. Only a `206` counts as a
//! resume; a `200` means the server is sending the whole file from byte
//! zero, and the caller truncates rather than appending a second copy of
//! the prefix onto the first.

pub mod fetch;
pub mod hf_ref;

use std::io::Read;
use std::net::{SocketAddr, ToSocketAddrs};
use std::time::Duration;

/// Hub base URL. `HF_ENDPOINT` is the same variable the official client
/// reads, for mirrors and air-gapped caches. It is operator
/// configuration, never taken from a request body.
fn endpoint() -> String {
    std::env::var("HF_ENDPOINT")
        .ok()
        .map(|e| e.trim_end_matches('/').to_string())
        .unwrap_or_else(|| "https://huggingface.co".to_string())
}

fn token() -> Option<String> {
    ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"]
        .iter()
        .find_map(|k| std::env::var(k).ok())
        .filter(|t| !t.trim().is_empty())
}

/// Resolves a host and returns its addresses **IPv4 first**.
///
/// Not cosmetic. `huggingface.co` publishes eight AAAA records and four
/// A records, and the client tries them in order with a *halving* share
/// of the connect deadline each time. On a host with no IPv6 route --
/// which is most laptops, most CI, and every container run without
/// `--ipv6` -- every AAAA attempt burns until it times out, and the
/// budget is exhausted before the first working A record is reached.
/// The observable symptom is a download that sits at zero bytes and
/// then fails with "connection timed out" on a host where `curl` to the
/// same URL succeeds instantly, because curl does Happy Eyeballs and
/// this client does not.
///
/// Ordering rather than filtering: an IPv6-only host still gets its
/// AAAA records, just after the A records, and a connect to an
/// unreachable IPv4 address fails immediately (`ENETUNREACH`) rather
/// than hanging, so the cost of the wrong guess is bounded in the
/// direction that matters.
fn resolve_ipv4_first(netloc: &str) -> std::io::Result<Vec<SocketAddr>> {
    let mut addrs: Vec<SocketAddr> = netloc.to_socket_addrs()?.collect();
    // Stable sort: the resolver's own ordering is preserved inside each
    // family, so DNS round-robin still spreads load.
    addrs.sort_by_key(|addr| !addr.is_ipv4());
    Ok(addrs)
}

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        // Enough for a cold CDN edge to answer, short enough that a
        // black-holed address does not hold a blocking thread for
        // anything like a user's patience.
        .timeout_connect(Duration::from_secs(10))
        .resolver(resolve_ipv4_first)
        .build()
}

fn with_auth(req: ureq::Request) -> ureq::Request {
    match token() {
        Some(t) => req.set("Authorization", &format!("Bearer {t}")),
        None => req,
    }
}

/// Every file in `repo` as its path there, sorted.
fn list_files(repo: &str) -> Result<Vec<String>, String> {
    let url = format!("{}/api/models/{repo}", endpoint());
    let response = with_auth(agent().get(&url))
        .call()
        .map_err(|e| format!("listing {repo} on the Hub failed: {e}"))?;
    let body = response
        .into_string()
        .map_err(|e| format!("reading the file list for {repo}: {e}"))?;
    let value: serde_json::Value = serde_json::from_str(&body)
        .map_err(|e| format!("the Hub's file list for {repo} was not JSON: {e}"))?;
    let mut names: Vec<String> = value
        .get("siblings")
        .and_then(|s| s.as_array())
        .map(|entries| {
            entries
                .iter()
                .filter_map(|e| e.get("rfilename")?.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    names.sort();
    Ok(names)
}

/// The one model in `repo` that `pattern` names, by its first file. `*`
/// runs over folders too.
pub fn resolve_glob(repo: &str, pattern: &str) -> Result<String, String> {
    pick(repo, pattern, &list_files(repo)?)
}

/// [`resolve_glob`] in a list of files. A pattern that several models match
/// is refused with their names. A projector, a draft or an imatrix is only
/// meant when no model matches.
fn pick(repo: &str, pattern: &str, files: &[String]) -> Result<String, String> {
    let mut found: Vec<String> = Vec::new();
    for file in files.iter().filter(|f| glob_matches(pattern, f)) {
        // Any part stands for the model, which goes by its first.
        let first = fetch::parts_of(file)?.swap_remove(0);
        if !found.contains(&first) {
            found.push(first);
        }
    }
    if found.iter().any(|f| hf_ref::is_model(f)) {
        found.retain(|f| hf_ref::is_model(f));
    }
    match found.len() {
        1 => Ok(found.swap_remove(0)),
        0 => Err(hf_ref::nothing_matches(
            repo,
            &format!("'{pattern}'"),
            files,
        )),
        _ => Err(format!(
            "'{pattern}' matches more than one model in {repo}; name one: {}",
            found.join(", ")
        )),
    }
}

/// The model `pattern` names in `repo`, in `dir`: its first file. One that
/// is there already is left as it is.
pub fn fetch_matching(
    watch: &dyn fetch::Watch,
    repo: &str,
    pattern: &str,
    dir: &std::path::Path,
    strays: fetch::Strays,
) -> Result<std::path::PathBuf, String> {
    let repo = fetch::sanitize_repo(repo)?;
    let file = resolve_glob(&repo, pattern)?;
    if let Some(path) = fetch::find_local(dir, &repo, &file) {
        return Ok(path);
    }
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let open = |path: &str, from| open_file(&repo, path, from);
    fetch::fetch_model(watch, &repo, &file, dir, strays, &open)
}

/// An open response body plus what the caller needs to write it.
pub struct HubFile {
    pub body: Box<dyn Read + Send>,
    /// Total size of the *whole* file when the server states one, not
    /// of the remaining range: the caller's progress counter is
    /// cumulative. `None` when there is no usable `Content-Length`,
    /// which is a real case and means an indeterminate progress bar
    /// rather than a fabricated total.
    pub total_bytes: Option<u64>,
    /// True only on a `206`. See the module docs.
    pub resumed: bool,
}

/// Opens `repo`/`filename` for reading, asking to resume at
/// `resume_from` when that is non-zero.
pub fn open_file(repo: &str, filename: &str, resume_from: u64) -> Result<HubFile, String> {
    let url = format!("{}/{repo}/resolve/main/{filename}", endpoint());
    let mut req = with_auth(agent().get(&url));
    if resume_from > 0 {
        req = req.set("Range", &format!("bytes={resume_from}-"));
    }
    let response = req
        .call()
        .map_err(|e| format!("downloading {filename} from {repo} failed: {e}"))?;

    let status = response.status();
    let resumed = status == 206 && resume_from > 0;
    let total_bytes = if resumed {
        content_range_total(response.header("content-range"))
    } else {
        response
            .header("content-length")
            .and_then(|v| v.trim().parse::<u64>().ok())
    };
    Ok(HubFile {
        body: Box::new(response.into_reader()),
        total_bytes,
        resumed,
    })
}

/// Total size out of `Content-Range: bytes 100-999/1000`. `None` for
/// the `*/unknown` form, which is legal and means exactly that.
fn content_range_total(header: Option<&str>) -> Option<u64> {
    let total = header?.rsplit('/').next()?.trim();
    total.parse::<u64>().ok()
}

/// Matches a `*`-glob against a filename. `*` matches any run of
/// characters including none; every other character is literal.
///
/// Enough for the Hub filename patterns people actually type
/// (`*.gguf`, `*Q4_K_M*.gguf`) and small enough to read in one go.
pub fn glob_matches(pattern: &str, name: &str) -> bool {
    let segments: Vec<&str> = pattern.split('*').collect();
    if segments.len() == 1 {
        return pattern == name;
    }
    let mut rest = name;
    if let Some(first) = segments.first() {
        let Some(stripped) = rest.strip_prefix(first) else {
            return false;
        };
        rest = stripped;
    }
    if let Some(last) = segments.last() {
        let Some(stripped) = rest.strip_suffix(last) else {
            return false;
        };
        // A pattern like "a*b" over "ab" leaves nothing between: fine.
        rest = stripped;
    }
    for middle in segments
        .iter()
        .skip(1)
        .take(segments.len().saturating_sub(2))
    {
        match rest.find(*middle) {
            Some(at) => rest = &rest[at + middle.len()..],
            None => return false,
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_content_range_yields_the_whole_file_size_not_the_slice() {
        assert_eq!(content_range_total(Some("bytes 100-999/1000")), Some(1000));
    }

    #[test]
    fn an_unknown_content_range_total_is_not_invented() {
        assert_eq!(content_range_total(Some("bytes 0-99/*")), None);
        assert_eq!(content_range_total(None), None);
        assert_eq!(content_range_total(Some("garbage")), None);
    }

    #[test]
    fn resolution_puts_every_ipv4_address_ahead_of_every_ipv6_one() {
        // localhost resolves to both families on most hosts; the shape
        // of the answer is what matters, not which addresses appear.
        let addrs = resolve_ipv4_first("localhost:443").expect("localhost must resolve");
        assert!(!addrs.is_empty());
        let first_v6 = addrs.iter().position(|a| !a.is_ipv4());
        let last_v4 = addrs.iter().rposition(|a| a.is_ipv4());
        if let (Some(first_v6), Some(last_v4)) = (first_v6, last_v4) {
            assert!(
                last_v4 < first_v6,
                "an IPv6 address was ordered ahead of an IPv4 one: {addrs:?}"
            );
        }
    }

    fn files(names: &[&str]) -> Vec<String> {
        names.iter().map(|n| n.to_string()).collect()
    }

    #[test]
    fn a_pattern_looks_in_folders_and_names_a_split_model_by_its_first_part() {
        let repo = files(&[
            "Q4_K_M/m-Q4_K_M-00001-of-00002.gguf",
            "Q4_K_M/m-Q4_K_M-00002-of-00002.gguf",
            "README.md",
            "m-Q8_0.gguf",
            "mmproj-F16.gguf",
        ]);
        let first = "Q4_K_M/m-Q4_K_M-00001-of-00002.gguf";
        for pattern in ["*Q4_K_M*.gguf", "Q4_K_M/*", "*-00002-of-00002.gguf", first] {
            assert_eq!(pick("a/b", pattern, &repo).unwrap(), first, "{pattern}");
        }
        assert_eq!(pick("a/b", "*8_0.gguf", &repo).unwrap(), "m-Q8_0.gguf");
        assert_eq!(pick("a/b", "*F16*", &repo).unwrap(), "mmproj-F16.gguf");
        assert_eq!(pick("a/b", "README.md", &repo).unwrap(), "README.md");
    }

    #[test]
    fn a_pattern_that_names_no_one_model_is_refused_with_what_there_is() {
        let repo = files(&[
            "Q4/m-Q4-00001-of-00002.gguf",
            "Q4/m-Q4-00002-of-00002.gguf",
            "m-Q8.gguf",
            "mmproj-F16.gguf",
        ]);
        let error = pick("a/b", "*.gguf", &repo).unwrap_err();
        let both = "name one: Q4/m-Q4-00001-of-00002.gguf, m-Q8.gguf";
        assert!(error.ends_with(both), "{error}");
        let error = pick("a/b", "*Q5*", &repo).unwrap_err();
        assert!(
            error.contains("'*Q5*'") && error.contains("m-Q8.gguf"),
            "{error}"
        );
        // One name for a split model, not one for each part.
        assert!(!error.contains("00002-of-00002.gguf"), "{error}");
        let error = pick("a/b", "*.gguf", &files(&["model.safetensors"])).unwrap_err();
        assert!(error.contains("no GGUF at all"), "{error}");
    }

    #[test]
    fn the_endpoint_has_no_trailing_slash_to_double_up() {
        // Default, and any override, must join cleanly with "/api/...".
        assert!(!endpoint().ends_with('/'));
    }
}
