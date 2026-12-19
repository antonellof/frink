//! Whether a checkpoint loads resident or streams its routed experts,
//! and through how large a cache: one decision for `frink` and
//! `frink-server`, which each had their own and disagreed (the CLI
//! ignored `FRINK_SSD_STREAMING=1` and a budget it could not parse).
//!
//! Explicit settings win in both directions. With none, experts stream
//! only when the weights do not fit: streaming is slower than resident,
//! so it is how a model that could not run at all runs, not a default.
//! Whoever loads prints [`ExpertBudget::notice`], because a slow run must
//! not be a silent one.

use frink_core::host_memory::{available_bytes, FIT_HEADROOM_BYTES};
use frink_gguf::ShardedGguf;

use crate::loader::is_streamable_expert;
use crate::models::deepseek41::is_read_by_row;

/// The cache under `FRINK_SSD_STREAMING=1` with no size given, and the
/// least the automatic choice takes: one too small to hold a decode
/// step's experts reads every one of them again at each use.
const DEFAULT_CACHE_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// What a checkpoint weighs in memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Weights {
    pub total: u64,
    /// Of those, the routed experts the store can hold.
    pub experts: u64,
}

impl Weights {
    /// Every shard of `file`, less what is never loaded: `deepseek41`'s
    /// Engram table, hundreds of gigabytes read from disk by the row.
    pub fn of(file: &ShardedGguf) -> Self {
        let mut w = Weights {
            total: 0,
            experts: 0,
        };
        let arch = file.metadata_str("general.architecture").unwrap_or("");
        for (_, t) in file.tensors() {
            if is_read_by_row(arch, &t.name) {
                continue;
            }
            let bytes = t.byte_len().unwrap_or(0) as u64;
            w.total = w.total.saturating_add(bytes);
            if is_streamable_expert(t) {
                w.experts = w.experts.saturating_add(bytes);
            }
        }
        w
    }
}

/// The store's budget, and what to tell whoever started the load.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertBudget {
    /// `None` loads every expert resident.
    pub cache_bytes: Option<u64>,
    pub notice: Option<String>,
}

/// What the environment asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Setting {
    /// `FRINK_EXPERT_CACHE_BYTES`, or the default size under
    /// `FRINK_SSD_STREAMING=1`.
    Stream(u64),
    /// `FRINK_SSD_STREAMING=0`.
    Resident,
    Unset,
}

/// A size wins over `FRINK_SSD_STREAMING`, either way that is set.
fn setting(cache_bytes: Option<&str>, streaming: Option<&str>) -> Result<Setting, String> {
    let streaming = match streaming.map(str::trim) {
        None | Some("") => Setting::Unset,
        Some("1" | "true" | "on") => Setting::Stream(DEFAULT_CACHE_BYTES),
        Some("0" | "false" | "off") => Setting::Resident,
        Some(v) => return Err(format!("FRINK_SSD_STREAMING={v:?} is not `1` or `0`")),
    };
    match cache_bytes {
        None => Ok(streaming),
        Some(v) => v.trim().parse().map(Setting::Stream).map_err(|_| {
            format!("FRINK_EXPERT_CACHE_BYTES must be a non-negative integer, got {v:?}")
        }),
    }
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

/// The decision with nothing set. `available` of `None` is a platform
/// that would not say, which is never read as "no memory".
fn automatic(w: Weights, available: Option<u64>) -> ExpertBudget {
    let resident = |notice| ExpertBudget {
        cache_bytes: None,
        notice,
    };
    let Some(available) = available else {
        return resident(None);
    };
    // What the KV cache, the activations and the system are left. No
    // more than the model's own size: a kilobyte model was refused on a
    // host with less than the full headroom free (#863).
    let usable = available.saturating_sub(FIT_HEADROOM_BYTES.min(w.total));
    if w.total <= usable {
        return resident(None);
    }
    let sizes = format!(
        "the weights are {:.1} GiB and {:.1} GiB of memory is available",
        gib(w.total),
        gib(available)
    );
    if w.experts == 0 {
        // As llama.cpp runs it: the weights are mapped, and the system
        // pages them in and out.
        return resident(Some(format!(
            "{sizes}. There are no experts here that stream on their own, so the model runs from \
             the mapped file and may be slow; a smaller quantization needs less memory"
        )));
    }
    // Everything but the experts stays resident, so the cache gets what
    // is left after it.
    let cache = usable
        .saturating_sub(w.total - w.experts)
        .max(DEFAULT_CACHE_BYTES)
        .min(w.experts);
    ExpertBudget {
        cache_bytes: Some(cache),
        notice: Some(format!(
            "{sizes}: streaming {:.1} GiB of experts from disk through a {:.1} GiB cache, which \
             is slower than holding them in memory. FRINK_EXPERT_CACHE_BYTES sets the cache, \
             FRINK_SSD_STREAMING=0 turns this off",
            gib(w.experts),
            gib(cache)
        )),
    }
}

/// How to load a checkpoint of these `weights` in this process.
pub fn expert_budget(weights: Weights) -> Result<ExpertBudget, String> {
    let var = |name: &str| match std::env::var(name) {
        Ok(v) => Ok(Some(v)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(e) => Err(format!("{name}: {e}")),
    };
    let (bytes, streaming) = (
        var("FRINK_EXPERT_CACHE_BYTES")?,
        var("FRINK_SSD_STREAMING")?,
    );
    Ok(match setting(bytes.as_deref(), streaming.as_deref())? {
        Setting::Stream(b) => ExpertBudget {
            cache_bytes: Some(b),
            notice: None,
        },
        Setting::Resident => ExpertBudget {
            cache_bytes: None,
            notice: None,
        },
        Setting::Unset => automatic(weights, available_bytes()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1 << 30;

    fn moe(total: u64, experts: u64) -> Weights {
        Weights { total, experts }
    }

    #[test]
    fn weights_that_fit_stay_resident_without_a_word() {
        let b = automatic(moe(8 * GB, 7 * GB), Some(32 * GB));
        assert_eq!((b.cache_bytes, b.notice), (None, None));
    }

    /// Filling memory to the last byte leaves nothing for the KV cache.
    #[test]
    fn the_headroom_comes_out_before_the_comparison() {
        assert!(automatic(moe(30 * GB, 25 * GB), Some(32 * GB))
            .cache_bytes
            .is_some());
        assert_eq!(
            automatic(moe(28 * GB, 25 * GB), Some(32 * GB)).cache_bytes,
            None
        );
    }

    /// The tensors that are not experts are resident whatever the cache
    /// is, so a cache of everything usable would not fit beside them.
    #[test]
    fn the_cache_gets_what_the_resident_tensors_leave() {
        let b = automatic(moe(155 * GB, 145 * GB), Some(64 * GB));
        assert_eq!(b.cache_bytes, Some(50 * GB));
        let notice = b.notice.expect("a slow run says so");
        assert!(notice.contains("50.0 GiB cache"), "{notice}");
    }

    #[test]
    fn the_cache_keeps_its_floor_and_never_exceeds_the_experts() {
        let floor = automatic(moe(100 * GB, 90 * GB), Some(8 * GB));
        assert_eq!(floor.cache_bytes, Some(DEFAULT_CACHE_BYTES));
        let few = automatic(moe(10 * GB, GB), Some(8 * GB));
        assert_eq!(few.cache_bytes, Some(GB));
    }

    /// Streaming cannot help a model without experts, and it was told
    /// that it would. It loads as llama.cpp loads it, and says why it is
    /// slow.
    #[test]
    fn a_model_without_experts_is_never_streamed() {
        let b = automatic(moe(40 * GB, 0), Some(16 * GB));
        assert_eq!(b.cache_bytes, None);
        assert!(b.notice.unwrap().contains("no experts"));
    }

    /// #863: 2.6 GiB free, and a fixture of kilobytes.
    #[test]
    fn a_tiny_model_fits_a_host_with_less_than_the_headroom_free() {
        for experts in [0, 100 << 10] {
            let b = automatic(moe(200 << 10, experts), Some(26 * GB / 10));
            assert_eq!((b.cache_bytes, b.notice), (None, None));
        }
    }

    #[test]
    fn an_unknown_amount_of_memory_never_streams() {
        assert_eq!(automatic(moe(155 * GB, 145 * GB), None).cache_bytes, None);
    }

    #[test]
    fn a_size_wins_over_the_switch_and_a_bad_value_is_refused() {
        assert_eq!(setting(None, None), Ok(Setting::Unset));
        assert_eq!(setting(None, Some("0")), Ok(Setting::Resident));
        assert_eq!(
            setting(None, Some("1")),
            Ok(Setting::Stream(DEFAULT_CACHE_BYTES))
        );
        for switch in [None, Some("0"), Some("1")] {
            assert_eq!(setting(Some("123"), switch), Ok(Setting::Stream(123)));
        }
        assert!(setting(Some("16GB"), None).is_err());
        assert!(setting(None, Some("maybe")).is_err());
    }

    /// The Engram table is on disk and not in memory: counted, a machine
    /// that holds the rest of the model would stream its experts for
    /// nothing, and every other one would be given too small a cache.
    #[test]
    fn a_table_read_by_the_row_does_not_have_to_fit() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/deepseek41_q8_tiny.gguf"
        );
        let file = ShardedGguf::open(path).unwrap();
        let bytes = |t: &frink_gguf::TensorInfo| t.byte_len().unwrap() as u64;
        let all: u64 = file.tensors().map(|(_, t)| bytes(t)).sum();
        let table = bytes(file.find_tensor("per_layer_token_embd.weight").unwrap());
        let w = Weights::of(&file);
        assert!(table > 0 && w.experts > 0);
        assert_eq!(w.total, all - table);
        // Room for the model and its headroom, not for the table too.
        let available = Some(2 * w.total);
        assert_eq!(automatic(w, available).cache_bytes, None);
        let counted = moe(all + w.total, w.experts);
        assert!(automatic(counted, available).cache_bytes.is_some());
    }

    /// The split read from a file: a MoE's quantized experts count, a
    /// dense model has none.
    #[test]
    fn a_files_experts_are_counted_apart() {
        let of = |name: &str| {
            let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
            Weights::of(&ShardedGguf::open(format!("{dir}/{name}")).unwrap())
        };
        let moe = of("deepseek4_q8_tiny.gguf");
        assert!(0 < moe.experts && moe.experts < moe.total, "{moe:?}");
        // The store holds quantized experts only.
        assert_eq!(of("deepseek4_tiny.gguf").experts, 0);
        assert_eq!(of("llama_biases_tiny.gguf").experts, 0);
    }
}
