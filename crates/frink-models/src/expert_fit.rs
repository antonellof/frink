//! Whether a checkpoint loads resident or streams its routed experts,
//! and through how large a cache: one decision for `frink` and
//! `frink-server`, which each had their own and disagreed (the CLI
//! ignored `FRINK_SSD_STREAMING=1` and a budget it could not parse).
//!
//! Explicit settings win in both directions. With none, experts stream
//! only when the weights do not fit: streaming is slower than resident,
//! so it is how a model that could not run at all runs, not a default.
//! Whoever loads prints [`ExpertBudget::notice`], because a slow run must
//! not be a silent one. What the cache came to, how much of the model is
//! in memory and how much is read from disk is [`StreamingPlan`]'s to
//! say, once the store is sized and before anything runs.

use frink_core::host_memory::{available_bytes, total_bytes, FIT_HEADROOM_BYTES};
use frink_gguf::ShardedGguf;

use crate::device_budget::human;
use crate::loader::is_streamable_expert;
use crate::row_table::is_read_by_row;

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
    /// Every shard of `file`, less what is never loaded: the n-gram
    /// table, up to hundreds of gigabytes read from disk by the row.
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
            if is_streamable_expert(arch, t) {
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

/// What `available` bytes leave a model weighing `total`: the KV cache,
/// the activations and the system come out first. No more for them than
/// the model's own size: a kilobyte model was refused on a host with less
/// than the full headroom free (#863).
fn usable(available: u64, total: u64) -> u64 {
    available.saturating_sub(FIT_HEADROOM_BYTES.min(total))
}

/// What the expert cache of a model weighing `total` leaves to everything
/// else on the machine: the usual headroom, or an eighth of the machine
/// where that is more. More than [`usable`] leaves, because mapped weights
/// can be dropped when other programs need the room, and a cache is locked,
/// or swapped.
pub(crate) fn cache_reserve(total: u64) -> u64 {
    reserve_of(total_bytes().unwrap_or(0), total)
}

fn reserve_of(machine: u64, total: u64) -> u64 {
    FIT_HEADROOM_BYTES.max(machine / 8).min(total)
}

/// What a model that runs whole on one device holds beside its weights,
/// and what that device allows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Beside {
    /// A sequence's history at the run's context ([`history_bytes`]).
    pub history: u64,
    /// The GPU's largest buffer and its recommended working set, where the
    /// model runs there.
    pub gpu: Option<(u64, u64)>,
}

impl Beside {
    /// For a run of `positions` tokens of `file`. Nothing for a model whose
    /// history is not known here: its context is checked on its own
    /// ([`crate::residency_report`]), and its cache cut when it is built.
    pub fn of(file: &ShardedGguf, positions: usize) -> Self {
        let Some(history) = history_bytes(file, positions) else {
            return Self::default();
        };
        #[cfg(feature = "metal")]
        let gpu = frink_core::metal_dense_enabled().then(gpu_limits).flatten();
        #[cfg(not(feature = "metal"))]
        let gpu = None;
        Self { history, gpu }
    }
}

/// The GPU's largest buffer and its recommended working set.
#[cfg(feature = "metal")]
pub(crate) fn gpu_limits() -> Option<(u64, u64)> {
    Some((
        frink_metal::expert_slab::largest_slab_bytes()?,
        frink_metal::gpu::probe_recommended_working_set_bytes()?,
    ))
}

/// The most a sequence of `positions` tokens holds, for the engines that
/// can say so from a file's header.
pub fn history_bytes(file: &ShardedGguf, positions: usize) -> Option<u64> {
    crate::models::deepseek4::history_bytes(file, positions)
}

/// The bytes `available` has for a cache beside `held` and the `reserve` of
/// [`cache_reserve`]. The automatic choice and the lock both take theirs
/// from here, so a cache that is chosen can be locked.
fn room_for_cache(available: u64, reserve: u64, held: u64) -> u64 {
    available.saturating_sub(reserve).saturating_sub(held)
}

/// The bytes a GPU's `working_set` has for a cache beside `held`. The usual
/// headroom, since the system's share is not in a working set.
fn room_on_gpu(working_set: u64, total: u64, held: u64) -> u64 {
    usable(working_set, total).saturating_sub(held)
}

/// The decision with nothing set. `available` of `None` is a platform
/// that would not say, which is never read as "no memory".
///
/// Weights that fit stay resident up to the usual headroom: they are mapped,
/// and the system takes their pages back when it must. A cache leaves
/// `reserve` ([`cache_reserve`]).
fn automatic(w: Weights, beside: Beside, available: Option<u64>, reserve: u64) -> ExpertBudget {
    let resident = |notice| ExpertBudget {
        cache_bytes: None,
        notice,
    };
    let Some(available) = available else {
        return resident(None);
    };
    let on_gpu = beside.gpu.map_or(u64::MAX, |(_, set)| set);
    let fits = usable(available.min(on_gpu), w.total);
    if w.total.saturating_add(beside.history) <= fits {
        return resident(None);
    }
    let mut sizes = format!(
        "the weights are {:.1} GiB and {:.1} GiB of memory is available",
        gib(w.total),
        gib(available)
    );
    if on_gpu < available {
        sizes += &format!(", {:.1} GiB of it to the GPU", gib(on_gpu));
    }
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
    let held = w.total - w.experts + beside.history;
    let cache = room_for_cache(available, reserve, held)
        .min(room_on_gpu(on_gpu, w.total, held))
        .max(DEFAULT_CACHE_BYTES)
        .min(beside.gpu.map_or(u64::MAX, |(largest, _)| largest))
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

/// How to load a checkpoint of these `weights` in this process, with
/// `beside` in memory too.
pub fn expert_budget(weights: Weights, beside: Beside) -> Result<ExpertBudget, String> {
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
        Setting::Unset => {
            let reserve = cache_reserve(weights.total);
            automatic(weights, beside, available_bytes(), reserve)
        }
    })
}

/// A streamed model as its store was built: what of it is where.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StreamingPlan {
    pub(crate) weights: Weights,
    /// Bytes of the experts that are streamed: an F32 layer's stay
    /// resident, so not always `weights.experts`.
    pub(crate) streamed: u64,
    pub(crate) experts: usize,
    /// The cache, of one expert each.
    pub(crate) slots: usize,
    pub(crate) slot_bytes: usize,
    /// [`frink_core::expert_slab::SlotMemory::kind`].
    pub(crate) memory: &'static str,
    /// Bytes of the cache that will be locked in RAM; `None` when that
    /// was not asked for.
    pub(crate) locked: Option<u64>,
    /// The device allows fewer slots than the budget buys.
    pub(crate) cut_for_gpu: bool,
}

impl StreamingPlan {
    fn cache(&self) -> u64 {
        self.slots as u64 * self.slot_bytes as u64
    }

    /// What is in memory whatever the cache holds.
    fn resident(&self) -> u64 {
        self.weights.total.saturating_sub(self.streamed)
    }

    /// How much of the cache may be locked in RAM with `available` bytes
    /// free, of which other models' caches still want `committed`: what is
    /// left once this model's resident tensors, which the load has mapped
    /// and not yet read, and `reserve` have their share. A machine that
    /// does not say what it has gets no lock.
    pub(crate) fn lockable(&self, available: Option<u64>, committed: u64, reserve: u64) -> u64 {
        available.map_or(0, |available| {
            let held = self.resident().saturating_add(committed);
            room_for_cache(available, reserve, held).min(self.cache())
        })
    }

    /// The cache a GPU can hold beside the resident tensors: one buffer of
    /// at most `largest`, in a working set of `working_set` less the usual
    /// headroom. No less than the automatic choice's floor, since a
    /// working set is a recommendation and a buffer's length is not.
    #[cfg(any(feature = "metal", test))]
    pub(crate) fn gpu_cache_limit(&self, largest: u64, working_set: u64) -> u64 {
        room_on_gpu(working_set, self.weights.total, self.resident())
            .max(DEFAULT_CACHE_BYTES)
            .min(largest)
    }

    /// What whoever waits for this model is told before it runs. No speed:
    /// none has been measured (ADR 0006).
    pub(crate) fn notice(&self) -> String {
        let (slots, experts) = (self.slots, self.experts);
        // The slots of a file of mixed types are as large as its largest
        // expert, so they can add up to more than the experts.
        let held = self.cache().min(self.streamed);
        let from_disk = if slots == experts {
            "Each expert is read from disk once, when it is first used".to_string()
        } else {
            format!(
                "The other {} of experts are read from disk whenever they are used",
                human(self.streamed - held)
            )
        };
        let cut = match self.cut_for_gpu {
            true => " That is the largest cache the GPU can hold.",
            false => "",
        };
        let locked = match self.locked {
            None => String::new(),
            Some(l) if l == self.cache() => " The cache is locked in memory as it fills.".into(),
            Some(l) => format!(
                " {} of the cache is locked in memory as it fills, and the rest can be swapped \
                 out: locking more would leave the system too little.",
                human(l)
            ),
        };
        format!(
            "expert store: {slots} of {experts} routed experts resident ({slots} slots x {} \
             bytes, {} memory). In memory: {} of the model's {}, the cache's {} included. \
             {from_disk}, which is slower than a model held in memory.{cut}{locked}",
            self.slot_bytes,
            self.memory,
            human(self.resident() + held),
            human(self.weights.total),
            human(held),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A gate and up in one tensor are weighed as what the store takes, so
    /// that a model too large for the machine streams.
    #[test]
    fn fused_experts_are_weighed_as_the_engine_streams_them() {
        let open = |name: &str| {
            let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
            ShardedGguf::open(format!("{dir}/{name}_q8_tiny.gguf")).unwrap()
        };
        let (zaya1, metis16) = (open("zaya1"), open("metis16"));
        let routed = [
            crate::models::zaya1::load_zaya1_engine(&zaya1, None)
                .unwrap()
                .routed_expert_bytes(),
            crate::models::metis16::load_metis16_engine(&metis16, None)
                .unwrap()
                .routed_expert_bytes(),
        ];
        for (file, routed) in [&zaya1, &metis16].into_iter().zip(routed) {
            assert_eq!(Weights::of(file).experts, routed as u64);
        }
    }

    fn plan(slots: usize) -> StreamingPlan {
        StreamingPlan {
            weights: moe(40 * GB, 30 * GB),
            streamed: 30 * GB,
            experts: 60,
            slots,
            slot_bytes: (GB / 2) as usize,
            memory: "host",
            locked: None,
            cut_for_gpu: false,
        }
    }

    /// The three figures and the warning, and no speed.
    #[test]
    fn a_streamed_run_is_told_what_is_in_memory_and_what_is_on_disk() {
        let said = plan(20).notice();
        for part in [
            "20 of 60 routed experts resident",
            "20.00 GiB of the model's 40.00 GiB, the cache's 10.00 GiB included",
            "other 20.00 GiB of experts are read from disk",
            "slower",
        ] {
            assert!(said.contains(part), "{part:?} not in: {said}");
        }
        assert!(
            !said.contains("tok/s") && !said.contains("locked"),
            "{said}"
        );
        let all = plan(60).notice();
        assert!(
            all.contains("read from disk once") && all.contains("slower"),
            "{all}"
        );
    }

    /// A cache over the largest buffer would not be allocated at all, and
    /// one over the working set would have the GPU's memory paged.
    #[test]
    fn a_cache_on_the_gpu_fits_its_buffer_and_its_working_set() {
        let mut p = plan(60);
        assert_eq!(p.gpu_cache_limit(80 * GB, 107 * GB), 80 * GB);
        assert_eq!(p.gpu_cache_limit(80 * GB, 60 * GB), 46 * GB);
        assert_eq!(p.gpu_cache_limit(80 * GB, 8 * GB), DEFAULT_CACHE_BYTES);
        p.cut_for_gpu = true;
        assert!(p.notice().contains("largest cache the GPU can hold"));
    }

    /// The lock takes what is left after the resident tensors, the
    /// headroom and what other caches were promised, never more than the
    /// cache, and nothing on a machine that does not say.
    ///
    /// Sabotage: drop the `resident()` term and the second is 20 GiB.
    #[test]
    fn the_lock_leaves_the_system_its_headroom() {
        let p = plan(40);
        assert_eq!(
            p.lockable(Some(64 * GB), 0, 4 * GB),
            20 * GB,
            "the whole cache"
        );
        assert_eq!(p.lockable(Some(24 * GB), 0, 4 * GB), 10 * GB);
        assert_eq!(p.lockable(Some(24 * GB), 7 * GB, 4 * GB), 3 * GB);
        assert_eq!(p.lockable(Some(12 * GB), 0, 4 * GB), 0);
        assert_eq!(p.lockable(None, 0, 0), 0);
        assert_eq!(reserve_of(128 * GB, 155 * GB), 16 * GB);
        assert_eq!(reserve_of(16 * GB, 155 * GB), 4 * GB);
        assert_eq!(reserve_of(16 * GB, 1 << 20), 1 << 20, "as #863");
        let some = StreamingPlan {
            locked: Some(10 * GB),
            ..p
        };
        assert!(some.notice().contains("10.00 GiB of the cache is locked"));
        let whole = StreamingPlan {
            locked: Some(20 * GB),
            ..p
        };
        assert!(whole.notice().contains("The cache is locked in memory"));
    }

    const GB: u64 = 1 << 30;

    fn moe(total: u64, experts: u64) -> Weights {
        Weights { total, experts }
    }

    /// The 155 GB DeepSeek-V4 file on a Mac with 128 GiB, idle: the GPU's
    /// buffer binds, then its working set once a long history takes room,
    /// and the host's memory when other programs have it.
    ///
    /// Sabotage: leave `beside.history` out of `held`, or `on_gpu` out of
    /// `room`.
    #[test]
    fn the_history_and_the_gpu_come_out_of_the_automatic_cache() {
        let w = moe(144 * GB, 137 * GB);
        let cache = |history, available: u64| {
            let gpu = Some((80 * GB, 107 * GB));
            let b = on_a_small_machine(w, Beside { history, gpu }, Some(available));
            b.cache_bytes.unwrap()
        };
        assert_eq!(cache(0, 120 * GB), 80 * GB, "one buffer");
        assert_eq!(cache(20 * GB, 120 * GB), 76 * GB, "the working set");
        assert_eq!(cache(0, 60 * GB), 49 * GB, "the machine");
        assert_eq!(cache(3 * GB, 60 * GB), 46 * GB);
        // What fits the machine and not the GPU streams.
        let w = moe(110 * GB, 100 * GB);
        let gpu = Beside {
            gpu: Some((80 * GB, 107 * GB)),
            ..Beside::default()
        };
        assert_eq!(
            on_a_small_machine(w, Beside::default(), Some(120 * GB)).cache_bytes,
            None
        );
        let b = on_a_small_machine(w, gpu, Some(120 * GB));
        assert_eq!(b.cache_bytes, Some(80 * GB));
        assert!(b.notice.unwrap().contains("107.0 GiB of it to the GPU"));
    }

    /// [`automatic`] where the reserve is the usual headroom.
    fn on_a_small_machine(w: Weights, beside: Beside, available: Option<u64>) -> ExpertBudget {
        automatic(w, beside, available, reserve_of(32 * GB, w.total))
    }

    /// 145 GiB of experts beside 10 GiB of other weights, on machines of
    /// several sizes with some of their memory in use. What is chosen above
    /// the floor can be locked to the last byte.
    ///
    /// Sabotage: give `automatic` or `lockable` a reserve of its own.
    #[test]
    fn the_cache_chosen_leaves_the_machine_its_share_and_can_be_locked() {
        let w = moe(155 * GB, 145 * GB);
        for (machine, available, cache) in [
            (16, 12, 2), // the floor
            (32, 28, 14),
            (64, 50, 32),
            (128, 115, 89),
            (128, 60, 34),
            (192, 150, 116),
        ] {
            let reserve = reserve_of(machine * GB, w.total);
            let available = Some(available * GB);
            let b = automatic(w, Beside::default(), available, reserve);
            assert_eq!(b.cache_bytes, Some(cache * GB), "{machine} GiB");
            let p = StreamingPlan {
                weights: w,
                streamed: w.experts,
                ..plan(2 * cache as usize)
            };
            let lockable = p.lockable(available, 0, reserve);
            let want = if cache == 2 { 0 } else { cache * GB };
            assert_eq!(lockable, want, "{machine} GiB");
        }
        // Weights that fit are not made to stream by the larger reserve.
        let fits = moe(110 * GB, 100 * GB);
        let reserve = reserve_of(128 * GB, fits.total);
        let b = automatic(fits, Beside::default(), Some(115 * GB), reserve);
        assert_eq!(b.cache_bytes, None);
    }

    #[test]
    fn weights_that_fit_stay_resident_without_a_word() {
        let b = on_a_small_machine(moe(8 * GB, 7 * GB), Beside::default(), Some(32 * GB));
        assert_eq!((b.cache_bytes, b.notice), (None, None));
    }

    /// Filling memory to the last byte leaves nothing for the KV cache.
    #[test]
    fn the_headroom_comes_out_before_the_comparison() {
        assert!(
            on_a_small_machine(moe(30 * GB, 25 * GB), Beside::default(), Some(32 * GB))
                .cache_bytes
                .is_some()
        );
        assert_eq!(
            on_a_small_machine(moe(28 * GB, 25 * GB), Beside::default(), Some(32 * GB)).cache_bytes,
            None
        );
    }

    /// The tensors that are not experts are resident whatever the cache
    /// is, so a cache of everything usable would not fit beside them.
    #[test]
    fn the_cache_gets_what_the_resident_tensors_leave() {
        let b = on_a_small_machine(moe(155 * GB, 145 * GB), Beside::default(), Some(64 * GB));
        assert_eq!(b.cache_bytes, Some(50 * GB));
        let notice = b.notice.expect("a slow run says so");
        assert!(notice.contains("50.0 GiB cache"), "{notice}");
    }

    #[test]
    fn the_cache_keeps_its_floor_and_never_exceeds_the_experts() {
        let floor = on_a_small_machine(moe(100 * GB, 90 * GB), Beside::default(), Some(8 * GB));
        assert_eq!(floor.cache_bytes, Some(DEFAULT_CACHE_BYTES));
        let few = on_a_small_machine(moe(10 * GB, GB), Beside::default(), Some(8 * GB));
        assert_eq!(few.cache_bytes, Some(GB));
    }

    /// Streaming cannot help a model without experts, and it was told
    /// that it would. It loads as llama.cpp loads it, and says why it is
    /// slow.
    #[test]
    fn a_model_without_experts_is_never_streamed() {
        let b = on_a_small_machine(moe(40 * GB, 0), Beside::default(), Some(16 * GB));
        assert_eq!(b.cache_bytes, None);
        assert!(b.notice.unwrap().contains("no experts"));
    }

    /// #863: 2.6 GiB free, and a fixture of kilobytes.
    #[test]
    fn a_tiny_model_fits_a_host_with_less_than_the_headroom_free() {
        for experts in [0, 100 << 10] {
            let b = on_a_small_machine(
                moe(200 << 10, experts),
                Beside::default(),
                Some(26 * GB / 10),
            );
            assert_eq!((b.cache_bytes, b.notice), (None, None));
        }
    }

    #[test]
    fn an_unknown_amount_of_memory_never_streams() {
        assert_eq!(
            on_a_small_machine(moe(155 * GB, 145 * GB), Beside::default(), None).cache_bytes,
            None
        );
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
        assert_eq!(
            on_a_small_machine(w, Beside::default(), available).cache_bytes,
            None
        );
        let counted = moe(all + w.total, w.experts);
        assert!(on_a_small_machine(counted, Beside::default(), available)
            .cache_bytes
            .is_some());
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
